from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from shapely.geometry import LineString
from shapely.ops import linemerge, unary_union

from backend.engine.containment import (
    build_retained_polygon,
    check_master_consistency,
    evaluate_component,
    realize_instances_for_scenario,
)
from backend.engine.topology import CellGraph, build_cell_graph
from shared.schemas import (
    ComponentRole,
    FieldType,
    Instance,
    JointScenario,
    ProcessProfile,
    ReplayRequest,
    ReplayResponse,
    ReplayStep,
    ReplayTraceResult,
    ReplayTraceSpec,
    StripGeometry,
)


@dataclass(frozen=True)
class QuantitySequenceSummary:
    """Memoized best/worst reachability summary for an ordered list of dispensed quantities (Report p. 12)."""

    quantities: tuple[int, ...]
    reachable: bool
    best_complete_issues: int
    worst_complete_issues: int
    first_blocked_step: int | None = None


@dataclass(frozen=True)
class _PieceState:
    cells: tuple[str, ...]
    exposed_seams: frozenset[str]


def _connected_subcomponents(graph: CellGraph, subset_ids: set[str]) -> list[tuple[str, ...]]:
    idx_set = {graph.id_to_index[cid] for cid in subset_ids}
    rem = set(idx_set)
    comps: list[tuple[str, ...]] = []
    while rem:
        start = min(rem)
        rem.remove(start)
        acc = [start]
        q: deque[int] = deque([start])
        while q:
            u = q.popleft()
            for v in graph.adj_indices[u]:
                if v in rem:
                    rem.remove(v)
                    acc.append(v)
                    q.append(v)
        comps.append(tuple(graph.cell_ids[i] for i in sorted(acc)))
    comps.sort()
    return comps


def _build_seam_cell_map(geometry: StripGeometry, graph: CellGraph) -> dict[str, tuple[str, str]]:
    smap: dict[str, tuple[str, str]] = {
        s.seam_id: (s.cell_a, s.cell_b) for s in geometry.seam_polylines
    }
    for (ia, ib), seam in graph.seams_by_pair.items():
        if seam is not None:
            smap[seam.seam_id] = (seam.cell_a, seam.cell_b)
        else:
            ca, cb = graph.cell_ids[ia], graph.cell_ids[ib]
            smap[f"seam-{ca}-{cb}"] = (ca, cb)
    return smap


def _split_piece(
    geometry: StripGeometry,
    graph: CellGraph,
    seam_cell_map: dict[str, tuple[str, str]],
    parent: _PieceState,
    outgoing_ids: Sequence[str],
) -> tuple[_PieceState, list[_PieceState], bool] | None:
    """Split one existing component into outgoing + remaining stock subcomponents, preserving prior damage."""
    parent_set = set(parent.cells)
    out_set = set(outgoing_ids)
    if not out_set or not out_set.issubset(parent_set):
        return None

    out_comps = _connected_subcomponents(graph, out_set)
    if len(out_comps) != 1:
        return None
    out_tuple = out_comps[0]

    # Terminal consumption of the entire piece (no new cut seam)
    if out_set == parent_set:
        return _PieceState(cells=out_tuple, exposed_seams=parent.exposed_seams), [], False

    rem_set = parent_set - out_set
    new_cuts: set[str] = set()
    cut_lines: list[LineString] = []
    for cid in out_set:
        u = graph.id_to_index[cid]
        for v in graph.adj_indices[u]:
            vcid = graph.cell_ids[v]
            if vcid in rem_set:
                key = (min(u, v), max(u, v))
                seam = graph.seams_by_pair.get(key)
                if seam is not None:
                    if not seam.allowed or not seam.exposed_access:
                        return None
                    new_cuts.add(seam.seam_id)
                else:
                    new_cuts.add(f"seam-{graph.cell_ids[key[0]]}-{graph.cell_ids[key[1]]}")
                cut_lines.append(graph.pair_shared_lines[key])

    if graph.path_policy == "exterior_accessible" and cut_lines:
        parent_boundary = build_retained_polygon(geometry, parent.cells, ()).boundary
        merged_cut = linemerge(unary_union(cut_lines))
        geoms = [merged_cut] if isinstance(merged_cut, LineString) else list(merged_cut.geoms)
        for g in geoms:
            if not g.intersects(parent_boundary):
                return None

    stock_tuples = _connected_subcomponents(graph, rem_set)
    all_exposed = parent.exposed_seams | frozenset(new_cuts)

    def _filter_seams_for(cells: tuple[str, ...]) -> frozenset[str]:
        cset = set(cells)
        kept: set[str] = set()
        for sid in all_exposed:
            endpoints = seam_cell_map.get(sid)
            if endpoints is None or endpoints[0] in cset or endpoints[1] in cset:
                kept.add(sid)
        return frozenset(kept)

    out_piece = _PieceState(cells=out_tuple, exposed_seams=_filter_seams_for(out_tuple))
    stock_pieces = [
        _PieceState(cells=st, exposed_seams=_filter_seams_for(st)) for st in stock_tuples
    ]
    return out_piece, stock_pieces, True


def _eval_piece_complete(
    geometry: StripGeometry,
    piece: _PieceState,
    realized_instances: Sequence[Instance],
    required_fields: Sequence[FieldType],
    seam_loss_band: float,
    process_profile: ProcessProfile | None = None,
) -> bool:
    retained = build_retained_polygon(
        geometry,
        piece.cells,
        tuple(sorted(piece.exposed_seams)),
        extra_seam_loss_mm=seam_loss_band,
    )
    unclipped = build_retained_polygon(geometry, piece.cells, ())
    clearance_um = process_profile.clearance_um if process_profile is not None else 0
    prefixes: dict[FieldType, str] = {}
    if process_profile is not None:
        for tpl in process_profile.text_templates:
            if tpl.mandatory_prefix and len(tpl.fields) == 1:
                prefixes[tpl.fields[0]] = tpl.mandatory_prefix

    comp = evaluate_component(
        component_id=f"replay-{''.join(piece.cells)}",
        cell_ids=piece.cells,
        retained_poly=retained,
        unclipped_poly=unclipped,
        instances=realized_instances,
        required_fields=required_fields,
        role=ComponentRole.OUTGOING,
        clearance_um=clearance_um,
        geometry_unit=geometry.unit,
        mandatory_prefixes=prefixes,
    )
    return comp.is_complete


def replay_single_trace(
    geometry: StripGeometry,
    instances: Sequence[Instance],
    trace: ReplayTraceSpec,
    scenario: JointScenario,
    required_fields: Sequence[FieldType],
    *,
    process_profile: ProcessProfile | None = None,
) -> ReplayTraceResult:
    """Replay an explicit ordered sequence of separations without double-counting units (Report p. 12)."""
    check_master_consistency(instances)
    graph = build_cell_graph(geometry)
    seam_cell_map = _build_seam_cell_map(geometry, graph)
    repeat_pitch = process_profile.repeat_pitch_mm if process_profile is not None else None
    realized = realize_instances_for_scenario(
        instances, geometry, scenario, repeat_pitch_mm=repeat_pitch
    )

    initial_comps = _connected_subcomponents(graph, {c.cell_id for c in geometry.cells})
    remaining: list[_PieceState] = [
        _PieceState(cells=comp, exposed_seams=frozenset(geometry.pre_existing_edges))
        for comp in initial_comps
    ]

    steps_out: list[ReplayStep] = []
    complete_issues = 0
    joint_proper_splits = 0
    total_proper_splits = 0
    first_stock_failure: int | None = None
    peak_incomplete = 0
    first_blocked: int | None = None

    for idx, step_spec in enumerate(trace.steps, start=1):
        target_set = set(step_spec.parent_component_cells)
        match_pos = next((i for i, p in enumerate(remaining) if set(p.cells) == target_set), None)
        split_res = (
            _split_piece(
                geometry, graph, seam_cell_map, remaining[match_pos], step_spec.outgoing_cells
            )
            if match_pos is not None
            else None
        )
        if match_pos is None or split_res is None:
            first_blocked = idx
            if not steps_out:
                # Preserve ReplayTraceResult(steps min_length=1) invariant on blocked step 1
                total_units = sum(len(sp.cells) for sp in remaining)
                steps_out.append(
                    ReplayStep(
                        step_index=idx,
                        parent_component_cells=list(step_spec.parent_component_cells),
                        outgoing_cells=list(step_spec.outgoing_cells),
                        outgoing_complete=False,
                        remaining_stock_groups=[list(sp.cells) for sp in remaining],
                        stock_complete=False if remaining else None,
                        incomplete_stock_units=0,
                        total_stock_units=total_units,
                    )
                )
            break

        parent_piece = remaining[match_pos]
        out_piece, new_stock_pieces, is_proper_split = split_res
        remaining = remaining[:match_pos] + new_stock_pieces + remaining[match_pos + 1 :]
        remaining.sort(key=lambda p: p.cells)

        out_ok = _eval_piece_complete(
            geometry, out_piece, realized, required_fields, scenario.seam_loss_band, process_profile
        )
        if out_ok:
            complete_issues += 1

        if not remaining:
            stock_ok: bool | None = None
            incomplete_units = 0
            total_stock_units = 0
        else:
            piece_statuses = [
                _eval_piece_complete(
                    geometry,
                    sp,
                    realized,
                    required_fields,
                    scenario.seam_loss_band,
                    process_profile,
                )
                for sp in remaining
            ]
            stock_ok = all(piece_statuses)
            incomplete_units = sum(
                len(sp.cells) for sp, ok in zip(remaining, piece_statuses, strict=True) if not ok
            )
            total_stock_units = sum(len(sp.cells) for sp in remaining)
            peak_incomplete = max(peak_incomplete, incomplete_units)
            if not stock_ok and first_stock_failure is None:
                first_stock_failure = idx

        if is_proper_split:
            total_proper_splits += 1
            if out_ok and stock_ok is True:
                joint_proper_splits += 1

        steps_out.append(
            ReplayStep(
                step_index=idx,
                parent_component_cells=list(parent_piece.cells),
                outgoing_cells=list(out_piece.cells),
                outgoing_complete=out_ok,
                remaining_stock_groups=[list(sp.cells) for sp in remaining],
                stock_complete=stock_ok,
                incomplete_stock_units=incomplete_units,
                total_stock_units=total_stock_units,
            )
        )

    return ReplayTraceResult(
        trace_id=trace.trace_id,
        scenario_id=scenario.scenario_id,
        steps=steps_out,
        complete_issues=complete_issues,
        total_issues=len(trace.steps),
        joint_proper_splits=joint_proper_splits,
        total_proper_splits=total_proper_splits,
        first_stock_failure_step=first_stock_failure,
        peak_incomplete_stock_units=peak_incomplete,
        first_blocked_request_step=first_blocked,
    )


def run_replay(request: ReplayRequest) -> ReplayResponse:
    """Execute POST /replay across all requested traces."""
    if not request.plan.joint_scenarios:
        raise ValueError("AuditPlan.joint_scenarios must contain at least one scenario")
    check_master_consistency(request.instances)
    scenario = next(
        (u for u in request.plan.joint_scenarios if u.is_nominal),
        request.plan.joint_scenarios[0],
    )
    results = [
        replay_single_trace(
            geometry=request.geometry,
            instances=request.instances,
            trace=tr,
            scenario=scenario,
            required_fields=request.plan.required_fields,
        )
        for tr in request.traces
    ]
    return ReplayResponse(revision_digest=request.revision.revision_digest, results=results)


def evaluate_quantity_sequence(
    geometry: StripGeometry,
    instances: Sequence[Instance],
    quantities: Sequence[int],
    *,
    scenario: JointScenario | None = None,
    required_fields: Sequence[FieldType] | None = None,
    forced_first_outgoing: Sequence[str] | None = None,
    process_profile: ProcessProfile | None = None,
    max_cells: int = 15,
    max_states: int = 50_000,
) -> QuantitySequenceSummary:
    """Memoized DP over canonical component states for best/worst reachable trace outcomes (Report p. 12)."""
    if len(geometry.cells) > max_cells:
        raise ValueError(
            f"Quantity-sequence DP capped at {max_cells} cells (got {len(geometry.cells)}); "
            "use explicit ReplayTraceSpec for larger strips."
        )
    check_master_consistency(instances)
    u = scenario or JointScenario(scenario_id="nominal", is_nominal=True)
    req_fields = list(required_fields) if required_fields is not None else list(FieldType)
    graph = build_cell_graph(geometry)
    seam_cell_map = _build_seam_cell_map(geometry, graph)
    repeat_pitch = process_profile.repeat_pitch_mm if process_profile is not None else None
    realized = realize_instances_for_scenario(instances, geometry, u, repeat_pitch_mm=repeat_pitch)
    q_tuple = tuple(quantities)

    if forced_first_outgoing is not None:
        unknown = [c for c in forced_first_outgoing if c not in graph.id_to_index]
        if unknown:
            return QuantitySequenceSummary(
                quantities=q_tuple,
                reachable=False,
                best_complete_issues=0,
                worst_complete_issues=0,
                first_blocked_step=1,
            )

    visited_states = 0

    @lru_cache(maxsize=4096)
    def _piece_ok(piece: _PieceState) -> bool:
        return _eval_piece_complete(
            geometry, piece, realized, req_fields, u.seam_loss_band, process_profile
        )

    @lru_cache(maxsize=4096)
    def _subsets_of_size(cells: tuple[str, ...], k: int) -> tuple[tuple[str, ...], ...]:
        n = len(cells)
        if k > n or k <= 0:
            return ()
        if k == n:
            return (cells,)
        local_indices = [graph.id_to_index[c] for c in cells]
        local_set = set(local_indices)
        results: list[tuple[str, ...]] = []

        def _grow(curr: list[int], untried: list[int], excl: set[int]) -> None:
            if len(curr) == k:
                results.append(tuple(graph.cell_ids[i] for i in sorted(curr)))
                return
            loc_u = list(untried)
            loc_e = set(excl)
            while loc_u:
                v = loc_u.pop()
                c_set = set(curr)
                u_set = set(loc_u)
                nxt = [
                    w
                    for w in graph.adj_indices[v]
                    if w in local_set and w not in c_set and w not in loc_e and w not in u_set
                ]
                _grow(curr + [v], loc_u + nxt, loc_e)
                loc_e.add(v)

        sorted_local = sorted(local_indices)
        for idx_pos, start in enumerate(sorted_local):
            excl0 = set(sorted_local[:idx_pos])
            untried0 = [w for w in graph.adj_indices[start] if w in local_set and w not in excl0]
            _grow([start], untried0, excl0)
        return tuple(results)

    @lru_cache(maxsize=16384)
    def _search(step_idx: int, state: tuple[_PieceState, ...]) -> tuple[bool, int, int, int | None]:
        nonlocal visited_states
        visited_states += 1
        if visited_states > max_states:
            raise ValueError(f"Quantity-sequence search exceeded state limit ({max_states})")

        if step_idx == len(q_tuple):
            return True, 0, 0, None

        qty = q_tuple[step_idx]
        best_val = -1
        worst_val = 10**9
        any_reachable = False
        deepest_block = step_idx + 1

        for pos, comp in enumerate(state):
            if len(comp.cells) < qty:
                continue
            candidates = (
                (tuple(sorted(forced_first_outgoing, key=lambda c: graph.id_to_index[c])),)
                if (step_idx == 0 and forced_first_outgoing is not None)
                else _subsets_of_size(comp.cells, qty)
            )
            for cand in candidates:
                if len(cand) != qty:
                    continue
                sp = _split_piece(geometry, graph, seam_cell_map, comp, cand)
                if sp is None:
                    continue
                out_piece, new_stocks, _ = sp
                next_state = tuple(
                    sorted(
                        list(state[:pos]) + new_stocks + list(state[pos + 1 :]),
                        key=lambda p: p.cells,
                    )
                )
                sub_reach, sub_best, sub_worst, sub_block = _search(step_idx + 1, next_state)
                reward = 1 if _piece_ok(out_piece) else 0
                if sub_reach:
                    any_reachable = True
                    best_val = max(best_val, reward + sub_best)
                    worst_val = min(worst_val, reward + sub_worst)
                elif sub_block is not None:
                    deepest_block = max(deepest_block, sub_block)

        if any_reachable:
            return True, best_val, worst_val, None
        return False, 0, 0, deepest_block

    init_comps = _connected_subcomponents(graph, {c.cell_id for c in geometry.cells})
    init_state = tuple(
        _PieceState(cells=comp, exposed_seams=frozenset(geometry.pre_existing_edges))
        for comp in init_comps
    )
    ok, best_c, worst_c, blocked_step = _search(0, init_state)
    return QuantitySequenceSummary(
        quantities=q_tuple,
        reachable=ok,
        best_complete_issues=best_c if ok else 0,
        worst_complete_issues=worst_c if ok else 0,
        first_blocked_step=blocked_step,
    )
