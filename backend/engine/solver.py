from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Literal

from ortools.sat.python import cp_model
from shapely.geometry import Polygon
from shapely.ops import unary_union

from backend.engine.audit import (
    _PieceEvaluatorCache,
    _summarize_population,
    _validate_plan_inputs,
    compute_design_delta,
    exact_weighted_score,
    resolve_primary_events_and_weights,
    run_audit,
)
from backend.engine.bounds import compute_bipartite_singleton_bound, compute_scarcity_bound
from backend.engine.containment import (
    GeometryUnit,
    PhysicalUnit,
    _is_covered,
    _poly_to_shapely,
    _unit_scale,
    build_retained_polygon,
    check_master_consistency,
    realize_instances_for_scenario,
    scale_polygon_to_geometry_units,
    to_geometry_units,
)
from backend.engine.topology import (
    SeparationEventSpec,
    enumerate_connected_events,
    enumerate_rectangular_events,
)
from backend.engine.verifier import verify_candidate_independently
from shared.schemas import (
    AnchorSite,
    AuditPlan,
    AuditRequest,
    BudgetFrontierPoint,
    BudgetRequest,
    BudgetResponse,
    ComponentRole,
    DesignSnapshot,
    FieldType,
    Instance,
    LayerType,
    ObjectiveMode,
    ObservationState,
    OptimizeRequest,
    OptimizeResponse,
    PlacementPermission,
    Point2D,
    Polygon2D,
    PopulationProfile,
    ProcessProfile,
    RepetitionBounds,
    ReviewState,
    SolverProofStatus,
    StripGeometry,
    TextTemplate,
    allowed_operations,
)
from shared.schemas.fixtures.builder import build_grid_geometry

MAX_BUDGET_EXTRA_COPIES = 20
_AREA_SCALE = 1_000_000


@dataclass(frozen=True)
class PacketLimitRow:
    """Exact maximum counts at budget k on the 2x5 reference strip (Report p. 14)."""

    packets: int
    max_rect: int
    max_pair: int
    max_outgoing: int
    max_joint: int
    joint_witness: str


@dataclass(frozen=True)
class PacketCPSATResult:
    """Result of unrestricted packet CP-SAT solve."""

    status: SolverProofStatus
    objective_value: int
    selected_cells: tuple[str, ...]
    elapsed_s: float


def _rect(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(
        points=[
            Point2D(x=x0, y=y0),
            Point2D(x=x1, y=y0),
            Point2D(x=x1, y=y1),
            Point2D(x=x0, y=y1),
        ]
    )


_MAX_EXACT_WEIGHT_LCM = 10**12
_MAX_INT64_WEIGHT_SUM = 10**15


def _reduce_ints_by_gcd(ints: list[int]) -> list[int]:
    g = 0
    for val in ints:
        g = math.gcd(g, val)
    return [val // g for val in ints] if g > 1 else ints


def _try_exact_lcm_ints(fracs: Sequence[Fraction]) -> list[int] | None:
    lcm_den = 1
    for f in fracs:
        lcm_den = math.lcm(lcm_den, f.denominator)
        if lcm_den > _MAX_EXACT_WEIGHT_LCM:
            return None
    ints = _reduce_ints_by_gcd([int(f * lcm_den) for f in fracs])
    if sum(ints) > _MAX_INT64_WEIGHT_SUM:
        return None
    return ints


def _rational_weights_to_reduced_ints(weights: Sequence[float]) -> list[int]:
    """Convert non-negative finite weights (with positive sum) to int64-safe reduced non-negative integers (Report p. 16)."""
    if not weights:
        raise ValueError("Event weights must be non-empty")
    exact_fracs: list[Fraction] = []
    for w in weights:
        if isinstance(w, bool) or not math.isfinite(w) or w < 0.0:
            raise ValueError(f"All event weights must be finite and non-negative, got {w!r}")
        exact_fracs.append(Fraction(str(float(w))))
    if sum(exact_fracs, Fraction(0)) <= 0:
        raise ValueError("Sum of event weights must be finite and strictly positive")

    exact_ints = _try_exact_lcm_ints(exact_fracs)
    if exact_ints is not None:
        return exact_ints

    approx_ints = _try_exact_lcm_ints([f.limit_denominator(1_000_000) for f in exact_fracs])
    if approx_ints is not None:
        return approx_ints

    # Bounded projection relative to max weight keeps sum(ints) <= _MAX_EXACT_WEIGHT_LCM (int64-safe)
    max_f = max(exact_fracs)
    scale_d = _MAX_EXACT_WEIGHT_LCM // max(1, len(exact_fracs))
    projected = [0 if f == 0 else max(1, round(f * scale_d / max_f)) for f in exact_fracs]
    return _reduce_ints_by_gcd(projected)


def _resolve_frozen_events_and_weights(
    geometry: StripGeometry,
    plan: AuditPlan,
) -> tuple[list[SeparationEventSpec], list[float]]:
    """Resolve primary bounded event list & composed HT weights matching run_audit (Report p. 29)."""
    events, weights, _ = resolve_primary_events_and_weights(geometry, plan)
    return events, weights


def _resolve_frozen_events(geometry: StripGeometry, plan: AuditPlan) -> list[SeparationEventSpec]:
    """Resolve bounded event list respecting ExecutionMode and WorkloadLimits (Report p. 29)."""
    events, _ = _resolve_frozen_events_and_weights(geometry, plan)
    return events


@lru_cache(maxsize=1)
def exhaustive_2x5_packet_limits() -> dict[int, PacketLimitRow]:
    """Exhaustively evaluate all 1,024 packet masks on 2x5 and reproduce Report p. 14."""
    geom = build_grid_geometry(rows=2, cols=5)
    cell_ids = [c.cell_id for c in geom.cells]
    idx_map = {cid: i for i, cid in enumerate(cell_ids)}

    rect_events = enumerate_rectangular_events(geom)
    conn_events = enumerate_connected_events(geom)
    pair_events = [e for e in conn_events if len(e.outgoing_cells) == 2]

    def _to_mask(cids: tuple[str, ...]) -> int:
        m = 0
        for c in cids:
            m |= 1 << idx_map[c]
        return m

    rect_masks = [_to_mask(e.outgoing_cells) for e in rect_events]
    pair_masks = [_to_mask(e.outgoing_cells) for e in pair_events]
    conn_specs = [
        (_to_mask(e.outgoing_cells), tuple(_to_mask(sc) for sc in e.stock_components))
        for e in conn_events
    ]

    best_rect = [0] * 11
    best_pair = [0] * 11
    best_out = [0] * 11
    best_joint = [-1] * 11
    best_witness = [""] * 11

    for pmask in range(1, 1 << 10):
        k = pmask.bit_count()
        r_hits = sum(1 for rm in rect_masks if (rm & pmask) != 0)
        p_hits = sum(1 for pm in pair_masks if (pm & pmask) != 0)
        o_hits = 0
        j_hits = 0
        for om, sms in conn_specs:
            if (om & pmask) != 0:
                o_hits += 1
                if all((sm & pmask) != 0 for sm in sms):
                    j_hits += 1
        best_rect[k] = max(best_rect[k], r_hits)
        best_pair[k] = max(best_pair[k], p_hits)
        best_out[k] = max(best_out[k], o_hits)
        witness_str = "".join(cell_ids[i] for i in range(10) if (pmask >> i) & 1)
        if j_hits > best_joint[k] or (
            j_hits == best_joint[k] and (not best_witness[k] or witness_str < best_witness[k])
        ):
            best_joint[k] = j_hits
            best_witness[k] = witness_str

    return {
        k: PacketLimitRow(
            packets=k,
            max_rect=best_rect[k],
            max_pair=best_pair[k],
            max_outgoing=best_out[k],
            max_joint=best_joint[k],
            joint_witness=best_witness[k],
        )
        for k in range(1, 11)
    }


def solve_minimum_packets_for_target(
    target_fraction: float,
    mode: Literal["rect_out", "conn_out", "conn_joint"],
) -> int:
    """Exact minimum packet count using unrounded ceil(target * N) thresholds (Report p. 15)."""
    table = exhaustive_2x5_packet_limits()
    denom = 44 if mode == "rect_out" else 274
    required_hits = math.ceil(target_fraction * denom - 1e-12)
    for k in range(1, 11):
        row = table[k]
        achieved = (
            row.max_rect
            if mode == "rect_out"
            else (row.max_outgoing if mode == "conn_out" else row.max_joint)
        )
        if achieved >= required_hits:
            return k
    raise ValueError(f"Target {target_fraction} unreachable even with 10 packets")


def greedy_with_repair_packets(
    budget: int,
    initial_cells: Sequence[str] | None = None,
    geometry: StripGeometry | None = None,
) -> tuple[str, ...]:
    """Deterministic greedy + 1-swap local repair baseline (Report p. 21)."""
    geom = geometry or build_grid_geometry(rows=2, cols=5)
    cell_ids = [c.cell_id for c in geom.cells]
    events = enumerate_connected_events(geom)

    def _joint_score(chosen: set[str]) -> tuple[int, int]:
        j = 0
        o = 0
        for ev in events:
            if any(c in chosen for c in ev.outgoing_cells):
                o += 1
                if all(any(c in chosen for c in sc) for sc in ev.stock_components):
                    j += 1
        return j, o

    if initial_cells is not None and len(initial_cells) == budget:
        current = set(initial_cells)
    else:
        current = set()
        while len(current) < budget:
            best_c = min(
                (c for c in cell_ids if c not in current),
                key=lambda c: (-_joint_score(current | {c})[0], -_joint_score(current | {c})[1], c),
            )
            current.add(best_c)

    improved = True
    while improved:
        improved = False
        cur_score = _joint_score(current)
        for rem_c in sorted(current):
            for add_c in cell_ids:
                if add_c in current:
                    continue
                cand = (current - {rem_c}) | {add_c}
                sc = _joint_score(cand)
                if sc > cur_score:
                    current = cand
                    cur_score = sc
                    improved = True
                    break
            if improved:
                break

    return tuple(sorted(current))


def _map_cpsat_status(raw_status: int) -> SolverProofStatus:
    if raw_status == cp_model.OPTIMAL:
        return SolverProofStatus.OPTIMAL
    if raw_status == cp_model.FEASIBLE:
        return SolverProofStatus.FEASIBLE
    if raw_status == cp_model.INFEASIBLE:
        return SolverProofStatus.INFEASIBLE
    if raw_status == cp_model.MODEL_INVALID:
        return SolverProofStatus.MODEL_INVALID
    return SolverProofStatus.UNKNOWN


def solve_packet_cpsat(
    budget: int,
    objective: Literal["joint", "outgoing", "rect"] = "joint",
    geometry: StripGeometry | None = None,
    time_limit_s: float = 10.0,
) -> PacketCPSATResult:
    """Reference OR-Tools CP-SAT packet solver with exact two-sided OR/AND constraints (Report pp. 14, 16)."""
    t0 = time.perf_counter()
    geom = geometry or build_grid_geometry(rows=2, cols=5)
    cell_ids = [c.cell_id for c in geom.cells]
    events = (
        enumerate_rectangular_events(geom)
        if objective == "rect"
        else enumerate_connected_events(geom)
    )

    model = cp_model.CpModel()
    x = {cid: model.new_bool_var(f"x_{cid}") for cid in cell_ids}
    model.add(sum(x.values()) <= budget)

    piece_vars: dict[tuple[str, ...], cp_model.IntVar] = {}

    def _piece_hit(cells: tuple[str, ...]) -> cp_model.IntVar:
        if cells not in piece_vars:
            y = model.new_bool_var(f"y_{''.join(cells)}")
            for c in cells:
                model.add(y >= x[c])
            model.add(y <= sum(x[c] for c in cells))
            piece_vars[cells] = y
        return piece_vars[cells]

    obj_terms: list[cp_model.IntVar] = []
    for ev in events:
        out_y = _piece_hit(ev.outgoing_cells)
        if objective in ("outgoing", "rect"):
            obj_terms.append(out_y)
        else:
            pieces = [out_y, *(_piece_hit(sc) for sc in ev.stock_components)]
            j_var = model.new_bool_var(f"j_{ev.event_id}")
            for pv in pieces:
                model.add(j_var <= pv)
            model.add(j_var >= sum(pieces) - len(pieces) + 1)
            obj_terms.append(j_var)

    model.maximize(sum(obj_terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.num_search_workers = 1
    status = _map_cpsat_status(solver.solve(model))
    elapsed = time.perf_counter() - t0

    if status in (SolverProofStatus.OPTIMAL, SolverProofStatus.FEASIBLE):
        chosen = tuple(cid for cid in cell_ids if solver.value(x[cid]) == 1)
        val = round(solver.objective_value)
    else:
        chosen = ()
        val = 0

    return PacketCPSATResult(
        status=status, objective_value=val, selected_cells=chosen, elapsed_s=elapsed
    )


@dataclass(frozen=True)
class _CandidateSlot:
    slot_id: str
    anchor: AnchorSite
    template: TextTemplate
    instances: tuple[Instance, ...]
    is_original_site: bool
    area_int: int  # hundredths of mm^2


def _group_baseline_movable(
    movable_base: Sequence[Instance],
    anchors: Sequence[AnchorSite],
    *,
    geometry_unit: GeometryUnit = "mm",
    profile_unit: PhysicalUnit | None = None,
    text_templates: Sequence[TextTemplate] | None = None,
) -> list[tuple[str, list[Instance]]]:
    """Group baseline movable instances cleanly even when semantic_group or cell_hint is omitted."""
    tpl_fields_by_id: dict[str, set[FieldType]] = (
        {t.template_id: set(t.fields) for t in text_templates} if text_templates else {}
    )
    anchor_entries = [
        (
            a.anchor_id,
            a.layer,
            set(a.allowed_template_ids),
            scale_polygon_to_geometry_units(
                a.polygon, profile_unit, geometry_unit, field_name="anchor.polygon"
            )
            if profile_unit is not None
            else _poly_to_shapely(a.polygon),
        )
        for a in anchors
    ]
    grouped: dict[str, list[Instance]] = defaultdict(list)

    for inst in movable_base:
        if inst.semantic_group:
            key = f"grp:{inst.semantic_group}"
        else:
            ipoly = _poly_to_shapely(inst.polygon)
            hit_anc: str | None = None
            for aid, alayer, allowed_ids, ap in anchor_entries:
                if alayer != inst.layer:
                    continue
                if (
                    allowed_ids
                    and tpl_fields_by_id
                    and not any(
                        inst.type in tpl_fields_by_id[tid]
                        for tid in allowed_ids
                        if tid in tpl_fields_by_id
                    )
                ):
                    continue
                if _is_covered(ap, ipoly, geometry_unit=geometry_unit):
                    hit_anc = aid
                    break
            if hit_anc is None:
                # Fallback to any same-layer covering anchor if template filter was empty
                hit_anc = next(
                    (
                        aid
                        for aid, alayer, _, ap in anchor_entries
                        if alayer == inst.layer
                        and _is_covered(ap, ipoly, geometry_unit=geometry_unit)
                    ),
                    None,
                )
            if hit_anc is not None:
                key = f"anc:{hit_anc}"
            elif inst.cell_hint:
                key = f"cell:{inst.layer.value}:{inst.cell_hint}"
            else:
                key = f"inst:{inst.instance_id}"
        grouped[key].append(inst)

    return sorted(grouped.items(), key=lambda kv: kv[0])


def _synthesize_candidates(
    baseline_instances: Sequence[Instance],
    process_profile: ProcessProfile,
    *,
    geometry_unit: GeometryUnit = "mm",
) -> tuple[list[Instance], list[_CandidateSlot], list[list[int]]]:
    """Separate locked instances from valid (anchor, template) candidates & match original site groups.

    Fails closed (ValueError) if any template field lacks a confirmed/approved master value (never fabricates text).
    """
    active_base = [i for i in baseline_instances if i.review_state != ReviewState.REJECTED]
    locked = [i for i in active_base if i.permission == PlacementPermission.LOCKED]
    movable_base = [i for i in active_base if i.permission != PlacementPermission.LOCKED]

    approved_text: dict[FieldType, str] = {}
    for i in active_base:
        if i.review_state in (ReviewState.CONFIRMED, ReviewState.EDITED) and (
            i.approved_value_ref or (i.raw and i.observation_state == ObservationState.VISIBLE)
        ):
            approved_text[i.type] = (i.approved_value_ref or i.raw or "").strip()

    scale = _unit_scale(geometry_unit)
    tpl_map = {t.template_id: t for t in process_profile.text_templates}
    orig_groups = _group_baseline_movable(
        movable_base,
        process_profile.anchors,
        geometry_unit=geometry_unit,
        profile_unit=process_profile.unit,
        text_templates=process_profile.text_templates,
    )
    orig_group_polys: list[tuple[str, set[FieldType], list[Polygon]]] = [
        (gkey, {m.type for m in members}, [_poly_to_shapely(m.polygon) for m in members])
        for gkey, members in orig_groups
    ]

    candidates: list[_CandidateSlot] = []
    orig_group_matches: list[list[int]] = [[] for _ in orig_group_polys]

    for anc in process_profile.anchors:
        anc_poly = scale_polygon_to_geometry_units(
            anc.polygon, process_profile.unit, geometry_unit, field_name="anchor.polygon"
        )
        allowed_tpls = (
            [tpl_map[tid] for tid in anc.allowed_template_ids if tid in tpl_map]
            if anc.allowed_template_ids
            else [t for t in process_profile.text_templates if t.layer == anc.layer]
        )
        ax0, ay0, ax1, ay1 = anc_poly.bounds
        anc_w = ax1 - ax0
        anc_h = ay1 - ay0

        for tpl in allowed_tpls:
            tpl_w = to_geometry_units(
                tpl.width, tpl.unit, geometry_unit, field_name="template.width"
            )
            tpl_h = to_geometry_units(
                tpl.height, tpl.unit, geometry_unit, field_name="template.height"
            )
            # Never shrink an approved template below its declared minimum (width, height) (Report p. 8)
            if tpl_w > anc_w + 1e-6 * scale or tpl_h > anc_h + 1e-6 * scale:
                continue

            missing_fields = [ft.value for ft in tpl.fields if ft not in approved_text]
            if missing_fields:
                raise ValueError(
                    f"Cannot synthesize candidate for template {tpl.template_id!r}: "
                    f"missing confirmed master value(s) for {missing_fields}"
                )

            if (
                tpl.mandatory_prefix
                and len(tpl.fields) == 1
                and not approved_text[tpl.fields[0]].startswith(tpl.mandatory_prefix)
            ):
                continue

            n_f = len(tpl.fields)
            band_h = tpl_h / max(1, n_f)
            sub_insts: list[Instance] = []
            grp_id = f"cand-{anc.anchor_id}-{tpl.template_id}"
            for f_idx, ftype in enumerate(tpl.fields):
                fy0 = ay0 + f_idx * band_h
                fy1 = fy0 + band_h * 0.85
                sub_insts.append(
                    Instance(
                        instance_id=f"{grp_id}-{ftype.value.lower()}",
                        type=ftype,
                        raw=approved_text[ftype],
                        approved_value_ref=approved_text[ftype],
                        semantic_group=grp_id,
                        polygon=_rect(ax0, fy0, ax0 + tpl_w, fy1),
                        layer=tpl.layer,
                        permission=PlacementPermission.MOVABLE,
                        observation_state=ObservationState.VISIBLE,
                        review_state=ReviewState.CONFIRMED,
                        cell_hint=anc.cell_id,
                    )
                )

            cand_idx = len(candidates)
            is_orig = False
            tpl_fields_set = set(tpl.fields)
            for g_idx, (_, g_fields, g_polys) in enumerate(orig_group_polys):
                if g_fields.issubset(tpl_fields_set) and all(
                    _is_covered(anc_poly, gp, geometry_unit=geometry_unit) for gp in g_polys
                ):
                    is_orig = True
                    orig_group_matches[g_idx].append(cand_idx)

            candidates.append(
                _CandidateSlot(
                    slot_id=grp_id,
                    anchor=anc,
                    template=tpl,
                    instances=tuple(sub_insts),
                    is_original_site=is_orig,
                    area_int=math.ceil(round(tpl.allocated_area_mm2 * _AREA_SCALE, 6)),
                )
            )

    return locked, candidates, orig_group_matches


def _solve_field_cpsat_core(
    geometry: StripGeometry,
    baseline_instances: Sequence[Instance],
    process_profile: ProcessProfile,
    plan: AuditPlan,
    *,
    objective_mode: ObjectiveMode,
    events: Sequence[SeparationEventSpec],
    event_weights: Sequence[float] | None = None,
    allow_relocation: bool = True,
    enforce_baseline_floors: bool = True,
    min_joint_target_fraction: float | None = None,
    min_outgoing_target_fraction: float | None = None,
    min_singleton_target_fraction: float | None = None,
    minimize_extra_area_first: bool = False,
    time_limit_override_s: float | None = None,
) -> tuple[SolverProofStatus, list[Instance], float]:
    """Full field- & template-level OR-Tools CP-SAT model with exact Boolean equivalences & stage tie-breaks."""
    t0 = time.perf_counter()
    locked_insts, candidates, orig_group_matches = _synthesize_candidates(
        baseline_instances, process_profile, geometry_unit=geometry.unit
    )
    ev_list = list(events)
    scenarios = plan.joint_scenarios
    req_fields = plan.required_fields

    # Baseline evaluation for floor constraints
    base_cache = _PieceEvaluatorCache(
        geometry, baseline_instances, scenarios, req_fields, process_profile
    )
    weights = (
        list(event_weights)
        if event_weights is not None
        else [plan.event_weights.get(e.event_id, 1.0) for e in ev_list]
    )
    w_ints = _rational_weights_to_reduced_ints(weights)
    base_summary, base_out_map, base_joint_map, _ = _summarize_population(
        PopulationProfile.ALL_CONNECTED, ev_list, weights, scenarios, base_cache
    )

    base_field_stable: dict[FieldType, int] = {FieldType.BATCH: 0, FieldType.EXPIRY: 0}
    for ev in ev_list:
        for ft in (FieldType.BATCH, FieldType.EXPIRY):
            if ft in req_fields:
                ok_all = all(
                    any(
                        fo.field == ft and fo.state.value == "PRESERVED"
                        for fo in base_cache.eval_piece(
                            u.scenario_id,
                            ev.outgoing_cells,
                            ev.cut_seam_ids,
                            ComponentRole.OUTGOING,
                        ).field_outcomes
                    )
                    for u in scenarios
                )
                if ok_all:
                    base_field_stable[ft] += 1

    model = cp_model.CpModel()
    x = [model.new_bool_var(f"x_{i}_{c.slot_id}") for i, c in enumerate(candidates)]

    # If relocation is disallowed, keep each original baseline group pinned to exactly one matching candidate
    if not allow_relocation:
        for matched_indices in orig_group_matches:
            if not matched_indices:
                return SolverProofStatus.INFEASIBLE, [], time.perf_counter() - t0
            model.add(sum(x[idx] for idx in matched_indices) == 1)

    clearance = to_geometry_units(
        process_profile.clearance_um, "um", geometry.unit, field_name="clearance_um"
    )
    scale = _unit_scale(geometry.unit)
    overlap_area_tol = 1e-9 * scale * scale
    dist_tol = 1e-9 * scale
    reserved_polys = [
        scale_polygon_to_geometry_units(
            rf, process_profile.unit, geometry.unit, field_name="reserved_fixture"
        )
        for rf in process_profile.reserved_fixtures
    ]
    mask_unions: dict[str, object] = {
        lk: unary_union(
            [
                scale_polygon_to_geometry_units(
                    mp, process_profile.unit, geometry.unit, field_name="printable_mask"
                )
                for mp in mps
            ]
        )
        for lk, mps in process_profile.printable_masks.items()
        if mps
    }

    # Pre-realize locked instances per scenario for LOCKED-vs-candidate collision pruning
    locked_by_u_layer: dict[tuple[str, LayerType], list[Polygon]] = defaultdict(list)
    for u in scenarios:
        for li in realize_instances_for_scenario(
            locked_insts, geometry, u, repeat_pitch_mm=process_profile.repeat_pitch_mm
        ):
            locked_by_u_layer[(u.scenario_id, li.layer)].append(_poly_to_shapely(li.polygon))

    # Filter out single-site violations: reserved fixtures, printable_masks, and LOCKED collisions
    for idx, cand in enumerate(candidates):
        invalid_site = False
        for u in scenarios:
            r_insts = realize_instances_for_scenario(
                cand.instances, geometry, u, repeat_pitch_mm=process_profile.repeat_pitch_mm
            )
            layer_locked = locked_by_u_layer.get((u.scenario_id, cand.template.layer), [])
            layer_mask = mask_unions.get(cand.template.layer.value)
            for ri in r_insts:
                ipoly = _poly_to_shapely(ri.polygon)
                if layer_mask is not None and not _is_covered(
                    layer_mask, ipoly, geometry_unit=geometry.unit
                ):  # type: ignore[arg-type]
                    invalid_site = True
                    break
                for rpoly in reserved_polys:
                    if ipoly.intersection(rpoly).area > overlap_area_tol or (
                        clearance > 0 and ipoly.distance(rpoly) < clearance - dist_tol
                    ):
                        invalid_site = True
                        break
                if invalid_site:
                    break
                for lpoly in layer_locked:
                    if ipoly.intersection(lpoly).area > overlap_area_tol or (
                        clearance > 0 and ipoly.distance(lpoly) < clearance - dist_tol
                    ):
                        invalid_site = True
                        break
                if invalid_site:
                    break
            if invalid_site:
                break
        if invalid_site:
            model.add(x[idx] == 0)

    # Candidate-vs-candidate pairwise conflict edges across all joint scenarios
    for i in range(len(candidates)):
        ci = candidates[i]
        for j in range(i + 1, len(candidates)):
            cj = candidates[j]
            if ci.template.layer != cj.template.layer:
                continue
            if ci.anchor.anchor_id == cj.anchor.anchor_id:
                model.add(x[i] + x[j] <= 1)
                continue
            conflict = False
            for u in scenarios:
                ri = realize_instances_for_scenario(
                    ci.instances, geometry, u, repeat_pitch_mm=process_profile.repeat_pitch_mm
                )
                rj = realize_instances_for_scenario(
                    cj.instances, geometry, u, repeat_pitch_mm=process_profile.repeat_pitch_mm
                )
                if not ri or not rj:
                    continue
                pi = unary_union([_poly_to_shapely(x.polygon) for x in ri])
                pj = unary_union([_poly_to_shapely(x.polygon) for x in rj])
                if pi.intersection(pj).area > overlap_area_tol or (
                    clearance > 0 and pi.distance(pj) < clearance - dist_tol
                ):
                    conflict = True
                    break
            if conflict:
                model.add(x[i] + x[j] <= 1)

    # Copy bounds per field
    locked_counts = {f: sum(1 for li in locked_insts if li.type == f) for f in req_fields}
    for rb in process_profile.repetition_bounds:
        if rb.field not in locked_counts:
            continue
        contributing = [x[i] for i, c in enumerate(candidates) if rb.field in c.template.fields]
        total_expr = locked_counts[rb.field] + sum(contributing)
        model.add(total_expr >= rb.min_copies)
        model.add(total_expr <= rb.max_copies)

    # Per-layer area caps (strictly separate per layer — never pool across layers)
    for l_key, limit_mm2 in process_profile.area_limits_mm2.items():
        limit_int = math.floor(round(limit_mm2 * _AREA_SCALE, 6))
        layer_terms = [
            c.area_int * x[i] for i, c in enumerate(candidates) if c.template.layer.value == l_key
        ]
        if layer_terms:
            model.add(sum(layer_terms) <= limit_int)

    locked_cache = _PieceEvaluatorCache(
        geometry, locked_insts, scenarios, req_fields, process_profile
    )

    cand_realized_polys: dict[tuple[str, int, FieldType], list[Polygon]] = {}
    for u in scenarios:
        for idx, cand in enumerate(candidates):
            r_sub = realize_instances_for_scenario(
                cand.instances, geometry, u, repeat_pitch_mm=process_profile.repeat_pitch_mm
            )
            for sub in r_sub:
                poly = _poly_to_shapely(sub.polygon)
                if clearance > 0:
                    poly = poly.buffer(
                        clearance, cap_style="square", join_style="mitre", mitre_limit=10.0
                    )
                cand_realized_polys.setdefault((u.scenario_id, idx, sub.type), []).append(poly)

    has_seam_loss = (
        geometry.default_loss_band > 0.0
        or any(u.seam_loss_band > 0.0 for u in scenarios)
        or any(s.kerf_width > 0.0 or s.uncertainty_band > 0.0 for s in geometry.seam_polylines)
    )
    seam_cells = {s.seam_id: (s.cell_a, s.cell_b) for s in geometry.seam_polylines}

    retained_poly_cache: dict[tuple[str, tuple[str, ...], tuple[str, ...]], object] = {}
    field_y_cache: dict[
        tuple[str, tuple[str, ...], tuple[str, ...], FieldType], int | cp_model.IntVar
    ] = {}
    piece_z_cache: dict[tuple[str, tuple[str, ...], tuple[str, ...]], int | cp_model.IntVar] = {}

    def _rel_cuts(cells: tuple[str, ...], cut_ids: tuple[str, ...]) -> tuple[str, ...]:
        if not has_seam_loss:
            return ()
        cset = set(cells)
        return tuple(
            sid
            for sid in cut_ids
            if sid not in seam_cells or seam_cells[sid][0] in cset or seam_cells[sid][1] in cset
        )

    def _get_retained(sid: str, cells: tuple[str, ...], rel: tuple[str, ...]) -> object:
        key = (sid, cells, rel)
        if key not in retained_poly_cache:
            u = next(sc for sc in scenarios if sc.scenario_id == sid)
            retained_poly_cache[key] = build_retained_polygon(
                geometry, cells, rel, extra_seam_loss_mm=u.seam_loss_band
            )
        return retained_poly_cache[key]

    def _get_field_y(
        sid: str, cells: tuple[str, ...], cut_ids: tuple[str, ...], ftype: FieldType
    ) -> int | cp_model.IntVar:
        rel = _rel_cuts(cells, cut_ids)
        key = (sid, cells, rel, ftype)
        if key in field_y_cache:
            return field_y_cache[key]

        locked_comp = locked_cache.eval_piece(sid, cells, rel, ComponentRole.OUTGOING)
        if any(
            fo.field == ftype and fo.state.value == "PRESERVED" for fo in locked_comp.field_outcomes
        ):
            field_y_cache[key] = 1
            return 1

        ret_poly = _get_retained(sid, cells, rel)
        elig: list[int] = []
        for idx in range(len(candidates)):
            sub_polys = cand_realized_polys.get((sid, idx, ftype), [])
            # Use exact same _is_covered tolerance as containment.py / audit.py!
            if any(_is_covered(ret_poly, sp, geometry_unit=geometry.unit) for sp in sub_polys):  # type: ignore[arg-type]
                elig.append(idx)

        if not elig:
            field_y_cache[key] = 0
            return 0

        y_var = model.new_bool_var(f"y_{sid}_{''.join(cells)}_{ftype.value}")
        for idx in elig:
            model.add(y_var >= x[idx])
        model.add(y_var <= sum(x[idx] for idx in elig))
        field_y_cache[key] = y_var
        return y_var

    def _get_piece_z(
        sid: str, cells: tuple[str, ...], cut_ids: tuple[str, ...]
    ) -> int | cp_model.IntVar:
        rel = _rel_cuts(cells, cut_ids)
        key = (sid, cells, rel)
        if key in piece_z_cache:
            return piece_z_cache[key]

        ys = [_get_field_y(sid, cells, cut_ids, ft) for ft in req_fields]
        if any(v == 0 for v in ys if isinstance(v, int)):
            piece_z_cache[key] = 0
            return 0
        var_ys = [v for v in ys if not isinstance(v, int)]
        if not var_ys:
            piece_z_cache[key] = 1
            return 1
        if len(var_ys) == 1:
            piece_z_cache[key] = var_ys[0]
            return var_ys[0]

        z_var = model.new_bool_var(f"z_{sid}_{''.join(cells)}")
        for yv in var_ys:
            model.add(z_var <= yv)
        model.add(z_var >= sum(var_ys) - len(var_ys) + 1)
        piece_z_cache[key] = z_var
        return z_var

    def _conjunction(name: str, items: Sequence[int | cp_model.IntVar]) -> int | cp_model.IntVar:
        if any(v == 0 for v in items if isinstance(v, int)):
            return 0
        vars_only = [v for v in items if not isinstance(v, int)]
        if not vars_only:
            return 1
        if len(vars_only) == 1:
            return vars_only[0]
        c_var = model.new_bool_var(name)
        for v in vars_only:
            model.add(c_var <= v)
        model.add(c_var >= sum(vars_only) - len(vars_only) + 1)
        return c_var

    out_stable_vars: list[int | cp_model.IntVar] = []
    joint_stable_vars: list[int | cp_model.IntVar] = []
    joint_by_scenario: dict[str, list[int | cp_model.IntVar]] = {
        u.scenario_id: [] for u in scenarios
    }
    batch_stable_vars: list[int | cp_model.IntVar] = []
    exp_stable_vars: list[int | cp_model.IntVar] = []

    for ev in ev_list:
        out_per_u = [
            _get_piece_z(u.scenario_id, ev.outgoing_cells, ev.cut_seam_ids) for u in scenarios
        ]
        out_s = _conjunction(f"outS_{ev.event_id}", out_per_u)
        out_stable_vars.append(out_s)

        j_per_u: list[int | cp_model.IntVar] = []
        for u in scenarios:
            pieces_u = [
                _get_piece_z(u.scenario_id, ev.outgoing_cells, ev.cut_seam_ids),
                *(_get_piece_z(u.scenario_id, sc, ev.cut_seam_ids) for sc in ev.stock_components),
            ]
            j_eu = _conjunction(f"j_{ev.event_id}_{u.scenario_id}", pieces_u)
            j_per_u.append(j_eu)
            joint_by_scenario[u.scenario_id].append(j_eu)
        h_e = _conjunction(f"h_{ev.event_id}", j_per_u)
        joint_stable_vars.append(h_e)

        if FieldType.BATCH in req_fields:
            b_u = [
                _get_field_y(u.scenario_id, ev.outgoing_cells, ev.cut_seam_ids, FieldType.BATCH)
                for u in scenarios
            ]
            batch_stable_vars.append(_conjunction(f"bS_{ev.event_id}", b_u))
        if FieldType.EXPIRY in req_fields:
            e_u = [
                _get_field_y(u.scenario_id, ev.outgoing_cells, ev.cut_seam_ids, FieldType.EXPIRY)
                for u in scenarios
            ]
            exp_stable_vars.append(_conjunction(f"eS_{ev.event_id}", e_u))

    singleton_indices = [i for i, e in enumerate(ev_list) if len(e.outgoing_cells) == 1]
    pair_indices = [i for i, e in enumerate(ev_list) if len(e.outgoing_cells) == 2]

    # Baseline floor protections (Report p. 17)
    if enforce_baseline_floors:
        floors = plan.baseline_floors
        if floors.protect_outgoing_overall:
            base_out_w = sum(
                w_ints[i] for i, e in enumerate(ev_list) if base_out_map.get(e.event_id, False)
            )
            model.add(
                sum(w_ints[i] * out_stable_vars[i] for i in range(len(ev_list))) >= base_out_w
            )
        if floors.protect_singletons and singleton_indices:
            model.add(
                sum(out_stable_vars[i] for i in singleton_indices)
                >= (base_summary.singleton_successes or 0)
            )
        if floors.protect_pairs and pair_indices:
            model.add(
                sum(out_stable_vars[i] for i in pair_indices) >= (base_summary.pair_successes or 0)
            )
        if floors.protect_batch_and_expiry:
            if batch_stable_vars:
                model.add(sum(batch_stable_vars) >= base_field_stable[FieldType.BATCH])
            if exp_stable_vars:
                model.add(sum(exp_stable_vars) >= base_field_stable[FieldType.EXPIRY])
        if floors.protect_joint:
            base_joint_w = sum(
                w_ints[i] for i, e in enumerate(ev_list) if base_joint_map.get(e.event_id, False)
            )
            model.add(
                sum(w_ints[i] * joint_stable_vars[i] for i in range(len(ev_list))) >= base_joint_w
            )
        if floors.pin_prior_successes:
            for i, e in enumerate(ev_list):
                if base_out_map.get(e.event_id, False):
                    model.add(out_stable_vars[i] == 1)
                if base_joint_map.get(e.event_id, False):
                    model.add(joint_stable_vars[i] == 1)
        pinned_set = set(floors.pinned_event_ids)
        for i, e in enumerate(ev_list):
            if e.event_id in pinned_set:
                model.add(joint_stable_vars[i] == 1)

    total_w = sum(w_ints)
    if min_joint_target_fraction is not None:
        t_frac = Fraction(str(float(min_joint_target_fraction)))
        req_w = (t_frac.numerator * total_w + t_frac.denominator - 1) // t_frac.denominator
        model.add(sum(w_ints[i] * joint_stable_vars[i] for i in range(len(ev_list))) >= req_w)

    if min_outgoing_target_fraction is not None:
        t_out_frac = Fraction(str(float(min_outgoing_target_fraction)))
        req_out_w = (
            t_out_frac.numerator * total_w + t_out_frac.denominator - 1
        ) // t_out_frac.denominator
        model.add(sum(w_ints[i] * out_stable_vars[i] for i in range(len(ev_list))) >= req_out_w)

    if min_singleton_target_fraction is not None and singleton_indices:
        t_s_frac = Fraction(str(float(min_singleton_target_fraction)))
        n_sing = len(singleton_indices)
        req_s = (t_s_frac.numerator * n_sing + t_s_frac.denominator - 1) // t_s_frac.denominator
        model.add(sum(out_stable_vars[i] for i in singleton_indices) >= req_s)

    joint_obj_expr = sum(w_ints[i] * joint_stable_vars[i] for i in range(len(ev_list)))
    out_obj_expr = sum(w_ints[i] * out_stable_vars[i] for i in range(len(ev_list)))
    small_qty_expr = sum(out_stable_vars[i] for i in singleton_indices) * max(
        1, len(pair_indices)
    ) + sum(out_stable_vars[i] for i in pair_indices) * max(1, len(singleton_indices))
    stay_original_expr = sum(
        (1 if candidates[i].is_original_site else -1) * x[i] for i in range(len(candidates))
    )
    total_area_expr = sum(candidates[i].area_int * x[i] for i in range(len(candidates)))

    stages: list[tuple[str, object, bool]] = []
    if minimize_extra_area_first or objective_mode == ObjectiveMode.MINIMUM_BUDGET:
        stages.append(("min_area", total_area_expr, False))
        stages.append(("min_copies", sum(x), False))
        stages.append(("max_joint", joint_obj_expr, True))
        stages.append(("max_out", out_obj_expr, True))
        stages.append(("stay_orig", stay_original_expr, True))
    elif objective_mode == ObjectiveMode.STABLE_OUTGOING:
        stages.append(("primary_out", out_obj_expr, True))
        stages.append(("sec_joint", joint_obj_expr, True))
        stages.append(("stay_orig", stay_original_expr, True))
    elif objective_mode == ObjectiveMode.SMALL_QUANTITIES:
        stages.append(("primary_small", small_qty_expr, True))
        stages.append(("sec_joint", joint_obj_expr, True))
        stages.append(("sec_out", out_obj_expr, True))
        stages.append(("stay_orig", stay_original_expr, True))
    elif objective_mode == ObjectiveMode.WORST_SCENARIO:
        t_var = model.new_int_var(0, total_w, "worst_scenario_t")
        for u in scenarios:
            u_vars = joint_by_scenario[u.scenario_id]
            model.add(t_var <= sum(w_ints[i] * u_vars[i] for i in range(len(ev_list))))
        stages.append(("primary_worst_u", t_var, True))
        stages.append(("sec_joint", joint_obj_expr, True))
        stages.append(("sec_out", out_obj_expr, True))
        stages.append(("stay_orig", stay_original_expr, True))
    elif objective_mode == ObjectiveMode.WEAKEST_SIZE:
        strata: dict[int, list[int]] = defaultdict(list)
        for i, ev in enumerate(ev_list):
            strata[len(ev.outgoing_cells)].append(i)
        lcm_sz = 1
        for idxs in strata.values():
            lcm_sz = math.lcm(lcm_sz, len(idxs))
        t_var = model.new_int_var(0, lcm_sz, "weakest_size_t")
        for idxs in strata.values():
            scale = lcm_sz // len(idxs)
            model.add(t_var <= scale * sum(joint_stable_vars[i] for i in idxs))
        stages.append(("primary_weakest", t_var, True))
        stages.append(("sec_joint", joint_obj_expr, True))
        stages.append(("sec_out", out_obj_expr, True))
        stages.append(("stay_orig", stay_original_expr, True))
    elif objective_mode == ObjectiveMode.STABLE_JOINT:
        stages.append(("primary_joint", joint_obj_expr, True))
        stages.append(("sec_out", out_obj_expr, True))
        stages.append(("stay_orig", stay_original_expr, True))
    else:
        raise ValueError(f"Unsupported ObjectiveMode: {objective_mode!r}")

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    total_budget_s = (
        time_limit_override_s
        if time_limit_override_s is not None
        else plan.limits.solver_time_limit_s
    )
    per_stage_limit = max(0.25, total_budget_s / len(stages))

    final_status = SolverProofStatus.UNKNOWN
    best_x_vals: list[int] | None = None

    for _, expr, is_max in stages:
        if is_max:
            model.maximize(expr)  # type: ignore[arg-type]
        else:
            model.minimize(expr)  # type: ignore[arg-type]
        solver.parameters.max_time_in_seconds = per_stage_limit
        raw = solver.solve(model)
        st = _map_cpsat_status(raw)
        if st in (SolverProofStatus.INFEASIBLE, SolverProofStatus.MODEL_INVALID):
            final_status = st
            break
        if st in (SolverProofStatus.OPTIMAL, SolverProofStatus.FEASIBLE):
            best_x_vals = [solver.value(v) for v in x]
            final_status = (
                st if final_status != SolverProofStatus.FEASIBLE else SolverProofStatus.FEASIBLE
            )
            if st == SolverProofStatus.OPTIMAL:
                opt_int = round(solver.objective_value)
                model.add(expr == opt_int)  # type: ignore[arg-type]
            else:
                break
        else:
            break

    elapsed = time.perf_counter() - t0
    if best_x_vals is None:
        return final_status, [], elapsed

    selected: list[Instance] = list(locked_insts)
    for idx, val in enumerate(best_x_vals):
        if val == 1:
            selected.extend(candidates[idx].instances)

    # Exact post-solve Fraction guard for weighted floors & targets (guards fallback denominator rounding)
    if (
        enforce_baseline_floors
        or min_joint_target_fraction is not None
        or min_outgoing_target_fraction is not None
    ):
        sel_cache = _PieceEvaluatorCache(geometry, selected, scenarios, req_fields, process_profile)
        _, sel_out_map, sel_joint_map, _ = _summarize_population(
            PopulationProfile.ALL_CONNECTED, ev_list, weights, scenarios, sel_cache
        )
        base_out_exact, total_exact = exact_weighted_score(ev_list, weights, base_out_map)
        sel_out_exact, _ = exact_weighted_score(ev_list, weights, sel_out_map)
        base_joint_exact, _ = exact_weighted_score(ev_list, weights, base_joint_map)
        sel_joint_exact, _ = exact_weighted_score(ev_list, weights, sel_joint_map)
        if enforce_baseline_floors:
            if plan.baseline_floors.protect_outgoing_overall and sel_out_exact < base_out_exact:
                return SolverProofStatus.INFEASIBLE, [], elapsed
            if plan.baseline_floors.protect_joint and sel_joint_exact < base_joint_exact:
                return SolverProofStatus.INFEASIBLE, [], elapsed
        if (
            min_joint_target_fraction is not None
            and sel_joint_exact < Fraction(str(float(min_joint_target_fraction))) * total_exact
        ):
            return SolverProofStatus.INFEASIBLE, [], elapsed
        if (
            min_outgoing_target_fraction is not None
            and sel_out_exact < Fraction(str(float(min_outgoing_target_fraction))) * total_exact
        ):
            return SolverProofStatus.INFEASIBLE, [], elapsed

    return final_status, selected, elapsed


def _validate_profile_units(process_profile: ProcessProfile, geometry_unit: GeometryUnit) -> None:
    """Reject non-zero physical profile constraints on uncalibrated ('px', 'normalized') geometries."""
    if process_profile.clearance_um < 0:
        raise ValueError(f"clearance_um must be >= 0, got {process_profile.clearance_um!r}")
    to_geometry_units(process_profile.clearance_um, "um", geometry_unit, field_name="clearance_um")
    if process_profile.repeat_pitch_mm is not None:
        if (
            not math.isfinite(process_profile.repeat_pitch_mm)
            or process_profile.repeat_pitch_mm <= 0.0
        ):
            raise ValueError(
                f"repeat_pitch_mm must be finite and > 0, got {process_profile.repeat_pitch_mm!r}"
            )
        to_geometry_units(
            process_profile.repeat_pitch_mm, "mm", geometry_unit, field_name="repeat_pitch_mm"
        )
    for tpl in process_profile.text_templates:
        to_geometry_units(tpl.width, tpl.unit, geometry_unit, field_name="template.width")
        to_geometry_units(tpl.height, tpl.unit, geometry_unit, field_name="template.height")
    for lo in process_profile.layer_offsets:
        for val in (*lo.dx_offsets, *lo.dy_offsets):
            to_geometry_units(val, lo.unit, geometry_unit, field_name="layer_offset")
    if (
        process_profile.anchors
        or process_profile.reserved_fixtures
        or any(process_profile.printable_masks.values())
    ):
        to_geometry_units(
            1.0, process_profile.unit, geometry_unit, field_name="process_profile.unit"
        )
    if process_profile.area_limits_mm2 and geometry_unit not in ("mm", "um"):
        raise ValueError(
            f"Cannot enforce physical area_limits_mm2 on uncalibrated geometry unit {geometry_unit!r}"
        )


def _ensure_evidence_and_digest(
    request: OptimizeRequest | BudgetRequest,
    required_ops: set[str],
) -> None:
    """Enforce master consistency, unit compatibility, EvidenceLevel gating, and fresh audit_digest match."""
    _validate_plan_inputs(request.plan)
    _validate_profile_units(request.process_profile, request.geometry.unit)
    check_master_consistency(request.instances)

    permitted = allowed_operations(request.revision.evidence_level)
    if not (permitted & required_ops):
        raise ValueError(
            f"Operation withheld at evidence_level={request.revision.evidence_level.value!r} "
            f"(requires one of {sorted(required_ops)})"
        )

    baseline_audit = run_audit(
        AuditRequest(
            revision=request.revision,
            geometry=request.geometry,
            instances=request.instances,
            process_profile=request.process_profile,
            plan=request.plan,
        )
    )
    valid_digests = {baseline_audit.bundle.bundle_digest, baseline_audit.event_manifest_digest}
    if request.audit_digest not in valid_digests:
        raise ValueError(
            f"Stale or mismatched audit_digest {request.audit_digest!r}; "
            f"expected current baseline digest {baseline_audit.bundle.bundle_digest!r}"
        )


def _primary_pop_summary(bundle_pops: dict[PopulationProfile, object]) -> object:
    for key in (
        PopulationProfile.ALL_CONNECTED,
        PopulationProfile.RECTANGULAR,
        PopulationProfile.CONNECTED_STOCK,
    ):
        if key in bundle_pops:
            return bundle_pops[key]
    return next(iter(bundle_pops.values()))


def _scarcity_caps_for_profile(
    geometry: StripGeometry,
    instances: Sequence[Instance],
    process_profile: ProcessProfile,
    required_fields: Sequence[FieldType],
) -> dict[FieldType, int]:
    caps_by_field = {rb.field: rb.max_copies for rb in process_profile.repetition_bounds}
    n_cells = len(geometry.cells)
    for f in required_fields:
        caps_by_field.setdefault(f, n_cells)
    if process_profile.repeat_pitch_mm is not None and process_profile.repeat_pitch_mm > 0.0:
        repeating_fields: set[FieldType] = set()
        for tpl in process_profile.text_templates:
            if tpl.layer == LayerType.REPEATING_FOIL:
                repeating_fields.update(tpl.fields)
        for inst in instances:
            if inst.review_state != ReviewState.REJECTED and inst.layer == LayerType.REPEATING_FOIL:
                repeating_fields.add(inst.type)
        for f in repeating_fields:
            if f in caps_by_field and caps_by_field[f] >= 1:
                caps_by_field[f] = max(caps_by_field[f], n_cells)
    return caps_by_field


def run_optimize(request: OptimizeRequest) -> OptimizeResponse:
    """Execute POST /optimize with evidence/digest checks, scarcity bound, CP-SAT, and independent verification."""
    _ensure_evidence_and_digest(request, {"optimize_process", "illustrative_optimize"})
    events, event_weights = _resolve_frozen_events_and_weights(request.geometry, request.plan)

    caps_by_field = _scarcity_caps_for_profile(
        request.geometry,
        request.instances,
        request.process_profile,
        request.plan.required_fields,
    )

    pos_pairs = [(e, w) for e, w in zip(events, event_weights, strict=True) if w > 0.0]
    if not pos_pairs:
        raise ValueError("Sum of event weights must be finite and strictly positive")
    scarcity_events = [e for e, _ in pos_pairs]
    scarcity_weights = [w for _, w in pos_pairs]

    s_bound = compute_scarcity_bound(
        geometry=request.geometry,
        max_copies_by_field=caps_by_field,
        events=scarcity_events,
        weights=scarcity_weights,
        target_joint_fraction=request.plan.target_joint_fraction,
    )
    obj = request.objective_override or request.plan.objective_mode

    if s_bound.max_joint_events_by_count == 0 and obj == ObjectiveMode.STABLE_JOINT:
        return OptimizeResponse(
            solver_status=SolverProofStatus.INFEASIBLE,
            elapsed_s=0.0,
            independent_check_passed=True,
            scarcity_bound=s_bound,
            selected_instances=list(request.instances),
            failure_reason=s_bound.explanation,
        )

    status, selected_insts, elapsed = _solve_field_cpsat_core(
        geometry=request.geometry,
        baseline_instances=request.instances,
        process_profile=request.process_profile,
        plan=request.plan,
        objective_mode=obj,
        events=events,
        event_weights=event_weights,
        allow_relocation=request.allow_relocation,
        enforce_baseline_floors=True,
    )

    if status not in (SolverProofStatus.OPTIMAL, SolverProofStatus.FEASIBLE) or not selected_insts:
        return OptimizeResponse(
            solver_status=status,
            elapsed_s=elapsed,
            independent_check_passed=False,
            scarcity_bound=s_bound,
            failure_reason=f"Solver finished with status {status.value}",
        )

    cand_audit = run_audit(
        AuditRequest(
            revision=request.revision,
            geometry=request.geometry,
            instances=selected_insts,
            process_profile=request.process_profile,
            plan=request.plan,
        )
    )
    primary_sum = _primary_pop_summary(cand_audit.bundle.population_summary)

    verify_candidate_independently(
        geometry=request.geometry,
        selected_instances=selected_insts,
        process_profile=request.process_profile,
        plan=request.plan,
        claimed_outgoing_successes=primary_sum.outgoing_successes,  # type: ignore[attr-defined]
        claimed_joint_successes=primary_sum.joint_successes,  # type: ignore[attr-defined]
        baseline_instances=request.instances,
        events=events,
        event_weights=event_weights,
    )

    base_snap = DesignSnapshot(
        design_label="baseline",
        revision=request.revision,
        geometry=request.geometry,
        instances=list(request.instances),
        process_profile=request.process_profile,
    )
    chosen_cells = "".join(
        sorted(
            {
                i.cell_hint
                for i in selected_insts
                if i.cell_hint and i.permission != PlacementPermission.LOCKED
            }
        )
    )
    cand_snap = DesignSnapshot(
        design_label=chosen_cells or "candidate",
        revision=request.revision,
        geometry=request.geometry,
        instances=selected_insts,
        process_profile=request.process_profile,
    )
    delta = compute_design_delta(
        base_snap, cand_snap, request.plan, events=events, event_weights=event_weights
    )
    if not delta.accepted_under_floors:
        return OptimizeResponse(
            solver_status=SolverProofStatus.INFEASIBLE,
            elapsed_s=elapsed,
            independent_check_passed=False,
            scarcity_bound=s_bound,
            delta=delta,
            failure_reason="; ".join(delta.rejection_reasons),
        )

    final_bundle = cand_audit.bundle.model_copy(
        update={
            "scarcity_bound": s_bound,
            "solver_proof_status": status,
            "solver_elapsed_s": elapsed,
            "independent_check_passed": True,
            "deltas": [delta],
        }
    )

    return OptimizeResponse(
        solver_status=status,
        elapsed_s=elapsed,
        independent_check_passed=True,
        scarcity_bound=s_bound,
        selected_instances=selected_insts,
        delta=delta,
        bundle=final_bundle,
    )


def _compute_used_area_by_layer(
    selected_insts: Sequence[Instance],
    templates: Sequence[TextTemplate],
    *,
    geometry_unit: GeometryUnit = "mm",
) -> tuple[int, dict[str, float]]:
    """Compute exact per-layer movable template area and block count without cross-layer pooling (Report p. 15)."""
    movable = [
        i
        for i in selected_insts
        if i.review_state != ReviewState.REJECTED and i.permission != PlacementPermission.LOCKED
    ]
    grouped: dict[tuple[LayerType, str], list[Instance]] = defaultdict(list)
    for inst in movable:
        gkey = inst.semantic_group or f"single:{inst.instance_id}"
        grouped[(inst.layer, gkey)].append(inst)

    area_by_layer: dict[str, float] = defaultdict(float)
    for (layer, gkey), members in grouped.items():
        fields_set = frozenset(m.type.value for m in members)
        matched: TextTemplate | None = None
        if not gkey.startswith("single:"):
            for tpl in templates:
                if tpl.layer == layer and tpl.template_id in gkey:
                    matched = tpl
                    break
        if matched is None:
            for tpl in templates:
                if tpl.layer == layer and frozenset(f.value for f in tpl.fields) == fields_set:
                    matched = tpl
                    break
        if matched is not None:
            area_by_layer[layer.value] += matched.allocated_area_mm2
        else:
            if geometry_unit not in ("mm", "um"):
                raise ValueError(
                    f"Cannot convert uncalibrated polygon area in {geometry_unit!r} into mm^2"
                )
            area_scale = _unit_scale(geometry_unit) ** 2
            area_by_layer[layer.value] += (
                sum(_poly_to_shapely(m.polygon).area for m in members) / area_scale
            )

    return len(grouped), dict(area_by_layer)


def run_budget(request: BudgetRequest) -> BudgetResponse:
    """Execute POST /budget: evidence/digest gate, scarcity + bipartite bounds, per-layer Pareto frontier."""
    _ensure_evidence_and_digest(request, {"physical_budget", "illustrative_budget"})
    events, event_weights = _resolve_frozen_events_and_weights(request.geometry, request.plan)

    base_caps = _scarcity_caps_for_profile(
        request.geometry,
        request.instances,
        request.process_profile,
        request.plan.required_fields,
    )

    pos_pairs = [(e, w) for e, w in zip(events, event_weights, strict=True) if w > 0.0]
    if not pos_pairs:
        raise ValueError("Sum of event weights must be finite and strictly positive")
    scarcity_events = [e for e, _ in pos_pairs]
    scarcity_weights = [w for _, w in pos_pairs]

    s_bound = compute_scarcity_bound(
        geometry=request.geometry,
        max_copies_by_field=base_caps,
        events=scarcity_events,
        weights=scarcity_weights,
        target_joint_fraction=request.target_joint_fraction,
    )
    m_bound = compute_bipartite_singleton_bound(
        request.geometry,
        request.process_profile.anchors,
        profile_unit=request.process_profile.unit,
    )

    if request.target_joint_fraction >= 1.0 and m_bound.unmatched_cell_ids:
        return BudgetResponse(
            scarcity_bound=s_bound,
            frontier=[],
            assumptions=[
                "Existing approved anchor sites and templates held fixed; only copy/area caps relaxed."
            ],
            diagnostic_message=(
                f"Target {request.target_joint_fraction * 100:.1f}% is impossible due to blocked sites: "
                f"only {m_bound.max_matched_singletons}/{m_bound.total_singletons} pockets have eligible slots "
                f"(omitted pockets: {list(m_bound.unmatched_cell_ids)})."
            ),
        )

    base_movable = [
        i
        for i in request.instances
        if i.review_state != ReviewState.REJECTED and i.permission != PlacementPermission.LOCKED
    ]
    base_groups = _group_baseline_movable(
        base_movable,
        request.process_profile.anchors,
        geometry_unit=request.geometry.unit,
        profile_unit=request.process_profile.unit,
        text_templates=request.process_profile.text_templates,
    )
    base_block_count = len(base_groups)

    # Per-step template area relaxation per layer (never cross-layer pooled):
    # sum of max allocated area per distinct template field-set on that layer so
    # multi-template layers (e.g. independent NAME + STRENGTH on registered_artwork)
    # can add +1 copy of each field per budget step while single-packet layers stay identical.
    tpl_area_by_layer_fieldset: dict[tuple[str, frozenset[FieldType]], float] = {}
    for tpl in request.process_profile.text_templates:
        key = (tpl.layer.value, frozenset(tpl.fields))
        tpl_area_by_layer_fieldset[key] = max(
            tpl_area_by_layer_fieldset.get(key, 0.0), tpl.allocated_area_mm2
        )
    step_area_by_layer: dict[str, float] = defaultdict(float)
    for (lk, _), area_mm2 in tpl_area_by_layer_fieldset.items():
        step_area_by_layer[lk] += area_mm2

    # Compute true baseline area per layer (from area_limits_mm2 if set, else actual baseline movable usage)
    _, actual_base_area_by_layer = _compute_used_area_by_layer(
        base_movable, request.process_profile.text_templates, geometry_unit=request.geometry.unit
    )
    base_allowance_by_layer: dict[str, float] = {
        lk: request.process_profile.area_limits_mm2.get(lk, actual_base_area_by_layer.get(lk, 0.0))
        for lk in (set(request.process_profile.area_limits_mm2) | set(step_area_by_layer))
    }

    capped_max_extra = min(
        request.max_extra_copies,
        MAX_BUDGET_EXTRA_COPIES,
        max(0, len(request.process_profile.anchors)),
    )
    per_step_time_s = max(
        0.5, request.plan.limits.solver_time_limit_s / max(1, capped_max_extra + 1)
    )

    frontier: list[BudgetFrontierPoint] = []
    best_joint_so_far = -1.0
    best_out_so_far = -1.0

    for extra in range(capped_max_extra + 1):
        relaxed_rbs = [
            RepetitionBounds(
                field=rb.field,
                min_copies=rb.min_copies,
                max_copies=rb.max_copies
                + (
                    extra
                    if any(rb.field in t.fields for t in request.process_profile.text_templates)
                    else 0
                ),
            )
            for rb in request.process_profile.repetition_bounds
        ]
        relaxed_areas = {
            lk: lim + extra * step_area_by_layer.get(lk, 0.0)
            for lk, lim in request.process_profile.area_limits_mm2.items()
        }
        relaxed_prof = request.process_profile.model_copy(
            update={"repetition_bounds": relaxed_rbs, "area_limits_mm2": relaxed_areas}
        )

        st, sel_insts, _ = _solve_field_cpsat_core(
            geometry=request.geometry,
            baseline_instances=request.instances,
            process_profile=relaxed_prof,
            plan=request.plan,
            objective_mode=ObjectiveMode.STABLE_JOINT,
            events=events,
            event_weights=event_weights,
            allow_relocation=request.allow_relocation,
            enforce_baseline_floors=True,
            min_joint_target_fraction=request.target_joint_fraction,
            min_outgoing_target_fraction=request.plan.target_outgoing_fraction,
            time_limit_override_s=per_step_time_s,
        )
        if st not in (SolverProofStatus.OPTIMAL, SolverProofStatus.FEASIBLE) or not sel_insts:
            continue

        aud = run_audit(
            AuditRequest(
                revision=request.revision,
                geometry=request.geometry,
                instances=sel_insts,
                process_profile=relaxed_prof,
                plan=request.plan,
            )
        )
        primary = _primary_pop_summary(aud.bundle.population_summary)
        verify_candidate_independently(
            geometry=request.geometry,
            selected_instances=sel_insts,
            process_profile=relaxed_prof,
            plan=request.plan,
            claimed_outgoing_successes=primary.outgoing_successes,  # type: ignore[attr-defined]
            claimed_joint_successes=primary.joint_successes,  # type: ignore[attr-defined]
            baseline_instances=request.instances,
            events=events,
            event_weights=event_weights,
        )

        j_frac = primary.joint_metrics.stable  # type: ignore[attr-defined]
        o_frac = primary.outgoing_metrics.stable  # type: ignore[attr-defined]
        if j_frac > best_joint_so_far + 1e-9 or o_frac > best_out_so_far + 1e-9:
            best_joint_so_far = max(best_joint_so_far, j_frac)
            best_out_so_far = max(best_out_so_far, o_frac)

            used_blocks, used_area_by_layer = _compute_used_area_by_layer(
                sel_insts,
                request.process_profile.text_templates,
                geometry_unit=request.geometry.unit,
            )
            extra_blocks = max(0, used_blocks - base_block_count)
            # Per-layer extra area: static artwork slack can NEVER pay a coder-area deficit (Report p. 15)
            extra_area = sum(
                max(0.0, used_mm2 - base_allowance_by_layer.get(lk, 0.0))
                for lk, used_mm2 in used_area_by_layer.items()
            )

            movable_sel = [i for i in sel_insts if i.permission != PlacementPermission.LOCKED]
            sel_cells = sorted({i.cell_hint for i in movable_sel if i.cell_hint})
            frontier.append(
                BudgetFrontierPoint(
                    extra_copies=extra_blocks,
                    extra_area_mm2=extra_area,
                    achieved_joint_fraction=j_frac,
                    achieved_outgoing_fraction=o_frac,
                    solver_status=st,
                    selected_cells=sel_cells,
                )
            )

    if frontier:
        msg = (
            f"Minimum feasible addition requires +{frontier[0].extra_copies} template block(s) "
            f"(+{frontier[0].extra_area_mm2:.1f} mm^2) to reach {frontier[0].achieved_joint_fraction * 100:.2f}% joint coverage."
        )
    elif m_bound.unmatched_cell_ids:
        msg = (
            f"No feasible solution up to +{capped_max_extra} copies; "
            f"blocked sites omit pockets {list(m_bound.unmatched_cell_ids)}."
        )
    else:
        msg = f"No feasible solution reached {request.target_joint_fraction * 100:.1f}% within +{capped_max_extra} extra copies."

    return BudgetResponse(
        scarcity_bound=s_bound,
        frontier=frontier,
        assumptions=[
            "Approved template dimensions and anchor windows held fixed.",
            "Per-layer area allowances kept strictly separate (no cross-layer pooling).",
            "Baseline floor protections enforced across all frontier points.",
        ],
        diagnostic_message=msg,
    )
