from __future__ import annotations

import math
import random
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Literal, overload

from shapely.geometry import LineString, Polygon
from shapely.ops import linemerge, unary_union

from shared.schemas import (
    ExecutionMode,
    SeamPolyline,
    StripGeometry,
    WorkloadLimits,
)


class TopologyValidationError(ValueError):
    """Raised when a StripGeometry violates positive-length shared-edge topology rules."""


@dataclass(frozen=True)
class SeparationEventSpec:
    """Canonical directed separation event: outgoing piece D vs remaining stock pieces R_1..R_m."""

    event_id: str
    outgoing_cells: tuple[str, ...]
    stock_components: tuple[tuple[str, ...], ...]
    cut_seam_ids: tuple[str, ...]
    is_rectangular: bool = False


@dataclass(frozen=True)
class RejectedSelection:
    """Rejected candidate mask/selection with explicit deterministic rejection reason."""

    outgoing_cells: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class SampledEvent:
    """Stratified fallback sample entry with exact Horvitz-Thompson weight (Report p. 29)."""

    event: SeparationEventSpec
    weight: float
    inclusion_probability: float
    certainty: bool


@dataclass(frozen=True)
class CellGraph:
    """Validated cell adjacency and seam lookup structure for an arbitrary StripGeometry."""

    cell_ids: tuple[str, ...]
    id_to_index: dict[str, int]
    adj_indices: tuple[tuple[int, ...], ...]
    seams_by_pair: dict[tuple[int, int], SeamPolyline | None]
    pair_shared_lines: dict[tuple[int, int], LineString]
    exterior_boundary: object
    path_policy: str


def _to_shapely_poly(points: list[object]) -> Polygon:
    return Polygon([(p.x, p.y) for p in points])  # type: ignore[attr-defined]


def build_cell_graph(geometry: StripGeometry, eps: float | None = None) -> CellGraph:
    """Validate and construct the positive-length shared-edge cell graph (Report pp. 10, 22)."""
    scale = 1000.0 if geometry.unit == "um" else 1.0
    len_eps = eps if eps is not None else 1e-6 * scale
    area_eps = eps if eps is not None else 1e-6 * scale * scale

    cell_ids = tuple(c.cell_id for c in geometry.cells)
    id_to_index = {cid: idx for idx, cid in enumerate(cell_ids)}
    n = len(cell_ids)

    polys = [_to_shapely_poly(c.polygon.points) for c in geometry.cells]
    for cid, poly in zip(cell_ids, polys, strict=True):
        if not poly.is_valid or poly.area <= area_eps:
            raise TopologyValidationError(f"Cell {cid!r} has invalid or zero-area polygon")

    full_union = unary_union(polys)
    exterior_boundary = full_union.boundary

    seam_lookup: dict[tuple[int, int], SeamPolyline] = {}
    for seam in geometry.seam_polylines:
        ia, ib = id_to_index[seam.cell_a], id_to_index[seam.cell_b]
        key = (min(ia, ib), max(ia, ib))
        seam_lookup[key] = seam

    adj_sets: list[set[int]] = [set() for _ in range(n)]
    seams_by_pair: dict[tuple[int, int], SeamPolyline | None] = {}
    pair_shared_lines: dict[tuple[int, int], LineString] = {}

    if geometry.neighbor_pairs:
        candidate_pairs = [
            (min(id_to_index[a], id_to_index[b]), max(id_to_index[a], id_to_index[b]))
            for a, b in geometry.neighbor_pairs
        ]
    else:
        candidate_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    for i, j in candidate_pairs:
        inter = polys[i].boundary.intersection(polys[j].boundary)
        shared_len = inter.length
        if geometry.neighbor_pairs and shared_len <= len_eps:
            raise TopologyValidationError(
                f"Neighbor pair ({cell_ids[i]!r}, {cell_ids[j]!r}) has zero-length shared boundary "
                "(corner/diagonal contact cannot connect pieces)"
            )
        if shared_len > len_eps:
            adj_sets[i].add(j)
            adj_sets[j].add(i)
            key = (i, j)
            seam = seam_lookup.get(key)
            seams_by_pair[key] = seam
            if seam is not None:
                line = LineString([(p.x, p.y) for p in seam.points])
            elif isinstance(inter, LineString):
                line = inter
            else:
                merged = linemerge(inter)
                line = (
                    merged
                    if isinstance(merged, LineString)
                    else LineString(list(merged.geoms[0].coords))
                )
            pair_shared_lines[key] = line

    adj_indices = tuple(tuple(sorted(s)) for s in adj_sets)
    return CellGraph(
        cell_ids=cell_ids,
        id_to_index=id_to_index,
        adj_indices=adj_indices,
        seams_by_pair=seams_by_pair,
        pair_shared_lines=pair_shared_lines,
        exterior_boundary=exterior_boundary,
        path_policy=geometry.path_policy,
    )


def _connected_components_indices(
    adj: tuple[tuple[int, ...], ...], subset: set[int]
) -> list[tuple[int, ...]]:
    remaining = set(subset)
    comps: list[tuple[int, ...]] = []
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        comp = [start]
        q: deque[int] = deque([start])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v in remaining:
                    remaining.remove(v)
                    comp.append(v)
                    q.append(v)
        comps.append(tuple(sorted(comp)))
    comps.sort()
    return comps


def _validate_and_build_event(
    graph: CellGraph,
    selected_indices: tuple[int, ...],
    is_rectangular: bool = False,
) -> tuple[SeparationEventSpec | None, str | None]:
    n = len(graph.cell_ids)
    if not selected_indices:
        return None, "empty_selection"
    if len(selected_indices) >= n:
        return None, "intact_strip_excluded"

    sel_set = set(selected_indices)
    out_comps = _connected_components_indices(graph.adj_indices, sel_set)
    if len(out_comps) != 1:
        return None, "disconnected_selection"

    comp_set = set(range(n)) - sel_set
    stock_idx_comps = _connected_components_indices(graph.adj_indices, comp_set)

    cut_keys: list[tuple[int, int]] = []
    cut_seam_ids: list[str] = []
    cut_lines: list[LineString] = []

    for u in selected_indices:
        for v in graph.adj_indices[u]:
            if v not in sel_set:
                key = (min(u, v), max(u, v))
                cut_keys.append(key)
                seam = graph.seams_by_pair.get(key)
                if seam is not None:
                    if not seam.allowed:
                        return None, "forbidden_seam_crossed"
                    if not seam.exposed_access:
                        return None, "inaccessible_interface"
                    cut_seam_ids.append(seam.seam_id)
                else:
                    cut_seam_ids.append(f"seam-{graph.cell_ids[key[0]]}-{graph.cell_ids[key[1]]}")
                cut_lines.append(graph.pair_shared_lines[key])

    if graph.path_policy == "exterior_accessible" and cut_lines:
        merged_cut = linemerge(unary_union(cut_lines))
        geoms = [merged_cut] if isinstance(merged_cut, LineString) else list(merged_cut.geoms)
        for g in geoms:
            if not g.intersects(graph.exterior_boundary):
                return None, "inaccessible_interface"

    out_ids = tuple(graph.cell_ids[i] for i in sorted(selected_indices))
    stock_ids = tuple(tuple(graph.cell_ids[i] for i in comp) for comp in stock_idx_comps)
    event_id = (
        "evt-" + "_".join(out_ids)
        if max(len(c) for c in out_ids) > 1
        else "evt-" + "".join(out_ids)
    )

    return (
        SeparationEventSpec(
            event_id=event_id,
            outgoing_cells=out_ids,
            stock_components=stock_ids,
            cut_seam_ids=tuple(sorted(set(cut_seam_ids))),
            is_rectangular=is_rectangular,
        ),
        None,
    )


def evaluate_custom_selection(
    geometry: StripGeometry,
    outgoing_cell_ids: list[str] | tuple[str, ...],
) -> tuple[SeparationEventSpec | None, str | None]:
    """Validate a custom named pocket selection and return its event or rejection reason."""
    graph = build_cell_graph(geometry)
    unknown = [cid for cid in outgoing_cell_ids if cid not in graph.id_to_index]
    if unknown:
        return None, f"unknown_cells:{','.join(unknown)}"
    indices = tuple(sorted({graph.id_to_index[cid] for cid in outgoing_cell_ids}))
    return _validate_and_build_event(graph, indices, is_rectangular=False)


def enumerate_rectangular_events(geometry: StripGeometry) -> list[SeparationEventSpec]:
    """Enumerate all valid proper row-interval x col-interval rectangular selections (Report p. 10)."""
    if geometry.grid_shape is None:
        return []
    graph = build_cell_graph(geometry)
    rows, cols = geometry.grid_shape.rows, geometry.grid_shape.cols
    rc_to_idx: dict[tuple[int, int], int] = {}
    for c in geometry.cells:
        if c.row is not None and c.col is not None:
            rc_to_idx[(c.row, c.col)] = graph.id_to_index[c.cell_id]

    events: list[SeparationEventSpec] = []
    seen: set[tuple[int, ...]] = set()
    for r0 in range(rows):
        for r1 in range(r0, rows):
            for c0 in range(cols):
                for c1 in range(c0, cols):
                    indices = tuple(
                        sorted(
                            rc_to_idx[(r, c)]
                            for r in range(r0, r1 + 1)
                            for c in range(c0, c1 + 1)
                            if (r, c) in rc_to_idx
                        )
                    )
                    if not indices or len(indices) == len(graph.cell_ids) or indices in seen:
                        continue
                    seen.add(indices)
                    ev, reason = _validate_and_build_event(graph, indices, is_rectangular=True)
                    if reason is None and ev is not None:
                        events.append(ev)
    events.sort(key=lambda e: (len(e.outgoing_cells), e.outgoing_cells))
    return events


@overload
def enumerate_connected_events(
    geometry: StripGeometry,
    *,
    max_events: int | None = None,
    return_rejected: Literal[False] = False,
) -> list[SeparationEventSpec]: ...


@overload
def enumerate_connected_events(
    geometry: StripGeometry,
    *,
    max_events: int | None = None,
    return_rejected: Literal[True],
) -> tuple[list[SeparationEventSpec], list[RejectedSelection]]: ...


def enumerate_connected_events(
    geometry: StripGeometry,
    *,
    max_events: int | None = None,
    return_rejected: bool = False,
) -> list[SeparationEventSpec] | tuple[list[SeparationEventSpec], list[RejectedSelection]]:
    """Enumerate connected proper selections via duplicate-free Redelmeier graph growth (Report p. 10)."""
    graph = build_cell_graph(geometry)
    n = len(graph.cell_ids)
    rect_sets = {e.outgoing_cells for e in enumerate_rectangular_events(geometry)}

    accepted: list[SeparationEventSpec] = []
    rejected: list[RejectedSelection] = []

    if max_events is not None and max_events <= 0:
        return (accepted, rejected) if return_rejected else accepted

    if max_events is None:
        def _grow(current: list[int], untried: list[int], excluded: set[int]) -> None:
            if 0 < len(current) < n:
                idx_tuple = tuple(sorted(current))
                out_ids = tuple(graph.cell_ids[i] for i in idx_tuple)
                ev, reason = _validate_and_build_event(
                    graph, idx_tuple, is_rectangular=(out_ids in rect_sets)
                )
                if reason is None and ev is not None:
                    accepted.append(ev)
                elif reason is not None:
                    rejected.append(RejectedSelection(outgoing_cells=out_ids, reason=reason))

            local_untried = list(untried)
            local_excluded = set(excluded)
            while local_untried:
                u = local_untried.pop()
                current_set = set(current)
                untried_set = set(local_untried)
                new_neighbors = [
                    w
                    for w in graph.adj_indices[u]
                    if w not in current_set and w not in local_excluded and w not in untried_set
                ]
                _grow(current + [u], local_untried + new_neighbors, local_excluded)
                local_excluded.add(u)

        for start in range(n):
            initial_excluded = set(range(start))
            initial_untried = [w for w in graph.adj_indices[start] if w > start]
            _grow([start], initial_untried, initial_excluded)
    else:
        # Allocate a fair per-start quota across every start cell (round-robin trimmed to
        # max_events) so sampled connected events span the whole strip symmetrically.
        per_start = max(1, math.ceil(max_events / max(1, n)))
        buckets: list[list[SeparationEventSpec]] = []
        capped_starts: list[int] = []

        for start in range(n):
            bucket_acc: list[SeparationEventSpec] = []

            def _grow_capped(
                current: list[int],
                untried: list[int],
                excluded: set[int],
                _bucket: list[SeparationEventSpec] = bucket_acc,
            ) -> None:
                if len(_bucket) >= per_start:
                    return
                if 0 < len(current) < n:
                    idx_tuple = tuple(sorted(current))
                    out_ids = tuple(graph.cell_ids[i] for i in idx_tuple)
                    ev, reason = _validate_and_build_event(
                        graph, idx_tuple, is_rectangular=(out_ids in rect_sets)
                    )
                    if reason is None and ev is not None:
                        _bucket.append(ev)
                    elif reason is not None:
                        rejected.append(RejectedSelection(outgoing_cells=out_ids, reason=reason))

                local_untried = list(untried)
                local_excluded = set(excluded)
                while local_untried:
                    if len(_bucket) >= per_start:
                        return
                    u = local_untried.pop()
                    current_set = set(current)
                    untried_set = set(local_untried)
                    new_neighbors = [
                        w
                        for w in graph.adj_indices[u]
                        if w not in current_set and w not in local_excluded and w not in untried_set
                    ]
                    _grow_capped(current + [u], local_untried + new_neighbors, local_excluded)
                    local_excluded.add(u)

            initial_excluded = set(range(start))
            initial_untried = [w for w in graph.adj_indices[start] if w > start]
            _grow_capped([start], initial_untried, initial_excluded)
            if bucket_acc:
                buckets.append(bucket_acc)
                if len(bucket_acc) >= per_start:
                    capped_starts.append(start)

        # Round-robin across per-start buckets so no single cell dominates the sample
        depth = 0
        while len(accepted) < max_events and any(depth < len(b) for b in buckets):
            for b in buckets:
                if depth < len(b) and len(accepted) < max_events:
                    accepted.append(b[depth])
            depth += 1

        # Top up from starts that hit per_start when late Redelmeier starts exhaust early,
        # so callers like route_execution_mode still see the full requested max_events count.
        if len(accepted) < max_events and capped_starts:
            seen_out = {e.outgoing_cells for e in accepted}
            for start in capped_starts:
                if len(accepted) >= max_events:
                    break

                def _grow_fill(
                    current: list[int],
                    untried: list[int],
                    excluded: set[int],
                ) -> None:
                    if len(accepted) >= max_events:
                        return
                    if 0 < len(current) < n:
                        idx_tuple = tuple(sorted(current))
                        out_ids = tuple(graph.cell_ids[i] for i in idx_tuple)
                        if out_ids not in seen_out:
                            ev, reason = _validate_and_build_event(
                                graph, idx_tuple, is_rectangular=(out_ids in rect_sets)
                            )
                            if reason is None and ev is not None:
                                seen_out.add(out_ids)
                                accepted.append(ev)
                            elif reason is not None:
                                rejected.append(
                                    RejectedSelection(outgoing_cells=out_ids, reason=reason)
                                )

                    local_untried = list(untried)
                    local_excluded = set(excluded)
                    while local_untried:
                        if len(accepted) >= max_events:
                            return
                        u = local_untried.pop()
                        current_set = set(current)
                        untried_set = set(local_untried)
                        new_neighbors = [
                            w
                            for w in graph.adj_indices[u]
                            if w not in current_set
                            and w not in local_excluded
                            and w not in untried_set
                        ]
                        _grow_fill(current + [u], local_untried + new_neighbors, local_excluded)
                        local_excluded.add(u)

                initial_excluded = set(range(start))
                initial_untried = [w for w in graph.adj_indices[start] if w > start]
                _grow_fill([start], initial_untried, initial_excluded)

    accepted.sort(key=lambda e: (len(e.outgoing_cells), e.outgoing_cells))
    rejected.sort(key=lambda r: (len(r.outgoing_cells), r.outgoing_cells))
    if return_rejected:
        return accepted, rejected
    return accepted


def enumerate_connected_events_bitmask(
    geometry: StripGeometry,
) -> tuple[list[SeparationEventSpec], int]:
    """Independent reference enumerator scanning all 2^n - 1 nonempty masks + flood fill (Report p. 14)."""
    graph = build_cell_graph(geometry)
    n = len(graph.cell_ids)
    if n > 20:
        raise ValueError(f"Bitmask reference enumeration capped at 20 cells, got {n}")
    nonempty_masks = (1 << n) - 1
    rect_sets = {e.outgoing_cells for e in enumerate_rectangular_events(geometry)}

    accepted: list[SeparationEventSpec] = []
    for mask in range(1, nonempty_masks):  # excludes 0 and full mask (1<<n)-1
        indices = tuple(i for i in range(n) if (mask >> i) & 1)
        out_ids = tuple(graph.cell_ids[i] for i in indices)
        ev, reason = _validate_and_build_event(
            graph, indices, is_rectangular=(out_ids in rect_sets)
        )
        if reason is None and ev is not None:
            accepted.append(ev)

    accepted.sort(key=lambda e: (len(e.outgoing_cells), e.outgoing_cells))
    return accepted, nonempty_masks


def filter_connected_stock(events: list[SeparationEventSpec]) -> list[SeparationEventSpec]:
    """Filter accepted separation events to those leaving exactly 1 connected stock piece (Report p. 27)."""
    return [e for e in events if len(e.stock_components) == 1]


def route_execution_mode(
    geometry: StripGeometry,
    requested: ExecutionMode,
    limits: WorkloadLimits,
) -> ExecutionMode:
    """Route grid/graph size across exhaustive, streamed, rectangular, and sampled modes (Report p. 29)."""
    n = len(geometry.cells)
    if requested == ExecutionMode.EXHAUSTIVE:
        if n > limits.max_cells_exhaustive:
            raise ValueError(
                f"Explicit exhaustive mode rejected: {n} cells exceeds max_cells_exhaustive={limits.max_cells_exhaustive}"
            )
        return ExecutionMode.EXHAUSTIVE
    if requested == ExecutionMode.STREAMED:
        if n > limits.max_cells_exhaustive:
            raise ValueError(
                f"Streamed full-mask enumeration rejected: {n} cells exceeds max_cells_exhaustive={limits.max_cells_exhaustive}"
            )
        return ExecutionMode.STREAMED
    if requested != ExecutionMode.AUTO:
        return requested

    if n > limits.max_cells_exhaustive:
        return ExecutionMode.SAMPLED
    events = enumerate_connected_events(geometry, max_events=limits.max_events_interactive + 1)
    if len(events) <= limits.max_events_interactive:
        return ExecutionMode.EXHAUSTIVE
    return ExecutionMode.STREAMED


def sample_events_stratified(
    events: list[SeparationEventSpec],
    target_sample_size: int,
    seed: int,
    protected_event_ids: set[str] | None = None,
) -> list[SampledEvent]:
    """Stratified fallback sampler preserving protected cases & Horvitz-Thompson weights (Report p. 29)."""
    protected = protected_event_ids or set()
    rng = random.Random(seed)

    sampled: list[SampledEvent] = []
    strata: dict[tuple[int, int], list[SeparationEventSpec]] = defaultdict(list)

    for ev in events:
        if ev.event_id in protected:
            sampled.append(
                SampledEvent(event=ev, weight=1.0, inclusion_probability=1.0, certainty=True)
            )
        else:
            key = (len(ev.outgoing_cells), len(ev.stock_components))
            strata[key].append(ev)

    nonempty_keys = sorted(strata.keys())
    if not nonempty_keys:
        return sampled

    total_rem = sum(len(strata[k]) for k in nonempty_keys)
    budget = max(len(nonempty_keys), target_sample_size - len(sampled))

    # Guarantee >= 1 sample per nonempty remainder stratum, then allocate proportionally
    alloc: dict[tuple[int, int], int] = {k: 1 for k in nonempty_keys}
    leftover = max(0, min(budget, total_rem) - len(nonempty_keys))
    if leftover > 0:
        capacities = {k: len(strata[k]) - 1 for k in nonempty_keys}
        cap_sum = sum(capacities.values())
        if cap_sum > 0:
            raw_shares = {k: leftover * capacities[k] / cap_sum for k in nonempty_keys}
            for k in nonempty_keys:
                add = min(capacities[k], int(raw_shares[k]))
                alloc[k] += add
            still_left = min(budget, total_rem) - sum(alloc.values())
            by_frac = sorted(
                nonempty_keys,
                key=lambda k: (raw_shares[k] - int(raw_shares[k]), capacities[k] - (alloc[k] - 1)),
                reverse=True,
            )
            for k in by_frac:
                if still_left <= 0:
                    break
                if alloc[k] < len(strata[k]):
                    alloc[k] += 1
                    still_left -= 1

    for k in nonempty_keys:
        pool = list(strata[k])
        n_big = len(pool)
        n_small = min(n_big, alloc[k])
        chosen = rng.sample(pool, n_small)
        chosen.sort(key=lambda e: e.event_id)
        prob = n_small / n_big
        weight = n_big / n_small
        for ev in chosen:
            sampled.append(
                SampledEvent(
                    event=ev,
                    weight=weight,
                    inclusion_probability=prob,
                    certainty=False,
                )
            )

    return sampled
