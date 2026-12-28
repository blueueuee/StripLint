from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from backend.engine.containment import (
    PhysicalUnit,
    _is_covered,
    _poly_to_shapely,
    build_retained_polygon,
    scale_polygon_to_geometry_units,
)
from backend.engine.topology import SeparationEventSpec, enumerate_connected_events
from shared.schemas import (
    AnchorSite,
    FieldType,
    ScarcityBound,
    StripGeometry,
)


@dataclass(frozen=True)
class SingletonCopyBound:
    """Copy-count bound on disjoint singletons (Report p. 18)."""

    num_singletons: int
    target_required: int
    max_covered_singletons: int
    min_additional_copies_needed: dict[FieldType, int]


@dataclass(frozen=True)
class BipartiteSingletonBound:
    """Optimistic slot-to-singleton maximum matching bound (Report p. 18)."""

    total_singletons: int
    max_matched_singletons: int
    unmatched_cell_ids: tuple[str, ...]


def compute_scarcity_bound(
    geometry: StripGeometry,
    max_copies_by_field: Mapping[FieldType, int],
    *,
    events: Sequence[SeparationEventSpec] | None = None,
    weights: Sequence[float] | None = None,
    target_joint_fraction: float | None = None,
    max_cells_exhaustive: int = 15,
) -> ScarcityBound:
    """Derive exact pre-search piece-count ceiling before generating placements (Report p. 28)."""
    if events is None:
        if len(geometry.cells) > max_cells_exhaustive:
            raise ValueError(
                f"Cannot run unbounded scarcity enumeration on {len(geometry.cells)} cells "
                f"(exceeds max_cells_exhaustive={max_cells_exhaustive}); pass explicit events."
            )
        ev_list = enumerate_connected_events(geometry)
    else:
        ev_list = list(events)

    if not ev_list:
        return ScarcityBound(
            max_joint_events_by_count=0,
            total_events=0,
            count_ceiling_fraction=0.0,
            rules_out_target=bool(target_joint_fraction and target_joint_fraction > 0),
            explanation="No admissible separation events exist for this geometry.",
        )

    w_list = list(weights) if weights is not None else [1.0] * len(ev_list)
    for w in w_list:
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(f"All event weights must be finite and strictly positive, got {w!r}")
    w_sum = sum(w_list)
    min_cap = min(max_copies_by_field.values()) if max_copies_by_field else 0
    bottleneck_fields = [k.value for k, v in max_copies_by_field.items() if v == min_cap]

    allowed_count = 0
    allowed_weight = 0.0
    for ev, w in zip(ev_list, w_list, strict=True):
        pieces_needed = 1 + len(ev.stock_components)
        if pieces_needed <= min_cap:
            allowed_count += 1
            allowed_weight += w

    ceiling_frac = allowed_weight / w_sum if w_sum > 0 else 0.0
    rules_out = False
    if target_joint_fraction is not None:
        if all(w == 1.0 for w in w_list):
            req_events = math.ceil(target_joint_fraction * len(ev_list) - 1e-12)
            rules_out = allowed_count < req_events
        else:
            rules_out = ceiling_frac + 1e-12 < target_joint_fraction

    if min_cap <= 1:
        msg = (
            f"Bottleneck field(s) {bottleneck_fields} capped at {min_cap} copy: "
            "one positive-area mark cannot belong to two disjoint pieces, forcing 0 joint successes."
        )
    else:
        msg = (
            f"Cap of {min_cap} copies ({bottleneck_fields}) permits at most "
            f"{allowed_count}/{len(ev_list)} ({ceiling_frac * 100:.2f}%) joint events by piece count."
        )

    return ScarcityBound(
        max_joint_events_by_count=allowed_count,
        total_events=len(ev_list),
        count_ceiling_fraction=ceiling_frac,
        rules_out_target=rules_out,
        explanation=msg,
    )


def compute_singleton_copy_bound(
    num_singletons: int,
    max_copies_by_field: Mapping[FieldType, int],
    target_singleton_fraction: float,
) -> SingletonCopyBound:
    """Compute ceil(tau * n) copy bound across disjoint singletons (Report p. 18)."""
    req = math.ceil(target_singleton_fraction * num_singletons - 1e-12)
    max_cov = min([num_singletons, *max_copies_by_field.values()])
    deficits = {f: max(0, req - cap) for f, cap in max_copies_by_field.items()}
    return SingletonCopyBound(
        num_singletons=num_singletons,
        target_required=req,
        max_covered_singletons=max_cov,
        min_additional_copies_needed=deficits,
    )


def compute_bipartite_singleton_bound(
    geometry: StripGeometry,
    anchors: Sequence[AnchorSite],
    *,
    profile_unit: PhysicalUnit | None = None,
) -> BipartiteSingletonBound:
    """Maximum matching from singleton cells to eligible anchors (detects blocked sites, Report p. 18)."""
    cell_ids = [c.cell_id for c in geometry.cells]
    cell_polys = {
        c.cell_id: build_retained_polygon(geometry, [c.cell_id], ()) for c in geometry.cells
    }

    adj: list[list[int]] = [[] for _ in range(len(cell_ids))]
    for a_idx, anc in enumerate(anchors):
        anc_poly = (
            scale_polygon_to_geometry_units(
                anc.polygon, profile_unit, geometry.unit, field_name="anchor.polygon"
            )
            if profile_unit is not None
            else _poly_to_shapely(anc.polygon)
        )
        for c_idx, cid in enumerate(cell_ids):
            if anc.cell_id == cid or _is_covered(
                cell_polys[cid], anc_poly, geometry_unit=geometry.unit
            ):
                adj[c_idx].append(a_idx)

    match_right: dict[int, int] = {}

    def _dfs(u: int, visited: set[int]) -> bool:
        for v in adj[u]:
            if v in visited:
                continue
            visited.add(v)
            if v not in match_right or _dfs(match_right[v], visited):
                match_right[v] = u
                return True
        return False

    for u in range(len(cell_ids)):
        _dfs(u, set())

    actual_matched_left = set(match_right.values())
    unmatched = tuple(cell_ids[i] for i in range(len(cell_ids)) if i not in actual_matched_left)
    return BipartiteSingletonBound(
        total_singletons=len(cell_ids),
        max_matched_singletons=len(actual_matched_left),
        unmatched_cell_ids=unmatched,
    )
