from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from fractions import Fraction

from shapely.geometry import Polygon
from shapely.ops import unary_union

from backend.engine.audit import _PieceEvaluatorCache, _summarize_population, _validate_plan_inputs
from backend.engine.containment import (
    _is_covered,
    _poly_to_shapely,
    _unit_scale,
    check_master_consistency,
    realize_instances_for_scenario,
    scale_polygon_to_geometry_units,
    to_geometry_units,
)
from backend.engine.topology import (
    SeparationEventSpec,
    enumerate_connected_events,
    enumerate_rectangular_events,
    filter_connected_stock,
    route_execution_mode,
    sample_events_stratified,
)
from shared.schemas import (
    AuditPlan,
    ExecutionMode,
    Instance,
    LayerType,
    PlacementPermission,
    PopulationProfile,
    ProcessProfile,
    ReviewState,
    StripGeometry,
    TextTemplate,
)


class VerificationDiscrepancyError(ValueError):
    """Raised when independent verification detects any constraint violation or score discrepancy."""


def _match_template_for_group(
    group_id: str | None,
    layer: LayerType,
    group_fields: frozenset[str],
    templates: Sequence[TextTemplate],
) -> TextTemplate | None:
    if group_id:
        for tpl in templates:
            if tpl.layer == layer and tpl.template_id in group_id:
                return tpl
    for tpl in templates:
        if tpl.layer == layer and frozenset(f.value for f in tpl.fields) == group_fields:
            return tpl
    for tpl in templates:
        if tpl.layer == layer and group_fields.issubset({f.value for f in tpl.fields}):
            return tpl
    return None


def verify_candidate_independently(
    geometry: StripGeometry,
    selected_instances: Sequence[Instance],
    process_profile: ProcessProfile,
    plan: AuditPlan,
    *,
    claimed_outgoing_successes: int | None = None,
    claimed_joint_successes: int | None = None,
    baseline_instances: Sequence[Instance] | None = None,
    events: Sequence[SeparationEventSpec] | None = None,
    event_weights: Sequence[float] | None = None,
) -> None:
    """Rebuild footprints and verify counts, masks, anchors, collisions, areas, floors, and scores independently.

    Never reuses the CP-SAT solver's coverage matrix or precomputed incidence structures (Report pp. 16, 22).
    """
    _validate_plan_inputs(plan)
    check_master_consistency(selected_instances)
    active = [i for i in selected_instances if i.review_state != ReviewState.REJECTED]

    # 1. Verify all LOCKED baseline instances remain untouched & record unchanged LOCKED IDs
    unchanged_locked_baseline_ids: set[str] = set()
    if baseline_instances is not None:
        active_by_id = {i.instance_id: i for i in active}
        for b_inst in baseline_instances:
            if b_inst.review_state == ReviewState.REJECTED:
                continue
            if b_inst.permission == PlacementPermission.LOCKED:
                cand_inst = active_by_id.get(b_inst.instance_id)
                if (
                    cand_inst is None
                    or cand_inst.permission != PlacementPermission.LOCKED
                    or cand_inst.layer != b_inst.layer
                    or cand_inst.polygon != b_inst.polygon
                    or cand_inst.raw != b_inst.raw
                ):
                    raise VerificationDiscrepancyError(
                        f"Missing or modified locked baseline instance: {b_inst.instance_id!r}"
                    )
                unchanged_locked_baseline_ids.add(b_inst.instance_id)
    preexisting_locked_pairs: set[frozenset[str]] = {
        frozenset((id_a, id_b))
        for idx_a, id_a in enumerate(sorted(unchanged_locked_baseline_ids))
        for id_b in sorted(unchanged_locked_baseline_ids)[idx_a + 1 :]
    }

    # 2. Verify repetition copy bounds per required field
    bounds_by_field = {rb.field: rb for rb in process_profile.repetition_bounds}
    for ftype in plan.required_fields:
        cnt = sum(1 for i in active if i.type == ftype)
        rb = bounds_by_field.get(ftype)
        if rb is not None and not (rb.min_copies <= cnt <= rb.max_copies):
            raise VerificationDiscrepancyError(
                f"Field {ftype.value} copy count {cnt} violates permitted copies [{rb.min_copies}, {rb.max_copies}]"
            )

    # 3. Verify movable instances sit inside an approved AnchorSite when anchors are declared
    if process_profile.anchors:
        anchors_by_layer: dict[LayerType, list[Polygon]] = defaultdict(list)
        for anc in process_profile.anchors:
            anchors_by_layer[anc.layer].append(
                scale_polygon_to_geometry_units(
                    anc.polygon, process_profile.unit, geometry.unit, field_name="anchor.polygon"
                )
            )
        for inst in active:
            if inst.permission == PlacementPermission.LOCKED:
                continue
            layer_anchors = anchors_by_layer.get(inst.layer, [])
            if layer_anchors:
                ipoly = _poly_to_shapely(inst.polygon)
                if not any(
                    _is_covered(ap, ipoly, geometry_unit=geometry.unit) for ap in layer_anchors
                ):
                    raise VerificationDiscrepancyError(
                        f"Movable instance {inst.instance_id!r} lies outside all approved AnchorSites on layer {inst.layer.value}"
                    )

    # 4. Verify printable_masks, reserved fixtures, and pairwise non-overlap across ALL joint scenarios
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

    for u in plan.joint_scenarios:
        realized = realize_instances_for_scenario(
            active, geometry, u, repeat_pitch_mm=process_profile.repeat_pitch_mm
        )
        by_layer: dict[LayerType, list[tuple[Instance, Polygon]]] = defaultdict(list)
        for inst in realized:
            poly = _poly_to_shapely(inst.polygon)

            # Printable mask check (for non-locked objects when mask is declared for their layer)
            if inst.permission != PlacementPermission.LOCKED and inst.layer.value in mask_unions:
                mask_geom = mask_unions[inst.layer.value]
                if not _is_covered(mask_geom, poly, geometry_unit=geometry.unit):  # type: ignore[arg-type]
                    raise VerificationDiscrepancyError(
                        f"Instance {inst.instance_id!r} violates printable_masks on layer {inst.layer.value} "
                        f"in scenario {u.scenario_id!r}"
                    )

            for r_poly in reserved_polys:
                if poly.intersection(r_poly).area > overlap_area_tol or (
                    clearance > 0 and poly.distance(r_poly) < clearance - dist_tol
                ):
                    raise VerificationDiscrepancyError(
                        f"Instance {inst.instance_id!r} collides with reserved fixture in scenario {u.scenario_id!r}"
                    )
            by_layer[inst.layer].append((inst, poly))

        for layer, items in by_layer.items():
            for idx_a in range(len(items)):
                inst_a, poly_a = items[idx_a]
                for idx_b in range(idx_a + 1, len(items)):
                    inst_b, poly_b = items[idx_b]
                    same_packet = (
                        inst_a.semantic_group is not None
                        and inst_a.semantic_group == inst_b.semantic_group
                        and inst_a.type != inst_b.type
                    )
                    if same_packet:
                        continue
                    if (
                        inst_a.permission == PlacementPermission.LOCKED
                        and inst_b.permission == PlacementPermission.LOCKED
                        and preexisting_locked_pairs
                    ):
                        base_a = inst_a.instance_id.split("@tile", 1)[0]
                        base_b = inst_b.instance_id.split("@tile", 1)[0]
                        if (
                            base_a != base_b
                            and frozenset((base_a, base_b)) in preexisting_locked_pairs
                        ):
                            continue
                    overlap = poly_a.intersection(poly_b).area
                    too_close = clearance > 0 and poly_a.distance(poly_b) < clearance - dist_tol
                    if overlap > overlap_area_tol or too_close:
                        raise VerificationDiscrepancyError(
                            f"Placement overlap/conflict on layer {layer.value} between "
                            f"{inst_a.instance_id!r} and {inst_b.instance_id!r} in scenario {u.scenario_id!r}"
                        )

    # 5. Verify per-layer allocated template area against area_limits_mm2 (multi-template safe, zero cross-layer pooling)
    if process_profile.area_limits_mm2:
        grouped_movable: dict[tuple[LayerType, str], list[Instance]] = defaultdict(list)
        for inst in active:
            if inst.permission == PlacementPermission.LOCKED:
                continue
            gkey = inst.semantic_group or f"single:{inst.instance_id}"
            grouped_movable[(inst.layer, gkey)].append(inst)

        area_used: dict[str, float] = defaultdict(float)
        for (layer, gkey), members in grouped_movable.items():
            field_names = frozenset(m.type.value for m in members)
            grp_arg = None if gkey.startswith("single:") else gkey
            matched = _match_template_for_group(
                grp_arg, layer, field_names, process_profile.text_templates
            )
            if matched is not None:
                area_used[layer.value] += matched.allocated_area_mm2
            else:
                if geometry.unit not in ("mm", "um"):
                    raise ValueError(
                        f"Cannot convert uncalibrated polygon area in {geometry.unit!r} into mm^2"
                    )
                area_scale = scale * scale
                area_used[layer.value] += (
                    sum(_poly_to_shapely(m.polygon).area for m in members) / area_scale
                )

        for l_key, limit_mm2 in process_profile.area_limits_mm2.items():
            if area_used.get(l_key, 0.0) > limit_mm2 + 1e-6:
                raise VerificationDiscrepancyError(
                    f"Layer {l_key!r} area {area_used[l_key]:.2f} mm^2 exceeds limit {limit_mm2:.2f} mm^2"
                )

    # 6. Independently recompute event outcomes & verify claimed scores + baseline floor protections
    needs_event_eval = (
        claimed_outgoing_successes is not None
        or claimed_joint_successes is not None
        or baseline_instances is not None
    )
    if needs_event_eval:
        if events is not None:
            ev_list = list(events)
            weights = (
                list(event_weights)
                if event_weights is not None
                else [plan.event_weights.get(e.event_id, 1.0) for e in ev_list]
            )
        else:
            mode = route_execution_mode(geometry, plan.execution_mode, plan.limits)
            active_pops = (
                [PopulationProfile.RECTANGULAR]
                if mode == ExecutionMode.RECTANGULAR
                else list(plan.populations)
            )
            primary_pop = next(
                (
                    k
                    for k in (
                        PopulationProfile.ALL_CONNECTED,
                        PopulationProfile.RECTANGULAR,
                        PopulationProfile.CONNECTED_STOCK,
                    )
                    if k in active_pops
                ),
                active_pops[0],
            )
            if primary_pop == PopulationProfile.RECTANGULAR:
                ev_list = enumerate_rectangular_events(geometry)
                weights = [plan.event_weights.get(e.event_id, 1.0) for e in ev_list]
            else:
                cap = (
                    plan.limits.max_events_interactive
                    if mode in (ExecutionMode.SAMPLED, ExecutionMode.STREAMED)
                    else None
                )
                all_conn = enumerate_connected_events(geometry, max_events=cap)
                base_ev = (
                    filter_connected_stock(all_conn)
                    if primary_pop == PopulationProfile.CONNECTED_STOCK
                    else all_conn
                )
                if mode == ExecutionMode.SAMPLED:
                    target_n = plan.sampling_size or min(
                        500, plan.limits.max_events_interactive, len(base_ev)
                    )
                    strat = sample_events_stratified(
                        base_ev,
                        target_sample_size=target_n,
                        seed=plan.sampling_seed or 42,
                        protected_event_ids=set(plan.baseline_floors.pinned_event_ids),
                    )
                    ev_list = [s.event for s in strat]
                    weights = [
                        s.weight * plan.event_weights.get(s.event.event_id, 1.0) for s in strat
                    ]
                else:
                    ev_list = base_ev
                    weights = [plan.event_weights.get(e.event_id, 1.0) for e in ev_list]
            if event_weights is not None:
                weights = list(event_weights)

        # Independently validate finite non-negative weights with strictly positive total
        weight_fracs: list[Fraction] = []
        if ev_list:
            if len(weights) != len(ev_list):
                raise ValueError(
                    f"events length ({len(ev_list)}) != weights length ({len(weights)})"
                )
            for w in weights:
                if isinstance(w, bool) or not math.isfinite(w) or w < 0.0:
                    raise ValueError(
                        f"All event weights must be finite and non-negative, got {w!r}"
                    )
                weight_fracs.append(Fraction(str(float(w))))
            total_w = sum(weight_fracs, Fraction(0))
            if total_w <= 0:
                raise ValueError("Sum of event weights must be finite and strictly positive")
        else:
            total_w = Fraction(0)

        cand_cache = _PieceEvaluatorCache(
            geometry=geometry,
            instances=active,
            scenarios=plan.joint_scenarios,
            required_fields=plan.required_fields,
            process_profile=process_profile,
        )
        cand_sum, cand_out, cand_joint, _ = _summarize_population(
            PopulationProfile.ALL_CONNECTED, ev_list, weights, plan.joint_scenarios, cand_cache
        )
        if (
            claimed_outgoing_successes is not None
            and cand_sum.outgoing_successes != claimed_outgoing_successes
        ):
            raise VerificationDiscrepancyError(
                f"Independent outgoing count {cand_sum.outgoing_successes} != claimed {claimed_outgoing_successes}"
            )
        if (
            claimed_joint_successes is not None
            and cand_sum.joint_successes != claimed_joint_successes
        ):
            raise VerificationDiscrepancyError(
                f"Independent joint count {cand_sum.joint_successes} != claimed {claimed_joint_successes}"
            )

        if baseline_instances is not None:
            base_cache = _PieceEvaluatorCache(
                geometry=geometry,
                instances=baseline_instances,
                scenarios=plan.joint_scenarios,
                required_fields=plan.required_fields,
                process_profile=process_profile,
            )
            base_sum, base_out, base_joint, _ = _summarize_population(
                PopulationProfile.ALL_CONNECTED, ev_list, weights, plan.joint_scenarios, base_cache
            )
            floors = plan.baseline_floors
            # Compute exact Fraction weighted scores directly & independently of CP-SAT int scaling
            base_out_w = sum(
                (
                    fw
                    for ev, fw in zip(ev_list, weight_fracs, strict=True)
                    if base_out.get(ev.event_id, False)
                ),
                Fraction(0),
            )
            cand_out_w = sum(
                (
                    fw
                    for ev, fw in zip(ev_list, weight_fracs, strict=True)
                    if cand_out.get(ev.event_id, False)
                ),
                Fraction(0),
            )
            base_joint_w = sum(
                (
                    fw
                    for ev, fw in zip(ev_list, weight_fracs, strict=True)
                    if base_joint.get(ev.event_id, False)
                ),
                Fraction(0),
            )
            cand_joint_w = sum(
                (
                    fw
                    for ev, fw in zip(ev_list, weight_fracs, strict=True)
                    if cand_joint.get(ev.event_id, False)
                ),
                Fraction(0),
            )

            if floors.protect_outgoing_overall and cand_out_w < base_out_w:
                raise VerificationDiscrepancyError(
                    f"Baseline floor violated: weighted outgoing {float(cand_out_w):g}/{float(total_w):g} "
                    f"< {float(base_out_w):g}/{float(total_w):g}"
                )
            if (
                floors.protect_singletons
                and base_sum.singleton_total
                and (cand_sum.singleton_successes or 0) < (base_sum.singleton_successes or 0)
            ):
                raise VerificationDiscrepancyError(
                    f"Baseline floor violated: singletons {cand_sum.singleton_successes} < {base_sum.singleton_successes}"
                )
            if (
                floors.protect_pairs
                and base_sum.pair_total
                and (cand_sum.pair_successes or 0) < (base_sum.pair_successes or 0)
            ):
                raise VerificationDiscrepancyError(
                    f"Baseline floor violated: pairs {cand_sum.pair_successes} < {base_sum.pair_successes}"
                )
            if floors.protect_joint and cand_joint_w < base_joint_w:
                raise VerificationDiscrepancyError(
                    f"Baseline floor violated: weighted joint {float(cand_joint_w):g}/{float(total_w):g} "
                    f"< {float(base_joint_w):g}/{float(total_w):g}"
                )
            if floors.pin_prior_successes:
                lost_o = [
                    eid for eid, ok in base_out.items() if ok and not cand_out.get(eid, False)
                ]
                lost_j = [
                    eid for eid, ok in base_joint.items() if ok and not cand_joint.get(eid, False)
                ]
                if lost_o or lost_j:
                    raise VerificationDiscrepancyError(
                        f"Baseline floor violated: pinned successes lost ({len(lost_o)} outgoing, {len(lost_j)} joint)"
                    )
