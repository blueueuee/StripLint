from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from shapely import affinity
from shapely.geometry import LineString, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from backend.engine.topology import SeparationEventSpec, build_cell_graph
from shared.schemas import (
    ComponentOutcome,
    ComponentRole,
    ComponentStatus,
    EventOutcome,
    FieldOutcome,
    FieldOutcomeState,
    FieldType,
    Instance,
    JointScenario,
    LayerType,
    MissingReason,
    ObservationState,
    Point2D,
    Polygon2D,
    ReviewState,
    StripGeometry,
)


class MasterContradictionError(ValueError):
    """Raised when confirmed/active instances carry contradictory master product/lot/expiry values."""


MAX_REPEAT_TILES = 500

GeometryUnit = Literal["mm", "um", "px", "normalized"]
PhysicalUnit = Literal["mm", "um"]


def _unit_scale(geometry_unit: GeometryUnit) -> float:
    """Linear scale factor relative to millimetres (1000.0 for 'um', 1.0 otherwise)."""
    return 1000.0 if geometry_unit == "um" else 1.0


def to_geometry_units(
    value: float,
    from_unit: PhysicalUnit,
    geometry_unit: GeometryUnit,
    *,
    field_name: str = "value",
) -> float:
    """Convert a physical distance ('mm' or 'um') into geometry_unit.

    Zero values are permitted on uncalibrated ('px', 'normalized') geometries so
    photo audits with zero tolerances continue to run; non-zero physical values
    on uncalibrated geometries raise ValueError.
    """
    if from_unit not in ("mm", "um"):
        raise ValueError(f"Unsupported source unit {from_unit!r} for {field_name}")
    if geometry_unit not in ("mm", "um", "px", "normalized"):
        raise ValueError(f"Unsupported geometry unit {geometry_unit!r} for {field_name}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    if fval == 0.0:
        return 0.0
    if geometry_unit not in ("mm", "um"):
        raise ValueError(
            f"Cannot convert physical {field_name}={value} {from_unit} "
            f"into uncalibrated geometry unit {geometry_unit!r}"
        )
    if from_unit == geometry_unit:
        return fval
    if from_unit == "mm" and geometry_unit == "um":
        return fval * 1000.0
    return fval / 1000.0


def _poly_to_shapely(poly: Polygon2D) -> Polygon:
    sp = Polygon([(p.x, p.y) for p in poly.points])
    if not sp.is_valid or sp.area <= 0.0:
        raise ValueError("Invalid, degenerate, or self-intersecting polygon")
    return sp


def scale_polygon_to_geometry_units(
    poly: Polygon2D,
    from_unit: PhysicalUnit,
    geometry_unit: GeometryUnit,
    *,
    field_name: str = "polygon",
) -> Polygon:
    """Convert a physical polygon ('mm' or 'um') into geometry_unit without double conversion."""
    factor = to_geometry_units(1.0, from_unit, geometry_unit, field_name=field_name)
    sp = _poly_to_shapely(poly)
    if factor == 1.0:
        return sp
    scaled = Polygon([(p.x * factor, p.y * factor) for p in poly.points])
    if not scaled.is_valid or scaled.area <= 0.0:
        raise ValueError("Invalid, degenerate, or self-intersecting polygon after unit scaling")
    return scaled


def _translate_poly2d(poly: Polygon2D, dx: float, dy: float) -> Polygon2D:
    if dx == 0.0 and dy == 0.0:
        return poly
    return Polygon2D(points=[Point2D(x=p.x + dx, y=p.y + dy) for p in poly.points])


def _is_covered(
    container: BaseGeometry,
    target: BaseGeometry,
    *,
    geometry_unit: GeometryUnit = "mm",
    area_tol: float | None = None,
    dist_tol: float | None = None,
) -> bool:
    """Exact closed containment allowing boundary touch (1 nm² / 1 pm scaled to geometry_unit)."""
    if container.is_empty or target.is_empty:
        return False
    scale = _unit_scale(geometry_unit)
    eff_area_tol = area_tol if area_tol is not None else 1e-12 * scale * scale
    eff_dist_tol = dist_tol if dist_tol is not None else 1e-9 * scale
    diff = target.difference(container)
    if diff.is_empty:
        return True
    if diff.area > eff_area_tol:
        return False
    # Guard degenerate zero-area spikes protruding beyond 1 pm (1e-9 mm, scaled by geometry_unit)
    return (
        container.distance(diff) <= eff_dist_tol
        and target.hausdorff_distance(target.intersection(container)) <= eff_dist_tol
    )


def check_master_consistency(instances: Sequence[Instance]) -> None:
    """Verify no contradictory approved_value_ref exists for any required field (Report pp. 7, 22)."""
    seen_by_field: dict[FieldType, set[str]] = {}
    for inst in instances:
        if inst.review_state == ReviewState.REJECTED:
            continue
        val = inst.approved_value_ref or (
            inst.raw
            if inst.review_state in (ReviewState.CONFIRMED, ReviewState.EDITED)
            and inst.observation_state == ObservationState.VISIBLE
            else None
        )
        if val is not None:
            bucket = seen_by_field.setdefault(inst.type, set())
            bucket.add(val.strip())
            if len(bucket) > 1:
                raise MasterContradictionError(
                    f"Contradictory master values for {inst.type.value}: {sorted(bucket)}"
                )


def build_retained_polygon(
    geometry: StripGeometry,
    cell_ids: Sequence[str],
    exposed_seam_ids: Sequence[str] = (),
    *,
    extra_seam_loss_mm: float = 0.0,
    outer_trim_mm: float = 0.0,
) -> BaseGeometry:
    """Construct exact retained piece polygon = union(cells) - exposed seam loss bands (Report pp. 9, 11)."""
    if not math.isfinite(outer_trim_mm) or outer_trim_mm < 0.0:
        raise ValueError(f"outer_trim_mm must be finite and >= 0.0, got {outer_trim_mm!r}")
    if not math.isfinite(extra_seam_loss_mm) or extra_seam_loss_mm < 0.0:
        raise ValueError(
            f"extra_seam_loss_mm must be finite and >= 0.0, got {extra_seam_loss_mm!r}"
        )
    outer_trim = to_geometry_units(outer_trim_mm, "mm", geometry.unit, field_name="outer_trim_mm")
    extra_seam_loss = to_geometry_units(
        extra_seam_loss_mm, "mm", geometry.unit, field_name="extra_seam_loss_mm"
    )

    cell_set = set(cell_ids)
    cell_polys = [_poly_to_shapely(c.polygon) for c in geometry.cells if c.cell_id in cell_set]
    if not cell_polys:
        return Polygon()

    retained: BaseGeometry = unary_union(cell_polys)
    if outer_trim > 0.0:
        strip_outline = _poly_to_shapely(geometry.oriented_outline)
        trim_band = strip_outline.boundary.buffer(
            outer_trim, cap_style="square", join_style="mitre"
        )
        retained = retained.difference(trim_band)

    exposed_set = set(exposed_seam_ids) | set(geometry.pre_existing_edges)
    if not exposed_set:
        return retained

    seam_map = {s.seam_id: s for s in geometry.seam_polylines}
    synth_lines: dict[str, LineString] | None = None
    loss_geoms: list[BaseGeometry] = []
    for sid in exposed_set:
        seam = seam_map.get(sid)
        if seam is not None:
            half_loss = (
                seam.kerf_width / 2.0
                + seam.uncertainty_band
                + geometry.default_loss_band
                + extra_seam_loss
            )
            if half_loss > 0.0:
                line = LineString([(p.x, p.y) for p in seam.points])
                loss_geoms.append(
                    line.buffer(half_loss, cap_style="square", join_style="mitre", mitre_limit=10.0)
                )
        else:
            half_loss = geometry.default_loss_band + extra_seam_loss
            if half_loss > 0.0:
                if synth_lines is None:
                    graph = build_cell_graph(geometry)
                    synth_lines = {}
                    for (ia, ib), sline in graph.pair_shared_lines.items():
                        ca, cb = graph.cell_ids[ia], graph.cell_ids[ib]
                        synth_lines[f"seam-{ca}-{cb}"] = sline
                        synth_lines[f"seam-{cb}-{ca}"] = sline
                line = synth_lines.get(sid)
                if line is not None:
                    loss_geoms.append(
                        line.buffer(
                            half_loss, cap_style="square", join_style="mitre", mitre_limit=10.0
                        )
                    )

    if loss_geoms:
        retained = retained.difference(unary_union(loss_geoms))
    return retained


def realize_instances_for_scenario(
    instances: Sequence[Instance],
    geometry: StripGeometry,
    scenario: JointScenario,
    *,
    repeat_pitch_mm: float | None = None,
) -> list[Instance]:
    """Apply scenario layer displacements and repeating-foil tiling without clipping (Report pp. 8-9)."""
    art_dx = to_geometry_units(
        scenario.artwork_dx, "mm", geometry.unit, field_name="scenario.artwork_dx"
    )
    art_dy = to_geometry_units(
        scenario.artwork_dy, "mm", geometry.unit, field_name="scenario.artwork_dy"
    )
    cod_dx = to_geometry_units(
        scenario.coder_dx, "mm", geometry.unit, field_name="scenario.coder_dx"
    )
    cod_dy = to_geometry_units(
        scenario.coder_dy, "mm", geometry.unit, field_name="scenario.coder_dy"
    )
    phase_geom = to_geometry_units(
        scenario.phase_offset, "mm", geometry.unit, field_name="scenario.phase_offset"
    )

    pitch: float | None = None
    if repeat_pitch_mm is not None:
        if not math.isfinite(repeat_pitch_mm) or repeat_pitch_mm <= 0.0:
            raise ValueError(f"repeat_pitch_mm must be finite and > 0, got {repeat_pitch_mm!r}")
        pitch = to_geometry_units(
            repeat_pitch_mm, "mm", geometry.unit, field_name="repeat_pitch_mm"
        )

    strip_poly = _poly_to_shapely(geometry.oriented_outline)
    min_x, _, max_x, _ = strip_poly.bounds

    realized: list[Instance] = []
    for inst in instances:
        if inst.review_state == ReviewState.REJECTED:
            continue

        if inst.layer == LayerType.REGISTERED_ARTWORK:
            dx, dy = art_dx, art_dy
            realized.append(
                inst.model_copy(update={"polygon": _translate_poly2d(inst.polygon, dx, dy)})
            )
        elif inst.layer == LayerType.VARIABLE_CODER:
            if scenario.coder_relative_to_foil:
                dx = art_dx + cod_dx
                dy = art_dy + cod_dy
            else:
                dx, dy = cod_dx, cod_dy
            realized.append(
                inst.model_copy(update={"polygon": _translate_poly2d(inst.polygon, dx, dy)})
            )
        elif inst.layer == LayerType.REPEATING_FOIL and pitch is not None:
            base_poly = _poly_to_shapely(inst.polygon)
            bx0, _, bx1, _ = base_poly.bounds
            phi = phase_geom % pitch
            j_min = math.floor((min_x - bx1 - phi - art_dx) / pitch) - 1
            j_max = math.ceil((max_x - bx0 - phi - art_dx) / pitch) + 1
            if (j_max - j_min + 1) > MAX_REPEAT_TILES:
                raise ValueError(
                    f"repeat_pitch_mm={repeat_pitch_mm} produces {j_max - j_min + 1} tiles across strip outline "
                    f"(exceeds safety cap {MAX_REPEAT_TILES})"
                )
            for j in range(j_min, j_max + 1):
                shift_x = phi + j * pitch + art_dx
                shift_y = art_dy
                shifted_shapely = affinity.translate(base_poly, xoff=shift_x, yoff=shift_y)
                if shifted_shapely.intersects(strip_poly):
                    # Keep FULL unclipped extent so any mark cropped at strip outer edge fails containment!
                    realized.append(
                        inst.model_copy(
                            update={
                                "instance_id": f"{inst.instance_id}@tile{j}",
                                "polygon": _translate_poly2d(inst.polygon, shift_x, shift_y),
                            }
                        )
                    )
        else:
            realized.append(inst)

    return realized


def _expand_rect_or_poly(poly: Polygon, margin_mm: float) -> BaseGeometry:
    if margin_mm <= 0.0:
        return poly
    return poly.buffer(margin_mm, cap_style="square", join_style="mitre", mitre_limit=10.0)


def evaluate_component(
    component_id: str,
    cell_ids: Sequence[str],
    retained_poly: BaseGeometry,
    unclipped_poly: BaseGeometry,
    instances: Sequence[Instance],
    required_fields: Sequence[FieldType],
    *,
    role: ComponentRole = ComponentRole.OUTGOING,
    clearance_um: int = 0,
    position_uncertainty_mm: float = 0.0,
    geometry_unit: GeometryUnit = "mm",
    mandatory_prefixes: dict[FieldType, str] | None = None,
    require_paired_name_strength: bool = False,
) -> ComponentOutcome:
    """Score one retained piece across all required fields under strict 3-state semantics (Report pp. 7, 11)."""
    if clearance_um < 0:
        raise ValueError(f"clearance_um must be >= 0, got {clearance_um!r}")
    if not math.isfinite(position_uncertainty_mm) or position_uncertainty_mm < 0.0:
        raise ValueError(
            f"position_uncertainty_mm must be finite and >= 0, got {position_uncertainty_mm!r}"
        )
    clearance = to_geometry_units(clearance_um, "um", geometry_unit, field_name="clearance_um")
    uncertainty = to_geometry_units(
        position_uncertainty_mm, "mm", geometry_unit, field_name="position_uncertainty_mm"
    )
    prefixes = mandatory_prefixes or {}

    active_instances = [i for i in instances if i.review_state != ReviewState.REJECTED]

    # Classify every candidate instance geometrically & semantically
    verified_hits: dict[FieldType, list[Instance]] = {f: [] for f in required_fields}
    uncertain_hits: dict[FieldType, list[Instance]] = {f: [] for f in required_fields}
    all_by_field: dict[FieldType, list[Instance]] = {f: [] for f in required_fields}

    for inst in active_instances:
        if inst.type not in all_by_field:
            continue
        all_by_field[inst.type].append(inst)
        poly = _poly_to_shapely(inst.polygon)
        nominal_req = _expand_rect_or_poly(poly, clearance)
        pessimistic_req = _expand_rect_or_poly(poly, clearance + uncertainty)

        covered_nominal = _is_covered(retained_poly, nominal_req, geometry_unit=geometry_unit)
        covered_pessimistic = (
            covered_nominal
            if uncertainty <= 0.0
            else _is_covered(retained_poly, pessimistic_req, geometry_unit=geometry_unit)
        )

        # Check semantic completeness
        req_prefix = prefixes.get(inst.type)
        has_valid_text = (
            inst.observation_state == ObservationState.VISIBLE
            and inst.raw is not None
            and len(inst.raw.strip()) > 0
            and (req_prefix is None or inst.raw.startswith(req_prefix))
        )
        is_confirmed = inst.review_state in (ReviewState.CONFIRMED, ReviewState.EDITED)

        if has_valid_text and is_confirmed and covered_pessimistic:
            verified_hits[inst.type].append(inst)
        elif (
            covered_nominal
            and (
                not covered_pessimistic
                or inst.observation_state == ObservationState.UNREADABLE
                or inst.review_state in (ReviewState.UNREVIEWED, ReviewState.BLOCKED_CONFLICT)
            )
            and (req_prefix is None or inst.raw is None or inst.raw.startswith(req_prefix))
        ):
            # Plausible mark inside nominal footprint whose reading or boundary is unresolved -> UNKNOWN
            uncertain_hits[inst.type].append(inst)

    # Enforce paired NAME + STRENGTH context when requested (Report pp. 11, 16, 22)
    if (
        require_paired_name_strength
        and FieldType.NAME in verified_hits
        and FieldType.STRENGTH in verified_hits
    ):
        name_groups = {
            i.semantic_group for i in verified_hits[FieldType.NAME] if i.semantic_group is not None
        }
        str_groups = {
            i.semantic_group
            for i in verified_hits[FieldType.STRENGTH]
            if i.semantic_group is not None
        }
        valid_groups = name_groups & str_groups
        verified_hits[FieldType.NAME] = [
            i for i in verified_hits[FieldType.NAME] if i.semantic_group in valid_groups
        ]
        verified_hits[FieldType.STRENGTH] = [
            i for i in verified_hits[FieldType.STRENGTH] if i.semantic_group in valid_groups
        ]

    outcomes: list[FieldOutcome] = []
    for ftype in required_fields:
        if verified_hits[ftype]:
            witness = verified_hits[ftype][0]
            outcomes.append(
                FieldOutcome(
                    field=ftype,
                    state=FieldOutcomeState.PRESERVED,
                    retained_instance_id=witness.instance_id,
                )
            )
        elif uncertain_hits[ftype]:
            cand = uncertain_hits[ftype][0]
            outcomes.append(
                FieldOutcome(
                    field=ftype,
                    state=FieldOutcomeState.UNKNOWN,
                    note=cand.issue or "Unresolved observation or boundary uncertainty",
                )
            )
        else:
            reason = _diagnose_missing_reason(
                candidates=all_by_field[ftype],
                retained_poly=retained_poly,
                unclipped_poly=unclipped_poly,
                clearance=clearance,
                geometry_unit=geometry_unit,
            )
            outcomes.append(
                FieldOutcome(
                    field=ftype,
                    state=FieldOutcomeState.MISSING,
                    missing_reason=reason,
                )
            )

    states = {fo.state for fo in outcomes}
    if FieldOutcomeState.MISSING in states:
        status = ComponentStatus.FAILED_MISSING
    elif FieldOutcomeState.UNKNOWN in states:
        status = ComponentStatus.UNRESOLVED_UNKNOWN
    else:
        status = ComponentStatus.COMPLETE

    return ComponentOutcome(
        component_id=component_id,
        role=role,
        cell_ids=list(cell_ids),
        field_outcomes=outcomes,
        status=status,
    )


def _diagnose_missing_reason(
    candidates: Sequence[Instance],
    retained_poly: BaseGeometry,
    unclipped_poly: BaseGeometry,
    clearance: float,
    *,
    geometry_unit: GeometryUnit = "mm",
) -> MissingReason:
    if not candidates:
        return MissingReason.ABSENT_ON_SOURCE

    scale = _unit_scale(geometry_unit)
    inter_area_tol = 1e-12 * scale * scale
    any_loss_band = False
    any_severed = False
    any_truncated = False

    for inst in candidates:
        poly = _poly_to_shapely(inst.polygon)
        req = _expand_rect_or_poly(poly, clearance)
        if _is_covered(retained_poly, req, geometry_unit=geometry_unit):
            # Geometrically intact inside retained piece, but failed semantic/prefix/pairing context
            any_truncated = True
        elif _is_covered(unclipped_poly, poly, geometry_unit=geometry_unit) and not _is_covered(
            retained_poly, req, geometry_unit=geometry_unit
        ):
            if inst.observation_state == ObservationState.PARTIAL:
                any_truncated = True
            else:
                any_loss_band = True
        elif (
            poly.intersects(retained_poly)
            and poly.intersection(retained_poly).area > inter_area_tol
        ):
            if inst.observation_state == ObservationState.PARTIAL:
                any_truncated = True
            else:
                any_severed = True
        elif inst.observation_state == ObservationState.PARTIAL and poly.intersects(unclipped_poly):
            any_truncated = True

    if any_loss_band:
        return MissingReason.WITHIN_LOSS_BAND
    if any_severed:
        return MissingReason.SEVERED
    if any_truncated:
        return MissingReason.TRUNCATED_ON_SOURCE
    return MissingReason.OUTSIDE


def evaluate_event(
    geometry: StripGeometry,
    event: SeparationEventSpec,
    instances: Sequence[Instance],
    scenario: JointScenario,
    required_fields: Sequence[FieldType],
    *,
    clearance_um: int = 0,
    repeat_pitch_mm: float | None = None,
    position_uncertainty_mm: float = 0.0,
    mandatory_prefixes: dict[FieldType, str] | None = None,
    require_paired_name_strength: bool = False,
) -> EventOutcome:
    """Evaluate outgoing piece D and every stock piece R_1..R_m without pooling across pieces (Report p. 11)."""
    realized = realize_instances_for_scenario(
        instances=instances,
        geometry=geometry,
        scenario=scenario,
        repeat_pitch_mm=repeat_pitch_mm,
    )

    out_ret = build_retained_polygon(
        geometry,
        event.outgoing_cells,
        event.cut_seam_ids,
        extra_seam_loss_mm=scenario.seam_loss_band,
    )
    out_unclipped = build_retained_polygon(geometry, event.outgoing_cells, ())
    outgoing_comp = evaluate_component(
        component_id=f"out-{''.join(event.outgoing_cells)}",
        cell_ids=event.outgoing_cells,
        retained_poly=out_ret,
        unclipped_poly=out_unclipped,
        instances=realized,
        required_fields=required_fields,
        role=ComponentRole.OUTGOING,
        clearance_um=clearance_um,
        position_uncertainty_mm=position_uncertainty_mm,
        geometry_unit=geometry.unit,
        mandatory_prefixes=mandatory_prefixes,
        require_paired_name_strength=require_paired_name_strength,
    )

    stock_outcomes: list[ComponentOutcome] = []
    incomplete_units = 0
    for s_cells in event.stock_components:
        s_ret = build_retained_polygon(
            geometry,
            s_cells,
            event.cut_seam_ids,
            extra_seam_loss_mm=scenario.seam_loss_band,
        )
        s_unclipped = build_retained_polygon(geometry, s_cells, ())
        s_comp = evaluate_component(
            component_id=f"stock-{''.join(s_cells)}",
            cell_ids=s_cells,
            retained_poly=s_ret,
            unclipped_poly=s_unclipped,
            instances=realized,
            required_fields=required_fields,
            role=ComponentRole.STOCK,
            clearance_um=clearance_um,
            position_uncertainty_mm=position_uncertainty_mm,
            geometry_unit=geometry.unit,
            mandatory_prefixes=mandatory_prefixes,
            require_paired_name_strength=require_paired_name_strength,
        )
        stock_outcomes.append(s_comp)
        if not s_comp.is_complete:
            incomplete_units += len(s_cells)

    out_pass = outgoing_comp.is_complete
    if not stock_outcomes:
        stock_pass: bool | None = None
        joint_pass = out_pass
    else:
        stock_pass = all(sc.is_complete for sc in stock_outcomes)
        joint_pass = out_pass and stock_pass

    return EventOutcome(
        event_id=event.event_id,
        scenario_id=scenario.scenario_id,
        outgoing_cells=list(event.outgoing_cells),
        outgoing=outgoing_comp,
        stock_components=stock_outcomes,
        outgoing_passes=out_pass,
        stock_passes=stock_pass,
        joint_passes=joint_pass,
        incomplete_stock_units=incomplete_units,
    )
