"""Separate hypothetical DESIGN_SIMULATION builder, 3 real-engine optimization modes, & fragment comparator.

Strictly offline and non-regulatory:
- ZERO LLM calls; ZERO hardcoded CGJ/BEG/CH solutions.
- Every optimization result comes directly from real ``backend.engine``
  (``run_audit``, ``run_optimize``, ``run_budget``, ``verify_candidate_independently``).
- Never mutates an immutable ``PHOTO_AUDIT`` ``ConfirmedDesignHandoff``; requires explicit
  reviewer acceptance of hypothetical assumptions and clearly labels any opted-in
  ``[SYNTHETIC_PLACEHOLDER]`` values.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry import box as shapely_box

from backend.engine.audit import (
    _PieceEvaluatorCache,
    resolve_primary_events_and_weights,
    run_audit,
)
from backend.engine.containment import _poly_to_shapely, _unit_scale, to_geometry_units
from backend.engine.solver import _compute_used_area_by_layer, run_budget, run_optimize
from backend.engine.topology import SeparationEventSpec, evaluate_custom_selection
from backend.engine.validate import validate_design
from backend.vision.reviewer_workflow import ConfirmedDesignHandoff
from shared.schemas import (
    AnchorSite,
    AuditPlan,
    AuditRequest,
    BaselineFloors,
    BudgetRequest,
    CellGeometry,
    DesignDelta,
    DesignSnapshot,
    EventOutcome,
    EvidenceLevel,
    FieldOutcomeState,
    FieldType,
    Instance,
    JointScenario,
    LayerOffsetSpec,
    LayerType,
    ObservationState,
    OptimizeRequest,
    PlacementPermission,
    Point2D,
    Polygon2D,
    ProcessProfile,
    RepetitionBounds,
    ReviewState,
    ScarcityBound,
    SolverProofStatus,
    SourceRevision,
    StripGeometry,
    TextTemplate,
    Transform2D,
    ValidateRequest,
    ValidateResponse,
    compute_canonical_digest,
)
from shared.schemas.fixtures.builder import build_canonical_2x5_design, build_grid_geometry

SYNTHETIC_PLACEHOLDER_PREFIX = "[SYNTHETIC_PLACEHOLDER]"
_SCALE_EVIDENCE_SIMULATION = "hypothetical_design_simulation_assumed_dimensions"
_NON_REGULATORY_DISCLAIMER = (
    "Engineering design-simulation prototype only. Hypothetical physical dimensions and process "
    "assumptions are NOT calibrated measurements and do NOT constitute regulatory approval, "
    "clinical advice, manufacturing readiness, or pack release permission."
)

PlacementGranularity = Literal["independent_fields", "grouped_packets"]
RedesignMode = Literal["fixed_budget", "additional_budget", "min_budget_target"]


def _rect(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(
        points=[
            Point2D(x=x0, y=y0),
            Point2D(x=x1, y=y0),
            Point2D(x=x1, y=y1),
            Point2D(x=x0, y=y1),
        ]
    )


def _default_field_templates() -> list[FieldTemplateAssumptions]:
    return [
        FieldTemplateAssumptions(
            field=FieldType.NAME,
            width_mm=16.0,
            height_mm=3.6,
            layer=LayerType.REGISTERED_ARTWORK,
        ),
        FieldTemplateAssumptions(
            field=FieldType.STRENGTH,
            width_mm=14.0,
            height_mm=3.6,
            layer=LayerType.REGISTERED_ARTWORK,
        ),
        FieldTemplateAssumptions(
            field=FieldType.BATCH,
            width_mm=16.0,
            height_mm=3.6,
            layer=LayerType.VARIABLE_CODER,
        ),
        FieldTemplateAssumptions(
            field=FieldType.EXPIRY,
            width_mm=16.0,
            height_mm=3.6,
            layer=LayerType.VARIABLE_CODER,
        ),
    ]


def _default_measured_vs_assumed() -> dict[str, Literal["measured", "assumed"]]:
    return {
        "cell_partition_topology": "measured",
        "confirmed_text_values": "measured",
        "strip_width_mm": "assumed",
        "strip_height_mm": "assumed",
        "pocket_margin_mm": "assumed",
        "printable_margin_mm": "assumed",
        "reserved_zones_mm": "assumed",
        "field_templates": "assumed",
        "layer_area_limits_mm2": "assumed",
        "clearance_um": "assumed",
        "seam_loss_band_mm": "assumed",
        "artwork_drift_mm": "assumed",
        "coder_drift_mm": "assumed",
        "synthetic_placeholders": "assumed",
    }


# ---------------------------------------------------------------------------
# Pydantic DTOs
# ---------------------------------------------------------------------------
class FieldTemplateAssumptions(BaseModel):
    """Per-field physical template assumption for hypothetical DESIGN_SIMULATION."""

    model_config = ConfigDict(frozen=True)

    field: FieldType
    width_mm: float = Field(gt=0.0)
    height_mm: float = Field(gt=0.0)
    layer: LayerType
    allocated_area_mm2: float | None = Field(default=None, gt=0.0)
    mandatory_prefix: str | None = None
    min_copies: int = Field(default=1, ge=0)
    max_copies: int | None = Field(default=None, ge=1)

    @property
    def effective_area_mm2(self) -> float:
        return (
            self.allocated_area_mm2
            if self.allocated_area_mm2 is not None
            else round(self.width_mm * self.height_mm, 6)
        )


class HypotheticalRedesignAssumptions(BaseModel):
    """Explicitly accepted hypothetical parameters bridging PHOTO_AUDIT -> DESIGN_SIMULATION."""

    model_config = ConfigDict(frozen=True)

    source_strip_id: str = Field(min_length=1)
    source_photo_revision_id: str = Field(min_length=1)
    source_photo_revision_digest: str = Field(min_length=1)
    source_evidence_level: Literal["photo_audit"] = "photo_audit"

    assumptions_accepted_by_reviewer: bool = False
    reviewer: str = ""

    measured_vs_assumed: dict[str, Literal["measured", "assumed"]] = Field(
        default_factory=_default_measured_vs_assumed
    )

    strip_width_mm: float = Field(gt=0.0)
    strip_height_mm: float = Field(gt=0.0)
    pocket_margin_mm: float = Field(default=0.5, ge=0.0)
    printable_margin_mm: float = Field(default=1.0, ge=0.0)
    reserved_zones_mm: list[Polygon2D] = Field(default_factory=list)
    field_templates: list[FieldTemplateAssumptions] = Field(
        default_factory=_default_field_templates
    )
    grouped_packet_width_mm: float | None = Field(default=None, gt=0.0)
    grouped_packet_height_mm: float | None = Field(default=None, gt=0.0)
    grouped_packet_area_mm2: float | None = Field(default=None, gt=0.0)
    placement_granularity: PlacementGranularity = "independent_fields"
    allow_relocation_of_existing: bool = True
    layer_area_limits_mm2: dict[str, float] = Field(default_factory=dict)
    clearance_um: int = Field(default=0, ge=0)
    seam_loss_band_mm: float = Field(default=0.0, ge=0.0)
    artwork_drift_mm: float = Field(default=0.0, ge=0.0)
    coder_drift_mm: float = Field(default=0.0, ge=0.0)
    max_extra_copies: int = Field(default=1, ge=0, le=20)
    synthetic_placeholders: dict[str, str] = Field(default_factory=dict)


class SimulationBuildResult(BaseModel):
    """Validated DESIGN_SIMULATION snapshot, frozen AuditPlan, and honest fit diagnostics."""

    model_config = ConfigDict(frozen=True)

    snapshot: DesignSnapshot
    plan: AuditPlan
    assumptions_summary: dict[str, Any]
    fit_warnings: list[str] = Field(default_factory=list)
    anchor_count_by_field: dict[str, int] = Field(default_factory=dict)
    blockers: list[str] = Field(default_factory=list)
    validation: ValidateResponse


class PerFieldRetentionKPI(BaseModel):
    """Per-field outgoing and joint survivability across identical frozen events."""

    model_config = ConfigDict(frozen=True)

    field: FieldType
    outgoing_preserved_events: int = Field(ge=0)
    outgoing_total_events: int = Field(ge=0)
    outgoing_rate: float = Field(ge=0.0, le=1.0)
    joint_preserved_events: int = Field(ge=0)
    joint_total_events: int = Field(ge=0)
    joint_rate: float = Field(ge=0.0, le=1.0)


class DesignKPISnapshot(BaseModel):
    """Consistent-denominator KPIs for one design snapshot on frozen events & scenarios."""

    model_config = ConfigDict(frozen=True)

    total_events: int = Field(ge=0)
    joint_successes: int = Field(ge=0)
    joint_rate: float = Field(ge=0.0, le=1.0)
    outgoing_successes: int = Field(ge=0)
    outgoing_rate: float = Field(ge=0.0, le=1.0)
    stock_successes: int = Field(ge=0)
    stock_rate: float = Field(ge=0.0, le=1.0)
    singleton_successes: int = Field(ge=0)
    singleton_total: int = Field(ge=0)
    singleton_rate: float = Field(ge=0.0, le=1.0)
    pair_successes: int = Field(ge=0)
    pair_total: int = Field(ge=0)
    pair_rate: float = Field(ge=0.0, le=1.0)
    per_field_retention: dict[str, PerFieldRetentionKPI] = Field(default_factory=dict)
    area_by_layer_mm2: dict[str, float] = Field(default_factory=dict)
    total_area_mm2: float = Field(ge=0.0)
    copy_counts_by_field: dict[str, int] = Field(default_factory=dict)


class TemplateOverflowViolation(BaseModel):
    """Flags any instance whose physical bounding box exceeds its assigned TextTemplate."""

    model_config = ConfigDict(frozen=True)

    instance_id: str
    field: FieldType
    layer: LayerType
    instance_width_mm: float
    instance_height_mm: float
    template_id: str | None = None
    template_width_mm: float
    template_height_mm: float
    reason: str


class FrontierSolutionPoint(BaseModel):
    """One Pareto frontier point with ACTUAL verified polygons resolved via run_optimize."""

    model_config = ConfigDict(frozen=True)

    extra_copies: int = Field(ge=0)
    extra_area_mm2: float = Field(ge=0.0)
    achieved_joint_fraction: float = Field(ge=0.0, le=1.0)
    achieved_outgoing_fraction: float = Field(ge=0.0, le=1.0)
    solver_status: SolverProofStatus
    selected_cells: list[str] = Field(default_factory=list)
    selected_instances: list[Instance] = Field(default_factory=list)
    independent_check_passed: bool = False


class RedesignOptimizationResult(BaseModel):
    """Complete verified before/after outcome of a real-engine redesign optimization run."""

    model_config = ConfigDict(frozen=True)

    mode: RedesignMode
    evidence_level: EvidenceLevel
    solver_status: SolverProofStatus
    elapsed_s: float = Field(ge=0.0)
    independent_check_passed: bool
    accepted_under_floors: bool
    baseline_snapshot: DesignSnapshot
    optimized_snapshot: DesignSnapshot | None = None
    plan: AuditPlan
    baseline_kpi: DesignKPISnapshot
    optimized_kpi: DesignKPISnapshot | None = None
    original_area_mm2: float = Field(ge=0.0)
    optimized_area_mm2: float = Field(ge=0.0)
    added_area_mm2: float
    added_copies_by_field: dict[str, int] = Field(default_factory=dict)
    removed_copies_by_field: dict[str, int] = Field(default_factory=dict)
    relocated_copies_by_field: dict[str, int] = Field(default_factory=dict)
    template_overflow_violations: list[TemplateOverflowViolation] = Field(default_factory=list)
    newly_recovered_event_ids: list[str] = Field(default_factory=list)
    unchanged_failure_event_ids: list[str] = Field(default_factory=list)
    passing_event_ids: list[str] = Field(default_factory=list)
    regression_event_ids: list[str] = Field(default_factory=list)
    scarcity_bound: ScarcityBound | None = None
    frontier: list[FrontierSolutionPoint] = Field(default_factory=list)
    failure_reason: str | None = None
    diagnostic_message: str | None = None
    delta: DesignDelta | None = None


class FragmentComparisonResult(BaseModel):
    """Exact before/after field outcome comparison for one separation event & scenario."""

    model_config = ConfigDict(frozen=True)

    event_id: str
    scenario_id: str
    outgoing_cells: list[str]
    stock_components_cells: list[list[str]]
    cut_seam_ids: list[str]
    baseline_event: EventOutcome
    optimized_event: EventOutcome
    baseline_outgoing_fields: dict[str, FieldOutcomeState]
    optimized_outgoing_fields: dict[str, FieldOutcomeState]
    baseline_stock_fields: list[dict[str, FieldOutcomeState]]
    optimized_stock_fields: list[dict[str, FieldOutcomeState]]
    recovered_joint: bool
    regressed_joint: bool
    recovered_outgoing: bool
    regressed_outgoing: bool


# ---------------------------------------------------------------------------
# Geometry & Template Placement Helpers (Zero Silent Shrinking)
# ---------------------------------------------------------------------------
def _scale_polygon(
    poly: Polygon2D,
    ox0: float,
    oy0: float,
    sx: float,
    sy: float,
) -> Polygon2D:
    return Polygon2D(points=[Point2D(x=(p.x - ox0) * sx, y=(p.y - oy0) * sy) for p in poly.points])


def _format_placeholder(raw_value: str) -> str:
    cleaned = raw_value.strip()
    if cleaned.startswith(SYNTHETIC_PLACEHOLDER_PREFIX):
        return cleaned
    return f"{SYNTHETIC_PLACEHOLDER_PREFIX} {cleaned}"


def _find_non_overlapping_slot(
    printable_geom: Any,
    keep_out_bounds: tuple[float, float, float, float] | None,
    w_mm: float,
    h_mm: float,
    occupied: Sequence[ShapelyPolygon],
    clearance_mm: float,
) -> ShapelyPolygon | None:
    """Find an exact-size (w_mm x h_mm) axis-aligned box inside printable_geom (never shrinks!)."""
    if printable_geom.is_empty or printable_geom.area < w_mm * h_mm - 1e-6:
        return None

    bx0, by0, bx1, by1 = printable_geom.bounds
    candidate_strips: list[tuple[float, float, float, float]] = [(bx0, by0, bx1, by1)]
    if keep_out_bounds is not None:
        kx0, ky0, kx1, ky1 = keep_out_bounds
        candidate_strips = [
            (bx0, by0, bx1, min(by1, ky0)),  # top band above pocket
            (bx0, max(by0, ky1), bx1, by1),  # bottom band below pocket
            (bx0, by0, min(bx1, kx0), by1),  # left band
            (max(bx0, kx1), by0, bx1, by1),  # right band
            (bx0, by0, bx1, by1),  # full inset fallback
        ]

    eps = 1e-6
    for sx0, sy0, sx1, sy1 in candidate_strips:
        sw = sx1 - sx0
        sh = sy1 - sy0
        if sw + eps < w_mm or sh + eps < h_mm:
            continue

        cx = 0.5 * (sx0 + sx1)
        x_candidates = [
            cx - 0.5 * w_mm,
            sx0 + 1e-4,
            sx1 - w_mm - 1e-4,
        ]
        # Stack vertical positions across strip height so multiple templates can share a band
        y_step = max(0.5, h_mm + max(clearance_mm, 0.25))
        y_candidates: list[float] = []
        y_cur = sy0 + 1e-4
        while y_cur + h_mm <= sy1 + eps:
            y_candidates.append(y_cur)
            y_cur += y_step
        y_candidates.append(max(sy0, sy1 - h_mm - 1e-4))
        y_candidates.append(0.5 * (sy0 + sy1) - 0.5 * h_mm)

        for rx0 in x_candidates:
            rx1 = rx0 + w_mm
            if rx0 < sx0 - eps or rx1 > sx1 + eps:
                continue
            for ry0 in y_candidates:
                ry1 = ry0 + h_mm
                if ry0 < sy0 - eps or ry1 > sy1 + eps:
                    continue
                cand = shapely_box(rx0, ry0, rx1, ry1)
                if not printable_geom.buffer(1e-6).covers(cand):
                    continue
                if any(
                    cand.intersection(occ).area > 1e-6
                    or (clearance_mm > 0.0 and cand.distance(occ) < clearance_mm - 1e-6)
                    for occ in occupied
                ):
                    continue
                return cand

    return None


def _build_joint_scenarios(assumptions: HypotheticalRedesignAssumptions) -> list[JointScenario]:
    scenarios = [
        JointScenario(
            scenario_id="nominal",
            seam_loss_band=assumptions.seam_loss_band_mm,
            is_nominal=True,
        )
    ]
    ad = assumptions.artwork_drift_mm
    cd = assumptions.coder_drift_mm
    if ad > 0.0 or cd > 0.0:
        for idx, (sx, sy) in enumerate(((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0))):
            scenarios.append(
                JointScenario(
                    scenario_id=f"drift-{idx + 1}",
                    artwork_dx=sx * ad,
                    artwork_dy=sy * ad,
                    coder_dx=sx * cd,
                    coder_dy=sy * cd,
                    seam_loss_band=assumptions.seam_loss_band_mm,
                    is_nominal=False,
                )
            )
    return scenarios


def _step_area_by_layer(process_profile: ProcessProfile) -> dict[str, float]:
    """Per-layer area required to add +1 copy of each distinct template field-set."""
    by_pair: dict[tuple[str, frozenset[FieldType]], float] = {}
    for tpl in process_profile.text_templates:
        key = (tpl.layer.value, frozenset(tpl.fields))
        by_pair[key] = max(by_pair.get(key, 0.0), tpl.allocated_area_mm2)
    out: dict[str, float] = defaultdict(float)
    for (lk, _), area in by_pair.items():
        out[lk] += area
    return dict(out)


def check_template_overflow(
    instances: Sequence[Instance],
    process_profile: ProcessProfile,
    *,
    geometry_unit: Literal["mm", "um", "px", "normalized"] = "mm",
) -> list[TemplateOverflowViolation]:
    """Flag any active movable instance whose bounding box exceeds its assigned TextTemplate."""
    if geometry_unit not in ("mm", "um"):
        return []
    scale = _unit_scale(geometry_unit)
    templates = process_profile.text_templates
    violations: list[TemplateOverflowViolation] = []

    for inst in instances:
        if (
            inst.review_state == ReviewState.REJECTED
            or inst.permission == PlacementPermission.LOCKED
        ):
            continue
        matched: TextTemplate | None = None
        if inst.semantic_group:
            for tpl in templates:
                if (
                    tpl.layer == inst.layer
                    and tpl.template_id in inst.semantic_group
                    and inst.type in tpl.fields
                ):
                    matched = tpl
                    break
        if matched is None:
            for tpl in templates:
                if tpl.layer == inst.layer and inst.type in tpl.fields:
                    matched = tpl
                    break
        if matched is None:
            continue

        xs = [p.x for p in inst.polygon.points]
        ys = [p.y for p in inst.polygon.points]
        inst_w_mm = (max(xs) - min(xs)) / scale
        inst_h_mm = (max(ys) - min(ys)) / scale
        tpl_w_mm = to_geometry_units(matched.width, matched.unit, "mm", field_name="template.width")
        tpl_h_mm = to_geometry_units(
            matched.height, matched.unit, "mm", field_name="template.height"
        )
        if inst_w_mm > tpl_w_mm + 1e-5 or inst_h_mm > tpl_h_mm + 1e-5:
            violations.append(
                TemplateOverflowViolation(
                    instance_id=inst.instance_id,
                    field=inst.type,
                    layer=inst.layer,
                    instance_width_mm=round(inst_w_mm, 6),
                    instance_height_mm=round(inst_h_mm, 6),
                    template_id=matched.template_id,
                    template_width_mm=round(tpl_w_mm, 6),
                    template_height_mm=round(tpl_h_mm, 6),
                    reason=(
                        f"Instance bbox ({inst_w_mm:.2f}x{inst_h_mm:.2f} mm) exceeds "
                        f"template {matched.template_id!r} ({tpl_w_mm:.2f}x{tpl_h_mm:.2f} mm)."
                    ),
                )
            )
    return violations


# ---------------------------------------------------------------------------
# 1. PHOTO_AUDIT -> DESIGN_SIMULATION Bridge
# ---------------------------------------------------------------------------
def build_design_simulation_snapshot(
    handoff: ConfirmedDesignHandoff,
    assumptions: HypotheticalRedesignAssumptions,
) -> SimulationBuildResult:
    """Create a NEW DESIGN_SIMULATION snapshot from an immutable PHOTO_AUDIT handoff."""
    if not assumptions.assumptions_accepted_by_reviewer:
        raise ValueError(
            "Hypothetical redesign assumptions must be explicitly accepted by reviewer "
            "(assumptions_accepted_by_reviewer=True) before building a DESIGN_SIMULATION snapshot."
        )
    if handoff.strip_id != assumptions.source_strip_id:
        raise ValueError(
            f"Provenance strip_id mismatch: handoff={handoff.strip_id!r} "
            f"vs assumptions={assumptions.source_strip_id!r}"
        )
    if handoff.child_revision.revision_id != assumptions.source_photo_revision_id:
        raise ValueError(
            f"Provenance revision_id mismatch: handoff={handoff.child_revision.revision_id!r} "
            f"vs assumptions={assumptions.source_photo_revision_id!r}"
        )
    if handoff.child_revision.revision_digest != assumptions.source_photo_revision_digest:
        raise ValueError(
            f"Provenance revision_digest mismatch: handoff={handoff.child_revision.revision_digest!r} "
            f"vs assumptions={assumptions.source_photo_revision_digest!r}"
        )
    if handoff.child_revision.evidence_level != EvidenceLevel.PHOTO_AUDIT:
        raise ValueError(
            f"Expected source handoff at EvidenceLevel.PHOTO_AUDIT, got "
            f"{handoff.child_revision.evidence_level.value!r}"
        )

    # 1. Scale geometry cleanly from source px frame into hypothetical [0, W_mm] x [0, H_mm]
    outline_xs = [p.x for p in handoff.geometry.oriented_outline.points]
    outline_ys = [p.y for p in handoff.geometry.oriented_outline.points]
    ox0, ox1 = min(outline_xs), max(outline_xs)
    oy0, oy1 = min(outline_ys), max(outline_ys)
    src_w, src_h = ox1 - ox0, oy1 - oy0
    if src_w <= 0.0 or src_h <= 0.0:
        raise ValueError("Source handoff geometry has degenerate oriented_outline bounds")
    sx = assumptions.strip_width_mm / src_w
    sy = assumptions.strip_height_mm / src_h

    scaled_cells: list[CellGeometry] = []
    cell_poly_map: dict[str, ShapelyPolygon] = {}
    for cell in handoff.geometry.cells:
        sp = _scale_polygon(cell.polygon, ox0, oy0, sx, sy)
        sko = (
            _scale_polygon(cell.pocket_keep_out, ox0, oy0, sx, sy)
            if cell.pocket_keep_out is not None
            else None
        )
        sc = CellGeometry(
            cell_id=cell.cell_id,
            row=cell.row,
            col=cell.col,
            polygon=sp,
            pocket_keep_out=sko,
            label=cell.label,
        )
        scaled_cells.append(sc)
        cell_poly_map[cell.cell_id] = _poly_to_shapely(sp)

    scaled_seams = [
        s.model_copy(
            update={
                "points": [Point2D(x=(p.x - ox0) * sx, y=(p.y - oy0) * sy) for p in s.points],
                "kerf_width": s.kerf_width * min(sx, sy),
                "uncertainty_band": s.uncertainty_band * min(sx, sy),
            }
        )
        for s in handoff.geometry.seam_polylines
    ]
    scaled_pre_edges = [
        s.model_copy(
            update={
                "points": [Point2D(x=(p.x - ox0) * sx, y=(p.y - oy0) * sy) for p in s.points],
                "kerf_width": s.kerf_width * min(sx, sy),
                "uncertainty_band": s.uncertainty_band * min(sx, sy),
            }
        )
        for s in handoff.geometry.pre_existing_edges
    ]

    sim_geometry = StripGeometry(
        geometry_id=f"sim-geom-{handoff.strip_id}",
        unit="mm",
        oriented_outline=_scale_polygon(handoff.geometry.oriented_outline, ox0, oy0, sx, sy),
        grid_shape=handoff.geometry.grid_shape,
        cells=scaled_cells,
        neighbor_pairs=list(handoff.geometry.neighbor_pairs),
        seam_polylines=scaled_seams,
        pre_existing_edges=scaled_pre_edges,
        path_policy=handoff.geometry.path_policy,
        default_loss_band=assumptions.seam_loss_band_mm,
    )

    # 2. Build TextTemplates according to placement_granularity (NEVER shrinking dimensions!)
    tpl_assump_by_field: dict[FieldType, FieldTemplateAssumptions] = {
        ft_a.field: ft_a for ft_a in assumptions.field_templates
    }
    for ft in FieldType:
        if ft not in tpl_assump_by_field:
            default_map = {d.field: d for d in _default_field_templates()}
            tpl_assump_by_field[ft] = default_map[ft]

    text_templates: list[TextTemplate] = []
    if assumptions.placement_granularity == "grouped_packets":
        pkt_w = assumptions.grouped_packet_width_mm or max(
            t.width_mm for t in tpl_assump_by_field.values()
        )
        pkt_h = assumptions.grouped_packet_height_mm or sum(
            t.height_mm for t in tpl_assump_by_field.values()
        )
        pkt_area = assumptions.grouped_packet_area_mm2 or round(pkt_w * pkt_h, 6)
        text_templates.append(
            TextTemplate(
                template_id="tpl-sim-packet-4field",
                fields=list(FieldType),
                layer=LayerType.REGISTERED_ARTWORK,
                width=pkt_w,
                height=pkt_h,
                unit="mm",
                allocated_area_mm2=pkt_area,
            )
        )
    else:
        for ft in FieldType:
            ta = tpl_assump_by_field[ft]
            text_templates.append(
                TextTemplate(
                    template_id=f"tpl-sim-{ft.value.lower()}",
                    fields=[ft],
                    layer=ta.layer,
                    width=ta.width_mm,
                    height=ta.height_mm,
                    unit="mm",
                    allocated_area_mm2=ta.effective_area_mm2,
                    mandatory_prefix=ta.mandatory_prefix,
                )
            )

    # 3. Generate valid candidate AnchorSites inside printable cell areas (checking keep-outs & reserved zones)
    clearance_mm = assumptions.clearance_um / 1000.0
    reserved_polys = [_poly_to_shapely(rz) for rz in assumptions.reserved_zones_mm]
    anchors: list[AnchorSite] = []
    fit_warnings: list[str] = []
    anchor_count_by_field: dict[str, int] = {ft.value: 0 for ft in FieldType}

    for cell in scaled_cells:
        cpoly = cell_poly_map[cell.cell_id]
        printable = (
            cpoly.buffer(-assumptions.printable_margin_mm, join_style="mitre")
            if assumptions.printable_margin_mm > 0.0
            else cpoly
        )
        ko_bounds: tuple[float, float, float, float] | None = None
        if cell.pocket_keep_out is not None:
            ko_poly = _poly_to_shapely(cell.pocket_keep_out)
            ko_buf = (
                ko_poly.buffer(assumptions.pocket_margin_mm, join_style="mitre")
                if assumptions.pocket_margin_mm > 0.0
                else ko_poly
            )
            ko_bounds = ko_buf.bounds
            printable = printable.difference(ko_buf)
        for rz_poly in reserved_polys:
            printable = printable.difference(rz_poly)

        occupied_by_layer: dict[LayerType, list[ShapelyPolygon]] = defaultdict(list)
        for tpl in text_templates:
            slot = _find_non_overlapping_slot(
                printable,
                ko_bounds,
                tpl.width,
                tpl.height,
                occupied_by_layer[tpl.layer],
                clearance_mm,
            )
            if slot is None:
                fit_warnings.append(
                    f"Cell {cell.cell_id}: template {tpl.template_id!r} "
                    f"({tpl.width:.2f}x{tpl.height:.2f} mm) does not fit inside printable area "
                    "after margins/keep-outs (not shrunk)."
                )
                continue
            occupied_by_layer[tpl.layer].append(slot)
            sx0, sy0, sx1, sy1 = slot.bounds
            anchors.append(
                AnchorSite(
                    anchor_id=f"anc-{cell.cell_id}-{tpl.template_id}",
                    cell_id=cell.cell_id,
                    layer=tpl.layer,
                    polygon=_rect(sx0, sy0, sx1, sy1),
                    allowed_template_ids=[tpl.template_id],
                )
            )
            for ft in tpl.fields:
                anchor_count_by_field[ft.value] += 1

    # 4. Scale instances into mm, apply opted-in [SYNTHETIC_PLACEHOLDER] ONLY to NEW snapshot
    blockers: list[str] = []
    synthetic_placeholders_used: dict[str, str] = {}
    sim_instances: list[Instance] = []

    confirmed_visible_fields: set[FieldType] = set()
    for inst in handoff.instances:
        if inst.review_state == ReviewState.REJECTED:
            continue
        if (
            inst.observation_state == ObservationState.VISIBLE
            and inst.raw
            and inst.raw.strip()
            and inst.review_state in (ReviewState.CONFIRMED, ReviewState.EDITED)
        ):
            confirmed_visible_fields.add(inst.type)

    anchors_by_layer_field: dict[
        tuple[LayerType, FieldType], list[tuple[AnchorSite, ShapelyPolygon]]
    ] = defaultdict(list)
    tpl_map = {t.template_id: t for t in text_templates}
    for anc in anchors:
        apoly = _poly_to_shapely(anc.polygon)
        for tid in anc.allowed_template_ids:
            if tid in tpl_map:
                for ft in tpl_map[tid].fields:
                    anchors_by_layer_field[(anc.layer, ft)].append((anc, apoly))

    for inst in handoff.instances:
        if inst.review_state == ReviewState.REJECTED:
            continue
        scaled_poly = _scale_polygon(inst.polygon, ox0, oy0, sx, sy)
        sp_shapely = _poly_to_shapely(scaled_poly)
        centroid = sp_shapely.centroid
        cell_hint = inst.cell_hint or next(
            (cid for cid, cp in cell_poly_map.items() if cp.buffer(1e-6).covers(centroid)),
            None,
        )

        # Check whether an unresolved required field is substituted by an opted-in placeholder
        raw_val = inst.raw
        approved_ref = inst.approved_value_ref
        obs_state = inst.observation_state
        rev_state = inst.review_state
        issue_val = inst.issue

        if (
            inst.type not in confirmed_visible_fields
            and inst.type.value in assumptions.synthetic_placeholders
            and assumptions.synthetic_placeholders[inst.type.value].strip()
        ):
            ph = _format_placeholder(assumptions.synthetic_placeholders[inst.type.value])
            raw_val = ph
            approved_ref = ph
            obs_state = ObservationState.VISIBLE
            rev_state = ReviewState.CONFIRMED
            issue_val = None
            synthetic_placeholders_used[inst.type.value] = ph
            confirmed_visible_fields.add(inst.type)

        # Determine safe permission: LOCKED unless relocation allowed AND instance sits inside an anchor
        perm = PlacementPermission.LOCKED
        if assumptions.allow_relocation_of_existing and obs_state == ObservationState.VISIBLE:
            fitting_anc = next(
                (
                    anc
                    for anc, apoly in anchors_by_layer_field.get((inst.layer, inst.type), [])
                    if apoly.buffer(1e-6).covers(sp_shapely)
                ),
                None,
            )
            if fitting_anc is not None:
                perm = PlacementPermission.MOVABLE
            else:
                fit_warnings.append(
                    f"Existing instance {inst.instance_id!r} ({inst.type.value}) lies outside "
                    "generated candidate anchors; kept LOCKED in simulation."
                )

        sim_instances.append(
            Instance(
                instance_id=f"sim-{inst.instance_id}",
                type=inst.type,
                raw=raw_val,
                approved_value_ref=approved_ref,
                semantic_group=None
                if assumptions.placement_granularity == "independent_fields"
                else inst.semantic_group,
                polygon=scaled_poly,
                layer=inst.layer,
                permission=perm,
                observation_state=obs_state,
                review_state=rev_state,
                cell_hint=cell_hint,
                issue=issue_val,
            )
        )

    # Check every required field has a confirmed value or opted-in placeholder
    for ft in FieldType:
        if ft in confirmed_visible_fields:
            continue
        ph_raw = assumptions.synthetic_placeholders.get(ft.value, "").strip()
        if ph_raw:
            ph = _format_placeholder(ph_raw)
            # Place synthetic placeholder in first available anchor if field was completely absent
            avail = anchors_by_layer_field.get((tpl_assump_by_field[ft].layer, ft), [])
            if not avail:
                blockers.append(
                    f"Cannot place synthetic placeholder for {ft.value}: no valid anchor fits."
                )
                continue
            anc0 = avail[0][0]
            sim_instances.append(
                Instance(
                    instance_id=f"sim-placeholder-{ft.value.lower()}",
                    type=ft,
                    raw=ph,
                    approved_value_ref=ph,
                    semantic_group=None,
                    polygon=anc0.polygon,
                    layer=anc0.layer,
                    permission=PlacementPermission.MOVABLE,
                    observation_state=ObservationState.VISIBLE,
                    review_state=ReviewState.CONFIRMED,
                    cell_hint=anc0.cell_id,
                )
            )
            synthetic_placeholders_used[ft.value] = ph
            confirmed_visible_fields.add(ft)
        else:
            blockers.append(
                f"Unresolved required field {ft.value}: no confirmed VISIBLE value in PHOTO_AUDIT "
                "handoff and no opted-in synthetic_placeholders entry supplied."
            )

    for ft in FieldType:
        if anchor_count_by_field[ft.value] == 0:
            blockers.append(
                f"No candidate AnchorSite fits template for required field {ft.value} "
                "without shrinking."
            )

    # 5. Build ProcessProfile (baseline area_limits_mm2 & repetition_bounds matching baseline counts)
    _, base_movable_area = _compute_used_area_by_layer(
        sim_instances, text_templates, geometry_unit="mm"
    )
    active_layers = sorted({t.layer.value for t in text_templates})
    area_limits: dict[str, float] = {}
    for lk in active_layers:
        if lk in assumptions.layer_area_limits_mm2:
            area_limits[lk] = max(
                assumptions.layer_area_limits_mm2[lk], base_movable_area.get(lk, 0.0)
            )
        else:
            area_limits[lk] = base_movable_area.get(lk, 0.0)

    rep_bounds: list[RepetitionBounds] = []
    for ft in FieldType:
        cur_cnt = sum(1 for i in sim_instances if i.type == ft)
        ta = tpl_assump_by_field[ft]
        min_c = min(ta.min_copies, cur_cnt) if cur_cnt > 0 else ta.min_copies
        max_c = max(cur_cnt, ta.max_copies) if ta.max_copies is not None else max(1, cur_cnt)
        rep_bounds.append(RepetitionBounds(field=ft, min_copies=min_c, max_copies=max_c))

    layer_offsets = [
        LayerOffsetSpec(
            layer=LayerType.REGISTERED_ARTWORK,
            relative_to="tooling",
            dx_offsets=[0.0]
            if assumptions.artwork_drift_mm == 0.0
            else [-assumptions.artwork_drift_mm, 0.0, assumptions.artwork_drift_mm],
            dy_offsets=[0.0]
            if assumptions.artwork_drift_mm == 0.0
            else [-assumptions.artwork_drift_mm, 0.0, assumptions.artwork_drift_mm],
            unit="mm",
        ),
        LayerOffsetSpec(
            layer=LayerType.VARIABLE_CODER,
            relative_to="foil",
            dx_offsets=[0.0]
            if assumptions.coder_drift_mm == 0.0
            else [-assumptions.coder_drift_mm, 0.0, assumptions.coder_drift_mm],
            dy_offsets=[0.0]
            if assumptions.coder_drift_mm == 0.0
            else [-assumptions.coder_drift_mm, 0.0, assumptions.coder_drift_mm],
            unit="mm",
        ),
    ]

    sim_profile = ProcessProfile(
        profile_id=f"sim-profile-{handoff.strip_id}-{assumptions.placement_granularity}",
        source="Hypothetical DESIGN_SIMULATION assumptions accepted by reviewer",
        unit="mm",
        layer_offsets=layer_offsets,
        reserved_fixtures=list(assumptions.reserved_zones_mm),
        text_templates=text_templates,
        anchors=anchors,
        repetition_bounds=rep_bounds,
        clearance_um=assumptions.clearance_um,
        area_limits_mm2=area_limits,
    )

    # 6. Derive NEW immutable SourceRevision at EvidenceLevel.DESIGN_SIMULATION
    sim_revision = SourceRevision(
        revision_id=f"sim-rev-{handoff.strip_id}-{handoff.child_revision.revision_digest[:8]}",
        parent_revision_id=handoff.child_revision.revision_id,
        design_id=f"sim-design-{handoff.strip_id}",
        product_id=handoff.child_revision.product_id,
        source_permission=handoff.child_revision.source_permission,
        artifact_digest=handoff.child_revision.artifact_digest,
        side="synthetic_flat",
        width=assumptions.strip_width_mm,
        height=assumptions.strip_height_mm,
        unit="mm",
        forward_transform=Transform2D.identity(),
        inverse_transform=Transform2D.identity(),
        scale_evidence=_SCALE_EVIDENCE_SIMULATION,
        evidence_level=EvidenceLevel.DESIGN_SIMULATION,
        reviewer=assumptions.reviewer or handoff.child_revision.reviewer or "simulation_reviewer",
        timestamp=datetime.now(UTC),
        model_provenance="hypothetical_design_simulation_builder",
    )

    val_resp = validate_design(
        ValidateRequest(
            revision=sim_revision,
            geometry=sim_geometry,
            instances=sim_instances,
            process_profile=sim_profile,
        )
    )
    blockers.extend(val_resp.blockers)

    sim_snapshot = DesignSnapshot(
        design_label=f"SIM-{handoff.strip_id}",
        revision=sim_revision,
        geometry=sim_geometry,
        instances=sim_instances,
        process_profile=sim_profile,
    )
    sim_plan = AuditPlan(
        plan_id=f"plan-sim-{handoff.strip_id}-{assumptions.placement_granularity}",
        joint_scenarios=_build_joint_scenarios(assumptions),
    )

    summary = {
        "evidence_level": EvidenceLevel.DESIGN_SIMULATION.value,
        "source_strip_id": handoff.strip_id,
        "source_photo_revision_id": handoff.child_revision.revision_id,
        "source_photo_revision_digest": handoff.child_revision.revision_digest,
        "source_evidence_level": handoff.child_revision.evidence_level.value,
        "scale_evidence": _SCALE_EVIDENCE_SIMULATION,
        "strip_dimensions_mm": [assumptions.strip_width_mm, assumptions.strip_height_mm],
        "placement_granularity": assumptions.placement_granularity,
        "allow_relocation_of_existing": assumptions.allow_relocation_of_existing,
        "measured_vs_assumed": dict(assumptions.measured_vs_assumed),
        "synthetic_placeholders_used": synthetic_placeholders_used,
        "disclaimer": _NON_REGULATORY_DISCLAIMER,
    }

    return SimulationBuildResult(
        snapshot=sim_snapshot,
        plan=sim_plan,
        assumptions_summary=summary,
        fit_warnings=fit_warnings,
        anchor_count_by_field=anchor_count_by_field,
        blockers=blockers,
        validation=val_resp,
    )


# ---------------------------------------------------------------------------
# 2. Canonical Synthetic 2x5 Simulation Builder (Zero Hardcoded Solutions)
# ---------------------------------------------------------------------------
def build_canonical_synthetic_simulation(
    preset: Literal["AB", "CG"] = "CG",
    *,
    granularity: PlacementGranularity = "grouped_packets",
) -> SimulationBuildResult:
    """Build a real calibrated 2x5 DESIGN_SIMULATION snapshot for immediate CP-SAT execution."""
    if granularity == "grouped_packets":
        snap = build_canonical_2x5_design(preset)
        assert snap.process_profile is not None
        val_resp = validate_design(
            ValidateRequest(
                revision=snap.revision,
                geometry=snap.geometry,
                instances=snap.instances,
                process_profile=snap.process_profile,
            )
        )
        plan = AuditPlan(plan_id=f"plan-canonical-2x5-{preset.lower()}-grouped")
        return SimulationBuildResult(
            snapshot=snap,
            plan=plan,
            assumptions_summary={
                "evidence_level": EvidenceLevel.DESIGN_SIMULATION.value,
                "preset": preset,
                "placement_granularity": granularity,
                "strip_dimensions_mm": [100.0, 40.0],
                "scale_evidence": snap.revision.scale_evidence,
                "synthetic_placeholders_used": {},
                "disclaimer": _NON_REGULATORY_DISCLAIMER,
            },
            fit_warnings=[],
            anchor_count_by_field={ft.value: len(snap.process_profile.anchors) for ft in FieldType},
            blockers=list(val_resp.blockers),
            validation=val_resp,
        )

    # Independent single-field 2x5 synthetic design (4 templates across 2 layers, 40 disjoint anchors)
    geom = build_grid_geometry(
        rows=2,
        cols=5,
        cell_width_mm=20.0,
        cell_height_mm=20.0,
        geometry_id="strip-2x5-unrestricted",
    )
    cell_map = {c.cell_id: c for c in geom.cells}
    approved = {
        FieldType.NAME: "SYNTHAMOL",
        FieldType.STRENGTH: "500 mg",
        FieldType.BATCH: "LOT SL2601",
        FieldType.EXPIRY: "EXP 12/2028",
    }
    field_layer = {
        FieldType.NAME: LayerType.REGISTERED_ARTWORK,
        FieldType.STRENGTH: LayerType.REGISTERED_ARTWORK,
        FieldType.BATCH: LayerType.VARIABLE_CODER,
        FieldType.EXPIRY: LayerType.VARIABLE_CODER,
    }
    field_tpl = {
        FieldType.NAME: "tpl-name",
        FieldType.STRENGTH: "tpl-strength",
        FieldType.BATCH: "tpl-batch",
        FieldType.EXPIRY: "tpl-expiry",
    }

    instances: list[Instance] = []
    for cid in preset:
        cell = cell_map[cid]
        x0 = min(p.x for p in cell.polygon.points)
        y0 = min(p.y for p in cell.polygon.points)
        for idx, ft in enumerate(FieldType):
            fy0 = y0 + 1.5 + idx * 4.2
            instances.append(
                Instance(
                    instance_id=f"inst-{preset}-{cid}-{ft.value.lower()}",
                    type=ft,
                    raw=approved[ft],
                    approved_value_ref=approved[ft],
                    semantic_group=None,
                    polygon=_rect(x0 + 2.0, fy0, x0 + 18.0, fy0 + 3.2),
                    layer=field_layer[ft],
                    permission=PlacementPermission.MOVABLE,
                    observation_state=ObservationState.VISIBLE,
                    review_state=ReviewState.CONFIRMED,
                    cell_hint=cid,
                )
            )

    anchors: list[AnchorSite] = []
    for cell in geom.cells:
        x0 = min(p.x for p in cell.polygon.points)
        y0 = min(p.y for p in cell.polygon.points)
        for idx, ft in enumerate(FieldType):
            fy0 = y0 + 1.5 + idx * 4.2
            anchors.append(
                AnchorSite(
                    anchor_id=f"anchor-{cell.cell_id}-{ft.value.lower()}",
                    cell_id=cell.cell_id,
                    layer=field_layer[ft],
                    polygon=_rect(x0 + 2.0, fy0, x0 + 18.0, fy0 + 3.6),
                    allowed_template_ids=[field_tpl[ft]],
                )
            )

    templates = [
        TextTemplate(
            template_id=field_tpl[ft],
            fields=[ft],
            layer=field_layer[ft],
            width=16.0,
            height=3.6,
            unit="mm",
            allocated_area_mm2=60.0,
        )
        for ft in FieldType
    ]

    n_seed = len(preset)
    profile = ProcessProfile(
        profile_id=f"profile-2x5-{preset.lower()}-independent",
        source="StripLint synthetic 2x5 independent-field benchmark",
        unit="mm",
        layer_offsets=[
            LayerOffsetSpec(
                layer=LayerType.REGISTERED_ARTWORK,
                relative_to="tooling",
                dx_offsets=[0.0],
                dy_offsets=[0.0],
            ),
            LayerOffsetSpec(
                layer=LayerType.VARIABLE_CODER,
                relative_to="foil",
                dx_offsets=[0.0],
                dy_offsets=[0.0],
            ),
        ],
        text_templates=templates,
        anchors=anchors,
        repetition_bounds=[
            RepetitionBounds(field=ft, min_copies=1, max_copies=n_seed) for ft in FieldType
        ],
        clearance_um=0,
        area_limits_mm2={
            LayerType.REGISTERED_ARTWORK.value: 120.0 * n_seed,
            LayerType.VARIABLE_CODER.value: 120.0 * n_seed,
        },
    )

    rev = SourceRevision(
        revision_id=f"rev-2x5-{preset.lower()}-indep-v1",
        parent_revision_id=None,
        design_id=f"design-2x5-{preset.lower()}-indep",
        product_id="prod-synthamol-500mg",
        source_permission="authorized_synthetic_fixture",
        artifact_digest=compute_canonical_digest({"fixture": preset, "granularity": granularity}),
        side="synthetic_flat",
        width=100.0,
        height=40.0,
        unit="mm",
        forward_transform=Transform2D.identity(),
        inverse_transform=Transform2D.identity(),
        scale_evidence="declared_synthetic_mm",
        evidence_level=EvidenceLevel.DESIGN_SIMULATION,
        reviewer="striplint_reference",
        timestamp=datetime(2026, 12, 29, 12, 0, tzinfo=UTC),
        model_provenance="manual_synthetic_fixture",
    )

    snap = DesignSnapshot(
        design_label=f"{preset}-INDEP",
        revision=rev,
        geometry=geom,
        instances=instances,
        process_profile=profile,
    )
    val_resp = validate_design(
        ValidateRequest(
            revision=rev,
            geometry=geom,
            instances=instances,
            process_profile=profile,
        )
    )
    plan = AuditPlan(plan_id=f"plan-canonical-2x5-{preset.lower()}-indep")
    return SimulationBuildResult(
        snapshot=snap,
        plan=plan,
        assumptions_summary={
            "evidence_level": EvidenceLevel.DESIGN_SIMULATION.value,
            "preset": preset,
            "placement_granularity": granularity,
            "strip_dimensions_mm": [100.0, 40.0],
            "scale_evidence": rev.scale_evidence,
            "synthetic_placeholders_used": {},
            "disclaimer": _NON_REGULATORY_DISCLAIMER,
        },
        fit_warnings=[],
        anchor_count_by_field={ft.value: len(geom.cells) for ft in FieldType},
        blockers=list(val_resp.blockers),
        validation=val_resp,
    )


# ---------------------------------------------------------------------------
# 3. Consistent-Denominator KPIs & Real-Engine 3-Mode Optimization
# ---------------------------------------------------------------------------
def _compute_allocated_area_by_layer(
    instances: Sequence[Instance],
    templates: Sequence[TextTemplate],
    *,
    geometry_unit: Literal["mm", "um", "px", "normalized"] = "mm",
) -> dict[str, float]:
    """Compute allocated template area per layer for movable instances, handling multi-layer baseline packets."""
    movable = [
        i
        for i in instances
        if i.review_state != ReviewState.REJECTED and i.permission != PlacementPermission.LOCKED
    ]
    if not movable:
        return {}

    # Group by semantic_group first so canonical 4-field packets whose baseline instances span
    # registered_artwork + variable_coder still match their declared 4-field TextTemplate cleanly.
    by_sem: dict[str, list[Instance]] = defaultdict(list)
    ungrouped: list[Instance] = []
    for inst in movable:
        if inst.semantic_group:
            by_sem[inst.semantic_group].append(inst)
        else:
            ungrouped.append(inst)

    area_by_layer: dict[str, float] = defaultdict(float)
    remaining_for_fallback: list[Instance] = list(ungrouped)

    for gkey, members in by_sem.items():
        fields_set = frozenset(m.type for m in members)
        matched: TextTemplate | None = None
        for tpl in templates:
            if tpl.template_id in gkey and frozenset(tpl.fields) == fields_set:
                matched = tpl
                break
        if matched is None:
            for tpl in templates:
                if frozenset(tpl.fields) == fields_set:
                    matched = tpl
                    break
        if matched is not None:
            area_by_layer[matched.layer.value] += matched.allocated_area_mm2
        else:
            remaining_for_fallback.extend(members)

    if remaining_for_fallback:
        _, fallback_areas = _compute_used_area_by_layer(
            remaining_for_fallback, templates, geometry_unit=geometry_unit
        )
        for lk, val in fallback_areas.items():
            area_by_layer[lk] += val

    return dict(area_by_layer)


def _compute_kpi_snapshot(
    snapshot: DesignSnapshot,
    events: Sequence[SeparationEventSpec],
    plan: AuditPlan,
) -> tuple[DesignKPISnapshot, dict[str, bool]]:
    """Evaluate exact KPIs on identical frozen events & scenarios."""
    assert snapshot.process_profile is not None
    scenarios = plan.joint_scenarios
    cache = _PieceEvaluatorCache(
        geometry=snapshot.geometry,
        instances=snapshot.instances,
        scenarios=scenarios,
        required_fields=plan.required_fields,
        process_profile=snapshot.process_profile,
    )

    n = len(events)
    out_ok = 0
    stock_ok = 0
    joint_ok = 0
    sing_total = 0
    sing_ok = 0
    pair_total = 0
    pair_ok = 0
    joint_by_eid: dict[str, bool] = {}

    field_out_ok: dict[FieldType, int] = {ft: 0 for ft in plan.required_fields}
    field_joint_ok: dict[FieldType, int] = {ft: 0 for ft in plan.required_fields}

    for ev in events:
        eo_list = [cache.eval_event(u.scenario_id, ev) for u in scenarios]
        is_out = all(eo.outgoing_passes for eo in eo_list)
        is_stock = all(eo.stock_passes is not False for eo in eo_list)
        is_joint = all(eo.joint_passes for eo in eo_list)

        joint_by_eid[ev.event_id] = is_joint
        if is_out:
            out_ok += 1
        if is_stock:
            stock_ok += 1
        if is_joint:
            joint_ok += 1

        sz = len(ev.outgoing_cells)
        if sz == 1:
            sing_total += 1
            if is_out:
                sing_ok += 1
        elif sz == 2:
            pair_total += 1
            if is_out:
                pair_ok += 1

        for ft in plan.required_fields:
            out_ft = all(
                any(
                    fo.field == ft and fo.state == FieldOutcomeState.PRESERVED
                    for fo in eo.outgoing.field_outcomes
                )
                for eo in eo_list
            )
            if out_ft:
                field_out_ok[ft] += 1
            joint_ft = out_ft and all(
                all(
                    any(
                        fo.field == ft and fo.state == FieldOutcomeState.PRESERVED
                        for fo in sc.field_outcomes
                    )
                    for sc in eo.stock_components
                )
                for eo in eo_list
            )
            if joint_ft:
                field_joint_ok[ft] += 1

    per_field = {
        ft.value: PerFieldRetentionKPI(
            field=ft,
            outgoing_preserved_events=field_out_ok[ft],
            outgoing_total_events=n,
            outgoing_rate=(field_out_ok[ft] / n) if n else 0.0,
            joint_preserved_events=field_joint_ok[ft],
            joint_total_events=n,
            joint_rate=(field_joint_ok[ft] / n) if n else 0.0,
        )
        for ft in plan.required_fields
    }

    area_by_layer = _compute_allocated_area_by_layer(
        snapshot.instances,
        snapshot.process_profile.text_templates,
        geometry_unit=snapshot.geometry.unit,
    )
    total_area = round(sum(area_by_layer.values()), 6)
    copy_counts = {
        ft.value: sum(
            1 for i in snapshot.instances if i.type == ft and i.review_state != ReviewState.REJECTED
        )
        for ft in plan.required_fields
    }

    kpi = DesignKPISnapshot(
        total_events=n,
        joint_successes=joint_ok,
        joint_rate=(joint_ok / n) if n else 0.0,
        outgoing_successes=out_ok,
        outgoing_rate=(out_ok / n) if n else 0.0,
        stock_successes=stock_ok,
        stock_rate=(stock_ok / n) if n else 0.0,
        singleton_successes=sing_ok,
        singleton_total=sing_total,
        singleton_rate=(sing_ok / sing_total) if sing_total else 0.0,
        pair_successes=pair_ok,
        pair_total=pair_total,
        pair_rate=(pair_ok / pair_total) if pair_total else 0.0,
        per_field_retention=per_field,
        area_by_layer_mm2=area_by_layer,
        total_area_mm2=total_area,
        copy_counts_by_field=copy_counts,
    )
    return kpi, joint_by_eid


def _compute_copy_deltas(
    base_instances: Sequence[Instance],
    opt_instances: Sequence[Instance],
    required_fields: Sequence[FieldType],
) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    """Compute exact (added, removed, relocated) copy counts per field."""
    added: dict[str, int] = {}
    removed: dict[str, int] = {}
    relocated: dict[str, int] = {}

    for ft in required_fields:
        b_sites = Counter(
            i.cell_hint or i.instance_id
            for i in base_instances
            if i.type == ft and i.review_state != ReviewState.REJECTED
        )
        o_sites = Counter(
            i.cell_hint or i.instance_id
            for i in opt_instances
            if i.type == ft and i.review_state != ReviewState.REJECTED
        )
        b_total = sum(b_sites.values())
        o_total = sum(o_sites.values())
        kept = sum((b_sites & o_sites).values())
        added[ft.value] = max(0, o_total - b_total)
        removed[ft.value] = max(0, b_total - o_total)
        relocated[ft.value] = min(b_total - kept, o_total - kept)

    return added, removed, relocated


def _relax_profile_for_step(
    profile: ProcessProfile,
    extra_copies: int,
    extra_area_mm2: float | None = None,
) -> ProcessProfile:
    """Relax repetition_bounds and per-layer area_limits_mm2 without cross-layer pooling."""
    step_areas = _step_area_by_layer(profile)
    relaxed_rbs = [
        RepetitionBounds(
            field=rb.field,
            min_copies=rb.min_copies,
            max_copies=rb.max_copies
            + (extra_copies if any(rb.field in t.fields for t in profile.text_templates) else 0),
        )
        for rb in profile.repetition_bounds
    ]
    if extra_area_mm2 is not None:
        if extra_area_mm2 < 0.0 or not math.isfinite(extra_area_mm2):
            raise ValueError(f"extra_area_mm2 must be finite and >= 0, got {extra_area_mm2!r}")
        total_step = sum(step_areas.get(lk, 0.0) for lk in profile.area_limits_mm2)
        relaxed_areas: dict[str, float] = {}
        for lk, lim in profile.area_limits_mm2.items():
            share = (
                step_areas.get(lk, 0.0) / total_step
                if total_step > 0.0
                else 1.0 / max(1, len(profile.area_limits_mm2))
            )
            relaxed_areas[lk] = lim + extra_area_mm2 * share
    else:
        relaxed_areas = {
            lk: lim + extra_copies * step_areas.get(lk, 0.0)
            for lk, lim in profile.area_limits_mm2.items()
        }
    return profile.model_copy(
        update={"repetition_bounds": relaxed_rbs, "area_limits_mm2": relaxed_areas}
    )


def run_redesign_optimization(
    sim: SimulationBuildResult,
    *,
    mode: RedesignMode,
    extra_copies: int = 1,
    extra_area_mm2: float | None = None,
    target_joint_fraction: float | None = None,
    allow_relocation: bool = True,
    protect_floors: bool = True,
    fixed_sites_only: bool = False,
) -> RedesignOptimizationResult:
    """Execute one of the 3 real-engine optimization modes and compute before/after KPIs."""
    if sim.blockers:
        raise ValueError(
            f"Cannot run redesign optimization while simulation has blockers: {sim.blockers}"
        )
    if sim.snapshot.process_profile is None:
        raise ValueError("SimulationBuildResult.snapshot.process_profile must not be None")
    if extra_copies < 0:
        raise ValueError(f"extra_copies must be >= 0, got {extra_copies!r}")

    base_snap = sim.snapshot
    base_profile = base_snap.process_profile
    assert base_profile is not None
    eff_allow_reloc = False if fixed_sites_only else allow_relocation

    eff_plan = (
        sim.plan
        if protect_floors
        else sim.plan.model_copy(
            update={
                "baseline_floors": BaselineFloors(
                    protect_outgoing_overall=False,
                    protect_singletons=False,
                    protect_pairs=False,
                    protect_batch_and_expiry=False,
                    protect_joint=False,
                )
            }
        )
    )

    events, _, _ = resolve_primary_events_and_weights(base_snap.geometry, eff_plan)
    base_kpi, base_joint_map = _compute_kpi_snapshot(base_snap, events, eff_plan)

    frontier_points: list[FrontierSolutionPoint] = []
    scarcity_bound: ScarcityBound | None = None
    opt_profile = base_profile
    opt_resp = None
    diagnostic_msg: str | None = None

    if mode == "fixed_budget":
        aud = run_audit(
            AuditRequest(
                revision=base_snap.revision,
                geometry=base_snap.geometry,
                instances=base_snap.instances,
                process_profile=base_profile,
                plan=eff_plan,
            )
        )
        opt_resp = run_optimize(
            OptimizeRequest(
                revision=base_snap.revision,
                geometry=base_snap.geometry,
                instances=base_snap.instances,
                process_profile=base_profile,
                plan=eff_plan,
                audit_digest=aud.bundle.bundle_digest,
                allow_relocation=eff_allow_reloc,
            )
        )
        scarcity_bound = opt_resp.scarcity_bound

    elif mode == "additional_budget":
        opt_profile = _relax_profile_for_step(
            base_profile, extra_copies=extra_copies, extra_area_mm2=extra_area_mm2
        )
        aud = run_audit(
            AuditRequest(
                revision=base_snap.revision,
                geometry=base_snap.geometry,
                instances=base_snap.instances,
                process_profile=opt_profile,
                plan=eff_plan,
            )
        )
        opt_resp = run_optimize(
            OptimizeRequest(
                revision=base_snap.revision,
                geometry=base_snap.geometry,
                instances=base_snap.instances,
                process_profile=opt_profile,
                plan=eff_plan,
                audit_digest=aud.bundle.bundle_digest,
                allow_relocation=eff_allow_reloc,
            )
        )
        scarcity_bound = opt_resp.scarcity_bound

    elif mode == "min_budget_target":
        target = (
            target_joint_fraction
            if target_joint_fraction is not None
            else eff_plan.target_joint_fraction
        )
        if target is None or not (0.0 <= target <= 1.0):
            raise ValueError(
                f"min_budget_target requires target_joint_fraction in [0, 1], got {target!r}"
            )
        target_plan = eff_plan.model_copy(update={"target_joint_fraction": target})
        aud_base = run_audit(
            AuditRequest(
                revision=base_snap.revision,
                geometry=base_snap.geometry,
                instances=base_snap.instances,
                process_profile=base_profile,
                plan=target_plan,
            )
        )
        bud = run_budget(
            BudgetRequest(
                revision=base_snap.revision,
                geometry=base_snap.geometry,
                instances=base_snap.instances,
                process_profile=base_profile,
                plan=target_plan,
                audit_digest=aud_base.bundle.bundle_digest,
                target_joint_fraction=target,
                max_extra_copies=extra_copies,
                allow_relocation=eff_allow_reloc,
            )
        )
        scarcity_bound = bud.scarcity_bound
        diagnostic_msg = bud.diagnostic_message

        # Resolve ACTUAL verified polygons for each frontier point via real run_optimize (zero fabrication!)
        step_areas = _step_area_by_layer(base_profile)
        total_step_area = sum(step_areas.values())
        chosen_resp = None
        chosen_profile = base_profile

        for fp in bud.frontier:
            est_step = (
                max(0, math.ceil(fp.extra_area_mm2 / total_step_area - 1e-9))
                if total_step_area > 0.0
                else fp.extra_copies
            )
            resolved = None
            resolved_prof = base_profile
            for cand_step in range(est_step, extra_copies + 1):
                prof_s = _relax_profile_for_step(base_profile, extra_copies=cand_step)
                aud_s = run_audit(
                    AuditRequest(
                        revision=base_snap.revision,
                        geometry=base_snap.geometry,
                        instances=base_snap.instances,
                        process_profile=prof_s,
                        plan=target_plan,
                    )
                )
                resp_s = run_optimize(
                    OptimizeRequest(
                        revision=base_snap.revision,
                        geometry=base_snap.geometry,
                        instances=base_snap.instances,
                        process_profile=prof_s,
                        plan=target_plan,
                        audit_digest=aud_s.bundle.bundle_digest,
                        allow_relocation=eff_allow_reloc,
                    )
                )
                if (
                    resp_s.solver_status in (SolverProofStatus.OPTIMAL, SolverProofStatus.FEASIBLE)
                    and resp_s.independent_check_passed
                    and resp_s.selected_instances
                ):
                    resolved = resp_s
                    resolved_prof = prof_s
                    break

            if resolved is not None and resolved.selected_instances:
                frontier_points.append(
                    FrontierSolutionPoint(
                        extra_copies=fp.extra_copies,
                        extra_area_mm2=fp.extra_area_mm2,
                        achieved_joint_fraction=fp.achieved_joint_fraction,
                        achieved_outgoing_fraction=fp.achieved_outgoing_fraction,
                        solver_status=resolved.solver_status,
                        selected_cells=list(fp.selected_cells),
                        selected_instances=list(resolved.selected_instances),
                        independent_check_passed=resolved.independent_check_passed,
                    )
                )
                if chosen_resp is None:
                    chosen_resp = resolved
                    chosen_profile = resolved_prof

        opt_resp = chosen_resp
        opt_profile = chosen_profile
        eff_plan = target_plan
    else:
        raise ValueError(f"Unsupported redesign mode: {mode!r}")

    # Handle infeasible / empty solution honestly
    if (
        opt_resp is None
        or opt_resp.solver_status not in (SolverProofStatus.OPTIMAL, SolverProofStatus.FEASIBLE)
        or not opt_resp.selected_instances
    ):
        status = opt_resp.solver_status if opt_resp is not None else SolverProofStatus.INFEASIBLE
        reason = (
            (opt_resp.failure_reason if opt_resp is not None else None)
            or diagnostic_msg
            or f"Optimization finished with status {status.value}."
        )
        return RedesignOptimizationResult(
            mode=mode,
            evidence_level=base_snap.revision.evidence_level,
            solver_status=status,
            elapsed_s=opt_resp.elapsed_s if opt_resp is not None else 0.0,
            independent_check_passed=(
                opt_resp.independent_check_passed if opt_resp is not None else False
            ),
            accepted_under_floors=False,
            baseline_snapshot=base_snap,
            optimized_snapshot=None,
            plan=eff_plan,
            baseline_kpi=base_kpi,
            optimized_kpi=None,
            original_area_mm2=base_kpi.total_area_mm2,
            optimized_area_mm2=base_kpi.total_area_mm2,
            added_area_mm2=0.0,
            added_copies_by_field={ft.value: 0 for ft in eff_plan.required_fields},
            removed_copies_by_field={ft.value: 0 for ft in eff_plan.required_fields},
            relocated_copies_by_field={ft.value: 0 for ft in eff_plan.required_fields},
            scarcity_bound=scarcity_bound,
            frontier=frontier_points,
            failure_reason=reason,
            diagnostic_message=diagnostic_msg or reason,
            delta=opt_resp.delta if opt_resp is not None else None,
        )

    opt_snap = DesignSnapshot(
        design_label=f"{base_snap.design_label}-OPT-{mode.upper()}",
        revision=base_snap.revision,
        geometry=base_snap.geometry,
        instances=list(opt_resp.selected_instances),
        process_profile=opt_profile,
    )
    opt_kpi, opt_joint_map = _compute_kpi_snapshot(opt_snap, events, eff_plan)

    newly_recovered = sorted(
        eid for eid, b_ok in base_joint_map.items() if not b_ok and opt_joint_map.get(eid, False)
    )
    unchanged_failures = sorted(
        eid
        for eid, b_ok in base_joint_map.items()
        if not b_ok and not opt_joint_map.get(eid, False)
    )
    passing = sorted(
        eid for eid, b_ok in base_joint_map.items() if b_ok and opt_joint_map.get(eid, False)
    )
    regressions = sorted(
        eid for eid, b_ok in base_joint_map.items() if b_ok and not opt_joint_map.get(eid, False)
    )

    added_c, removed_c, reloc_c = _compute_copy_deltas(
        base_snap.instances, opt_snap.instances, eff_plan.required_fields
    )
    overflows = check_template_overflow(
        opt_snap.instances, opt_profile, geometry_unit=opt_snap.geometry.unit
    )

    return RedesignOptimizationResult(
        mode=mode,
        evidence_level=base_snap.revision.evidence_level,
        solver_status=opt_resp.solver_status,
        elapsed_s=opt_resp.elapsed_s,
        independent_check_passed=opt_resp.independent_check_passed,
        accepted_under_floors=(
            opt_resp.delta.accepted_under_floors if opt_resp.delta is not None else True
        ),
        baseline_snapshot=base_snap,
        optimized_snapshot=opt_snap,
        plan=eff_plan,
        baseline_kpi=base_kpi,
        optimized_kpi=opt_kpi,
        original_area_mm2=base_kpi.total_area_mm2,
        optimized_area_mm2=opt_kpi.total_area_mm2,
        added_area_mm2=round(opt_kpi.total_area_mm2 - base_kpi.total_area_mm2, 6),
        added_copies_by_field=added_c,
        removed_copies_by_field=removed_c,
        relocated_copies_by_field=reloc_c,
        template_overflow_violations=overflows,
        newly_recovered_event_ids=newly_recovered,
        unchanged_failure_event_ids=unchanged_failures,
        passing_event_ids=passing,
        regression_event_ids=regressions,
        scarcity_bound=scarcity_bound,
        frontier=frontier_points,
        failure_reason=opt_resp.failure_reason,
        diagnostic_message=diagnostic_msg,
        delta=opt_resp.delta,
    )


# ---------------------------------------------------------------------------
# 4. Before / After Single-Fragment Comparator
# ---------------------------------------------------------------------------
def compare_fragment_before_after(
    baseline_snap: DesignSnapshot,
    optimized_snap: DesignSnapshot,
    plan: AuditPlan,
    outgoing_cells: Sequence[str],
    *,
    scenario_id: str | None = None,
) -> FragmentComparisonResult:
    """Evaluate the exact same separation event & scenario on baseline vs optimized snapshots."""
    if not outgoing_cells:
        raise ValueError("outgoing_cells must contain at least one cell ID")
    ev, reject_reason = evaluate_custom_selection(baseline_snap.geometry, list(outgoing_cells))
    if ev is None or reject_reason is not None:
        raise ValueError(
            f"Invalid outgoing_cells selection {list(outgoing_cells)!r}: {reject_reason}"
        )

    scenarios = plan.joint_scenarios
    if not scenarios:
        raise ValueError("AuditPlan.joint_scenarios must contain at least one scenario")
    target_sid = scenario_id or next(
        (u.scenario_id for u in scenarios if u.is_nominal), scenarios[0].scenario_id
    )
    if not any(u.scenario_id == target_sid for u in scenarios):
        raise ValueError(f"Scenario {target_sid!r} not found in AuditPlan.joint_scenarios")

    cache_base = _PieceEvaluatorCache(
        geometry=baseline_snap.geometry,
        instances=baseline_snap.instances,
        scenarios=scenarios,
        required_fields=plan.required_fields,
        process_profile=baseline_snap.process_profile,
    )
    cache_opt = _PieceEvaluatorCache(
        geometry=optimized_snap.geometry,
        instances=optimized_snap.instances,
        scenarios=scenarios,
        required_fields=plan.required_fields,
        process_profile=optimized_snap.process_profile,
    )

    eo_base = cache_base.eval_event(target_sid, ev)
    eo_opt = cache_opt.eval_event(target_sid, ev)

    return FragmentComparisonResult(
        event_id=ev.event_id,
        scenario_id=target_sid,
        outgoing_cells=list(ev.outgoing_cells),
        stock_components_cells=[list(sc) for sc in ev.stock_components],
        cut_seam_ids=list(ev.cut_seam_ids),
        baseline_event=eo_base,
        optimized_event=eo_opt,
        baseline_outgoing_fields={
            fo.field.value: fo.state for fo in eo_base.outgoing.field_outcomes
        },
        optimized_outgoing_fields={
            fo.field.value: fo.state for fo in eo_opt.outgoing.field_outcomes
        },
        baseline_stock_fields=[
            {fo.field.value: fo.state for fo in sc.field_outcomes}
            for sc in eo_base.stock_components
        ],
        optimized_stock_fields=[
            {fo.field.value: fo.state for fo in sc.field_outcomes} for sc in eo_opt.stock_components
        ],
        recovered_joint=(not eo_base.joint_passes and eo_opt.joint_passes),
        regressed_joint=(eo_base.joint_passes and not eo_opt.joint_passes),
        recovered_outgoing=(not eo_base.outgoing_passes and eo_opt.outgoing_passes),
        regressed_outgoing=(eo_base.outgoing_passes and not eo_opt.outgoing_passes),
    )
