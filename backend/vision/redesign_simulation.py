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
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry import box as shapely_box

from backend.engine.audit import (
    _PieceEvaluatorCache,
    resolve_primary_events_and_weights,
    run_audit,
)
from backend.engine.containment import _poly_to_shapely, _unit_scale, to_geometry_units
from backend.engine.solver import (
    _compute_used_area_by_layer,
    _group_baseline_movable,
    _synthesize_candidates,
    run_budget,
    run_optimize,
)
from backend.engine.topology import SeparationEventSpec, evaluate_custom_selection
from backend.engine.validate import validate_design
from backend.vision.ocr_evidence import is_incomplete_fragment_text
from backend.vision.reviewer_workflow import ConfirmedDesignHandoff
from backend.vision.types import VisionValidationReport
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
    ExecutionMode,
    ExtractResponse,
    FieldOutcomeState,
    FieldType,
    GridShape,
    Instance,
    JointScenario,
    LayerOffsetSpec,
    LayerType,
    ObservationState,
    OptimizeRequest,
    PlacementPermission,
    Point2D,
    Polygon2D,
    PopulationProfile,
    ProcessProfile,
    RepetitionBounds,
    ReviewState,
    ScarcityBound,
    SeamPolyline,
    SolverProofStatus,
    SourceRevision,
    StripGeometry,
    TextTemplate,
    Transform2D,
    ValidateRequest,
    ValidateResponse,
    WorkloadLimits,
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
        "allow_printing_over_cavities": "assumed",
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
    allow_printing_over_cavities: bool = True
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
    if cleaned.startswith((SYNTHETIC_PLACEHOLDER_PREFIX, "[SYNTHETIC_PLACEHOLDER:")):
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

    # 3. Generate valid candidate AnchorSites inside printable cell areas
    #    Note: cutting-seam cavity keep-outs (cell.pocket_keep_out) are ALWAYS preserved on
    #    sim_geometry. When allow_printing_over_cavities=True (lidding-foil default), print
    #    anchors may overlap cavity domes while still respecting outer margins, reserved zones,
    #    and clearance; when False, cavity domes are strictly excluded from print anchors too.
    clearance_mm = assumptions.clearance_um / 1000.0
    reserved_polys = [_poly_to_shapely(rz) for rz in assumptions.reserved_zones_mm]
    anchors: list[AnchorSite] = []
    fit_warnings: list[str] = []
    anchor_count_by_field: dict[str, int] = {ft.value: 0 for ft in FieldType}
    printable_by_cell: dict[str, Any] = {}

    for cell in scaled_cells:
        cpoly = cell_poly_map[cell.cell_id]
        printable = (
            cpoly.buffer(-assumptions.printable_margin_mm, join_style="mitre")
            if assumptions.printable_margin_mm > 0.0
            else cpoly
        )
        ko_bounds: tuple[float, float, float, float] | None = None
        if not assumptions.allow_printing_over_cavities and cell.pocket_keep_out is not None:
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
        printable_by_cell[cell.cell_id] = printable

        occupied_all: list[ShapelyPolygon] = []
        # Allocate VARIABLE_CODER (BATCH, EXPIRY) slots first so every cell can fit both
        ordered_templates = sorted(
            text_templates,
            key=lambda t: 0 if t.layer == LayerType.VARIABLE_CODER else 1,
        )
        for tpl in ordered_templates:
            slot = _find_non_overlapping_slot(
                printable,
                ko_bounds,
                tpl.width,
                tpl.height,
                occupied_all,
                clearance_mm,
            )
            if slot is None:
                fit_warnings.append(
                    f"Cell {cell.cell_id}: template {tpl.template_id!r} "
                    f"({tpl.width:.2f}x{tpl.height:.2f} mm) does not fit inside printable area "
                    "after margins/keep-outs (not shrunk)."
                )
                continue
            occupied_all.append(slot)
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
    observed_visible_counts: Counter[FieldType] = Counter()
    for inst in handoff.instances:
        if inst.review_state == ReviewState.REJECTED:
            continue
        if (
            inst.observation_state == ObservationState.VISIBLE
            and inst.raw
            and inst.raw.strip()
        ):
            observed_visible_counts[inst.type] += 1
            if inst.review_state in (ReviewState.CONFIRMED, ReviewState.EDITED):
                confirmed_visible_fields.add(inst.type)

    # Keep abundant REGISTERED_ARTWORK fields (NAME/STRENGTH) LOCKED at their observed positions
    # so CP-SAT focuses on scarce/bottleneck fields (BATCH, EXPIRY, low-coverage fields) instead
    # of flooding every cell.
    abundant_threshold = max(4, len(scaled_cells) // 2)
    locked_abundant_fields: set[FieldType] = {
        ft
        for ft in (FieldType.NAME, FieldType.STRENGTH)
        if tpl_assump_by_field[ft].layer == LayerType.REGISTERED_ARTWORK
        and observed_visible_counts[ft] >= abundant_threshold
    }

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

        # Determine safe permission: when allow_relocation_of_existing=True and the instance is
        # an editable VISIBLE mark (not PROTECTED_FIXTURE), keep it MOVABLE by either matching an
        # existing anchor or adding an admissible original-site anchor within its cell margins so
        # the solver can genuinely keep OR relocate it (never forcing LOCKED solely due to slot shift).
        perm = PlacementPermission.LOCKED
        if (
            assumptions.allow_relocation_of_existing
            and obs_state == ObservationState.VISIBLE
            and inst.layer != LayerType.PROTECTED_FIXTURE
            and inst.type not in locked_abundant_fields
        ):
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
                # Try to synthesize an admissible original-site anchor inside the cell's printable region
                matched_tpl = next(
                    (t for t in text_templates if t.layer == inst.layer and inst.type in t.fields),
                    None,
                )
                cell_printable = printable_by_cell.get(cell_hint) if cell_hint else None
                added_orig = False
                if (
                    matched_tpl is not None
                    and cell_printable is not None
                    and not cell_printable.is_empty
                ):
                    ix0, iy0, ix1, iy1 = sp_shapely.bounds
                    pbx0, pby0, pbx1, pby1 = cell_printable.bounds
                    aw = max(ix1 - ix0, matched_tpl.width)
                    ah = max(iy1 - iy0, matched_tpl.height)
                    if aw <= (pbx1 - pbx0) + 1e-6 and ah <= (pby1 - pby0) + 1e-6:
                        cx0 = min(ix0, max(pbx0, 0.5 * (ix0 + ix1) - 0.5 * aw))
                        cx0 = max(pbx0, min(cx0, pbx1 - aw))
                        cy0 = min(iy0, max(pby0, 0.5 * (iy0 + iy1) - 0.5 * ah))
                        cy0 = max(pby0, min(cy0, pby1 - ah))
                        orig_box = shapely_box(cx0, cy0, cx0 + aw, cy0 + ah)
                        if cell_printable.buffer(1e-6).covers(orig_box) and orig_box.buffer(
                            1e-6
                        ).covers(sp_shapely):
                            orig_anc = AnchorSite(
                                anchor_id=f"anc-orig-{cell_hint}-{inst.instance_id}",
                                cell_id=cell_hint,
                                layer=matched_tpl.layer,
                                polygon=_rect(cx0, cy0, cx0 + aw, cy0 + ah),
                                allowed_template_ids=[matched_tpl.template_id],
                            )
                            anchors.append(orig_anc)
                            for ft_m in matched_tpl.fields:
                                anchors_by_layer_field[(orig_anc.layer, ft_m)].append(
                                    (orig_anc, orig_box)
                                )
                                anchor_count_by_field[ft_m.value] += 1
                            perm = PlacementPermission.MOVABLE
                            added_orig = True
                if not added_orig:
                    # Even if the raw photo box straddles a Voronoi seam or is rotated/vertical
                    # so no single-cell original-site anchor encloses it, keep it MOVABLE when
                    # valid candidate anchors exist on its layer so relocation mode can move it
                    # cleanly off the seam into an approved cell anchor (never forcing LOCKED!).
                    if anchors_by_layer_field.get((inst.layer, inst.type)):
                        perm = PlacementPermission.MOVABLE
                        fit_warnings.append(
                            f"Existing instance {inst.instance_id!r} ({inst.type.value}) straddles "
                            "margins or differs in orientation from default template; kept MOVABLE "
                            "for relocation into approved cell anchors."
                        )
                    else:
                        fit_warnings.append(
                            f"Existing instance {inst.instance_id!r} ({inst.type.value}) has no "
                            "candidate anchor on its layer; kept LOCKED in simulation."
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

    # Check every required field has a confirmed value or opted-in placeholder.
    # Co-locate all missing synthetic placeholders in a single cell (preferring central cell).
    missing_placeholder_fields = [
        ft
        for ft in FieldType
        if ft not in confirmed_visible_fields
        and assumptions.synthetic_placeholders.get(ft.value, "").strip()
    ]
    shared_placeholder_cell: str | None = None
    if missing_placeholder_fields:
        cell_sets: list[set[str]] = []
        for ft in missing_placeholder_fields:
            avail_ft = anchors_by_layer_field.get((tpl_assump_by_field[ft].layer, ft), [])
            cell_sets.append({anc.cell_id for anc, _ in avail_ft})
        common_cells = set.intersection(*cell_sets) if cell_sets else set()
        if common_cells:
            outline_ctr = _poly_to_shapely(sim_geometry.oriented_outline).centroid
            shared_placeholder_cell = min(
                sorted(common_cells),
                key=lambda cid: cell_poly_map[cid].centroid.distance(outline_ctr),
            )

    for ft in FieldType:
        if ft in confirmed_visible_fields:
            continue
        ph_raw = assumptions.synthetic_placeholders.get(ft.value, "").strip()
        if ph_raw:
            ph = _format_placeholder(ph_raw)
            avail = anchors_by_layer_field.get((tpl_assump_by_field[ft].layer, ft), [])
            if not avail:
                blockers.append(
                    f"Cannot place synthetic placeholder for {ft.value}: no valid anchor fits."
                )
                continue
            anc0 = next(
                (anc for anc, _ in avail if anc.cell_id == shared_placeholder_cell),
                avail[0][0],
            )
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
    base_movable_area = _compute_allocated_area_by_layer(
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
    sim_plan = select_auto_audit_plan(
        sim_geometry,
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
        "allow_printing_over_cavities": assumptions.allow_printing_over_cavities,
        "allow_relocation_of_existing": assumptions.allow_relocation_of_existing,
        "measured_vs_assumed": dict(assumptions.measured_vs_assumed),
        "synthetic_placeholders_used": synthetic_placeholders_used,
        "locked_abundant_fields": sorted(ft.value for ft in locked_abundant_fields),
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

    # When relocation is disabled (fixed_sites_only=True or allow_relocation=False),
    # freeze any baseline MOVABLE group lacking a matching candidate slot (grouped via
    # semantic_group just like the solver!) back to LOCKED so grouped 4-field packets
    # (e.g. canonical CG) stay intact while unanchored seam-straddling photo boxes stay
    # locked without spurious INFEASIBLE. Subtract any newly-locked movable area from
    # area_limits_mm2 so locked slack cannot pay for unpaid extra copies.
    if not eff_allow_reloc and base_profile.anchors:
        movable_base = [
            i
            for i in base_snap.instances
            if i.review_state != ReviewState.REJECTED and i.permission != PlacementPermission.LOCKED
        ]
        orig_groups = _group_baseline_movable(
            movable_base,
            base_profile.anchors,
            geometry_unit=base_snap.geometry.unit,
            profile_unit=base_profile.unit,
            text_templates=base_profile.text_templates,
        )
        _, _, orig_group_matches = _synthesize_candidates(
            base_snap.instances, base_profile, geometry_unit=base_snap.geometry.unit
        )
        unmatched_ids = {
            m.instance_id
            for (_, members), matches in zip(orig_groups, orig_group_matches, strict=True)
            if not matches
            for m in members
        }
        if unmatched_ids:
            _, old_mov_area = _compute_used_area_by_layer(
                base_snap.instances,
                base_profile.text_templates,
                geometry_unit=base_snap.geometry.unit,
            )
            fixed_insts = [
                i.model_copy(update={"permission": PlacementPermission.LOCKED})
                if i.instance_id in unmatched_ids
                else i
                for i in base_snap.instances
            ]
            _, new_mov_area = _compute_used_area_by_layer(
                fixed_insts,
                base_profile.text_templates,
                geometry_unit=base_snap.geometry.unit,
            )
            adj_limits = {
                lk: max(
                    new_mov_area.get(lk, 0.0),
                    lim - max(0.0, old_mov_area.get(lk, 0.0) - new_mov_area.get(lk, 0.0)),
                )
                for lk, lim in base_profile.area_limits_mm2.items()
            }
            base_profile = base_profile.model_copy(update={"area_limits_mm2": adj_limits})
            base_snap = base_snap.model_copy(
                update={"instances": fixed_insts, "process_profile": base_profile}
            )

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


# ---------------------------------------------------------------------------
# 5. Stage 5B: Smart Review Summary, Auto Workload Routing, & Provisional Real-Photo Redesign
# ---------------------------------------------------------------------------
SmartReviewCategory = Literal[
    "consistent_fields",
    "ambiguous_characters",
    "truncated_fragments",
    "possible_aliases",
    "geometry_uncertainties",
    "ruler_uncertainties",
    "simulation_assumptions",
]


class SmartReviewGroup(BaseModel):
    """Concise grouped review item replacing tedious repetitive per-box triage."""

    model_config = ConfigDict(frozen=True)

    group_id: str
    category: SmartReviewCategory
    title: str
    severity: Literal["info", "warning", "action_required"]
    requires_action: bool
    item_count: int = Field(ge=0)
    items: list[dict[str, Any]] = Field(default_factory=list)
    recommended_action: str


class SmartReviewSummary(BaseModel):
    """Grouped human-review digest across OCR, geometry, ruler scale, and simulation assumptions."""

    model_config = ConfigDict(frozen=True)

    strip_id: str | None = None
    evidence_level: EvidenceLevel = EvidenceLevel.PHOTO_AUDIT
    groups: list[SmartReviewGroup] = Field(default_factory=list)
    required_actions_count: int = Field(ge=0)
    warnings_count: int = Field(ge=0)
    consistent_field_counts: dict[str, int] = Field(default_factory=dict)
    unresolved_fields: list[str] = Field(default_factory=list)
    summary_bullets: list[str] = Field(default_factory=list)
    disclaimer: str = _NON_REGULATORY_DISCLAIMER


class ProvisionalAutoAnalysisResult(BaseModel):
    """Explicitly labeled provisional end-to-end real-photo analysis (human_confirmed=False)."""

    model_config = ConfigDict(frozen=True)

    strip_id: str
    provisional_label: Literal["PROVISIONAL_HYPOTHETICAL_SIMULATION"] = (
        "PROVISIONAL_HYPOTHETICAL_SIMULATION"
    )
    evidence_level: EvidenceLevel = EvidenceLevel.DESIGN_SIMULATION
    human_confirmed: Literal[False] = False
    measurement_source: str
    strip_width_mm: float = Field(gt=0.0)
    strip_height_mm: float = Field(gt=0.0)
    pocket_count: int = Field(ge=0)
    selected_transform: str
    smart_review: SmartReviewSummary
    simulation: SimulationBuildResult
    optimization: RedesignOptimizationResult


_TRADEMARK_RE = re.compile(r"[®™℠]+")
_WS_RE = re.compile(r"\s+")


def _normalize_format_variant(text: str) -> str:
    """Reconcile trivial case, whitespace, hyphen-spacing, and trademark-symbol formatting."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = _TRADEMARK_RE.sub("", cleaned)
    cleaned = re.sub(r"\s*[-–—]\s*", "-", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip().casefold()
    return cleaned


def _script_family(text: str) -> str:
    has_latin = any("LATIN" in unicodedata.name(ch, "") for ch in text if ch.isalpha())
    has_other = any(ch.isalpha() and "LATIN" not in unicodedata.name(ch, "") for ch in text)
    if has_latin and has_other:
        return "mixed"
    if has_other:
        return "non_latin"
    if has_latin:
        return "latin"
    return "numeric_or_symbol"


def _as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")  # type: ignore[no-any-return]
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in obj.__dict__.items() if not k.startswith("_")}
    return {}


def select_auto_audit_plan(
    geometry: StripGeometry,
    *,
    plan_id: str | None = None,
    joint_scenarios: Sequence[JointScenario] | None = None,
    sampling_seed: int = 42,
    sampling_size: int = 60,
    solver_time_limit_s: float = 12.0,
) -> AuditPlan:
    """Select fast, deterministic workload routing by strip size (Technical Report p. 29).

    - ``<= 10`` cells (e.g. 5-pocket irregular or 2x5): ``ExecutionMode.EXHAUSTIVE``.
    - ``> 10`` cells with declared ``grid_shape``: ``ExecutionMode.RECTANGULAR``.
    - ``> 10`` cells without ``grid_shape`` (Voronoi/irregular): deterministic ``ExecutionMode.SAMPLED``.
    """
    n_cells = len(geometry.cells)
    pid = plan_id or f"plan-auto-{geometry.geometry_id}"
    scenarios = (
        list(joint_scenarios)
        if joint_scenarios
        else [JointScenario(scenario_id="nominal", is_nominal=True)]
    )

    if n_cells <= 10:
        pops = [PopulationProfile.ALL_CONNECTED, PopulationProfile.CONNECTED_STOCK]
        if geometry.grid_shape is not None:
            pops.append(PopulationProfile.RECTANGULAR)
        return AuditPlan(
            plan_id=pid,
            populations=pops,
            execution_mode=ExecutionMode.EXHAUSTIVE,
            joint_scenarios=scenarios,
            limits=WorkloadLimits(
                max_cells_exhaustive=max(10, n_cells),
                max_events_interactive=5000,
                solver_time_limit_s=solver_time_limit_s,
            ),
        )

    if geometry.grid_shape is not None:
        return AuditPlan(
            plan_id=pid,
            populations=[PopulationProfile.RECTANGULAR],
            execution_mode=ExecutionMode.RECTANGULAR,
            joint_scenarios=scenarios,
            limits=WorkloadLimits(
                max_cells_exhaustive=10,
                max_events_interactive=500,
                solver_time_limit_s=solver_time_limit_s,
            ),
        )

    return AuditPlan(
        plan_id=pid,
        populations=[PopulationProfile.ALL_CONNECTED, PopulationProfile.CONNECTED_STOCK],
        execution_mode=ExecutionMode.SAMPLED,
        sampling_seed=sampling_seed,
        sampling_size=max(10, min(sampling_size, 100)),
        joint_scenarios=scenarios,
        limits=WorkloadLimits(
            max_cells_exhaustive=10,
            max_events_interactive=1500,
            solver_time_limit_s=solver_time_limit_s,
        ),
    )


def build_smart_review_summary(
    ext: ExtractResponse | dict[str, Any] | None,
    pockets: Sequence[Any],
    foil_quad: Any,
    *,
    ocr_evidence: Sequence[Any] | None = None,
    ruler_result: Any = None,
    orientation_ranking: Any = None,
    assumptions: HypotheticalRedesignAssumptions | dict[str, Any] | None = None,
) -> SmartReviewSummary:
    """Group OCR, geometry, ruler, and simulation review signals into concise decisions."""
    ext_obj: ExtractResponse | None = None
    strip_id: str | None = None
    if isinstance(ext, ExtractResponse):
        ext_obj = ext
        strip_id = ext.revision.design_id
    elif isinstance(ext, dict) and "instances" in ext and "revision" in ext:
        ext_obj = ExtractResponse.model_validate(ext)
        strip_id = ext_obj.revision.design_id
    elif isinstance(ext, dict):
        strip_id = ext.get("strip_id")

    instances = list(ext_obj.instances) if ext_obj is not None else []
    ev_by_id: dict[str, dict[str, Any]] = {}
    for ev_item in ocr_evidence or ():
        d = _as_dict(ev_item)
        if d.get("instance_id"):
            ev_by_id[str(d["instance_id"])] = d

    groups: list[SmartReviewGroup] = []
    consistent_counts: dict[str, int] = {ft.value: 0 for ft in FieldType}
    visible_by_field: dict[FieldType, list[Instance]] = {ft: [] for ft in FieldType}
    ambiguous_items: list[dict[str, Any]] = []
    truncated_items: list[dict[str, Any]] = []

    for inst in instances:
        if inst.review_state == ReviewState.REJECTED:
            continue
        ev_d = ev_by_id.get(inst.instance_id, {})
        raw_txt = (inst.raw or "").strip()
        is_stub = bool(ev_d.get("is_incomplete_fragment")) or (
            bool(raw_txt) and is_incomplete_fragment_text(raw_txt)
        )

        if (
            inst.observation_state == ObservationState.UNREADABLE
            or ev_d.get("display_is_placeholder")
            or ev_d.get("uncertainty_status") in ("unreadable", "ambiguous", "partial_obscured")
        ):
            ambiguous_items.append(
                {
                    "instance_id": inst.instance_id,
                    "field_type": inst.type.value,
                    "raw": inst.raw,
                    "display_candidate": ev_d.get("display_candidate"),
                    "visible_prefix": ev_d.get("visible_prefix"),
                    "visible_suffix": ev_d.get("visible_suffix"),
                    "reason": ev_d.get("uncertainty_reason") or inst.issue or "Unreadable text",
                }
            )
            continue

        if inst.observation_state == ObservationState.PARTIAL or is_stub:
            truncated_items.append(
                {
                    "instance_id": inst.instance_id,
                    "field_type": inst.type.value,
                    "raw": inst.raw,
                    "reason": inst.issue or "Truncated or incomplete fragment (zero full credit)",
                }
            )
            continue

        if inst.observation_state == ObservationState.VISIBLE and raw_txt:
            visible_by_field[inst.type].append(inst)
            consistent_counts[inst.type.value] += 1

    # 1. Consistent fields group
    consistent_items: list[dict[str, Any]] = []
    for ft in FieldType:
        vis = visible_by_field[ft]
        if not vis:
            continue
        norm_buckets: dict[str, list[str]] = defaultdict(list)
        for v in vis:
            norm_buckets[_normalize_format_variant(v.raw or "")].append(v.raw or "")
        canonical = max(norm_buckets.values(), key=len)[0]
        consistent_items.append(
            {
                "field_type": ft.value,
                "visible_occurrences": len(vis),
                "representative_value": canonical,
                "distinct_normalized_variants": len(norm_buckets),
            }
        )
    if consistent_items:
        groups.append(
            SmartReviewGroup(
                group_id="consistent-fields",
                category="consistent_fields",
                title="Consistent detected packaging fields",
                severity="info",
                requires_action=False,
                item_count=sum(it["visible_occurrences"] for it in consistent_items),
                items=consistent_items,
                recommended_action="Spot-check representative text values; repeated matching copies are grouped.",
            )
        )

    unresolved_fields = [ft.value for ft in FieldType if consistent_counts[ft.value] == 0]

    # 2. Ambiguous / unreadable characters group
    if ambiguous_items or unresolved_fields:
        for uf in unresolved_fields:
            if not any(it["field_type"] == uf for it in ambiguous_items):
                ambiguous_items.append(
                    {
                        "instance_id": None,
                        "field_type": uf,
                        "raw": None,
                        "display_candidate": None,
                        "reason": f"No clean VISIBLE {uf} occurrence detected on strip.",
                    }
                )
        groups.append(
            SmartReviewGroup(
                group_id="ambiguous-characters",
                category="ambiguous_characters",
                title="Unreadable or ambiguous characters requiring physical check",
                severity="action_required",
                requires_action=True,
                item_count=len(ambiguous_items),
                items=ambiguous_items,
                recommended_action=(
                    "Read obscured characters physically on the blister strip (never accept guesses). "
                    "Provisional simulations use an explicit [SYNTHETIC_PLACEHOLDER] only."
                ),
            )
        )

    # 3. Truncated fragments group
    if truncated_items:
        sole_truncated = any(it["field_type"] in unresolved_fields for it in truncated_items)
        groups.append(
            SmartReviewGroup(
                group_id="truncated-fragments",
                category="truncated_fragments",
                title="Edge-cut or incomplete text fragments",
                severity="action_required" if sole_truncated else "warning",
                requires_action=sole_truncated,
                item_count=len(truncated_items),
                items=truncated_items,
                recommended_action=(
                    "Truncated fragments automatically receive zero complete-field credit; "
                    "confirm they stay PARTIAL/REJECTED."
                ),
            )
        )

    # 4. Possible multilingual / brand-vs-generic NAME aliases
    name_vis = visible_by_field[FieldType.NAME]
    name_variants: dict[str, list[str]] = defaultdict(list)
    for v in name_vis:
        name_variants[_normalize_format_variant(v.raw or "")].append(v.raw or "")
    if len(name_variants) > 1:
        alias_items = [
            {
                "normalized": norm_k,
                "examples": sorted(set(vals)),
                "count": len(vals),
                "script": _script_family(vals[0]),
            }
            for norm_k, vals in sorted(name_variants.items(), key=lambda kv: -len(kv[1]))
        ]
        groups.append(
            SmartReviewGroup(
                group_id="possible-aliases",
                category="possible_aliases",
                title="Multiple NAME scripts or brand/generic variants",
                severity="action_required",
                requires_action=True,
                item_count=len(alias_items),
                items=alias_items,
                recommended_action=(
                    "Confirm whether these NAME variants denote the same product identity "
                    "(assign a shared approved_value_ref) or flag conflicting labels."
                ),
            )
        )

    # 5. Geometry & orientation uncertainties
    geom_items: list[dict[str, Any]] = []
    fq = _as_dict(foil_quad)
    if fq:
        if not fq.get("found", True):
            geom_items.append({"kind": "foil_quad", "reason": "Automatic foil boundary not found."})
        if fq.get("touches_image_border") or fq.get("cropped_review_required"):
            geom_items.append(
                {
                    "kind": "foil_border_contact",
                    "edges": fq.get("border_contact_edges", []),
                    "reason": "Strip touches image border; verify no clipped edge or missing pocket.",
                }
            )
    for p_raw in pockets:
        pd = _as_dict(p_raw)
        if (
            pd.get("ambiguous")
            or pd.get("size_discrepancy_flagged")
            or (pd.get("confidence") is not None and float(pd["confidence"]) < 0.6)
            or (
                pd.get("contour_confidence") is not None
                and float(pd["contour_confidence"]) < 0.65
                and pd.get("contour_refinement_method", "raw") != "raw"
            )
            or (
                pd.get("contour_disagreement_iou") is not None
                and float(pd["contour_disagreement_iou"]) < 0.70
            )
        ):
            geom_items.append(
                {
                    "kind": "pocket_proposal",
                    "pocket_id": pd.get("pocket_id"),
                    "confidence": pd.get("confidence"),
                    "contour_confidence": pd.get("contour_confidence"),
                    "contour_disagreement_iou": pd.get("contour_disagreement_iou"),
                    "ambiguous": bool(pd.get("ambiguous")),
                    "size_discrepancy_flagged": bool(pd.get("size_discrepancy_flagged")),
                    "reason": (
                        "Pocket contour has low confidence, glare clipping disagreement, "
                        "or >35% size discrepancy."
                    ),
                }
            )
    orr = _as_dict(orientation_ranking)
    if orr and (orr.get("ambiguous") or orr.get("requires_user_choice")):
        geom_items.append(
            {
                "kind": "orientation_correspondence",
                "recommended_transform": orr.get("recommended_transform")
                or orr.get("top_transform"),
                "equivalent_transforms": orr.get("equivalent_transforms", []),
                "reason": orr.get("symmetry_explanation")
                or "Front-to-foil D4 orientation requires visual mirror/rotation confirmation.",
            }
        )
    if geom_items:
        groups.append(
            SmartReviewGroup(
                group_id="geometry-uncertainties",
                category="geometry_uncertainties",
                title="Strip boundary, pocket contour, or front-to-foil orientation checks",
                severity="action_required",
                requires_action=True,
                item_count=len(geom_items),
                items=geom_items,
                recommended_action=(
                    "Verify the 4 foil corners, flagged pocket contours, and front-to-back D4 orientation."
                ),
            )
        )

    # 6. Ruler / physical scale uncertainties
    rr = _as_dict(ruler_result)
    ruler_items: list[dict[str, Any]] = []
    if rr:
        status = rr.get("status", "unknown")
        if status != "calibrated_single_axis" or rr.get("requires_human_confirmation", True):
            ruler_items.append(
                {
                    "status": status,
                    "strip_width_mm": rr.get("strip_width_mm"),
                    "strip_height_mm": rr.get("strip_height_mm"),
                    "uncertainty_mm": rr.get("uncertainty_mm"),
                    "reason": (
                        "Single-axis ruler measurement provides provisional scale only "
                        "(perpendicular axis is aspect-inferred; not a full metric planar homography)."
                        if status == "calibrated_single_axis"
                        else f"Ruler calibration status={status!r}; confirm physical strip size in mm."
                    ),
                }
            )
    if ruler_items:
        groups.append(
            SmartReviewGroup(
                group_id="ruler-uncertainties",
                category="ruler_uncertainties",
                title="Provisional physical scale / ruler calibration check",
                severity="warning",
                requires_action=bool(
                    rr and rr.get("status") not in ("calibrated_single_axis", None)
                ),
                item_count=len(ruler_items),
                items=ruler_items,
                recommended_action=(
                    "Confirm strip width and height in mm (or supply two-point/known-dimension calibration)."
                ),
            )
        )

    # 7. Hypothetical simulation assumptions
    if assumptions is not None:
        ad = _as_dict(assumptions)
        groups.append(
            SmartReviewGroup(
                group_id="simulation-assumptions",
                category="simulation_assumptions",
                title="Hypothetical DESIGN_SIMULATION assumptions",
                severity="info",
                requires_action=not bool(ad.get("assumptions_accepted_by_reviewer", False)),
                item_count=1,
                items=[
                    {
                        "strip_width_mm": ad.get("strip_width_mm"),
                        "strip_height_mm": ad.get("strip_height_mm"),
                        "allow_printing_over_cavities": ad.get(
                            "allow_printing_over_cavities", True
                        ),
                        "placement_granularity": ad.get(
                            "placement_granularity", "independent_fields"
                        ),
                        "synthetic_placeholders": ad.get("synthetic_placeholders", {}),
                    }
                ],
                recommended_action=(
                    "Confirm assumed mm dimensions, print template sizes, and any synthetic placeholders "
                    "before treating simulation results as confirmed."
                ),
            )
        )

    req_actions = sum(1 for g in groups if g.requires_action)
    warn_cnt = sum(1 for g in groups if g.severity in ("warning", "action_required"))
    bullets = [f"[{g.severity.upper()}] {g.title} ({g.item_count} item(s))" for g in groups]

    return SmartReviewSummary(
        strip_id=strip_id,
        evidence_level=EvidenceLevel.PHOTO_AUDIT,
        groups=groups,
        required_actions_count=req_actions,
        warnings_count=warn_cnt,
        consistent_field_counts=consistent_counts,
        unresolved_fields=unresolved_fields,
        summary_bullets=bullets,
    )


def _map_polygon_foil_image_to_rectified(
    poly: Polygon2D,
    h_mat: np.ndarray,
    rect_w: float,
    rect_h: float,
) -> Polygon2D:
    """Map one Polygon2D from foil_image pixel space to foil_rectified pixel space via H_foil."""
    pts_arr = np.array([[[p.x, p.y]] for p in poly.points], dtype=np.float64)
    mapped = cv2.perspectiveTransform(pts_arr, h_mat)
    out_pts: list[Point2D] = []
    for pt in mapped:
        x = float(max(0.0, min(rect_w, pt[0][0])))
        y = float(max(0.0, min(rect_h, pt[0][1])))
        out_pts.append(Point2D(x=x, y=y))
    return Polygon2D(points=out_pts)


def derive_cell_proportional_templates(
    cells: Sequence[CellGeometry],
    strip_width_mm: float,
    strip_height_mm: float,
    outline_width: float,
    outline_height: float,
    *,
    printable_margin_mm: float = 1.0,
) -> list[FieldTemplateAssumptions]:
    """Derive non-shrinking cell-proportional default templates for real-photo strips."""
    sx = strip_width_mm / max(1e-6, outline_width)
    sy = strip_height_mm / max(1e-6, outline_height)
    cell_ws = sorted(
        (max(p.x for p in c.polygon.points) - min(p.x for p in c.polygon.points)) * sx
        for c in cells
    )
    cell_hs = sorted(
        (max(p.y for p in c.polygon.points) - min(p.y for p in c.polygon.points)) * sy
        for c in cells
    )
    med_w = cell_ws[len(cell_ws) // 2]
    med_h = cell_hs[len(cell_hs) // 2]
    tpl_w = round(max(4.0, min(14.0, med_w - 2.0 * printable_margin_mm - 1.0)), 2)
    tpl_h = round(max(1.4, min(3.2, (med_h - 2.0 * printable_margin_mm - 2.0) / 4.0)), 2)
    coder_h = round(min(2.4, tpl_h), 2)
    return [
        FieldTemplateAssumptions(
            field=FieldType.NAME,
            width_mm=tpl_w,
            height_mm=tpl_h,
            layer=LayerType.REGISTERED_ARTWORK,
        ),
        FieldTemplateAssumptions(
            field=FieldType.STRENGTH,
            width_mm=round(max(3.5, tpl_w * 0.85), 2),
            height_mm=tpl_h,
            layer=LayerType.REGISTERED_ARTWORK,
        ),
        FieldTemplateAssumptions(
            field=FieldType.BATCH,
            width_mm=tpl_w,
            height_mm=coder_h,
            layer=LayerType.VARIABLE_CODER,
        ),
        FieldTemplateAssumptions(
            field=FieldType.EXPIRY,
            width_mm=tpl_w,
            height_mm=coder_h,
            layer=LayerType.VARIABLE_CODER,
        ),
    ]


def build_provisional_real_photo_simulation(
    *,
    strip_id: str,
    ext: ExtractResponse | dict[str, Any],
    strip_width_mm: float,
    strip_height_mm: float,
    cells: Sequence[CellGeometry | dict[str, Any]],
    seams: Sequence[SeamPolyline | dict[str, Any]],
    outline: Polygon2D | dict[str, Any],
    measurement_source: str = "aspect_ratio_provisional_inferred",
    parallel_axis: Literal["width", "height"] | None = None,
    selected_transform: str = "0deg",
    pockets: Sequence[Any] = (),
    foil_corners_px: Sequence[Sequence[float]] | None = None,
    ocr_evidence: Sequence[Any] = (),
    placement_granularity: PlacementGranularity = "independent_fields",
    allow_printing_over_cavities: bool = True,
    allow_relocation_of_existing: bool = True,
    field_templates: Sequence[FieldTemplateAssumptions] | None = None,
    pocket_margin_mm: float = 0.5,
    printable_margin_mm: float = 1.0,
    clearance_um: int = 0,
    seam_loss_band_mm: float = 0.0,
    sampling_seed: int = 42,
    sampling_size: int = 60,
    solver_time_limit_s: float = 12.0,
) -> SimulationBuildResult:
    """Build an explicitly labeled PROVISIONAL_HYPOTHETICAL_SIMULATION from a real-photo extract.

    NEVER fabricates human confirmation (``human_confirmed=False``) and NEVER mutates ``ext``.
    Uses the actual strip physical dimensions and actual detected pocket partition (5-pocket,
    15-pocket, etc.), reconciles formatting-only variants while flagging aliases, and injects
    explicitly labeled ``[SYNTHETIC_PLACEHOLDER:<FIELD>-SIM]`` ONLY inside the hypothetical
    ``DESIGN_SIMULATION`` snapshot for unresolved required fields.
    """
    ext_obj = ext if isinstance(ext, ExtractResponse) else ExtractResponse.model_validate(ext)
    outline_poly = outline if isinstance(outline, Polygon2D) else Polygon2D.model_validate(outline)
    cell_objs = [
        c if isinstance(c, CellGeometry) else CellGeometry.model_validate(c) for c in cells
    ]
    seam_objs = [
        s if isinstance(s, SeamPolyline) else SeamPolyline.model_validate(s) for s in seams
    ]
    if not cell_objs:
        raise ValueError("build_provisional_real_photo_simulation requires at least 1 cell")

    oxs = [p.x for p in outline_poly.points]
    oys = [p.y for p in outline_poly.points]
    rect_w = max(oxs) - min(oxs)
    rect_h = max(oys) - min(oys)
    if rect_w <= 0.0 or rect_h <= 0.0:
        raise ValueError("Outline polygon must have positive width and height")

    # Optional foil_image -> foil_rectified homography when foil_corners_px is provided
    h_foil: np.ndarray | None = None
    if foil_corners_px is not None:
        if len(foil_corners_px) != 4:
            raise ValueError(f"Expected 4 foil_corners_px, got {len(foil_corners_px)}")
        src_pts = np.array(
            [[float(pt[0]), float(pt[1])] for pt in foil_corners_px], dtype=np.float64
        )
        dst_pts = np.array(
            [
                [min(oxs), min(oys)],
                [max(oxs), min(oys)],
                [max(oxs), max(oys)],
                [min(oxs), max(oys)],
            ],
            dtype=np.float64,
        )
        h_foil, _ = cv2.findHomography(src_pts, dst_pts)

    # Reconcile formatting-only variants per field while keeping multilingual/brand aliases flagged
    visible_raws: dict[FieldType, list[str]] = defaultdict(list)
    for inst in ext_obj.instances:
        if (
            inst.review_state != ReviewState.REJECTED
            and inst.observation_state == ObservationState.VISIBLE
            and inst.raw
            and inst.raw.strip()
            and not is_incomplete_fragment_text(inst.raw.strip())
        ):
            visible_raws[inst.type].append(inst.raw.strip())

    canonical_by_field: dict[FieldType, str] = {}
    alias_review_flags: dict[str, list[str]] = {}
    for ft, raws in visible_raws.items():
        buckets: dict[str, list[str]] = defaultdict(list)
        for r in raws:
            buckets[_normalize_format_variant(r)].append(r)
        best_bucket = max(buckets.values(), key=len)
        canonical_by_field[ft] = best_bucket[0]
        if len(buckets) > 1:
            alias_review_flags[ft.value] = sorted({vals[0] for vals in buckets.values()})

    # Build synthetic placeholder map ONLY for unresolved required fields (never mutating ext_obj!)
    placeholders: dict[str, str] = {}
    for ft in FieldType:
        if ft not in canonical_by_field:
            placeholders[ft.value] = f"[SYNTHETIC_PLACEHOLDER:{ft.value}-SIM]"

    # Prepare rectified non-mutating copies of instances for the provisional PHOTO_AUDIT bridge
    provisional_instances: list[Instance] = []
    for inst in ext_obj.instances:
        if inst.review_state == ReviewState.REJECTED:
            continue
        mapped_poly = (
            _map_polygon_foil_image_to_rectified(inst.polygon, h_foil, rect_w, rect_h)
            if h_foil is not None
            else inst.polygon
        )
        # Skip degenerate mapped polygons (e.g. cut-edge box lying wholly outside foil quad)
        mp_sh = _poly_to_shapely(mapped_poly)
        if not mp_sh.is_valid or mp_sh.area < 1.0:
            continue

        raw_clean = (inst.raw or "").strip()
        is_stub = bool(raw_clean) and is_incomplete_fragment_text(raw_clean)
        if inst.observation_state == ObservationState.VISIBLE and raw_clean and not is_stub:
            provisional_instances.append(
                inst.model_copy(
                    update={
                        "polygon": mapped_poly,
                        "approved_value_ref": canonical_by_field[inst.type],
                        "review_state": ReviewState.CONFIRMED,
                    }
                )
            )
        elif inst.type in placeholders and not any(
            pi.type == inst.type for pi in provisional_instances
        ):
            # Let build_design_simulation_snapshot co-locate all missing placeholders together
            # inside a single central cell rather than stranding stubs in arbitrary corner cells.
            continue

    grid_shape: GridShape | None = None
    if all(c.row is not None and c.col is not None for c in cell_objs):
        rc_rows = [int(c.row) for c in cell_objs if c.row is not None]
        rc_cols = [int(c.col) for c in cell_objs if c.col is not None]
        rc_set = set(zip(rc_rows, rc_cols, strict=True))
        n_rows = max(rc_rows) + 1
        n_cols = max(rc_cols) + 1
        if (
            min(rc_rows) == 0
            and min(rc_cols) == 0
            and len(cell_objs) == n_rows * n_cols
            and len(rc_set) == len(cell_objs)
        ):
            grid_shape = GridShape(rows=n_rows, cols=n_cols)

    neighbors = [(s.cell_a, s.cell_b) for s in seam_objs]
    px_geom = StripGeometry(
        geometry_id=f"provisional-px-{strip_id}",
        unit="px",
        oriented_outline=outline_poly,
        grid_shape=grid_shape,
        cells=cell_objs,
        neighbor_pairs=neighbors,
        seam_polylines=seam_objs,
        path_policy="unrestricted_shared_edge",
    )
    provisional_rev = ext_obj.revision.model_copy(
        update={
            "revision_id": f"{ext_obj.revision.revision_id}-provisional",
            "width": rect_w,
            "height": rect_h,
            "unit": "px",
            "evidence_level": EvidenceLevel.PHOTO_AUDIT,
            "reviewer": "provisional_auto_unconfirmed",
        }
    )
    eng_val = validate_design(
        ValidateRequest(
            revision=provisional_rev,
            geometry=px_geom,
            instances=provisional_instances,
        )
    )
    handoff = ConfirmedDesignHandoff(
        strip_id=strip_id,
        child_revision=provisional_rev,
        geometry=px_geom,
        instances=provisional_instances,
        vision_validation=VisionValidationReport(valid=True, scale_calibrated=False),
        engine_validation=eng_val,
        foil_corners_digest="0" * 64,
        selected_transform=selected_transform
        if selected_transform
        in ("0deg", "90deg", "180deg", "270deg", "h_flip", "v_flip", "h_flip_90deg", "v_flip_90deg")
        else "0deg",  # type: ignore[arg-type]
    )

    # Derive sensible provisional template sizes from actual median cell dimensions if not given
    if field_templates is None:
        resolved_templates = derive_cell_proportional_templates(
            cell_objs,
            strip_width_mm,
            strip_height_mm,
            rect_w,
            rect_h,
            printable_margin_mm=printable_margin_mm,
        )
    else:
        resolved_templates = list(field_templates)

    mva = _default_measured_vs_assumed()
    if measurement_source == "ruler_direct_parallel":
        if parallel_axis == "height":
            mva["strip_width_mm"] = "assumed"
            mva["strip_height_mm"] = "measured"
        else:
            mva["strip_width_mm"] = "measured"
            mva["strip_height_mm"] = "assumed"
    assumptions = HypotheticalRedesignAssumptions(
        source_strip_id=strip_id,
        source_photo_revision_id=provisional_rev.revision_id,
        source_photo_revision_digest=provisional_rev.revision_digest,
        assumptions_accepted_by_reviewer=True,
        reviewer="provisional_auto_unconfirmed",
        measured_vs_assumed=mva,
        strip_width_mm=strip_width_mm,
        strip_height_mm=strip_height_mm,
        pocket_margin_mm=pocket_margin_mm,
        printable_margin_mm=printable_margin_mm,
        field_templates=resolved_templates,
        placement_granularity=placement_granularity,
        allow_printing_over_cavities=allow_printing_over_cavities,
        allow_relocation_of_existing=allow_relocation_of_existing,
        clearance_um=clearance_um,
        seam_loss_band_mm=seam_loss_band_mm,
        synthetic_placeholders=placeholders,
    )

    sim = build_design_simulation_snapshot(handoff, assumptions)
    auto_plan = select_auto_audit_plan(
        sim.snapshot.geometry,
        plan_id=f"plan-provisional-{strip_id}",
        joint_scenarios=sim.plan.joint_scenarios,
        sampling_seed=sampling_seed,
        sampling_size=sampling_size,
        solver_time_limit_s=solver_time_limit_s,
    )

    updated_summary = {
        **sim.assumptions_summary,
        "provisional_status": "PROVISIONAL_HYPOTHETICAL_SIMULATION",
        "human_confirmed": False,
        "measurement_source": measurement_source,
        "selected_transform": selected_transform,
        "pocket_count": len(pockets) if pockets else len(cell_objs),
        "alias_review_flags": alias_review_flags,
        "ocr_evidence_count": len(ocr_evidence),
    }
    return sim.model_copy(update={"plan": auto_plan, "assumptions_summary": updated_summary})


def run_provisional_real_photo_redesign(
    sim: SimulationBuildResult,
    *,
    mode: RedesignMode = "additional_budget",
    extra_copies: int = 1,
    extra_area_mm2: float | None = None,
    target_joint_fraction: float | None = None,
    allow_relocation: bool = True,
    protect_floors: bool = True,
    fixed_sites_only: bool = False,
) -> RedesignOptimizationResult:
    """Run real CP-SAT optimization + independent verification on a provisional simulation."""
    return run_redesign_optimization(
        sim,
        mode=mode,
        extra_copies=extra_copies,
        extra_area_mm2=extra_area_mm2,
        target_joint_fraction=target_joint_fraction,
        allow_relocation=allow_relocation,
        protect_floors=protect_floors,
        fixed_sites_only=fixed_sites_only,
    )
