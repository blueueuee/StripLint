"""Production reviewer-confirmation workflow bridging Stage 4B proposals to deterministic audit.

Strictly offline and non-regulatory: zero LLM calls, zero silent auto-confirmation,
zero silent double-transforms, and zero silent evidence-level promotion beyond
``EvidenceLevel.PHOTO_AUDIT``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from shapely.geometry import Polygon as ShapelyPolygon

from backend.engine.audit import run_audit
from backend.engine.replay import run_replay
from backend.engine.validate import validate_design
from backend.vision.errors import (
    CoordinateMappingError,
    RectificationError,
    ReviewerWorkflowError,
)
from backend.vision.geometry import (
    _validate_quad_corners,
    apply_homography,
    apply_reviewer_instance_edits,
    build_reviewer_strip_geometry,
    invert_transform,
    verify_transform_round_trip,
)
from backend.vision.ocr_evidence import is_incomplete_fragment_text
from backend.vision.pocket_geometry import (
    DIHEDRAL_TRANSFORMS,
    DihedralTransform,
    PartitionValidationResult,
    PocketProposal,
    PocketSource,
    apply_dihedral_transform_point,
    attach_cavity_keep_outs,
    build_clipped_voronoi_partition,
    project_pockets_to_foil,
    validate_partition_topology,
)
from backend.vision.types import VisionValidationReport
from backend.vision.validation import validate_vision_revision
from shared.schemas.api import (
    AuditRequest,
    AuditResponse,
    ExtractResponse,
    ReplayRequest,
    ReplayResponse,
    ReplayTraceSpec,
    ValidateRequest,
    ValidateResponse,
)
from shared.schemas.enums import EvidenceLevel, ObservationState, ReviewState
from shared.schemas.geometry import (
    CellGeometry,
    Point2D,
    Polygon2D,
    SeamPolyline,
    StripGeometry,
    Transform2D,
)
from shared.schemas.models import AuditPlan, Instance, SourceRevision

_SUPPORTED_SCHEMA_VERSION = "stage4b.v1"
_BOUNDS_TOL_PX = 1e-3
_MAX_RECTIFIED_SIDE_PX = 6000
_MAX_RECTIFIED_PIXELS = 24_000_000


def compute_foil_corners_digest(corners_tl_tr_br_bl: Sequence[Sequence[float]]) -> str:
    """Compute canonical SHA-256 hex digest matching ``build_stage4b_proposals.py``."""
    if len(corners_tl_tr_br_bl) != 4:
        raise ReviewerWorkflowError(
            f"Expected 4 foil corner coordinates (TL, TR, BR, BL), got {len(corners_tl_tr_br_bl)}"
        )
    normalized: list[list[float]] = []
    for idx, pt in enumerate(corners_tl_tr_br_bl):
        if len(pt) != 2:
            raise ReviewerWorkflowError(f"Foil corner[{idx}] must be an [x, y] pair")
        x, y = pt[0], pt[1]
        if isinstance(x, bool) or isinstance(y, bool):
            raise ReviewerWorkflowError(f"Foil corner[{idx}] coordinates must be numeric")
        xf, yf = float(x), float(y)
        if not (math.isfinite(xf) and math.isfinite(yf)):
            raise ReviewerWorkflowError(f"Foil corner[{idx}] coordinates must be finite")
        normalized.append([xf, yf])
    canonical = json.dumps(normalized, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


# ---------------------------------------------------------------------------
# Typed Pydantic DTOs for schema_version="stage4b.v1"
# ---------------------------------------------------------------------------
class FoilRectificationConfirmation(BaseModel):
    """Foil 4-corner rectification proposal and calibration declaration."""

    model_config = ConfigDict(frozen=True)

    confirmed: bool = False
    corners_tl_tr_br_bl_px: list[list[float]]
    applied_foil_corners_digest: str | None = None
    unit: str = "px"
    scale_calibrated: bool = False
    known_physical_size_mm: tuple[float, float] | None = None
    asymmetric_marker_expected: str | None = None
    asymmetric_marker_observed: str | None = None
    check_landmarks: list[tuple[tuple[float, float], tuple[float, float]]] | None = None
    max_residual_px: float = Field(default=5.0, gt=0.0)


class OrientationConfirmation(BaseModel):
    """Human-confirmed front-to-back D4 orientation/mirror correspondence."""

    model_config = ConfigDict(frozen=True)

    confirmed: bool = False
    selected_transform: str | None = None
    alternatives: list[str] = Field(default_factory=lambda: list(DIHEDRAL_TRANSFORMS))
    mirror_verified: bool = False
    note: str | None = None


class PocketConfirmationItem(BaseModel):
    """Single confirmed pocket center proposal in front-rectified coordinates."""

    model_config = ConfigDict(frozen=True)

    pocket_id: str = Field(min_length=1)
    x_front_px: float = 0.0
    y_front_px: float = 0.0
    u_norm: float = Field(ge=0.0, le=1.0)
    v_norm: float = Field(ge=0.0, le=1.0)
    rx_norm: float = Field(gt=0.0, le=1.0)
    ry_norm: float = Field(gt=0.0, le=1.0)
    angle_deg: float = 0.0
    confidence: float = Field(ge=0.0, le=1.0)
    source: PocketSource = "multi_cue_cv"
    ambiguous: bool = False
    confirmed: bool = False
    shape_kind: Literal["circle", "ellipse", "oblong", "rounded_rect", "irregular"] = "ellipse"
    contour_points_front_px: list[tuple[float, float]] = Field(default_factory=list)
    contour_points_norm: list[tuple[float, float]] = Field(default_factory=list)
    size_discrepancy_flagged: bool = False


class PocketProposalsSection(BaseModel):
    """Front-face pocket proposals section inside ``stage4b.v1`` bundle."""

    model_config = ConfigDict(frozen=True)

    confirmed: bool = False
    front_image_path: str | None = None
    front_strip_quad_px: list[list[float]] = Field(default_factory=list)
    front_rectified_size_px: list[int] = Field(default_factory=list)
    items: list[PocketConfirmationItem] = Field(default_factory=list)


class CellPartitionConfirmation(BaseModel):
    """Cell partition declaration (Voronoi from front pockets or custom edited cells)."""

    model_config = ConfigDict(frozen=True)

    confirmed: bool = False
    status: str = "PROPOSED_UNCONFIRMED"
    partition_mode: Literal["voronoi_from_front_pockets", "custom_foil_rectified"] = (
        "voronoi_from_front_pockets"
    )
    geometry_id: str = Field(min_length=1)
    unit: str = "px"
    path_policy: str = "unrestricted_shared_edge"
    applied_transform: str | None = None
    applied_foil_corners_digest: str | None = None
    outline_polygon: Polygon2D | None = None
    cells: list[CellGeometry] = Field(default_factory=list)
    seam_polylines: list[SeamPolyline] = Field(default_factory=list)
    topology_validation: PartitionValidationResult | None = None


class InstanceConfirmationItem(BaseModel):
    """Human review disposition and geometry for one extracted packaging text instance."""

    model_config = ConfigDict(frozen=True)

    confirmed: bool = False
    coordinate_frame: Literal["foil_image", "foil_rectified"] = "foil_image"
    applied_foil_corners_digest: str | None = None
    instance_id: str = Field(min_length=1)
    type: str = Field(min_length=1)
    original_raw: str | None = None
    raw: str | None = None
    approved_value_ref: str | None = None
    semantic_group: str | None = None
    observation_state: ObservationState
    review_state: ReviewState
    polygon: Polygon2D
    issue: str | None = None


class ReplayTraceProposal(BaseModel):
    """Optional single-step replay trace seed."""

    model_config = ConfigDict(frozen=True)

    trace_id: str = Field(min_length=1)
    outgoing_cells_step1: list[str] = Field(default_factory=list)


class ReviewerConfirmationBundle(BaseModel):
    """Top-level ``stage4b.v1`` human reviewer confirmation bundle."""

    model_config = ConfigDict(frozen=True)

    schema_version: str
    status: str = "CANDIDATE_PROPOSAL_UNCONFIRMED"
    strip_id: str = Field(min_length=1)
    human_confirmation_required: bool = True
    confirmed: bool = False
    reviewer: str = ""
    review_notes: str = ""
    source_extraction_path: str | None = None
    cloud_status: str = "unknown"
    source_revision_id: str | None = None
    source_revision_digest: str | None = None
    source_artifact_digest: str | None = None
    foil_rectification_proposal: FoilRectificationConfirmation
    orientation_correspondence: OrientationConfirmation
    pocket_proposals: PocketProposalsSection
    cell_partition_proposal: CellPartitionConfirmation
    instance_confirmations: list[InstanceConfirmationItem] = Field(default_factory=list)
    replay_trace_proposal: ReplayTraceProposal | None = None


class ConfirmedDesignHandoff(BaseModel):
    """Validated immutable handoff ready for offline ``PHOTO_AUDIT`` execution."""

    model_config = ConfigDict(frozen=True)

    strip_id: str
    child_revision: SourceRevision
    geometry: StripGeometry
    instances: list[Instance]
    vision_validation: VisionValidationReport
    engine_validation: ValidateResponse
    foil_corners_digest: str
    selected_transform: DihedralTransform


class ConfirmedAuditResult(BaseModel):
    """Output of deterministic offline audit (and optional replay) on confirmed handoff."""

    model_config = ConfigDict(frozen=True)

    handoff: ConfirmedDesignHandoff
    audit_response: AuditResponse
    replay_response: ReplayResponse | None = None


# ---------------------------------------------------------------------------
# Internal Homography & Validation Helpers
# ---------------------------------------------------------------------------
def _compute_foil_homography(
    corners_raw: Sequence[Sequence[float]],
) -> tuple[list[tuple[float, float]], int, int, Transform2D, Transform2D]:
    """Validate 4 foil corners and solve invertible ``H_foil: foil_image -> foil_rectified``."""
    try:
        pts = _validate_quad_corners([(float(p[0]), float(p[1])) for p in corners_raw])
    except (RectificationError, CoordinateMappingError, IndexError, TypeError, ValueError) as exc:
        raise ReviewerWorkflowError(f"Invalid foil rectification corners: {exc}") from exc

    top_w = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
    bot_w = math.hypot(pts[2][0] - pts[3][0], pts[2][1] - pts[3][1])
    left_h = math.hypot(pts[3][0] - pts[0][0], pts[3][1] - pts[0][1])
    right_h = math.hypot(pts[2][0] - pts[1][0], pts[2][1] - pts[1][1])
    out_w = max(2, round(max(top_w, bot_w)))
    out_h = max(2, round(max(left_h, right_h)))

    if out_w > _MAX_RECTIFIED_SIDE_PX or out_h > _MAX_RECTIFIED_SIDE_PX:
        raise ReviewerWorkflowError(
            f"Rectified foil size ({out_w}x{out_h}) exceeds max side {_MAX_RECTIFIED_SIDE_PX} px"
        )
    if out_w * out_h > _MAX_RECTIFIED_PIXELS:
        raise ReviewerWorkflowError(
            f"Rectified foil size ({out_w}x{out_h}) exceeds max pixel budget "
            f"{_MAX_RECTIFIED_PIXELS}"
        )

    src = np.asarray(pts, dtype=np.float64)
    dst = np.asarray(
        [[0.0, 0.0], [float(out_w), 0.0], [float(out_w), float(out_h)], [0.0, float(out_h)]],
        dtype=np.float64,
    )
    h_mat, _ = cv2.findHomography(src, dst, method=0)
    if h_mat is None or h_mat.shape != (3, 3) or not np.all(np.isfinite(h_mat)):
        raise ReviewerWorkflowError("Failed to solve a valid foil rectification homography")

    h_fwd = Transform2D(matrix=[float(v) for v in h_mat.reshape(9)])
    try:
        h_inv = invert_transform(h_fwd)
        verify_transform_round_trip(h_fwd, h_inv, pts, tol_px=1e-3)
    except CoordinateMappingError as exc:
        raise ReviewerWorkflowError(f"Foil homography invertibility check failed: {exc}") from exc

    return pts, out_w, out_h, h_fwd, h_inv


def _verify_calibration_claim(
    foil_sec: FoilRectificationConfirmation,
    h_fwd: Transform2D,
) -> None:
    """Reject unverified physical scale claims (never trust flags without proof)."""
    if not foil_sec.scale_calibrated and foil_sec.unit == "px":
        return

    reasons: list[str] = []
    phys = foil_sec.known_physical_size_mm
    if (
        phys is None
        or len(phys) != 2
        or not all(
            not isinstance(v, bool) and math.isfinite(float(v)) and float(v) > 0.0 for v in phys
        )
    ):
        reasons.append("missing or invalid known_physical_size_mm")

    exp_m = (foil_sec.asymmetric_marker_expected or "").strip()
    obs_m = (foil_sec.asymmetric_marker_observed or "").strip()
    if not exp_m or not obs_m or exp_m != obs_m:
        reasons.append("asymmetric_marker not verified/matching")

    landmarks = foil_sec.check_landmarks or []
    if not landmarks:
        reasons.append("missing non-empty check_landmarks")
    else:
        for idx, (src_pt, exp_pt) in enumerate(landmarks):
            try:
                px, py = apply_homography(h_fwd, (float(src_pt[0]), float(src_pt[1])))
                res = math.hypot(px - float(exp_pt[0]), py - float(exp_pt[1]))
            except (CoordinateMappingError, TypeError, ValueError) as exc:
                reasons.append(f"landmark[{idx}] invalid ({exc})")
                continue
            if not math.isfinite(res) or res > foil_sec.max_residual_px:
                reasons.append(
                    f"landmark[{idx}] residual {res:.3f} px > {foil_sec.max_residual_px:.3f} px"
                )

    if reasons:
        raise ReviewerWorkflowError(
            "Unverified physical calibration claim rejected "
            f"(scale_calibrated={foil_sec.scale_calibrated}, unit={foil_sec.unit!r}): "
            + "; ".join(reasons)
        )


def _map_and_validate_polygon(
    poly: Polygon2D,
    *,
    h_fwd: Transform2D | None,
    width: int,
    height: int,
    label: str,
    tol: float = _BOUNDS_TOL_PX,
) -> Polygon2D:
    """Map polygon (if ``h_fwd`` provided) and verify finite, simple, in-bounds geometry."""
    mapped_pts: list[Point2D] = []
    for p in poly.points:
        if h_fwd is not None:
            try:
                mx, my = apply_homography(h_fwd, (float(p.x), float(p.y)))
            except CoordinateMappingError as exc:
                raise ReviewerWorkflowError(f"{label}: homography mapping failed: {exc}") from exc
        else:
            mx, my = float(p.x), float(p.y)

        if not (math.isfinite(mx) and math.isfinite(my)):
            raise ReviewerWorkflowError(f"{label}: polygon contains non-finite coordinates")
        if mx < -tol or my < -tol or mx > float(width) + tol or my > float(height) + tol:
            raise ReviewerWorkflowError(
                f"{label}: coordinate ({mx:.2f}, {my:.2f}) falls outside rectified foil frame "
                f"[0, {width}] x [0, {height}] (zero silent clipping)"
            )
        mapped_pts.append(Point2D(x=mx, y=my))

    sp = ShapelyPolygon([(p.x, p.y) for p in mapped_pts])
    if not sp.is_valid or not sp.is_simple or not math.isfinite(sp.area) or sp.area <= 1e-9:
        raise ReviewerWorkflowError(
            f"{label}: polygon is invalid, self-intersecting, or degenerate in rectified frame"
        )
    return Polygon2D(points=mapped_pts)


def _check_confirmation_completeness(
    bundle: ReviewerConfirmationBundle,
    source_extract: ExtractResponse,
    *,
    expected_strip_id: str | None,
    foil_image_bytes: bytes | None,
) -> None:
    """Verify schema version, explicit human confirmation flags, revision digests, and IDs."""
    errors: list[str] = []

    if bundle.schema_version != _SUPPORTED_SCHEMA_VERSION:
        errors.append(
            f"Unsupported schema_version {bundle.schema_version!r}; "
            f"expected {_SUPPORTED_SCHEMA_VERSION!r}"
        )
    if expected_strip_id is not None and bundle.strip_id != expected_strip_id:
        errors.append(
            f"strip_id mismatch: bundle has {bundle.strip_id!r}, expected {expected_strip_id!r}"
        )
    if bundle.confirmed is not True:
        errors.append("Top-level bundle.confirmed must be true")
    if not bundle.reviewer.strip():
        errors.append("reviewer name must be non-empty")

    src_rev = source_extract.revision
    if bundle.source_revision_id != src_rev.revision_id:
        errors.append(
            f"source_revision_id mismatch: bundle={bundle.source_revision_id!r}, "
            f"source={src_rev.revision_id!r}"
        )
    if bundle.source_revision_digest != src_rev.revision_digest:
        errors.append(
            f"source_revision_digest mismatch: bundle={bundle.source_revision_digest!r}, "
            f"source={src_rev.revision_digest!r}"
        )
    if bundle.source_artifact_digest != src_rev.artifact_digest:
        errors.append(
            f"source_artifact_digest mismatch: bundle={bundle.source_artifact_digest!r}, "
            f"source={src_rev.artifact_digest!r}"
        )
    if foil_image_bytes is not None:
        actual_sha = hashlib.sha256(foil_image_bytes).hexdigest()
        if actual_sha != src_rev.artifact_digest:
            errors.append(
                f"foil_image_bytes SHA-256 ({actual_sha[:12]}...) does not match "
                f"source artifact_digest ({src_rev.artifact_digest[:12]}...)"
            )

    if bundle.foil_rectification_proposal.confirmed is not True:
        errors.append("foil_rectification_proposal.confirmed must be true")
    if bundle.orientation_correspondence.confirmed is not True:
        errors.append("orientation_correspondence.confirmed must be true")
    if bundle.pocket_proposals.confirmed is not True:
        errors.append("pocket_proposals.confirmed must be true")
    if not bundle.pocket_proposals.items:
        errors.append("pocket_proposals.items must contain at least one confirmed pocket")
    for p in bundle.pocket_proposals.items:
        if p.confirmed is not True:
            errors.append(f"pocket {p.pocket_id!r} confirmed must be true")
    if bundle.cell_partition_proposal.confirmed is not True:
        errors.append("cell_partition_proposal.confirmed must be true")

    # Verify instance confirmation completeness, uniqueness, type fidelity, and state consistency
    source_by_id = {inst.instance_id: inst for inst in source_extract.instances}
    source_ids = set(source_by_id.keys())
    seen_ids: set[str] = set()
    for item in bundle.instance_confirmations:
        if item.instance_id in seen_ids:
            errors.append(f"Duplicate instance_id in instance_confirmations: {item.instance_id!r}")
        seen_ids.add(item.instance_id)

        if (
            item.instance_id in source_by_id
            and item.type != source_by_id[item.instance_id].type.value
        ):
            errors.append(
                f"instance {item.instance_id!r} type mismatch: bundle has {item.type!r}, "
                f"source has {source_by_id[item.instance_id].type.value!r}"
            )

        if item.confirmed is not True:
            errors.append(f"instance {item.instance_id!r} confirmed must be true")
        if item.review_state in (ReviewState.UNREVIEWED, ReviewState.BLOCKED_CONFLICT):
            errors.append(
                f"instance {item.instance_id!r} review_state={item.review_state.value!r} "
                "is not permitted for confirmed audit"
            )
        if (
            item.observation_state in (ObservationState.UNREADABLE, ObservationState.ABSENT)
            and item.raw is not None
        ):
            errors.append(
                f"instance {item.instance_id!r} observation_state={item.observation_state.value!r} "
                "must have raw=null"
            )
        if item.observation_state in (ObservationState.VISIBLE, ObservationState.PARTIAL) and (
            item.raw is None or not item.raw.strip()
        ):
            errors.append(
                f"instance {item.instance_id!r} observation_state={item.observation_state.value!r} "
                "must have non-empty raw text"
            )
        if (
            item.observation_state == ObservationState.VISIBLE
            and item.review_state != ReviewState.REJECTED
            and is_incomplete_fragment_text(item.raw, "visible", None)
        ):
            errors.append(
                f"instance {item.instance_id!r} raw={item.raw!r} is an incomplete fragment "
                "and cannot be confirmed as observation_state='visible' complete identity"
            )

    unknown_ids = sorted(seen_ids - source_ids)
    omitted_ids = sorted(source_ids - seen_ids)
    if unknown_ids:
        errors.append(f"Unknown instance_id(s) not present in source extraction: {unknown_ids}")
    if omitted_ids:
        errors.append(f"Omitted source instance_id(s) missing confirmation: {omitted_ids}")

    if errors:
        raise ReviewerWorkflowError(
            "Reviewer confirmation integrity check failed: " + "; ".join(errors)
        )


def _check_zero_photo_audit_tolerances(plan: AuditPlan) -> None:
    for sc in plan.joint_scenarios:
        if (
            sc.artwork_dx != 0.0
            or sc.artwork_dy != 0.0
            or sc.coder_dx != 0.0
            or sc.coder_dy != 0.0
            or sc.seam_loss_band != 0.0
            or sc.phase_offset != 0.0
        ):
            raise ReviewerWorkflowError(
                f"Scenario {sc.scenario_id!r} specifies non-zero physical tolerances/offsets, "
                "which are forbidden at EvidenceLevel.PHOTO_AUDIT"
            )


# ---------------------------------------------------------------------------
# Public Orchestration API
# ---------------------------------------------------------------------------
def validate_and_apply_reviewer_confirmation(
    bundle: ReviewerConfirmationBundle,
    source_extract: ExtractResponse,
    *,
    expected_strip_id: str | None = None,
    foil_image_bytes: bytes | None = None,
) -> ConfirmedDesignHandoff:
    """Validate an explicit ``stage4b.v1`` reviewer bundle and construct an audited handoff."""
    _check_confirmation_completeness(
        bundle,
        source_extract,
        expected_strip_id=expected_strip_id,
        foil_image_bytes=foil_image_bytes,
    )

    # Validate D4 orientation transform
    sel_tf = bundle.orientation_correspondence.selected_transform
    if sel_tf is None or not str(sel_tf).strip():
        raise ReviewerWorkflowError(
            "orientation_correspondence.selected_transform must be explicitly selected"
        )
    if sel_tf not in DIHEDRAL_TRANSFORMS:
        raise ReviewerWorkflowError(
            f"Unsupported selected_transform {sel_tf!r}; expected one of {DIHEDRAL_TRANSFORMS}"
        )
    selected_transform: DihedralTransform = sel_tf  # type: ignore[assignment]

    # 3B: Foil corner digest + homography
    foil_sec = bundle.foil_rectification_proposal
    current_corners_digest = compute_foil_corners_digest(foil_sec.corners_tl_tr_br_bl_px)
    if (
        foil_sec.applied_foil_corners_digest is not None
        and foil_sec.applied_foil_corners_digest != current_corners_digest
    ):
        raise ReviewerWorkflowError(
            "Stale foil_rectification_proposal.applied_foil_corners_digest does not match "
            "corners_tl_tr_br_bl_px"
        )

    _pts, out_w, out_h, h_foil, h_foil_inv = _compute_foil_homography(
        foil_sec.corners_tl_tr_br_bl_px
    )
    _verify_calibration_claim(foil_sec, h_foil)

    # Map instances strictly once into foil_rectified space
    edits: dict[str, dict[str, Any]] = {}
    for item in bundle.instance_confirmations:
        if item.coordinate_frame == "foil_image":
            mapped_poly = _map_and_validate_polygon(
                item.polygon,
                h_fwd=h_foil,
                width=out_w,
                height=out_h,
                label=f"instance {item.instance_id!r}",
            )
        else:  # foil_rectified
            if item.applied_foil_corners_digest != current_corners_digest:
                raise ReviewerWorkflowError(
                    f"instance {item.instance_id!r} uses coordinate_frame='foil_rectified' "
                    "with missing or stale applied_foil_corners_digest"
                )
            mapped_poly = _map_and_validate_polygon(
                item.polygon,
                h_fwd=None,
                width=out_w,
                height=out_h,
                label=f"instance {item.instance_id!r}",
            )

        patch: dict[str, Any] = {
            "polygon": mapped_poly,
            "raw_box_2d": None,
            "observation_state": item.observation_state,
            "review_state": item.review_state,
            "approved_value_ref": item.approved_value_ref,
            "semantic_group": item.semantic_group,
        }
        if item.observation_state in (ObservationState.UNREADABLE, ObservationState.ABSENT):
            patch["raw"] = None
        else:
            patch["raw"] = item.raw
        if item.issue is not None:
            patch["issue"] = item.issue
        edits[item.instance_id] = patch

    reviewer_clean = bundle.reviewer.strip()
    review_notes = bundle.review_notes.strip() or None

    # Validate instance edits inside rectified frame while deriving child directly from source_extract.revision
    rect_frame_rev = source_extract.revision.model_copy(
        update={
            "width": float(out_w),
            "height": float(out_h),
            "unit": "px",
            "scale_evidence": "uncalibrated_rectified_pixels",
            "evidence_level": EvidenceLevel.PHOTO_AUDIT,
        }
    )
    try:
        if edits:
            _tmp_rev, confirmed_instances = apply_reviewer_instance_edits(
                rect_frame_rev,
                source_extract.instances,
                edits,
                reviewer=reviewer_clean,
                notes=review_notes,
            )
        else:
            confirmed_instances = [inst.model_copy(deep=True) for inst in source_extract.instances]
    except (CoordinateMappingError, ValueError) as exc:
        raise ReviewerWorkflowError(f"Failed to apply reviewer instance edits: {exc}") from exc

    child_revision = source_extract.revision.derive(
        width=float(out_w),
        height=float(out_h),
        forward_transform=h_foil,
        inverse_transform=h_foil_inv,
        unit="px",
        scale_evidence="uncalibrated_rectified_pixels",
        evidence_level=EvidenceLevel.PHOTO_AUDIT,
        reviewer=reviewer_clean,
        notes=review_notes,
    )

    # 3A: D4-transform pocket centers into foil_rectified [0, W_r] x [0, H_r]
    transformed_centers: list[tuple[float, float]] = []
    for p in bundle.pocket_proposals.items:
        u_t, v_t = apply_dihedral_transform_point(p.u_norm, p.v_norm, selected_transform)
        transformed_centers.append((u_t * float(out_w), v_t * float(out_h)))

    cell_sec = bundle.cell_partition_proposal
    if cell_sec.unit != "px":
        raise ReviewerWorkflowError(
            f"cell_partition_proposal.unit must be 'px' at PHOTO_AUDIT, got {cell_sec.unit!r}"
        )
    rect_outline = Polygon2D(
        points=[
            Point2D(x=0.0, y=0.0),
            Point2D(x=float(out_w), y=0.0),
            Point2D(x=float(out_w), y=float(out_h)),
            Point2D(x=0.0, y=float(out_h)),
        ]
    )

    if cell_sec.partition_mode == "voronoi_from_front_pockets":
        outline_poly = rect_outline
        try:
            cells, seams = build_clipped_voronoi_partition(transformed_centers, outline_poly)
        except CoordinateMappingError as exc:
            raise ReviewerWorkflowError(f"Failed to build Voronoi partition: {exc}") from exc
    else:  # custom_foil_rectified
        if cell_sec.applied_transform != selected_transform:
            raise ReviewerWorkflowError(
                f"Stale custom partition applied_transform={cell_sec.applied_transform!r}; "
                f"expected selected_transform={selected_transform!r}"
            )
        if cell_sec.applied_foil_corners_digest != current_corners_digest:
            raise ReviewerWorkflowError(
                "Stale custom partition applied_foil_corners_digest does not match "
                "current foil corners digest"
            )
        if cell_sec.outline_polygon is None:
            raise ReviewerWorkflowError(
                "custom_foil_rectified partition requires an explicit outline_polygon"
            )
        outline_poly = cell_sec.outline_polygon
        cells = list(cell_sec.cells)
        seams = list(cell_sec.seam_polylines)

    # Stage 5: When pocket contour polygons are supplied, project full cavity polygons into
    # foil_rectified space, validate registration, and enforce cavity-aware cut checks.
    cavity_polygons: list[Polygon2D] | None = None
    if any(len(p.contour_points_norm) >= 3 for p in bundle.pocket_proposals.items):
        pocket_models = [
            PocketProposal.model_validate(p.model_dump()) for p in bundle.pocket_proposals.items
        ]
        raw_fsize = bundle.pocket_proposals.front_rectified_size_px
        front_size = (
            (float(raw_fsize[0]), float(raw_fsize[1]))
            if (len(raw_fsize) == 2 and raw_fsize[0] > 0 and raw_fsize[1] > 0)
            else (float(out_w), float(out_h))
        )
        try:
            projected_pockets, reg_val = project_pockets_to_foil(
                pocket_models,
                front_size,
                foil_sec.corners_tl_tr_br_bl_px,
                selected_transform,
            )
        except CoordinateMappingError as exc:
            raise ReviewerWorkflowError(f"Cavity polygon registration failed: {exc}") from exc
        if not reg_val.valid:
            raise ReviewerWorkflowError(
                "Front-to-foil cavity registration validation failed: " + "; ".join(reg_val.errors)
            )
        cavity_polygons = [
            Polygon2D.model_validate(item["polygon_foil_rectified"]) for item in projected_pockets
        ]
        cells = attach_cavity_keep_outs(cells, cavity_polygons)

    # Section 6: Partition topology validation BEFORE StripGeometry construction
    topo_val = validate_partition_topology(
        cells,
        seams,
        outline_poly,
        revision=child_revision,
        pocket_centers_xy=transformed_centers,
        cavity_polygons=cavity_polygons,
    )
    if not topo_val.valid:
        raise ReviewerWorkflowError(
            "Partition topology validation failed: " + "; ".join(topo_val.errors)
        )

    neighbors = [(s.cell_a, s.cell_b) for s in seams]
    try:
        geometry = build_reviewer_strip_geometry(
            child_revision,
            cells,
            geometry_id=cell_sec.geometry_id,
            neighbor_pairs=neighbors,
            seam_polylines=seams,
            oriented_outline=outline_poly,
            path_policy=cell_sec.path_policy,
            default_loss_band=0.0,
        )
    except CoordinateMappingError as exc:
        raise ReviewerWorkflowError(f"Invalid StripGeometry: {exc}") from exc

    # 3C: Full vision + engine validation gate
    val_req = ValidateRequest(
        revision=child_revision,
        geometry=geometry,
        instances=confirmed_instances,
        process_profile=None,
    )
    vis_val = validate_vision_revision(val_req)
    eng_val = validate_design(val_req)

    gate_errors: list[str] = []
    if not vis_val.valid or vis_val.blockers or vis_val.transform_errors:
        gate_errors.extend(vis_val.transform_errors)
        gate_errors.extend(vis_val.blockers)
        if not gate_errors:
            gate_errors.append("vision validation returned valid=False")
    if not eng_val.valid or eng_val.blockers or eng_val.geometry_errors:
        gate_errors.extend(eng_val.geometry_errors)
        gate_errors.extend(eng_val.blockers)
        if not eng_val.geometry_errors and not eng_val.blockers:
            gate_errors.append("engine validation returned valid=False")
    if "audit" not in eng_val.permitted_operations:
        gate_errors.append("Operation 'audit' is not permitted by engine validation")

    if gate_errors:
        raise ReviewerWorkflowError(
            "Validation gate blocked audit/replay: " + "; ".join(dict.fromkeys(gate_errors))
        )

    return ConfirmedDesignHandoff(
        strip_id=bundle.strip_id,
        child_revision=child_revision,
        geometry=geometry,
        instances=confirmed_instances,
        vision_validation=vis_val,
        engine_validation=eng_val,
        foil_corners_digest=current_corners_digest,
        selected_transform=selected_transform,
    )


def run_confirmed_offline_audit(
    handoff: ConfirmedDesignHandoff,
    *,
    plan: AuditPlan | None = None,
    replay_trace: ReplayTraceSpec | None = None,
) -> ConfirmedAuditResult:
    """Execute deterministic offline ``PHOTO_AUDIT`` (and optional replay) on a validated handoff."""
    vis_val = handoff.vision_validation
    eng_val = handoff.engine_validation
    if not vis_val.valid or vis_val.blockers or vis_val.transform_errors:
        raise ReviewerWorkflowError(
            "Refusing to run audit: vision validation failed: "
            + "; ".join(vis_val.transform_errors + vis_val.blockers)
        )
    if not eng_val.valid or eng_val.blockers or eng_val.geometry_errors:
        raise ReviewerWorkflowError(
            "Refusing to run audit: engine validation failed: "
            + "; ".join(eng_val.geometry_errors + eng_val.blockers)
        )
    if "audit" not in eng_val.permitted_operations:
        raise ReviewerWorkflowError("Refusing to run audit: 'audit' is not in permitted_operations")
    if replay_trace is not None and "replay" not in eng_val.permitted_operations:
        raise ReviewerWorkflowError(
            "Refusing to run replay: 'replay' is not in permitted_operations"
        )

    resolved_plan = (
        plan if plan is not None else AuditPlan(plan_id=f"plan-confirmed-{handoff.strip_id}")
    )
    if handoff.child_revision.evidence_level == EvidenceLevel.PHOTO_AUDIT:
        _check_zero_photo_audit_tolerances(resolved_plan)

    audit_resp = run_audit(
        AuditRequest(
            revision=handoff.child_revision,
            geometry=handoff.geometry,
            instances=handoff.instances,
            process_profile=None,
            plan=resolved_plan,
        )
    )

    replay_resp: ReplayResponse | None = None
    if replay_trace is not None:
        replay_resp = run_replay(
            ReplayRequest(
                revision=handoff.child_revision,
                geometry=handoff.geometry,
                instances=handoff.instances,
                plan=resolved_plan,
                traces=[replay_trace],
            )
        )

    return ConfirmedAuditResult(
        handoff=handoff,
        audit_response=audit_resp,
        replay_response=replay_resp,
    )
