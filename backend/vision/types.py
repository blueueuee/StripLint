"""Internal frozen Pydantic DTOs for StripLint's vision subsystem.

These models represent untrusted model outputs, transformation bookkeeping,
synthetic ground-truth manifests, and evaluation metrics. Shared integration
contracts remain strictly in ``shared/schemas/`` and are never redefined here.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from shared.schemas.api import VisualTestRequest, VisualTestResponse
from shared.schemas.enums import (
    ComponentRole,
    ComponentStatus,
    FieldType,
    VisualRecognitionOutcome,
)
from shared.schemas.geometry import Box2D, Polygon2D, Transform2D
from shared.schemas.models import Instance, JointScenario, ProcessProfile

ImageMimeType = Literal["image/jpeg", "image/png"]
PassKind = Literal["first_pass", "neon_retry", "targeted_crop"]
SyntheticCondition = Literal[
    "clean",
    "glare",
    "blur",
    "rotation",
    "perspective",
    "combined",
    "partial_occlusion",
]


# ---------------------------------------------------------------------------
# CP2B — Secure Image Ingestion
# ---------------------------------------------------------------------------
class SanitizedImage(BaseModel):
    """Decoded, EXIF-normalized, metadata-stripped single-frame image."""

    model_config = ConfigDict(frozen=True)

    image_bytes: bytes = Field(repr=False)
    mime_type: ImageMimeType
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    original_width: int = Field(gt=0)
    original_height: int = Field(gt=0)
    artifact_digest: str = Field(min_length=64, max_length=64)
    exif_orientation_applied: bool = False
    metadata_stripped: bool = True


# ---------------------------------------------------------------------------
# CP2C — Rectification & View Coordinate Mapping
# ---------------------------------------------------------------------------
class ViewTransformSpec(BaseModel):
    """Explicit reversible mapping from a model input view back to rectified foil coords.

    Named coordinate chain:
        original -> oriented -> rectified_foil -> model_view -> optional_calibrated_physical

    Forward (rectified -> model_view):
        1. If ``view_is_rectified`` is False, map through inverse of
           ``view_to_rectified_homography``.
        2. Subtract ``(crop_x, crop_y)``.
        3. Scale by ``(scale_x, scale_y)``.
        4. Add ``(pad_left, pad_top)``.

    Inverse (model_view pixel -> rectified_foil pixel):
        1. Subtract ``(pad_left, pad_top)``; reject if outside unpadded content bounds.
        2. Divide by ``(scale_x, scale_y)``.
        3. Add ``(crop_x, crop_y)``.
        4. If ``view_is_rectified`` is False and ``view_to_rectified_homography`` is set,
           apply ``view_to_rectified_homography`` once. Never apply twice.
    """

    model_config = ConfigDict(frozen=True)

    view_id: str = Field(min_length=1)
    view_width: int = Field(gt=0)
    view_height: int = Field(gt=0)
    rectified_width: int = Field(gt=0)
    rectified_height: int = Field(gt=0)
    crop_x: float = Field(default=0.0, ge=0.0)
    crop_y: float = Field(default=0.0, ge=0.0)
    pad_left: float = Field(default=0.0, ge=0.0)
    pad_top: float = Field(default=0.0, ge=0.0)
    pad_right: float = Field(default=0.0, ge=0.0)
    pad_bottom: float = Field(default=0.0, ge=0.0)
    scale_x: float = Field(default=1.0, gt=0.0)
    scale_y: float = Field(default=1.0, gt=0.0)
    view_is_rectified: bool = True
    view_to_rectified_homography: Transform2D | None = None
    allow_out_of_bounds_tolerance_px: float = Field(default=1.0, ge=0.0)


class RectificationResult(BaseModel):
    """Output of four-point planar rectification with explicit calibration honesty."""

    model_config = ConfigDict(frozen=True)

    rectified_image_bytes: bytes = Field(repr=False)
    mime_type: ImageMimeType
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    forward_transform: Transform2D
    inverse_transform: Transform2D
    unit: Literal["px", "mm"] = "px"
    scale_calibrated: bool = False
    scale_evidence: str = "uncalibrated_rectified_pixels"
    physical_width_mm: float | None = Field(default=None, gt=0.0)
    physical_height_mm: float | None = Field(default=None, gt=0.0)
    landmark_residuals_px: list[float] = Field(default_factory=list)
    max_residual_px: float | None = Field(default=None, ge=0.0)
    mirror_verified: bool = False
    mirror_ambiguous: bool = True
    issues: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# CP2D — Untrusted Model-Facing Extraction DTOs & Routing Outcomes
# ---------------------------------------------------------------------------
class RawDetectedInstance(BaseModel):
    """Untrusted raw detection returned by Gemini before server-side validation.

    Intentionally uses plain ``str``/``float`` types so malformed model output is
    caught cleanly by our deterministic validator instead of crashing parsing.
    """

    model_config = ConfigDict(extra="ignore")

    type: str
    raw: str | None = None
    observation_state: str = "visible"
    box_2d: list[float]
    view_id: str = "foil-1"
    issue: str | None = None
    semantic_group_hint: str | None = None
    cell_hint: str | None = None


class RawExtractionPayload(BaseModel):
    """Top-level structured JSON response requested from Gemini."""

    model_config = ConfigDict(extra="ignore")

    instances: list[RawDetectedInstance] = Field(default_factory=list)
    repeat_counts: dict[str, int] = Field(default_factory=dict)
    issues: list[str] = Field(default_factory=list)


class TokenUsage(BaseModel):
    """Token consumption reported by the Gemini API (zeros when unavailable)."""

    model_config = ConfigDict(frozen=True)

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    thought_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class ModelCallResult(BaseModel):
    """Single bounded Gemini API invocation trace with safe diagnostics."""

    model_config = ConfigDict(frozen=True)

    model_id: str = Field(min_length=1)
    view_id: str = Field(min_length=1)
    pass_kind: PassKind
    raw_text: str | None = None
    parsed_payload: RawExtractionPayload | None = None
    latency_s: float = Field(default=0.0, ge=0.0)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    status: str = "completed"
    error_kind: str | None = None
    error_message: str | None = None


class RouterOutcome(BaseModel):
    """Final output of the two-tier extraction router (Helium -> validate -> Neon -> manual)."""

    model_config = ConfigDict(frozen=True)

    instances: list[Instance] = Field(default_factory=list)
    model_used: str
    fallback_triggered: bool = False
    targeted_crop_used: bool = False
    unresolved_issues: list[str] = Field(default_factory=list)
    manual_review_required: bool = False
    calls: list[ModelCallResult] = Field(default_factory=list)
    crop_refs: dict[str, bytes] = Field(default_factory=dict, repr=False)


# ---------------------------------------------------------------------------
# CP2A — Synthetic Blister-Strip Ground Truth (Physically Separate from Pixels)
# ---------------------------------------------------------------------------
class SyntheticOccurrenceGT(BaseModel):
    """Ground-truth annotation for one physically rendered text occurrence."""

    model_config = ConfigDict(frozen=True)

    instance_id: str = Field(min_length=1)
    type: str = Field(min_length=1)
    expected_raw: str
    cell_hint: str | None = None
    semantic_group: str | None = None
    layer: str
    clean_polygon_px: Polygon2D
    rendered_polygon_px: Polygon2D
    rendered_box_2d: Box2D
    source_polygon_mm: Polygon2D
    # CP2 Correction A — exact ink/glyph envelope separate from intended printable slot
    clean_glyph_polygon_px: Polygon2D | None = None
    rendered_glyph_polygon_px: Polygon2D | None = None
    rendered_glyph_box_2d: Box2D | None = None
    visible_glyph_polygon_px: Polygon2D | None = None
    glyph_occlusion_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    occluded: bool = False
    occlusion_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    stress_affected: bool = False
    fit_mismatch: str | None = None


class SyntheticStripManifest(BaseModel):
    """Separate ground-truth manifest never embedded in rendered image bytes."""

    model_config = ConfigDict(frozen=True)

    design_label: str = Field(min_length=1)
    source_revision_id: str = Field(min_length=1)
    source_geometry_id: str = Field(min_length=1)
    condition: SyntheticCondition
    seed: int
    dpi: int = Field(gt=0)
    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)
    clean_width_px: int = Field(gt=0)
    clean_height_px: int = Field(gt=0)
    physical_width_mm: float = Field(gt=0.0)
    physical_height_mm: float = Field(gt=0.0)
    forward_transform_clean_to_rendered: Transform2D = Field(default_factory=Transform2D.identity)
    inverse_transform_rendered_to_clean: Transform2D = Field(default_factory=Transform2D.identity)
    stress_params: dict[str, float | int | str | bool] = Field(default_factory=dict)
    affected_regions_px: list[Polygon2D] = Field(default_factory=list)
    fit_mismatches: list[str] = Field(default_factory=list)
    occurrences: list[SyntheticOccurrenceGT] = Field(default_factory=list)
    image_digest: str | None = Field(default=None, min_length=64, max_length=64)


class SyntheticRenderResult(BaseModel):
    """Rendered image bytes paired with a physically separated ground-truth manifest."""

    model_config = ConfigDict(frozen=True)

    image_bytes: bytes = Field(repr=False)
    mime_type: ImageMimeType = "image/png"
    manifest: SyntheticStripManifest


# ---------------------------------------------------------------------------
# CP2E — Deterministic Semantic Validation
# ---------------------------------------------------------------------------
TruncationCause = Literal[
    "complete",
    "manufacturing_edge_truncated",
    "dispensing_cut_truncated",
    "glare_wrinkle_embossed",
    "handwriting_obscured",
    "photo_frame_clipped",
    "low_resolution",
    "absent",
    "unknown",
]


class SemanticValidationResult(BaseModel):
    """Result of validating untrusted model output into draft shared ``Instance`` records."""

    model_config = ConfigDict(frozen=True)

    valid: bool
    needs_fallback: bool = False
    instances: list[Instance] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    dropped_count: int = Field(default=0, ge=0)
    duplicate_pairs: list[tuple[int, int]] = Field(default_factory=list)
    uncertain_instance_ids: list[str] = Field(default_factory=list)
    contradictory_fields: list[str] = Field(default_factory=list)
    prompt_injection_detected: bool = False
    name_alias_warnings: list[str] = Field(default_factory=list)
    truncation_classifications: dict[str, TruncationCause] = Field(default_factory=dict)


class VisionValidationReport(BaseModel):
    """Vision-side checks for future ``POST /validate`` (no engine topology duplication)."""

    model_config = ConfigDict(frozen=True)

    valid: bool
    blockers: list[str] = Field(default_factory=list)
    transform_errors: list[str] = Field(default_factory=list)
    scale_calibrated: bool = False
    contradictory_fields: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    review_notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# CP2G — Evaluation & Benchmarking Metrics
# ---------------------------------------------------------------------------
class MatchedDetection(BaseModel):
    """One-to-one matched ground-truth and predicted occurrence pair."""

    model_config = ConfigDict(frozen=True)

    gt_instance_id: str
    pred_instance_id: str
    field_type: str
    iou: float = Field(ge=0.0, le=1.0)
    exact_text_match: bool
    gt_unreadable: bool = False
    pred_abstained: bool = False


class SampleEvalMetrics(BaseModel):
    """Evaluation metrics for one synthetic sample (labeled mocked/synthetic/live)."""

    model_config = ConfigDict(frozen=True)

    sample_id: str
    design_label: str
    condition: str
    mode_label: str
    split: Literal["dev", "held_out"] = "held_out"
    model_used: str
    fallback_triggered: bool = False
    manual_review_required: bool = False
    latency_s: float = Field(default=0.0, ge=0.0)
    api_calls: int = Field(default=0, ge=0)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    gt_count: int = Field(ge=0)
    pred_count: int = Field(ge=0)
    matched_count: int = Field(ge=0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    exact_transcription_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    per_field_accuracy: dict[str, float | None] = Field(default_factory=dict)
    mean_iou: float | None = Field(default=None, ge=0.0, le=1.0)
    repeated_occurrence_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    unsupported_assertion_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    abstention_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    localization_target: Literal["slot", "glyph", "visible_glyph"] = "slot"
    end_to_end_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    per_field_recall: dict[str, float | None] = Field(default_factory=dict)
    duplicate_prediction_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    unmatched_pred_count: int = Field(default=0, ge=0)
    missed_gt_count: int = Field(default=0, ge=0)
    readable_gt_count: int = Field(default=0, ge=0)
    unreadable_gt_count: int = Field(default=0, ge=0)
    abstained_pred_count: int = Field(default=0, ge=0)
    image_digest: str | None = None
    matches: list[MatchedDetection] = Field(default_factory=list)


class AggregateEvalReport(BaseModel):
    """Aggregated evaluation report separating clean, stressed, and execution modes."""

    model_config = ConfigDict(frozen=True)

    run_label: str
    data_source: Literal["mocked_offline", "synthetic_live", "authorized_photo_live"]
    iou_threshold: float = Field(default=0.5, gt=0.0, le=1.0)
    sample_count: int = Field(ge=0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    exact_transcription_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_iou: float | None = Field(default=None, ge=0.0, le=1.0)
    repeated_occurrence_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    unsupported_assertion_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    abstention_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    manual_review_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    neon_fallback_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    total_api_calls: int = Field(default=0, ge=0)
    total_latency_s: float = Field(default=0.0, ge=0.0)
    total_usage: TokenUsage = Field(default_factory=TokenUsage)
    clean_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    stressed_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    samples: list[SampleEvalMetrics] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class DualLocalizationReport(BaseModel):
    """Side-by-side slot-based vs glyph-based evaluation report plus threshold sensitivity."""

    model_config = ConfigDict(frozen=True)

    primary_iou_threshold: float = Field(default=0.5, gt=0.0, le=1.0)
    slot_report: AggregateEvalReport
    glyph_report: AggregateEvalReport
    sensitivity_by_threshold: dict[str, dict[str, float | None]] = Field(default_factory=dict)


class RealPhotoRefOccurrence(BaseModel):
    """Real-photo reference occurrence supporting nullable/unconfirmed/approximate entries."""

    model_config = ConfigDict(frozen=True)

    occurrence_id: str = Field(min_length=1)
    field_type: str = Field(min_length=1)
    expected_raw: str | None = None
    is_required: bool = True
    visibility: Literal["clear", "partial", "degraded", "unreadable", "absent"] = "clear"
    status: Literal["human_verified", "ai_candidate_unconfirmed"] = "ai_candidate_unconfirmed"
    human_confirmation_needed: bool = True
    polygon_px: Polygon2D | None = None
    approximate_only: bool = True
    interference: str | None = None


class RealPhotoEvalReport(BaseModel):
    """Honest real-photo evaluation keeping strict vs normalized and unverified vs verified apart."""

    model_config = ConfigDict(frozen=True)

    sample_id: str
    reference_status: Literal["human_verified", "ai_candidate_unconfirmed", "mixed"]
    formal_metrics_allowed: bool
    required_gt_count: int = Field(ge=0)
    readable_gt_count: int = Field(ge=0)
    unreadable_or_partial_gt_count: int = Field(ge=0)
    pred_count: int = Field(ge=0)
    matched_count: int = Field(ge=0)
    missed_gt_count: int = Field(ge=0)
    false_positive_count: int = Field(ge=0)
    abstained_pred_count: int = Field(ge=0)
    incorrect_accepted_count: int = Field(ge=0)
    manual_review_required: bool = True
    precision: float | None = Field(default=None, ge=0.0, le=1.0)
    recall: float | None = Field(default=None, ge=0.0, le=1.0)
    f1: float | None = Field(default=None, ge=0.0, le=1.0)
    strict_exact_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    unicode_normalized_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_iou: float | None = Field(default=None, ge=0.0, le=1.0)
    localization_status: str = "unavailable_approximate_only"
    human_review_checklist: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# CP4 — Engine-Backed Blind Visual Fragment Evaluation
# ---------------------------------------------------------------------------
class EngineVisualContext(BaseModel):
    """Caller-supplied process/scenario parameters supplementing frozen ``VisualTestRequest``."""

    model_config = ConfigDict(frozen=True)

    process_profile: ProcessProfile | None = None
    scenario: JointScenario = Field(
        default_factory=lambda: JointScenario(scenario_id="nominal", is_nominal=True)
    )
    required_fields: list[FieldType] = Field(default_factory=lambda: list(FieldType), min_length=1)
    outer_trim_mm: float = Field(default=0.0, ge=0.0)
    position_uncertainty_mm: float = Field(default=0.0, ge=0.0)
    mandatory_prefixes: dict[FieldType, str] = Field(default_factory=dict)
    require_paired_name_strength: bool = False
    max_cells_enumerate: int = Field(default=15, ge=1)
    max_events_enumerate: int = Field(default=5000, ge=1)
    custom_selections: dict[str, list[str]] | None = None
    allow_nominal_illustrative: bool = True


class VisualTestLimits(BaseModel):
    """Preflight safety and resource caps preventing unbounded blind-test calls."""

    model_config = ConfigDict(frozen=True)

    max_events: int = Field(default=25, ge=1)
    max_fragments: int = Field(default=60, ge=1)
    max_trials: int = Field(default=120, ge=1)
    max_live_calls: int = Field(default=20, ge=0)
    max_dpi: int = Field(default=600, ge=72)
    max_width: int = Field(default=6000, ge=64)
    max_height: int = Field(default=6000, ge=64)
    max_pixels: int = Field(default=24_000_000, ge=4096)
    timeout_s: float = Field(default=45.0, gt=0.0, le=300.0)
    allowed_models: tuple[str, ...] = ("gemini-helium", "gemini-4-neon")


class PreflightVisualPlan(BaseModel):
    """Dry-run resource estimate produced before any fragment rendering or model calls."""

    model_config = ConfigDict(frozen=True)

    event_count: int = Field(ge=0)
    fragment_count: int = Field(ge=0)
    condition_count: int = Field(ge=0)
    trial_count: int = Field(ge=0)
    planned_model_calls: int = Field(ge=0)
    within_limits: bool
    exceeded_reasons: list[str] = Field(default_factory=list)


class BlindFieldObservation(BaseModel):
    """Untrusted model output for one visible packaging field in an isolated fragment."""

    model_config = ConfigDict(extra="ignore")

    type: str
    raw: str | None = None
    observation_state: str = "visible"
    box_2d: list[float]
    issue: str | None = None


class RawBlindRecognitionPayload(BaseModel):
    """Top-level structured JSON response from the isolated blind-recognition model."""

    model_config = ConfigDict(extra="ignore")

    observations: list[BlindFieldObservation] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)


MatrixBucket = Literal[
    "complete_exact_localized",
    "complete_wrong_or_abstained",
    "incomplete_correct_full_value",
    "incomplete_missing_or_partial",
    "geometry_unknown_excluded",
    "operational_error",
]


class DetailedVisualTrialMetrics(BaseModel):
    """Extended evaluator-side record keeping geometry, recognition, and errors separate."""

    model_config = ConfigDict(frozen=True)

    trial_id: str
    arm_label: str = "single"
    component_id: str
    event_id: str
    piece_role: ComponentRole
    condition: str
    geometry_status: ComponentStatus
    geometry_complete: bool | None
    recognition_outcome: VisualRecognitionOutcome
    strict_verbatim_match: bool
    normalized_match: bool
    localized_in_retained: bool
    unsupported_complete_assertion: bool
    operational_error_kind: str | None = None
    matrix_bucket: MatrixBucket
    model_calls_used: int = Field(default=0, ge=0)
    latency_s: float = Field(default=0.0, ge=0.0)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    human_legibility_measured: Literal[False] = False


class PairedVisualArm(BaseModel):
    """One arm of a paired original-vs-redesigned blind visual evaluation."""

    model_config = ConfigDict(frozen=True)

    arm_label: str = Field(min_length=1)
    request: VisualTestRequest
    context: EngineVisualContext | None = None


class PairedVisualTestResult(BaseModel):
    """Blinded paired evaluation results with private attribution separated from inference."""

    model_config = ConfigDict(frozen=True)

    arm_a_label: str
    arm_b_label: str
    arm_a_response: VisualTestResponse
    arm_b_response: VisualTestResponse
    detailed_trials: list[DetailedVisualTrialMetrics] = Field(default_factory=list)
    combined_matrix_counts: dict[str, int] = Field(default_factory=dict)
    total_model_calls: int = Field(default=0, ge=0)
    frozen_settings: dict[str, str | int | float | list[str]] = Field(default_factory=dict)
    randomized_trial_order: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
