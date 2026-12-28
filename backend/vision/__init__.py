"""StripLint AI perception, computer vision, and synthetic evaluation package.

Frozen CP0 public contracts live in ``shared/schemas/``. This package exposes
internal vision primitives, the async ``extract`` facade, and the CP4
engine-backed blind ``visual_test`` orchestrator.
"""

from backend.vision.blind_eval import (
    VisualTestService,
    preflight_visual_test,
    run_paired_visual_test,
    visual_test,
)
from backend.vision.config import VisionConfig, load_local_env
from backend.vision.engine_adapter import ResolvedFragmentSpec, resolve_events_for_visual_test
from backend.vision.errors import (
    AuthorizationDeniedError,
    CloudExtractionDisabledError,
    CoordinateMappingError,
    ImageSecurityError,
    InvalidImageError,
    ModelOperationalError,
    ModelValidationError,
    RectificationError,
    VisionError,
    VisualTestError,
)
from backend.vision.evaluation import evaluate_dual_localization, evaluate_real_photo_predictions
from backend.vision.geometry import apply_reviewer_instance_edits, build_reviewer_strip_geometry
from backend.vision.service import VisionService, extract, render_detection_overlay
from backend.vision.synthetic import render_retained_geometry_fragment
from backend.vision.types import (
    AggregateEvalReport,
    DetailedVisualTrialMetrics,
    DualLocalizationReport,
    EngineVisualContext,
    MatchedDetection,
    ModelCallResult,
    PairedVisualArm,
    PairedVisualTestResult,
    PreflightVisualPlan,
    RawDetectedInstance,
    RawExtractionPayload,
    RealPhotoEvalReport,
    RealPhotoRefOccurrence,
    RectificationResult,
    RouterOutcome,
    SampleEvalMetrics,
    SanitizedImage,
    SemanticValidationResult,
    SyntheticOccurrenceGT,
    SyntheticRenderResult,
    SyntheticStripManifest,
    TokenUsage,
    TruncationCause,
    ViewTransformSpec,
    VisionValidationReport,
    VisualTestLimits,
)
from backend.vision.validation import classify_occurrence_truncation

__all__ = [
    "AggregateEvalReport",
    "AuthorizationDeniedError",
    "CloudExtractionDisabledError",
    "CoordinateMappingError",
    "DetailedVisualTrialMetrics",
    "DualLocalizationReport",
    "EngineVisualContext",
    "ImageSecurityError",
    "InvalidImageError",
    "MatchedDetection",
    "ModelCallResult",
    "ModelOperationalError",
    "ModelValidationError",
    "PairedVisualArm",
    "PairedVisualTestResult",
    "PreflightVisualPlan",
    "RawDetectedInstance",
    "RawExtractionPayload",
    "RealPhotoEvalReport",
    "RealPhotoRefOccurrence",
    "RectificationError",
    "RectificationResult",
    "ResolvedFragmentSpec",
    "RouterOutcome",
    "SampleEvalMetrics",
    "SanitizedImage",
    "SemanticValidationResult",
    "SyntheticOccurrenceGT",
    "SyntheticRenderResult",
    "SyntheticStripManifest",
    "TokenUsage",
    "TruncationCause",
    "ViewTransformSpec",
    "VisionConfig",
    "VisionError",
    "VisionService",
    "VisionValidationReport",
    "VisualTestError",
    "VisualTestLimits",
    "VisualTestService",
    "apply_reviewer_instance_edits",
    "build_reviewer_strip_geometry",
    "classify_occurrence_truncation",
    "evaluate_dual_localization",
    "evaluate_real_photo_predictions",
    "extract",
    "load_local_env",
    "preflight_visual_test",
    "render_detection_overlay",
    "render_retained_geometry_fragment",
    "resolve_events_for_visual_test",
    "run_paired_visual_test",
    "visual_test",
]
