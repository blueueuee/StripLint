"""StripLint AI perception, computer vision, and synthetic evaluation package.

Frozen CP0 public contracts live in ``shared/schemas/``. This package exposes
internal vision primitives and the async ``extract`` service entrypoint once
all CP2 modules are wired in ``backend.vision.service``.
"""

from backend.vision.config import VisionConfig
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
)
from backend.vision.service import VisionService, extract, render_detection_overlay
from backend.vision.types import (
    AggregateEvalReport,
    MatchedDetection,
    ModelCallResult,
    RawDetectedInstance,
    RawExtractionPayload,
    RectificationResult,
    RouterOutcome,
    SampleEvalMetrics,
    SanitizedImage,
    SemanticValidationResult,
    SyntheticOccurrenceGT,
    SyntheticRenderResult,
    SyntheticStripManifest,
    TokenUsage,
    ViewTransformSpec,
    VisionValidationReport,
)

__all__ = [
    "AggregateEvalReport",
    "AuthorizationDeniedError",
    "CloudExtractionDisabledError",
    "CoordinateMappingError",
    "ImageSecurityError",
    "InvalidImageError",
    "MatchedDetection",
    "ModelCallResult",
    "ModelOperationalError",
    "ModelValidationError",
    "RawDetectedInstance",
    "RawExtractionPayload",
    "RectificationError",
    "RectificationResult",
    "RouterOutcome",
    "SampleEvalMetrics",
    "SanitizedImage",
    "SemanticValidationResult",
    "SyntheticOccurrenceGT",
    "SyntheticRenderResult",
    "SyntheticStripManifest",
    "TokenUsage",
    "ViewTransformSpec",
    "VisionConfig",
    "VisionError",
    "VisionService",
    "VisionValidationReport",
    "extract",
    "render_detection_overlay",
]
