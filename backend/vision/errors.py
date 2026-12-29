"""Typed exception hierarchy for StripLint's AI perception and computer vision subsystem."""

from __future__ import annotations

from typing import Literal

OperationalErrorKind = Literal[
    "missing_credentials",
    "timeout",
    "cancelled",
    "rate_limit",
    "quota_exhausted",
    "permission_denied",
    "unsupported_model",
    "network_error",
    "refusal",
    "empty_response",
    "truncated_response",
    "api_error",
]


class VisionError(Exception):
    """Base class for all typed errors emitted by ``backend.vision``."""

    code: str = "vision_error"
    http_status_hint: int = 500

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        http_status_hint: int | None = None,
    ) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        if http_status_hint is not None:
            self.http_status_hint = http_status_hint


class InvalidImageError(VisionError):
    """Raised when input image payload is missing, malformed, truncated, or undecodable."""

    code = "invalid_image"
    http_status_hint = 400


class ImageSecurityError(VisionError):
    """Raised when an upload violates format, size, pixel-memory, frame, or URL rules."""

    code = "image_security_violation"
    http_status_hint = 415


class AuthorizationDeniedError(VisionError):
    """Raised when cloud extraction is attempted without explicit source authorization."""

    code = "authorization_denied"
    http_status_hint = 403


class CloudExtractionDisabledError(VisionError):
    """Raised when cloud extraction is explicitly disabled by configuration."""

    code = "cloud_extraction_disabled"
    http_status_hint = 503


class RectificationError(VisionError):
    """Raised when four-point rectification, invertibility, or mirror checks fail."""

    code = "rectification_failed"
    http_status_hint = 422


class CoordinateMappingError(VisionError):
    """Raised when normalized boxes, view transforms, or polygons cannot be mapped safely."""

    code = "coordinate_mapping_failed"
    http_status_hint = 422


class ModelOperationalError(VisionError):
    """Raised on transport, auth, quota, timeout, refusal, or API-level failures."""

    code = "model_operational_error"
    http_status_hint = 503

    def __init__(
        self,
        message: str,
        *,
        kind: OperationalErrorKind = "api_error",
        http_status_hint: int | None = None,
        retryable: bool = False,
    ) -> None:
        default_status = {
            "missing_credentials": 503,
            "permission_denied": 503,
            "quota_exhausted": 429,
            "rate_limit": 429,
            "timeout": 504,
            "cancelled": 499,
            "unsupported_model": 502,
            "network_error": 503,
            "refusal": 422,
            "empty_response": 502,
            "truncated_response": 502,
            "api_error": 502,
        }[kind]
        super().__init__(
            message,
            code=f"model_{kind}",
            http_status_hint=http_status_hint or default_status,
        )
        self.kind: OperationalErrorKind = kind
        self.retryable = retryable


class ModelValidationError(VisionError):
    """Raised when structured model output fails deterministic schema or semantic checks."""

    code = "model_validation_error"
    http_status_hint = 422


class VisualTestError(VisionError):
    """Raised when blind visual test inputs, engine resolution, or limits fail validation."""

    code = "visual_test_error"
    http_status_hint = 422


class ReviewerWorkflowError(VisionError):
    """Raised when human reviewer confirmation, homography, partition, or gating fails."""

    code = "reviewer_workflow_error"
    http_status_hint = 422
