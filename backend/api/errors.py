"""Centralized exception mapping and request size constants for the StripLint API."""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException

from backend.engine import (
    MasterContradictionError,
    TopologyValidationError,
    VerificationDiscrepancyError,
)
from backend.vision import (
    AuthorizationDeniedError,
    CloudExtractionDisabledError,
    CoordinateMappingError,
    ImageSecurityError,
    InvalidImageError,
    ModelOperationalError,
    ModelValidationError,
    RectificationError,
    ReviewerWorkflowError,
    VisionError,
    VisualTestError,
)
from backend.vision.client import sanitize_error_message

MAX_IMAGE_UPLOAD_BYTES = 10_485_760  # 10 MiB
MAX_EXTRACT_BASE64_CHARS = 14_500_000
MAX_JSON_PAYLOAD_BYTES = 2_000_000

_ENGINE_BAD_REQUEST_ERRORS = (
    MasterContradictionError,
    TopologyValidationError,
    ValueError,
)

_VISION_DEFAULT_STATUS: tuple[tuple[type[VisionError], int], ...] = (
    (InvalidImageError, 400),
    (AuthorizationDeniedError, 403),
    (ImageSecurityError, 415),
    (RectificationError, 422),
    (CoordinateMappingError, 422),
    (ModelValidationError, 422),
    (VisualTestError, 422),
    (ReviewerWorkflowError, 422),
    (CloudExtractionDisabledError, 503),
    (ModelOperationalError, 503),
)


def _valid_http_status(value: Any, fallback: int) -> int:
    if isinstance(value, int) and 400 <= value <= 599:
        return value
    return fallback


def map_vision_error(exc: VisionError) -> HTTPException:
    """Convert any ``VisionError`` into a sanitized ``HTTPException`` without stack traces."""
    fallback = 500
    for exc_type, status in _VISION_DEFAULT_STATUS:
        if isinstance(exc, exc_type):
            fallback = status
            break
    status_code = _valid_http_status(getattr(exc, "http_status_hint", None), fallback)
    safe_message = sanitize_error_message(str(exc))
    return HTTPException(status_code=status_code, detail=safe_message)


def map_engine_error(exc: Exception, *, default_status: int = 400) -> HTTPException:
    """Convert deterministic engine errors into clean ``HTTPException`` responses."""
    if isinstance(exc, VerificationDiscrepancyError):
        return HTTPException(
            status_code=422,
            detail=(
                "Independent verification rejected the candidate solution. "
                "No unverified result was returned."
            ),
        )
    if isinstance(exc, _ENGINE_BAD_REQUEST_ERRORS):
        return HTTPException(
            status_code=_valid_http_status(default_status, 400),
            detail=sanitize_error_message(str(exc)),
        )
    return HTTPException(status_code=500, detail="Unexpected deterministic engine failure.")


def friendly_error(
    summary: str,
    items: list[dict[str, str]] | None = None,
    technical_details: str = "",
) -> dict[str, Any]:
    """Structured error payload matching the local workbench UI contract."""
    return {
        "summary": summary,
        "items": items or [],
        "technical_details": sanitize_error_message(technical_details) if technical_details else "",
    }
