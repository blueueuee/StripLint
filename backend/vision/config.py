"""Runtime configuration for StripLint's vision subsystem (safe secret handling)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

MediaResolution = Literal["low", "medium", "high", "ultra_high"]
ThinkingLevel = Literal["minimal", "low", "medium", "high", "xhigh"]

DEFAULT_FIRST_PASS_MODEL = "gemini-helium"
DEFAULT_FALLBACK_MODEL = "gemini-4-neon"


def load_local_env(*, dotenv_path: Path | None = None) -> bool:
    """Explicitly load ``<repo_root>/.env`` (or ``dotenv_path``) without walking parents.

    Never overrides already-set process environment variables (``override=False``).
    Returns ``True`` when the target file exists and was loaded, ``False`` otherwise.
    """
    target = (
        Path(dotenv_path)
        if dotenv_path is not None
        else Path(__file__).resolve().parents[2] / ".env"
    )
    if not target.is_file():
        return False
    from dotenv import load_dotenv

    return bool(load_dotenv(dotenv_path=target, override=False))


def _parse_bool_env(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    # Fail closed on unrecognized non-empty values so typos never enable cloud access.
    return False


class VisionConfig(BaseModel):
    """Immutable configuration controlling upload caps, model IDs, and request budgets.

    API keys are wrapped in ``SecretStr`` so they are masked in ``repr()``, ``str()``,
    and Pydantic serialization by default.
    """

    model_config = ConfigDict(frozen=True)

    gemini_api_key: SecretStr | None = None
    first_pass_model: str = Field(default=DEFAULT_FIRST_PASS_MODEL, min_length=1)
    fallback_model: str = Field(default=DEFAULT_FALLBACK_MODEL, min_length=1)
    allow_cloud_extraction: bool = True

    # Secure upload & decode limits (coordinate with Kesav / FastAPI max_body_size)
    max_image_bytes: int = Field(default=10 * 1024 * 1024, ge=1024)
    max_width: int = Field(default=6000, ge=64)
    max_height: int = Field(default=6000, ge=64)
    max_pixels: int = Field(default=24_000_000, ge=4096)
    max_base64_chars: int = Field(default=16 * 1024 * 1024, ge=1024)

    # Inference budgets & safety caps (Technical Report pp. 6, 24)
    request_timeout_s: float = Field(default=45.0, gt=0.0, le=300.0)
    max_calls_per_view: int = Field(default=1, ge=1, le=1)
    max_corrective_retries: int = Field(default=1, ge=0, le=1)
    max_targeted_crop_passes: int = Field(default=1, ge=0, le=1)
    max_total_calls_per_extract: int = Field(default=3, ge=1, le=5)
    max_instances_per_response: int = Field(default=128, ge=1, le=512)
    max_raw_text_chars: int = Field(default=256, ge=16, le=2048)
    max_issue_chars: int = Field(default=512, ge=32, le=2048)
    media_resolution: MediaResolution = "high"
    first_pass_thinking_level: ThinkingLevel = "medium"
    fallback_thinking_level: ThinkingLevel = "high"
    duplicate_iou_threshold: float = Field(default=0.85, gt=0.0, le=1.0)
    landmark_max_residual_px: float = Field(default=5.0, gt=0.0)

    @field_validator("first_pass_model", "fallback_model")
    @classmethod
    def _strip_model_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Model ID must not be empty")
        return cleaned

    def has_api_key(self) -> bool:
        """Return True if a non-empty API key is configured, without revealing it."""
        return self.gemini_api_key is not None and bool(
            self.gemini_api_key.get_secret_value().strip()
        )

    def get_api_key_value(self) -> str | None:
        """Return the raw API key strictly for constructing the official SDK client."""
        if self.gemini_api_key is None:
            return None
        value = self.gemini_api_key.get_secret_value().strip()
        return value or None

    @classmethod
    def from_env(cls, *, load_dotenv_file: bool = False) -> VisionConfig:
        """Build configuration from process environment variables.

        Loads ``<repo_root>/.env`` via :func:`load_local_env` ONLY when
        ``load_dotenv_file=True`` or ``STRIPLINT_LOAD_DOTENV`` explicitly parses
        to ``True``. Ordinary module imports and unit tests read ``os.environ`` only.
        """
        if load_dotenv_file or _parse_bool_env(os.getenv("STRIPLINT_LOAD_DOTENV"), default=False):
            load_local_env()

        raw_key = os.getenv("GEMINI_API_KEY")
        secret_key = SecretStr(raw_key.strip()) if raw_key and raw_key.strip() else None
        first_pass = (os.getenv("STRIPLINT_FIRST_PASS_MODEL") or "").strip()
        fallback = (os.getenv("STRIPLINT_FALLBACK_MODEL") or "").strip()

        return cls(
            gemini_api_key=secret_key,
            first_pass_model=first_pass or DEFAULT_FIRST_PASS_MODEL,
            fallback_model=fallback or DEFAULT_FALLBACK_MODEL,
            allow_cloud_extraction=_parse_bool_env(
                os.getenv("STRIPLINT_ALLOW_CLOUD_EXTRACTION"), default=True
            ),
        )
