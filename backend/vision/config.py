"""Runtime configuration for StripLint's vision subsystem (safe secret handling)."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

MediaResolution = Literal["low", "medium", "high", "ultra_high"]
ThinkingLevel = Literal["minimal", "low", "medium", "high", "xhigh"]

DEFAULT_FIRST_PASS_MODEL = "gemini-helium"
DEFAULT_FALLBACK_MODEL = "gemini-4-neon"
_VALID_THINKING_LEVELS: frozenset[str] = frozenset({"minimal", "low", "medium", "high", "xhigh"})
_PLACEHOLDER_API_KEYS: frozenset[str] = frozenset(
    {
        "your_gemini_api_key_here",
        "your_api_key_here",
        "your-api-key-here",
        "changeme",
        "placeholder",
        "replace_me",
        "none",
        "null",
    }
)


def _is_usable_api_key(raw: str | None) -> bool:
    if not raw:
        return False
    cleaned = raw.strip()
    if not cleaned:
        return False
    return cleaned.lower() not in _PLACEHOLDER_API_KEYS


def load_local_env(*, dotenv_path: Path | None = None) -> bool:
    """Explicitly load ``<repo_root>/.env`` (or ``dotenv_path``) without walking parents.

    Never overrides already-set **non-empty** process environment variables, while
    filling in keys that are missing or set to empty/whitespace strings.
    Returns ``True`` when the target file exists and was loaded, ``False`` otherwise.
    """
    target = (
        Path(dotenv_path)
        if dotenv_path is not None
        else Path(__file__).resolve().parents[2] / ".env"
    )
    if not target.is_file():
        return False
    from dotenv import dotenv_values

    parsed = dotenv_values(dotenv_path=target)
    loaded_any = False
    for key, value in parsed.items():
        if value is None:
            continue
        existing = os.environ.get(key)
        if existing is None or not existing.strip():
            os.environ[key] = value
            loaded_any = True
    return loaded_any or bool(parsed)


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


def _parse_optional_float_env(raw: str | None, env_name: str) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        parsed = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {env_name} must be a valid number") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"Environment variable {env_name} must be finite")
    return parsed


def _parse_thinking_level_env(raw: str | None, default: ThinkingLevel) -> ThinkingLevel:
    if raw is None or not raw.strip():
        return default
    cleaned = raw.strip().lower()
    if cleaned not in _VALID_THINKING_LEVELS:
        raise ValueError(
            f"Unsupported thinking level {raw!r}; expected one of {sorted(_VALID_THINKING_LEVELS)}"
        )
    return cast(ThinkingLevel, cleaned)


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

    # Inference budgets, timeouts (seconds), & safety caps (Technical Report pp. 6, 24)
    request_timeout_s: float = Field(default=45.0, gt=0.0, le=300.0)
    first_pass_timeout_s: float | None = Field(default=None, gt=0.0, le=300.0)
    fallback_timeout_s: float | None = Field(default=None, gt=0.0, le=300.0)
    targeted_crop_timeout_s: float | None = Field(default=None, gt=0.0, le=300.0)
    total_extract_deadline_s: float = Field(default=150.0, gt=0.0, le=600.0)
    max_calls_per_view: int = Field(default=1, ge=1, le=1)
    max_corrective_retries: int = Field(default=1, ge=0, le=1)
    max_targeted_crop_passes: int = Field(default=1, ge=0, le=1)
    max_total_calls_per_extract: int = Field(default=3, ge=1, le=5)
    max_instances_per_response: int = Field(default=128, ge=1, le=512)
    max_raw_text_chars: int = Field(default=256, ge=16, le=2048)
    max_issue_chars: int = Field(default=512, ge=32, le=2048)
    media_resolution: MediaResolution = "high"
    first_pass_thinking_level: ThinkingLevel = "low"
    fallback_thinking_level: ThinkingLevel = "medium"
    duplicate_iou_threshold: float = Field(default=0.85, gt=0.0, le=1.0)
    landmark_max_residual_px: float = Field(default=5.0, gt=0.0)

    @field_validator("first_pass_model", "fallback_model")
    @classmethod
    def _strip_model_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Model ID must not be empty")
        return cleaned

    def effective_timeout_for_pass(self, pass_kind: str) -> float:
        """Return effective timeout in seconds for a specific router pass.

        Preserves backward compatibility with explicit ``request_timeout_s`` while
        giving default ``neon_retry`` calls a 90s budget and capping ``targeted_crop``
        to at most 35s by default.
        """
        if pass_kind == "first_pass":
            return (
                self.first_pass_timeout_s
                if self.first_pass_timeout_s is not None
                else self.request_timeout_s
            )
        if pass_kind == "neon_retry":
            if self.fallback_timeout_s is not None:
                return self.fallback_timeout_s
            return 90.0 if self.request_timeout_s == 45.0 else self.request_timeout_s
        if pass_kind == "targeted_crop":
            if self.targeted_crop_timeout_s is not None:
                return self.targeted_crop_timeout_s
            return min(self.request_timeout_s, 35.0)
        return self.request_timeout_s

    def has_api_key(self) -> bool:
        """Return True if a non-empty, non-placeholder API key is configured, without revealing it."""
        return self.gemini_api_key is not None and _is_usable_api_key(
            self.gemini_api_key.get_secret_value()
        )

    def get_api_key_value(self) -> str | None:
        """Return the raw API key strictly for constructing the official SDK client."""
        if self.gemini_api_key is None:
            return None
        value = self.gemini_api_key.get_secret_value().strip()
        return value if _is_usable_api_key(value) else None

    @classmethod
    def from_env(cls, *, load_dotenv_file: bool = False) -> VisionConfig:
        """Build configuration from process environment variables.

        Loads ``<repo_root>/.env`` via :func:`load_local_env` ONLY when
        ``load_dotenv_file=True`` or ``STRIPLINT_LOAD_DOTENV`` explicitly parses
        to ``True``. Ordinary module imports and unit tests read ``os.environ`` only.
        """
        if load_dotenv_file or _parse_bool_env(os.getenv("STRIPLINT_LOAD_DOTENV"), default=False):
            load_local_env()

        raw_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        if not _is_usable_api_key(raw_key):
            alt_key = (os.getenv("GOOGLE_API_KEY") or "").strip()
            raw_key = alt_key if _is_usable_api_key(alt_key) else ""
        secret_key = SecretStr(raw_key) if raw_key else None
        first_pass = (os.getenv("STRIPLINT_FIRST_PASS_MODEL") or "").strip()
        fallback = (os.getenv("STRIPLINT_FALLBACK_MODEL") or "").strip()

        first_pass_timeout = _parse_optional_float_env(
            os.getenv("STRIPLINT_FIRST_PASS_TIMEOUT_S"), "STRIPLINT_FIRST_PASS_TIMEOUT_S"
        )
        fallback_timeout = _parse_optional_float_env(
            os.getenv("STRIPLINT_FALLBACK_TIMEOUT_S"), "STRIPLINT_FALLBACK_TIMEOUT_S"
        )
        crop_timeout = _parse_optional_float_env(
            os.getenv("STRIPLINT_CROP_TIMEOUT_S"), "STRIPLINT_CROP_TIMEOUT_S"
        )
        total_deadline = _parse_optional_float_env(
            os.getenv("STRIPLINT_TOTAL_DEADLINE_S"), "STRIPLINT_TOTAL_DEADLINE_S"
        )
        fallback_thinking = _parse_thinking_level_env(
            os.getenv("STRIPLINT_FALLBACK_THINKING_LEVEL"), "medium"
        )

        return cls(
            gemini_api_key=secret_key,
            first_pass_model=first_pass or DEFAULT_FIRST_PASS_MODEL,
            fallback_model=fallback or DEFAULT_FALLBACK_MODEL,
            allow_cloud_extraction=_parse_bool_env(
                os.getenv("STRIPLINT_ALLOW_CLOUD_EXTRACTION"), default=True
            ),
            first_pass_timeout_s=first_pass_timeout,
            fallback_timeout_s=fallback_timeout,
            targeted_crop_timeout_s=crop_timeout,
            total_extract_deadline_s=total_deadline if total_deadline is not None else 150.0,
            fallback_thinking_level=fallback_thinking,
        )
