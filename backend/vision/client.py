"""Gemini Interactions API vision client protocol, live wrapper, and deterministic fake."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.vision.config import VisionConfig
from backend.vision.errors import (
    CloudExtractionDisabledError,
    ModelOperationalError,
    OperationalErrorKind,
)
from backend.vision.types import (
    ImageMimeType,
    ModelCallResult,
    PassKind,
    RawExtractionPayload,
    TokenUsage,
)

_API_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{8,}")
_BEARER_PATTERN = re.compile(r"(?i)bearer\s+[0-9A-Za-z._\-+/=]{8,}")
_KEY_PARAM_PATTERN = re.compile(r"(?i)(api[_-]?key|key|token)\s*[:=]\s*[^\s&,'\"}\]]+")
_BASE64_BLOB_PATTERN = re.compile(r"[A-Za-z0-9+/=]{64,}")
_WINDOWS_PATH_PATTERN = re.compile(r"[A-Za-z]:\\[^\s'\"<>|]+")
_POSIX_PATH_PATTERN = re.compile(
    r"(?P<prefix>^|[\s'(\"])/(?:Users|home|var|etc|tmp|opt|srv|root)/[^\s'\"<>|]+"
)
_MAX_SAFE_ERROR_CHARS = 280


def sanitize_error_message(raw_message: str, *, secrets: Sequence[str] = ()) -> str:
    """Strip credentials, tokens, host file paths, and base64 payloads from diagnostics."""
    cleaned = raw_message or ""
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _API_KEY_PATTERN.sub("[REDACTED_KEY]", cleaned)
    cleaned = _BEARER_PATTERN.sub("Bearer [REDACTED]", cleaned)
    cleaned = _KEY_PARAM_PATTERN.sub(r"\1=[REDACTED]", cleaned)
    cleaned = _WINDOWS_PATH_PATTERN.sub("[REDACTED_PATH]", cleaned)
    cleaned = _POSIX_PATH_PATTERN.sub(r"\g<prefix>[REDACTED_PATH]", cleaned)
    cleaned = _BASE64_BLOB_PATTERN.sub("[REDACTED_DATA]", cleaned)
    cleaned = " ".join(cleaned.replace("\r", " ").replace("\n", " ").split())
    if len(cleaned) > _MAX_SAFE_ERROR_CHARS:
        cleaned = cleaned[: _MAX_SAFE_ERROR_CHARS - 3].rstrip() + "..."
    return cleaned or "Operational model failure."


def _safe_nonneg_int(value: Any) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return 0
    return max(parsed, 0)


def _extract_token_usage(interaction: Any) -> TokenUsage:
    usage = getattr(interaction, "usage", None)
    if usage is None:
        return TokenUsage()

    input_tokens = _safe_nonneg_int(
        getattr(usage, "total_input_tokens", None)
        if getattr(usage, "total_input_tokens", None) is not None
        else getattr(usage, "input_tokens", 0)
    )
    output_tokens = _safe_nonneg_int(
        getattr(usage, "total_output_tokens", None)
        if getattr(usage, "total_output_tokens", None) is not None
        else getattr(usage, "output_tokens", 0)
    )
    thought_tokens = _safe_nonneg_int(
        getattr(usage, "total_thought_tokens", None)
        if getattr(usage, "total_thought_tokens", None) is not None
        else getattr(usage, "thought_tokens", 0)
    )
    total_tokens = _safe_nonneg_int(getattr(usage, "total_tokens", None))
    if total_tokens == 0 and (input_tokens or output_tokens or thought_tokens):
        total_tokens = input_tokens + output_tokens + thought_tokens

    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        thought_tokens=thought_tokens,
        total_tokens=total_tokens,
    )


def _format_interaction_errors(interaction: Any, *, secrets: Sequence[str] = ()) -> str:
    errors = getattr(interaction, "errors", None) or []
    parts: list[str] = []
    for err in errors:
        code = getattr(err, "code", None)
        msg = getattr(err, "message", None)
        if code and msg:
            parts.append(f"{code}: {msg}")
        elif msg:
            parts.append(str(msg))
        elif code:
            parts.append(str(code))
    return sanitize_error_message("; ".join(parts), secrets=secrets)


def _classify_text_to_kind(text: str, status_code: int | None = None) -> OperationalErrorKind:
    lowered = text.lower()

    # Check quota/billing/HTTP auth/rate/model status codes BEFORE generic refusal keywords
    # so 403/429 messages mentioning "blocked" or "policy" are never misclassified as refusal.
    if any(
        tok in lowered
        for tok in (
            "quota",
            "billing",
            "budget",
            "resource_exhausted",
            "exhausted",
            "insufficient_quota",
        )
    ):
        return "quota_exhausted"
    if status_code == 429 or "rate limit" in lowered or "too many requests" in lowered:
        return "rate_limit"
    if status_code in (401, 403) or any(
        tok in lowered
        for tok in (
            "permission_denied",
            "permission denied",
            "unauthenticated",
            "unauthorized",
            "forbidden",
            "invalid api key",
            "api key not valid",
        )
    ):
        return "permission_denied"
    if status_code == 404 or any(
        tok in lowered
        for tok in ("unsupported model", "model not found", "unknown model", "not found")
    ):
        return "unsupported_model"
    if status_code == 499 or "cancel" in lowered:
        return "cancelled"
    if any(tok in lowered for tok in ("safety", "prohibited", "refus", "policy", "blocked")):
        return "refusal"
    if any(tok in lowered for tok in ("timed out", "timeout", "deadline exceeded")):
        return "timeout"
    if any(tok in lowered for tok in ("connection", "network", "dns", "reset by peer")):
        return "network_error"
    return "api_error"


def classify_sdk_exception(
    exc: BaseException,
    *,
    secrets: Sequence[str] = (),
) -> ModelOperationalError:
    """Convert any SDK, HTTP, cancellation, or transport exception into a sanitized ``ModelOperationalError``."""
    if isinstance(exc, ModelOperationalError):
        return ModelOperationalError(
            sanitize_error_message(str(exc), secrets=secrets),
            kind=exc.kind,
            http_status_hint=exc.http_status_hint,
            retryable=exc.retryable,
        )

    cls_name = type(exc).__name__
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        raw_code = getattr(exc, "code", None)
        status_code = raw_code if isinstance(raw_code, int) else None

    raw_text = str(exc)
    safe_msg = sanitize_error_message(raw_text, secrets=secrets)

    if (
        isinstance(exc, asyncio.CancelledError)
        or cls_name == "CancelledError"
        or "Cancelled" in cls_name
        or status_code == 499
        or "cancel" in raw_text.lower()
    ):
        return ModelOperationalError(
            f"Gemini request cancelled: {safe_msg}",
            kind="cancelled",
            retryable=False,
        )

    if (
        isinstance(exc, (TimeoutError, httpx.TimeoutException))
        or "Timeout" in cls_name
        or cls_name == "ContinuationInterruptedError"
    ):
        return ModelOperationalError(
            f"Gemini request timed out: {safe_msg}",
            kind="timeout",
            retryable=True,
        )

    if isinstance(exc, (ConnectionError, httpx.TransportError)) or "Connection" in cls_name:
        return ModelOperationalError(
            f"Gemini network error: {safe_msg}",
            kind="network_error",
            retryable=True,
        )

    if cls_name == "AuthenticationError" or cls_name == "PermissionDeniedError":
        return ModelOperationalError(
            f"Gemini authentication/permission error: {safe_msg}",
            kind="permission_denied",
            retryable=False,
        )

    if cls_name == "RateLimitError":
        kind = _classify_text_to_kind(raw_text, status_code=429)
        if kind not in ("quota_exhausted", "rate_limit"):
            kind = "rate_limit"
        return ModelOperationalError(
            f"Gemini rate/quota error: {safe_msg}",
            kind=kind,
            retryable=(kind == "rate_limit"),
        )

    if cls_name == "NotFoundError":
        return ModelOperationalError(
            f"Gemini model/resource not found: {safe_msg}",
            kind="unsupported_model",
            retryable=False,
        )

    kind = _classify_text_to_kind(raw_text, status_code=status_code)
    retryable = kind in ("timeout", "network_error", "rate_limit", "refusal", "empty_response")
    return ModelOperationalError(
        f"Gemini operational error ({kind}): {safe_msg}",
        kind=kind,
        retryable=retryable,
    )


def _try_parse_payload(raw_text: str) -> RawExtractionPayload | None:
    """Parse strict JSON into ``RawExtractionPayload`` without allowing NaN/Infinity."""

    def _reject_constant(token: str) -> None:
        raise ValueError(f"Non-finite JSON constant rejected: {token}")

    try:
        parsed = json.loads(raw_text, parse_constant=_reject_constant)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    try:
        return RawExtractionPayload.model_validate(parsed)
    except ValidationError:
        return None


@runtime_checkable
class GeminiVisionClient(Protocol):
    """Protocol implemented by both live and deterministic fake Gemini vision clients."""

    def extract_view(
        self,
        *,
        model_id: str,
        image_bytes: bytes,
        mime_type: ImageMimeType,
        view_id: str,
        pass_kind: PassKind,
        system_instruction: str,
        prompt: str,
        response_schema: dict[str, Any],
        thinking_level: str,
        media_resolution: str,
        timeout_s: float,
    ) -> ModelCallResult: ...


class LiveGeminiVisionClient:
    """Official ``google-genai`` Interactions API client with lazy secret resolution.

    Never requires ``GEMINI_API_KEY`` at import or instantiation time. Enforces
    ``store=False``, zero tools, and stateless single-view extraction calls.
    """

    def __init__(
        self,
        config: VisionConfig | None = None,
        *,
        client_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self._config = config or VisionConfig()
        self._client_factory = client_factory
        self._sdk_client: Any = None

    def __repr__(self) -> str:
        return f"LiveGeminiVisionClient(configured={self._config.has_api_key()})"

    __str__ = __repr__

    def _get_sdk_client(self) -> Any:
        if not self._config.allow_cloud_extraction:
            raise CloudExtractionDisabledError(
                "Cloud Gemini extraction is disabled by configuration."
            )
        if self._sdk_client is not None:
            return self._sdk_client

        api_key = self._config.get_api_key_value()
        if not api_key:
            raise ModelOperationalError(
                "Gemini API key is not configured.",
                kind="missing_credentials",
                retryable=False,
            )

        if self._client_factory is not None:
            self._sdk_client = self._client_factory(api_key)
        else:
            from google import genai

            self._sdk_client = genai.Client(
                api_key=api_key,
                http_options={"retry_options": {"attempts": 1}},
            )
        return self._sdk_client

    def extract_view(
        self,
        *,
        model_id: str,
        image_bytes: bytes,
        mime_type: ImageMimeType,
        view_id: str,
        pass_kind: PassKind,
        system_instruction: str,
        prompt: str,
        response_schema: dict[str, Any],
        thinking_level: str,
        media_resolution: str,
        timeout_s: float,
    ) -> ModelCallResult:
        api_key = self._config.get_api_key_value()
        secrets: tuple[str, ...] = (api_key,) if api_key else ()
        sdk_client = self._get_sdk_client()

        b64_image = base64.b64encode(image_bytes).decode("ascii")
        secrets_with_payload = secrets + (b64_image,) if b64_image else secrets

        started = time.perf_counter()
        try:
            interaction = sdk_client.interactions.create(
                model=model_id,
                store=False,
                automatic_continuation=False,
                system_instruction=system_instruction,
                input=[
                    {"type": "text", "text": prompt},
                    {
                        "type": "image",
                        "data": b64_image,
                        "mime_type": mime_type,
                        "resolution": media_resolution,
                    },
                ],
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": response_schema,
                },
                generation_config={"thinking_level": thinking_level},
                # google-genai 3.12.0 InteractionsResource.create expects timeout in seconds.
                timeout=timeout_s,
            )
        except asyncio.CancelledError as exc:
            raise classify_sdk_exception(exc, secrets=secrets_with_payload) from None
        except Exception as exc:  # noqa: BLE001 - boundary wraps all SDK/HTTP errors safely
            raise classify_sdk_exception(exc, secrets=secrets_with_payload) from None

        latency_s = max(0.0, time.perf_counter() - started)
        usage = _extract_token_usage(interaction)
        status = str(getattr(interaction, "status", "completed") or "completed").lower()
        error_summary = _format_interaction_errors(interaction, secrets=secrets_with_payload)

        if status in ("incomplete", "requires_continuation", "budget_exceeded"):
            raise ModelOperationalError(
                f"Gemini interaction did not complete (status={status}).",
                kind="truncated_response",
                retryable=True,
            )

        if status == "cancelled":
            raise ModelOperationalError(
                f"Gemini interaction cancelled: {error_summary}",
                kind="cancelled",
                retryable=False,
            )

        if status == "failed":
            kind = _classify_text_to_kind(error_summary)
            raise ModelOperationalError(
                f"Gemini interaction {status}: {error_summary}",
                kind=kind,
                retryable=(kind == "refusal"),
            )

        output_text = getattr(interaction, "output_text", None)
        if not isinstance(output_text, str) or not output_text.strip():
            if error_summary and _classify_text_to_kind(error_summary) == "refusal":
                raise ModelOperationalError(
                    f"Gemini refused extraction: {error_summary}",
                    kind="refusal",
                    retryable=True,
                )
            raise ModelOperationalError(
                "Gemini returned an empty response.",
                kind="empty_response",
                retryable=True,
            )

        parsed_payload = _try_parse_payload(output_text)
        return ModelCallResult(
            model_id=model_id,
            view_id=view_id,
            pass_kind=pass_kind,
            raw_text=output_text,
            parsed_payload=parsed_payload,
            latency_s=latency_s,
            usage=usage,
            status=status,
        )


class RecordedVisionCall(BaseModel):
    """Sanitized record of one ``extract_view`` call captured by ``FakeGeminiVisionClient``."""

    model_config = ConfigDict(frozen=True)

    model_id: str
    image_bytes: bytes = Field(repr=False)
    image_size_bytes: int = Field(ge=0)
    mime_type: ImageMimeType
    view_id: str
    pass_kind: PassKind
    system_instruction: str
    prompt: str
    response_schema: dict[str, Any]
    thinking_level: str
    media_resolution: str
    timeout_s: float


ScriptedResponse = (
    ModelCallResult
    | RawExtractionPayload
    | str
    | dict[str, Any]
    | Exception
    | Callable[[RecordedVisionCall], Any]
)


class FakeGeminiVisionClient:
    """Deterministic test double recording every call and replaying scripted outcomes."""

    def __init__(self, responses: Sequence[ScriptedResponse] = ()) -> None:
        self._responses: list[ScriptedResponse] = list(responses)
        self._cursor: int = 0
        self.calls: list[RecordedVisionCall] = []

    def __repr__(self) -> str:
        return (
            f"FakeGeminiVisionClient(recorded_calls={len(self.calls)}, "
            f"remaining_responses={max(0, len(self._responses) - self._cursor)})"
        )

    def extract_view(
        self,
        *,
        model_id: str,
        image_bytes: bytes,
        mime_type: ImageMimeType,
        view_id: str,
        pass_kind: PassKind,
        system_instruction: str,
        prompt: str,
        response_schema: dict[str, Any],
        thinking_level: str,
        media_resolution: str,
        timeout_s: float,
    ) -> ModelCallResult:
        recorded = RecordedVisionCall(
            model_id=model_id,
            image_bytes=image_bytes,
            image_size_bytes=len(image_bytes),
            mime_type=mime_type,
            view_id=view_id,
            pass_kind=pass_kind,
            system_instruction=system_instruction,
            prompt=prompt,
            response_schema=response_schema,
            thinking_level=thinking_level,
            media_resolution=media_resolution,
            timeout_s=timeout_s,
        )
        self.calls.append(recorded)

        if self._cursor >= len(self._responses):
            raise ModelOperationalError(
                "FakeGeminiVisionClient has no remaining scripted responses.",
                kind="empty_response",
                retryable=False,
            )

        item: Any = self._responses[self._cursor]
        self._cursor += 1

        if callable(item) and not isinstance(item, (BaseModel, Exception)):
            item = item(recorded)

        if isinstance(item, Exception):
            raise item

        if isinstance(item, ModelCallResult):
            return item

        if isinstance(item, RawExtractionPayload):
            return ModelCallResult(
                model_id=model_id,
                view_id=view_id,
                pass_kind=pass_kind,
                raw_text=item.model_dump_json(),
                parsed_payload=item,
                status="completed",
            )

        if isinstance(item, dict):
            raw_json = json.dumps(item)
            return ModelCallResult(
                model_id=model_id,
                view_id=view_id,
                pass_kind=pass_kind,
                raw_text=raw_json,
                parsed_payload=None,
                status="completed",
            )

        if isinstance(item, str):
            return ModelCallResult(
                model_id=model_id,
                view_id=view_id,
                pass_kind=pass_kind,
                raw_text=item,
                parsed_payload=None,
                status="completed",
            )

        raise TypeError(f"Unsupported scripted response type: {type(item).__name__}")
