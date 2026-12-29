"""Thread-safe sliding-window per-IP ASGI rate limiter middleware."""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass

from starlette.types import ASGIApp, Receive, Scope, Send

_GEMINI_PATH_RE = re.compile(
    r"^(?:/api)?(?:/extract|/visual-test|/photo/sessions/[^/]+/extract)/?$"
)
_HEAVY_SOLVE_PATH_RE = re.compile(
    r"^(?:/api)?(?:/optimize|/budget|/photo/sessions/[^/]+/(?:auto-analyze|optimize))/?$"
)
_EXEMPT_PREFIXES: tuple[str, ...] = ("/assets/", "/health", "/api/health", "/live", "/ready")


@dataclass(frozen=True)
class RateLimitBucket:
    name: str
    max_requests: int
    window_s: float = 60.0


GEMINI_BUCKET = RateLimitBucket(name="gemini", max_requests=15, window_s=60.0)
SOLVE_BUCKET = RateLimitBucket(name="solve", max_requests=30, window_s=60.0)
GENERAL_BUCKET = RateLimitBucket(name="general", max_requests=180, window_s=60.0)


def classify_rate_bucket(method: str, path: str) -> RateLimitBucket | None:
    """Select the rate-limit bucket for an incoming request, or ``None`` if exempt."""
    upper = method.upper()
    if upper == "OPTIONS":
        return None
    normalized = path or "/"
    if normalized == "/" or any(normalized.startswith(p) for p in _EXEMPT_PREFIXES):
        return None
    if normalized.endswith((".js", ".css", ".png", ".svg", ".ico", ".woff2", ".json")) and not (
        normalized.startswith(("/api/", "/photo/"))
    ):
        return None
    if upper == "POST" and _GEMINI_PATH_RE.match(normalized):
        return GEMINI_BUCKET
    if upper == "POST" and _HEAVY_SOLVE_PATH_RE.match(normalized):
        return SOLVE_BUCKET
    if normalized.startswith(("/api/", "/photo/")) or upper in ("POST", "PUT", "PATCH", "DELETE"):
        return GENERAL_BUCKET
    return None


def _client_ip_from_scope(scope: Scope) -> str:
    client = scope.get("client")
    if client and isinstance(client[0], str) and client[0]:
        return client[0]
    return "unknown"


class SlidingWindowRateLimiter:
    """In-memory per-IP sliding-window limiter (use Redis in multi-region clusters)."""

    def __init__(self, *, max_keys: int = 4096) -> None:
        self._lock = threading.Lock()
        self._max_keys = max_keys
        self._hits: dict[tuple[str, str], deque[float]] = {}

    def check(self, key: str, bucket: RateLimitBucket) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - bucket.window_s
        map_key = (bucket.name, key)
        with self._lock:
            q = self._hits.get(map_key)
            if q is None:
                if len(self._hits) >= self._max_keys:
                    stale_keys = [
                        k for k, vals in self._hits.items() if not vals or vals[-1] <= cutoff
                    ]
                    for sk in stale_keys:
                        self._hits.pop(sk, None)
                    if len(self._hits) >= self._max_keys:
                        first_key = next(iter(self._hits))
                        self._hits.pop(first_key, None)
                q = deque()
                self._hits[map_key] = q
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= bucket.max_requests:
                retry_after = max(1, math.ceil(q[0] + bucket.window_s - now))
                return False, retry_after
            q.append(now)
            return True, 0

    def clear(self) -> None:
        with self._lock:
            self._hits.clear()


default_rate_limiter = SlidingWindowRateLimiter()


def _rate_limiting_enabled() -> bool:
    explicit = os.getenv("STRIPLINT_ENABLE_RATE_LIMIT")
    if explicit is not None and explicit.strip():
        return explicit.strip().lower() in ("1", "true", "yes", "on")
    return not os.getenv("PYTEST_CURRENT_TEST")


async def _send_429(send: Send, retry_after: int) -> None:
    body = json.dumps(
        {"detail": "Rate limit exceeded. Please wait before retrying."}
    ).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": 429,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"retry-after", str(retry_after).encode("ascii")),
                (b"x-content-type-options", b"nosniff"),
                (b"x-frame-options", b"DENY"),
                (b"referrer-policy", b"strict-origin-when-cross-origin"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})


class RateLimitMiddleware:
    """Pure-ASGI rate-limiting middleware protecting paid Gemini and CP-SAT routes."""

    def __init__(self, app: ASGIApp, limiter: SlidingWindowRateLimiter | None = None) -> None:
        self.app = app
        self._limiter = limiter if limiter is not None else default_rate_limiter

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not _rate_limiting_enabled():
            await self.app(scope, receive, send)
            return

        bucket = classify_rate_bucket(scope.get("method", "GET"), scope.get("path", "/"))
        if bucket is None:
            await self.app(scope, receive, send)
            return

        ip = _client_ip_from_scope(scope)
        allowed, retry_after = self._limiter.check(ip, bucket)
        if not allowed:
            await _send_429(send, retry_after)
            return
        await self.app(scope, receive, send)
