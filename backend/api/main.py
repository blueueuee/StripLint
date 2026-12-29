"""FastAPI application exposing StripLint's deterministic engine, vision, and photo routes."""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.api.errors import (
    MAX_EXTRACT_BASE64_CHARS,
    map_engine_error,
    map_vision_error,
)
from backend.api.photo_workflow import photo_router, session_store
from backend.api.rate_limit import RateLimitMiddleware
from backend.engine import (
    MasterContradictionError,
    TopologyValidationError,
    VerificationDiscrepancyError,
    compute_design_delta,
    run_audit,
    run_budget,
    run_optimize,
    run_replay,
    validate_design,
)
from backend.vision import VisionError, VisualTestError, extract, visual_test
from backend.vision.config import load_local_env
from shared.schemas import (
    AuditPlan,
    AuditRequest,
    BudgetRequest,
    BudgetResponse,
    ExtractRequest,
    ExtractResponse,
    HealthResponse,
    OptimizeRequest,
    OptimizeResponse,
    ReplayRequest,
    ReplayResponse,
    ValidateRequest,
    ValidateResponse,
    VisualTestRequest,
    VisualTestResponse,
)
from shared.schemas.enums import EvidenceLevel
from shared.schemas.fixtures.builder import build_canonical_2x5_design

logger = logging.getLogger("striplint.api")

_CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; "
    "img-src 'self' data: blob:; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)
_NO_STORE_PREFIXES: tuple[str, ...] = (
    "/photo/sessions",
    "/api/photo/sessions",
    "/extract",
    "/api/extract",
)

APP_VERSION = "0.3.0"
REPO_ROOT = Path(__file__).resolve().parents[2]
_MULTIPART_SESSION_BODY_LIMIT_BYTES = 32 * 1024 * 1024  # 32 MiB (3 x 10 MiB + overhead)
_LARGE_BODY_LIMIT_BYTES = 16 * 1024 * 1024  # 16 MiB
_DEFAULT_BODY_LIMIT_BYTES = 2 * 1024 * 1024  # 2 MiB
_MULTIPART_SESSION_POST_PATHS: frozenset[str] = frozenset(
    {"/photo/sessions", "/api/photo/sessions"}
)
_LARGE_POST_PATHS: frozenset[str] = frozenset({"/extract", "/api/extract"})
_MEDIA_PUT_RE = re.compile(r"^(?:/api)?/photo/sessions/[^/]+/media/[^/]+$")
_CANONICAL_CODES: frozenset[str] = frozenset({"CG", "CH", "DG", "CGJ", "BEG"})
_DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
)
_ENGINE_ERRORS = (
    VerificationDiscrepancyError,
    MasterContradictionError,
    TopologyValidationError,
    ValueError,
)


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("STRIPLINT_CORS_ORIGINS", "")
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins if origins else list(_DEFAULT_CORS_ORIGINS)


def _require_canonical_code(code: str) -> str:
    normalized = code.strip().upper()
    if normalized not in _CANONICAL_CODES:
        supported = ", ".join(sorted(_CANONICAL_CODES))
        raise HTTPException(
            status_code=404,
            detail=f"Unknown canonical fixture code {code!r}. Supported: {supported}.",
        )
    return normalized


def _build_compare_payload(candidate_code: str, baseline_code: str) -> dict[str, Any]:
    cand_code = _require_canonical_code(candidate_code)
    base_code = _require_canonical_code(baseline_code)
    base_snap = build_canonical_2x5_design(base_code)
    cand_snap = build_canonical_2x5_design(cand_code)
    plan = AuditPlan(plan_id=f"compare-{base_code.lower()}-vs-{cand_code.lower()}")
    try:
        delta = compute_design_delta(base_snap, cand_snap, plan)
    except _ENGINE_ERRORS as exc:
        raise map_engine_error(exc) from exc
    return delta.model_dump(mode="json")


def _build_fixture_payload(code: str) -> dict[str, Any]:
    normalized = _require_canonical_code(code)
    snap = build_canonical_2x5_design(normalized)
    payload = snap.model_dump(mode="json")
    payload["revision_digest"] = snap.revision.revision_digest
    return payload


def _create_core_router() -> APIRouter:
    router = APIRouter()

    @router.get("/live")
    def get_live() -> dict[str, Any]:
        return {"status": "ok", "version": APP_VERSION, "live": True}

    @router.get("/ready")
    def get_ready() -> Response:
        db_ok = session_store.health_check()
        payload = {"status": "ok" if db_ok else "degraded", "version": APP_VERSION, "ready": db_ok}
        return JSONResponse(status_code=200 if db_ok else 503, content=payload)

    @router.get("/health", response_model=HealthResponse)
    def get_health() -> HealthResponse:
        db_ok = session_store.health_check()
        return HealthResponse(
            status="ok" if db_ok else "degraded",
            version=APP_VERSION,
            ready=db_ok,
        )

    @router.get("/fixtures/{code}")
    def get_fixture(code: str) -> dict[str, Any]:
        return _build_fixture_payload(code)

    @router.get("/fixture/{code}", include_in_schema=False)
    def get_fixture_alias(code: str) -> dict[str, Any]:
        return _build_fixture_payload(code)

    @router.get("/compare/{candidate_code}")
    def get_compare(
        candidate_code: str,
        baseline_code: Annotated[str, Query(min_length=1)] = "CG",
    ) -> dict[str, Any]:
        return _build_compare_payload(candidate_code, baseline_code)

    @router.get("/compare", include_in_schema=False)
    def get_compare_alias(
        candidate_code: Annotated[str, Query(min_length=1)],
        baseline_code: Annotated[str, Query(min_length=1)] = "CG",
    ) -> dict[str, Any]:
        return _build_compare_payload(candidate_code, baseline_code)

    @router.post("/validate", response_model=ValidateResponse)
    def post_validate(request: ValidateRequest) -> ValidateResponse:
        try:
            return validate_design(request)
        except _ENGINE_ERRORS as exc:
            raise map_engine_error(exc) from exc

    @router.post("/audit")
    def post_audit(request: AuditRequest) -> dict[str, Any]:
        try:
            resp = run_audit(request)
        except _ENGINE_ERRORS as exc:
            raise map_engine_error(exc) from exc
        payload = resp.model_dump(mode="json")
        payload["bundle_digest"] = resp.bundle.bundle_digest
        payload["revision_digest"] = request.revision.revision_digest
        return payload

    @router.post("/replay", response_model=ReplayResponse)
    def post_replay(request: ReplayRequest) -> ReplayResponse:
        try:
            return run_replay(request)
        except _ENGINE_ERRORS as exc:
            raise map_engine_error(exc) from exc

    @router.post("/optimize", response_model=OptimizeResponse)
    def post_optimize(request: OptimizeRequest) -> OptimizeResponse:
        try:
            return run_optimize(request)
        except _ENGINE_ERRORS as exc:
            raise map_engine_error(exc) from exc

    @router.post("/budget", response_model=BudgetResponse)
    def post_budget(request: BudgetRequest) -> BudgetResponse:
        try:
            return run_budget(request)
        except _ENGINE_ERRORS as exc:
            raise map_engine_error(exc) from exc

    @router.post("/extract", response_model=ExtractResponse)
    async def post_extract(request: ExtractRequest) -> ExtractResponse:
        if request.image_base64 and len(request.image_base64) > MAX_EXTRACT_BASE64_CHARS:
            raise HTTPException(
                status_code=413,
                detail="Base64 image payload exceeds maximum allowed size.",
            )
        try:
            return await extract(request)
        except VisionError as exc:
            raise map_vision_error(exc) from exc

    @router.post("/visual-test", response_model=VisualTestResponse)
    async def post_visual_test(request: VisualTestRequest) -> VisualTestResponse:
        is_synthetic_sim = request.revision.evidence_level == EvidenceLevel.DESIGN_SIMULATION
        try:
            return await visual_test(request, source_authorized=is_synthetic_sim)
        except (VisualTestError, VisionError) as exc:
            raise map_vision_error(exc) from exc
        except ValueError as exc:
            raise map_engine_error(exc, default_status=422) from exc

    return router


def _mount_frontend_if_built(application: FastAPI) -> None:
    dist_dir = (REPO_ROOT / "frontend" / "dist").resolve()
    index_html = dist_dir / "index.html"
    if not index_html.is_file():
        return

    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        application.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @application.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str) -> FileResponse:
        normalized = full_path.lstrip("/")
        if normalized in ("api", "photo") or normalized.startswith(("api/", "photo/")):
            raise HTTPException(status_code=404, detail="Not found.")
        if normalized:
            candidate = (dist_dir / normalized).resolve()
            if candidate.is_relative_to(dist_dir) and candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(index_html)


def _request_body_limit(method: str, path: str) -> int | None:
    upper = method.upper()
    if upper not in ("POST", "PUT", "PATCH"):
        return None
    normalized = path.rstrip("/") or "/"
    if upper == "POST" and normalized in _MULTIPART_SESSION_POST_PATHS:
        return _MULTIPART_SESSION_BODY_LIMIT_BYTES
    if upper == "POST" and normalized in _LARGE_POST_PATHS:
        return _LARGE_BODY_LIMIT_BYTES
    if upper == "PUT" and _MEDIA_PUT_RE.match(normalized):
        return _LARGE_BODY_LIMIT_BYTES
    return _DEFAULT_BODY_LIMIT_BYTES


async def _send_413_response(send: Send) -> None:
    body = json.dumps({"detail": "Request body exceeds maximum allowed size."}).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"x-content-type-options", b"nosniff"),
                (b"x-frame-options", b"DENY"),
                (b"referrer-policy", b"strict-origin-when-cross-origin"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})


class BodySizeLimitMiddleware:
    """Pure-ASGI pre-parse request body cap enforcing limits before FastAPI buffers input."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        limit = _request_body_limit(scope.get("method", ""), scope.get("path", ""))
        if limit is None:
            await self.app(scope, receive, send)
            return

        for key, value in scope.get("headers") or ():
            if key.lower() == b"content-length":
                try:
                    content_length = int(value.decode("ascii").strip())
                except (UnicodeDecodeError, ValueError):
                    break
                if content_length > limit:
                    await _send_413_response(send)
                    return

        chunks: list[bytes] = []
        total = 0
        while True:
            message: Message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if chunk:
                total += len(chunk)
                if total > limit:
                    await _send_413_response(send)
                    return
                chunks.append(chunk)
            if not message.get("more_body", False):
                break

        buffered_body = b"".join(chunks)
        sent = False

        async def replay_receive() -> Message:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": buffered_body, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)


@asynccontextmanager
async def _lifespan(_application: FastAPI) -> AsyncIterator[None]:
    if not os.getenv("PYTEST_CURRENT_TEST"):
        load_local_env()
    session_store.evict_expired()
    try:
        yield
    finally:
        session_store.close()


def _is_https_request(request: Request) -> bool:
    if request.url.scheme == "https":
        return True
    proto = request.headers.get("x-forwarded-proto", "")
    return proto.split(",", 1)[0].strip().lower() == "https"


def create_app() -> FastAPI:
    """Create and configure the StripLint FastAPI application."""
    application = FastAPI(
        title="StripLint API",
        version=APP_VERSION,
        description=(
            "Deterministic split-strip packaging artwork audit and Gemini-assisted perception API."
        ),
        lifespan=_lifespan,
    )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex
        logger.exception("Unhandled exception [request_id=%s]: %s", request_id, type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error.", "request_id": request_id},
            headers={"X-Request-ID": request_id},
        )

    @application.middleware("http")
    async def add_security_headers(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = uuid.uuid4().hex
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers.setdefault("X-Request-ID", request_id)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        response.headers.setdefault("Content-Security-Policy", _CSP_POLICY)
        if _is_https_request(request):
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
            )
        if request.url.path.startswith(_NO_STORE_PREFIXES):
            response.headers["Cache-Control"] = "no-store"
        return response

    application.add_middleware(RateLimitMiddleware)
    application.add_middleware(BodySizeLimitMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=_parse_cors_origins(),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Accept", "X-StripLint-Owner"],
    )

    core_router = _create_core_router()
    application.include_router(core_router)
    application.include_router(photo_router)
    application.include_router(core_router, prefix="/api", include_in_schema=False)
    application.include_router(photo_router, prefix="/api", include_in_schema=False)

    _mount_frontend_if_built(application)
    return application


app = create_app()
