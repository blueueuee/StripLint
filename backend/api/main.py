"""Minimal FastAPI wrapper exposing StripLint's deterministic engine and vision routes."""

from __future__ import annotations

import os
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from backend.engine import (
    MasterContradictionError,
    TopologyValidationError,
    compute_design_delta,
    run_audit,
    run_budget,
    run_optimize,
    run_replay,
    validate_design,
)
from backend.vision import VisionError, VisualTestError, extract, visual_test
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
from shared.schemas.fixtures.builder import build_canonical_2x5_design

APP_VERSION = "0.3.0"
_CANONICAL_CODES: frozenset[str] = frozenset({"CG", "CH", "DG", "CGJ", "BEG"})
_DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
)
_ENGINE_BAD_REQUEST_ERRORS = (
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


def create_app() -> FastAPI:
    """Create and configure the StripLint FastAPI application."""
    application = FastAPI(
        title="StripLint API",
        version=APP_VERSION,
        description=(
            "Deterministic split-strip packaging artwork audit and Gemini-assisted perception API."
        ),
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=_parse_cors_origins(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health", response_model=HealthResponse)
    def get_health() -> HealthResponse:
        return HealthResponse(status="ok", version=APP_VERSION, ready=True)

    @application.get("/fixtures/{code}")
    def get_fixture(code: str) -> dict[str, Any]:
        normalized = _require_canonical_code(code)
        snap = build_canonical_2x5_design(normalized)
        payload = snap.model_dump(mode="json")
        payload["revision_digest"] = snap.revision.revision_digest
        return payload

    @application.get("/compare/{candidate_code}")
    def get_compare(
        candidate_code: str,
        baseline_code: Annotated[str, Query(min_length=1)] = "CG",
    ) -> dict[str, Any]:
        cand_code = _require_canonical_code(candidate_code)
        base_code = _require_canonical_code(baseline_code)
        base_snap = build_canonical_2x5_design(base_code)
        cand_snap = build_canonical_2x5_design(cand_code)
        plan = AuditPlan(plan_id=f"compare-{base_code.lower()}-vs-{cand_code.lower()}")
        try:
            delta = compute_design_delta(base_snap, cand_snap, plan)
        except _ENGINE_BAD_REQUEST_ERRORS as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return delta.model_dump(mode="json")

    @application.post("/validate", response_model=ValidateResponse)
    def post_validate(request: ValidateRequest) -> ValidateResponse:
        try:
            return validate_design(request)
        except _ENGINE_BAD_REQUEST_ERRORS as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/audit")
    def post_audit(request: AuditRequest) -> dict[str, Any]:
        try:
            resp = run_audit(request)
        except _ENGINE_BAD_REQUEST_ERRORS as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        payload = resp.model_dump(mode="json")
        payload["bundle_digest"] = resp.bundle.bundle_digest
        payload["revision_digest"] = request.revision.revision_digest
        return payload

    @application.post("/replay", response_model=ReplayResponse)
    def post_replay(request: ReplayRequest) -> ReplayResponse:
        try:
            return run_replay(request)
        except _ENGINE_BAD_REQUEST_ERRORS as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/optimize", response_model=OptimizeResponse)
    def post_optimize(request: OptimizeRequest) -> OptimizeResponse:
        try:
            return run_optimize(request)
        except _ENGINE_BAD_REQUEST_ERRORS as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/budget", response_model=BudgetResponse)
    def post_budget(request: BudgetRequest) -> BudgetResponse:
        try:
            return run_budget(request)
        except _ENGINE_BAD_REQUEST_ERRORS as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/extract", response_model=ExtractResponse)
    async def post_extract(request: ExtractRequest) -> ExtractResponse:
        try:
            return await extract(request)
        except VisionError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @application.post("/visual-test", response_model=VisualTestResponse)
    async def post_visual_test(request: VisualTestRequest) -> VisualTestResponse:
        try:
            return await visual_test(request)
        except (VisualTestError, VisionError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return application


app = create_app()
