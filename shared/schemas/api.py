from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from shared.schemas.enums import EvidenceLevel, ObjectiveMode, SolverProofStatus
from shared.schemas.geometry import StripGeometry, Transform2D
from shared.schemas.models import (
    AuditPlan,
    DesignDelta,
    Instance,
    ProcessProfile,
    ReplayTraceResult,
    ResultBundle,
    ScarcityBound,
    SourceRevision,
    VisualTrialResult,
)


class ExtractRequest(BaseModel):
    """POST /extract request payload (Report p. 23)."""

    model_config = ConfigDict(frozen=True)

    design_id: str = Field(min_length=1)
    product_id: str = Field(min_length=1)
    source_authorized: bool = False
    source_permission: str = "unverified"
    image_base64: str | None = None
    mime_type: Literal["image/jpeg", "image/png"] = "image/png"
    view_id: str = "foil-1"
    view_transform: Transform2D = Field(default_factory=Transform2D.identity)
    allow_fallback_neon: bool = True


class ExtractResponse(BaseModel):
    """POST /extract response with draft instances and model provenance."""

    model_config = ConfigDict(frozen=True)

    revision: SourceRevision
    instances: list[Instance] = Field(default_factory=list)
    model_used: str
    fallback_triggered: bool = False
    unresolved_issues: list[str] = Field(default_factory=list)
    manual_review_required: bool = False


class ValidateRequest(BaseModel):
    """POST /validate request payload (Report p. 23)."""

    model_config = ConfigDict(frozen=True)

    revision: SourceRevision
    geometry: StripGeometry
    instances: list[Instance] = Field(default_factory=list)
    process_profile: ProcessProfile | None = None


class ValidateResponse(BaseModel):
    """POST /validate response carrying blockers, evidence level, and revision digest."""

    model_config = ConfigDict(frozen=True)

    valid: bool
    blockers: list[str] = Field(default_factory=list)
    geometry_errors: list[str] = Field(default_factory=list)
    scale_calibrated: bool = False
    allowed_evidence_level: EvidenceLevel
    permitted_operations: list[str] = Field(default_factory=list)
    withheld_reasons: dict[str, str] = Field(default_factory=dict)
    revision_digest: str


class AuditRequest(BaseModel):
    """POST /audit request payload (Report p. 23)."""

    model_config = ConfigDict(frozen=True)

    revision: SourceRevision
    geometry: StripGeometry
    instances: list[Instance] = Field(default_factory=list)
    process_profile: ProcessProfile | None = None
    plan: AuditPlan
    preliminary_draft: bool = False


class AuditResponse(BaseModel):
    """POST /audit response wrapping the verified ResultBundle."""

    model_config = ConfigDict(frozen=True)

    bundle: ResultBundle
    event_manifest_digest: str
    preliminary_draft: bool = False


class ReplayStepSpec(BaseModel):
    """Explicit single dispensing step input for POST /replay."""

    model_config = ConfigDict(frozen=True)

    parent_component_cells: list[str] = Field(min_length=1)
    outgoing_cells: list[str] = Field(min_length=1)


class ReplayTraceSpec(BaseModel):
    """Named sequential dispensing trace."""

    model_config = ConfigDict(frozen=True)

    trace_id: str = Field(min_length=1)
    steps: list[ReplayStepSpec] = Field(min_length=1)


class ReplayRequest(BaseModel):
    """POST /replay request payload (Report p. 23)."""

    model_config = ConfigDict(frozen=True)

    revision: SourceRevision
    geometry: StripGeometry
    instances: list[Instance] = Field(default_factory=list)
    plan: AuditPlan
    traces: list[ReplayTraceSpec] = Field(min_length=1)


class ReplayResponse(BaseModel):
    """POST /replay response payload."""

    model_config = ConfigDict(frozen=True)

    revision_digest: str
    results: list[ReplayTraceResult]


class OptimizeRequest(BaseModel):
    """POST /optimize request payload (Report p. 23)."""

    model_config = ConfigDict(frozen=True)

    revision: SourceRevision
    geometry: StripGeometry
    instances: list[Instance] = Field(default_factory=list)
    process_profile: ProcessProfile
    plan: AuditPlan
    audit_digest: str = Field(min_length=8)
    objective_override: ObjectiveMode | None = None
    allow_relocation: bool = True


class OptimizeResponse(BaseModel):
    """POST /optimize response payload with verified placements & deltas."""

    model_config = ConfigDict(frozen=True)

    solver_status: SolverProofStatus
    elapsed_s: float = Field(ge=0.0)
    independent_check_passed: bool
    scarcity_bound: ScarcityBound | None = None
    selected_instances: list[Instance] = Field(default_factory=list)
    delta: DesignDelta | None = None
    bundle: ResultBundle | None = None
    failure_reason: str | None = None


class BudgetRequest(BaseModel):
    """POST /budget inverse optimization request payload (Report pp. 15, 23)."""

    model_config = ConfigDict(frozen=True)

    revision: SourceRevision
    geometry: StripGeometry
    instances: list[Instance] = Field(default_factory=list)
    process_profile: ProcessProfile
    plan: AuditPlan
    audit_digest: str = Field(min_length=8)
    target_joint_fraction: float = Field(gt=0.0, le=1.0)
    max_extra_copies: int = Field(default=10, ge=0)
    allow_relocation: bool = True


class BudgetFrontierPoint(BaseModel):
    """One nondominated point on the extra-copy / extra-area budget frontier."""

    model_config = ConfigDict(frozen=True)

    extra_copies: int = Field(ge=0)
    extra_area_mm2: float = Field(ge=0.0)
    achieved_joint_fraction: float = Field(ge=0.0, le=1.0)
    achieved_outgoing_fraction: float = Field(ge=0.0, le=1.0)
    solver_status: SolverProofStatus
    selected_cells: list[str] = Field(default_factory=list)
    delta: DesignDelta | None = None


class BudgetResponse(BaseModel):
    """POST /budget response payload."""

    model_config = ConfigDict(frozen=True)

    scarcity_bound: ScarcityBound
    frontier: list[BudgetFrontierPoint] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    diagnostic_message: str


class VisualTestRequest(BaseModel):
    """POST /visual-test blind fragment evaluation request (Report pp. 19, 23)."""

    model_config = ConfigDict(frozen=True)

    revision: SourceRevision
    geometry: StripGeometry
    instances: list[Instance] = Field(default_factory=list)
    event_ids: list[str] = Field(min_length=1)
    conditions: list[Literal["clean", "blur", "glare", "perspective", "combined"]] = Field(
        default_factory=lambda: ["clean"]
    )
    render_dpi: int = Field(default=300, gt=0)
    seed: int = 42
    model_id: str = "gemini-helium"


class VisualTestResponse(BaseModel):
    """POST /visual-test response keeping geometry and model recognition separate."""

    model_config = ConfigDict(frozen=True)

    revision_digest: str
    trials: list[VisualTrialResult] = Field(default_factory=list)
    matrix_counts: dict[str, int] = Field(default_factory=dict)
    total_model_calls: int = Field(default=0, ge=0)


class HealthResponse(BaseModel):
    """GET /health readiness response (Report p. 23)."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok", "degraded"] = "ok"
    version: str = "0.1.0"
    ready: bool = True
