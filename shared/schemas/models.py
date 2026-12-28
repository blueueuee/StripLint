from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from shared.schemas.digest import compute_canonical_digest
from shared.schemas.enums import (
    ComponentRole,
    ComponentStatus,
    EvidenceLevel,
    ExecutionMode,
    FieldOutcomeState,
    FieldType,
    LayerType,
    MissingReason,
    ObjectiveMode,
    ObservationState,
    PlacementPermission,
    PopulationProfile,
    ReviewState,
    SolverProofStatus,
    VisualRecognitionOutcome,
)
from shared.schemas.geometry import Box2D, Polygon2D, StripGeometry, Transform2D


# ---------------------------------------------------------------------------
# Record 1: SourceRevision (Immutable)
# ---------------------------------------------------------------------------
class SourceRevision(BaseModel):
    """Immutable provenance & calibration record for one strip artwork revision (Report p. 5)."""

    model_config = ConfigDict(frozen=True)

    revision_id: str = Field(min_length=1)
    parent_revision_id: str | None = None
    design_id: str = Field(min_length=1)
    product_id: str = Field(min_length=1)
    source_permission: str = Field(min_length=1)
    artifact_digest: str = Field(min_length=8)
    side: Literal["foil_back", "pocket_front", "synthetic_flat"] = "foil_back"
    width: float = Field(gt=0.0)
    height: float = Field(gt=0.0)
    unit: Literal["mm", "um", "px", "normalized"] = "mm"
    forward_transform: Transform2D = Field(default_factory=Transform2D.identity)
    inverse_transform: Transform2D = Field(default_factory=Transform2D.identity)
    scale_evidence: str = Field(min_length=1)
    evidence_level: EvidenceLevel = EvidenceLevel.PHOTO_AUDIT
    reviewer: str = Field(min_length=1)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    model_provenance: str | None = None
    notes: str | None = None

    @property
    def revision_digest(self) -> str:
        return compute_canonical_digest(self)

    def derive(self, **updates: object) -> SourceRevision:
        """Create a new immutable child revision linked to this revision (Report p. 5)."""
        data = self.model_dump()
        data.update(updates)
        data["parent_revision_id"] = self.revision_id
        if "revision_id" not in updates or updates["revision_id"] == self.revision_id:
            data["revision_id"] = f"rev-{uuid.uuid4().hex[:12]}"
        if "timestamp" not in updates:
            data["timestamp"] = datetime.now(UTC)
        return SourceRevision.model_validate(data)


# ---------------------------------------------------------------------------
# Record 2: Instance
# ---------------------------------------------------------------------------
class Instance(BaseModel):
    """One physical occurrence of a packaging field on the strip (Report pp. 5-7)."""

    model_config = ConfigDict(frozen=True)

    instance_id: str = Field(min_length=1)
    type: FieldType
    raw: str | None = None
    approved_value_ref: str | None = None
    semantic_group: str | None = None
    polygon: Polygon2D
    raw_box_2d: Box2D | None = None
    view_id: str = "foil-1"
    layer: LayerType = LayerType.REGISTERED_ARTWORK
    permission: PlacementPermission = PlacementPermission.LOCKED
    crop_ref: str | None = None
    observation_state: ObservationState = ObservationState.VISIBLE
    review_state: ReviewState = ReviewState.UNREVIEWED
    issue: str | None = None
    reason: str | None = None
    original_raw: str | None = None
    cell_hint: str | None = None


# ---------------------------------------------------------------------------
# Record 4: ProcessProfile (Record 3 is StripGeometry in geometry.py)
# ---------------------------------------------------------------------------
class TextTemplate(BaseModel):
    """Approved printable template envelope for a single field or grouped packet (Report pp. 8, 16)."""

    model_config = ConfigDict(frozen=True)

    template_id: str = Field(min_length=1)
    fields: list[FieldType] = Field(min_length=1)
    layer: LayerType
    width: float = Field(gt=0.0)
    height: float = Field(gt=0.0)
    unit: Literal["mm", "um"] = "mm"
    allocated_area_mm2: float = Field(gt=0.0)
    allowed_rotations_deg: list[int] = Field(default_factory=lambda: [0])
    mandatory_prefix: str | None = None


class AnchorSite(BaseModel):
    """Approved placement anchor for a movable or restricted template."""

    model_config = ConfigDict(frozen=True)

    anchor_id: str = Field(min_length=1)
    cell_id: str = Field(min_length=1)
    layer: LayerType
    polygon: Polygon2D
    allowed_template_ids: list[str] = Field(default_factory=list)


class LayerOffsetSpec(BaseModel):
    """Registration motion bounds for a single layer (Report pp. 8-9)."""

    model_config = ConfigDict(frozen=True)

    layer: LayerType
    relative_to: Literal["tooling", "foil"] = "tooling"
    dx_offsets: list[float] = Field(default_factory=lambda: [0.0])
    dy_offsets: list[float] = Field(default_factory=lambda: [0.0])
    unit: Literal["mm", "um"] = "mm"


class RepetitionBounds(BaseModel):
    """Per-field minimum and maximum permitted copy counts."""

    model_config = ConfigDict(frozen=True)

    field: FieldType
    min_copies: int = Field(default=1, ge=0)
    max_copies: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> RepetitionBounds:
        if self.min_copies > self.max_copies:
            raise ValueError("min_copies cannot exceed max_copies")
        return self


class ProcessProfile(BaseModel):
    """Manufacturing & printing constraints owned by packaging engineers (Report pp. 5, 8)."""

    model_config = ConfigDict(frozen=True)

    profile_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    unit: Literal["mm", "um"] = "mm"
    layer_offsets: list[LayerOffsetSpec] = Field(default_factory=list)
    printable_masks: dict[str, list[Polygon2D]] = Field(default_factory=dict)
    reserved_fixtures: list[Polygon2D] = Field(default_factory=list)
    text_templates: list[TextTemplate] = Field(default_factory=list)
    anchors: list[AnchorSite] = Field(default_factory=list)
    repetition_bounds: list[RepetitionBounds] = Field(default_factory=list)
    clearance_um: int = Field(default=0, ge=0)
    area_limits_mm2: dict[str, float] = Field(default_factory=dict)
    repeat_pitch_mm: float | None = Field(default=None, gt=0.0)


# ---------------------------------------------------------------------------
# Record 5: AuditPlan
# ---------------------------------------------------------------------------
class JointScenario(BaseModel):
    """One coherent print-layer and seam realization held fixed across a sequence (Report p. 9)."""

    model_config = ConfigDict(frozen=True)

    scenario_id: str = Field(min_length=1)
    artwork_dx: float = 0.0
    artwork_dy: float = 0.0
    coder_dx: float = 0.0
    coder_dy: float = 0.0
    coder_relative_to_foil: bool = True
    seam_loss_band: float = Field(default=0.0, ge=0.0)
    phase_offset: float = 0.0
    is_nominal: bool = False


class WorkloadLimits(BaseModel):
    """Interactive enumeration and solver caps (Report p. 29)."""

    model_config = ConfigDict(frozen=True)

    max_cells_exhaustive: int = Field(default=15, ge=1)
    max_events_interactive: int = Field(default=5000, ge=1)
    max_scenarios_interactive: int = Field(default=25, ge=1)
    solver_time_limit_s: float = Field(default=15.0, gt=0.0)
    memory_limit_mb: int = Field(default=1024, ge=64)


class BaselineFloors(BaseModel):
    """Protected group floors enforced before optimization (Report p. 17)."""

    model_config = ConfigDict(frozen=True)

    protect_outgoing_overall: bool = True
    protect_singletons: bool = True
    protect_pairs: bool = True
    protect_batch_and_expiry: bool = True
    protect_joint: bool = True
    pin_prior_successes: bool = False
    pinned_event_ids: list[str] = Field(default_factory=list)


class AuditPlan(BaseModel):
    """Frozen evaluation specification shared by baseline audit and candidate comparison (Report p. 5)."""

    model_config = ConfigDict(frozen=True)

    plan_id: str = Field(min_length=1)
    required_fields: list[FieldType] = Field(default_factory=lambda: list(FieldType), min_length=1)
    populations: list[PopulationProfile] = Field(
        default_factory=lambda: [
            PopulationProfile.ALL_CONNECTED,
            PopulationProfile.CONNECTED_STOCK,
            PopulationProfile.RECTANGULAR,
        ]
    )
    execution_mode: ExecutionMode = ExecutionMode.AUTO
    event_ids: list[str] = Field(default_factory=list)
    trace_ids: list[str] = Field(default_factory=list)
    event_weights: dict[str, float] = Field(default_factory=dict)
    joint_scenarios: list[JointScenario] = Field(
        default_factory=lambda: [JointScenario(scenario_id="nominal", is_nominal=True)]
    )
    baseline_floors: BaselineFloors = Field(default_factory=BaselineFloors)
    objective_mode: ObjectiveMode = ObjectiveMode.STABLE_JOINT
    target_joint_fraction: float | None = Field(default=None, gt=0.0, le=1.0)
    target_outgoing_fraction: float | None = Field(default=None, gt=0.0, le=1.0)
    limits: WorkloadLimits = Field(default_factory=WorkloadLimits)
    sampling_seed: int | None = None
    sampling_size: int | None = Field(default=None, ge=1)
    plan_version: str = "1.0.0"

    @property
    def plan_digest(self) -> str:
        return compute_canonical_digest(self)


# ---------------------------------------------------------------------------
# Record 6: ResultBundle & Outcome Sub-Models
# ---------------------------------------------------------------------------
class FieldOutcome(BaseModel):
    """Three-state outcome for a single required field on one component (Report p. 7)."""

    model_config = ConfigDict(frozen=True)

    field: FieldType
    state: FieldOutcomeState
    retained_instance_id: str | None = None
    missing_reason: MissingReason | None = None
    note: str | None = None

    @model_validator(mode="after")
    def _enforce_three_state_invariants(self) -> FieldOutcome:
        if self.state == FieldOutcomeState.PRESERVED:
            if not self.retained_instance_id:
                raise ValueError("PRESERVED field outcome requires retained_instance_id witness")
            if self.missing_reason is not None:
                raise ValueError("PRESERVED field outcome cannot carry a missing_reason")
        elif self.state == FieldOutcomeState.MISSING:
            if self.missing_reason is None:
                raise ValueError("MISSING field outcome requires an explicit missing_reason")
            if self.retained_instance_id is not None:
                raise ValueError("MISSING field outcome cannot carry a retained_instance_id")
        else:  # UNKNOWN
            if self.retained_instance_id is not None:
                raise ValueError("UNKNOWN field outcome earns zero success credit (no retained_instance_id)")
        return self


class ComponentOutcome(BaseModel):
    """Evaluated outcome for one resulting piece (intact, outgoing, or stock)."""

    model_config = ConfigDict(frozen=True)

    component_id: str = Field(min_length=1)
    role: ComponentRole
    cell_ids: list[str] = Field(min_length=1)
    field_outcomes: list[FieldOutcome] = Field(min_length=1)
    status: ComponentStatus

    @property
    def is_complete(self) -> bool:
        return self.status == ComponentStatus.COMPLETE

    @model_validator(mode="after")
    def _enforce_component_status(self) -> ComponentOutcome:
        fields = [fo.field for fo in self.field_outcomes]
        if len(fields) != len(set(fields)):
            raise ValueError("ComponentOutcome has duplicate field entries")
        states = {fo.state for fo in self.field_outcomes}
        if FieldOutcomeState.MISSING in states:
            expected = ComponentStatus.FAILED_MISSING
        elif FieldOutcomeState.UNKNOWN in states:
            expected = ComponentStatus.UNRESOLVED_UNKNOWN
        else:
            expected = ComponentStatus.COMPLETE
        if self.status != expected:
            raise ValueError(
                f"ComponentOutcome status {self.status!r} inconsistent with field states {states!r}; "
                f"expected {expected!r}"
            )
        return self


class EventOutcome(BaseModel):
    """Directed separation event result under one scenario."""

    model_config = ConfigDict(frozen=True)

    event_id: str = Field(min_length=1)
    scenario_id: str = Field(min_length=1)
    outgoing_cells: list[str] = Field(min_length=1)
    outgoing: ComponentOutcome
    stock_components: list[ComponentOutcome] = Field(default_factory=list)
    outgoing_passes: bool
    stock_passes: bool | None = None
    joint_passes: bool
    incomplete_stock_units: int = Field(default=0, ge=0)


class RobustnessMetrics(BaseModel):
    """Stable <= Worst <= Mean coverage across joint scenarios (Report p. 13)."""

    model_config = ConfigDict(frozen=True)

    mean: float = Field(ge=0.0, le=1.0)
    worst: float = Field(ge=0.0, le=1.0)
    stable: float = Field(ge=0.0, le=1.0)
    nominal: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _enforce_ordering(self) -> RobustnessMetrics:
        eps = 1e-9
        if self.stable > self.worst + eps:
            raise ValueError(f"Stable ({self.stable}) cannot exceed Worst ({self.worst})")
        if self.worst > self.mean + eps:
            raise ValueError(f"Worst ({self.worst}) cannot exceed Mean ({self.mean})")
        return self


class PopulationSummary(BaseModel):
    """Summary counts & robustness scores for one separation population."""

    model_config = ConfigDict(frozen=True)

    profile: PopulationProfile
    total_events: int = Field(ge=0)
    outgoing_successes: int = Field(ge=0)
    joint_successes: int = Field(ge=0)
    pair_successes: int | None = Field(default=None, ge=0)
    pair_total: int | None = Field(default=None, ge=0)
    singleton_successes: int | None = Field(default=None, ge=0)
    singleton_total: int | None = Field(default=None, ge=0)
    outgoing_metrics: RobustnessMetrics
    joint_metrics: RobustnessMetrics
    unknown_field_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    sampled: bool = False


class DesignDelta(BaseModel):
    """Exact comparison between baseline and candidate design (Report p. 26)."""

    model_config = ConfigDict(frozen=True)

    candidate_id: str = Field(min_length=1)
    baseline_id: str = Field(min_length=1)
    outgoing_lost_ids: list[str] = Field(default_factory=list)
    outgoing_gained_ids: list[str] = Field(default_factory=list)
    joint_lost_ids: list[str] = Field(default_factory=list)
    joint_gained_ids: list[str] = Field(default_factory=list)
    extra_copies_by_field: dict[str, int] = Field(default_factory=dict)
    extra_area_by_layer_mm2: dict[str, float] = Field(default_factory=dict)
    accepted_under_floors: bool = True
    rejection_reasons: list[str] = Field(default_factory=list)


class ScarcityBound(BaseModel):
    """Pre-search count / bipartite ceiling diagnosing impossible targets (Report pp. 18, 28)."""

    model_config = ConfigDict(frozen=True)

    max_joint_events_by_count: int = Field(ge=0)
    total_events: int = Field(ge=0)
    count_ceiling_fraction: float = Field(ge=0.0, le=1.0)
    bipartite_upper_bound: int | None = Field(default=None, ge=0)
    rules_out_target: bool = False
    explanation: str


class ReplayStep(BaseModel):
    """One dispensing step in a sequential replay trace (Report p. 12)."""

    model_config = ConfigDict(frozen=True)

    step_index: int = Field(ge=1)
    parent_component_cells: list[str] = Field(min_length=1)
    outgoing_cells: list[str] = Field(min_length=1)
    outgoing_complete: bool
    remaining_stock_groups: list[list[str]] = Field(default_factory=list)
    stock_complete: bool | None = None
    incomplete_stock_units: int = Field(default=0, ge=0)
    total_stock_units: int = Field(default=0, ge=0)


class ReplayTraceResult(BaseModel):
    """Full sequential trace audit without double-counting incomplete pockets (Report p. 12)."""

    model_config = ConfigDict(frozen=True)

    trace_id: str = Field(min_length=1)
    scenario_id: str = "nominal"
    steps: list[ReplayStep] = Field(min_length=1)
    complete_issues: int = Field(ge=0)
    total_issues: int = Field(ge=1)
    joint_proper_splits: int = Field(ge=0)
    total_proper_splits: int = Field(ge=0)
    first_stock_failure_step: int | None = Field(default=None, ge=1)
    peak_incomplete_stock_units: int = Field(ge=0)
    first_blocked_request_step: int | None = Field(default=None, ge=1)


class TriageItem(BaseModel):
    """Prioritized review item ranked by joint uncertainty impact (Report p. 7)."""

    model_config = ConfigDict(frozen=True)

    instance_id: str = Field(min_length=1)
    priority_rank: int = Field(ge=1)
    is_blocker: bool = False
    affects_protected_cases: bool = False
    changed_field_events: int = Field(default=0, ge=0)
    changed_joint_events: int = Field(default=0, ge=0)
    linked_instance_ids: list[str] = Field(default_factory=list)
    reason: str


class VisualTrialResult(BaseModel):
    """Isolated-fragment blind visual recognition trial (Report p. 19)."""

    model_config = ConfigDict(frozen=True)

    trial_id: str = Field(min_length=1)
    event_id: str = Field(min_length=1)
    piece_role: ComponentRole
    condition: str = "clean"
    model_id: str
    geometry_complete: bool
    recognition_outcome: VisualRecognitionOutcome
    transcribed_fields: dict[str, str | None] = Field(default_factory=dict)
    render_dpi: int = Field(default=300, gt=0)
    seed: int | None = None
    interpretation: str


class ExportRestrictions(BaseModel):
    """Mandatory evidence and safety boundary attached to every ResultBundle (Report pp. 3, 30)."""

    model_config = ConfigDict(frozen=True)

    non_regulatory_audit_only: Literal[True] = True
    permits_pack_release: Literal[False] = False
    permits_clinical_advice: Literal[False] = False
    withheld_operations: list[str] = Field(default_factory=list)
    disclaimer: str = (
        "Engineering audit and decision-support output only. Does not establish regulatory "
        "approval, clinical advice, manufacturing readiness, or pack release authorization."
    )


class InputDigests(BaseModel):
    """Content digests binding a ResultBundle to exact immutable inputs."""

    model_config = ConfigDict(frozen=True)

    revision_digest: str = Field(min_length=8)
    geometry_digest: str = Field(min_length=8)
    profile_digest: str | None = None
    plan_digest: str = Field(min_length=8)


class ResultBundle(BaseModel):
    """Complete replayable engineering decision bundle (Report pp. 5, 32)."""

    model_config = ConfigDict(frozen=True)

    bundle_id: str = Field(min_length=1)
    input_digests: InputDigests
    evidence_level: EvidenceLevel
    execution_mode_used: ExecutionMode = ExecutionMode.EXHAUSTIVE
    population_summary: dict[PopulationProfile, PopulationSummary] = Field(default_factory=dict)
    intact_control: ComponentOutcome | None = None
    sample_events: list[EventOutcome] = Field(default_factory=list)
    triage_queue: list[TriageItem] = Field(default_factory=list)
    scarcity_bound: ScarcityBound | None = None
    solver_proof_status: SolverProofStatus | None = None
    solver_elapsed_s: float | None = Field(default=None, ge=0.0)
    independent_check_passed: bool = False
    deltas: list[DesignDelta] = Field(default_factory=list)
    replay_results: list[ReplayTraceResult] = Field(default_factory=list)
    visual_test_results: list[VisualTrialResult] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    export_restrictions: ExportRestrictions = Field(default_factory=ExportRestrictions)

    @property
    def bundle_digest(self) -> str:
        return compute_canonical_digest(self)


class DesignSnapshot(BaseModel):
    """Self-contained bundle of a StripLint design used in fixtures and API payloads."""

    model_config = ConfigDict(frozen=True)

    design_label: str = Field(min_length=1)
    revision: SourceRevision
    geometry: StripGeometry
    instances: list[Instance] = Field(default_factory=list)
    process_profile: ProcessProfile | None = None
