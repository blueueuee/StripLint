from __future__ import annotations

from enum import StrEnum


class FieldType(StrEnum):
    """Four required human-readable packaging fields (Report p. 3).

    GS1 DataMatrix / barcodes are explicitly excluded from text credit.
    """

    NAME = "NAME"
    STRENGTH = "STRENGTH"
    BATCH = "BATCH"
    EXPIRY = "EXPIRY"


class FieldOutcomeState(StrEnum):
    """Strict three-state outcome for a field on one component (Report p. 7)."""

    PRESERVED = "PRESERVED"
    MISSING = "MISSING"
    UNKNOWN = "UNKNOWN"


class MissingReason(StrEnum):
    """Required cause when a field outcome is MISSING (Report p. 7)."""

    ABSENT_ON_SOURCE = "absent_on_source"
    TRUNCATED_ON_SOURCE = "truncated_on_source"
    OUTSIDE = "outside"
    SEVERED = "severed"
    WITHIN_LOSS_BAND = "within_loss_band"


class ComponentRole(StrEnum):
    """Role of a blister-strip piece after a separation event."""

    INTACT = "intact"
    OUTGOING = "outgoing"
    STOCK = "stock"


class ComponentStatus(StrEnum):
    """Aggregate piece status derived strictly from its field outcomes (Report p. 7)."""

    COMPLETE = "COMPLETE"
    FAILED_MISSING = "FAILED_MISSING"
    UNRESOLVED_UNKNOWN = "UNRESOLVED_UNKNOWN"


class EvidenceLevel(StrEnum):
    """Permitted decision scope tied to input calibration and confirmation (Report p. 30)."""

    PHOTO_AUDIT = "photo_audit"
    DESIGN_SIMULATION = "design_simulation"
    ENGINEERING_EVALUATION = "engineering_evaluation"


class LayerType(StrEnum):
    """Physical print layer ownership (Report p. 8)."""

    REGISTERED_ARTWORK = "registered_artwork"
    VARIABLE_CODER = "variable_coder"
    REPEATING_FOIL = "repeating_foil"
    PROTECTED_FIXTURE = "protected_fixture"


class PlacementPermission(StrEnum):
    """Editability permission for an artwork object (Report p. 8). Defaults to LOCKED."""

    LOCKED = "locked"
    RESTRICTED = "restricted"
    MOVABLE = "movable"


class ObservationState(StrEnum):
    """Model or manual observation readability state (Report p. 6)."""

    VISIBLE = "visible"
    UNREADABLE = "unreadable"
    PARTIAL = "partial"
    ABSENT = "absent"


class ReviewState(StrEnum):
    """Human reviewer disposition for an Instance (Report pp. 5-7)."""

    UNREVIEWED = "unreviewed"
    CONFIRMED = "confirmed"
    EDITED = "edited"
    REJECTED = "rejected"
    BLOCKED_CONFLICT = "blocked_conflict"


class PopulationProfile(StrEnum):
    """Separation event population definition (Report p. 27)."""

    RECTANGULAR = "rectangular"
    ALL_CONNECTED = "all_connected"
    CONNECTED_STOCK = "connected_stock"
    OBSERVED = "observed"
    CUSTOM = "custom"


class ExecutionMode(StrEnum):
    """Grid-agnostic workload routing strategy (Report p. 29 & AGENTS.md Rule #7)."""

    AUTO = "auto"
    EXHAUSTIVE = "exhaustive"
    STREAMED = "streamed"
    RECTANGULAR = "rectangular"
    SAMPLED = "sampled"


class ObjectiveMode(StrEnum):
    """Optimization primary objective after baseline floor protections (Report p. 17)."""

    STABLE_JOINT = "stable_joint"
    STABLE_OUTGOING = "stable_outgoing"
    SMALL_QUANTITIES = "small_quantities"
    WEAKEST_SIZE = "weakest_size"
    WORST_SCENARIO = "worst_scenario"
    MINIMUM_BUDGET = "minimum_budget"


class SolverProofStatus(StrEnum):
    """OR-Tools CP-SAT / exact search proof status (Report p. 18)."""

    OPTIMAL = "OPTIMAL"
    FEASIBLE = "FEASIBLE"
    INFEASIBLE = "INFEASIBLE"
    UNKNOWN = "UNKNOWN"
    MODEL_INVALID = "MODEL_INVALID"


class VisualRecognitionOutcome(StrEnum):
    """Blind visual recognition classification (Report p. 19)."""

    EXACT_LOCALIZED = "exact_localized"
    WRONG = "wrong"
    ABSTAINED = "abstained"
    PARTIAL = "partial"
    MISSING = "missing"


def allowed_operations(level: EvidenceLevel) -> frozenset[str]:
    """Return permitted analysis operations for a given EvidenceLevel (Report p. 30).

    Never includes production_release or regulatory_approval at any level.
    """
    if level == EvidenceLevel.PHOTO_AUDIT:
        return frozenset({"extract", "validate", "audit", "replay", "export_photo_audit"})
    if level == EvidenceLevel.DESIGN_SIMULATION:
        return frozenset(
            {
                "extract",
                "validate",
                "audit",
                "replay",
                "illustrative_optimize",
                "illustrative_budget",
                "visual_test",
                "export_simulation",
            }
        )
    return frozenset(
        {
            "extract",
            "validate",
            "audit",
            "replay",
            "illustrative_optimize",
            "illustrative_budget",
            "optimize_process",
            "physical_budget",
            "visual_test",
            "export_engineering_comparison",
        }
    )
