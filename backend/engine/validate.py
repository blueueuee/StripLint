from __future__ import annotations

from backend.engine.containment import MasterContradictionError, check_master_consistency
from backend.engine.topology import TopologyValidationError, build_cell_graph
from shared.schemas import (
    EvidenceLevel,
    ReviewState,
    ValidateRequest,
    ValidateResponse,
    allowed_operations,
)

_ALL_POSSIBLE_OPS = (
    "extract",
    "validate",
    "audit",
    "replay",
    "illustrative_optimize",
    "illustrative_budget",
    "optimize_process",
    "physical_budget",
    "visual_test",
    "export_photo_audit",
    "export_simulation",
    "export_engineering_comparison",
)


def validate_design(request: ValidateRequest) -> ValidateResponse:
    """Validate revision, geometry, master consistency, and permitted evidence level (Report pp. 23, 30)."""
    blockers: list[str] = []
    geometry_errors: list[str] = []

    try:
        build_cell_graph(request.geometry)
    except TopologyValidationError as exc:
        geometry_errors.append(str(exc))

    try:
        check_master_consistency(request.instances)
    except MasterContradictionError as exc:
        blockers.append(str(exc))

    for inst in request.instances:
        if inst.review_state == ReviewState.BLOCKED_CONFLICT:
            blockers.append(f"Instance {inst.instance_id!r} has unresolved BLOCKED_CONFLICT state")

    scale_lower = request.revision.scale_evidence.lower()
    scale_calibrated = request.revision.unit in ("mm", "um") and not any(
        tok in scale_lower for tok in ("uncalibrated", "not calibrated", "no scale", "unknown")
    )

    all_confirmed = bool(request.instances) and all(
        i.review_state in (ReviewState.CONFIRMED, ReviewState.EDITED, ReviewState.REJECTED)
        for i in request.instances
    )

    if scale_calibrated and request.process_profile is not None and all_confirmed:
        computed_cap = EvidenceLevel.ENGINEERING_EVALUATION
    elif scale_calibrated and request.process_profile is not None:
        computed_cap = EvidenceLevel.DESIGN_SIMULATION
    else:
        computed_cap = EvidenceLevel.PHOTO_AUDIT

    # Never upgrade beyond the revision's declared evidence_level without a new revision
    level_rank = {
        EvidenceLevel.PHOTO_AUDIT: 0,
        EvidenceLevel.DESIGN_SIMULATION: 1,
        EvidenceLevel.ENGINEERING_EVALUATION: 2,
    }
    effective_level = (
        request.revision.evidence_level
        if level_rank[request.revision.evidence_level] <= level_rank[computed_cap]
        else computed_cap
    )

    permitted = sorted(allowed_operations(effective_level))
    withheld: dict[str, str] = {}
    for op in _ALL_POSSIBLE_OPS:
        if op not in permitted:
            if not scale_calibrated or request.process_profile is None:
                withheld[op] = "Requires calibrated physical scale and a declared ProcessProfile"
            elif not all_confirmed:
                withheld[op] = "Requires full reviewer confirmation of all extracted instances"
            else:
                withheld[op] = f"Not permitted at evidence level {effective_level.value}"

    valid = len(blockers) == 0 and len(geometry_errors) == 0
    return ValidateResponse(
        valid=valid,
        blockers=blockers,
        geometry_errors=geometry_errors,
        scale_calibrated=scale_calibrated,
        allowed_evidence_level=effective_level,
        permitted_operations=permitted,
        withheld_reasons=withheld,
        revision_digest=request.revision.revision_digest,
    )
