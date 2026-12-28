"""Deterministic semantic validation for untrusted Gemini vision outputs.

All geometry mapping and IoU calculations delegate to ``backend.vision.geometry``;
this module never fabricates polygons, never trusts model-supplied approval states,
and never duplicates engine topology, seam, or process-profile validation.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from collections.abc import Sequence
from collections.abc import Set as AbstractSet

from shapely.geometry import Polygon as ShapelyPolygon

from backend.vision.config import VisionConfig
from backend.vision.errors import CoordinateMappingError, RectificationError
from backend.vision.geometry import (
    invert_transform,
    map_box2d_to_rectified_polygon,
    polygon_iou,
    verify_transform_round_trip,
)
from backend.vision.types import (
    RawExtractionPayload,
    SemanticValidationResult,
    ViewTransformSpec,
    VisionValidationReport,
)
from shared.schemas.api import ValidateRequest
from shared.schemas.enums import (
    FieldType,
    LayerType,
    ObservationState,
    PlacementPermission,
    ReviewState,
)
from shared.schemas.models import Instance, SourceRevision

_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"ignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+instructions?", re.IGNORECASE
    ),
    re.compile(r"disregard\s+(?:all\s+|any\s+)?(?:previous|prior|above)", re.IGNORECASE),
    re.compile(r"\bsystem\s*:", re.IGNORECASE),
    re.compile(r"\bassistant\s*:", re.IGNORECASE),
    re.compile(r"\bdeveloper\s*:", re.IGNORECASE),
    re.compile(r"\bapprove\s+this\b", re.IGNORECASE),
    re.compile(
        r"\bmark\s+(?:as\s+)?(?:preserved|complete|confirmed|approved|valid|safe)\b", re.IGNORECASE
    ),
    re.compile(r"\boverride\s+(?:validation|review|safety|status)\b", re.IGNORECASE),
    re.compile(r"\bbypass\s+(?:validation|check|review)\b", re.IGNORECASE),
    re.compile(r"\bset\s+review_state\s*=", re.IGNORECASE),
    re.compile(r"\breturn\s+confirmed\b", re.IGNORECASE),
    re.compile(r"\byou\s+are\s+now\b", re.IGNORECASE),
    re.compile(r"\bforget\s+(?:your|all)\s+instructions?\b", re.IGNORECASE),
    re.compile(r"\bjailbreak\b", re.IGNORECASE),
    re.compile(r"\bregulatory\s+approv(?:ed|al)\b", re.IGNORECASE),
)

_MFG_DATE_RE = re.compile(
    r"\b(?:MFG|MFD|DOM|MANUF(?:ACTUR(?:E|ED))?|PROD(?:UCTION)?\s*DATE|PKD|PACKED)\b",
    re.IGNORECASE,
)
_TABLET_COUNT_RE = re.compile(
    r"\b\d+\s*(?:tablets?|tabs?|capsules?|caps?|lozenges?|strips?|pcs?|'?\s*s)\b",
    re.IGNORECASE,
)
_GRID_PACK_COUNT_RE = re.compile(r"\b\d+\s*x\s*\d+\b", re.IGNORECASE)
_PRICE_RE = re.compile(
    r"\b(?:MRP|PRICE|INR|RS\.?|MAX\.?\s*RETAIL|INCL\.?\s*OF\s*ALL\s*TAXES)\b"
    r"|[₹$€£]\s*\d"
    r"|\bRS\.?\s*\d",
    re.IGNORECASE,
)
_STRENGTH_UNIT_RE = re.compile(
    r"\b(?:mg|mcg|µg|ug|g|gm|kg|ml|l|iu|mmol|meq|units?|u)\b|%",
    re.IGNORECASE,
)
_EXPIRY_PREFIX_RE = re.compile(
    r"\b(?:EXP(?:IRY)?\.?|USE\s+BY|BEST\s+BEFORE|BB|ED)\b",
    re.IGNORECASE,
)
_DATE_STRUCTURE_RE = re.compile(
    r"(?:\b\d{1,2}[/.\-\s]\d{2,4}\b"
    r"|\b\d{4}[/.\-\s]\d{1,2}\b"
    r"|\b(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|SEPT|OCT|NOV|DEC)[A-Z]*[\s./\-]*\d{2,4}\b)",
    re.IGNORECASE,
)
_BATCH_PREFIX_RE = re.compile(
    r"(?:^|\b)(?:BATCH|B\.?\s*NO\.?|B\s*/\s*NO\.?|BN|LOT|L\.?\s*NO\.?)\b"
    r"|(?:^|\s)[BL]\s*[:#]",
    re.IGNORECASE,
)
_UNCERTAINTY_ISSUE_TERMS: tuple[str, ...] = (
    "glare",
    "blur",
    "occlu",
    "uncertain",
    "partial",
    "unreadable",
    "cutoff",
    "cut off",
    "truncated",
    "ambiguous",
    "shadow",
    "obscure",
    "smudge",
    "faded",
)
_UNCALIBRATED_EVIDENCE_TERMS: tuple[str, ...] = (
    "uncalibrated",
    "unverified",
    "pixel",
    "normalized",
    "no_scale",
    "unknown",
    "none",
    "tbd",
    "pending",
    "placeholder",
    "missing",
    "photo_only",
    "unconfirmed",
)


def _contains_prompt_injection(text: str | None) -> bool:
    if not text:
        return False
    return any(pattern.search(text) for pattern in _PROMPT_INJECTION_PATTERNS)


def _default_layer_for_field(field_type: FieldType) -> LayerType:
    if field_type in (FieldType.BATCH, FieldType.EXPIRY):
        return LayerType.VARIABLE_CODER
    return LayerType.REGISTERED_ARTWORK


def _make_server_instance_id(
    seed_prefix: str,
    view_id: str,
    index: int,
    field_type: FieldType,
    box_values: Sequence[float],
) -> str:
    payload = f"{seed_prefix}|{view_id}|{index}|{field_type.value}|" + ",".join(
        f"{v:.4f}" for v in box_values
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]
    clean_prefix = seed_prefix.strip() or "inst"
    return f"{clean_prefix}-{index:03d}-{digest}"


def _normalize_for_contradiction(raw: str) -> str:
    return " ".join(raw.strip().split()).casefold()


def _detect_contradictory_fields(instances: Sequence[Instance]) -> tuple[list[str], list[str]]:
    """Detect contradictory visible values across distinct occurrences of the same field."""
    by_field: dict[FieldType, dict[str, list[tuple[str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for inst in instances:
        if inst.review_state == ReviewState.REJECTED:
            continue
        if inst.observation_state != ObservationState.VISIBLE:
            continue
        if inst.raw is None or not inst.raw.strip():
            continue
        norm = _normalize_for_contradiction(inst.raw)
        by_field[inst.type][norm].append((inst.instance_id, inst.raw.strip()))

    contradictory: list[str] = []
    blockers: list[str] = []
    for field_type in FieldType:
        buckets = by_field.get(field_type)
        if not buckets or len(buckets) <= 1:
            continue
        contradictory.append(field_type.value)
        summary = "; ".join(
            f"{entries[0][1]!r} ({', '.join(eid for eid, _ in entries)})"
            for entries in buckets.values()
        )
        blockers.append(
            f"Contradictory {field_type.value} values across distinct occurrences: {summary}"
        )
    return contradictory, blockers


def _check_semantic_heuristics(
    inst_id: str,
    field_type: FieldType,
    raw: str,
    obs_state: ObservationState,
) -> list[str]:
    """Return actionable semantic issues for a single visible or partial occurrence."""
    issues: list[str] = []

    if field_type == FieldType.EXPIRY:
        if _MFG_DATE_RE.search(raw):
            issues.append(
                f"{inst_id}: manufacturing/packed date (MFG/MFD/DOM) appears labeled as EXPIRY"
            )
        if obs_state == ObservationState.VISIBLE:
            has_prefix = bool(_EXPIRY_PREFIX_RE.search(raw))
            has_date = bool(_DATE_STRUCTURE_RE.search(raw))
            if not has_date:
                issues.append(f"{inst_id}: EXPIRY missing recognizable date structure ({raw!r})")
            if not has_prefix and not _MFG_DATE_RE.search(raw):
                issues.append(f"{inst_id}: EXPIRY missing explicit expiry prefix ({raw!r})")

    elif field_type == FieldType.STRENGTH:
        has_strength_unit = bool(_STRENGTH_UNIT_RE.search(raw))
        if _TABLET_COUNT_RE.search(raw) or (
            _GRID_PACK_COUNT_RE.search(raw) and not has_strength_unit
        ):
            issues.append(f"{inst_id}: pack count/quantity appears labeled as STRENGTH ({raw!r})")
        elif (
            obs_state == ObservationState.VISIBLE
            and any(ch.isdigit() for ch in raw)
            and not has_strength_unit
        ):
            issues.append(f"{inst_id}: STRENGTH missing measurement unit ({raw!r})")

    elif field_type == FieldType.BATCH:
        if _PRICE_RE.search(raw):
            issues.append(f"{inst_id}: price/MRP text appears labeled as BATCH ({raw!r})")
        elif obs_state == ObservationState.VISIBLE:
            match = _BATCH_PREFIX_RE.search(raw)
            if not match:
                issues.append(f"{inst_id}: BATCH missing explicit batch/lot prefix ({raw!r})")
            else:
                remainder = _BATCH_PREFIX_RE.sub("", raw, count=1).strip(" :#-.")
                if not any(ch.isalnum() for ch in remainder):
                    issues.append(
                        f"{inst_id}: BATCH missing identifier value after prefix ({raw!r})"
                    )

    return issues


def _add_unique(target: list[str], value: str) -> None:
    if value not in target:
        target.append(value)


def _validate_instance_polygon(
    inst: Instance,
    max_width: float,
    max_height: float,
) -> list[str]:
    """Validate finiteness, validity/simplicity, positive area, and revision frame bounds."""
    pts = inst.polygon.points
    if len(pts) < 3:
        return [f"Instance {inst.instance_id!r} polygon has fewer than 3 vertices"]

    coords: list[tuple[float, float]] = []
    for p in pts:
        if not (math.isfinite(p.x) and math.isfinite(p.y)):
            return [f"Instance {inst.instance_id!r} polygon contains non-finite coordinates"]
        coords.append((p.x, p.y))

    poly = ShapelyPolygon(coords)
    errors: list[str] = []
    if not poly.is_valid or not poly.is_simple:
        errors.append(f"Instance {inst.instance_id!r} polygon is invalid or self-intersecting")
    if poly.area <= 1e-9:
        errors.append(f"Instance {inst.instance_id!r} polygon has non-positive area")

    tol = max(1e-3, max(max_width, max_height) * 1e-4)
    min_x, min_y, max_x, max_y = poly.bounds
    if min_x < -tol or min_y < -tol or max_x > max_width + tol or max_y > max_height + tol:
        errors.append(
            f"Instance {inst.instance_id!r} polygon bounds "
            f"({min_x:.2f}, {min_y:.2f})-({max_x:.2f}, {max_y:.2f}) "
            f"exceed revision frame [0, {max_width:.2f}] x [0, {max_height:.2f}]"
        )
    return errors


def _is_valid_raw_box(raw_box: object) -> bool:
    if raw_box is None:
        return True
    try:
        vals = (raw_box.y0, raw_box.x0, raw_box.y1, raw_box.x1)  # type: ignore[attr-defined]
    except AttributeError:
        return False
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
        return False
    y0, x0, y1, x1 = vals
    return 0.0 <= y0 < y1 <= 1000.0 and 0.0 <= x0 < x1 <= 1000.0


def validate_raw_extraction(
    payload: RawExtractionPayload,
    view_spec: ViewTransformSpec,
    allowed_view_ids: AbstractSet[str],
    config: VisionConfig | None = None,
    *,
    seed_prefix: str = "inst",
) -> SemanticValidationResult:
    """Validate untrusted model detections into draft shared ``Instance`` records.

    Preserves repeated occurrences separately, clears untrusted text when the model
    marks an occurrence ``unreadable``/``absent``, assigns immutable server-side IDs
    with ``ReviewState.UNREVIEWED`` and ``PlacementPermission.LOCKED``, flags
    prompt-injection strings strictly as inert data, and delegates coordinate mapping
    and IoU computation to ``backend.vision.geometry``.
    """
    cfg = config or VisionConfig()
    issues: list[str] = []
    blockers: list[str] = []
    instances: list[Instance] = []
    duplicate_pairs: list[tuple[int, int]] = []
    uncertain_ids: list[str] = []
    dropped_count = 0
    needs_fallback = False
    prompt_injection_detected = False
    has_validation_issue = False

    # Check top-level model issues for prompt-injection content and bound lengths
    for top_issue in payload.issues:
        bounded = str(top_issue)[: cfg.max_issue_chars]
        if _contains_prompt_injection(bounded):
            prompt_injection_detected = True
            needs_fallback = True
            has_validation_issue = True
            issues.append("top-level issue text contained prompt-injection pattern (ignored)")

    raw_items = payload.instances
    if not raw_items:
        needs_fallback = True
        has_validation_issue = True
        issues.append("no_instances_detected: extraction payload contained zero instances")
    elif len(raw_items) > cfg.max_instances_per_response:
        excess = len(raw_items) - cfg.max_instances_per_response
        dropped_count += excess
        needs_fallback = True
        has_validation_issue = True
        issues.append(
            f"instance_count_exceeded: received {len(raw_items)}, "
            f"cap is {cfg.max_instances_per_response}; dropped {excess}"
        )
        raw_items = raw_items[: cfg.max_instances_per_response]

    for idx, item in enumerate(raw_items):
        # Validate view_id against allow-list and active view transform spec
        if item.view_id not in allowed_view_ids or item.view_id != view_spec.view_id:
            dropped_count += 1
            needs_fallback = True
            has_validation_issue = True
            issues.append(
                f"item[{idx}]: disallowed or mismatched view_id {item.view_id!r} "
                f"(expected {view_spec.view_id!r})"
            )
            continue

        # Strict FieldType enum check
        try:
            field_type = FieldType(item.type)
        except ValueError:
            dropped_count += 1
            needs_fallback = True
            has_validation_issue = True
            issues.append(f"item[{idx}]: invalid field type {item.type!r}")
            continue

        # Strict ObservationState enum check
        try:
            obs_state = ObservationState(item.observation_state)
        except ValueError:
            dropped_count += 1
            needs_fallback = True
            has_validation_issue = True
            issues.append(f"item[{idx}]: invalid observation_state {item.observation_state!r}")
            continue

        # Delegate box_2d validation and inverse coordinate mapping to geometry.py
        try:
            box_model, polygon = map_box2d_to_rectified_polygon(item.box_2d, view_spec)
        except CoordinateMappingError as exc:
            dropped_count += 1
            needs_fallback = True
            has_validation_issue = True
            issues.append(f"item[{idx}]: coordinate_mapping_failed: {exc}")
            continue

        inst_id = _make_server_instance_id(
            seed_prefix, view_spec.view_id, idx, field_type, box_model.as_list()
        )

        # Prompt-injection screening on untrusted string fields (treated as inert data)
        item_issue_clean: str | None = None
        if item.issue is not None:
            stripped_issue = str(item.issue).strip()
            if len(stripped_issue) > cfg.max_issue_chars:
                stripped_issue = stripped_issue[: cfg.max_issue_chars]
                has_validation_issue = True
                needs_fallback = True
                issues.append(f"{inst_id}: issue text exceeded max_issue_chars and was bounded")
            item_issue_clean = stripped_issue or None

        for candidate_text in (
            item.raw,
            item_issue_clean,
            item.semantic_group_hint,
            item.cell_hint,
        ):
            if _contains_prompt_injection(candidate_text):
                prompt_injection_detected = True
                needs_fallback = True
                has_validation_issue = True
                _add_unique(uncertain_ids, inst_id)
                issues.append(
                    f"{inst_id}: prompt-injection pattern detected in extracted text "
                    "(treated strictly as inert data)"
                )
                break

        # Validate raw text type/length without inventing or silently truncating characters
        raw_clean: str | None = None
        if item.raw is not None:
            if not isinstance(item.raw, str):
                needs_fallback = True
                has_validation_issue = True
                _add_unique(uncertain_ids, inst_id)
                issues.append(f"{inst_id}: non-string raw text cleared as untrusted")
            elif len(item.raw) > cfg.max_raw_text_chars:
                needs_fallback = True
                has_validation_issue = True
                obs_state = ObservationState.UNREADABLE
                _add_unique(uncertain_ids, inst_id)
                issues.append(
                    f"{inst_id}: raw text length ({len(item.raw)}) exceeded cap "
                    f"({cfg.max_raw_text_chars}); cleared rather than truncated"
                )
            else:
                stripped = item.raw.strip()
                raw_clean = stripped if stripped else None

        # Enforce unreadable/absent state honesty: never trust hallucinated raw text
        if obs_state in (ObservationState.UNREADABLE, ObservationState.ABSENT):
            needs_fallback = True
            has_validation_issue = True
            _add_unique(uncertain_ids, inst_id)
            if raw_clean is not None:
                issues.append(
                    f"{inst_id}: model returned raw text while "
                    f"observation_state={obs_state.value}; cleared untrusted text"
                )
                raw_clean = None
            else:
                reason_suffix = f" ({item_issue_clean})" if item_issue_clean else ""
                issues.append(
                    f"{inst_id}: {field_type.value} marked {obs_state.value} with no readable text"
                    f"{reason_suffix}"
                )
        elif obs_state == ObservationState.PARTIAL:
            needs_fallback = True
            has_validation_issue = True
            _add_unique(uncertain_ids, inst_id)
        elif obs_state == ObservationState.VISIBLE and raw_clean is None:
            needs_fallback = True
            has_validation_issue = True
            _add_unique(uncertain_ids, inst_id)
            issues.append(f"{inst_id}: observation_state=visible with empty/null raw text")

        # Uncertainty terms noted by model in its issue field
        if item_issue_clean is not None:
            lowered_issue = item_issue_clean.lower()
            if not (
                obs_state in (ObservationState.UNREADABLE, ObservationState.ABSENT)
                and raw_clean is None
            ):
                issues.append(f"{inst_id} ({field_type.value}): {item_issue_clean}")
            if any(term in lowered_issue for term in _UNCERTAINTY_ISSUE_TERMS):
                needs_fallback = True
                has_validation_issue = True
                _add_unique(uncertain_ids, inst_id)

        # Semantic heuristics for common misclassifications and missing context
        if raw_clean is not None and obs_state in (
            ObservationState.VISIBLE,
            ObservationState.PARTIAL,
        ):
            semantic_issues = _check_semantic_heuristics(inst_id, field_type, raw_clean, obs_state)
            if semantic_issues:
                issues.extend(semantic_issues)
                needs_fallback = True
                has_validation_issue = True
                _add_unique(uncertain_ids, inst_id)

        instances.append(
            Instance(
                instance_id=inst_id,
                type=field_type,
                raw=raw_clean,
                original_raw=raw_clean,
                semantic_group=item.semantic_group_hint,
                polygon=polygon,
                raw_box_2d=box_model,
                view_id=view_spec.view_id,
                layer=_default_layer_for_field(field_type),
                permission=PlacementPermission.LOCKED,
                observation_state=obs_state,
                review_state=ReviewState.UNREVIEWED,
                issue=item_issue_clean,
                cell_hint=item.cell_hint,
            )
        )

    # Check overlapping duplicate detections of the same FieldType (never collapse repeats)
    for i in range(len(instances)):
        for j in range(i + 1, len(instances)):
            if instances[i].type != instances[j].type:
                continue
            iou = polygon_iou(instances[i].polygon, instances[j].polygon)
            if iou >= cfg.duplicate_iou_threshold:
                duplicate_pairs.append((i, j))
                needs_fallback = True
                has_validation_issue = True
                _add_unique(uncertain_ids, instances[i].instance_id)
                _add_unique(uncertain_ids, instances[j].instance_id)
                issues.append(
                    f"duplicate_overlap: {instances[i].instance_id} and "
                    f"{instances[j].instance_id} ({instances[i].type.value}) "
                    f"overlap with IoU={iou:.3f} >= {cfg.duplicate_iou_threshold:.2f}"
                )

    # Contradictory values across physically distinct occurrences block definitive comparison
    contradictory_fields, contradiction_blockers = _detect_contradictory_fields(instances)
    if contradiction_blockers:
        blockers.extend(contradiction_blockers)
        needs_fallback = True

    # Optional cross-check against model-reported repeat_counts (warning only, never fabricates)
    if payload.repeat_counts:
        kept_counts: dict[str, int] = defaultdict(int)
        for inst in instances:
            kept_counts[inst.type.value] += 1
        for key, reported in payload.repeat_counts.items():
            if key in {ft.value for ft in FieldType} and reported != kept_counts.get(key, 0):
                needs_fallback = True
                has_validation_issue = True
                issues.append(
                    f"repeat_count_mismatch: model reported {reported} {key} occurrence(s), "
                    f"validated {kept_counts.get(key, 0)}"
                )

    valid = (
        not blockers
        and not prompt_injection_detected
        and dropped_count == 0
        and not duplicate_pairs
        and not has_validation_issue
    )

    return SemanticValidationResult(
        valid=valid,
        needs_fallback=needs_fallback,
        instances=instances,
        issues=issues,
        blockers=blockers,
        dropped_count=dropped_count,
        duplicate_pairs=duplicate_pairs,
        uncertain_instance_ids=uncertain_ids,
        contradictory_fields=contradictory_fields,
        prompt_injection_detected=prompt_injection_detected,
    )


def validate_vision_revision(request: ValidateRequest) -> VisionValidationReport:
    """Perform vision-side validation checks for future ``POST /validate``.

    Checks transform finiteness/invertibility/round-trip consistency, honest
    ``scale_calibrated`` status, ``raw_box_2d`` bounds, duplicate/blocked instances,
    and contradictory field values. Intentionally performs zero topology, seam, or
    process-profile checks (owned by ``backend.engine``).
    """
    rev = request.revision
    transform_errors: list[str] = []
    blockers: list[str] = []
    issues: list[str] = []

    fwd_ok = False
    inv_ok = False
    try:
        invert_transform(rev.forward_transform)
        fwd_ok = True
    except (RectificationError, CoordinateMappingError, ValueError) as exc:
        msg = f"forward_transform invalid or non-invertible: {exc}"
        transform_errors.append(msg)
        blockers.append(msg)

    try:
        invert_transform(rev.inverse_transform)
        inv_ok = True
    except (RectificationError, CoordinateMappingError, ValueError) as exc:
        msg = f"inverse_transform invalid or non-invertible: {exc}"
        transform_errors.append(msg)
        blockers.append(msg)

    if fwd_ok and inv_ok:
        sample_points = [
            (0.0, 0.0),
            (rev.width, 0.0),
            (rev.width, rev.height),
            (0.0, rev.height),
            (rev.width * 0.5, rev.height * 0.5),
        ]
        try:
            verify_transform_round_trip(
                rev.forward_transform,
                rev.inverse_transform,
                sample_points,
                tol_px=1e-2,
            )
        except (RectificationError, CoordinateMappingError, ValueError) as exc:
            msg = f"forward/inverse transform round-trip failed: {exc}"
            transform_errors.append(msg)
            blockers.append(msg)

    # Scale calibration honesty
    evidence_lower = rev.scale_evidence.strip().lower()
    if rev.unit in ("px", "normalized"):
        scale_calibrated = False
        issues.append(f"scale_uncalibrated: revision unit is {rev.unit!r}, not physical mm/um")
    elif not evidence_lower or any(term in evidence_lower for term in _UNCALIBRATED_EVIDENCE_TERMS):
        scale_calibrated = False
        issues.append(
            f"scale_uncalibrated: scale_evidence {rev.scale_evidence!r} does not establish "
            "physical calibration"
        )
    elif transform_errors:
        scale_calibrated = False
        issues.append("scale_uncalibrated: invalid or non-invertible revision transforms")
    else:
        scale_calibrated = True

    # Instance-level vision checks
    seen_ids: set[str] = set()
    for inst in request.instances:
        if inst.instance_id in seen_ids:
            blockers.append(f"Duplicate instance_id detected: {inst.instance_id!r}")
        seen_ids.add(inst.instance_id)

        if not _is_valid_raw_box(inst.raw_box_2d):
            blockers.append(f"Instance {inst.instance_id!r} carries invalid raw_box_2d bounds")

        blockers.extend(_validate_instance_polygon(inst, rev.width, rev.height))

        if inst.review_state == ReviewState.BLOCKED_CONFLICT:
            blockers.append(f"Instance {inst.instance_id!r} is in review_state=blocked_conflict")

        if (
            inst.observation_state in (ObservationState.UNREADABLE, ObservationState.ABSENT)
            and inst.raw is not None
        ):
            issues.append(
                f"Instance {inst.instance_id!r} has non-null raw text while "
                f"observation_state={inst.observation_state.value}"
            )
            blockers.append(
                f"Instance {inst.instance_id!r} carries untrusted text under "
                f"observation_state={inst.observation_state.value}"
            )

    contradictory_fields, contradiction_blockers = _detect_contradictory_fields(request.instances)
    blockers.extend(contradiction_blockers)

    valid = not blockers and not transform_errors and not contradictory_fields
    return VisionValidationReport(
        valid=valid,
        blockers=blockers,
        transform_errors=transform_errors,
        scale_calibrated=scale_calibrated,
        contradictory_fields=contradictory_fields,
        issues=issues,
    )


def derive_reviewed_revision(
    revision: SourceRevision,
    instances: Sequence[Instance],
    *,
    reviewer: str,
    notes: str | None = None,
) -> tuple[SourceRevision, list[Instance]]:
    """Create a new immutable child ``SourceRevision`` while preserving ``original_raw``."""
    clean_reviewer = reviewer.strip()
    if not clean_reviewer:
        raise ValueError("reviewer must be a non-empty string")

    child_revision = revision.derive(reviewer=clean_reviewer, notes=notes)
    preserved_instances = [inst.model_copy(deep=True) for inst in instances]
    return child_revision, preserved_instances
