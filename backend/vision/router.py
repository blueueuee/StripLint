"""Controlled two-tier Gemini extraction router (Helium -> validate -> Neon -> manual)."""

from __future__ import annotations

import io
import json
import math
import re
import time
from collections import defaultdict
from collections.abc import Sequence

from PIL import Image
from pydantic import ValidationError

from backend.vision.client import GeminiVisionClient, sanitize_error_message
from backend.vision.config import VisionConfig
from backend.vision.errors import ModelOperationalError, VisionError
from backend.vision.geometry import polygon_iou
from backend.vision.prompts import (
    EXTRACTION_SYSTEM_INSTRUCTION,
    build_extraction_json_schema,
    build_extraction_prompt,
)
from backend.vision.types import (
    ImageMimeType,
    ModelCallResult,
    PassKind,
    RawExtractionPayload,
    RouterOutcome,
    SemanticValidationResult,
    ViewTransformSpec,
)
from backend.vision.validation import _analyze_field_consistency, validate_raw_extraction
from shared.schemas.enums import FieldType, ObservationState, PlacementPermission, ReviewState
from shared.schemas.models import Instance

_RETRYABLE_TO_NEON_KINDS: frozenset[str] = frozenset(
    {"refusal", "empty_response", "truncated_response"}
)
_NON_FALLBACK_MESSAGE_MARKERS: tuple[str, ...] = (
    "billing",
    "quota",
    "permission",
    "credential",
    "unauthorized",
    "unauthenticated",
    "api key",
    "cancel",
)
_CROP_MATCH_IOU_THRESHOLD = 0.20
_MIN_REMAINING_DEADLINE_S = 0.5
_MIN_CROP_TARGET_EXTENT_PX = 4.0

_FIELD_CRITICALITY_RANK: dict[FieldType, int] = {
    FieldType.BATCH: 0,
    FieldType.EXPIRY: 1,
    FieldType.STRENGTH: 2,
    FieldType.NAME: 3,
}
_RECOVERABLE_ISSUE_TERMS: tuple[str, ...] = (
    "glare",
    "blur",
    "crease",
    "emboss",
    "shadow",
    "obscure",
    "smudge",
    "faded",
    "wrinkle",
    "reflect",
    "fold",
    "low resolution",
    "focus",
)
_CUT_OFF_ISSUE_TERMS: tuple[str, ...] = (
    "cut off",
    "cutoff",
    "cut-off",
    "cut at",
    "clipped",
    "cropped",
    "edge-truncated",
    "edge truncated",
    "truncated at",
    "truncated",
    "strip edge",
    "border edge",
    "frame border",
    "outside strip",
    "missing outside",
    "sheared",
)


def _dedupe_issues(issues: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for issue in issues:
        cleaned = issue.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            ordered.append(cleaned)
    return ordered


_INSTANCE_PREFIX_RE = re.compile(r"^inst-[A-Za-z0-9-]+:\s*(.+)$")


def _prioritize_and_collapse_issues(issues: Sequence[str]) -> list[str]:
    """Keep ``missing_required_fields`` first and collapse repeated per-instance issue classes."""
    missing: list[str] = []
    grouped: dict[str, int] = {}
    for raw_issue in issues:
        cleaned = raw_issue.strip()
        if not cleaned:
            continue
        if cleaned.startswith("missing_required_fields"):
            if cleaned not in missing:
                missing.append(cleaned)
            continue
        match = _INSTANCE_PREFIX_RE.match(cleaned)
        body = match.group(1).strip() if match else cleaned
        grouped[body] = grouped.get(body, 0) + 1
    collapsed = [
        f"{count}× {body}" if count > 1 else body for body, count in grouped.items()
    ]
    return [*missing, *collapsed]


def _evidence_rank(instances: Sequence[Instance]) -> tuple[int, int, int]:
    """Rank validated extraction evidence by field coverage before raw box count."""
    distinct_fields = {inst.type for inst in instances}
    visible_fields = {
        inst.type
        for inst in instances
        if inst.observation_state == ObservationState.VISIBLE
    }
    return (len(distinct_fields), len(visible_fields), len(instances))


def _parse_strict_payload(
    call_result: ModelCallResult,
) -> tuple[RawExtractionPayload | None, list[str]]:
    """Strictly parse a model call's JSON output into ``RawExtractionPayload``."""
    if call_result.parsed_payload is not None:
        return call_result.parsed_payload, []

    raw_text = call_result.raw_text
    if raw_text is None or not raw_text.strip():
        return None, ["Model returned empty structured output."]

    def _reject_constant(token: str) -> None:
        raise ValueError(f"Non-finite JSON constant rejected: {token}")

    try:
        decoded = json.loads(raw_text, parse_constant=_reject_constant)
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        return None, [f"Malformed JSON output: {sanitize_error_message(str(exc))}"]

    if not isinstance(decoded, dict):
        return None, ["Structured output root must be a JSON object."]

    try:
        payload = RawExtractionPayload.model_validate(decoded)
    except ValidationError as exc:
        return None, [f"Structured output failed schema validation ({exc.error_count()} error(s))."]

    return payload, []


def _can_fallback_on_operational_error(err: ModelOperationalError) -> bool:
    """Return True strictly for content/truncation operational failures eligible for Neon retry."""
    if err.kind not in _RETRYABLE_TO_NEON_KINDS:
        return False
    lowered = str(err).lower()
    return not any(marker in lowered for marker in _NON_FALLBACK_MESSAGE_MARKERS)


def _crop_recoverability_rank(inst: Instance, validation: SemanticValidationResult) -> int:
    """Classify crop recoverability: 0=recoverable optical, 1=unknown, 2=physically missing/cut."""
    if inst.observation_state == ObservationState.ABSENT:
        return 2

    cause = validation.truncation_classifications.get(inst.instance_id)
    issue_lower = (inst.issue or "").lower()
    if cause in (
        "manufacturing_edge_truncated",
        "photo_frame_clipped",
        "dispensing_cut_truncated",
        "absent",
    ) or any(term in issue_lower for term in _CUT_OFF_ISSUE_TERMS):
        return 2

    if cause in ("glare_wrinkle_embossed", "low_resolution") or any(
        term in issue_lower for term in _RECOVERABLE_ISSUE_TERMS
    ):
        return 0
    return 1


def _has_non_degenerate_polygon(inst: Instance) -> bool:
    pts = inst.polygon.points
    if len(pts) < 3:
        return False
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    return (max(xs) - min(xs)) >= _MIN_CROP_TARGET_EXTENT_PX and (
        max(ys) - min(ys)
    ) >= _MIN_CROP_TARGET_EXTENT_PX


def _select_uncertain_instance(
    validation: SemanticValidationResult,
) -> Instance | None:
    """Deterministically rank uncertain instances and select the highest-value crop target.

    Priority (lowest tuple wins):
    1. Fields with ZERO clean ``VISIBLE`` alternatives on the strip (singleton loss risk).
    2. Field criticality: ``BATCH`` -> ``EXPIRY`` -> ``STRENGTH`` -> ``NAME``.
    3. Recoverability: optical glare/blur/crease (0) -> unknown (1) -> physically cut off (2).
    4. Stable source index order.

    Returns ``None`` when every eligible uncertain candidate is a redundant factory-cut
    ``NAME`` repeat (at least one clean ``VISIBLE`` ``NAME`` already exists), saving the call.
    """
    uncertain_ids = set(validation.uncertain_instance_ids)
    visible_counts: dict[FieldType, int] = defaultdict(int)
    for inst in validation.instances:
        if (
            inst.observation_state == ObservationState.VISIBLE
            and inst.raw is not None
            and inst.raw.strip()
            and inst.review_state not in (ReviewState.REJECTED, ReviewState.BLOCKED_CONFLICT)
            and inst.instance_id not in uncertain_ids
        ):
            visible_counts[inst.type] += 1

    ranked: list[tuple[tuple[int, int, int, int], Instance, int]] = []
    for idx, inst in enumerate(validation.instances):
        is_uncertain = inst.instance_id in uncertain_ids or inst.observation_state in (
            ObservationState.UNREADABLE,
            ObservationState.PARTIAL,
        )
        if not is_uncertain or not _has_non_degenerate_polygon(inst):
            continue

        recoverability = _crop_recoverability_rank(inst, validation)
        no_visible_alt = 0 if visible_counts[inst.type] == 0 else 1
        criticality = _FIELD_CRITICALITY_RANK.get(inst.type, 9)
        ranked.append(((no_visible_alt, criticality, recoverability, idx), inst, recoverability))

    if not ranked:
        return None

    # Save the crop budget when every uncertain candidate is a redundant cut-edge NAME repeat.
    if all(
        inst.type == FieldType.NAME and visible_counts[FieldType.NAME] >= 1 and rec == 2
        for _, inst, rec in ranked
    ):
        return None

    ranked.sort(key=lambda item: item[0])
    return ranked[0][1]


def _build_targeted_crop(
    image_bytes: bytes,
    mime_type: ImageMimeType,
    view_spec: ViewTransformSpec,
    target: Instance,
) -> tuple[str, bytes, ViewTransformSpec] | None:
    """Crop an uncertain target instance from the rectified view with exact coordinate bookkeeping."""
    if not view_spec.view_is_rectified:
        return None

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb_img = img.convert("RGB")
            img_w, img_h = rgb_img.size

            xs = [p.x for p in target.polygon.points]
            ys = [p.y for p in target.polygon.points]
            # Forward map rectified foil coords -> current model view pixel coords
            vx0 = (min(xs) - view_spec.crop_x) * view_spec.scale_x + view_spec.pad_left
            vy0 = (min(ys) - view_spec.crop_y) * view_spec.scale_y + view_spec.pad_top
            vx1 = (max(xs) - view_spec.crop_x) * view_spec.scale_x + view_spec.pad_left
            vy1 = (max(ys) - view_spec.crop_y) * view_spec.scale_y + view_spec.pad_top

            content_left = view_spec.pad_left
            content_top = view_spec.pad_top
            content_right = max(content_left, img_w - view_spec.pad_right)
            content_bottom = max(content_top, img_h - view_spec.pad_bottom)

            box_w = max(1.0, vx1 - vx0)
            box_h = max(1.0, vy1 - vy0)
            pad_x = max(12.0, 0.15 * box_w)
            pad_y = max(12.0, 0.15 * box_h)

            px0 = max(math.floor(content_left), math.floor(vx0 - pad_x))
            py0 = max(math.floor(content_top), math.floor(vy0 - pad_y))
            px1 = min(math.ceil(content_right), math.ceil(vx1 + pad_x))
            py1 = min(math.ceil(content_bottom), math.ceil(vy1 + pad_y))

            crop_w = px1 - px0
            crop_h = py1 - py0
            if crop_w < 4 or crop_h < 4:
                return None

            cropped = rgb_img.crop((px0, py0, px1, py1))
            out_buf = io.BytesIO()
            fmt = "JPEG" if mime_type == "image/jpeg" else "PNG"
            cropped.save(out_buf, format=fmt)
            crop_bytes = out_buf.getvalue()
    except (OSError, ValueError, Image.UnidentifiedImageError):
        return None

    crop_id = f"crop-{target.instance_id}"
    rect_crop_x = view_spec.crop_x + (px0 - view_spec.pad_left) / view_spec.scale_x
    rect_crop_y = view_spec.crop_y + (py0 - view_spec.pad_top) / view_spec.scale_y
    crop_view_spec = ViewTransformSpec(
        view_id=crop_id,
        view_width=crop_w,
        view_height=crop_h,
        rectified_width=view_spec.rectified_width,
        rectified_height=view_spec.rectified_height,
        crop_x=max(0.0, rect_crop_x),
        crop_y=max(0.0, rect_crop_y),
        scale_x=view_spec.scale_x,
        scale_y=view_spec.scale_y,
        view_is_rectified=True,
    )
    return crop_id, crop_bytes, crop_view_spec


def _polygon_centroid_inside_bbox(candidate: Instance, target: Instance) -> bool:
    c_xs = [p.x for p in candidate.polygon.points]
    c_ys = [p.y for p in candidate.polygon.points]
    cx = sum(c_xs) / len(c_xs)
    cy = sum(c_ys) / len(c_ys)
    t_xs = [p.x for p in target.polygon.points]
    t_ys = [p.y for p in target.polygon.points]
    return min(t_xs) <= cx <= max(t_xs) and min(t_ys) <= cy <= max(t_ys)


def _reconcile_crop_result(
    existing_instances: Sequence[Instance],
    target: Instance,
    crop_id: str,
    crop_validation: SemanticValidationResult | None,
) -> tuple[list[Instance], bool]:
    """Attach targeted crop evidence ONLY to ``target`` without merging distinct repeats.

    Returns ``(updated_instances, target_resolved)``.
    """
    best_match: Instance | None = None
    best_iou = -1.0

    crop_allowed = (
        crop_validation is not None
        and not crop_validation.prompt_injection_detected
        and not crop_validation.blockers
    )
    uncertain_crop_ids = set(crop_validation.uncertain_instance_ids) if crop_validation else set()

    if crop_allowed and crop_validation is not None:
        for cand in crop_validation.instances:
            if cand.type != target.type:
                continue
            if cand.instance_id in uncertain_crop_ids:
                continue
            iou = polygon_iou(cand.polygon, target.polygon)
            if iou < _CROP_MATCH_IOU_THRESHOLD and not _polygon_centroid_inside_bbox(cand, target):
                continue
            # Guard against colliding with a DIFFERENT already-valid instance
            collides_other = False
            for other in existing_instances:
                if other.instance_id == target.instance_id:
                    continue
                if other.type == cand.type and polygon_iou(cand.polygon, other.polygon) >= 0.5:
                    collides_other = True
                    break
            if collides_other:
                continue
            if iou > best_iou:
                best_iou = iou
                best_match = cand

    target_resolved = False
    updated: list[Instance] = []
    for inst in existing_instances:
        if inst.instance_id != target.instance_id:
            updated.append(inst)
            continue

        if (
            best_match is not None
            and best_match.observation_state == ObservationState.VISIBLE
            and best_match.raw is not None
        ):
            updated.append(
                best_match.model_copy(
                    update={
                        "instance_id": target.instance_id,
                        "view_id": target.view_id,
                        "raw_box_2d": target.raw_box_2d,
                        "crop_ref": crop_id,
                        "review_state": ReviewState.UNREVIEWED,
                        "permission": PlacementPermission.LOCKED,
                        "original_raw": (
                            target.original_raw
                            if target.original_raw is not None
                            else best_match.raw
                        ),
                    }
                )
            )
            target_resolved = True
        else:
            # Keep original uncertain observation and attach crop_ref for manual reviewer
            updated.append(inst.model_copy(update={"crop_ref": crop_id}))

    return updated, target_resolved


class ExtractionRouter:
    """Bounded two-tier Gemini perception router with deterministic validation gating.

    Routing order:
    1. Pass 1: ``config.first_pass_model`` (``gemini-helium``), max 1 call.
    2. Strict JSON parse + deterministic ``validate_raw_extraction``.
    3. Pass 2 (optional): at most 1 corrective retry with ``config.fallback_model``
       (``gemini-4-neon``) when validation fails or on ``refusal``/``empty_response``/
       ``truncated_response`` (never on auth, permission, quota, billing, cancellation,
       or timeout).
    4. Optional targeted crop pass: at most 1 crop on the highest-priority uncertain
       instance with exact ``ViewTransformSpec`` offset bookkeeping, never merging
       distinct repeats. After a Pass 2 ``timeout``, bounded recovery uses
       ``first_pass_model`` (``gemini-helium``) when deadline and call budget permit.
    """

    def __init__(
        self,
        client: GeminiVisionClient,
        config: VisionConfig | None = None,
    ) -> None:
        self._client = client
        self._config = config or VisionConfig()

    def _compute_pass_timeout(self, pass_kind: PassKind, deadline: float) -> float | None:
        remaining = deadline - time.monotonic()
        if remaining <= _MIN_REMAINING_DEADLINE_S:
            return None
        return min(self._config.effective_timeout_for_pass(pass_kind), remaining)

    def _invoke_client(
        self,
        *,
        model_id: str,
        image_bytes: bytes,
        mime_type: ImageMimeType,
        view_id: str,
        pass_kind: PassKind,
        prompt: str,
        response_schema: dict[str, object],
        thinking_level: str,
        timeout_s: float,
        calls: list[ModelCallResult],
    ) -> tuple[ModelCallResult | None, ModelOperationalError | None]:
        secrets = (self._config.get_api_key_value(),) if self._config.get_api_key_value() else ()
        try:
            result = self._client.extract_view(
                model_id=model_id,
                image_bytes=image_bytes,
                mime_type=mime_type,
                view_id=view_id,
                pass_kind=pass_kind,
                system_instruction=EXTRACTION_SYSTEM_INSTRUCTION,
                prompt=prompt,
                response_schema=response_schema,
                thinking_level=thinking_level,
                media_resolution=self._config.media_resolution,
                timeout_s=timeout_s,
            )
        except ModelOperationalError as exc:
            safe_msg = sanitize_error_message(str(exc), secrets=secrets)
            safe_err = ModelOperationalError(
                safe_msg,
                kind=exc.kind,
                http_status_hint=exc.http_status_hint,
                retryable=exc.retryable,
            )
            calls.append(
                ModelCallResult(
                    model_id=model_id,
                    view_id=view_id,
                    pass_kind=pass_kind,
                    status="failed",
                    error_kind=safe_err.kind,
                    error_message=safe_msg,
                )
            )
            return None, safe_err
        except VisionError as exc:
            safe_msg = sanitize_error_message(str(exc), secrets=secrets)
            safe_err = ModelOperationalError(safe_msg, kind="api_error", retryable=False)
            calls.append(
                ModelCallResult(
                    model_id=model_id,
                    view_id=view_id,
                    pass_kind=pass_kind,
                    status="failed",
                    error_kind=safe_err.kind,
                    error_message=safe_msg,
                )
            )
            return None, safe_err

        calls.append(result)
        return result, None

    def run(
        self,
        image_bytes: bytes,
        mime_type: ImageMimeType,
        view_spec: ViewTransformSpec,
        *,
        allow_fallback_neon: bool = True,
        enable_targeted_crop: bool = True,
    ) -> RouterOutcome:
        """Execute bounded extraction and deterministic validation for one view."""
        deadline = time.monotonic() + self._config.total_extract_deadline_s
        response_schema = build_extraction_json_schema()
        allowed_views = frozenset({view_spec.view_id})
        max_total_calls = self._config.max_total_calls_per_extract

        calls: list[ModelCallResult] = []
        crop_refs: dict[str, bytes] = {}
        unresolved_issues: list[str] = []

        # ------------------------------------------------------------------
        # Pass 1: gemini-helium (max 1 call per view)
        # ------------------------------------------------------------------
        pass1_timeout = self._compute_pass_timeout("first_pass", deadline)
        if pass1_timeout is None:
            return RouterOutcome(
                instances=[],
                model_used=self._config.first_pass_model,
                fallback_triggered=False,
                targeted_crop_used=False,
                unresolved_issues=["Total extraction deadline exhausted before Pass 1."],
                manual_review_required=True,
                calls=calls,
                crop_refs={},
            )

        pass1_prompt = build_extraction_prompt(view_spec.view_id, pass_kind="first_pass")
        pass1_call, pass1_err = self._invoke_client(
            model_id=self._config.first_pass_model,
            image_bytes=image_bytes,
            mime_type=mime_type,
            view_id=view_spec.view_id,
            pass_kind="first_pass",
            prompt=pass1_prompt,
            response_schema=response_schema,
            thinking_level=self._config.first_pass_thinking_level,
            timeout_s=pass1_timeout,
            calls=calls,
        )

        pass1_validation: SemanticValidationResult | None = None
        pass1_issues: list[str] = []
        need_neon = False

        if pass1_err is not None:
            issue_line = f"Pass 1 operational error ({pass1_err.kind}): {pass1_err}"
            if not _can_fallback_on_operational_error(pass1_err):
                return RouterOutcome(
                    instances=[],
                    model_used=self._config.first_pass_model,
                    fallback_triggered=False,
                    targeted_crop_used=False,
                    unresolved_issues=[issue_line],
                    manual_review_required=True,
                    calls=calls,
                    crop_refs={},
                )
            pass1_issues.append(issue_line)
            need_neon = True
        elif pass1_call is not None:
            payload1, parse_errors1 = _parse_strict_payload(pass1_call)
            if payload1 is None:
                pass1_issues.extend(parse_errors1)
                need_neon = True
            else:
                pass1_validation = validate_raw_extraction(
                    payload1,
                    view_spec,
                    allowed_views,
                    config=self._config,
                    seed_prefix="inst-p1",
                )
                missing_fields = [
                    ft.value
                    for ft in FieldType
                    if not any(i.type == ft for i in pass1_validation.instances)
                ]
                if missing_fields:
                    pass1_issues.append(
                        f"missing_required_fields: Pass 1 returned zero occurrences for "
                        f"{', '.join(missing_fields)}; carefully re-scan 90-degree "
                        "rotated/vertical foil margins for BATCH/EXPIRY and small-print "
                        "composition blocks or headings for STRENGTH"
                    )
                pass1_issues.extend(pass1_validation.blockers)
                pass1_issues.extend(pass1_validation.issues)
                pass1_issues.extend(pass1_validation.name_alias_warnings)
                need_neon = (
                    pass1_validation.needs_fallback
                    or bool(pass1_validation.blockers)
                    or (not pass1_validation.instances)
                    or bool(missing_fields)
                )

        active_validation: SemanticValidationResult | None = pass1_validation
        model_used = self._config.first_pass_model
        fallback_triggered = False
        allow_crop_after_pass2 = True
        pass2_timed_out = False

        # ------------------------------------------------------------------
        # Pass 2: gemini-4-neon corrective retry (at most 1 retry, budget & deadline permitting)
        # ------------------------------------------------------------------
        if (
            need_neon
            and allow_fallback_neon
            and self._config.max_corrective_retries >= 1
            and len(calls) < max_total_calls
        ):
            pass2_timeout = self._compute_pass_timeout("neon_retry", deadline)
            if pass2_timeout is None:
                unresolved_issues.extend(pass1_issues)
                unresolved_issues.append(
                    "Total extraction deadline exhausted before Pass 2 fallback retry."
                )
                allow_crop_after_pass2 = False
            else:
                fallback_triggered = True
                pass2_issues_to_fix = _prioritize_and_collapse_issues(pass1_issues)
                pass2_prompt = build_extraction_prompt(
                    view_spec.view_id,
                    pass_kind="neon_retry",
                    issues_to_fix=pass2_issues_to_fix,
                )
                pass2_call, pass2_err = self._invoke_client(
                    model_id=self._config.fallback_model,
                    image_bytes=image_bytes,
                    mime_type=mime_type,
                    view_id=view_spec.view_id,
                    pass_kind="neon_retry",
                    prompt=pass2_prompt,
                    response_schema=response_schema,
                    thinking_level=self._config.fallback_thinking_level,
                    timeout_s=pass2_timeout,
                    calls=calls,
                )

                if pass2_err is not None:
                    # Only a Pass 2 timeout may proceed to a bounded fast Helium crop;
                    # credentials, permission, quota, billing, cancellation, or refusal never crop.
                    pass2_timed_out = pass2_err.kind == "timeout"
                    allow_crop_after_pass2 = pass2_timed_out
                    unresolved_issues.extend(pass1_issues)
                    unresolved_issues.append(
                        f"Pass 2 operational error ({pass2_err.kind}): {pass2_err}"
                    )
                    if active_validation is None:
                        model_used = self._config.fallback_model
                elif pass2_call is not None:
                    payload2, parse_errors2 = _parse_strict_payload(pass2_call)
                    if payload2 is None:
                        unresolved_issues.extend(pass1_issues)
                        unresolved_issues.extend(parse_errors2)
                        if active_validation is None or not active_validation.instances:
                            model_used = self._config.fallback_model
                    else:
                        pass2_validation = validate_raw_extraction(
                            payload2,
                            view_spec,
                            allowed_views,
                            config=self._config,
                            seed_prefix="inst-p2",
                        )
                        if (
                            pass2_validation.valid
                            and not pass2_validation.needs_fallback
                            and bool(pass2_validation.instances)
                        ):
                            active_validation = pass2_validation
                            model_used = self._config.fallback_model
                            unresolved_issues = [
                                *pass2_validation.issues,
                                *pass2_validation.name_alias_warnings,
                            ]
                        else:
                            # Choose the richer valid-evidence set and emit matching issue IDs
                            p1_rank = (
                                _evidence_rank(pass1_validation.instances)
                                if pass1_validation
                                else (0, 0, 0)
                            )
                            p2_rank = _evidence_rank(pass2_validation.instances)
                            if (p2_rank >= p1_rank and p2_rank[2] > 0) or pass1_validation is None:
                                active_validation = pass2_validation
                                model_used = self._config.fallback_model
                                unresolved_issues.extend(pass2_validation.blockers)
                                unresolved_issues.extend(pass2_validation.issues)
                                unresolved_issues.extend(pass2_validation.name_alias_warnings)
                                if not unresolved_issues:
                                    unresolved_issues.extend(pass1_issues)
                            else:
                                # Keep Pass 1's richer instances AND Pass 1's matching issue IDs
                                unresolved_issues.extend(pass1_validation.blockers)
                                unresolved_issues.extend(pass1_validation.issues)
                                unresolved_issues.extend(pass1_validation.name_alias_warnings)
                                if not unresolved_issues:
                                    unresolved_issues.extend(pass2_validation.blockers)
                                    unresolved_issues.extend(pass2_validation.issues)
                                    unresolved_issues.extend(pass2_validation.name_alias_warnings)
        else:
            unresolved_issues.extend(pass1_issues)

        instances: list[Instance] = (
            list(active_validation.instances) if active_validation is not None else []
        )
        remaining_uncertain_ids: set[str] = set()
        if active_validation is not None:
            remaining_uncertain_ids.update(active_validation.uncertain_instance_ids)
            for inst in instances:
                if inst.observation_state in (
                    ObservationState.UNREADABLE,
                    ObservationState.PARTIAL,
                ):
                    remaining_uncertain_ids.add(inst.instance_id)

        # ------------------------------------------------------------------
        # Optional Pass 3: Targeted crop (at most 1 per design, budget & deadline permitting)
        # ------------------------------------------------------------------
        targeted_crop_used = False
        crop_validation_clean = False
        target_resolved = False
        cropped_target_id: str | None = None
        if (
            enable_targeted_crop
            and allow_crop_after_pass2
            and self._config.max_targeted_crop_passes >= 1
            and len(calls) < max_total_calls
            and active_validation is not None
        ):
            target_inst = _select_uncertain_instance(active_validation)
            if target_inst is not None:
                crop_timeout = self._compute_pass_timeout("targeted_crop", deadline)
                if crop_timeout is None:
                    unresolved_issues.append(
                        "Total extraction deadline exhausted before Pass 3 targeted crop."
                    )
                else:
                    crop_bundle = _build_targeted_crop(
                        image_bytes, mime_type, view_spec, target_inst
                    )
                    if crop_bundle is not None:
                        crop_id, crop_bytes, crop_view_spec = crop_bundle
                        crop_refs[crop_id] = crop_bytes
                        targeted_crop_used = True
                        cropped_target_id = target_inst.instance_id

                        # Route Pass 3 targeted crops to the fast first-pass model at low thinking.
                        crop_model = self._config.first_pass_model
                        crop_thinking = "low"
                        crop_hint = (
                            f"Field type hint: {target_inst.type.value}; "
                            f"previous observation was {target_inst.observation_state.value}"
                        )
                        crop_prompt = build_extraction_prompt(
                            crop_id,
                            pass_kind="targeted_crop",
                            crop_hint=crop_hint,
                        )
                        crop_call, crop_err = self._invoke_client(
                            model_id=crop_model,
                            image_bytes=crop_bytes,
                            mime_type=mime_type,
                            view_id=crop_id,
                            pass_kind="targeted_crop",
                            prompt=crop_prompt,
                            response_schema=response_schema,
                            thinking_level=crop_thinking,
                            timeout_s=crop_timeout,
                            calls=calls,
                        )

                        crop_validation: SemanticValidationResult | None = None
                        if crop_err is not None:
                            unresolved_issues.append(
                                f"Targeted crop operational error ({crop_err.kind}): {crop_err}"
                            )
                        elif crop_call is not None:
                            crop_payload, crop_parse_errors = _parse_strict_payload(crop_call)
                            if crop_payload is None:
                                unresolved_issues.extend(crop_parse_errors)
                            else:
                                crop_validation = validate_raw_extraction(
                                    crop_payload,
                                    crop_view_spec,
                                    frozenset({crop_id}),
                                    config=self._config,
                                    seed_prefix="inst-crop",
                                )
                                unresolved_issues.extend(crop_validation.blockers)
                                unresolved_issues.extend(crop_validation.issues)
                                crop_validation_clean = (
                                    crop_validation.valid
                                    and not crop_validation.blockers
                                    and not crop_validation.issues
                                    and not crop_validation.prompt_injection_detected
                                    and not crop_validation.needs_fallback
                                )

                        instances, target_resolved = _reconcile_crop_result(
                            instances,
                            target_inst,
                            crop_id,
                            crop_validation,
                        )
                        if target_resolved:
                            remaining_uncertain_ids.discard(target_inst.instance_id)

        (
            post_crop_contradictions,
            post_crop_blockers,
            post_crop_alias_warnings,
        ) = _analyze_field_consistency(instances)
        unresolved_issues.extend(post_crop_blockers)
        unresolved_issues.extend(post_crop_alias_warnings)

        # ------------------------------------------------------------------
        # Honest manual-review determination
        # ------------------------------------------------------------------
        missing_visible_fields = [
            ft.value
            for ft in FieldType
            if not any(
                inst.type == ft and inst.observation_state == ObservationState.VISIBLE
                for inst in instances
            )
        ]
        if missing_visible_fields:
            unresolved_issues.append(
                "missing_required_fields: Final extraction has zero visible occurrences for "
                f"{', '.join(missing_visible_fields)}."
            )

        deduped_issues = _dedupe_issues(unresolved_issues)
        has_alias_warnings = (
            active_validation is not None and bool(active_validation.name_alias_warnings)
        ) or bool(post_crop_alias_warnings)
        has_blockers = (
            active_validation is None
            or bool(active_validation.blockers)
            or bool(post_crop_contradictions)
        )
        still_invalid = active_validation is None or not active_validation.valid
        still_needs_fallback = active_validation is None or active_validation.needs_fallback
        has_uncertain = bool(remaining_uncertain_ids)

        # Check whether targeted crop resolved the ONLY uncertainty with zero non-target issues.
        non_target_issues = [
            issue
            for issue in deduped_issues
            if cropped_target_id is None or cropped_target_id not in issue
        ]
        if (
            targeted_crop_used
            and target_resolved
            and crop_validation_clean
            and active_validation is not None
            and not active_validation.blockers
            and active_validation.dropped_count == 0
            and not active_validation.contradictory_fields
            and not active_validation.duplicate_pairs
            and not active_validation.prompt_injection_detected
            and not has_alias_warnings
            and not post_crop_contradictions
            and not has_uncertain
            and not missing_visible_fields
            and not non_target_issues
        ):
            manual_review_required = False
            deduped_issues = []
        else:
            manual_review_required = (
                has_blockers
                or still_invalid
                or still_needs_fallback
                or has_uncertain
                or has_alias_warnings
                or bool(missing_visible_fields)
                or bool(deduped_issues)
                or (not instances)
            )

        return RouterOutcome(
            instances=instances,
            model_used=model_used,
            fallback_triggered=fallback_triggered,
            targeted_crop_used=targeted_crop_used,
            unresolved_issues=deduped_issues,
            manual_review_required=manual_review_required,
            calls=calls,
            crop_refs=crop_refs,
        )
