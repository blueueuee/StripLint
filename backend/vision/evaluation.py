"""Exact one-to-one bipartite matching and evaluation harness for StripLint vision.

Metrics never award duplicate credit to a single prediction matching multiple repeated
ground-truth occurrences, never count unreadable assertions as accurate, and strictly
separate mocked offline smoke checks from live Gemini API runs.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from backend.vision.geometry import polygon_iou
from backend.vision.types import (
    AggregateEvalReport,
    DualLocalizationReport,
    MatchedDetection,
    RealPhotoEvalReport,
    RealPhotoRefOccurrence,
    RouterOutcome,
    SampleEvalMetrics,
    SyntheticOccurrenceGT,
    SyntheticStripManifest,
    TokenUsage,
)
from shared.schemas.enums import FieldType, ObservationState
from shared.schemas.geometry import Polygon2D
from shared.schemas.models import Instance

LocalizationTarget = Literal["slot", "glyph", "visible_glyph"]

_IOU_SCALE = 1_000_000
_DEFAULT_DESIGNS_BY_SPLIT: dict[str, list[str]] = {
    "dev": ["CG", "CH", "DG"],
    "held_out": ["CGJ", "BEG"],
}
_SPLIT_SEED_OFFSETS: dict[str, int] = {
    "dev": 0,
    "held_out": 100_000,
}


def _hungarian_max_weight(weights: list[list[int]]) -> list[tuple[int, int]]:
    """Exact O(n^3) Kuhn-Munkres algorithm maximizing sum of non-negative integer weights.

    Handles arbitrary rectangular matrices without external dependencies or float drift.
    """
    n_rows = len(weights)
    if n_rows == 0:
        return []
    n_cols = len(weights[0])
    if n_cols == 0:
        return []

    transposed = False
    if n_rows > n_cols:
        mat = [[weights[r][c] for r in range(n_rows)] for c in range(n_cols)]
        n_rows, n_cols = n_cols, n_rows
        transposed = True
    else:
        mat = weights

    max_w = max(max(row) for row in mat)
    # 1-indexed standard Hungarian minimizing cost = max_w - weight
    u = [0] * (n_rows + 1)
    v = [0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [max_w * (n_rows + 1) + 1] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = max_w * (n_rows + 1) + 1
            j1 = 0
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cost = max_w - mat[i0 - 1][j - 1]
                    cur = cost - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] != 0:
            r, c = p[j] - 1, j - 1
            pairs.append((c, r) if transposed else (r, c))
    return pairs


def _is_gt_unreadable(gt: SyntheticOccurrenceGT) -> bool:
    return bool(gt.occluded or gt.occlusion_fraction >= 0.5 or gt.glyph_occlusion_fraction >= 0.99)


def _select_target_polygon(
    gt: SyntheticOccurrenceGT,
    localization_target: LocalizationTarget,
) -> Polygon2D | None:
    """Select the ground-truth polygon envelope corresponding to ``localization_target``.

    - ``"slot"``: intended printable slot footprint (``rendered_polygon_px``).
    - ``"glyph"``: complete rendered ink envelope (``rendered_glyph_polygon_px``),
      falling back to ``rendered_polygon_px`` for legacy manifests without glyph GT.
    - ``"visible_glyph"``: unoccluded visible ink polygon (``visible_glyph_polygon_px``).
      Returns ``None`` (yielding IoU ``0.0``) when completely hidden
      (``glyph_occlusion_fraction >= 0.99``).
    """
    if localization_target == "slot":
        return gt.rendered_polygon_px
    if localization_target == "glyph":
        return gt.rendered_glyph_polygon_px or gt.rendered_polygon_px
    if gt.visible_glyph_polygon_px is not None:
        return gt.visible_glyph_polygon_px
    if gt.glyph_occlusion_fraction >= 0.99:
        return None
    return gt.rendered_glyph_polygon_px or gt.rendered_polygon_px


def _is_pred_abstained(pred: Instance) -> bool:
    return pred.raw is None or pred.observation_state in (
        ObservationState.UNREADABLE,
        ObservationState.PARTIAL,
        ObservationState.ABSENT,
    )


def _exact_text_matches(pred_raw: str | None, expected_raw: str) -> bool:
    if pred_raw is None:
        return False
    return pred_raw.strip() == expected_raw.strip()


def _repeat_group_key(gt: SyntheticOccurrenceGT) -> tuple[str, str]:
    norm_val = " ".join(gt.expected_raw.strip().split()).casefold()
    return (gt.type, norm_val)


def match_detections_one_to_one(
    gt_occurrences: Sequence[SyntheticOccurrenceGT],
    pred_instances: Sequence[Instance],
    *,
    iou_threshold: float = 0.5,
    localization_target: LocalizationTarget = "slot",
) -> tuple[list[MatchedDetection], list[SyntheticOccurrenceGT], list[Instance]]:
    """Compute exact optimal one-to-one bipartite matching per ``FieldType``.

    Maximizes ``(matched_count, total_iou)`` lexicographically subject to
    ``iou >= iou_threshold``. One prediction can never match multiple repeated
    ground-truth occurrences.

    Geometry note: Gemini emits axis-aligned normalized ``box_2d`` coordinates
    which map to axis-aligned rectangles in unrotated views or projected
    quadrilaterals in warped views; Shapely computes exact polygon-vs-polygon
    IoU directly against the selected target polygon (printable slot, full ink
    glyph envelope, or visible unoccluded ink polygon). For strongly rotated
    text, axis-aligned predicted boxes naturally incur geometric slack against
    rotated target polygons, which ``evaluate_dual_localization`` surfaces via
    threshold sensitivity sweeps without lowering the primary ``0.50`` threshold.
    """
    if not (0.0 < iou_threshold <= 1.0):
        raise ValueError(f"iou_threshold must be in (0, 1], got {iou_threshold!r}")

    gt_by_type: dict[str, list[int]] = defaultdict(list)
    pred_by_type: dict[str, list[int]] = defaultdict(list)

    for g_idx, gt in enumerate(gt_occurrences):
        gt_by_type[gt.type].append(g_idx)
    for p_idx, pred in enumerate(pred_instances):
        pred_by_type[pred.type.value].append(p_idx)

    matches: list[MatchedDetection] = []
    matched_gt_indices: set[int] = set()
    matched_pred_indices: set[int] = set()

    for field_type in sorted(set(gt_by_type.keys()) & set(pred_by_type.keys())):
        g_indices = gt_by_type[field_type]
        p_indices = pred_by_type[field_type]
        max_possible = min(len(g_indices), len(p_indices))
        base_weight = (max_possible + 2) * _IOU_SCALE

        iou_matrix: list[list[float]] = []
        weight_matrix: list[list[int]] = []
        for g_idx in g_indices:
            gt_poly = _select_target_polygon(gt_occurrences[g_idx], localization_target)
            iou_row: list[float] = []
            w_row: list[int] = []
            for p_idx in p_indices:
                iou = (
                    0.0 if gt_poly is None else polygon_iou(gt_poly, pred_instances[p_idx].polygon)
                )
                iou_row.append(iou)
                if iou >= iou_threshold:
                    w_row.append(base_weight + round(iou * _IOU_SCALE))
                else:
                    w_row.append(0)
            iou_matrix.append(iou_row)
            weight_matrix.append(w_row)

        for local_g, local_p in _hungarian_max_weight(weight_matrix):
            iou = iou_matrix[local_g][local_p]
            if iou < iou_threshold:
                continue
            g_idx = g_indices[local_g]
            p_idx = p_indices[local_p]
            gt = gt_occurrences[g_idx]
            pred = pred_instances[p_idx]
            matched_gt_indices.add(g_idx)
            matched_pred_indices.add(p_idx)

            gt_unreadable = _is_gt_unreadable(gt)
            pred_abstained = _is_pred_abstained(pred)
            matches.append(
                MatchedDetection(
                    gt_instance_id=gt.instance_id,
                    pred_instance_id=pred.instance_id,
                    field_type=field_type,
                    iou=min(1.0, max(0.0, iou)),
                    exact_text_match=(not pred_abstained)
                    and _exact_text_matches(pred.raw, gt.expected_raw),
                    gt_unreadable=gt_unreadable,
                    pred_abstained=pred_abstained,
                )
            )

    unmatched_gt = [gt for idx, gt in enumerate(gt_occurrences) if idx not in matched_gt_indices]
    unmatched_pred = [
        pred for idx, pred in enumerate(pred_instances) if idx not in matched_pred_indices
    ]
    return matches, unmatched_gt, unmatched_pred


def _safe_f1(precision: float, recall: float) -> float:
    denom = precision + recall
    return (2.0 * precision * recall / denom) if denom > 0.0 else 0.0


def evaluate_sample(
    manifest: SyntheticStripManifest,
    pred_instances: Sequence[Instance],
    *,
    sample_id: str | None = None,
    mode_label: str = "offline",
    split: Literal["dev", "held_out"] = "held_out",
    model_used: str = "unknown",
    fallback_triggered: bool = False,
    manual_review_required: bool = False,
    latency_s: float = 0.0,
    api_calls: int = 0,
    usage: TokenUsage | None = None,
    iou_threshold: float = 0.5,
    localization_target: LocalizationTarget = "slot",
) -> SampleEvalMetrics:
    """Evaluate predicted ``Instance`` detections against a separate ground-truth manifest.

    Metric denominators (explicit, zero-division safe):
    - ``precision``: ``matched_count / pred_count`` (``1.0`` if both GT and pred empty,
      ``0.0`` if ``pred_count == 0`` and ``gt_count > 0``).
    - ``recall``: ``matched_count / gt_count`` (``1.0`` if ``gt_count == 0``).
    - ``f1``: harmonic mean of ``precision`` and ``recall`` (``0.0`` if both are ``0.0``).
    - ``exact_transcription_accuracy``: fraction of matched *readable* GT occurrences
      with exact character-level match (``None`` when no readable GT is matched).
    - ``end_to_end_accuracy``: fraction of ALL *readable* GT occurrences that were both
      localized/matched AND transcribed exactly (``None`` when ``readable_gt_count == 0``).
    - ``per_field_accuracy[field]``: fraction of all *readable* GT occurrences of that
      ``FieldType`` that were both localized/matched AND transcribed exactly (``None``
      when the sample contains zero readable GT occurrences of that field).
    - ``per_field_recall[field]``: fraction of all GT occurrences of that ``FieldType``
      that were localized/matched one-to-one (``None`` when zero GT of that field).
    - ``duplicate_prediction_rate``: fraction of ALL predictions (``pred_count``) that are
      *unmatched* predictions overlapping an already-matched GT of the same ``FieldType``
      at ``iou >= iou_threshold`` (``0.0`` if ``pred_count == 0``).
    - ``mean_iou``: arithmetic mean IoU across all matched pairs (``None`` if no matches).
    - ``repeated_occurrence_recall``: fraction of GT occurrences belonging to any
      ``(field_type, normalized_expected_raw)`` group of size ``>= 2`` that were matched
      one-to-one (``None`` if the sample has no repeated GT groups).
    - ``unsupported_assertion_rate``: fraction of ALL predictions (``pred_count``) that
      assert complete ``VISIBLE`` non-null text while either matching an unreadable GT,
      matching a readable GT with wrong text, or remaining unmatched (``0.0`` if empty).
    - ``abstention_rate``: fraction of ALL predictions (``pred_count``) with ``raw is None``
      or ``observation_state in {unreadable, partial, absent}`` (``0.0`` if empty).

    Polygon IoU compares each predicted polygon (typically axis-aligned from Gemini
    ``box_2d``) against the polygon selected by ``localization_target`` (``"slot"``,
    ``"glyph"``, or ``"visible_glyph"``).
    """
    gt_list = manifest.occurrences
    matches, unmatched_gt, unmatched_pred = match_detections_one_to_one(
        gt_list,
        pred_instances,
        iou_threshold=iou_threshold,
        localization_target=localization_target,
    )

    gt_count = len(gt_list)
    pred_count = len(pred_instances)
    matched_count = len(matches)
    missed_gt_count = len(unmatched_gt)
    unmatched_pred_count = len(unmatched_pred)
    readable_gt_count = sum(1 for gt in gt_list if not _is_gt_unreadable(gt))
    unreadable_gt_count = gt_count - readable_gt_count

    if pred_count == 0:
        precision = 1.0 if gt_count == 0 else 0.0
    else:
        precision = matched_count / pred_count

    recall = (matched_count / gt_count) if gt_count > 0 else 1.0
    f1 = _safe_f1(precision, recall)

    readable_matches = [m for m in matches if not m.gt_unreadable]
    exact_transcription_accuracy: float | None
    if readable_matches:
        exact_transcription_accuracy = sum(1 for m in readable_matches if m.exact_text_match) / len(
            readable_matches
        )
    else:
        exact_transcription_accuracy = None

    end_to_end_accuracy: float | None
    if readable_gt_count > 0:
        readable_exact_hits = sum(1 for m in readable_matches if m.exact_text_match)
        end_to_end_accuracy = readable_exact_hits / readable_gt_count
    else:
        end_to_end_accuracy = None

    # Per-field accuracy (over readable GT) and per-field recall (over all GT)
    match_by_gt_id = {m.gt_instance_id: m for m in matches}
    per_field_accuracy: dict[str, float | None] = {}
    per_field_recall: dict[str, float | None] = {}
    for ftype in FieldType:
        all_field_gt = [gt for gt in gt_list if gt.type == ftype.value]
        if not all_field_gt:
            per_field_recall[ftype.value] = None
        else:
            matched_field = sum(1 for gt in all_field_gt if gt.instance_id in match_by_gt_id)
            per_field_recall[ftype.value] = matched_field / len(all_field_gt)

        readable_gt = [gt for gt in all_field_gt if not _is_gt_unreadable(gt)]
        if not readable_gt:
            per_field_accuracy[ftype.value] = None
            continue
        exact_hits = sum(
            1
            for gt in readable_gt
            if (m := match_by_gt_id.get(gt.instance_id)) is not None and m.exact_text_match
        )
        per_field_accuracy[ftype.value] = exact_hits / len(readable_gt)

    mean_iou: float | None = (
        sum(m.iou for m in matches) / matched_count if matched_count > 0 else None
    )

    # Repeated occurrence recall
    group_counts: dict[tuple[str, str], int] = defaultdict(int)
    for gt in gt_list:
        group_counts[_repeat_group_key(gt)] += 1
    repeated_gt_ids = [gt.instance_id for gt in gt_list if group_counts[_repeat_group_key(gt)] >= 2]
    repeated_occurrence_recall: float | None
    if repeated_gt_ids:
        matched_repeats = sum(1 for gid in repeated_gt_ids if gid in match_by_gt_id)
        repeated_occurrence_recall = matched_repeats / len(repeated_gt_ids)
    else:
        repeated_occurrence_recall = None

    # Duplicate prediction rate: unmatched preds overlapping a matched GT of same FieldType
    matched_gt_polys_by_type: dict[str, list[Polygon2D]] = defaultdict(list)
    for gt in gt_list:
        if gt.instance_id in match_by_gt_id:
            target_poly = _select_target_polygon(gt, localization_target)
            if target_poly is not None:
                matched_gt_polys_by_type[gt.type].append(target_poly)

    # Abstention & unsupported assertion rates over all predictions
    pred_by_id = {p.instance_id: p for p in pred_instances}
    if pred_count == 0:
        abstained_pred_count = 0
        abstention_rate = 0.0
        unsupported_assertion_rate = 0.0
        duplicate_prediction_rate = 0.0
    else:
        abstained_pred_count = sum(1 for p in pred_instances if _is_pred_abstained(p))
        abstention_rate = abstained_pred_count / pred_count

        unsupported = 0
        for m in matches:
            pred = pred_by_id[m.pred_instance_id]
            if not _is_pred_abstained(pred) and (m.gt_unreadable or not m.exact_text_match):
                unsupported += 1
        duplicate_preds = 0
        for pred in unmatched_pred:
            if not _is_pred_abstained(pred):
                unsupported += 1
            if any(
                polygon_iou(gt_poly, pred.polygon) >= iou_threshold
                for gt_poly in matched_gt_polys_by_type.get(pred.type.value, ())
            ):
                duplicate_preds += 1
        unsupported_assertion_rate = unsupported / pred_count
        duplicate_prediction_rate = duplicate_preds / pred_count

    resolved_sample_id = (
        sample_id or f"{manifest.design_label}-{manifest.condition}-s{manifest.seed}"
    )

    return SampleEvalMetrics(
        sample_id=resolved_sample_id,
        design_label=manifest.design_label,
        condition=manifest.condition,
        mode_label=mode_label,
        split=split,
        model_used=model_used,
        fallback_triggered=fallback_triggered,
        manual_review_required=manual_review_required,
        latency_s=latency_s,
        api_calls=api_calls,
        usage=usage or TokenUsage(),
        gt_count=gt_count,
        pred_count=pred_count,
        matched_count=matched_count,
        precision=precision,
        recall=recall,
        f1=f1,
        exact_transcription_accuracy=exact_transcription_accuracy,
        per_field_accuracy=per_field_accuracy,
        mean_iou=mean_iou,
        repeated_occurrence_recall=repeated_occurrence_recall,
        unsupported_assertion_rate=unsupported_assertion_rate,
        abstention_rate=abstention_rate,
        localization_target=localization_target,
        end_to_end_accuracy=end_to_end_accuracy,
        per_field_recall=per_field_recall,
        duplicate_prediction_rate=duplicate_prediction_rate,
        unmatched_pred_count=unmatched_pred_count,
        missed_gt_count=missed_gt_count,
        readable_gt_count=readable_gt_count,
        unreadable_gt_count=unreadable_gt_count,
        abstained_pred_count=abstained_pred_count,
        image_digest=manifest.image_digest,
        matches=matches,
    )


def evaluate_router_outcome(
    manifest: SyntheticStripManifest,
    outcome: RouterOutcome,
    *,
    sample_id: str | None = None,
    mode_label: str = "router",
    split: Literal["dev", "held_out"] = "held_out",
    iou_threshold: float = 0.5,
    localization_target: LocalizationTarget = "slot",
) -> SampleEvalMetrics:
    """Convenience wrapper evaluating a ``RouterOutcome`` against a GT manifest."""
    total_latency = sum(c.latency_s for c in outcome.calls)
    total_usage = TokenUsage(
        input_tokens=sum(c.usage.input_tokens for c in outcome.calls),
        output_tokens=sum(c.usage.output_tokens for c in outcome.calls),
        thought_tokens=sum(c.usage.thought_tokens for c in outcome.calls),
        total_tokens=sum(c.usage.total_tokens for c in outcome.calls),
    )
    return evaluate_sample(
        manifest,
        outcome.instances,
        sample_id=sample_id,
        mode_label=mode_label,
        split=split,
        model_used=outcome.model_used,
        fallback_triggered=outcome.fallback_triggered,
        manual_review_required=outcome.manual_review_required,
        latency_s=total_latency,
        api_calls=len(outcome.calls),
        usage=total_usage,
        iou_threshold=iou_threshold,
        localization_target=localization_target,
    )


def evaluate_dual_localization(
    manifest: SyntheticStripManifest,
    pred_instances: Sequence[Instance],
    *,
    primary_iou_threshold: float = 0.5,
    sensitivity_thresholds: Sequence[float] = (0.25, 0.5, 0.75),
    sample_id: str | None = None,
    mode_label: str = "dual",
    data_source: Literal[
        "mocked_offline", "synthetic_live", "authorized_photo_live"
    ] = "mocked_offline",
    split: Literal["dev", "held_out"] = "held_out",
    model_used: str = "unknown",
    fallback_triggered: bool = False,
    manual_review_required: bool = False,
    latency_s: float = 0.0,
    api_calls: int = 0,
    usage: TokenUsage | None = None,
    notes: Sequence[str] | None = None,
) -> DualLocalizationReport:
    """Report slot-based and glyph-based evaluations side by side at ``primary_iou_threshold``.

    Includes a threshold sensitivity table across ``sensitivity_thresholds`` without
    replacing ``primary_iou_threshold=0.50`` as the primary gate.
    """
    if not (0.0 < primary_iou_threshold <= 1.0):
        raise ValueError(f"primary_iou_threshold must be in (0, 1], got {primary_iou_threshold!r}")
    for t in sensitivity_thresholds:
        if not (0.0 < t <= 1.0):
            raise ValueError(f"sensitivity threshold must be in (0, 1], got {t!r}")

    common = {
        "sample_id": sample_id,
        "mode_label": mode_label,
        "split": split,
        "model_used": model_used,
        "fallback_triggered": fallback_triggered,
        "manual_review_required": manual_review_required,
        "latency_s": latency_s,
        "api_calls": api_calls,
        "usage": usage,
    }
    slot_sample = evaluate_sample(
        manifest,
        pred_instances,
        iou_threshold=primary_iou_threshold,
        localization_target="slot",
        **common,
    )
    glyph_sample = evaluate_sample(
        manifest,
        pred_instances,
        iou_threshold=primary_iou_threshold,
        localization_target="glyph",
        **common,
    )
    slot_report = aggregate_eval_report(
        [slot_sample],
        run_label=f"{mode_label}-slot",
        data_source=data_source,
        iou_threshold=primary_iou_threshold,
        notes=notes,
    )
    glyph_report = aggregate_eval_report(
        [glyph_sample],
        run_label=f"{mode_label}-glyph",
        data_source=data_source,
        iou_threshold=primary_iou_threshold,
        notes=notes,
    )

    sensitivity: dict[str, dict[str, float | None]] = {}
    for thresh in sensitivity_thresholds:
        s_t = evaluate_sample(
            manifest,
            pred_instances,
            iou_threshold=thresh,
            localization_target="slot",
            **common,
        )
        g_t = evaluate_sample(
            manifest,
            pred_instances,
            iou_threshold=thresh,
            localization_target="glyph",
            **common,
        )
        sensitivity[f"{thresh:.2f}"] = {
            "slot_f1": s_t.f1,
            "glyph_f1": g_t.f1,
            "slot_precision": s_t.precision,
            "slot_recall": s_t.recall,
            "glyph_precision": g_t.precision,
            "glyph_recall": g_t.recall,
            "slot_end_to_end_accuracy": s_t.end_to_end_accuracy,
            "glyph_end_to_end_accuracy": g_t.end_to_end_accuracy,
        }

    return DualLocalizationReport(
        primary_iou_threshold=primary_iou_threshold,
        slot_report=slot_report,
        glyph_report=glyph_report,
        sensitivity_by_threshold=sensitivity,
    )


def _micro_f1_for_subset(samples: Sequence[SampleEvalMetrics]) -> float | None:
    if not samples:
        return None
    total_gt = sum(s.gt_count for s in samples)
    total_pred = sum(s.pred_count for s in samples)
    total_matched = sum(s.matched_count for s in samples)
    precision = (total_matched / total_pred) if total_pred > 0 else (1.0 if total_gt == 0 else 0.0)
    recall = (total_matched / total_gt) if total_gt > 0 else 1.0
    return _safe_f1(precision, recall)


def aggregate_eval_report(
    samples: Sequence[SampleEvalMetrics],
    *,
    run_label: str,
    data_source: Literal["mocked_offline", "synthetic_live", "authorized_photo_live"],
    iou_threshold: float = 0.5,
    notes: Sequence[str] | None = None,
) -> AggregateEvalReport:
    """Aggregate sample-level metrics while separating clean vs stressed conditions."""
    sample_list = list(samples)
    count = len(sample_list)

    total_gt = sum(s.gt_count for s in sample_list)
    total_pred = sum(s.pred_count for s in sample_list)
    total_matched = sum(s.matched_count for s in sample_list)

    if count == 0:
        precision = 0.0
        recall = 0.0
        f1 = 0.0
    else:
        precision = (
            (total_matched / total_pred) if total_pred > 0 else (1.0 if total_gt == 0 else 0.0)
        )
        recall = (total_matched / total_gt) if total_gt > 0 else 1.0
        f1 = _safe_f1(precision, recall)

    readable_match_total = 0
    readable_exact_total = 0
    iou_sum = 0.0
    for s in sample_list:
        for m in s.matches:
            iou_sum += m.iou
            if not m.gt_unreadable:
                readable_match_total += 1
                if m.exact_text_match:
                    readable_exact_total += 1

    exact_transcription_accuracy = (
        readable_exact_total / readable_match_total if readable_match_total > 0 else None
    )
    mean_iou = (iou_sum / total_matched) if total_matched > 0 else None

    repeat_vals = [
        s.repeated_occurrence_recall
        for s in sample_list
        if s.repeated_occurrence_recall is not None
    ]
    repeated_occurrence_recall = sum(repeat_vals) / len(repeat_vals) if repeat_vals else None

    if total_pred == 0:
        unsupported_assertion_rate = 0.0
        abstention_rate = 0.0
    else:
        unsupported_assertion_rate = (
            sum(s.unsupported_assertion_rate * s.pred_count for s in sample_list) / total_pred
        )
        abstention_rate = sum(s.abstention_rate * s.pred_count for s in sample_list) / total_pred

    manual_review_rate = (
        sum(1 for s in sample_list if s.manual_review_required) / count if count > 0 else 0.0
    )
    neon_fallback_rate = (
        sum(1 for s in sample_list if s.fallback_triggered) / count if count > 0 else 0.0
    )

    total_api_calls = sum(s.api_calls for s in sample_list)
    total_latency_s = sum(s.latency_s for s in sample_list)
    total_usage = TokenUsage(
        input_tokens=sum(s.usage.input_tokens for s in sample_list),
        output_tokens=sum(s.usage.output_tokens for s in sample_list),
        thought_tokens=sum(s.usage.thought_tokens for s in sample_list),
        total_tokens=sum(s.usage.total_tokens for s in sample_list),
    )

    clean_f1 = _micro_f1_for_subset([s for s in sample_list if s.condition == "clean"])
    stressed_f1 = _micro_f1_for_subset([s for s in sample_list if s.condition != "clean"])

    return AggregateEvalReport(
        run_label=run_label,
        data_source=data_source,
        iou_threshold=iou_threshold,
        sample_count=count,
        precision=precision,
        recall=recall,
        f1=f1,
        exact_transcription_accuracy=exact_transcription_accuracy,
        mean_iou=mean_iou,
        repeated_occurrence_recall=repeated_occurrence_recall,
        unsupported_assertion_rate=unsupported_assertion_rate,
        abstention_rate=abstention_rate,
        manual_review_rate=manual_review_rate,
        neon_fallback_rate=neon_fallback_rate,
        total_api_calls=total_api_calls,
        total_latency_s=total_latency_s,
        total_usage=total_usage,
        clean_f1=clean_f1,
        stressed_f1=stressed_f1,
        samples=sample_list,
        notes=list(notes or []),
    )


_INVISIBLE_JOINERS_RE = re.compile(r"[\u200c\u200d\ufeff]")
_TRADEMARK_MARKS_RE = re.compile(r"[®™℠]")
_UNICODE_DASH_RE = re.compile(r"[\u2010-\u2015\u2212]")
_PRE_NFKC_SCRIPT_MAP = str.maketrans(
    {
        "⁰": "^0",
        "¹": "^1",
        "²": "^2",
        "³": "^3",
        "⁴": "^4",
        "⁵": "^5",
        "⁶": "^6",
        "⁷": "^7",
        "⁸": "^8",
        "⁹": "^9",
        "₀": "_0",
        "₁": "_1",
        "₂": "_2",
        "₃": "_3",
        "₄": "_4",
        "₅": "_5",
        "₆": "_6",
        "₇": "_7",
        "₈": "_8",
        "₉": "_9",
        "½": " 1/2",
        "¼": " 1/4",
        "¾": " 3/4",
        "⅓": " 1/3",
        "⅔": " 2/3",
        "⅛": " 1/8",
        "⅜": " 3/8",
        "⅝": " 5/8",
        "⅞": " 7/8",
    }
)


def _normalize_unicode_for_eval(text: str) -> str:
    """Comparison-only Unicode normalizer preserving all digits, units, and hyphens."""
    # Strip trademark marks and expand scripts/fractions BEFORE NFKC so '™' never becomes
    # 'TM', '10³' never collapses to '103', and '5½' never concatenates to '51/2'.
    out = _TRADEMARK_MARKS_RE.sub("", text).translate(_PRE_NFKC_SCRIPT_MAP)
    out = unicodedata.normalize("NFKC", out)
    out = _INVISIBLE_JOINERS_RE.sub("", out)
    out = _UNICODE_DASH_RE.sub("-", out)
    out = " ".join(out.strip().split())
    out = out.rstrip(".").strip()
    return out.casefold()


def _strict_text_matches_nullable(pred_raw: str | None, expected_raw: str | None) -> bool:
    if pred_raw is None or expected_raw is None:
        return False
    return pred_raw.strip() == expected_raw.strip()


def _is_ref_unreadable_or_partial(ref: RealPhotoRefOccurrence) -> bool:
    return ref.expected_raw is None or ref.visibility in ("partial", "unreadable", "absent")


def evaluate_real_photo_predictions(
    sample_id: str,
    references: Sequence[RealPhotoRefOccurrence],
    predictions: Sequence[Instance],
    *,
    manual_review_required: bool = True,
    iou_threshold: float = 0.5,
) -> RealPhotoEvalReport:
    """Evaluate real-photo predictions honestly against nullable/unconfirmed references.

    Guarantees:
    - Formal metrics (``precision``, ``recall``, ``f1``, ``strict_exact_accuracy``,
      ``unicode_normalized_accuracy``, ``mean_iou``) remain ``None`` whenever
      ``reference_status != "human_verified"`` so AI-generated reference candidates
      are never misrepresented as confirmed human ground truth.
    - Uses exact polygon IoU matching only when ALL required reference occurrences
      provide non-approximate polygons (``polygon_px is not None and not approximate_only``).
      Otherwise sets ``localization_status="unavailable_approximate_only"``,
      ``mean_iou=None``, and matches one-to-one per ``FieldType`` via normalized
      text similarity (never fabricating IoU from approximate regions).
    - Separates ``strict_exact_accuracy`` (exact trimmed verbatim match preserving
      case, Unicode joiners, trademarks, and trailing periods) from
      ``unicode_normalized_accuracy`` (NFKC + joiner/trademark/dash/trailing-period/casefold
      normalization preserving all digits, units, and formulation words).
    - Supports nullable ``expected_raw`` and ``partial``/``unreadable``/``absent``
      GT without penalizing honest abstentions as invented wrong text.
    - ``incorrect_accepted_count`` counts matched non-abstained (``VISIBLE``) predictions
      whose raw text fails strict verbatim match against a readable GT occurrence.
    """
    if not (0.0 < iou_threshold <= 1.0):
        raise ValueError(f"iou_threshold must be in (0, 1], got {iou_threshold!r}")

    req_refs = [r for r in references if r.is_required]
    statuses = {r.status for r in req_refs}
    reference_status: Literal["human_verified", "ai_candidate_unconfirmed", "mixed"]
    if not req_refs:
        reference_status = "ai_candidate_unconfirmed"
    elif statuses == {"human_verified"}:
        reference_status = "human_verified"
    elif statuses == {"ai_candidate_unconfirmed"}:
        reference_status = "ai_candidate_unconfirmed"
    else:
        reference_status = "mixed"

    formal_metrics_allowed = bool(req_refs) and statuses == {"human_verified"}
    has_exact_polygons = bool(req_refs) and all(
        r.polygon_px is not None and not r.approximate_only for r in req_refs
    )
    localization_status = "polygon_iou" if has_exact_polygons else "unavailable_approximate_only"

    refs_by_type: dict[str, list[int]] = defaultdict(list)
    preds_by_type: dict[str, list[int]] = defaultdict(list)
    for r_idx, ref in enumerate(req_refs):
        refs_by_type[ref.field_type.strip().upper()].append(r_idx)
    for p_idx, pred in enumerate(predictions):
        preds_by_type[pred.type.value.upper()].append(p_idx)

    matched_ref_indices: set[int] = set()
    matched_pred_indices: set[int] = set()
    matched_pairs: list[tuple[int, int, float | None]] = []

    for ftype in sorted(set(refs_by_type.keys()) & set(preds_by_type.keys())):
        r_indices = refs_by_type[ftype]
        p_indices = preds_by_type[ftype]
        max_possible = min(len(r_indices), len(p_indices))
        base_weight = (max_possible + 2) * _IOU_SCALE

        iou_matrix: list[list[float | None]] = []
        weight_matrix: list[list[int]] = []
        for r_idx in r_indices:
            ref = req_refs[r_idx]
            ref_unreadable = _is_ref_unreadable_or_partial(ref)
            iou_row: list[float | None] = []
            w_row: list[int] = []
            for p_idx in p_indices:
                pred = predictions[p_idx]
                pred_abstained = _is_pred_abstained(pred)
                if has_exact_polygons and ref.polygon_px is not None:
                    iou = polygon_iou(ref.polygon_px, pred.polygon)
                    iou_row.append(iou)
                    if iou >= iou_threshold:
                        w_row.append(base_weight + round(iou * _IOU_SCALE))
                    else:
                        w_row.append(0)
                else:
                    iou_row.append(None)
                    if ref_unreadable and pred_abstained:
                        w_row.append(base_weight + 950_000)
                    elif (
                        not ref_unreadable
                        and not pred_abstained
                        and ref.expected_raw is not None
                        and pred.raw is not None
                    ):
                        rn = _normalize_unicode_for_eval(ref.expected_raw)
                        pn = _normalize_unicode_for_eval(pred.raw)
                        if rn == pn:
                            w_row.append(base_weight + _IOU_SCALE)
                        else:
                            sim = difflib.SequenceMatcher(None, rn, pn).ratio()
                            if sim >= 0.5:
                                w_row.append(base_weight + round(sim * 900_000))
                            else:
                                w_row.append(0)
                    else:
                        w_row.append(0)
            iou_matrix.append(iou_row)
            weight_matrix.append(w_row)

        for local_r, local_p in _hungarian_max_weight(weight_matrix):
            if weight_matrix[local_r][local_p] == 0:
                continue
            r_idx = r_indices[local_r]
            p_idx = p_indices[local_p]
            matched_ref_indices.add(r_idx)
            matched_pred_indices.add(p_idx)
            matched_pairs.append((r_idx, p_idx, iou_matrix[local_r][local_p]))

    required_gt_count = len(req_refs)
    readable_gt_count = sum(1 for r in req_refs if not _is_ref_unreadable_or_partial(r))
    unreadable_or_partial_gt_count = required_gt_count - readable_gt_count
    pred_count = len(predictions)
    matched_count = len(matched_pairs)
    missed_gt_count = required_gt_count - matched_count
    false_positive_count = pred_count - matched_count
    abstained_pred_count = sum(1 for p in predictions if _is_pred_abstained(p))

    strict_hits_readable = 0
    norm_hits_readable = 0
    incorrect_accepted_count = 0
    honest_abstentions_on_unreadable = 0
    unsupported_on_unreadable = 0
    ious: list[float] = []

    for r_idx, p_idx, iou in matched_pairs:
        ref = req_refs[r_idx]
        pred = predictions[p_idx]
        if iou is not None:
            ious.append(iou)
        ref_unreadable = _is_ref_unreadable_or_partial(ref)
        pred_abstained = _is_pred_abstained(pred)

        if ref_unreadable:
            if pred_abstained:
                honest_abstentions_on_unreadable += 1
            else:
                unsupported_on_unreadable += 1
            continue

        if pred_abstained:
            continue

        strict_ok = _strict_text_matches_nullable(pred.raw, ref.expected_raw)
        norm_ok = (
            pred.raw is not None
            and ref.expected_raw is not None
            and _normalize_unicode_for_eval(pred.raw)
            == _normalize_unicode_for_eval(ref.expected_raw)
        )
        if strict_ok:
            strict_hits_readable += 1
        else:
            incorrect_accepted_count += 1
        if norm_ok:
            norm_hits_readable += 1

    notes: list[str] = []
    if not req_refs:
        notes.append("no_required_references_supplied: formal metrics suppressed.")
    elif not formal_metrics_allowed:
        notes.append(
            f"Formal metrics suppressed because reference_status={reference_status!r} "
            "(human verification required before reporting formal accuracy/F1)."
        )
    if localization_status == "unavailable_approximate_only":
        notes.append(
            "Exact pixel-level polygons unavailable or approximate_only=True; "
            "mean_iou is None and matching fell back to normalized text similarity."
        )
    if honest_abstentions_on_unreadable > 0:
        notes.append(
            f"{honest_abstentions_on_unreadable} honest abstention(s) on unreadable/partial "
            "reference occurrences (not penalized as invented wrong text)."
        )
    if unsupported_on_unreadable > 0:
        notes.append(
            f"{unsupported_on_unreadable} non-abstained prediction(s) matched unreadable/partial "
            "reference occurrences (unsupported assertion risk)."
        )

    precision: float | None
    recall: float | None
    f1: float | None
    strict_exact_accuracy: float | None
    unicode_normalized_accuracy: float | None
    mean_iou: float | None

    if formal_metrics_allowed:
        precision = (
            (matched_count / pred_count)
            if pred_count > 0
            else (1.0 if required_gt_count == 0 else 0.0)
        )
        recall = (matched_count / required_gt_count) if required_gt_count > 0 else 1.0
        f1 = _safe_f1(precision, recall)
        strict_exact_accuracy = (
            strict_hits_readable / readable_gt_count if readable_gt_count > 0 else None
        )
        unicode_normalized_accuracy = (
            norm_hits_readable / readable_gt_count if readable_gt_count > 0 else None
        )
        mean_iou = (sum(ious) / len(ious)) if (has_exact_polygons and ious) else None
    else:
        precision = None
        recall = None
        f1 = None
        strict_exact_accuracy = None
        unicode_normalized_accuracy = None
        mean_iou = None

    human_review_checklist: list[str] = []
    for ref in references:
        reasons: list[str] = []
        if ref.status != "human_verified" or ref.human_confirmation_needed:
            reasons.append("unconfirmed")
        if ref.expected_raw is None:
            reasons.append("null_expected_raw")
        if ref.visibility in ("partial", "degraded", "unreadable"):
            reasons.append(f"visibility={ref.visibility}")
        if ref.interference not in (None, "", "none"):
            reasons.append(f"interference={ref.interference}")
        if reasons:
            human_review_checklist.append(
                f"{ref.occurrence_id} ({ref.field_type}): {', '.join(reasons)}"
            )

    return RealPhotoEvalReport(
        sample_id=sample_id,
        reference_status=reference_status,
        formal_metrics_allowed=formal_metrics_allowed,
        required_gt_count=required_gt_count,
        readable_gt_count=readable_gt_count,
        unreadable_or_partial_gt_count=unreadable_or_partial_gt_count,
        pred_count=pred_count,
        matched_count=matched_count,
        missed_gt_count=missed_gt_count,
        false_positive_count=false_positive_count,
        abstained_pred_count=abstained_pred_count,
        incorrect_accepted_count=incorrect_accepted_count,
        manual_review_required=manual_review_required,
        precision=precision,
        recall=recall,
        f1=f1,
        strict_exact_accuracy=strict_exact_accuracy,
        unicode_normalized_accuracy=unicode_normalized_accuracy,
        mean_iou=mean_iou,
        localization_status=localization_status,
        human_review_checklist=human_review_checklist,
        notes=notes,
    )


def _run_cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate StripLint vision extraction (3 matched arms: Helium-only, "
            "Helium+Neon, and Helium+Neon+Crop) on synthetic blister strips. "
            "Offline mode runs mocked harness checks only."
        )
    )
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--authorized", action="store_true", default=False)
    parser.add_argument("--designs", nargs="+", default=None)
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["clean", "glare", "blur", "rotation", "perspective", "combined"],
    )
    parser.add_argument("--split", choices=("held_out", "dev"), default="held_out")
    parser.add_argument(
        "--localization-target",
        choices=("slot", "glyph", "visible_glyph"),
        default="glyph",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    # Lazy imports keep backend.vision.evaluation lightweight for library callers.
    import hashlib

    from backend.vision.client import FakeGeminiVisionClient, LiveGeminiVisionClient
    from backend.vision.config import VisionConfig
    from backend.vision.router import ExtractionRouter
    from backend.vision.synthetic import render_synthetic_strip
    from backend.vision.types import RawDetectedInstance, RawExtractionPayload, ViewTransformSpec
    from shared.schemas.fixtures.builder import build_canonical_2x5_design

    if args.mode == "live":
        if not args.authorized:
            raise SystemExit(
                "--mode live requires explicit --authorized flag; refusing cloud API calls."
            )
        config = VisionConfig.from_env(load_dotenv_file=True)
        if not config.allow_cloud_extraction:
            raise SystemExit(
                "Cloud extraction is disabled (STRIPLINT_ALLOW_CLOUD_EXTRACTION=false)."
            )
        if not config.has_api_key():
            raise SystemExit("GEMINI_API_KEY is not configured; cannot run --mode live.")
        data_source: Literal["mocked_offline", "synthetic_live"] = "synthetic_live"
        base_notes = ["Live Gemini evaluation on synthetic rendered strips."]
    else:
        config = VisionConfig()
        data_source = "mocked_offline"
        base_notes = ["MOCKED OFFLINE HARNESS CHECK ONLY — NOT live Gemini API accuracy results."]

    other_split = "dev" if args.split == "held_out" else "held_out"
    if args.designs is None:
        selected_designs = list(_DEFAULT_DESIGNS_BY_SPLIT[args.split])
    else:
        selected_designs = list(args.designs)
        overlap = sorted(set(selected_designs) & set(_DEFAULT_DESIGNS_BY_SPLIT[other_split]))
        if overlap:
            base_notes.append(
                f"WARNING: custom --designs overlaps default {other_split!r} split family: "
                f"{overlap}"
            )

    seed_offset = _SPLIT_SEED_OFFSETS[args.split]
    seen_digests: dict[str, str] = {}

    helium_samples: list[SampleEvalMetrics] = []
    neon_samples: list[SampleEvalMetrics] = []
    crop_samples: list[SampleEvalMetrics] = []

    for design_idx, design_label in enumerate(selected_designs):
        snapshot = build_canonical_2x5_design(design_label)
        for cond_idx, condition in enumerate(args.conditions):
            sample_seed = args.seed + seed_offset + design_idx * 100 + cond_idx
            rendered = render_synthetic_strip(
                snapshot,
                condition=condition,
                seed=sample_seed,
                dpi=args.dpi,
            )
            digest = (
                rendered.manifest.image_digest or hashlib.sha256(rendered.image_bytes).hexdigest()
            )
            sample_id = f"{args.split}-{design_label}-{condition}-s{sample_seed}"
            if digest in seen_digests:
                base_notes.append(
                    f"WARNING: duplicate image_digest {digest[:12]}... shared between "
                    f"{seen_digests[digest]} and {sample_id}"
                )
            else:
                seen_digests[digest] = sample_id

            view_spec = ViewTransformSpec(
                view_id="foil-1",
                view_width=rendered.manifest.width_px,
                view_height=rendered.manifest.height_px,
                rectified_width=rendered.manifest.width_px,
                rectified_height=rendered.manifest.height_px,
            )

            if args.mode == "live":
                client_helium = LiveGeminiVisionClient(config)
                client_neon = LiveGeminiVisionClient(config)
                client_crop = LiveGeminiVisionClient(config)
            else:
                perfect_payload = RawExtractionPayload(
                    instances=[
                        RawDetectedInstance(
                            type=gt.type,
                            raw=None if _is_gt_unreadable(gt) else gt.expected_raw,
                            observation_state="unreadable" if _is_gt_unreadable(gt) else "visible",
                            box_2d=(
                                gt.rendered_glyph_box_2d.as_list()
                                if (
                                    args.localization_target in ("glyph", "visible_glyph")
                                    and gt.rendered_glyph_box_2d is not None
                                )
                                else gt.rendered_box_2d.as_list()
                            ),
                            view_id="foil-1",
                            issue="mocked_occlusion" if _is_gt_unreadable(gt) else None,
                        )
                        for gt in rendered.manifest.occurrences
                    ]
                )
                client_helium = FakeGeminiVisionClient(responses=[perfect_payload])
                client_neon = FakeGeminiVisionClient(responses=[perfect_payload, perfect_payload])
                client_crop = FakeGeminiVisionClient(
                    responses=[perfect_payload, perfect_payload, perfect_payload]
                )

            outcome_helium = ExtractionRouter(client_helium, config).run(
                rendered.image_bytes,
                rendered.mime_type,
                view_spec,
                allow_fallback_neon=False,
                enable_targeted_crop=False,
            )
            helium_samples.append(
                evaluate_router_outcome(
                    rendered.manifest,
                    outcome_helium,
                    sample_id=sample_id,
                    mode_label=f"{args.mode}_helium_only",
                    split=args.split,
                    iou_threshold=args.iou_threshold,
                    localization_target=args.localization_target,
                )
            )

            outcome_neon = ExtractionRouter(client_neon, config).run(
                rendered.image_bytes,
                rendered.mime_type,
                view_spec,
                allow_fallback_neon=True,
                enable_targeted_crop=False,
            )
            neon_samples.append(
                evaluate_router_outcome(
                    rendered.manifest,
                    outcome_neon,
                    sample_id=sample_id,
                    mode_label=f"{args.mode}_helium_plus_neon",
                    split=args.split,
                    iou_threshold=args.iou_threshold,
                    localization_target=args.localization_target,
                )
            )

            outcome_crop = ExtractionRouter(client_crop, config).run(
                rendered.image_bytes,
                rendered.mime_type,
                view_spec,
                allow_fallback_neon=True,
                enable_targeted_crop=True,
            )
            crop_samples.append(
                evaluate_router_outcome(
                    rendered.manifest,
                    outcome_crop,
                    sample_id=sample_id,
                    mode_label=f"{args.mode}_helium_plus_neon_plus_crop",
                    split=args.split,
                    iou_threshold=args.iou_threshold,
                    localization_target=args.localization_target,
                )
            )

    report_helium = aggregate_eval_report(
        helium_samples,
        run_label=f"{args.mode}-helium-only-{args.split}",
        data_source=data_source,
        iou_threshold=args.iou_threshold,
        notes=base_notes,
    )
    report_neon = aggregate_eval_report(
        neon_samples,
        run_label=f"{args.mode}-helium-plus-neon-{args.split}",
        data_source=data_source,
        iou_threshold=args.iou_threshold,
        notes=base_notes,
    )
    report_crop = aggregate_eval_report(
        crop_samples,
        run_label=f"{args.mode}-helium-plus-neon-plus-crop-{args.split}",
        data_source=data_source,
        iou_threshold=args.iou_threshold,
        notes=base_notes,
    )

    output = {
        "data_source": data_source,
        "split": args.split,
        "localization_target": args.localization_target,
        "designs": selected_designs,
        "image_digests": seen_digests,
        "helium_only": report_helium.model_dump(mode="json"),
        "helium_plus_neon": report_neon.model_dump(mode="json"),
        "helium_plus_neon_plus_crop": report_crop.model_dump(mode="json"),
    }
    text = json.dumps(output, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_cli())
