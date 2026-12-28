"""TDD tests for exact one-to-one detection matching and evaluation metrics."""

from __future__ import annotations

import pytest

from backend.vision.evaluation import (
    _normalize_unicode_for_eval,
    _run_cli,
    aggregate_eval_report,
    evaluate_dual_localization,
    evaluate_real_photo_predictions,
    evaluate_router_outcome,
    evaluate_sample,
    match_detections_one_to_one,
)
from backend.vision.types import (
    RealPhotoRefOccurrence,
    RouterOutcome,
    SyntheticOccurrenceGT,
    SyntheticStripManifest,
    TokenUsage,
)
from shared.schemas.enums import FieldType, LayerType, ObservationState
from shared.schemas.geometry import Box2D, Point2D, Polygon2D
from shared.schemas.models import Instance


def _poly(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(
        points=[
            Point2D(x=x0, y=y0),
            Point2D(x=x1, y=y0),
            Point2D(x=x1, y=y1),
            Point2D(x=x0, y=y1),
        ]
    )


def _gt(
    inst_id: str,
    ftype: str,
    raw: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    occluded: bool = False,
    occlusion_fraction: float = 0.0,
) -> SyntheticOccurrenceGT:
    p = _poly(x0, y0, x1, y1)
    return SyntheticOccurrenceGT(
        instance_id=inst_id,
        type=ftype,
        expected_raw=raw,
        layer=LayerType.REGISTERED_ARTWORK.value,
        clean_polygon_px=p,
        rendered_polygon_px=p,
        rendered_box_2d=Box2D(
            y0=y0 / 10.0,
            x0=x0 / 10.0,
            y1=y1 / 10.0,
            x1=x1 / 10.0,
        ),
        source_polygon_mm=p,
        occluded=occluded,
        occlusion_fraction=occlusion_fraction,
    )


def _pred(
    inst_id: str,
    ftype: FieldType,
    raw: str | None,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    obs: ObservationState = ObservationState.VISIBLE,
) -> Instance:
    return Instance(
        instance_id=inst_id,
        type=ftype,
        raw=raw,
        original_raw=raw,
        polygon=_poly(x0, y0, x1, y1),
        observation_state=obs,
    )


def _manifest(
    occurrences: list[SyntheticOccurrenceGT],
    *,
    condition: str = "clean",
    design_label: str = "CG",
) -> SyntheticStripManifest:
    return SyntheticStripManifest(
        design_label=design_label,
        source_revision_id="rev-1",
        source_geometry_id="geom-1",
        condition=condition,  # type: ignore[arg-type]
        seed=42,
        dpi=300,
        width_px=1000,
        height_px=1000,
        clean_width_px=1000,
        clean_height_px=1000,
        physical_width_mm=100.0,
        physical_height_mm=40.0,
        occurrences=occurrences,
    )


def test_one_to_one_prevents_single_pred_matching_repeated_gt() -> None:
    gt_list = [
        _gt("gt-1", "BATCH", "LOT SL2601", 100, 100, 200, 200),
        _gt("gt-2", "BATCH", "LOT SL2601", 110, 100, 210, 200),
    ]
    preds = [
        _pred("p-1", FieldType.BATCH, "LOT SL2601", 102, 100, 202, 200),
    ]

    matches, un_gt, un_pred = match_detections_one_to_one(gt_list, preds, iou_threshold=0.5)

    assert len(matches) == 1
    assert len(un_gt) == 1
    assert len(un_pred) == 0
    assert matches[0].gt_instance_id == "gt-1"
    assert matches[0].pred_instance_id == "p-1"


def test_optimal_bipartite_beats_greedy_assignment() -> None:
    # gt-1 = [100, 200], gt-2 = [130, 230]
    # p-1 = [108, 208] -> IoU(gt-1, p-1) = 92/108 = 0.852; IoU(gt-2, p-1) = 78/122 = 0.639
    # p-2 = [70, 170]  -> IoU(gt-1, p-2) = 70/130 = 0.538; IoU(gt-2, p-2) = 40/160 = 0.250
    # Greedy matching gt-1 -> p-1 strands gt-2 and p-2 (count=1).
    # Optimal matching pairs gt-1 -> p-2 and gt-2 -> p-1 (count=2).
    gt_list = [
        _gt("gt-1", "NAME", "SYNTHAMOL", 100, 0, 200, 100),
        _gt("gt-2", "NAME", "SYNTHAMOL", 130, 0, 230, 100),
    ]
    preds = [
        _pred("p-1", FieldType.NAME, "SYNTHAMOL", 108, 0, 208, 100),
        _pred("p-2", FieldType.NAME, "SYNTHAMOL", 70, 0, 170, 100),
    ]

    matches, un_gt, un_pred = match_detections_one_to_one(gt_list, preds, iou_threshold=0.5)

    assert len(matches) == 2
    assert un_gt == []
    assert un_pred == []
    pair_map = {m.gt_instance_id: m.pred_instance_id for m in matches}
    assert pair_map == {"gt-1": "p-2", "gt-2": "p-1"}


def test_matching_respects_field_type_and_iou_threshold() -> None:
    gt_list = [_gt("gt-1", "NAME", "SYNTHAMOL", 100, 100, 200, 200)]
    preds = [
        _pred("p-wrong-type", FieldType.STRENGTH, "SYNTHAMOL", 100, 100, 200, 200),
        _pred("p-low-iou", FieldType.NAME, "SYNTHAMOL", 170, 100, 270, 200),  # IoU=30/170=0.176
    ]
    matches, un_gt, un_pred = match_detections_one_to_one(gt_list, preds, iou_threshold=0.5)

    assert matches == []
    assert len(un_gt) == 1
    assert len(un_pred) == 2


def test_duplicate_predictions_only_one_matches() -> None:
    gt_list = [_gt("gt-1", "EXPIRY", "EXP 12/2028", 100, 100, 200, 200)]
    preds = [
        _pred("p-good", FieldType.EXPIRY, "EXP 12/2028", 100, 100, 200, 200),
        _pred("p-dup", FieldType.EXPIRY, "EXP 12/2028", 102, 100, 202, 200),
    ]
    matches, un_gt, un_pred = match_detections_one_to_one(gt_list, preds, iou_threshold=0.5)

    assert len(matches) == 1
    assert matches[0].pred_instance_id == "p-good"
    assert len(un_gt) == 0
    assert [p.instance_id for p in un_pred] == ["p-dup"]


def test_evaluate_sample_metrics_and_repeated_recall() -> None:
    gt_list = [
        _gt("gt-n1", "NAME", "SYNTHAMOL", 100, 100, 200, 200),
        _gt("gt-n2", "NAME", "SYNTHAMOL", 400, 100, 500, 200),
        _gt("gt-b1", "BATCH", "LOT SL2601", 100, 300, 200, 400),
    ]
    preds = [
        _pred("p-n1", FieldType.NAME, "SYNTHAMOL", 100, 100, 200, 200),
        _pred("p-b1", FieldType.BATCH, "LOT SL2609", 100, 300, 200, 400),  # wrong value
    ]
    metrics = evaluate_sample(_manifest(gt_list), preds, sample_id="s1")

    assert metrics.gt_count == 3
    assert metrics.pred_count == 2
    assert metrics.matched_count == 2
    assert metrics.precision == pytest.approx(1.0)
    assert metrics.recall == pytest.approx(2.0 / 3.0)
    assert metrics.f1 == pytest.approx(0.8)
    assert metrics.exact_transcription_accuracy == pytest.approx(0.5)
    assert metrics.per_field_accuracy["NAME"] == pytest.approx(0.5)
    assert metrics.per_field_accuracy["BATCH"] == pytest.approx(0.0)
    assert metrics.repeated_occurrence_recall == pytest.approx(0.5)
    assert metrics.unsupported_assertion_rate == pytest.approx(0.5)
    assert metrics.abstention_rate == pytest.approx(0.0)
    assert metrics.mean_iou == pytest.approx(1.0)


def test_evaluate_sample_empty_predictions_and_empty_gt() -> None:
    gt_list = [_gt("gt-1", "NAME", "SYNTHAMOL", 100, 100, 200, 200)]
    m_empty_pred = evaluate_sample(_manifest(gt_list), [])
    assert m_empty_pred.precision == 0.0
    assert m_empty_pred.recall == 0.0
    assert m_empty_pred.f1 == 0.0
    assert m_empty_pred.exact_transcription_accuracy is None
    assert m_empty_pred.mean_iou is None
    assert m_empty_pred.unsupported_assertion_rate == 0.0
    assert m_empty_pred.abstention_rate == 0.0

    m_both_empty = evaluate_sample(_manifest([]), [])
    assert m_both_empty.precision == 1.0
    assert m_both_empty.recall == 1.0
    assert m_both_empty.f1 == 1.0

    m_empty_gt_fp = evaluate_sample(
        _manifest([]),
        [_pred("p-1", FieldType.NAME, "HALLUCINATED", 100, 100, 200, 200)],
    )
    assert m_empty_gt_fp.precision == 0.0
    assert m_empty_gt_fp.recall == 1.0
    assert m_empty_gt_fp.f1 == 0.0
    assert m_empty_gt_fp.unsupported_assertion_rate == 1.0


def test_evaluate_sample_unreadable_gt_abstention_vs_unsupported() -> None:
    gt_list = [_gt("gt-1", "EXPIRY", "EXP 12/2028", 100, 100, 200, 200, occluded=True)]

    pred_abstain = [
        _pred("p-1", FieldType.EXPIRY, None, 100, 100, 200, 200, obs=ObservationState.UNREADABLE)
    ]
    m_abstain = evaluate_sample(_manifest(gt_list, condition="glare"), pred_abstain)
    assert m_abstain.abstention_rate == 1.0
    assert m_abstain.unsupported_assertion_rate == 0.0
    assert m_abstain.exact_transcription_accuracy is None

    pred_guess = [_pred("p-1", FieldType.EXPIRY, "EXP 12/2028", 100, 100, 200, 200)]
    m_guess = evaluate_sample(_manifest(gt_list, condition="glare"), pred_guess)
    assert m_guess.abstention_rate == 0.0
    assert m_guess.unsupported_assertion_rate == 1.0


def test_aggregate_eval_report_separates_clean_and_stressed() -> None:
    gt_clean = [_gt("gt-1", "NAME", "SYNTHAMOL", 100, 100, 200, 200)]
    s_clean = evaluate_sample(
        _manifest(gt_clean, condition="clean"),
        [_pred("p-1", FieldType.NAME, "SYNTHAMOL", 100, 100, 200, 200)],
        sample_id="clean-1",
        api_calls=1,
        latency_s=0.4,
        usage=TokenUsage(input_tokens=100, output_tokens=40, total_tokens=140),
    )

    gt_glare = [_gt("gt-2", "EXPIRY", "EXP 12/2028", 100, 100, 200, 200)]
    s_glare = evaluate_sample(
        _manifest(gt_glare, condition="glare"),
        [],
        sample_id="glare-1",
        fallback_triggered=True,
        manual_review_required=True,
        api_calls=2,
        latency_s=1.2,
        usage=TokenUsage(input_tokens=200, output_tokens=80, total_tokens=280),
    )

    report = aggregate_eval_report(
        [s_clean, s_glare],
        run_label="unit-test-run",
        data_source="mocked_offline",
    )

    assert report.data_source == "mocked_offline"
    assert report.sample_count == 2
    assert report.clean_f1 == pytest.approx(1.0)
    assert report.stressed_f1 == pytest.approx(0.0)
    assert report.manual_review_rate == pytest.approx(0.5)
    assert report.neon_fallback_rate == pytest.approx(0.5)
    assert report.total_api_calls == 3
    assert report.total_latency_s == pytest.approx(1.6)
    assert report.total_usage.total_tokens == 420

    empty_report = aggregate_eval_report([], run_label="empty", data_source="mocked_offline")
    assert empty_report.sample_count == 0
    assert empty_report.clean_f1 is None
    assert empty_report.stressed_f1 is None
    assert empty_report.f1 == 0.0


def test_invalid_iou_threshold_rejected() -> None:
    with pytest.raises(ValueError, match="iou_threshold"):
        match_detections_one_to_one([], [], iou_threshold=0.0)
    with pytest.raises(ValueError, match="iou_threshold"):
        match_detections_one_to_one([], [], iou_threshold=1.5)


def test_evaluate_sample_does_not_mutate_manifest() -> None:
    gt_list = [_gt("gt-1", "NAME", "SYNTHAMOL", 100, 100, 200, 200)]
    manifest = _manifest(gt_list)
    snapshot_json = manifest.model_dump_json()
    _ = evaluate_sample(manifest, [_pred("p-1", FieldType.NAME, "SYNTHAMOL", 100, 100, 200, 200)])
    assert manifest.model_dump_json() == snapshot_json


def _gt_with_glyph(
    inst_id: str,
    ftype: str,
    raw: str,
    slot: tuple[float, float, float, float],
    glyph: tuple[float, float, float, float],
    *,
    visible_glyph: tuple[float, float, float, float] | None = None,
    glyph_occlusion_fraction: float = 0.0,
    occluded: bool = False,
) -> SyntheticOccurrenceGT:
    slot_poly = _poly(*slot)
    glyph_poly = _poly(*glyph)
    vis_poly = _poly(*visible_glyph) if visible_glyph is not None else None
    return SyntheticOccurrenceGT(
        instance_id=inst_id,
        type=ftype,
        expected_raw=raw,
        layer=LayerType.REGISTERED_ARTWORK.value,
        clean_polygon_px=slot_poly,
        rendered_polygon_px=slot_poly,
        rendered_box_2d=Box2D(
            y0=slot[1] / 10.0, x0=slot[0] / 10.0, y1=slot[3] / 10.0, x1=slot[2] / 10.0
        ),
        source_polygon_mm=slot_poly,
        clean_glyph_polygon_px=glyph_poly,
        rendered_glyph_polygon_px=glyph_poly,
        rendered_glyph_box_2d=Box2D(
            y0=glyph[1] / 10.0, x0=glyph[0] / 10.0, y1=glyph[3] / 10.0, x1=glyph[2] / 10.0
        ),
        visible_glyph_polygon_px=vis_poly,
        glyph_occlusion_fraction=glyph_occlusion_fraction,
        occluded=occluded,
    )


def test_localization_target_slot_vs_glyph_vs_visible_glyph() -> None:
    # Wide printable slot [100, 100, 300, 200] (area=20000), tight glyph [120, 120, 200, 180] (area=4800)
    # Tight prediction matches glyph (IoU=1.0) while failing slot (IoU=4800/20000=0.24 < 0.50).
    gt = _gt_with_glyph(
        "gt-1",
        "NAME",
        "SYNTHAMOL",
        slot=(100, 100, 300, 200),
        glyph=(120, 120, 200, 180),
        visible_glyph=(120, 120, 160, 180),  # right half occluded
        glyph_occlusion_fraction=0.5,
    )
    tight_pred = _pred("p-1", FieldType.NAME, "SYNTHAMOL", 120, 120, 200, 180)
    vis_pred = _pred("p-2", FieldType.NAME, "SYNTHAMOL", 120, 120, 160, 180)

    slot_m = evaluate_sample(_manifest([gt]), [tight_pred], localization_target="slot")
    glyph_m = evaluate_sample(_manifest([gt]), [tight_pred], localization_target="glyph")
    vis_m = evaluate_sample(_manifest([gt]), [vis_pred], localization_target="visible_glyph")

    assert slot_m.localization_target == "slot"
    assert slot_m.matched_count == 0
    assert slot_m.f1 == 0.0
    assert glyph_m.localization_target == "glyph"
    assert glyph_m.matched_count == 1
    assert glyph_m.f1 == pytest.approx(1.0)
    assert vis_m.localization_target == "visible_glyph"
    assert vis_m.matched_count == 1
    assert vis_m.mean_iou == pytest.approx(1.0)


def test_visible_glyph_completely_hidden_gets_zero_credit() -> None:
    gt = _gt_with_glyph(
        "gt-hidden",
        "EXPIRY",
        "EXP 12/2028",
        slot=(100, 100, 300, 200),
        glyph=(120, 120, 220, 180),
        visible_glyph=None,
        glyph_occlusion_fraction=1.0,
        occluded=True,
    )
    pred = _pred("p-1", FieldType.EXPIRY, "EXP 12/2028", 120, 120, 220, 180)
    metrics = evaluate_sample(_manifest([gt]), [pred], localization_target="visible_glyph")

    assert metrics.matched_count == 0
    assert metrics.readable_gt_count == 0
    assert metrics.unreadable_gt_count == 1
    assert metrics.exact_transcription_accuracy is None
    assert metrics.end_to_end_accuracy is None
    assert metrics.unsupported_assertion_rate == pytest.approx(1.0)


def test_new_metrics_counts_recall_end_to_end_and_duplicate_rate() -> None:
    gt_list = [
        _gt("gt-n1", "NAME", "SYNTHAMOL", 100, 100, 200, 200),
        _gt("gt-n2", "NAME", "SYNTHAMOL", 400, 100, 500, 200),
        _gt("gt-b1", "BATCH", "LOT SL2601", 100, 300, 200, 400),
        _gt("gt-e1", "EXPIRY", "EXP 12/2028", 400, 300, 500, 400, occluded=True),
    ]
    preds = [
        _pred("p-n1", FieldType.NAME, "SYNTHAMOL", 100, 100, 200, 200),  # match exact
        _pred("p-n1-dup", FieldType.NAME, "SYNTHAMOL", 102, 100, 202, 200),  # duplicate FP
        _pred("p-b1", FieldType.BATCH, "LOT WRONG", 100, 300, 200, 400),  # match wrong text
        _pred("p-extra", FieldType.STRENGTH, "500 mg", 700, 700, 800, 800),  # unmatched non-dup FP
        _pred("p-e1", FieldType.EXPIRY, None, 400, 300, 500, 400, obs=ObservationState.UNREADABLE),
    ]
    digest = "a" * 64
    manifest = _manifest(gt_list).model_copy(update={"image_digest": digest})
    m = evaluate_sample(manifest, preds, localization_target="slot")

    assert m.image_digest == digest
    assert m.gt_count == 4
    assert m.pred_count == 5
    assert m.matched_count == 3  # p-n1, p-b1, p-e1
    assert m.missed_gt_count == 1  # gt-n2
    assert m.unmatched_pred_count == 2  # p-n1-dup, p-extra
    assert m.readable_gt_count == 3
    assert m.unreadable_gt_count == 1
    assert m.abstained_pred_count == 1
    assert m.exact_transcription_accuracy == pytest.approx(0.5)  # 1 of 2 matched readable (n1)
    assert m.end_to_end_accuracy == pytest.approx(1.0 / 3.0)  # 1 of 3 readable GT (n1)
    assert m.per_field_recall["NAME"] == pytest.approx(0.5)
    assert m.per_field_recall["BATCH"] == pytest.approx(1.0)
    assert m.per_field_recall["EXPIRY"] == pytest.approx(1.0)
    assert m.per_field_recall["STRENGTH"] is None
    assert m.duplicate_prediction_rate == pytest.approx(1.0 / 5.0)  # only p-n1-dup


def test_evaluate_router_outcome_forwards_localization_target() -> None:
    gt = _gt_with_glyph(
        "gt-1",
        "NAME",
        "SYNTHAMOL",
        slot=(100, 100, 300, 200),
        glyph=(120, 120, 200, 180),
    )
    outcome = RouterOutcome(
        instances=[_pred("p-1", FieldType.NAME, "SYNTHAMOL", 120, 120, 200, 180)],
        model_used="gemini-helium",
    )
    m = evaluate_router_outcome(_manifest([gt]), outcome, localization_target="glyph")
    assert m.localization_target == "glyph"
    assert m.matched_count == 1
    assert m.end_to_end_accuracy == pytest.approx(1.0)


def test_evaluate_dual_localization_primary_and_sensitivity() -> None:
    gt = _gt_with_glyph(
        "gt-1",
        "NAME",
        "SYNTHAMOL",
        slot=(100, 100, 300, 200),
        glyph=(120, 120, 200, 180),
    )
    pred = _pred("p-1", FieldType.NAME, "SYNTHAMOL", 120, 120, 200, 180)
    dual = evaluate_dual_localization(
        _manifest([gt]),
        [pred],
        primary_iou_threshold=0.5,
        sensitivity_thresholds=(0.2, 0.5, 0.75),
    )

    assert dual.primary_iou_threshold == 0.5
    assert dual.slot_report.iou_threshold == 0.5
    assert dual.glyph_report.iou_threshold == 0.5
    assert dual.slot_report.f1 == 0.0
    assert dual.glyph_report.f1 == pytest.approx(1.0)
    assert set(dual.sensitivity_by_threshold.keys()) == {"0.20", "0.50", "0.75"}
    # At 0.20 threshold, tight glyph box (slot IoU 0.24) passes slot!
    assert dual.sensitivity_by_threshold["0.20"]["slot_f1"] == pytest.approx(1.0)
    assert dual.sensitivity_by_threshold["0.50"]["slot_f1"] == 0.0
    assert dual.sensitivity_by_threshold["0.75"]["glyph_f1"] == pytest.approx(1.0)


def test_cli_split_separation_and_three_arms(tmp_path) -> None:
    import json

    dev_out = tmp_path / "dev.json"
    held_out = tmp_path / "held_out.json"

    rc_dev = _run_cli(
        [
            "--mode",
            "offline",
            "--split",
            "dev",
            "--conditions",
            "clean",
            "--seed",
            "42",
            "--out",
            str(dev_out),
        ]
    )
    rc_held = _run_cli(
        [
            "--mode",
            "offline",
            "--split",
            "held_out",
            "--conditions",
            "clean",
            "--seed",
            "42",
            "--out",
            str(held_out),
        ]
    )
    assert rc_dev == 0
    assert rc_held == 0

    dev_data = json.loads(dev_out.read_text(encoding="utf-8"))
    held_data = json.loads(held_out.read_text(encoding="utf-8"))

    for key in ("helium_only", "helium_plus_neon", "helium_plus_neon_plus_crop"):
        assert key in dev_data
        assert key in held_data

    assert dev_data["designs"] == ["CG", "CH", "DG"]
    assert held_data["designs"] == ["CGJ", "BEG"]
    assert dev_data["localization_target"] == "glyph"
    assert held_data["localization_target"] == "glyph"

    dev_ids = {s["sample_id"] for s in dev_data["helium_only"]["samples"]}
    held_ids = {s["sample_id"] for s in held_data["helium_only"]["samples"]}
    assert dev_ids.isdisjoint(held_ids)

    dev_digests = set(dev_data["image_digests"].keys())
    held_digests = set(held_data["image_digests"].keys())
    assert len(dev_digests) == len(dev_ids)
    assert len(held_digests) == len(held_ids)
    assert dev_digests.isdisjoint(held_digests)


def test_cli_live_mode_requires_authorized_flag() -> None:
    with pytest.raises(SystemExit, match="authorized"):
        _run_cli(["--mode", "live", "--conditions", "clean"])


def test_cli_warns_on_overlapping_custom_designs(tmp_path) -> None:
    import json

    out_path = tmp_path / "overlap.json"
    rc = _run_cli(
        [
            "--mode",
            "offline",
            "--split",
            "held_out",
            "--designs",
            "CG",
            "--conditions",
            "clean",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert any("overlap" in note.lower() for note in data["helium_only"]["notes"])


# ---------------------------------------------------------------------------
# Section 10 — Real-World Evaluation Correctness
# ---------------------------------------------------------------------------
def _make_real_ref(
    occ_id: str,
    field_type: str,
    expected_raw: str | None,
    *,
    is_required: bool = True,
    visibility: str = "clear",
    status: str = "human_verified",
    human_confirmation_needed: bool = False,
    polygon_px: Polygon2D | None = None,
    approximate_only: bool = False,
    interference: str | None = None,
) -> RealPhotoRefOccurrence:
    return RealPhotoRefOccurrence(
        occurrence_id=occ_id,
        field_type=field_type,
        expected_raw=expected_raw,
        is_required=is_required,
        visibility=visibility,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        human_confirmation_needed=human_confirmation_needed,
        polygon_px=polygon_px,
        approximate_only=approximate_only,
        interference=interference,
    )


def test_real_photo_unconfirmed_ai_refs_suppress_formal_metrics() -> None:
    refs = [
        _make_real_ref(
            "r1",
            "NAME",
            "ALPHA",
            status="ai_candidate_unconfirmed",
            human_confirmation_needed=True,
            polygon_px=_poly(0, 0, 100, 20),
            approximate_only=False,
        ),
        _make_real_ref(
            "r2",
            "BATCH",
            None,
            visibility="unreadable",
            status="ai_candidate_unconfirmed",
            human_confirmation_needed=True,
            polygon_px=_poly(0, 30, 100, 50),
            approximate_only=False,
            interference="crease",
        ),
    ]
    preds = [_pred("p1", FieldType.NAME, "ALPHA", 0, 0, 100, 20)]
    rep = evaluate_real_photo_predictions("real-01", refs, preds)

    assert rep.reference_status == "ai_candidate_unconfirmed"
    assert rep.formal_metrics_allowed is False
    assert rep.precision is None
    assert rep.recall is None
    assert rep.f1 is None
    assert rep.strict_exact_accuracy is None
    assert rep.unicode_normalized_accuracy is None
    assert rep.mean_iou is None
    assert rep.required_gt_count == 2
    assert rep.readable_gt_count == 1
    assert rep.unreadable_or_partial_gt_count == 1
    assert any("r1" in item for item in rep.human_review_checklist)
    assert any("r2" in item for item in rep.human_review_checklist)


def test_real_photo_mixed_refs_suppress_formal_metrics() -> None:
    refs = [
        _make_real_ref(
            "r1", "NAME", "ALPHA", status="human_verified", polygon_px=_poly(0, 0, 100, 20)
        ),
        _make_real_ref(
            "r2",
            "STRENGTH",
            "500 mg",
            status="ai_candidate_unconfirmed",
            human_confirmation_needed=True,
            polygon_px=_poly(0, 30, 100, 50),
        ),
    ]
    preds = [
        _pred("p1", FieldType.NAME, "ALPHA", 0, 0, 100, 20),
        _pred("p2", FieldType.STRENGTH, "500 mg", 0, 30, 100, 50),
    ]
    rep = evaluate_real_photo_predictions("real-mix", refs, preds)
    assert rep.reference_status == "mixed"
    assert rep.formal_metrics_allowed is False
    assert rep.precision is None
    assert rep.f1 is None
    assert rep.strict_exact_accuracy is None
    assert rep.unicode_normalized_accuracy is None


def test_real_photo_human_verified_exact_polygons_strict_vs_normalized() -> None:
    refs = [
        _make_real_ref(
            "r-name",
            "NAME",
            "BrandX® 500",
            status="human_verified",
            polygon_px=_poly(0, 0, 100, 20),
            approximate_only=False,
        ),
        _make_real_ref(
            "r-str",
            "STRENGTH",
            "650 mg",
            status="human_verified",
            polygon_px=_poly(0, 30, 100, 50),
            approximate_only=False,
        ),
        _make_real_ref(
            "r-dev",
            "NAME",
            "क\u200dख",
            status="human_verified",
            polygon_px=_poly(0, 60, 100, 80),
            approximate_only=False,
        ),
        _make_real_ref(
            "r-dist",
            "OTHER_DISTRACTOR",
            "MRP 100",
            is_required=False,
            status="human_verified",
            polygon_px=_poly(0, 90, 100, 110),
            approximate_only=False,
        ),
    ]
    preds = [
        # Trademark + space vs hyphen: strict fails, normalized preserves '-' so differs cleanly
        _pred("p1", FieldType.NAME, "BrandX-500", 0, 0, 100, 20),
        # Trailing period difference: strict fails, normalized passes
        _pred("p2", FieldType.STRENGTH, "650 mg.", 0, 30, 100, 50),
        # ZWJ invisible joiner difference: strict fails, normalized passes
        _pred("p3", FieldType.NAME, "कख", 0, 60, 100, 80),
    ]
    rep = evaluate_real_photo_predictions("real-02", refs, preds, manual_review_required=False)
    assert rep.reference_status == "human_verified"
    assert rep.formal_metrics_allowed is True
    assert rep.localization_status == "polygon_iou"
    assert rep.required_gt_count == 3  # distractor excluded
    assert rep.matched_count == 3
    assert rep.precision == pytest.approx(1.0)
    assert rep.recall == pytest.approx(1.0)
    assert rep.f1 == pytest.approx(1.0)
    assert rep.mean_iou == pytest.approx(1.0)
    assert rep.strict_exact_accuracy == pytest.approx(0.0)
    assert rep.unicode_normalized_accuracy == pytest.approx(2.0 / 3.0)
    assert rep.manual_review_required is False
    assert rep.incorrect_accepted_count == 3


def test_real_photo_unicode_trademark_and_trailing_period_normalized() -> None:
    refs = [
        _make_real_ref(
            "r1",
            "NAME",
            "Nova™  100",
            status="human_verified",
            polygon_px=_poly(0, 0, 100, 20),
        ),
        _make_real_ref(
            "r2",
            "STRENGTH",
            "100 mg",
            status="human_verified",
            polygon_px=_poly(0, 30, 100, 50),
        ),
    ]
    preds = [
        _pred("p1", FieldType.NAME, "Nova 100", 0, 0, 100, 20),
        _pred("p2", FieldType.STRENGTH, "100 mg.", 0, 30, 100, 50),
    ]
    rep = evaluate_real_photo_predictions("real-norm", refs, preds)
    assert rep.strict_exact_accuracy == pytest.approx(0.0)
    assert rep.unicode_normalized_accuracy == pytest.approx(1.0)


def test_real_photo_nullable_unreadable_and_honest_abstention() -> None:
    refs = [
        _make_real_ref(
            "r-batch",
            "BATCH",
            None,
            visibility="unreadable",
            status="human_verified",
            polygon_px=_poly(0, 0, 100, 20),
            interference="glare",
        ),
        _make_real_ref(
            "r-exp",
            "EXPIRY",
            "EXP 04/2028",
            visibility="partial",
            status="human_verified",
            polygon_px=_poly(0, 30, 100, 50),
            interference="crease",
        ),
    ]
    preds = [
        _pred("p-batch", FieldType.BATCH, None, 0, 0, 100, 20, obs=ObservationState.UNREADABLE),
        _pred(
            "p-exp", FieldType.EXPIRY, "EXP 04/202", 0, 30, 100, 50, obs=ObservationState.PARTIAL
        ),
    ]
    rep = evaluate_real_photo_predictions("real-abs", refs, preds)
    assert rep.formal_metrics_allowed is True
    assert rep.readable_gt_count == 0
    assert rep.unreadable_or_partial_gt_count == 2
    assert rep.strict_exact_accuracy is None
    assert rep.unicode_normalized_accuracy is None
    assert rep.abstained_pred_count == 2
    assert rep.incorrect_accepted_count == 0
    assert rep.matched_count == 2
    assert len(rep.human_review_checklist) == 2


def test_real_photo_approximate_only_suppresses_fake_iou() -> None:
    refs = [
        _make_real_ref(
            "r1",
            "NAME",
            "ACME",
            status="human_verified",
            polygon_px=_poly(0, 0, 100, 20),
            approximate_only=True,
        ),
        _make_real_ref(
            "r2",
            "STRENGTH",
            "250 mg",
            status="human_verified",
            polygon_px=None,
            approximate_only=False,
        ),
    ]
    preds = [
        _pred("p1", FieldType.NAME, "ACME", 400, 400, 500, 420),
        _pred("p2", FieldType.STRENGTH, "250 mg", 400, 430, 500, 450),
    ]
    rep = evaluate_real_photo_predictions("real-approx", refs, preds)
    assert rep.formal_metrics_allowed is True
    assert rep.localization_status == "unavailable_approximate_only"
    assert rep.mean_iou is None
    assert rep.matched_count == 2
    assert rep.strict_exact_accuracy == pytest.approx(1.0)
    assert rep.unicode_normalized_accuracy == pytest.approx(1.0)


def test_real_photo_duplicates_fp_missed_and_incorrect_accepted() -> None:
    refs = [
        _make_real_ref(
            "r1", "NAME", "ALPHA", status="human_verified", polygon_px=_poly(0, 0, 100, 20)
        ),
        _make_real_ref(
            "r2", "STRENGTH", "500 mg", status="human_verified", polygon_px=_poly(0, 30, 100, 50)
        ),
        _make_real_ref(
            "r3", "BATCH", "LOT123", status="human_verified", polygon_px=_poly(0, 60, 100, 80)
        ),
    ]
    preds = [
        # Correct match for NAME
        _pred("p1", FieldType.NAME, "ALPHA", 0, 0, 100, 20),
        # Duplicate overlapping NAME -> unmatched FP
        _pred("p2", FieldType.NAME, "ALPHA", 2, 0, 98, 20),
        # Wrong text at exact STRENGTH box -> matched, incorrect_accepted_count += 1
        _pred("p3", FieldType.STRENGTH, "250 mg", 0, 30, 100, 50),
        # Extra unmatched EXPIRY -> false positive
        _pred("p4", FieldType.EXPIRY, "EXP 01/2029", 0, 90, 100, 110),
        # BATCH r3 missed completely
    ]
    rep = evaluate_real_photo_predictions("real-err", refs, preds)
    assert rep.matched_count == 2
    assert rep.missed_gt_count == 1
    assert rep.false_positive_count == 2
    assert rep.incorrect_accepted_count == 1
    assert rep.precision == pytest.approx(2.0 / 4.0)
    assert rep.recall == pytest.approx(2.0 / 3.0)
    assert rep.strict_exact_accuracy == pytest.approx(1.0 / 3.0)
    assert rep.unicode_normalized_accuracy == pytest.approx(1.0 / 3.0)


def test_real_photo_empty_references_suppress_formal_metrics() -> None:
    # Empty references with empty predictions AND with non-empty predictions must BOTH
    # refuse formal_metrics_allowed=True and emit None for every formal metric.
    for preds in ([], [_pred("p1", FieldType.NAME, "ALPHA", 0, 0, 100, 20)]):
        rep = evaluate_real_photo_predictions("real-empty", [], preds)
        assert rep.required_gt_count == 0
        assert rep.reference_status == "ai_candidate_unconfirmed"
        assert rep.formal_metrics_allowed is False
        assert rep.precision is None
        assert rep.recall is None
        assert rep.f1 is None
        assert rep.strict_exact_accuracy is None
        assert rep.unicode_normalized_accuracy is None
        assert rep.mean_iou is None
        assert any("no_required_references_supplied" in n for n in rep.notes)


def test_real_photo_distractor_only_references_suppress_formal_metrics() -> None:
    refs = [
        _make_real_ref(
            "d1",
            "OTHER_DISTRACTOR",
            "MRP 100",
            is_required=False,
            status="human_verified",
            polygon_px=_poly(0, 0, 100, 20),
        )
    ]
    rep = evaluate_real_photo_predictions("real-dist-only", refs, [])
    assert rep.required_gt_count == 0
    assert rep.reference_status == "ai_candidate_unconfirmed"
    assert rep.formal_metrics_allowed is False
    assert rep.precision is None
    assert rep.recall is None
    assert rep.f1 is None


def test_unicode_normalizer_preserves_superscripts_subscripts_and_fractions() -> None:
    assert _normalize_unicode_for_eval("10³ IU") != _normalize_unicode_for_eval("103 IU")
    assert _normalize_unicode_for_eval("10³ IU") == "10^3 iu"
    assert _normalize_unicode_for_eval("H₂O") != _normalize_unicode_for_eval("H2O")
    assert _normalize_unicode_for_eval("H₂O") == "h_2o"
    assert _normalize_unicode_for_eval("5½ mg") != _normalize_unicode_for_eval("51/2 mg")
    assert _normalize_unicode_for_eval("5½ mg") == "5 1/2 mg"
    assert _normalize_unicode_for_eval("¼ tablet") == "1/4 tablet"
    assert _normalize_unicode_for_eval("¾ mL") == "3/4 ml"
    # Verify inside evaluate_real_photo_predictions too
    refs = [
        _make_real_ref(
            "r1", "STRENGTH", "10³ IU", status="human_verified", polygon_px=_poly(0, 0, 100, 20)
        )
    ]
    preds = [_pred("p1", FieldType.STRENGTH, "103 IU", 0, 0, 100, 20)]
    rep = evaluate_real_photo_predictions("real-sup", refs, preds)
    assert rep.strict_exact_accuracy == pytest.approx(0.0)
    assert rep.unicode_normalized_accuracy == pytest.approx(0.0)
    assert rep.incorrect_accepted_count == 1
