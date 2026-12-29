"""TDD tests for deterministic OCR partial-evidence recovery and crop previews."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image

from backend.vision.ocr_evidence import (
    audit_cached_extractions,
    extract_partial_ocr_evidence,
    generate_deterministic_crop_previews,
    is_incomplete_fragment_text,
)
from shared.schemas.api import ExtractResponse
from shared.schemas.enums import EvidenceLevel, FieldType, ObservationState, ReviewState
from shared.schemas.geometry import Point2D, Polygon2D
from shared.schemas.models import Instance, SourceRevision


def _poly(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(
        points=[
            Point2D(x=x0, y=y0),
            Point2D(x=x1, y=y0),
            Point2D(x=x1, y=y1),
            Point2D(x=x0, y=y1),
        ]
    )


def _make_extract(instances: list[Instance]) -> ExtractResponse:
    rev = SourceRevision(
        revision_id="rev-ocr-test-1",
        design_id="design-ocr-test",
        product_id="prod-ocr-test",
        source_permission="synthetic_fixture",
        artifact_digest=hashlib.sha256(b"ocr").hexdigest(),
        side="foil_back",
        width=900.0,
        height=1600.0,
        unit="px",
        scale_evidence="uncalibrated_px",
        evidence_level=EvidenceLevel.PHOTO_AUDIT,
        reviewer="model:gemini-4-neon",
    )
    return ExtractResponse(
        revision=rev,
        instances=instances,
        model_used="gemini-4-neon",
        manual_review_required=True,
    )


def test_unreadable_batch_recovers_partial_display_without_mutating_raw_none() -> None:
    batch_inst = Instance(
        instance_id="inst-p2-bat",
        type=FieldType.BATCH,
        raw=None,
        original_raw=None,
        polygon=_poly(623.0, 881.0, 653.0, 1109.0),
        observation_state=ObservationState.UNREADABLE,
        review_state=ReviewState.UNREVIEWED,
        issue=(
            "Character between '5S' and '2437' in 'B.NO.5S...2437' is obscured by "
            "foil embossing/shadow and overlapping print."
        ),
    )
    ext = _make_extract([batch_inst])
    pass1 = {
        "response": {
            "model_used": "gemini-helium",
            "instances": [
                {
                    "instance_id": "inst-p1-bat",
                    "type": "BATCH",
                    "raw": "B.NO.5S...2437",
                    "observation_state": "partial",
                    "polygon": _poly(625.0, 861.0, 653.0, 1112.0).model_dump(),
                    "issue": "Character between '5S' and '2437' is obscured.",
                }
            ],
        }
    }
    trace = {
        "unresolved_issues": [
            (
                "inst-crop-000-abc: BATCH marked unreadable with no readable text "
                "(Interior character between '5S' and '2437' in 'B.NO.5S[?]2437' is obscured by dimple embossing.)"
            )
        ],
        "crops": [{"instance_id": "inst-p2-bat", "crop_bbox_px": [609, 867, 666, 1122]}],
    }

    ev_list = extract_partial_ocr_evidence(ext, pass1_extract=pass1, call_trace=trace)
    assert len(ev_list) == 1
    ev = ev_list[0]
    assert ev.raw is None  # MUST remain None internally!
    assert ev.verified_value is None
    assert ev.visible_prefix == "5S"
    assert ev.visible_suffix == "2437"
    assert ev.display_candidate == "B.NO.5S?2437"
    assert ev.display_is_placeholder is True
    assert ev.uncertainty_status == "unreadable_with_partial_evidence"
    assert ev.is_vertical_text is True
    assert ev.crop_bbox_px == [609, 867, 666, 1122]
    assert ev.requires_human_confirmation is True
    assert {c["pass"] for c in ev.previous_pass_candidates} == {"pass1", "targeted_crop"}


def test_incomplete_fragment_detection_catches_cut_edge_stubs() -> None:
    assert is_incomplete_fragment_text("-500", "partial", "prefix cut off") is True
    assert is_incomplete_fragment_text("-650", "visible", None) is True
    assert is_incomplete_fragment_text("Brand-", "visible", None) is True
    assert is_incomplete_fragment_text("B.NO.5S...2437", "visible", None) is True
    assert is_incomplete_fragment_text("Brand Name IP", "partial", "bottom edge") is True
    assert is_incomplete_fragment_text("Brand-500", "visible", None) is False
    assert is_incomplete_fragment_text("500 mg", "visible", None) is False


def test_deterministic_crop_previews_rotates_vertical_and_is_reproducible() -> None:
    img = np.full((300, 200, 3), 210, dtype=np.uint8)
    # Draw crisp dark stripe inside a tall vertical box (h=120, w=24)
    img[90:210, 88:112] = (200, 200, 200)
    img[110:190, 96:104] = (20, 20, 20)
    vpoly = _poly(88.0, 90.0, 112.0, 210.0)

    out1 = generate_deterministic_crop_previews(img, vpoly, pad_px=10, scale=3)
    out2 = generate_deterministic_crop_previews(img, vpoly, pad_px=10, scale=3)

    expected_keys = {
        "original",
        "oriented_magnified",
        "oriented_magnified_alt",
        "clahe_contrast",
        "sharpened",
        "grayscale",
        "adaptive_threshold",
    }
    assert set(out1.keys()) == expected_keys
    for k in expected_keys:
        assert out1[k] == out2[k]  # 100% deterministic bytes!
        assert len(out1[k]) > 0

    with Image.open(io.BytesIO(out1["original"])) as orig_im:
        assert orig_im.height > orig_im.width
    with Image.open(io.BytesIO(out1["oriented_magnified"])) as mag_im:
        # Rotated horizontal + scaled 3x
        assert mag_im.width > mag_im.height
        assert mag_im.width == orig_im.height * 3
    with Image.open(io.BytesIO(out1["oriented_magnified_alt"])) as alt_im:
        assert alt_im.width > alt_im.height
        alt_gray = np.asarray(alt_im.convert("L"), dtype=np.uint8)
    with Image.open(io.BytesIO(out1["grayscale"])) as gray_im:
        got_gray = np.asarray(gray_im, dtype=np.uint8)
    # Enhanced variants on vertical crops must use -90 CW upright base (oriented_magnified_alt).
    assert np.allclose(got_gray, alt_gray, atol=2)

    # Asymmetric marker at top of vertical box distinguishes +90 CCW vs -90 CW unambiguously
    asym = np.full((300, 200, 3), 240, dtype=np.uint8)
    asym[95:115, 92:108] = (10, 10, 10)  # dark dot near top edge of vertical crop
    out_asym = generate_deterministic_crop_previews(asym, vpoly, pad_px=10, scale=2)
    with Image.open(io.BytesIO(out_asym["oriented_magnified"])) as ccw_im:
        ccw_l = np.asarray(ccw_im.convert("L"))
    with Image.open(io.BytesIO(out_asym["oriented_magnified_alt"])) as cw_im:
        cw_l = np.asarray(cw_im.convert("L"))
    with Image.open(io.BytesIO(out_asym["grayscale"])) as g_im:
        g_l = np.asarray(g_im)
    # Top edge maps to LEFT under +90 CCW and RIGHT under -90 CW -> grayscale matches -90 CW
    mid_x = g_l.shape[1] // 2
    assert float(ccw_l[:, :mid_x].mean()) < float(ccw_l[:, mid_x:].mean())
    assert float(cw_l[:, mid_x:].mean()) < float(cw_l[:, :mid_x].mean())
    assert float(g_l[:, mid_x:].mean()) < float(g_l[:, :mid_x].mean())


def test_audit_cached_extractions_on_real_stage4_cache_if_present() -> None:
    live_dir = Path("tmp/real_results_stage4/live_runs")
    samples_dir = Path("tmp/real_samples")
    if not live_dir.exists() or not samples_dir.exists():
        return
    report = audit_cached_extractions(live_dir, samples_dir)
    assert report["gemini_calls_made"] == 0
    assert report["reference_status"] == "ai_candidate_unconfirmed"
    assert report["strips"]["strip04"]["status"] == "EXCLUDED_PENDING_PII_CONFIRMATION"
    assert report["strips"]["strip01"]["mfg_mrp_qty_leaks"] == []
    assert report["strips"]["strip02"]["unreadable_count"] == 1
    assert report["strips"]["strip03"]["mfg_mrp_qty_leaks"] == []
    s2_bat = next(
        e for e in report["strips"]["strip02"]["partial_evidence"] if e["field_type"] == "BATCH"
    )
    assert s2_bat["raw"] is None
    assert s2_bat["display_candidate"] == "B.NO.5S?2437"
    assert s2_bat["display_is_placeholder"] is True
