"""Unit tests for generic automatic metric ruler detection, tick hierarchy, and fallbacks."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from backend.vision.errors import CoordinateMappingError
from backend.vision.pocket_geometry import PocketProposal
from backend.vision.ruler_calibration import (
    calibrate_from_known_dimension,
    calibrate_from_two_points,
    detect_ruler_and_measure_strip,
    render_ruler_calibration_overlay,
)


# ---------------------------------------------------------------------------
# Synthetic Ground-Truth Ruler + Blister Strip Generator
# ---------------------------------------------------------------------------
def _make_synthetic_ruler_scene(
    *,
    px_per_mm: float = 10.0,
    strip_length_mm: float = 80.0,
    strip_width_mm: float = 50.0,
    ruler_length_mm: float = 110.0,
    angle_deg: float = 0.0,
    opaque_ruler: bool = True,
    dual_scale_imperial: bool = False,
    blur_sigma: float = 0.0,
    glare_band: bool = False,
    partial_occlusion: bool = False,
    perspective_shear: float = 0.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Render a synthetic scene with exact ground-truth mm ruler and adjacent blister strip."""
    # Draw cleanly in canonical horizontal orientation, then rotate/warp as requested
    pad = 220
    ruler_px = round(ruler_length_mm * px_per_mm)
    strip_l_px = round(strip_length_mm * px_per_mm)
    strip_w_px = round(strip_width_mm * px_per_mm)
    ruler_h_px = max(72, round(22.0 * px_per_mm))

    canvas_w = max(900, ruler_px + 2 * pad)
    canvas_h = max(760, strip_w_px + ruler_h_px + 2 * pad)
    canvas = np.full((canvas_h, canvas_w, 3), (30, 32, 36), dtype=np.uint8)

    # Subtle realistic wood-grain desk texture
    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w]
    grain = (6.0 * np.sin(xx * 0.25) + 4.0 * np.cos(xx * 0.61 + yy * 0.02)).astype(np.int16)
    canvas = np.clip(canvas.astype(np.int16) + grain[:, :, None], 0, 255).astype(np.uint8)

    # Place blister strip above the ruler
    sx0 = (canvas_w - strip_l_px) // 2
    sy0 = (canvas_h - (strip_w_px + ruler_h_px + 18)) // 2
    cv2.rectangle(
        canvas, (sx0, sy0), (sx0 + strip_l_px, sy0 + strip_w_px), (195, 200, 206), thickness=-1
    )
    # Add 2x3 synthetic blister domes on the strip
    for r in range(2):
        for c in range(3):
            cx = sx0 + int((c + 0.5) * strip_l_px / 3)
            cy = sy0 + int((r + 0.5) * strip_w_px / 2)
            cv2.ellipse(
                canvas,
                (cx, cy),
                (max(8, int(strip_l_px * 0.09)), max(8, int(strip_w_px * 0.14))),
                0,
                0,
                360,
                (238, 240, 244),
                -1,
                cv2.LINE_AA,
            )

    # Place metric ruler just below the strip
    rx0 = (canvas_w - ruler_px) // 2
    ry0 = sy0 + strip_w_px + 18
    if opaque_ruler:
        cv2.rectangle(
            canvas, (rx0, ry0), (rx0 + ruler_px, ry0 + ruler_h_px), (225, 224, 214), thickness=-1
        )
        tick_col = (24, 26, 30)
    else:
        # Transparent plastic ruler over dark wood desk with specular bevel
        roi = canvas[ry0 : ry0 + ruler_h_px, rx0 : rx0 + ruler_px].astype(np.float32)
        roi = np.clip(roi * 0.65 + 72.0, 0, 255)
        # Bright top specular bevel highlight
        roi[:12, :] = np.clip(roi[:12, :] + 48.0, 0, 255)
        canvas[ry0 : ry0 + ruler_h_px, rx0 : rx0 + ruler_px] = roi.astype(np.uint8)
        cv2.rectangle(
            canvas, (rx0, ry0), (rx0 + ruler_px, ry0 + ruler_h_px), (175, 180, 186), thickness=2
        )
        tick_col = (12, 14, 18)

    # Draw exact 1 mm / 5 mm / 10 mm metric ticks along the TOP edge of the ruler
    n_mm = int(ruler_length_mm) - 4
    margin_px = round(2.0 * px_per_mm)
    tick_w = max(1, round(px_per_mm * 0.14))
    for k in range(n_mm + 1):
        xk = round(rx0 + margin_px + k * px_per_mm)
        if xk >= rx0 + ruler_px - 2:
            break
        if k % 10 == 0:
            tlen = round(max(18.0, min(ruler_h_px * 0.42, 3.6 * px_per_mm)))
        elif k % 5 == 0:
            tlen = round(max(13.0, min(ruler_h_px * 0.30, 2.5 * px_per_mm)))
        else:
            tlen = round(max(9.0, min(ruler_h_px * 0.20, 1.6 * px_per_mm)))
        cv2.line(canvas, (xk, ry0 + 1), (xk, ry0 + 1 + tlen), tick_col, thickness=tick_w)

    # Optional opposite 1/16 inch (1.5875 mm) imperial ticks along the BOTTOM edge
    if dual_scale_imperial:
        imp_step = 1.5875 * px_per_mm
        k = 0
        while True:
            xk = round(rx0 + margin_px + k * imp_step)
            if xk >= rx0 + ruler_px - 2:
                break
            if k % 16 == 0:
                tlen = round(max(18.0, min(ruler_h_px * 0.40, 3.4 * px_per_mm)))
            elif k % 8 == 0:
                tlen = round(max(14.0, min(ruler_h_px * 0.30, 2.6 * px_per_mm)))
            elif k % 4 == 0:
                tlen = round(max(11.0, min(ruler_h_px * 0.24, 2.0 * px_per_mm)))
            else:
                tlen = round(max(8.0, min(ruler_h_px * 0.18, 1.5 * px_per_mm)))
            cv2.line(
                canvas,
                (xk, ry0 + ruler_h_px - 1),
                (xk, ry0 + ruler_h_px - 1 - tlen),
                tick_col,
                thickness=tick_w,
            )
            k += 1

    # Optional bright specular glare patch across a section of the ruler
    if glare_band:
        gx0 = rx0 + int(ruler_px * 0.28)
        gx1 = rx0 + int(ruler_px * 0.44)
        glare = canvas[ry0 : ry0 + ruler_h_px, gx0:gx1].astype(np.float32)
        canvas[ry0 : ry0 + ruler_h_px, gx0:gx1] = np.clip(glare + 95.0, 0, 255).astype(np.uint8)

    # Optional partial occlusion covering ~15% of the ruler middle
    if partial_occlusion:
        ox0 = rx0 + int(ruler_px * 0.50)
        ox1 = rx0 + int(ruler_px * 0.64)
        cv2.rectangle(canvas, (ox0, ry0 - 6), (ox1, ry0 + ruler_h_px + 6), (52, 54, 58), -1)

    # Apply rotation around canvas center
    if abs(angle_deg) > 1e-3:
        if abs(angle_deg - 90.0) < 1e-3:
            canvas = cv2.rotate(canvas, cv2.ROTATE_90_CLOCKWISE)
        elif abs(angle_deg + 90.0) < 1e-3:
            canvas = cv2.rotate(canvas, cv2.ROTATE_90_COUNTERCLOCKWISE)
        else:
            ch, cw = canvas.shape[:2]
            m_rot = cv2.getRotationMatrix2D((cw * 0.5, ch * 0.5), angle_deg, 1.0)
            canvas = cv2.warpAffine(
                canvas,
                m_rot,
                (cw, ch),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(30, 32, 36),
            )

    # Optional perspective warp creating measurable scale gradient along the ruler
    if abs(perspective_shear) > 1e-3:
        ch, cw = canvas.shape[:2]
        src = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], dtype=np.float32)
        dy = perspective_shear * ch
        dx = perspective_shear * cw * 0.6
        dst = np.array(
            [[dx, dy], [cw - 1, 0], [cw - 1, ch - 1], [dx, ch - 1 - dy]], dtype=np.float32
        )
        h_mat = cv2.getPerspectiveTransform(src, dst)
        canvas = cv2.warpPerspective(
            canvas,
            h_mat,
            (cw, ch),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(30, 32, 36),
        )

    if blur_sigma > 0.0:
        canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=blur_sigma)

    return canvas, {
        "px_per_mm": px_per_mm,
        "strip_length_mm": strip_length_mm,
        "strip_width_mm": strip_width_mm,
    }


# ---------------------------------------------------------------------------
# 1. Rotation Invariance & Scale Accuracy Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("angle_deg", [0.0, 90.0, 15.0, -20.0])
def test_detect_ruler_across_rotations_0_90_15_minus20(angle_deg: float) -> None:
    img, gt = _make_synthetic_ruler_scene(
        px_per_mm=9.5,
        strip_length_mm=78.0,
        strip_width_mm=48.0,
        ruler_length_mm=105.0,
        angle_deg=angle_deg,
        opaque_ruler=True,
    )
    res = detect_ruler_and_measure_strip(img)
    assert res.status == "calibrated_single_axis"
    assert res.pixels_per_mm == pytest.approx(gt["px_per_mm"], rel=0.04)
    assert res.tick_count >= 35
    assert res.major_tick_count >= 3
    assert res.hierarchy_modulation_ratio is not None and res.hierarchy_modulation_ratio >= 1.15
    assert res.parallel_measurement is not None
    assert res.parallel_measurement.measurement_kind == "ruler_direct_parallel"
    assert res.parallel_measurement.mm == pytest.approx(gt["strip_length_mm"], rel=0.06)
    assert res.perpendicular_measurement is not None
    assert res.perpendicular_measurement.measurement_kind == "aspect_ratio_provisional_inferred"
    assert res.perpendicular_measurement.requires_human_confirmation is True


@pytest.mark.parametrize("scale_px_mm", [6.0, 10.5, 16.0, 21.0])
def test_detect_ruler_across_scales_6_to_22_px_per_mm_without_10x_error(
    scale_px_mm: float,
) -> None:
    ruler_mm = 70.0 if scale_px_mm >= 16.0 else 100.0
    strip_mm = 50.0 if scale_px_mm >= 16.0 else 72.0
    img, gt = _make_synthetic_ruler_scene(
        px_per_mm=scale_px_mm,
        strip_length_mm=strip_mm,
        strip_width_mm=38.0,
        ruler_length_mm=ruler_mm,
        angle_deg=0.0,
        opaque_ruler=(scale_px_mm != 10.5),
    )
    res = detect_ruler_and_measure_strip(img)
    assert res.status == "calibrated_single_axis"
    # Strictly rejects 10x, 5x, and 2x scale errors!
    assert res.pixels_per_mm == pytest.approx(gt["px_per_mm"], rel=0.035)
    assert res.parallel_measurement is not None
    assert res.parallel_measurement.mm == pytest.approx(gt["strip_length_mm"], rel=0.06)


def test_dual_scale_ruler_selects_metric_1mm_edge_over_imperial_1_16_inch() -> None:
    img, gt = _make_synthetic_ruler_scene(
        px_per_mm=8.5,
        strip_length_mm=75.0,
        strip_width_mm=48.0,
        ruler_length_mm=110.0,
        opaque_ruler=False,
        dual_scale_imperial=True,
    )
    res = detect_ruler_and_measure_strip(img)
    assert res.status == "calibrated_single_axis"
    # Must lock onto 8.5 px/mm (1 mm metric), NOT 13.49 px (1/16 inch)!
    assert res.pixels_per_mm == pytest.approx(gt["px_per_mm"], rel=0.035)
    assert res.diagnostics.get("dual_scale_imperial_rejected") is True


# ---------------------------------------------------------------------------
# 2. Robustness to Blur, Glare, Partial Occlusion & Perspective Gradient
# ---------------------------------------------------------------------------
def test_detect_ruler_survives_blur_glare_and_partial_occlusion() -> None:
    img, gt = _make_synthetic_ruler_scene(
        px_per_mm=10.0,
        strip_length_mm=82.0,
        strip_width_mm=50.0,
        ruler_length_mm=120.0,
        opaque_ruler=True,
        blur_sigma=1.1,
        glare_band=True,
        partial_occlusion=True,
    )
    res = detect_ruler_and_measure_strip(img)
    assert res.status == "calibrated_single_axis"
    assert res.pixels_per_mm == pytest.approx(gt["px_per_mm"], rel=0.04)
    assert res.tick_count >= 25


def test_detect_ruler_quantifies_perspective_gradient_and_flags_excessive_warp() -> None:
    # 1. Moderate perspective warp -> quantifies non-zero perspective drift across span
    img_mod, _gt_m = _make_synthetic_ruler_scene(
        px_per_mm=10.0,
        strip_length_mm=75.0,
        strip_width_mm=45.0,
        ruler_length_mm=110.0,
        opaque_ruler=True,
        perspective_shear=0.045,
    )
    res_mod = detect_ruler_and_measure_strip(img_mod)
    assert res_mod.status in ("calibrated_single_axis", "excessive_perspective")
    assert res_mod.perspective_span_drift_pct is not None
    assert res_mod.perspective_span_drift_pct > 1.5

    # 2. Extreme perspective warp -> honestly refuses single-axis calibration!
    img_ext, _gt_e = _make_synthetic_ruler_scene(
        px_per_mm=10.0,
        strip_length_mm=75.0,
        strip_width_mm=45.0,
        ruler_length_mm=110.0,
        opaque_ruler=True,
        perspective_shear=0.18,
    )
    res_ext = detect_ruler_and_measure_strip(img_ext)
    assert res_ext.status != "calibrated_single_axis"
    assert len(res_ext.retake_guidance) >= 1


# ---------------------------------------------------------------------------
# 3. Negative No-Ruler Images (Zero False Positives)
# ---------------------------------------------------------------------------
def test_negative_no_ruler_images_rejected_cleanly() -> None:
    # 1. Plain textured wood desk with no ruler
    h, w = 640, 800
    yy, xx = np.mgrid[0:h, 0:w]
    grain = np.clip(35 + 10 * np.sin(xx * 0.28) + 6 * np.cos(yy * 0.05), 0, 255).astype(np.uint8)
    wood = np.stack([grain, grain, grain], axis=-1)
    r_wood = detect_ruler_and_measure_strip(wood)
    assert r_wood.status == "no_ruler_detected"
    assert r_wood.confidence == 0.0
    assert len(r_wood.retake_guidance) >= 1

    # 2. 2D diamond-knurled blister strip with NO ruler (must NOT trigger false ruler ticks!)
    strip_only = wood.copy()
    kx, ky = np.meshgrid(np.arange(360), np.arange(460))
    knurl = (((kx + ky) % 6 < 3).astype(np.int16) ^ ((kx - ky) % 6 < 3).astype(np.int16)) * 2 - 1
    patch = np.clip(185 + knurl * 26, 0, 255).astype(np.uint8)
    strip_only[90:550, 220:580] = np.stack([patch, patch, patch], axis=-1)
    r_knurl = detect_ruler_and_measure_strip(strip_only)
    assert r_knurl.status == "no_ruler_detected"


# ---------------------------------------------------------------------------
# 4. Provisional Pocket Mm Metrics, Fallbacks & Overlay Renderer
# ---------------------------------------------------------------------------
def test_provisional_pocket_measurements_and_overlay_rendering() -> None:
    img, gt = _make_synthetic_ruler_scene(
        px_per_mm=9.0,
        strip_length_mm=80.0,
        strip_width_mm=50.0,
        ruler_length_mm=105.0,
    )
    pockets = [
        PocketProposal(
            pocket_id="P01",
            x_front_px=100.0,
            y_front_px=100.0,
            u_norm=0.25,
            v_norm=0.35,
            rx_norm=0.09,
            ry_norm=0.14,
            angle_deg=0.0,
            confidence=0.92,
            source="multi_cue_cv",
        ),
        PocketProposal(
            pocket_id="P02",
            x_front_px=300.0,
            y_front_px=100.0,
            u_norm=0.75,
            v_norm=0.35,
            rx_norm=0.09,
            ry_norm=0.14,
            angle_deg=0.0,
            confidence=0.92,
            source="multi_cue_cv",
        ),
    ]
    res = detect_ruler_and_measure_strip(
        img, front_pockets=pockets, front_strip_aspect=gt["strip_length_mm"] / gt["strip_width_mm"]
    )
    assert res.status == "calibrated_single_axis"
    assert len(res.pocket_measurements_mm) == 2
    pm0 = res.pocket_measurements_mm[0]
    assert pm0.provisional is True
    assert pm0.nearest_center_spacing_mm == pytest.approx(40.0, rel=0.08)
    assert pm0.width_mm > 5.0 and pm0.height_mm > 5.0
    assert pm0.min_edge_margin_mm > 0.0

    overlay = render_ruler_calibration_overlay(img, res)
    assert overlay.shape == (img.shape[0] + 112, img.shape[1], 3)
    assert overlay.dtype == np.uint8


def test_two_point_and_known_dimension_manual_fallbacks() -> None:
    quad = [(100.0, 100.0), (900.0, 100.0), (900.0, 600.0), (100.0, 600.0)]
    tp = calibrate_from_two_points(
        (100.0, 650.0),
        (600.0, 650.0),
        50.0,
        quad,
        front_pockets=[
            {"pocket_id": "P01", "u_norm": 0.5, "v_norm": 0.5, "rx_norm": 0.08, "ry_norm": 0.1}
        ],
        image_size_px=(1000, 800),
    )
    assert tp.pixels_per_mm == pytest.approx(10.0, abs=1e-4)
    assert tp.strip_width_mm == pytest.approx(80.0, abs=1e-2)
    assert tp.strip_height_mm == pytest.approx(50.0, abs=1e-2)
    assert len(tp.pocket_measurements_mm) == 1
    assert tp.requires_human_confirmation is True

    with pytest.raises(CoordinateMappingError):
        calibrate_from_two_points((10.0, 10.0), (12.0, 10.0), 50.0, quad)
    with pytest.raises(CoordinateMappingError):
        calibrate_from_two_points((10.0, 10.0), (200.0, 10.0), -5.0, quad)
    with pytest.raises(CoordinateMappingError):
        calibrate_from_two_points(
            (10.0, 10.0), (1200.0, 10.0), 50.0, quad, image_size_px=(1000, 800)
        )

    kd_w = calibrate_from_known_dimension(known_width_mm=90.0, strip_aspect_ratio=1.5)
    assert kd_w["strip_width_mm"] == 90.0
    assert kd_w["strip_height_mm"] == 60.0
    assert kd_w["width_measurement_kind"] == "known_dimension_manual"
    assert kd_w["height_measurement_kind"] == "aspect_ratio_provisional_inferred"

    kd_both = calibrate_from_known_dimension(known_width_mm=93.0, known_height_mm=61.0)
    assert kd_both["strip_width_mm"] == 93.0
    assert kd_both["strip_height_mm"] == 61.0

    with pytest.raises(CoordinateMappingError):
        calibrate_from_known_dimension()
    with pytest.raises(CoordinateMappingError):
        calibrate_from_known_dimension(known_width_mm=0.0)


def test_ruler_glare_gap_up_to_15mm_and_hud_responsive() -> None:
    img, gt = _make_synthetic_ruler_scene(px_per_mm=10.0, strip_length_mm=80.0, strip_width_mm=50.0)
    # Paint a 12 mm (120 px) specular glare gap right across the middle of the tick band
    cx = img.shape[1] // 2
    img_gap = img.copy()
    h = img_gap.shape[0]
    cv2.rectangle(img_gap, (cx - 60, int(h * 0.56)), (cx + 60, int(h * 0.80)), (252, 252, 252), -1)
    res = detect_ruler_and_measure_strip(
        img_gap, front_strip_aspect=gt["strip_length_mm"] / gt["strip_width_mm"]
    )
    assert res.status == "calibrated_single_axis"
    assert res.pixels_per_mm is not None
    assert res.pixels_per_mm == pytest.approx(gt["px_per_mm"], rel=0.05)

    # HUD stays fixed at 112px height on both full and narrow resized frames
    ov_full = render_ruler_calibration_overlay(img_gap, res)
    assert ov_full.shape == (img_gap.shape[0] + 112, img_gap.shape[1], 3)
    narrow = cv2.resize(img_gap, (480, 320))
    ov_narrow = render_ruler_calibration_overlay(narrow, res)
    assert ov_narrow.shape == (320 + 112, 480, 3)


def test_ruler_axis_swap_aligns_pocket_measurements_to_front_aspect() -> None:
    img, gt = _make_synthetic_ruler_scene(
        px_per_mm=10.0,
        strip_length_mm=80.0,
        strip_width_mm=50.0,
        angle_deg=90.0,
    )
    pockets = [
        PocketProposal(
            pocket_id="P01",
            x_front_px=200.0,
            y_front_px=200.0,
            u_norm=0.25,
            v_norm=0.50,
            rx_norm=0.10,
            ry_norm=0.14,
            angle_deg=0.0,
            confidence=0.92,
            source="multi_cue_cv",
        )
    ]
    res = detect_ruler_and_measure_strip(
        img,
        front_pockets=pockets,
        front_strip_aspect=gt["strip_length_mm"] / gt["strip_width_mm"],
    )
    assert res.status == "calibrated_single_axis"
    assert len(res.pocket_measurements_mm) == 1
    pm = res.pocket_measurements_mm[0]
    # Landscape front strip (80x50): rx_norm=0.10 -> w=16.0mm, ry_norm=0.14 -> h=14.0mm
    assert pm.width_mm == pytest.approx(16.0, rel=0.12)
    assert pm.height_mm == pytest.approx(14.0, rel=0.12)
