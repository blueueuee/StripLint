"""Generic automatic ruler detection, millimeter tick calibration, and provisional strip measurement.

Strictly deterministic and strip/ruler-agnostic: zero LLM calls, zero hardcoded
brand names, ruler colors, expected strip dimensions, coordinates, or filenames.
Handles horizontal, vertical, and tilted rulers (both transparent plastic and
opaque metal/wood/plastic) via multi-band tangential high-pass profiles, FFT +
autocorrelation fundamental period estimation, finite tick-termination checks,
and 1 mm / 5 mm / 10 mm tick-length hierarchy verification (including dual-scale
metric vs 1/16-inch imperial disambiguation).

Evidence & geometry boundary:
- A single straight ruler edge measures ONLY the axis parallel to the ruler
  (``measurement_kind="ruler_direct_parallel"``).
- The perpendicular axis is estimated provisionally from aspect ratio
  (``measurement_kind="aspect_ratio_provisional_inferred"``,
  ``requires_human_confirmation=True``) because a single ruler line cannot
  establish a full 2D metric planar homography or guarantee strip/ruler
  coplanarity.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from backend.vision.errors import CoordinateMappingError, RectificationError
from backend.vision.pocket_geometry import StripQuadProposal, detect_strip_quad

RulerCalibrationStatus = Literal[
    "calibrated_single_axis",
    "no_ruler_detected",
    "insufficient_ticks",
    "ambiguous_scale",
    "excessive_perspective",
    "low_confidence",
]

TickKind = Literal["minor_1mm", "medium_5mm", "major_10mm"]

MeasurementKind = Literal[
    "ruler_direct_parallel",
    "aspect_ratio_provisional_inferred",
    "two_point_manual",
    "known_dimension_manual",
]


# ---------------------------------------------------------------------------
# Typed Pydantic Models
# ---------------------------------------------------------------------------
class RulerTick(BaseModel):
    """One detected millimeter tick mark along the ruler's measurement edge."""

    model_config = ConfigDict(frozen=True)

    mm_index: int
    position_along_edge_px: float
    x_px: float
    y_px: float
    length_px: float = Field(ge=0.0)
    strength: float = Field(ge=0.0)
    kind: TickKind = "minor_1mm"
    residual_px: float = 0.0


class AxisMeasurement(BaseModel):
    """Physical length measurement along one strip axis with explicit provenance & uncertainty."""

    model_config = ConfigDict(frozen=True)

    axis: Literal["width", "height", "parallel", "perpendicular"]
    pixels: float = Field(gt=0.0)
    mm: float = Field(gt=0.0)
    uncertainty_mm: float = Field(ge=0.0)
    measurement_kind: MeasurementKind
    requires_human_confirmation: bool = True
    notes: str | None = None


class PocketMeasurementMm(BaseModel):
    """Provisional physical pocket dimensions derived from single-axis scale + aspect ratio."""

    model_config = ConfigDict(frozen=True)

    pocket_id: str = Field(min_length=1)
    center_x_mm: float
    center_y_mm: float
    width_mm: float = Field(gt=0.0)
    height_mm: float = Field(gt=0.0)
    nearest_center_spacing_mm: float | None = Field(default=None, ge=0.0)
    nearest_inter_pocket_gap_mm: float | None = None
    min_edge_margin_mm: float = Field(ge=0.0)
    uncertainty_mm: float = Field(ge=0.0)
    provisional: bool = True


class RulerCalibrationResult(BaseModel):
    """Complete output of automatic generic ruler detection and strip measurement."""

    model_config = ConfigDict(frozen=True)

    status: RulerCalibrationStatus
    confidence: float = Field(ge=0.0, le=1.0)
    pixels_per_mm: float | None = Field(default=None, gt=0.0)
    pixels_per_mm_uncertainty: float | None = Field(default=None, ge=0.0)
    ruler_angle_deg: float | None = None
    ruler_orientation: Literal["horizontal", "vertical", "tilted"] | None = None
    ruler_box_px: list[tuple[float, float]] = Field(default_factory=list)
    measurement_edge_px: list[tuple[float, float]] = Field(default_factory=list)
    strip_quad_px: list[tuple[float, float]] = Field(default_factory=list)
    calibration_span_px: list[tuple[float, float]] = Field(default_factory=list)
    ticks: list[RulerTick] = Field(default_factory=list)
    tick_count: int = Field(default=0, ge=0)
    major_tick_count: int = Field(default=0, ge=0)
    medium_tick_count: int = Field(default=0, ge=0)
    tick_residual_rmse_px: float | None = Field(default=None, ge=0.0)
    tick_residual_rmse_mm: float | None = Field(default=None, ge=0.0)
    perspective_slope_pct_per_100mm: float | None = None
    perspective_span_drift_pct: float | None = None
    hierarchy_modulation_ratio: float | None = Field(default=None, ge=0.0)
    parallel_measurement: AxisMeasurement | None = None
    perpendicular_measurement: AxisMeasurement | None = None
    strip_width_mm: float | None = Field(default=None, gt=0.0)
    strip_width_uncertainty_mm: float | None = Field(default=None, ge=0.0)
    strip_height_mm: float | None = Field(default=None, gt=0.0)
    strip_height_uncertainty_mm: float | None = Field(default=None, ge=0.0)
    pocket_measurements_mm: list[PocketMeasurementMm] = Field(default_factory=list)
    requires_human_confirmation: bool = True
    warnings: list[str] = Field(default_factory=list)
    retake_guidance: list[str] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class TwoPointCalibrationResult(BaseModel):
    """Manual fallback calibration from two user-picked points of known distance."""

    model_config = ConfigDict(frozen=True)

    p1_px: tuple[float, float]
    p2_px: tuple[float, float]
    span_px: float = Field(gt=0.0)
    known_distance_mm: float = Field(gt=0.0)
    pixels_per_mm: float = Field(gt=0.0)
    pixels_per_mm_uncertainty: float = Field(ge=0.0)
    strip_width_mm: float = Field(gt=0.0)
    strip_width_uncertainty_mm: float = Field(ge=0.0)
    strip_height_mm: float = Field(gt=0.0)
    strip_height_uncertainty_mm: float = Field(ge=0.0)
    pocket_measurements_mm: list[PocketMeasurementMm] = Field(default_factory=list)
    measurement_kind: MeasurementKind = "two_point_manual"
    requires_human_confirmation: bool = True
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal Image & Geometry Utilities
# ---------------------------------------------------------------------------
def _validate_rgb(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 32 or arr.shape[1] < 32:
        raise RectificationError(
            f"Expected RGB image array of shape (H>=32, W>=32, 3), got {arr.shape!r}"
        )
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _extract_pocket_measurements(
    front_pockets: Sequence[Any],
    strip_width_mm: float,
    strip_height_mm: float,
    rel_unc: float,
) -> list[PocketMeasurementMm]:
    """Compute provisional pocket physical metrics from normalized front pocket proposals."""
    items: list[tuple[str, float, float, float, float]] = []
    for idx, p in enumerate(front_pockets, start=1):
        if isinstance(p, Mapping):
            pid = str(p.get("pocket_id") or f"P{idx:02d}")
            u = float(p["u_norm"])
            v = float(p["v_norm"])
            rx = float(p.get("rx_norm", 0.05))
            ry = float(p.get("ry_norm", 0.05))
        else:
            pid = str(getattr(p, "pocket_id", f"P{idx:02d}"))
            u = float(p.u_norm)
            v = float(p.v_norm)
            rx = float(getattr(p, "rx_norm", 0.05))
            ry = float(getattr(p, "ry_norm", 0.05))
        cx = u * strip_width_mm
        cy = v * strip_height_mm
        pw = max(0.2, 2.0 * rx * strip_width_mm)
        ph = max(0.2, 2.0 * ry * strip_height_mm)
        items.append((pid, cx, cy, pw, ph))

    out: list[PocketMeasurementMm] = []
    for i, (pid, cx, cy, pw, ph) in enumerate(items):
        nearest_dist: float | None = None
        nearest_gap: float | None = None
        for j, (_pid2, cx2, cy2, pw2, ph2) in enumerate(items):
            if i == j:
                continue
            dx = cx2 - cx
            dy = cy2 - cy
            d = math.hypot(dx, dy)
            if nearest_dist is None or d < nearest_dist:
                nearest_dist = d
                ux = abs(dx) / max(1e-6, d)
                uy = abs(dy) / max(1e-6, d)
                r1 = 0.5 * (pw * ux + ph * uy)
                r2 = 0.5 * (pw2 * ux + ph2 * uy)
                nearest_gap = d - (r1 + r2)
        edge_margin = max(
            0.0,
            min(
                cx - 0.5 * pw,
                strip_width_mm - (cx + 0.5 * pw),
                cy - 0.5 * ph,
                strip_height_mm - (cy + 0.5 * ph),
            ),
        )
        unc = max(0.25, max(pw, ph) * rel_unc)
        out.append(
            PocketMeasurementMm(
                pocket_id=pid,
                center_x_mm=round(cx, 2),
                center_y_mm=round(cy, 2),
                width_mm=round(pw, 2),
                height_mm=round(ph, 2),
                nearest_center_spacing_mm=round(nearest_dist, 2)
                if nearest_dist is not None
                else None,
                nearest_inter_pocket_gap_mm=round(nearest_gap, 2)
                if nearest_gap is not None
                else None,
                min_edge_margin_mm=round(edge_margin, 2),
                uncertainty_mm=round(unc, 2),
                provisional=True,
            )
        )
    return out


def _mask_ruler_from_rgb(
    rgb: np.ndarray,
    ruler_box_px: list[tuple[float, float]],
) -> np.ndarray:
    """Replace detected ruler body region with median outer-border desk color before strip detection."""
    if len(ruler_box_px) != 4:
        return rgb
    h, w = rgb.shape[:2]
    bm_y = max(4, round(h * 0.05))
    bm_x = max(4, round(w * 0.05))
    border = np.concatenate(
        [
            rgb[:bm_y, :, :].reshape(-1, 3),
            rgb[h - bm_y :, :, :].reshape(-1, 3),
            rgb[:, :bm_x, :].reshape(-1, 3),
            rgb[:, w - bm_x :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_col = tuple(int(v) for v in np.median(border, axis=0))
    masked = rgb.copy()
    poly = np.round(np.asarray(ruler_box_px)).astype(np.int32)
    cv2.fillConvexPoly(masked, poly, bg_col)
    return masked


def _detect_strip_after_ruler_mask(
    rgb: np.ndarray,
    ruler_box_px: list[tuple[float, float]] | None = None,
) -> StripQuadProposal:
    """Detect the blister strip cleanly after masking out any detected ruler body."""
    work_rgb = _mask_ruler_from_rgb(rgb, ruler_box_px) if ruler_box_px else rgb
    quad = detect_strip_quad(work_rgb)
    if quad.found:
        pts = np.asarray(quad.corners_tl_tr_br_bl, dtype=np.float64)
        w1 = math.hypot(pts[1, 0] - pts[0, 0], pts[1, 1] - pts[0, 1])
        h1 = math.hypot(pts[3, 0] - pts[0, 0], pts[3, 1] - pts[0, 1])
        if max(w1, h1) / max(1.0, min(w1, h1)) <= 2.8:
            return quad
    return quad


# ---------------------------------------------------------------------------
# Rotation-Invariant Candidate Ruler Line Discovery
# ---------------------------------------------------------------------------
def _canonical_line_angle_deg(dx: float, dy: float) -> float:
    ang = math.degrees(math.atan2(dy, dx))
    while ang >= 90.0:
        ang -= 180.0
    while ang < -90.0:
        ang += 180.0
    return ang


def _discover_candidate_ruler_edges(
    gray: np.ndarray,
) -> list[tuple[tuple[float, float], tuple[float, float], float]]:
    """Discover long straight candidate ruler edges at ANY angle across the whole image.

    Combines multi-sensitivity Canny + ``HoughLinesP`` collinear clustering with a
    lightweight full-image horizontal/vertical sweep so even very faint transparent
    bevel edges on textured wood desks are always probed.
    """
    h, w = gray.shape[:2]
    min_dim = float(min(h, w))
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    # Higher Canny threshold favors sharp ruler bevel rails over diffuse desk wood grain
    edges = cv2.Canny(blur, 45, 130)
    min_len = max(90, round(min_dim * 0.24))
    raw_lines = cv2.HoughLinesP(
        edges,
        rho=1.0,
        theta=np.pi / 360.0,
        threshold=max(55, round(min_dim * 0.08)),
        minLineLength=min_len,
        maxLineGap=max(14, round(min_dim * 0.025)),
    )

    clusters: list[dict[str, Any]] = []
    if raw_lines is not None:
        for seg in raw_lines.reshape(-1, 4):
            x1, y1, x2, y2 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
            dx, dy = x2 - x1, y2 - y1
            slen = math.hypot(dx, dy)
            if slen < min_len * 0.7:
                continue
            ang = _canonical_line_angle_deg(dx, dy)
            rad = math.radians(ang)
            tx, ty = math.cos(rad), math.sin(rad)
            nx, ny = -ty, tx
            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            rho = mx * nx + my * ny
            matched = False
            for cl in clusters:
                da = abs(ang - cl["ang"])
                da = min(da, 180.0 - da)
                if da <= 2.2 and abs(rho - cl["rho"]) <= 12.0:
                    cl["pts"].extend([(x1, y1), (x2, y2)])
                    cl["total_len"] += slen
                    matched = True
                    break
            if not matched:
                clusters.append(
                    {"ang": ang, "rho": rho, "pts": [(x1, y1), (x2, y2)], "total_len": slen}
                )

    candidates: list[tuple[tuple[float, float], tuple[float, float], float, float]] = []
    for cl in clusters:
        pts_arr = np.asarray(cl["pts"], dtype=np.float32)
        if len(pts_arr) < 2:
            continue
        fitted = cv2.fitLine(pts_arr, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        vx, vy, x0, y0 = float(fitted[0]), float(fitted[1]), float(fitted[2]), float(fitted[3])
        ang = _canonical_line_angle_deg(vx, vy)
        rad = math.radians(ang)
        tx, ty = math.cos(rad), math.sin(rad)
        projs = (pts_arr[:, 0] - x0) * tx + (pts_arr[:, 1] - y0) * ty
        p_min, p_max = float(projs.min()), float(projs.max())
        span = p_max - p_min
        if span < min_dim * 0.28:
            continue
        # Extend line slightly along tangent (up to image bounds) so full ruler span is sampled
        pad = min_dim * 0.15
        p_start = (
            float(np.clip(x0 + (p_min - pad) * tx, 2.0, w - 3.0)),
            float(np.clip(y0 + (p_min - pad) * ty, 2.0, h - 3.0)),
        )
        p_end = (
            float(np.clip(x0 + (p_max + pad) * tx, 2.0, w - 3.0)),
            float(np.clip(y0 + (p_max + pad) * ty, 2.0, h - 3.0)),
        )
        mx, my = 0.5 * (p_start[0] + p_end[0]), 0.5 * (p_start[1] + p_end[1])
        if mx < 6.0 or mx > w - 7.0 or my < 6.0 or my > h - 7.0:
            continue
        candidates.append((p_start, p_end, ang, cl["total_len"]))

    # Deduplicate nearby collinear Hough lines (up to 48 Hough lines)
    candidates.sort(key=lambda c: -c[3])
    dedup: list[tuple[tuple[float, float], tuple[float, float], float]] = []
    for ps, pe, ang, _score in candidates:
        rad = math.radians(ang)
        nx, ny = -math.sin(rad), math.cos(rad)
        rho = 0.5 * (ps[0] + pe[0]) * nx + 0.5 * (ps[1] + pe[1]) * ny
        if any(
            min(abs(ang - da), 180.0 - abs(ang - da)) <= 2.2
            and abs(
                rho
                - (
                    0.5 * (dps[0] + dpe[0]) * (-math.sin(math.radians(da)))
                    + 0.5 * (dps[1] + dpe[1]) * math.cos(math.radians(da))
                )
            )
            <= 10.0
            for dps, dpe, da in dedup
        ):
            continue
        dedup.append((ps, pe, ang))
        if len(dedup) >= 48:
            break

    # Add coarse orthogonal fallback rails (every ~7% of image height/width) so faint transparent
    # horizontal or vertical rulers whose edges missed Canny are ALWAYS evaluated too!
    step_y = max(36, round(h * 0.065))
    for y_pos in range(step_y, h - step_y, step_y):
        dedup.append(((8.0, float(y_pos)), (float(w - 9), float(y_pos)), 0.0))
    step_x = max(36, round(w * 0.065))
    for x_pos in range(step_x, w - step_x, step_x):
        dedup.append(((float(x_pos), 8.0), (float(x_pos), float(h - 9)), -90.0))

    return dedup


# ---------------------------------------------------------------------------
# Periodic Tick-Comb Signal Processing, FFT + ACF & 1/5/10 mm Hierarchy
# ---------------------------------------------------------------------------
def _extract_oriented_band(
    gray: np.ndarray,
    p_start: tuple[float, float],
    p_end: tuple[float, float],
    normal_sign: float,
    depth_px: int,
) -> tuple[np.ndarray, tuple[float, float], tuple[float, float], int]:
    """Warp a straightened ``(depth_px, span_px)`` grayscale ROI along a candidate ruler edge."""
    dx = p_end[0] - p_start[0]
    dy = p_end[1] - p_start[1]
    raw_len = max(1e-6, math.hypot(dx, dy))
    span = max(32, round(raw_len))
    tx, ty = dx / raw_len, dy / raw_len
    nx, ny = -ty * normal_sign, tx * normal_sign

    src_pts = np.array(
        [
            [p_start[0], p_start[1]],
            [p_start[0] + (span - 1) * tx, p_start[1] + (span - 1) * ty],
            [p_start[0] + (depth_px - 1) * nx, p_start[1] + (depth_px - 1) * ny],
        ],
        dtype=np.float32,
    )
    dst_pts = np.array(
        [[0.0, 0.0], [float(span - 1), 0.0], [0.0, float(depth_px - 1)]],
        dtype=np.float32,
    )
    m_aff = cv2.getAffineTransform(src_pts, dst_pts)
    roi = cv2.warpAffine(
        gray,
        m_aff,
        (span, depth_px),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return roi, (tx, ty), (nx, ny), span


def _compute_tick_response_map(roi: np.ndarray) -> tuple[np.ndarray, int]:
    """Compute lighting-invariant 2D tick-mark response map ``(D, L)`` and dominant polarity."""
    f32 = roi.astype(np.float32)
    smooth_d = cv2.GaussianBlur(f32, (3, 5), 0)
    wide_s = cv2.GaussianBlur(smooth_d, (31, 5), 0)
    dark_ticks = np.maximum(0.0, wide_s - smooth_d)
    light_ticks = np.maximum(0.0, smooth_d - wide_s)

    d_lim = min(roi.shape[0], 34)
    e_dark = float(np.percentile(dark_ticks[2:d_lim, :], 95.0)) if d_lim > 4 else 0.0
    e_light = float(np.percentile(light_ticks[2:d_lim, :], 95.0)) if d_lim > 4 else 0.0
    if e_dark >= e_light * 0.9:
        return dark_ticks, -1
    return light_ticks, +1


def _estimate_period_fft_acf(
    sig: np.ndarray,
    *,
    min_period_px: float = 4.5,
    max_period_px: float = 34.0,
) -> tuple[float | None, float, dict[str, Any]]:
    """Estimate fundamental 1 mm period (px/mm) via combined FFT spectrum + autocorrelation."""
    n = len(sig)
    if n < 80:
        return None, 0.0, {}

    s = sig.astype(np.float64) - float(np.mean(sig))
    std = float(np.std(s))
    if std < 1e-4:
        return None, 0.0, {}
    s = s / std

    win = np.hanning(n)
    n_fft = 1 << math.ceil(math.log2(max(1024, n * 4)))
    spec = np.abs(np.fft.rfft(s * win, n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0)

    f_lo = 1.0 / max_period_px
    f_hi = 1.0 / min_period_px
    band = (freqs >= f_lo) & (freqs <= f_hi)
    if not np.any(band):
        return None, 0.0, {}

    band_spec = spec[band]
    band_freqs = freqs[band]
    med_spec = max(1e-9, float(np.median(band_spec)))
    top_k_idx = np.argsort(band_spec)[::-1][:12]

    acf_full = np.fft.irfft(np.abs(np.fft.rfft(s, n=n_fft)) ** 2, n=n_fft)[:n]
    acf = acf_full / max(1e-9, float(acf_full[0]))

    best_period: float | None = None
    best_score = 0.0
    best_diag: dict[str, Any] = {}

    cand_periods: list[float] = []
    for idx in top_k_idx:
        p = 1.0 / float(band_freqs[idx])
        for mult in (1.0, 0.5, 2.0, 0.1, 0.2):
            pm = p * mult
            if min_period_px <= pm <= max_period_px and not any(
                abs(pm - cp) < 0.15 for cp in cand_periods
            ):
                cand_periods.append(pm)

    for p in cand_periods:
        f1 = 1.0 / p
        i1 = round(f1 * n_fft)
        if i1 <= 1 or i1 >= len(spec) - 2:
            continue
        p1 = float(np.max(spec[max(0, i1 - 2) : min(len(spec), i1 + 3)])) / med_spec
        i2 = round(2.0 * f1 * n_fft)
        p2 = (
            float(np.max(spec[max(0, i2 - 2) : min(len(spec), i2 + 3)])) / med_spec
            if i2 < len(spec) - 2
            else 0.0
        )

        lag_vals: list[float] = []
        for m in (1, 2, 3, 4, 5, 10):
            lg = round(m * p)
            if 2 <= lg < n // 2:
                val = float(np.max(acf[max(1, lg - 1) : min(n, lg + 2)]))
                lag_vals.append(val)
        if len(lag_vals) < 3:
            continue
        acf_mean = float(np.mean(lag_vals[:4]))
        acf_5_10 = float(np.mean(lag_vals[4:])) if len(lag_vals) >= 5 else acf_mean

        # Reject 2x harmonic when half-period p/2 has comparable autocorrelation
        half_lg = round(0.5 * p)
        alias_pen = 1.0
        if half_lg >= int(min_period_px) and half_lg < n // 2:
            acf_half = float(np.max(acf[max(1, half_lg - 1) : min(n, half_lg + 2)]))
            if acf_half > 0.72 * max(0.05, lag_vals[0]):
                alias_pen = 0.20

        # Reject 5x / 10x cm-multiple when finer sub-period p/5 or p/10 has strong ACF!
        for div in (5.0, 10.0):
            sub_lg = round(p / div)
            if sub_lg >= int(min_period_px) and sub_lg < n // 2:
                acf_sub = float(np.max(acf[max(1, sub_lg - 1) : min(n, sub_lg + 2)]))
                if acf_sub > 0.30:
                    alias_pen *= 0.15

        if acf_mean <= 0.14 or p1 < 6.0:
            continue

        score = (
            alias_pen
            * math.log1p(p1 + 0.5 * p2)
            * max(0.0, acf_mean)
            * (0.7 + 0.6 * max(0.0, acf_5_10))
        )
        if score > best_score:
            best_score = score
            best_period = p
            best_diag = {
                "fft_snr_f1": round(p1, 2),
                "fft_snr_f2": round(p2, 2),
                "acf_mean_1_4": round(acf_mean, 4),
                "acf_5_10": round(acf_5_10, 4),
                "comb_score": round(score, 4),
            }

    return best_period, best_score, best_diag


def _extract_and_fit_ticks(
    resp_map: np.ndarray,
    depth_start: int,
    depth_end: int,
    period_est: float,
    p_start: tuple[float, float],
    tangent: tuple[float, float],
    normal: tuple[float, float],
) -> dict[str, Any] | None:
    """Detect millimeter ticks, measure finite lengths, verify mod-10 vs mod-8 hierarchy, & fit scale."""
    d_h, span = resp_map.shape
    sig = np.mean(resp_map[depth_start:depth_end, :], axis=0)
    sm_k = max(3, min(7, round(period_est * 0.25) | 1))
    sig_sm = cv2.GaussianBlur(sig.reshape(1, -1).astype(np.float32), (sm_k, 1), 0).ravel()

    loc_k = max(25, round(period_est * 5.0) | 1)
    loc_med = cv2.GaussianBlur(sig_sm.reshape(1, -1), (loc_k, 1), 0).ravel()
    loc_std = np.sqrt(
        np.maximum(
            1e-4,
            cv2.GaussianBlur(((sig_sm - loc_med) ** 2).reshape(1, -1), (loc_k, 1), 0).ravel(),
        )
    )
    global_floor = float(np.percentile(sig_sm, 55.0))

    min_sep = max(2, round(period_est * 0.62))
    raw_peaks: list[tuple[float, float]] = []
    for i in range(2, span - 2):
        val = float(sig_sm[i])
        if val < max(global_floor * 0.6, float(loc_med[i]) + 0.35 * float(loc_std[i])):
            continue
        if (
            val >= float(sig_sm[i - 1])
            and val >= float(sig_sm[i + 1])
            and (val > float(sig_sm[i - 1]) or val > float(sig_sm[i + 1]))
        ):
            y_l, y_c, y_r = float(sig_sm[i - 1]), val, float(sig_sm[i + 1])
            denom = y_l - 2.0 * y_c + y_r
            delta = 0.5 * (y_l - y_r) / denom if abs(denom) > 1e-6 else 0.0
            pos = float(i) + float(np.clip(delta, -0.5, 0.5))
            if raw_peaks and (pos - raw_peaks[-1][0]) < min_sep:
                if val > raw_peaks[-1][1]:
                    raw_peaks[-1] = (pos, val)
            else:
                raw_peaks.append((pos, val))

    if len(raw_peaks) < 12:
        return None

    positions = np.array([p[0] for p in raw_peaks], dtype=np.float64)
    strengths = np.array([p[1] for p in raw_peaks], dtype=np.float64)

    # RANSAC anchor selection for globally consistent integer millimeter lattice
    best_inliers: np.ndarray | None = None
    best_inlier_count = 0
    best_a = 0.0
    anchor_step = max(1, len(positions) // 25)
    tol = min(2.2, max(0.80, 0.22 * period_est))
    for ai in range(0, len(positions), anchor_step):
        p0 = float(positions[ai])
        ks = np.round((positions - p0) / period_est)
        res = np.abs(positions - (p0 + ks * period_est))
        mask = res <= tol
        cnt = int(np.count_nonzero(mask))
        if cnt > best_inlier_count:
            best_inlier_count = cnt
            best_inliers = mask
            best_a = p0

    if best_inliers is None or best_inlier_count < 12:
        return None

    inlier_pos = positions[best_inliers]
    inlier_str = strengths[best_inliers]
    inlier_k = np.round((inlier_pos - best_a) / period_est).astype(np.int64)
    by_k: dict[int, tuple[float, float]] = {}
    for pos, st, k in zip(inlier_pos.tolist(), inlier_str.tolist(), inlier_k.tolist(), strict=True):
        if k not in by_k or st > by_k[k][1]:
            by_k[k] = (pos, st)
    if len(by_k) < 12:
        return None

    k_sorted = sorted(by_k.keys())
    ks_u = np.array([k - k_sorted[0] for k in k_sorted], dtype=np.float64)
    pos_u = np.array([by_k[k][0] for k in k_sorted], dtype=np.float64)
    str_u = np.array([by_k[k][1] for k in k_sorted], dtype=np.float64)

    w_fit = np.sqrt(np.maximum(1e-3, str_u))
    b_lin, a_lin = np.polyfit(ks_u, pos_u, deg=1, w=w_fit)
    b_lin, a_lin = float(b_lin), float(a_lin)
    if b_lin <= 3.0 or b_lin >= 45.0:
        return None

    # Expand across full ruler span with refined period
    all_ks = np.round((positions - a_lin) / b_lin)
    all_res = np.abs(positions - (a_lin + all_ks * b_lin))
    refined_mask = all_res <= min(2.2, max(0.80, 0.22 * b_lin))
    by_k2: dict[int, tuple[float, float]] = {}
    res_by_k2: dict[int, float] = {}
    for pos, st, k, res_v in zip(
        positions[refined_mask].tolist(),
        strengths[refined_mask].tolist(),
        all_ks[refined_mask].astype(np.int64).tolist(),
        all_res[refined_mask].tolist(),
        strict=True,
    ):
        if k not in by_k2 or st > by_k2[k][1]:
            by_k2[k] = (pos, st)
            res_by_k2[k] = float(res_v)

    if len(by_k2) < 12:
        return None

    # Keep the longest contiguous/dense tick run (splits off stray noise far from the ruler body!)
    # Bridge glare gaps up to 15 mm when ticks on both sides match the fitted lattice <= 1.2 px.
    k_keys_all = sorted(by_k2.keys())
    runs: list[list[int]] = [[k_keys_all[0]]]
    for k in k_keys_all[1:]:
        prev_k = runs[-1][-1]
        gap = k - prev_k
        both_tight = res_by_k2[prev_k] <= 1.2 and res_by_k2[k] <= 1.2
        if gap <= 8 or (gap <= 15 and both_tight):
            runs[-1].append(k)
        else:
            runs.append([k])
    k_keys = max(runs, key=len)
    if len(k_keys) < 12:
        return None

    k0 = k_keys[0]
    ks_f = np.array([k - k0 for k in k_keys], dtype=np.float64)
    pos_f = np.array([by_k2[k][0] for k in k_keys], dtype=np.float64)
    str_f = np.array([by_k2[k][1] for k in k_keys], dtype=np.float64)

    w_f = np.sqrt(np.maximum(1e-3, str_f))
    c1_lin, c0_lin = np.polyfit(ks_f, pos_f, deg=1, w=w_f)
    lin_pred = c0_lin + c1_lin * ks_f
    lin_residuals = pos_f - lin_pred
    rmse_px = float(np.sqrt(np.mean(lin_residuals**2)))

    if len(ks_f) >= 20 and (ks_f[-1] - ks_f[0]) >= 25.0:
        c2, c1, c0 = np.polyfit(ks_f, pos_f, deg=2, w=w_f)
        k_mid = 0.5 * (ks_f[0] + ks_f[-1])
        scale_mid = max(1e-3, float(2.0 * c2 * k_mid + c1))
        scale_start = float(2.0 * c2 * ks_f[0] + c1)
        scale_end = float(2.0 * c2 * ks_f[-1] + c1)
        slope_pct_100mm = (2.0 * float(c2) * 100.0) / scale_mid * 100.0
        span_drift_pct = abs(scale_end - scale_start) / scale_mid * 100.0
        quad_pred = c2 * (ks_f**2) + c1 * ks_f + c0
        quad_rmse_px = float(np.sqrt(np.mean((pos_f - quad_pred) ** 2)))
    else:
        c2, c1, c0 = 0.0, float(c1_lin), float(c0_lin)
        slope_pct_100mm = 0.0
        span_drift_pct = 0.0
        quad_rmse_px = rmse_px

    # Measure each tick's physical length along depth (d) from depth_start inward
    tick_lengths: list[float] = []
    for pos in pos_f.tolist():
        col = int(np.clip(round(pos), 1, span - 2))
        profile_d = np.max(resp_map[:, max(0, col - 1) : min(span, col + 2)], axis=1)
        peak_d = float(np.max(profile_d[depth_start : min(d_h, depth_end + 4)]))
        thr_d = max(3.0, 0.32 * peak_d)
        end_d = depth_start
        below_run = 0
        for d in range(depth_start, d_h):
            if float(profile_d[d]) >= thr_d:
                end_d = d
                below_run = 0
            else:
                below_run += 1
                if below_run >= 3:
                    break
        tick_lengths.append(float(max(1, end_d - depth_start + 1)))

    len_arr = np.asarray(tick_lengths, dtype=np.float64)
    k_int = ks_f.astype(np.int64)

    # Finite tick-termination check: on a real ruler, minor ticks terminate well before depth_px;
    # on an infinite 2D knurled blister-foil sheet, periodic texture extends all the way through d_h!
    max_avail_depth = max(1.0, float(d_h - depth_start))
    med_tick_len = float(np.median(len_arr))
    finite_termination = med_tick_len <= 0.78 * max_avail_depth

    # Compare metric mod-10 hierarchy (1mm / 5mm / 10mm) vs imperial mod-8 hierarchy (1/16" / 1/4" / 1/2")
    best_phase = 0
    best_mod10_ratio = 1.0
    for ph in range(10):
        maj_m = (k_int % 10) == ph
        med_m = (k_int % 10) == ((ph + 5) % 10)
        min_m = (~maj_m) & (~med_m)
        if int(np.count_nonzero(maj_m)) < 2 or int(np.count_nonzero(min_m)) < 4:
            continue
        maj_len = float(np.median(len_arr[maj_m]))
        min_len = max(1.0, float(np.median(len_arr[min_m])))
        med_len = float(np.median(len_arr[med_m])) if np.any(med_m) else min_len
        ratio = 0.70 * (maj_len / min_len) + 0.30 * (med_len / min_len)
        if ratio > best_mod10_ratio:
            best_mod10_ratio = ratio
            best_phase = ph

    best_mod8_ratio = 1.0
    for ph in range(8):
        maj8 = (k_int % 8) == ph
        med8 = (k_int % 8) == ((ph + 4) % 8)
        min8 = (~maj8) & (~med8)
        if int(np.count_nonzero(maj8)) < 2 or int(np.count_nonzero(min8)) < 4:
            continue
        maj_len = float(np.median(len_arr[maj8]))
        min_len = max(1.0, float(np.median(len_arr[min8])))
        med_len = float(np.median(len_arr[med8])) if np.any(med8) else min_len
        ratio8 = 0.70 * (maj_len / min_len) + 0.30 * (med_len / min_len)
        best_mod8_ratio = max(best_mod8_ratio, ratio8)

    tx, ty = tangent
    nx, ny = normal
    ticks_out: list[RulerTick] = []
    for k_val, pos, st, tlen, res in zip(
        k_int.tolist(),
        pos_f.tolist(),
        str_f.tolist(),
        tick_lengths,
        lin_residuals.tolist(),
        strict=True,
    ):
        mod10 = k_val % 10
        if best_mod10_ratio >= 1.12 and mod10 == best_phase:
            kind: TickKind = "major_10mm"
        elif best_mod10_ratio >= 1.12 and mod10 == (best_phase + 5) % 10:
            kind = "medium_5mm"
        else:
            kind = "minor_1mm"
        ix = p_start[0] + pos * tx + depth_start * nx
        iy = p_start[1] + pos * ty + depth_start * ny
        ticks_out.append(
            RulerTick(
                mm_index=int(k_val),
                position_along_edge_px=round(float(pos), 2),
                x_px=round(float(ix), 2),
                y_px=round(float(iy), 2),
                length_px=round(float(tlen), 2),
                strength=round(float(st), 3),
                kind=kind,
                residual_px=round(float(res), 3),
            )
        )

    k_span = max(1, int(k_int[-1] - k_int[0]) + 1)
    fill_ratio = len(ticks_out) / float(k_span)

    # Compute center of tick run in image coordinates (for dual-scale opposite-edge pairing)
    mid_t = 0.5 * (ticks_out[0].position_along_edge_px + ticks_out[-1].position_along_edge_px)
    mid_x = p_start[0] + mid_t * tx + depth_start * nx
    mid_y = p_start[1] + mid_t * ty + depth_start * ny

    return {
        "px_per_mm": float(c1_lin),
        "c2": float(c2),
        "c1": float(c1),
        "c0": float(c0),
        "rmse_px": rmse_px,
        "quad_rmse_px": quad_rmse_px,
        "slope_pct_100mm": slope_pct_100mm,
        "span_drift_pct": span_drift_pct,
        "modulation_ratio": best_mod10_ratio,
        "mod8_ratio": best_mod8_ratio,
        "finite_termination": finite_termination,
        "med_tick_len_px": med_tick_len,
        "fill_ratio": fill_ratio,
        "ticks": ticks_out,
        "k_span": k_span,
        "mid_xy": (mid_x, mid_y),
    }


def _evaluate_candidate_edge(
    gray: np.ndarray,
    p_start: tuple[float, float],
    p_end: tuple[float, float],
    angle_deg: float,
) -> list[dict[str, Any]]:
    """Evaluate both normal sides and multi-depth bands of one candidate ruler edge."""
    h, w = gray.shape[:2]
    depth_px = max(56, min(104, round(min(h, w) * 0.09)))
    found: list[dict[str, Any]] = []

    for normal_sign in (+1.0, -1.0):
        roi, tangent, normal, span = _extract_oriented_band(
            gray, p_start, p_end, normal_sign, depth_px
        )
        resp_map, polarity = _compute_tick_response_map(roi)

        best_side: dict[str, Any] | None = None
        for d0 in (2, 12, 22, 32, 42):
            d1 = min(depth_px, d0 + 16)
            if d1 - d0 < 10:
                continue
            sig = np.mean(resp_map[d0:d1, :], axis=0)
            period_est, comb_score, comb_diag = _estimate_period_fft_acf(sig)
            if period_est is None or comb_score < 0.85:
                continue

            fit = _extract_and_fit_ticks(resp_map, d0, d1, period_est, p_start, tangent, normal)
            if fit is None:
                continue

            # 1D-tick anisotropy check over the actual matched tick span:
            # Straight perpendicular ruler ticks have high |dI/ds| and low |dI/dd| (aniso >= 1.75),
            # whereas 2D diamond-knurled blister foil has isotropic |dI/ds| ~ |dI/dd| (aniso <= 1.60).
            t_lo = max(0, math.floor(fit["ticks"][0].position_along_edge_px))
            t_hi = min(span, math.ceil(fit["ticks"][-1].position_along_edge_px) + 1)
            band_patch = roi[d0:d1, t_lo:t_hi]
            if band_patch.shape[1] < 24 or band_patch.shape[0] < 6:
                continue
            gx_b = np.abs(cv2.Sobel(band_patch, cv2.CV_32F, 1, 0, ksize=3))
            gy_b = np.abs(cv2.Sobel(band_patch, cv2.CV_32F, 0, 1, ksize=3))
            tick_aniso = float(np.mean(gx_b)) / max(1e-3, float(np.mean(gy_b)))
            fit["tick_anisotropy"] = tick_aniso
            if tick_aniso < 1.75:
                continue

            rel_rmse = fit["quad_rmse_px"] / max(1.0, fit["px_per_mm"])
            if rel_rmse > 0.16 or fit["fill_ratio"] < 0.45:
                continue

            # Strongly penalize infinite 2D foil-knurl texture (where ticks never terminate!)
            term_factor = 1.0 if fit["finite_termination"] else 0.20
            # Reward metric mod-10 hierarchy; penalize imperial mod-8-dominant edges!
            mod10 = fit["modulation_ratio"]
            mod8 = fit["mod8_ratio"]
            metric_pref = (
                1.25
                if (mod10 >= 1.15 and mod10 >= mod8 * 1.03)
                else (0.70 if (mod8 > mod10 * 1.12 and mod8 >= 1.25) else 1.0)
            )
            n_ticks = len(fit["ticks"])
            resid_factor = max(0.15, 1.0 - 4.0 * rel_rmse)
            total_score = (
                comb_score
                * math.sqrt(min(150.0, float(n_ticks)))
                * min(1.8, max(0.75, mod10))
                * metric_pref
                * term_factor
                * (0.4 + 0.6 * min(1.0, fit["fill_ratio"]))
                * resid_factor
            )

            if best_side is None or total_score > best_side["total_score"]:
                best_side = {
                    "total_score": total_score,
                    "comb_score": comb_score,
                    "comb_diag": comb_diag,
                    "fit": fit,
                    "p_start": p_start,
                    "p_end": p_end,
                    "angle_deg": angle_deg,
                    "tangent": tangent,
                    "normal": normal,
                    "depth_start": d0,
                    "depth_px": depth_px,
                    "span": span,
                    "polarity": polarity,
                }
        if best_side is not None:
            found.append(best_side)
    return found


def _select_metric_ruler_candidate(
    evals: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Select the metric 1 mm ruler edge, explicitly disambiguating dual-scale (1 mm vs 1/16 in) rulers."""
    if not evals:
        return None

    # Deduplicate evaluations pointing to the same physical tick edge (same angle & mid_xy within 25 px)
    evals.sort(key=lambda e: -e["total_score"])
    distinct: list[dict[str, Any]] = []
    for ev in evals:
        mx, my = ev["fit"]["mid_xy"]
        ang = ev["angle_deg"]
        if any(
            min(abs(ang - d["angle_deg"]), 180.0 - abs(ang - d["angle_deg"])) <= 4.0
            and math.hypot(mx - d["fit"]["mid_xy"][0], my - d["fit"]["mid_xy"][1]) <= 30.0
            for d in distinct
        ):
            continue
        distinct.append(ev)

    if not distinct:
        return None

    # Dual-scale ruler check (1/16 inch = 1.5875 mm):
    # If two parallel strong opposite edges exist (separated laterally by 45..360 px) whose
    # detected tick spacings have ratio in [1.48, 1.72], the COARSER edge is 1/16 inch imperial
    # and the FINER edge is 1 mm metric! Also record the opposite edge midpoint so the ruler
    # body normal direction is 100% unambiguous (never pointing onto the blister strip!).
    imperial_indices: set[int] = set()
    metric_indices: set[int] = set()
    opposite_mid_by_idx: dict[int, tuple[float, float]] = {}
    for i in range(len(distinct)):
        ei = distinct[i]
        if ei["comb_score"] < 1.2:
            continue
        pi = ei["fit"]["px_per_mm"]
        ai = ei["angle_deg"]
        mxi, myi = ei["fit"]["mid_xy"]
        for j in range(i + 1, len(distinct)):
            ej = distinct[j]
            if ej["comb_score"] < 1.2:
                continue
            aj = ej["angle_deg"]
            da = min(abs(ai - aj), 180.0 - abs(ai - aj))
            if da > 4.0:
                continue
            mxj, myj = ej["fit"]["mid_xy"]
            tx, ty = ei["tangent"]
            nx, ny = -ty, tx
            lat_sep = abs((mxj - mxi) * nx + (myj - myi) * ny)
            if not (45.0 <= lat_sep <= 360.0):
                continue
            pj = ej["fit"]["px_per_mm"]
            ratio = max(pi, pj) / max(1e-6, min(pi, pj))
            if 1.48 <= ratio <= 1.72:
                if pi > pj:
                    imperial_indices.add(i)
                    metric_indices.add(j)
                    opposite_mid_by_idx[j] = (mxi, myi)
                else:
                    imperial_indices.add(j)
                    metric_indices.add(i)
                    opposite_mid_by_idx[i] = (mxj, myj)

    ranked = sorted(
        range(len(distinct)),
        key=lambda idx: (
            0 if idx in imperial_indices else (2 if idx in metric_indices else 1),
            distinct[idx]["total_score"],
        ),
        reverse=True,
    )
    chosen_idx = ranked[0]
    chosen = distinct[chosen_idx]
    chosen["dual_scale_imperial_rejected"] = len(imperial_indices) > 0
    chosen["opposite_edge_mid_xy"] = opposite_mid_by_idx.get(chosen_idx)
    return chosen


# ---------------------------------------------------------------------------
# Public API: Generic Automatic Ruler Calibration & Fallbacks
# ---------------------------------------------------------------------------
def _rescale_ruler_result(
    res: RulerCalibrationResult,
    inv_scale: float,
    orig_w: int,
    orig_h: int,
) -> RulerCalibrationResult:
    """Scale pixel-space coordinates and px/mm values from a downscaled image back to original."""
    max_x = float(orig_w - 1)
    max_y = float(orig_h - 1)

    def _pt(p: tuple[float, float]) -> tuple[float, float]:
        return (
            round(float(np.clip(p[0] * inv_scale, 0.0, max_x)), 2),
            round(float(np.clip(p[1] * inv_scale, 0.0, max_y)), 2),
        )

    def _axis(m: AxisMeasurement | None) -> AxisMeasurement | None:
        if m is None:
            return None
        return m.model_copy(update={"pixels": round(m.pixels * inv_scale, 2)})

    scaled_ticks = [
        tk.model_copy(
            update={
                "position_along_edge_px": round(tk.position_along_edge_px * inv_scale, 2),
                "x_px": round(float(np.clip(tk.x_px * inv_scale, 0.0, max_x)), 2),
                "y_px": round(float(np.clip(tk.y_px * inv_scale, 0.0, max_y)), 2),
                "length_px": round(tk.length_px * inv_scale, 2),
                "residual_px": round(tk.residual_px * inv_scale, 3),
            }
        )
        for tk in res.ticks
    ]
    diag = dict(res.diagnostics)
    if "med_tick_len_px" in diag and isinstance(diag["med_tick_len_px"], (int, float)):
        diag["med_tick_len_px"] = round(float(diag["med_tick_len_px"]) * inv_scale, 2)
    if "depth_start_px" in diag and isinstance(diag["depth_start_px"], (int, float)):
        diag["depth_start_px"] = round(float(diag["depth_start_px"]) * inv_scale, 2)
    diag["downscale_factor"] = round(1.0 / inv_scale, 4)

    return res.model_copy(
        update={
            "pixels_per_mm": round(res.pixels_per_mm * inv_scale, 4)
            if res.pixels_per_mm is not None
            else None,
            "pixels_per_mm_uncertainty": round(res.pixels_per_mm_uncertainty * inv_scale, 4)
            if res.pixels_per_mm_uncertainty is not None
            else None,
            "ruler_box_px": [_pt(p) for p in res.ruler_box_px],
            "measurement_edge_px": [_pt(p) for p in res.measurement_edge_px],
            "strip_quad_px": [_pt(p) for p in res.strip_quad_px],
            "calibration_span_px": [_pt(p) for p in res.calibration_span_px],
            "ticks": scaled_ticks,
            "tick_residual_rmse_px": round(res.tick_residual_rmse_px * inv_scale, 3)
            if res.tick_residual_rmse_px is not None
            else None,
            "parallel_measurement": _axis(res.parallel_measurement),
            "perpendicular_measurement": _axis(res.perpendicular_measurement),
            "diagnostics": diag,
        }
    )


def detect_ruler_and_measure_strip(
    ruler_rgb: np.ndarray,
    *,
    front_pockets: Sequence[Any] | None = None,
    front_strip_aspect: float | None = None,
) -> RulerCalibrationResult:
    """Detect a metric millimeter ruler automatically and measure the adjacent blister strip.

    Handles horizontal, vertical, and tilted rulers (transparent plastic or opaque).
    Never fabricates calibration when no reliable periodic millimeter tick comb exists.
    """
    orig_arr = _validate_rgb(ruler_rgb)
    orig_h, orig_w = orig_arr.shape[:2]
    max_side = max(orig_h, orig_w)
    if max_side > 1600:
        scale = 1600.0 / float(max_side)
        work_w = max(1, round(orig_w * scale))
        work_h = max(1, round(orig_h * scale))
        work_arr = cv2.resize(orig_arr, (work_w, work_h), interpolation=cv2.INTER_AREA)
        scaled_res = detect_ruler_and_measure_strip(
            work_arr,
            front_pockets=front_pockets,
            front_strip_aspect=front_strip_aspect,
        )
        return _rescale_ruler_result(scaled_res, 1.0 / scale, orig_w, orig_h)
    arr = orig_arr
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # 1. Discover rotation-invariant candidate ruler edges across full image (ruler-first!)
    candidates = _discover_candidate_ruler_edges(gray)
    all_evals: list[dict[str, Any]] = []
    for ps, pe, ang in candidates:
        all_evals.extend(_evaluate_candidate_edge(gray, ps, pe, ang))

    best_eval = _select_metric_ruler_candidate(all_evals)

    # Strict no-ruler rejection gate (prevents false positives on knurled foil & wood grain)
    if (
        best_eval is None
        or best_eval["comb_score"] < 1.15
        or not best_eval["fit"]["finite_termination"]
        or best_eval["comb_diag"].get("acf_mean_1_4", 0.0) < 0.20
    ):
        strip_quad_fb = _detect_strip_after_ruler_mask(arr)
        return RulerCalibrationResult(
            status="no_ruler_detected",
            confidence=0.0,
            strip_quad_px=strip_quad_fb.corners_tl_tr_br_bl if strip_quad_fb.found else [],
            requires_human_confirmation=True,
            warnings=["No reliable periodic millimeter ruler tick comb was detected in the image."],
            retake_guidance=[
                "Place a metric millimeter ruler flat beside the blister strip on the same surface.",
                "Ensure at least 40 mm of crisp 1 mm / 5 mm / 10 mm tick marks are visible and in focus.",
                "Avoid severe glare directly across the tick marks, or use manual 2-point calibration.",
            ],
            diagnostics={
                "candidates_evaluated": len(candidates),
                "valid_comb_evals": len(all_evals),
            },
        )

    fit = best_eval["fit"]
    ticks: list[RulerTick] = fit["ticks"]
    n_ticks = len(ticks)
    px_per_mm = float(fit["px_per_mm"])
    rmse_px = float(fit["rmse_px"])
    quad_rmse_px = float(fit["quad_rmse_px"])
    rmse_mm = rmse_px / px_per_mm
    rel_rmse = quad_rmse_px / px_per_mm
    mod_ratio = float(fit["modulation_ratio"])
    slope_pct_100 = float(fit["slope_pct_100mm"])
    span_drift_pct = float(fit["span_drift_pct"])
    angle_deg = float(best_eval["angle_deg"])

    if abs(angle_deg) <= 10.0:
        orientation: Literal["horizontal", "vertical", "tilted"] = "horizontal"
    elif abs(abs(angle_deg) - 90.0) <= 10.0:
        orientation = "vertical"
    else:
        orientation = "tilted"

    # Compute measurement edge endpoints & ruler body box (inward into ruler body, never onto strip!)
    tx, ty = best_eval["tangent"]
    nx, ny = best_eval["normal"]
    d0 = float(best_eval["depth_start"])
    t_first = ticks[0].position_along_edge_px
    t_last = ticks[-1].position_along_edge_px
    e0 = (
        round(best_eval["p_start"][0] + t_first * tx + d0 * nx, 2),
        round(best_eval["p_start"][1] + t_first * ty + d0 * ny, 2),
    )
    e1 = (
        round(best_eval["p_start"][0] + t_last * tx + d0 * nx, 2),
        round(best_eval["p_start"][1] + t_last * ty + d0 * ny, 2),
    )

    # Determine inward body normal (bnx, bny) & ruler body width accurately:
    # If opposite edge was detected (dual-scale ruler), normal points directly toward it!
    bnx, bny = nx, ny
    box_depth = max(45.0, min(260.0, px_per_mm * 26.0))
    opp_mid = best_eval.get("opposite_edge_mid_xy")
    if opp_mid is not None:
        emx, emy = 0.5 * (e0[0] + e1[0]), 0.5 * (e0[1] + e1[1])
        proj_opp = (opp_mid[0] - emx) * bnx + (opp_mid[1] - emy) * bny
        if proj_opp < 0.0:
            bnx, bny = -bnx, -bny
            proj_opp = -proj_opp
        if 45.0 <= proj_opp <= 360.0:
            box_depth = proj_opp + 12.0

    ruler_box = [
        e0,
        e1,
        (round(e1[0] + box_depth * bnx, 2), round(e1[1] + box_depth * bny, 2)),
        (round(e0[0] + box_depth * bnx, 2), round(e0[1] + box_depth * bny, 2)),
    ]

    # Extend the ruler body mask across the FULL ruler length along tangent (not just the
    # matched tick sub-run!) starting 3 px into the ruler body so strip segmentation NEVER
    # bridges onto the uncalibrated lower/upper portion of an adjacent ruler!
    h_img, w_img = arr.shape[:2]
    full_ext = float(max(h_img, w_img)) * 1.1
    emx, emy = 0.5 * (e0[0] + e1[0]), 0.5 * (e0[1] + e1[1])
    ms0 = (emx - full_ext * tx + 3.0 * bnx, emy - full_ext * ty + 3.0 * bny)
    ms1 = (emx + full_ext * tx + 3.0 * bnx, emy + full_ext * ty + 3.0 * bny)
    full_ruler_mask_box = [
        ms0,
        ms1,
        (ms1[0] + (box_depth + 20.0) * bnx, ms1[1] + (box_depth + 20.0) * bny),
        (ms0[0] + (box_depth + 20.0) * bnx, ms0[1] + (box_depth + 20.0) * bny),
    ]

    # 2. Mask out full detected ruler body so strip segmentation NEVER swallows the adjacent ruler!
    strip_quad = _detect_strip_after_ruler_mask(arr, full_ruler_mask_box)
    strip_corners = strip_quad.corners_tl_tr_br_bl if strip_quad.found else []

    major_cnt = sum(1 for t in ticks if t.kind == "major_10mm")
    medium_cnt = sum(1 for t in ticks if t.kind == "medium_5mm")

    k_span_mm = max(1.0, float(fit["k_span"]))
    fit_se_px_mm = (rmse_px / max(1.0, k_span_mm)) * math.sqrt(12.0 / max(2, n_ticks))
    persp_unc_px_mm = 0.5 * (span_drift_pct / 100.0) * px_per_mm
    px_per_mm_unc = max(0.015 * px_per_mm, math.hypot(fit_se_px_mm, persp_unc_px_mm))

    # Confidence synthesis in [0, 1]
    c_comb = min(1.0, best_eval["comb_score"] / 2.8)
    c_ticks = min(1.0, n_ticks / 50.0)
    c_resid = max(0.0, min(1.0, 1.0 - rel_rmse / 0.14))
    c_hier = min(1.0, max(0.35, (mod_ratio - 0.90) / 0.55))
    c_persp = max(0.1, min(1.0, 1.0 - span_drift_pct / 18.0))
    confidence = round(
        float(
            np.clip(
                0.30 * c_comb + 0.25 * c_ticks + 0.20 * c_resid + 0.15 * c_hier + 0.10 * c_persp,
                0.0,
                1.0,
            )
        ),
        4,
    )

    warnings: list[str] = [
        (
            "Single-axis ruler calibration: direct measurement applies ONLY along the axis parallel to "
            "the ruler edge; perpendicular dimension is provisionally inferred from aspect ratio."
        ),
        (
            "Non-coplanarity disclaimer: a single ruler line does not establish a full 2D metric planar "
            "homography and assumes the strip face lies at the same camera distance as the ruler ticks."
        ),
    ]
    if best_eval.get("dual_scale_imperial_rejected"):
        warnings.append(
            "Dual-scale ruler detected (1 mm metric vs ~1.59x imperial 1/16-inch opposite edge); "
            "selected the finer 1 mm metric edge."
        )
    retake_guidance: list[str] = []

    status: RulerCalibrationStatus = "calibrated_single_axis"
    if n_ticks < 15:
        status = "insufficient_ticks"
        retake_guidance.append(
            f"Only {n_ticks} millimeter ticks were matched (need >= 15); frame more of the ruler clearly."
        )
    elif rel_rmse > 0.13 or best_eval["comb_score"] < 1.25:
        status = "ambiguous_scale"
        retake_guidance.append(
            "Tick spacing residual is too noisy for reliable scale lock; retake with sharper focus and less glare."
        )
    elif span_drift_pct > 12.0:
        status = "excessive_perspective"
        warnings.append(
            f"Detected {span_drift_pct:.1f}% scale drift along the ruler span (>12% limit), indicating tilted camera perspective."
        )
        retake_guidance.append(
            "Hold the camera directly overhead (parallel to the desk) to minimize perspective foreshortening."
        )
    elif confidence < 0.50:
        status = "low_confidence"
        retake_guidance.append(
            "Calibration confidence is low; improve lighting contrast on the ruler ticks or use 2-point manual fallback."
        )

    if mod_ratio < 1.12:
        warnings.append(
            f"Weak 5mm/10mm tick-length modulation (ratio={mod_ratio:.2f}); verify that ticks are 1 mm (not 1/16 inch or 0.5 mm)."
        )

    # 3. Measure strip parallel (direct) & perpendicular (provisional aspect-ratio) dimensions
    parallel_meas: AxisMeasurement | None = None
    perp_meas: AxisMeasurement | None = None
    strip_w_mm: float | None = None
    strip_w_unc: float | None = None
    strip_h_mm: float | None = None
    strip_h_unc: float | None = None
    cal_span_px: list[tuple[float, float]] = []
    pocket_meas: list[PocketMeasurementMm] = []

    if strip_quad.found and status == "calibrated_single_axis":
        sc_arr = np.asarray(strip_quad.corners_tl_tr_br_bl, dtype=np.float64)
        tl_q, tr_q, br_q, bl_q = sc_arr[0], sc_arr[1], sc_arr[2], sc_arr[3]
        top_vec = tr_q - tl_q
        bot_vec = br_q - bl_q
        left_vec = bl_q - tl_q
        right_vec = br_q - tr_q
        top_w = float(np.hypot(top_vec[0], top_vec[1]))
        bot_w = float(np.hypot(bot_vec[0], bot_vec[1]))
        left_h = float(np.hypot(left_vec[0], left_vec[1]))
        right_h = float(np.hypot(right_vec[0], right_vec[1]))
        edge_w = max(1.0, 0.5 * (top_w + bot_w))
        edge_h = max(1.0, 0.5 * (left_h + right_h))
        w_dir = 0.5 * (top_vec / max(1e-6, top_w) + bot_vec / max(1e-6, bot_w))
        h_dir = 0.5 * (left_vec / max(1e-6, left_h) + right_vec / max(1e-6, right_h))
        align_w = abs(float(w_dir[0] * tx + w_dir[1] * ty)) / max(
            1e-6, float(np.hypot(w_dir[0], w_dir[1]))
        )
        align_h = abs(float(h_dir[0] * tx + h_dir[1] * ty)) / max(
            1e-6, float(np.hypot(h_dir[0], h_dir[1]))
        )
        if align_w >= align_h:
            span_par_px = edge_w
            span_perp_px = edge_h
            par_edges = [(tl_q, tr_q), (bl_q, br_q)]
        else:
            span_par_px = edge_h
            span_perp_px = edge_w
            par_edges = [(tl_q, bl_q), (tr_q, br_q)]

        rel_x = sc_arr[:, 0] - best_eval["p_start"][0]
        rel_y = sc_arr[:, 1] - best_eval["p_start"][1]
        t_proj = rel_x * tx + rel_y * ty
        t_min, t_max = float(t_proj.min()), float(t_proj.max())

        s_mid = 0.5 * (t_min + t_max)
        k_at_mid = (s_mid - float(fit["c0"])) / max(1e-3, px_per_mm)
        k_clamped = float(np.clip(k_at_mid, float(ticks[0].mm_index), float(ticks[-1].mm_index)))
        local_px_per_mm = float(2.0 * fit["c2"] * k_clamped + fit["c1"])
        if not (0.7 * px_per_mm <= local_px_per_mm <= 1.3 * px_per_mm):
            local_px_per_mm = px_per_mm

        par_mm = span_par_px / local_px_per_mm
        rel_scale_unc = px_per_mm_unc / max(1e-3, local_px_per_mm)
        edge_loc_unc_mm = 2.5 / local_px_per_mm
        par_unc_mm = math.hypot(par_mm * rel_scale_unc, edge_loc_unc_mm)

        best_edge = min(
            par_edges,
            key=lambda ed: abs(
                (0.5 * (ed[0][0] + ed[1][0]) - e0[0]) * nx
                + (0.5 * (ed[0][1] + ed[1][1]) - e0[1]) * ny
            ),
        )
        cal_span_px = [
            (round(float(best_edge[0][0]), 2), round(float(best_edge[0][1]), 2)),
            (round(float(best_edge[1][0]), 2), round(float(best_edge[1][1]), 2)),
        ]

        if front_strip_aspect is not None and front_strip_aspect > 0.0:
            img_par_is_long = span_par_px >= span_perp_px
            long_over_short = max(front_strip_aspect, 1.0 / front_strip_aspect)
            perp_mm = par_mm / long_over_short if img_par_is_long else par_mm * long_over_short
            perp_note = (
                f"Inferred from caller front_strip_aspect={front_strip_aspect:.3f}; "
                "not directly calibrated by a perpendicular ruler."
            )
        else:
            perp_mm = par_mm * (span_perp_px / span_par_px)
            perp_note = (
                "Inferred from strip aspect ratio in ruler photo; "
                "not directly calibrated by a perpendicular ruler."
            )
        perp_unc_mm = math.hypot(perp_mm * math.hypot(rel_scale_unc, 0.035), edge_loc_unc_mm)

        parallel_meas = AxisMeasurement(
            axis="parallel",
            pixels=round(span_par_px, 2),
            mm=round(par_mm, 2),
            uncertainty_mm=round(par_unc_mm, 2),
            measurement_kind="ruler_direct_parallel",
            requires_human_confirmation=True,
            notes=f"Measured directly along {orientation} ruler at {local_px_per_mm:.3f} px/mm.",
        )
        perp_meas = AxisMeasurement(
            axis="perpendicular",
            pixels=round(span_perp_px, 2),
            mm=round(perp_mm, 2),
            uncertainty_mm=round(perp_unc_mm, 2),
            measurement_kind="aspect_ratio_provisional_inferred",
            requires_human_confirmation=True,
            notes=perp_note,
        )

        if abs(tx) >= abs(ty):
            strip_w_mm, strip_w_unc = round(par_mm, 2), round(par_unc_mm, 2)
            strip_h_mm, strip_h_unc = round(perp_mm, 2), round(perp_unc_mm, 2)
        else:
            strip_h_mm, strip_h_unc = round(par_mm, 2), round(par_unc_mm, 2)
            strip_w_mm, strip_w_unc = round(perp_mm, 2), round(perp_unc_mm, 2)

        if front_pockets:
            w_for_front, h_for_front = strip_w_mm, strip_h_mm
            if front_strip_aspect is not None and front_strip_aspect > 0.0:
                front_is_landscape = front_strip_aspect >= 1.0
                ruler_is_landscape = w_for_front >= h_for_front
                if (
                    front_is_landscape != ruler_is_landscape
                    and abs(front_strip_aspect - 1.0) > 0.05
                ):
                    w_for_front, h_for_front = h_for_front, w_for_front
            pocket_meas = _extract_pocket_measurements(
                front_pockets, w_for_front, h_for_front, math.hypot(rel_scale_unc, 0.03)
            )

    return RulerCalibrationResult(
        status=status,
        confidence=confidence,
        pixels_per_mm=round(px_per_mm, 4),
        pixels_per_mm_uncertainty=round(px_per_mm_unc, 4),
        ruler_angle_deg=round(angle_deg, 2),
        ruler_orientation=orientation,
        ruler_box_px=ruler_box,
        measurement_edge_px=[e0, e1],
        strip_quad_px=strip_corners,
        calibration_span_px=cal_span_px,
        ticks=ticks,
        tick_count=n_ticks,
        major_tick_count=major_cnt,
        medium_tick_count=medium_cnt,
        tick_residual_rmse_px=round(rmse_px, 3),
        tick_residual_rmse_mm=round(rmse_mm, 4),
        perspective_slope_pct_per_100mm=round(slope_pct_100, 3),
        perspective_span_drift_pct=round(span_drift_pct, 3),
        hierarchy_modulation_ratio=round(mod_ratio, 3),
        parallel_measurement=parallel_meas,
        perpendicular_measurement=perp_meas,
        strip_width_mm=strip_w_mm,
        strip_width_uncertainty_mm=strip_w_unc,
        strip_height_mm=strip_h_mm,
        strip_height_uncertainty_mm=strip_h_unc,
        pocket_measurements_mm=pocket_meas,
        requires_human_confirmation=True,
        warnings=warnings,
        retake_guidance=retake_guidance,
        diagnostics={
            "candidates_evaluated": len(candidates),
            "valid_comb_evals": len(all_evals),
            "comb_score": round(best_eval["comb_score"], 4),
            "comb_diag": best_eval["comb_diag"],
            "tick_anisotropy": round(float(fit.get("tick_anisotropy", 0.0)), 3),
            "mod8_ratio": round(float(fit["mod8_ratio"]), 3),
            "dual_scale_imperial_rejected": bool(best_eval.get("dual_scale_imperial_rejected")),
            "finite_termination": bool(fit["finite_termination"]),
            "med_tick_len_px": round(float(fit["med_tick_len_px"]), 2),
            "fill_ratio": round(float(fit["fill_ratio"]), 4),
            "k_span_mm": int(fit["k_span"]),
            "polarity": int(best_eval["polarity"]),
            "depth_start_px": int(best_eval["depth_start"]),
        },
    )


def calibrate_from_two_points(
    p1_px: tuple[float, float],
    p2_px: tuple[float, float],
    known_distance_mm: float,
    strip_quad_px: Sequence[Sequence[float]],
    *,
    front_pockets: Sequence[Any] | None = None,
    image_size_px: tuple[int, int] | None = None,
) -> TwoPointCalibrationResult:
    """Manual fallback calibration from two reviewer-clicked reference points of known mm span."""
    if not (math.isfinite(known_distance_mm) and known_distance_mm > 0.0):
        raise CoordinateMappingError(
            f"known_distance_mm must be finite and positive, got {known_distance_mm!r}"
        )
    x1, y1 = float(p1_px[0]), float(p1_px[1])
    x2, y2 = float(p2_px[0]), float(p2_px[1])
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        raise CoordinateMappingError("Reference points p1_px and p2_px must be finite")
    if image_size_px is not None:
        iw, ih = int(image_size_px[0]), int(image_size_px[1])
        for px, py in ((x1, y1), (x2, y2)):
            if px < 0.0 or px > iw or py < 0.0 or py > ih:
                raise CoordinateMappingError(
                    f"Reference point ({px}, {py}) lies outside image bounds ({iw}x{ih})"
                )
    span_px = math.hypot(x2 - x1, y2 - y1)
    if span_px < 5.0:
        raise CoordinateMappingError(
            f"Two-point reference span ({span_px:.2f} px) is too short for reliable calibration"
        )
    if len(strip_quad_px) != 4:
        raise CoordinateMappingError(
            f"strip_quad_px must contain 4 TL/TR/BR/BL corners, got {len(strip_quad_px)}"
        )

    pts = [(float(p[0]), float(p[1])) for p in strip_quad_px]
    top_w = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
    bot_w = math.hypot(pts[2][0] - pts[3][0], pts[2][1] - pts[3][1])
    left_h = math.hypot(pts[3][0] - pts[0][0], pts[3][1] - pts[0][1])
    right_h = math.hypot(pts[2][0] - pts[1][0], pts[2][1] - pts[1][1])
    strip_w_px = max(1.0, 0.5 * (top_w + bot_w))
    strip_h_px = max(1.0, 0.5 * (left_h + right_h))

    px_per_mm = span_px / known_distance_mm
    click_rel_unc = math.hypot(2.8 / span_px, 0.02)
    px_per_mm_unc = px_per_mm * click_rel_unc

    strip_w_mm = strip_w_px / px_per_mm
    strip_h_mm = strip_h_px / px_per_mm
    strip_w_unc = math.hypot(strip_w_mm * click_rel_unc, 2.0 / px_per_mm)
    strip_h_unc = math.hypot(strip_h_mm * math.hypot(click_rel_unc, 0.03), 2.0 / px_per_mm)

    pocket_meas = (
        _extract_pocket_measurements(front_pockets, strip_w_mm, strip_h_mm, click_rel_unc)
        if front_pockets
        else []
    )
    return TwoPointCalibrationResult(
        p1_px=(round(x1, 2), round(y1, 2)),
        p2_px=(round(x2, 2), round(y2, 2)),
        span_px=round(span_px, 2),
        known_distance_mm=round(known_distance_mm, 3),
        pixels_per_mm=round(px_per_mm, 4),
        pixels_per_mm_uncertainty=round(px_per_mm_unc, 4),
        strip_width_mm=round(strip_w_mm, 2),
        strip_width_uncertainty_mm=round(strip_w_unc, 2),
        strip_height_mm=round(strip_h_mm, 2),
        strip_height_uncertainty_mm=round(strip_h_unc, 2),
        pocket_measurements_mm=pocket_meas,
        warnings=[
            (
                "Manual two-point calibration assumes uniform isotropic scale across both strip axes "
                "and coplanarity with the clicked reference span."
            )
        ],
    )


def calibrate_from_known_dimension(
    known_width_mm: float | None = None,
    known_height_mm: float | None = None,
    strip_aspect_ratio: float = 1.5,
) -> dict[str, Any]:
    """Manual fallback deriving strip dimensions from one or both reviewer-entered mm values."""
    if not (math.isfinite(strip_aspect_ratio) and strip_aspect_ratio > 0.0):
        raise CoordinateMappingError(
            f"strip_aspect_ratio must be finite and positive, got {strip_aspect_ratio!r}"
        )
    if known_width_mm is None and known_height_mm is None:
        raise CoordinateMappingError("Provide at least one of known_width_mm or known_height_mm")
    if known_width_mm is not None and not (math.isfinite(known_width_mm) and known_width_mm > 0.0):
        raise CoordinateMappingError(f"known_width_mm must be positive, got {known_width_mm!r}")
    if known_height_mm is not None and not (
        math.isfinite(known_height_mm) and known_height_mm > 0.0
    ):
        raise CoordinateMappingError(f"known_height_mm must be positive, got {known_height_mm!r}")

    if known_width_mm is not None and known_height_mm is not None:
        w_mm = float(known_width_mm)
        h_mm = float(known_height_mm)
        w_kind: MeasurementKind = "known_dimension_manual"
        h_kind: MeasurementKind = "known_dimension_manual"
    elif known_width_mm is not None:
        w_mm = float(known_width_mm)
        h_mm = w_mm / strip_aspect_ratio
        w_kind = "known_dimension_manual"
        h_kind = "aspect_ratio_provisional_inferred"
    else:
        assert known_height_mm is not None
        h_mm = float(known_height_mm)
        w_mm = h_mm * strip_aspect_ratio
        w_kind = "aspect_ratio_provisional_inferred"
        h_kind = "known_dimension_manual"

    return {
        "strip_width_mm": round(w_mm, 2),
        "strip_height_mm": round(h_mm, 2),
        "width_measurement_kind": w_kind,
        "height_measurement_kind": h_kind,
        "strip_aspect_ratio_used": round(strip_aspect_ratio, 4),
        "requires_human_confirmation": True,
    }


# ---------------------------------------------------------------------------
# Visual Diagnostic Overlay Renderer
# ---------------------------------------------------------------------------
def render_ruler_calibration_overlay(
    ruler_rgb: np.ndarray,
    result: RulerCalibrationResult,
) -> np.ndarray:
    """Render an RGB diagnostic overlay showing ruler box, ticks, strip quad, span, & HUD."""
    canvas = _validate_rgb(ruler_rgb).copy()
    h, w = canvas.shape[:2]

    # 1. Strip boundary quad (cyan)
    if len(result.strip_quad_px) == 4:
        s_pts = np.round(np.asarray(result.strip_quad_px)).astype(np.int32)
        cv2.polylines(canvas, [s_pts], True, (56, 189, 248), 4, cv2.LINE_AA)

    # 2. Detected ruler body box (green)
    if len(result.ruler_box_px) == 4:
        r_pts = np.round(np.asarray(result.ruler_box_px)).astype(np.int32)
        cv2.polylines(canvas, [r_pts], True, (34, 197, 94), 3, cv2.LINE_AA)

    # 3. Measurement edge line (lime)
    if len(result.measurement_edge_px) == 2:
        p0 = (round(result.measurement_edge_px[0][0]), round(result.measurement_edge_px[0][1]))
        p1 = (round(result.measurement_edge_px[1][0]), round(result.measurement_edge_px[1][1]))
        cv2.line(canvas, p0, p1, (74, 222, 128), 2, cv2.LINE_AA)

    # 4. Color-coded ticks: major 10mm = red, medium 5mm = amber, minor 1mm = soft mint/white
    tick_colors: dict[TickKind, tuple[int, int, int]] = {
        "major_10mm": (239, 68, 68),
        "medium_5mm": (245, 158, 11),
        "minor_1mm": (220, 252, 231),
    }
    tick_radii: dict[TickKind, int] = {
        "major_10mm": 5,
        "medium_5mm": 4,
        "minor_1mm": 2,
    }
    for tk in result.ticks:
        cx, cy = round(tk.x_px), round(tk.y_px)
        if 0 <= cx < w and 0 <= cy < h:
            cv2.circle(canvas, (cx, cy), tick_radii[tk.kind], tick_colors[tk.kind], -1, cv2.LINE_AA)

    # 5. Calibration span bracket (pink/magenta) + centered "{mm:.1f} mm" pill badge
    if len(result.calibration_span_px) == 2:
        c0 = (round(result.calibration_span_px[0][0]), round(result.calibration_span_px[0][1]))
        c1 = (round(result.calibration_span_px[1][0]), round(result.calibration_span_px[1][1]))
        cv2.line(canvas, c0, c1, (236, 72, 153), 4, cv2.LINE_AA)
        cv2.circle(canvas, c0, 7, (236, 72, 153), -1, cv2.LINE_AA)
        cv2.circle(canvas, c1, 7, (236, 72, 153), -1, cv2.LINE_AA)

        span_mm = (
            result.parallel_measurement.mm
            if result.parallel_measurement is not None
            else result.strip_width_mm
        )
        if span_mm is not None:
            pill_text = f"{span_mm:.1f} mm"
            p_font = cv2.FONT_HERSHEY_SIMPLEX
            p_scale = float(np.clip(w / 1400.0, 0.45, 0.72))
            p_thick = 2 if p_scale >= 0.55 else 1
            (tw, th), baseline = cv2.getTextSize(pill_text, p_font, p_scale, p_thick)
            pad_x, pad_y = 10, 6
            bw = tw + 2 * pad_x
            bh = th + baseline + 2 * pad_y
            mx = (c0[0] + c1[0]) // 2
            my = (c0[1] + c1[1]) // 2
            bx0 = int(np.clip(mx - bw // 2, 4, max(4, w - bw - 4)))
            by0 = int(np.clip(my - bh // 2, 4, max(4, h - bh - 4)))
            cv2.rectangle(canvas, (bx0, by0), (bx0 + bw, by0 + bh), (18, 22, 30), -1)
            cv2.rectangle(canvas, (bx0, by0), (bx0 + bw, by0 + bh), (236, 72, 153), 2, cv2.LINE_AA)
            cv2.putText(
                canvas,
                pill_text,
                (bx0 + pad_x, by0 + pad_y + th),
                p_font,
                p_scale,
                (248, 250, 252),
                p_thick,
                cv2.LINE_AA,
            )

    # 6. Top HUD banner (plain English, fixed hud_h=112, dynamically scaled so text never clips)
    hud_h = 112
    out = np.zeros((h + hud_h, w, 3), dtype=np.uint8)
    out[:hud_h, :, :] = (18, 22, 30)
    out[hud_h:, :, :] = canvas

    status_col = (34, 197, 94) if result.status == "calibrated_single_axis" else (239, 68, 68)
    cv2.rectangle(out, (0, 0), (w, 8), status_col, -1)

    prefix = (
        "Ruler scale measured"
        if result.status == "calibrated_single_axis"
        else "Ruler check needed"
    )
    if result.strip_width_mm is not None and result.strip_height_mm is not None:
        line1 = (
            f"{prefix} | Width: {result.strip_width_mm:.1f} mm | "
            f"Height: {result.strip_height_mm:.1f} mm"
        )
    else:
        line1 = f"{prefix} | Strip dimensions unavailable"
    line2 = (
        f"Cyan = strip edge | Green = ruler marks ({result.tick_count}) | Pink = measured width"
    )

    max_text_w = max(80, w - 28)

    def _fit_scale(text: str, base_scale: float, thickness: int) -> float:
        s = float(np.clip(base_scale * min(1.15, max(0.55, w / 900.0)), 0.30, 0.72))
        tw, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, s, thickness)[0]
        if tw > max_text_w and tw > 0:
            s = max(0.28, s * (max_text_w / float(tw)))
        return s

    s1 = _fit_scale(line1, 0.62, 2)
    s2 = _fit_scale(line2, 0.48, 1)
    cv2.putText(
        out, line1, (14, 48), cv2.FONT_HERSHEY_SIMPLEX, s1, (248, 250, 252), 2, cv2.LINE_AA
    )
    cv2.putText(
        out, line2, (14, 86), cv2.FONT_HERSHEY_SIMPLEX, s2, (203, 213, 225), 1, cv2.LINE_AA
    )
    return out
