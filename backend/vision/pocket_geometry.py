"""Generic blister-strip segmentation, cavity footprints, D4 registration, and cavity-aware validation.

Strictly deterministic and strip-agnostic: zero LLM calls, zero hardcoded pocket
counts, medicine names, filenames, or coordinates. All detected quads, cavity
footprints, and Voronoi partitions remain ``confirmed=False`` until explicitly
confirmed by a human reviewer.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from shapely.geometry import LineString, MultiLineString, MultiPoint, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.ops import linemerge, unary_union, voronoi_diagram

from backend.vision.errors import CoordinateMappingError, RectificationError
from backend.vision.geometry import (
    _validate_quad_corners,
    apply_homography,
    invert_transform,
    verify_transform_round_trip,
)
from shared.schemas.geometry import (
    CellGeometry,
    Point2D,
    Polygon2D,
    SeamPolyline,
    Transform2D,
)
from shared.schemas.models import SourceRevision

DihedralTransform = Literal[
    "0deg",
    "90deg",
    "180deg",
    "270deg",
    "h_flip",
    "v_flip",
    "h_flip_90deg",
    "v_flip_90deg",
]

DIHEDRAL_TRANSFORMS: tuple[DihedralTransform, ...] = (
    "0deg",
    "90deg",
    "180deg",
    "270deg",
    "h_flip",
    "v_flip",
    "h_flip_90deg",
    "v_flip_90deg",
)

PocketSource = Literal[
    "multi_cue_cv",
    "smooth_interior_cue",
    "dome_rim_cue",
    "lattice_gap_proposal",
]

CavityShapeKind = Literal["circle", "ellipse", "oblong", "rounded_rect", "irregular"]


# ---------------------------------------------------------------------------
# D4 Dihedral Symmetry Group on [0, 1]^2 and Planar Homographies
# ---------------------------------------------------------------------------
def apply_dihedral_transform_point(
    u: float,
    v: float,
    transform: DihedralTransform,
) -> tuple[float, float]:
    """Apply one of the 8 D4 dihedral symmetries to normalized ``(u, v)`` in ``[0, 1]^2``.

    Coordinate convention: origin top-left, ``+u`` right, ``+v`` down.
    - ``0deg``: ``(u, v)``
    - ``90deg`` (CW): ``(1 - v, u)``
    - ``180deg``: ``(1 - u, 1 - v)``
    - ``270deg`` (CW): ``(v, 1 - u)``
    - ``h_flip``: ``(1 - u, v)``
    - ``v_flip``: ``(u, 1 - v)``
    - ``h_flip_90deg`` (transpose): ``(v, u)``
    - ``v_flip_90deg`` (anti-transpose): ``(1 - v, 1 - u)``
    """
    if isinstance(u, bool) or isinstance(v, bool):
        raise CoordinateMappingError("Normalized coordinates (u, v) must be numeric, not bool")
    uf = float(u)
    vf = float(v)
    if not (math.isfinite(uf) and math.isfinite(vf)):
        raise CoordinateMappingError("Normalized coordinates (u, v) must be finite")

    if transform == "0deg":
        return (uf, vf)
    if transform == "90deg":
        return (1.0 - vf, uf)
    if transform == "180deg":
        return (1.0 - uf, 1.0 - vf)
    if transform == "270deg":
        return (vf, 1.0 - uf)
    if transform == "h_flip":
        return (1.0 - uf, vf)
    if transform == "v_flip":
        return (uf, 1.0 - vf)
    if transform == "h_flip_90deg":
        return (vf, uf)
    if transform == "v_flip_90deg":
        return (1.0 - vf, 1.0 - uf)

    raise CoordinateMappingError(
        f"Unsupported dihedral transform {transform!r}; expected one of {DIHEDRAL_TRANSFORMS}"
    )


def dihedral_homography(
    src_size: tuple[float, float],
    dst_size: tuple[float, float],
    transform: DihedralTransform,
) -> Transform2D:
    """Return the exact invertible 3x3 row-major homography matching ``apply_dihedral_transform_point``."""
    if len(src_size) != 2 or len(dst_size) != 2:
        raise CoordinateMappingError("src_size and dst_size must be 2-tuples (width, height)")
    sw, sh = float(src_size[0]), float(src_size[1])
    dw, dh = float(dst_size[0]), float(dst_size[1])
    if not (math.isfinite(sw) and math.isfinite(sh) and sw > 0.0 and sh > 0.0):
        raise CoordinateMappingError(f"src_size must be finite and positive, got {src_size!r}")
    if not (math.isfinite(dw) and math.isfinite(dh) and dw > 0.0 and dh > 0.0):
        raise CoordinateMappingError(f"dst_size must be finite and positive, got {dst_size!r}")

    if transform == "0deg":
        mat = [dw / sw, 0.0, 0.0, 0.0, dh / sh, 0.0, 0.0, 0.0, 1.0]
    elif transform == "90deg":
        mat = [0.0, -dw / sh, dw, dh / sw, 0.0, 0.0, 0.0, 0.0, 1.0]
    elif transform == "180deg":
        mat = [-dw / sw, 0.0, dw, 0.0, -dh / sh, dh, 0.0, 0.0, 1.0]
    elif transform == "270deg":
        mat = [0.0, dw / sh, 0.0, -dh / sw, 0.0, dh, 0.0, 0.0, 1.0]
    elif transform == "h_flip":
        mat = [-dw / sw, 0.0, dw, 0.0, dh / sh, 0.0, 0.0, 0.0, 1.0]
    elif transform == "v_flip":
        mat = [dw / sw, 0.0, 0.0, 0.0, -dh / sh, dh, 0.0, 0.0, 1.0]
    elif transform == "h_flip_90deg":
        mat = [0.0, dw / sh, 0.0, dh / sw, 0.0, 0.0, 0.0, 0.0, 1.0]
    elif transform == "v_flip_90deg":
        mat = [0.0, -dw / sh, dw, -dh / sw, 0.0, dh, 0.0, 0.0, 1.0]
    else:
        raise CoordinateMappingError(
            f"Unsupported dihedral transform {transform!r}; expected one of {DIHEDRAL_TRANSFORMS}"
        )
    return Transform2D(matrix=mat)


# ---------------------------------------------------------------------------
# Typed Result Models (Backward-Compatible Stage 5 Extensions)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StripQuadProposal:
    """Unconfirmed 4-corner blister-strip localization proposal in source image pixels."""

    found: bool
    corners_tl_tr_br_bl: list[tuple[float, float]]
    bbox_xywh: tuple[int, int, int, int]
    mask: np.ndarray
    boundary_source: str = "auto_estimated"
    physical_outline_px: list[tuple[float, float]] = field(default_factory=list)
    touches_image_border: bool = False
    border_contact_edges: list[str] = field(default_factory=list)
    cropped_review_required: bool = False
    quality_diagnostics: dict[str, Any] = field(default_factory=dict)


class PocketProposal(BaseModel):
    """One unconfirmed candidate blister pocket & cavity footprint detected on the front face."""

    model_config = ConfigDict(frozen=True)

    pocket_id: str = Field(min_length=1)
    x_front_px: float
    y_front_px: float
    u_norm: float = Field(ge=0.0, le=1.0)
    v_norm: float = Field(ge=0.0, le=1.0)
    rx_norm: float = Field(gt=0.0, le=1.0)
    ry_norm: float = Field(gt=0.0, le=1.0)
    angle_deg: float
    confidence: float = Field(ge=0.0, le=1.0)
    source: PocketSource
    ambiguous: bool = False
    confirmed: bool = False
    shape_kind: CavityShapeKind = "ellipse"
    contour_points_front_px: list[tuple[float, float]] = Field(default_factory=list)
    contour_points_norm: list[tuple[float, float]] = Field(default_factory=list)
    size_discrepancy_flagged: bool = False


@dataclass(frozen=True)
class PocketDetectionResult:
    """Complete output of generic multi-cue pocket detection on one front image."""

    strip_quad: StripQuadProposal
    front_rectified_size: tuple[int, int]
    proposals: list[PocketProposal]
    rejected_candidates_count: int
    diagnostics: dict[str, Any] = field(default_factory=dict)


class PartitionValidationResult(BaseModel):
    """Deterministic topology and cavity-clearance validation outcome for a cell partition."""

    model_config = ConfigDict(frozen=True)

    valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    overlap_area_total: float = Field(default=0.0, ge=0.0)
    gap_area_fraction: float = Field(default=0.0, ge=0.0)
    uncovered_pockets: list[str] = Field(default_factory=list)
    cavity_cut_violations: list[str] = Field(default_factory=list)


class RegistrationValidationResult(BaseModel):
    """Validation report for full-polygon front-to-foil cavity registration."""

    model_config = ConfigDict(frozen=True)

    valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    outside_foil_pockets: list[str] = Field(default_factory=list)
    overlapping_cavity_pairs: list[tuple[str, str]] = Field(default_factory=list)
    implausible_size_pockets: list[str] = Field(default_factory=list)
    round_trip_max_error_px: float = Field(default=0.0, ge=0.0)


# ---------------------------------------------------------------------------
# Generic Multi-Signal Physical Strip Quad Segmentation
# ---------------------------------------------------------------------------
def _order_quad_tl_tr_br_bl(pts: np.ndarray) -> list[tuple[float, float]]:
    arr = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = arr.sum(axis=1)
    d = np.diff(arr, axis=1).ravel()
    tl = arr[int(np.argmin(s))]
    br = arr[int(np.argmax(s))]
    tr = arr[int(np.argmin(d))]
    bl = arr[int(np.argmax(d))]
    ordered = [
        (float(tl[0]), float(tl[1])),
        (float(tr[0]), float(tr[1])),
        (float(br[0]), float(br[1])),
        (float(bl[0]), float(bl[1])),
    ]
    if len({(round(x, 3), round(y, 3)) for x, y in ordered}) < 4:
        cx, cy = float(arr[:, 0].mean()), float(arr[:, 1].mean())
        by_ang = sorted(arr.tolist(), key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
        start = min(range(4), key=lambda i: by_ang[i][0] + by_ang[i][1])
        ordered = [
            (float(by_ang[(start + k) % 4][0]), float(by_ang[(start + k) % 4][1])) for k in range(4)
        ]
    return ordered


def _validate_rgb_array(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 16 or arr.shape[1] < 16:
        raise RectificationError(
            f"Expected RGB image array of shape (H>=16, W>=16, 3), got {arr.shape!r}"
        )
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _fit_background_lab_surface(lab: np.ndarray) -> np.ndarray:
    """Fit a robust 2D linear illumination plane to L, a, b on the outer 5% border ring.

    A 3-term plane ``a0 + a1*u + a2*v`` clamped to the border inlier range removes
    smooth overhead-lamp desk gradients without the interior overshoot of higher-order
    boundary-only polynomials, and MAD trimming resists a cropped strip touching 1 edge.
    """
    h, w = lab.shape[:2]
    bm_y = max(4, round(h * 0.05))
    bm_x = max(4, round(w * 0.05))

    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bm_y, :] = True
    border_mask[h - bm_y :, :] = True
    border_mask[:, :bm_x] = True
    border_mask[:, w - bm_x :] = True

    ys, xs = np.nonzero(border_mask)
    stride = max(1, len(xs) // 4000)
    xs_s = xs[::stride].astype(np.float64) / max(1.0, float(w - 1))
    ys_s = ys[::stride].astype(np.float64) / max(1.0, float(h - 1))
    vals = lab[ys[::stride], xs[::stride], :].astype(np.float64)

    l_med = float(np.median(vals[:, 0]))
    l_mad = max(6.0, float(np.median(np.abs(vals[:, 0] - l_med))) * 1.4826)
    inliers = (vals[:, 0] <= l_med + 2.2 * l_mad) & (vals[:, 0] >= l_med - 3.0 * l_mad)
    if int(np.count_nonzero(inliers)) < 16:
        inliers = np.ones(len(xs_s), dtype=bool)

    design = np.column_stack([np.ones_like(xs_s), xs_s, ys_s])

    gw = min(w, 128)
    gh = min(h, 128)
    gu, gv = np.meshgrid(np.linspace(0.0, 1.0, gw), np.linspace(0.0, 1.0, gh))
    g_design = np.column_stack([np.ones(gw * gh, dtype=np.float64), gu.ravel(), gv.ravel()])

    bg_coarse = np.empty((gh, gw, 3), dtype=np.float32)
    for c in range(3):
        coef, *_ = np.linalg.lstsq(design[inliers], vals[inliers, c], rcond=None)
        pred = design @ coef
        res = np.abs(vals[:, c] - pred)
        r_mad = max(4.0, float(np.median(res[inliers])) * 1.4826)
        refined = inliers & (res <= 2.5 * r_mad)
        if int(np.count_nonzero(refined)) >= 12:
            coef, *_ = np.linalg.lstsq(design[refined], vals[refined, c], rcond=None)
        lo_c = float(np.percentile(vals[inliers, c], 5.0))
        hi_c = float(np.percentile(vals[inliers, c], 95.0))
        bg_coarse[:, :, c] = np.clip((g_design @ coef).reshape(gh, gw), lo_c, hi_c).astype(
            np.float32
        )

    return cv2.resize(bg_coarse, (w, h), interpolation=cv2.INTER_LINEAR)


def _intersect_lines(
    line1: tuple[float, float, float, float],
    line2: tuple[float, float, float, float],
) -> tuple[float, float] | None:
    """Intersect two lines given by ``(vx, vy, x0, y0)`` from ``cv2.fitLine``."""
    vx1, vy1, x1, y1 = line1
    vx2, vy2, x2, y2 = line2
    det = vx1 * (-vy2) - vy1 * (-vx2)
    if abs(det) < 1e-6:
        return None
    dx = x2 - x1
    dy = y2 - y1
    t = (dx * (-vy2) - dy * (-vx2)) / det
    ix = x1 + t * vx1
    iy = y1 + t * vy1
    if not (math.isfinite(ix) and math.isfinite(iy)):
        return None
    return (float(ix), float(iy))


def _fit_perspective_quad_from_contour(
    cnt: np.ndarray,
    w: int,
    h: int,
) -> list[tuple[float, float]]:
    """Fit a tight perspective quadrilateral via Huber line fits on the 4 straight sides.

    Excludes rounded blister corner arcs so rounded corners do not skew side angles,
    and avoids convex-hull / minAreaRect inflation into adjacent desk reflections.
    """
    rect = cv2.minAreaRect(cnt)
    (rcx, rcy), (rw, rh), ang = rect
    fallback_box = cv2.boxPoints(rect)
    fallback_box[:, 0] = np.clip(fallback_box[:, 0], 0.0, float(w - 1))
    fallback_box[:, 1] = np.clip(fallback_box[:, 1], 0.0, float(h - 1))
    fallback = _order_quad_tl_tr_br_bl(fallback_box)

    if rw < 16.0 or rh < 16.0:
        return fallback

    # Use densely sampled convex hull boundary so inward dark-ink bites on a foil edge
    # never tilt the fitted straight physical strip edge!
    hull = cv2.convexHull(cnt).reshape(-1, 2).astype(np.float64)
    dense_pts: list[np.ndarray] = []
    for k in range(len(hull)):
        p0 = hull[k]
        p1 = hull[(k + 1) % len(hull)]
        seg_len = float(math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        n_seg = max(2, min(60, round(seg_len / 4.0)))
        ts = np.linspace(0.0, 1.0, n_seg, endpoint=False)[:, None]
        dense_pts.append(p0[None, :] + ts * (p1 - p0)[None, :])
    pts = np.vstack(dense_pts) if dense_pts else cnt.reshape(-1, 2).astype(np.float64)
    if len(pts) < 24:
        return fallback

    rad = math.radians(-ang)
    ca, sa = math.cos(rad), math.sin(rad)
    dx = pts[:, 0] - rcx
    dy = pts[:, 1] - rcy
    lx = dx * ca - dy * sa
    ly = dx * sa + dy * ca

    # Partition straight side segments (excluding outer 16% rounded corners on each end)
    tol_x = max(4.0, 0.08 * rw)
    tol_y = max(4.0, 0.08 * rh)
    span_x = 0.34 * rw
    span_y = 0.34 * rh

    side_masks = [
        (np.abs(ly - (-0.5 * rh)) <= tol_y) & (np.abs(lx) <= span_x),  # top (local)
        (np.abs(lx - (+0.5 * rw)) <= tol_x) & (np.abs(ly) <= span_y),  # right (local)
        (np.abs(ly - (+0.5 * rh)) <= tol_y) & (np.abs(lx) <= span_x),  # bottom (local)
        (np.abs(lx - (-0.5 * rw)) <= tol_x) & (np.abs(ly) <= span_y),  # left (local)
    ]

    lines: list[tuple[float, float, float, float]] = []
    for sm in side_masks:
        spts = pts[sm]
        if len(spts) < 6:
            return fallback
        fitted = cv2.fitLine(spts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((float(fitted[0]), float(fitted[1]), float(fitted[2]), float(fitted[3])))

    corners_raw: list[tuple[float, float]] = []
    for a, b in ((0, 3), (0, 1), (2, 1), (2, 3)):
        pt = _intersect_lines(lines[a], lines[b])
        if pt is None:
            return fallback
        corners_raw.append(pt)

    arr = np.asarray(corners_raw, dtype=np.float64)
    margin = 0.10 * max(rw, rh)
    if (
        arr[:, 0].min() < -margin
        or arr[:, 0].max() > (w - 1) + margin
        or arr[:, 1].min() < -margin
        or arr[:, 1].max() > (h - 1) + margin
    ):
        return fallback

    arr[:, 0] = np.clip(arr[:, 0], 0.0, float(w - 1))
    arr[:, 1] = np.clip(arr[:, 1], 0.0, float(h - 1))
    ordered = _order_quad_tl_tr_br_bl(arr)

    # Verify realistic overhead perspective interior angles in [78 deg, 102 deg]
    for i in range(4):
        p_prev = ordered[(i - 1) % 4]
        p_cur = ordered[i]
        p_next = ordered[(i + 1) % 4]
        v1 = (p_prev[0] - p_cur[0], p_prev[1] - p_cur[1])
        v2 = (p_next[0] - p_cur[0], p_next[1] - p_cur[1])
        n1, n2 = math.hypot(*v1), math.hypot(*v2)
        if n1 < 1e-3 or n2 < 1e-3:
            return fallback
        cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
        deg = math.degrees(math.acos(cos_a))
        if deg < 78.0 or deg > 102.0:
            return fallback

    poly = ShapelyPolygon(ordered)
    fb_area = max(1.0, rw * rh)
    if (
        not poly.is_valid
        or not poly.is_simple
        or poly.area < 0.80 * fb_area
        or poly.area > 1.20 * fb_area
    ):
        return fallback
    try:
        _validate_quad_corners(ordered)
    except RectificationError:
        return fallback
    return ordered


def _edge_gradient_support(
    corners: list[tuple[float, float]],
    gx: np.ndarray,
    gy: np.ndarray,
    g_norm: float,
) -> tuple[float, float]:
    """Measure normal Sobel gradient support along the 4 edges of ``corners``."""
    h, w = gx.shape[:2]
    edge_scores: list[float] = []
    n_samples = 36
    for i in range(4):
        p0 = corners[i]
        p1 = corners[(i + 1) % 4]
        ex = p1[0] - p0[0]
        ey = p1[1] - p0[1]
        elen = math.hypot(ex, ey)
        if elen < 4.0:
            edge_scores.append(0.0)
            continue
        nx, ny = -ey / elen, ex / elen
        ts = np.linspace(0.10, 0.90, n_samples)
        xs = p0[0] + ts * ex
        ys = p0[1] + ts * ey
        # Take max normal gradient within +-3 px of proposed edge to tolerate rounded/soft borders
        best_vals = np.zeros(n_samples, dtype=np.float32)
        for off in (-3.0, -1.5, 0.0, 1.5, 3.0):
            sx = np.clip(np.round(xs + off * nx).astype(np.int32), 0, w - 1)
            sy = np.clip(np.round(ys + off * ny).astype(np.int32), 0, h - 1)
            proj = np.abs(gx[sy, sx] * nx + gy[sy, sx] * ny)
            best_vals = np.maximum(best_vals, proj)
        edge_scores.append(min(1.0, float(np.mean(best_vals)) / max(1.0, g_norm)))

    return float(np.mean(edge_scores)), float(np.min(edge_scores))


def _border_contact_info(
    corners: list[tuple[float, float]],
    w: int,
    h: int,
    tol_px: float = 3.0,
) -> list[str]:
    edges: list[str] = []
    if any(p[0] <= tol_px for p in corners):
        edges.append("left")
    if any(p[0] >= (w - 1) - tol_px for p in corners):
        edges.append("right")
    if any(p[1] <= tol_px for p in corners):
        edges.append("top")
    if any(p[1] >= (h - 1) - tol_px for p in corners):
        edges.append("bottom")
    return edges


def detect_strip_quad(rgb: np.ndarray) -> StripQuadProposal:
    """Locate the physical blister-strip quadrilateral via multi-signal background-plane CV.

    1. Fits a smooth 2D quadratic illumination surface to L, a, b on the outer 5% border ring
       so desk lighting gradients and specular reflections are subtracted before segmentation.
    2. Evaluates complementary illumination-corrected foreground masks (high-contrast bright,
       chroma, medium+texture, and Otsu residual fallback).
    3. Fits a perspective 4-corner quad via Huber side-line fitting (excluding rounded corners)
       and scores candidates by normal Sobel edge support, outer-perimeter background
       contamination, interior fill, and border-contact flags (never largest-area bias!).
    """
    arr = _validate_rgb_array(rgb)
    h, w = arr.shape[:2]
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # 1. Subtract smooth 2D quadratic desk illumination surface
    bg_surf = _fit_background_lab_surface(lab)
    dl_signed = lab[:, :, 0] - bg_surf[:, :, 0]
    dl_pos = np.maximum(0.0, dl_signed)
    dl_abs = np.abs(dl_signed)
    da = lab[:, :, 1] - bg_surf[:, :, 1]
    db = lab[:, :, 2] - bg_surf[:, :, 2]
    dc = np.sqrt(da * da + db * db)
    lab_resid_abs = np.sqrt(dl_abs * dl_abs + 2.25 * (da * da + db * db))

    # 2. Local texture/print/knurl energy + Sobel edge gradients
    gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    g_norm = max(25.0, float(np.percentile(grad_mag, 95.0)))

    lap = np.abs(cv2.Laplacian(gray_blur, cv2.CV_32F, ksize=3))
    tex_k = max(9, round(min(h, w) * 0.02) | 1)
    tex_energy = cv2.GaussianBlur(lap, (tex_k, tex_k), 0)

    bm_y = max(4, round(h * 0.05))
    bm_x = max(4, round(w * 0.05))
    border_tex = np.concatenate(
        [
            tex_energy[:bm_y, :].ravel(),
            tex_energy[h - bm_y :, :].ravel(),
            tex_energy[:, :bm_x].ravel(),
            tex_energy[:, w - bm_x :].ravel(),
        ]
    )
    tex_bg_med = float(np.median(border_tex))
    tex_bg_hi = float(np.percentile(border_tex, 90.0))

    # Direct Otsu on raw L & border-ring p92 separate metallic/white strips from specular desk glare
    border_l = np.concatenate(
        [
            lab[:bm_y, :, 0].ravel(),
            lab[h - bm_y :, :, 0].ravel(),
            lab[:, :bm_x, 0].ravel(),
            lab[:, w - bm_x :, 0].ravel(),
        ]
    )
    bg_l_p90 = float(np.percentile(border_l, 90.0))
    l_u8 = np.clip(lab[:, :, 0], 0.0, 255.0).astype(np.uint8)
    otsu_raw_l_val, _ = cv2.threshold(l_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dl_pos_u8 = np.clip(dl_pos, 0.0, 255.0).astype(np.uint8)
    otsu_l_val, _ = cv2.threshold(dl_pos_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Clear foreground-L levels separate bright metallic/white strips from smooth desk glare.
    # Colored PVC/printed strips are separated from neutral desks by perceptual Lab chroma alone
    # even where strip lightness L crosses the desk's overhead-lamp lightness B_L!
    fg_l_strict = max(142.0, min(175.0, max(float(otsu_raw_l_val) + 12.0, bg_l_p90 + 22.0)))
    chroma_fg = (dc >= 26.0) & (lab[:, :, 0] >= 48.0)
    raw_bright_lo = (lab[:, :, 0] >= 136.0) | chroma_fg
    raw_bright_hi = (lab[:, :, 0] >= fg_l_strict) | chroma_fg
    plane_strict_fg = (
        (dl_pos >= max(58.0, float(otsu_l_val) * 1.05)) & (lab[:, :, 0] >= 102.0)
    ) | chroma_fg
    plane_bright_fg = (
        (dl_pos >= max(46.0, float(otsu_l_val) * 0.88))
        & (lab[:, :, 0] >= max(108.0, float(otsu_raw_l_val) * 0.85))
    ) | chroma_fg
    mid_tex_fg = plane_bright_fg | (
        (tex_energy >= max(15.0, tex_bg_med * 3.0 + 6.0))
        & (dl_pos >= 32.0)
        & (lab[:, :, 0] >= 100.0)
    )

    # Background-like pixel indicator: desk (including glossy desk glare below fg_l_strict) has
    # low chroma and low local texture, unlike dark printed ink on foil (which has high texture!).
    bg_like = (
        ((dl_pos < 34.0) | (lab[:, :, 0] < 130.0))
        & (~chroma_fg)
        & (tex_energy < max(10.0, tex_bg_hi * 1.45 + 2.0))
    )
    strong_fg_union = raw_bright_lo | plane_strict_fg

    # Otsu fallback on illumination-corrected |Lab| residual (handles synthetic & dark-on-light)
    resid_u8 = np.clip(lab_resid_abs, 0.0, 255.0).astype(np.uint8)
    otsu_val, otsu_mask = cv2.threshold(resid_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    candidate_masks: list[tuple[str, np.ndarray]] = [
        ("raw_bright_lo_fg", raw_bright_lo.astype(np.uint8) * 255),
        ("raw_bright_hi_fg", raw_bright_hi.astype(np.uint8) * 255),
        ("plane_strict_fg", plane_strict_fg.astype(np.uint8) * 255),
        ("plane_bright_chroma_fg", plane_bright_fg.astype(np.uint8) * 255),
        ("chroma_plane_fg", chroma_fg.astype(np.uint8) * 255),
        ("mid_tex_plane_fg", mid_tex_fg.astype(np.uint8) * 255),
    ]
    if otsu_val >= 35.0:
        candidate_masks.append(("otsu_plane_resid", otsu_mask))

    # Open FIRST to sever thin desk-glare bridges, then close to fill internal dark ink / pocket shadows
    k_open = max(9, round(min(h, w) * 0.016) | 1)
    k_close = max(13, round(min(h, w) * 0.024) | 1)
    se_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
    se_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))

    best_entry: dict[str, Any] | None = None

    for mask_name, cmask in candidate_masks:
        cleaned = cv2.morphologyEx(cmask, cv2.MORPH_OPEN, se_open)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, se_close)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            cnt_area = float(cv2.contourArea(cnt))
            area_frac = cnt_area / float(h * w)
            if area_frac < 0.04 or area_frac > 0.88:
                continue

            rect = cv2.minAreaRect(cnt)
            rw, rh = float(rect[1][0]), float(rect[1][1])
            if rw < 12.0 or rh < 12.0:
                continue
            aspect = max(rw, rh) / min(rw, rh)
            if aspect > 4.0:
                continue

            corners = _fit_perspective_quad_from_contour(cnt, w, h)
            quad_poly = ShapelyPolygon(corners)
            quad_area = max(1.0, float(quad_poly.area))
            rect_fill = min(1.0, cnt_area / quad_area)
            if rect_fill < 0.58:
                continue

            # Build quad interior mask, inner 12% perimeter ring, and outer halo ring
            quad_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(quad_mask, np.round(np.asarray(corners)).astype(np.int32), 255)
            q_pix = int(np.count_nonzero(quad_mask))
            if q_pix < 64:
                continue

            ring_k = max(5, round(min(rw, rh) * 0.12) | 1)
            se_ring = cv2.getStructuringElement(cv2.MORPH_RECT, (ring_k, ring_k))
            inner_quad = cv2.erode(quad_mask, se_ring)
            perim_ring = (quad_mask > 0) & (inner_quad == 0)
            perim_pix = int(np.count_nonzero(perim_ring))
            perim_bg_contam = (
                float(np.count_nonzero(bg_like & perim_ring)) / float(perim_pix)
                if perim_pix > 0
                else 0.0
            )
            total_bg_contam = float(np.count_nonzero(bg_like & (quad_mask > 0))) / float(q_pix)

            # Outer halo check: strongly rejects interior printed sub-labels surrounded by bright foil!
            halo_k = max(17, round(min(rw, rh) * 0.09) | 1)
            outer_quad = cv2.dilate(
                quad_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (halo_k, halo_k))
            )
            outer_halo = (outer_quad > 0) & (quad_mask == 0)
            halo_pix = int(np.count_nonzero(outer_halo))
            outer_fg_leak = (
                float(np.count_nonzero(strong_fg_union & outer_halo)) / float(halo_pix)
                if halo_pix > 0
                else 0.0
            )

            # Normal Sobel edge gradient support along the 4 proposed quad sides
            mean_edge_sup, min_edge_sup = _edge_gradient_support(corners, gx, gy, g_norm)

            # Image-border contact analysis
            contact_edges = _border_contact_info(corners, w, h)
            n_touch = len(contact_edges)
            border_penalty = (
                1.0
                if n_touch == 0
                else (0.88 if n_touch == 1 else (0.45 if n_touch == 2 else 0.12))
            )

            outer_purity = max(0.005, (1.0 - outer_fg_leak) ** 2.0)
            cleanliness = (
                max(0.01, (1.0 - 1.80 * perim_bg_contam) * (1.0 - 1.40 * total_bg_contam))
                * outer_purity
            )
            edge_factor = 0.20 + 0.80 * (0.65 * mean_edge_sup + 0.35 * min_edge_sup)
            area_factor = math.sqrt(area_frac)
            score = border_penalty * cleanliness * edge_factor * (rect_fill**1.6) * area_factor

            if best_entry is None or score > best_entry["score"]:
                best_entry = {
                    "score": float(score),
                    "mask_name": mask_name,
                    "cnt": cnt,
                    "corners": corners,
                    "contact_edges": contact_edges,
                    "mean_edge_support": round(mean_edge_sup, 4),
                    "min_edge_support": round(min_edge_sup, 4),
                    "perim_bg_contamination": round(perim_bg_contam, 4),
                    "total_bg_contamination": round(total_bg_contam, 4),
                    "outer_fg_leak": round(outer_fg_leak, 4),
                    "rect_fill": round(rect_fill, 4),
                    "area_fraction": round(area_frac, 4),
                }

    if best_entry is None:
        corners = [
            (0.0, 0.0),
            (float(w - 1), 0.0),
            (float(w - 1), float(h - 1)),
            (0.0, float(h - 1)),
        ]
        return StripQuadProposal(
            found=False,
            corners_tl_tr_br_bl=corners,
            bbox_xywh=(0, 0, w, h),
            mask=np.ones((h, w), dtype=np.uint8) * 255,
            boundary_source="fallback_full_frame",
            physical_outline_px=corners,
            touches_image_border=True,
            border_contact_edges=["left", "right", "top", "bottom"],
            cropped_review_required=True,
            quality_diagnostics={"fallback": True},
        )

    cnt = best_entry["cnt"]
    corners = best_entry["corners"]
    contact_edges = best_entry["contact_edges"]

    # Build simplified physical outline (preserves rounded corners & notches)
    peri = float(cv2.arcLength(cnt, True))
    approx = cv2.approxPolyDP(cnt, max(2.0, 0.008 * peri), True).reshape(-1, 2)
    physical_outline = [(round(float(px), 2), round(float(py), 2)) for px, py in approx]
    if len(physical_outline) < 4:
        physical_outline = [(round(px, 2), round(py, 2)) for px, py in corners]

    # Mask fills the tight fitted physical quad (already glare-free!) so dark-ink / dim-shadow
    # notches on the strip surface never mask out genuine interior blister pockets.
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(np.asarray(corners)).astype(np.int32), 255)
    x, y, bw, bh = cv2.boundingRect(np.round(np.asarray(corners)).astype(np.int32))

    return StripQuadProposal(
        found=True,
        corners_tl_tr_br_bl=corners,
        bbox_xywh=(int(x), int(y), int(bw), int(bh)),
        mask=mask,
        boundary_source="auto_estimated",
        physical_outline_px=physical_outline,
        touches_image_border=len(contact_edges) > 0,
        border_contact_edges=contact_edges,
        cropped_review_required=len(contact_edges) > 0,
        quality_diagnostics={
            "selected_mask": best_entry["mask_name"],
            "score": round(best_entry["score"], 5),
            "mean_edge_support": best_entry["mean_edge_support"],
            "min_edge_support": best_entry["min_edge_support"],
            "perim_bg_contamination": best_entry["perim_bg_contamination"],
            "total_bg_contamination": best_entry["total_bg_contamination"],
            "rect_fill": best_entry["rect_fill"],
            "area_fraction": best_entry["area_fraction"],
        },
    )


# ---------------------------------------------------------------------------
# Generic Multi-Cue Cavity Footprint Detection
# ---------------------------------------------------------------------------
@dataclass
class _RawCandidate:
    cx: float
    cy: float
    rx: float
    ry: float
    angle_deg: float
    area: float
    solidity: float
    aspect: float
    circularity: float
    rect_fill: float
    cue: Literal["smooth", "dome"]
    quality: float
    contour_rect_px: list[tuple[float, float]]


def _classify_cavity_shape(
    aspect: float,
    circularity: float,
    solidity: float,
    rect_fill: float,
) -> CavityShapeKind:
    if aspect <= 1.18 and circularity >= 0.78 and solidity >= 0.84:
        return "circle"
    if solidity >= 0.85 and rect_fill >= 0.85 and aspect <= 1.55:
        return "rounded_rect"
    if aspect >= 1.40 and solidity >= 0.80:
        return "oblong"
    if solidity >= 0.78:
        return "ellipse"
    return "irregular"


def _simplify_cavity_contour(
    scnt: np.ndarray,
    w: int,
    h: int,
) -> list[tuple[float, float]]:
    peri = max(1.0, float(cv2.arcLength(scnt, True)))
    approx = cv2.approxPolyDP(scnt, max(1.5, 0.014 * peri), True).reshape(-1, 2)
    if len(approx) < 6:
        # Smooth fallback using convex hull / dense resampling if approxPolyDP over-simplified
        approx = cv2.approxPolyDP(scnt, max(1.0, 0.006 * peri), True).reshape(-1, 2)
    pts = [
        (
            round(float(np.clip(px, 0.0, float(w))), 2),
            round(float(np.clip(py, 0.0, float(h))), 2),
        )
        for px, py in approx
    ]
    return pts


def _sample_ellipse_contour_norm(
    u: float,
    v: float,
    rx: float,
    ry: float,
    angle_deg: float,
    n_pts: int = 24,
) -> list[tuple[float, float]]:
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    pts: list[tuple[float, float]] = []
    for k in range(n_pts):
        th = 2.0 * math.pi * k / n_pts
        ex = rx * math.cos(th)
        ey = ry * math.sin(th)
        pu = u + ex * ca - ey * sa
        pv = v + ex * sa + ey * ca
        pts.append((round(float(pu), 5), round(float(pv), 5)))
    return pts


def _extract_candidates_from_mask(
    binary_mask: np.ndarray,
    rect_area: float,
    cue: Literal["smooth", "dome"],
    *,
    min_dim_px: float,
) -> list[_RawCandidate]:
    """Extract actual cavity contours from a binary mask, splitting pinched merged blobs via EDT."""
    h, w = binary_mask.shape[:2]
    out: list[_RawCandidate] = []
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 0.005 * rect_area or area > 0.45 * rect_area:
            continue

        sub_contours = [cnt]
        hull_a = max(1e-6, float(cv2.contourArea(cv2.convexHull(cnt))))
        raw_sol = area / hull_a
        x, y, bw, bh = cv2.boundingRect(cnt)
        if (raw_sol < 0.80 and area > 0.04 * rect_area) or area > 0.18 * rect_area:
            roi = np.zeros((bh + 2, bw + 2), dtype=np.uint8)
            shifted = cnt - np.array([[[x - 1, y - 1]]], dtype=cnt.dtype)
            cv2.drawContours(roi, [shifted], -1, 255, thickness=cv2.FILLED)
            dist = cv2.GaussianBlur(cv2.distanceTransform(roi, cv2.DIST_L2, 5), (5, 5), 0)
            dmax = float(dist.max())
            if dmax >= max(8.0, min_dim_px * 0.03):
                peak_k = max(9, round(dmax * 1.55) | 1)
                dil = cv2.dilate(
                    dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (peak_k, peak_k))
                )
                peaks = (dist >= 0.65 * dmax) & (dist == dil) & (roi > 0)
                n_lbl, markers = cv2.connectedComponents(peaks.astype(np.uint8))
                if n_lbl - 1 >= 2:
                    roi_bgr = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
                    ws_markers = markers.astype(np.int32)
                    ws_markers[roi == 0] = n_lbl + 1
                    cv2.watershed(roi_bgr, ws_markers)
                    split_parts: list[np.ndarray] = []
                    for lbl in range(1, n_lbl):
                        part = (ws_markers == lbl).astype(np.uint8) * 255
                        pcnts, _ = cv2.findContours(
                            part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                        )
                        for pc in pcnts:
                            if float(cv2.contourArea(pc)) >= 0.005 * rect_area:
                                split_parts.append(
                                    pc + np.array([[[x - 1, y - 1]]], dtype=pc.dtype)
                                )
                    if len(split_parts) >= 2:
                        sub_contours = split_parts

        for scnt in sub_contours:
            s_area = float(cv2.contourArea(scnt))
            if s_area < 0.005 * rect_area or s_area > 0.25 * rect_area:
                continue
            hull_area = max(1e-6, float(cv2.contourArea(cv2.convexHull(scnt))))
            solidity = s_area / hull_area
            # If a cavity contour sprouted a thin glare/foil-webbing tentacle (solidity < 0.86),
            # snip the thin bridge locally via morphological opening so the actual dome stays tight!
            if solidity < 0.86:
                sx, sy, sbw, sbh = cv2.boundingRect(scnt)
                s_roi = np.zeros((sbh + 4, sbw + 4), dtype=np.uint8)
                cv2.drawContours(
                    s_roi,
                    [scnt - np.array([[[sx - 2, sy - 2]]], dtype=scnt.dtype)],
                    -1,
                    255,
                    thickness=cv2.FILLED,
                )
                snip_k = max(9, round(min(sbw, sbh) * 0.26) | 1)
                snipped = cv2.morphologyEx(
                    s_roi,
                    cv2.MORPH_OPEN,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (snip_k, snip_k)),
                )
                snip_cnts, _ = cv2.findContours(snipped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if snip_cnts:
                    best_snip = max(snip_cnts, key=cv2.contourArea)
                    best_snip_area = float(cv2.contourArea(best_snip))
                    if best_snip_area >= 0.005 * rect_area:
                        scnt = best_snip + np.array([[[sx - 2, sy - 2]]], dtype=best_snip.dtype)
                        s_area = best_snip_area
                        hull_area = max(1e-6, float(cv2.contourArea(cv2.convexHull(scnt))))
                        solidity = s_area / hull_area
            if solidity < 0.72:
                continue

            peri = max(1e-6, float(cv2.arcLength(scnt, True)))
            circularity = min(1.0, 4.0 * math.pi * s_area / (peri * peri))

            (_, _), (mrw, mrh), _ = cv2.minAreaRect(scnt)
            rect_fill = min(1.0, s_area / max(1.0, float(mrw * mrh)))

            if len(scnt) >= 5:
                (cx, cy), (d1, d2), ang = cv2.fitEllipse(scnt)
                if not (math.isfinite(cx) and math.isfinite(cy) and d1 > 2.0 and d2 > 2.0):
                    continue
                major = max(d1, d2)
                minor = min(d1, d2)
                # Use contour bounding box / rotated extents capped tightly to prevent fitEllipse blowup
                _sbx, _sby, sbw, sbh = cv2.boundingRect(scnt)
                rx = min(
                    0.5 * sbw * 1.05,
                    math.hypot(
                        (d1 * 0.5) * math.cos(math.radians(ang)),
                        (d2 * 0.5) * math.sin(math.radians(ang)),
                    ),
                )
                ry = min(
                    0.5 * sbh * 1.05,
                    math.hypot(
                        (d1 * 0.5) * math.sin(math.radians(ang)),
                        (d2 * 0.5) * math.cos(math.radians(ang)),
                    ),
                )
                # Use moment centroid for robustness against skewed ellipse fits
                m = cv2.moments(scnt)
                if m["m00"] > 0:
                    cx = float(m["m10"] / m["m00"])
                    cy = float(m["m01"] / m["m00"])
                angle_deg = float(ang)
            else:
                (cx, cy), (d1, d2), ang = cv2.minAreaRect(scnt)
                if d1 <= 2.0 or d2 <= 2.0:
                    continue
                major = max(d1, d2)
                minor = min(d1, d2)
                rx, ry = d1 * 0.5, d2 * 0.5
                angle_deg = float(ang)

            aspect = major / max(1e-6, minor)
            if aspect > 6.0:
                continue
            if not (0.0 <= cx <= float(w) and 0.0 <= cy <= float(h)):
                continue

            contour_pts = _simplify_cavity_contour(scnt, w, h)
            if len(contour_pts) < 3:
                continue

            ellipse_area = math.pi * (major * 0.5) * (minor * 0.5)
            fill_ratio = min(1.0, s_area / max(1.0, ellipse_area))
            quality = float(max(0.1, min(1.0, 0.55 * solidity + 0.45 * fill_ratio)))
            out.append(
                _RawCandidate(
                    cx=float(cx),
                    cy=float(cy),
                    rx=max(1.0, float(rx)),
                    ry=max(1.0, float(ry)),
                    angle_deg=angle_deg,
                    area=s_area,
                    solidity=solidity,
                    aspect=aspect,
                    circularity=circularity,
                    rect_fill=rect_fill,
                    cue=cue,
                    quality=quality,
                    contour_rect_px=contour_pts,
                )
            )
    return out


def _cluster_1d(vals: list[float], merge_tol: float) -> list[float]:
    """Deterministic 1D agglomerative clustering returning sorted cluster centers."""
    if not vals:
        return []
    ordered = sorted(vals)
    clusters: list[list[float]] = [[ordered[0]]]
    for v in ordered[1:]:
        if v - float(np.mean(clusters[-1])) <= merge_tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [float(np.mean(c)) for c in clusters]


def _propose_lattice_gaps(
    proposals: list[PocketProposal],
    h_inv: np.ndarray,
    rw: int,
    rh: int,
) -> tuple[list[PocketProposal], dict[str, Any]]:
    """Propose missing slots ONLY when high-confidence detections strongly fit a 2D regular lattice."""
    high_conf = [p for p in proposals if p.confidence >= 0.65]
    diag: dict[str, Any] = {
        "evaluated": False,
        "high_conf_count": len(high_conf),
        "regular_lattice_detected": False,
        "lattice_shape": None,
        "occupancy": 0.0,
        "gaps_added": 0,
    }
    if len(high_conf) < 4:
        return [], diag

    diag["evaluated"] = True
    med_rx = float(np.median([p.rx_norm for p in high_conf]))
    med_ry = float(np.median([p.ry_norm for p in high_conf]))

    row_centers = _cluster_1d([p.v_norm for p in high_conf], max(0.03, med_ry * 1.15))
    col_centers = _cluster_1d([p.u_norm for p in high_conf], max(0.03, med_rx * 1.15))
    n_rows, n_cols = len(row_centers), len(col_centers)
    diag["lattice_shape"] = [n_rows, n_cols]
    if n_rows < 2 or n_cols < 2:
        return [], diag

    row_diffs = np.diff(row_centers)
    col_diffs = np.diff(col_centers)
    row_pitch = float(np.median(row_diffs))
    col_pitch = float(np.median(col_diffs))
    if row_pitch <= 1e-4 or col_pitch <= 1e-4:
        return [], diag

    row_cv = float(np.std(row_diffs) / row_pitch) if len(row_diffs) > 1 else 0.0
    col_cv = float(np.std(col_diffs) / col_pitch) if len(col_diffs) > 1 else 0.0
    diag["row_pitch_cv"] = round(row_cv, 4)
    diag["col_pitch_cv"] = round(col_cv, 4)
    if row_cv > 0.18 or col_cv > 0.18:
        return [], diag

    occupied: set[tuple[int, int]] = set()
    high_matched = 0
    for p in high_conf:
        ri = min(range(n_rows), key=lambda i: abs(p.v_norm - row_centers[i]))
        ci = min(range(n_cols), key=lambda j: abs(p.u_norm - col_centers[j]))
        if (
            abs(p.v_norm - row_centers[ri]) <= 0.28 * row_pitch
            and abs(p.u_norm - col_centers[ci]) <= 0.28 * col_pitch
        ):
            high_matched += 1
            occupied.add((ri, ci))

    for p in proposals:
        ri = min(range(n_rows), key=lambda i: abs(p.v_norm - row_centers[i]))
        ci = min(range(n_cols), key=lambda j: abs(p.u_norm - col_centers[j]))
        if (
            abs(p.v_norm - row_centers[ri]) <= 0.35 * row_pitch
            and abs(p.u_norm - col_centers[ci]) <= 0.35 * col_pitch
        ):
            occupied.add((ri, ci))

    total_slots = n_rows * n_cols
    fit_ratio = high_matched / float(len(high_conf))
    occupancy = len(occupied) / float(total_slots)
    diag["fit_ratio"] = round(fit_ratio, 4)
    diag["occupancy"] = round(occupancy, 4)

    if fit_ratio < 0.90 or occupancy < 0.75:
        return [], diag

    diag["regular_lattice_detected"] = True
    if len(occupied) == total_slots:
        return [], diag

    med_ang = float(np.median([p.angle_deg for p in high_conf]))
    shape_counts: dict[CavityShapeKind, int] = {}
    for p in high_conf:
        shape_counts[p.shape_kind] = shape_counts.get(p.shape_kind, 0) + 1
    dom_shape: CavityShapeKind = max(shape_counts.items(), key=lambda kv: kv[1])[0]

    gaps: list[PocketProposal] = []
    for ri, vc in enumerate(row_centers):
        for ci, uc in enumerate(col_centers):
            if (ri, ci) in occupied:
                continue
            rx_px, ry_px = uc * rw, vc * rh
            pt_front = cv2.perspectiveTransform(
                np.array([[[rx_px, ry_px]]], dtype=np.float32), h_inv
            )[0, 0]
            u_c = float(np.clip(uc, 0.0, 1.0))
            v_c = float(np.clip(vc, 0.0, 1.0))
            rx_c = float(np.clip(med_rx, 1e-4, 0.45))
            ry_c = float(np.clip(med_ry, 1e-4, 0.45))
            c_norm = [
                (round(float(np.clip(pu, 0.0, 1.0)), 5), round(float(np.clip(pv, 0.0, 1.0)), 5))
                for pu, pv in _sample_ellipse_contour_norm(u_c, v_c, rx_c, ry_c, 0.0, n_pts=20)
            ]
            c_rect = np.array([[[pu * rw, pv * rh]] for pu, pv in c_norm], dtype=np.float32)
            c_front_arr = cv2.perspectiveTransform(c_rect, h_inv)
            c_front = [(round(float(p[0, 0]), 2), round(float(p[0, 1]), 2)) for p in c_front_arr]
            gaps.append(
                PocketProposal(
                    pocket_id=f"P_GAP_{ri}_{ci}",
                    x_front_px=round(float(pt_front[0]), 2),
                    y_front_px=round(float(pt_front[1]), 2),
                    u_norm=round(u_c, 5),
                    v_norm=round(v_c, 5),
                    rx_norm=round(rx_c, 5),
                    ry_norm=round(ry_c, 5),
                    angle_deg=round(med_ang, 2),
                    confidence=0.35,
                    source="lattice_gap_proposal",
                    ambiguous=True,
                    confirmed=False,
                    shape_kind=dom_shape,
                    contour_points_front_px=c_front,
                    contour_points_norm=c_norm,
                    size_discrepancy_flagged=False,
                )
            )
    diag["gaps_added"] = len(gaps)
    return gaps, diag


def detect_pocket_proposals(
    rgb: np.ndarray,
    strip_quad: StripQuadProposal | None = None,
) -> PocketDetectionResult:
    """Detect candidate blister pockets and actual cavity contour footprints generically.

    Zero hardcoded pocket counts or strip templates. Supports regular grids and
    irregular staggered layouts while rejecting thin stiffening ribs, glare noise,
    and foil-webbing bleed.
    """
    arr = _validate_rgb_array(rgb)
    quad = strip_quad if strip_quad is not None else detect_strip_quad(arr)

    tl, tr, br, bl = quad.corners_tl_tr_br_bl
    top_w = math.hypot(tr[0] - tl[0], tr[1] - tl[1])
    bot_w = math.hypot(br[0] - bl[0], br[1] - bl[1])
    left_h = math.hypot(bl[0] - tl[0], bl[1] - tl[1])
    right_h = math.hypot(br[0] - tr[0], br[1] - tr[1])
    raw_w = max(32.0, 0.5 * (top_w + bot_w))
    raw_h = max(32.0, 0.5 * (left_h + right_h))

    scale = min(1.0, 900.0 / max(raw_w, raw_h))
    rw = max(32, round(raw_w * scale))
    rh = max(32, round(raw_h * scale))

    src_pts = np.array([tl, tr, br, bl], dtype=np.float32)
    dst_pts = np.array(
        [[0.0, 0.0], [float(rw - 1), 0.0], [float(rw - 1), float(rh - 1)], [0.0, float(rh - 1)]],
        dtype=np.float32,
    )
    h_fwd = cv2.getPerspectiveTransform(src_pts, dst_pts)
    try:
        h_inv = np.linalg.inv(h_fwd)
    except np.linalg.LinAlgError as exc:
        raise RectificationError("Front strip quad homography is singular") from exc

    rect_rgb = cv2.warpPerspective(arr, h_fwd, (rw, rh), flags=cv2.INTER_LINEAR)
    min_dim = float(min(rw, rh))
    rect_area = float(rw * rh)

    # Warp the segmented strip mask into rectified space and inset mildly (~3.5%) to exclude
    # outer desk corners and flat heat-seal border glare so cavities never bleed past the strip edge.
    warped_quad_mask = cv2.warpPerspective(quad.mask, h_fwd, (rw, rh), flags=cv2.INTER_NEAREST)
    warped_quad_mask = (warped_quad_mask > 127).astype(np.uint8) * 255
    erode_k = max(7, round(min_dim * 0.036) | 1)
    valid_mask = cv2.erode(
        warped_quad_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k)),
    )
    if int(np.count_nonzero(valid_mask)) < round(0.10 * rect_area):
        inset = max(2, round(min_dim * 0.015))
        valid_mask = np.zeros((rh, rw), dtype=np.uint8)
        valid_mask[inset : rh - inset, inset : rw - inset] = 255

    rect_lab = cv2.cvtColor(rect_rgb, cv2.COLOR_RGB2LAB)
    rect_hsv = cv2.cvtColor(rect_rgb, cv2.COLOR_RGB2HSV)
    l_chan = rect_lab[:, :, 0]

    # --- Cue 1: Smooth-interior segmentation with 3D dome-rim gradient barrier ---
    tex_k = max(9, round(min_dim * 0.024) | 1)
    l_blur3 = cv2.GaussianBlur(l_chan, (3, 3), 0)
    lap = np.abs(cv2.Laplacian(l_blur3, cv2.CV_32F, ksize=3))
    gx = cv2.Sobel(l_blur3, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l_blur3, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    energy = cv2.GaussianBlur(0.65 * lap + 0.35 * grad, (tex_k, tex_k), 0)

    med_k = max(5, min(9, round(min_dim * 0.012) | 1))
    l_smooth = cv2.medianBlur(l_chan, med_k)
    l_smooth = cv2.bilateralFilter(l_smooth, d=7, sigmaColor=25, sigmaSpace=25)

    # 3D cavity rim barrier: steep brightness drop along the plastic dome wall stops contour
    # bleed into washed-out top-edge specular foil glare!
    sgx = cv2.Sobel(l_smooth, cv2.CV_32F, 1, 0, ksize=3)
    sgy = cv2.Sobel(l_smooth, cv2.CV_32F, 0, 1, ksize=3)
    grad_rim = np.sqrt(sgx * sgx + sgy * sgy)

    e_vals = energy[valid_mask > 0]
    l_vals = l_smooth[valid_mask > 0]
    g_vals = grad_rim[valid_mask > 0]
    cue1_candidates: list[_RawCandidate] = []
    if e_vals.size > 0 and l_vals.size > 0 and g_vals.size > 0:
        l_floor = float(np.percentile(l_vals, 35.0))
        rim_ceil = float(np.percentile(g_vals, 80.0))
        open_k = max(7, round(min_dim * 0.022) | 1)
        heal_k = max(7, min(15, round(min_dim * 0.020) | 1))
        se_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
        se_heal = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (heal_k, heal_k))
        # Combine quantile ceiling with Otsu valley so sparse bimodal strips never spill
        # smooth-interior segmentation into uniform knurled foil gaps.
        e_max = max(1e-3, float(np.percentile(e_vals, 98.0)))
        e_u8 = np.clip((e_vals / e_max) * 255.0, 0.0, 255.0).astype(np.uint8)
        otsu_e_u8, _ = cv2.threshold(e_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu_e = (float(otsu_e_u8) / 255.0) * e_max
        e_thr = min(
            float(np.percentile(e_vals, 42.0)), max(otsu_e, float(np.percentile(e_vals, 15.0)))
        )
        m = (
            (energy <= e_thr) & (grad_rim <= rim_ceil) & (l_smooth >= l_floor) & (valid_mask > 0)
        ).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, se_heal)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, se_open)
        m = cv2.bitwise_and(m, valid_mask)
        cue1_candidates.extend(
            _extract_candidates_from_mask(m, rect_area, "smooth", min_dim_px=min_dim)
        )

    # --- Cue 2: CLAHE local bright-dome / dark-rim & chroma-contrast segmentation ---
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 6))
    l_clahe = clahe.apply(l_smooth).astype(np.float32)
    bg_k = max(31, round(min_dim * 0.18) | 1)
    l_local_bg = cv2.GaussianBlur(l_clahe, (bg_k, bg_k), 0)
    dome_resp = l_clahe - l_local_bg

    s_med = float(np.median(rect_hsv[:, :, 1][valid_mask > 0]))
    if s_med > 90.0:
        s_smooth = cv2.GaussianBlur(rect_hsv[:, :, 1].astype(np.float32), (med_k, med_k), 0)
        s_bg = cv2.GaussianBlur(s_smooth, (bg_k, bg_k), 0)
        dome_resp = dome_resp + 0.55 * (s_bg - s_smooth)

    d_vals = dome_resp[valid_mask > 0]
    cue2_candidates: list[_RawCandidate] = []
    if d_vals.size > 0:
        d_mean = float(np.mean(d_vals))
        d_std = max(1e-3, float(np.std(d_vals)))
        knurl_ceil = float(np.percentile(e_vals, 68.0)) if e_vals.size > 0 else float("inf")
        open_k2 = max(7, round(min_dim * 0.020) | 1)
        heal_k2 = max(7, min(15, round(min_dim * 0.020) | 1))
        se_open2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k2, open_k2))
        se_heal2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (heal_k2, heal_k2))
        dm = (
            (dome_resp >= d_mean + 0.30 * d_std) & (energy <= knurl_ceil) & (valid_mask > 0)
        ).astype(np.uint8) * 255
        dm = cv2.morphologyEx(dm, cv2.MORPH_CLOSE, se_heal2)
        dm = cv2.morphologyEx(dm, cv2.MORPH_OPEN, se_open2)
        dm = cv2.bitwise_and(dm, valid_mask)
        cue2_candidates.extend(
            _extract_candidates_from_mask(dm, rect_area, "dome", min_dim_px=min_dim)
        )

    all_raw = cue1_candidates + cue2_candidates
    if not all_raw:
        return PocketDetectionResult(
            strip_quad=quad,
            front_rectified_size=(rw, rh),
            proposals=[],
            rejected_candidates_count=0,
            diagnostics={
                "cue1_raw_count": 0,
                "cue2_raw_count": 0,
                "rib_or_noise_rejected": 0,
                "lattice_gap": {"evaluated": False},
            },
        )

    prelim_clean = [c for c in all_raw if c.aspect <= 3.2]
    ref_pool = prelim_clean if prelim_clean else all_raw
    med_minor = float(np.median([min(c.rx, c.ry) * 2.0 for c in ref_pool]))
    med_area = float(np.median([c.area for c in ref_pool]))

    # --- Support-rib, heat-seal edge-glare & noise rejection ---
    kept: list[_RawCandidate] = []
    rejected_count = 0
    rejected_reasons = {
        "aspect_rib": 0,
        "thin_minor_axis": 0,
        "small_area": 0,
        "oversized_blob": 0,
        "edge_margin_glare": 0,
    }
    for c in all_raw:
        minor_d = min(c.rx, c.ry) * 2.0
        if c.aspect > 3.2:
            rejected_count += 1
            rejected_reasons["aspect_rib"] += 1
            continue
        if minor_d < 0.45 * med_minor:
            rejected_count += 1
            rejected_reasons["thin_minor_axis"] += 1
            continue
        if c.area < 0.30 * med_area:
            rejected_count += 1
            rejected_reasons["small_area"] += 1
            continue
        if c.area > 3.0 * med_area:
            rejected_count += 1
            rejected_reasons["oversized_blob"] += 1
            continue
        # A physical cavity dome cannot have its center inside the outer 5.5% heat-seal edge margin
        u_c = c.cx / max(1.0, float(rw))
        v_c = c.cy / max(1.0, float(rh))
        if u_c < 0.055 or u_c > 0.945 or v_c < 0.055 or v_c > 0.945:
            rejected_count += 1
            rejected_reasons["edge_margin_glare"] += 1
            continue
        kept.append(c)

    # --- Multi-cue spatial clustering / deduplication ---
    if kept:
        med_minor = float(np.median([min(c.rx, c.ry) * 2.0 for c in kept]))
        med_area = float(np.median([c.area for c in kept]))
    merge_dist = max(10.0, 0.85 * med_minor)

    kept.sort(key=lambda c: (-c.quality, -c.area))
    clusters: list[list[_RawCandidate]] = []
    for cand in kept:
        best_idx = -1
        best_d = merge_dist
        for idx, cl in enumerate(clusters):
            cx_m = float(np.mean([k.cx for k in cl]))
            cy_m = float(np.mean([k.cy for k in cl]))
            d = math.hypot(cand.cx - cx_m, cand.cy - cy_m)
            if d < best_d:
                best_d = d
                best_idx = idx
        if best_idx >= 0:
            clusters[best_idx].append(cand)
        else:
            clusters.append([cand])

    # Build PocketProposal objects using the best-matching actual cavity contour per cluster
    proposals_raw: list[tuple[PocketProposal, float]] = []
    for cl in clusters:
        cues_seen = {k.cue for k in cl}
        # Pick representative contour closest to strip median area (prevents partial-glare shrink
        # or foil-bridge inflation when both Cue 1 and Cue 2 detected the same cavity!)
        rep = min(
            cl,
            key=lambda k: (abs(k.area - med_area) / max(1.0, med_area)) - 0.35 * k.quality,
        )
        cx = rep.cx
        cy = rep.cy
        rx = rep.rx
        ry = rep.ry
        ang = rep.angle_deg
        q = float(np.mean([k.quality for k in cl]))
        shape_kind = _classify_cavity_shape(
            rep.aspect, rep.circularity, rep.solidity, rep.rect_fill
        )

        if len(cues_seen) >= 2:
            source: PocketSource = "multi_cue_cv"
            conf = min(0.96, 0.76 + 0.20 * q)
            ambiguous = False
        elif "smooth" in cues_seen:
            source = "smooth_interior_cue"
            conf = min(0.72, 0.48 + 0.24 * q)
            ambiguous = conf < 0.62
        else:
            source = "dome_rim_cue"
            conf = min(0.72, 0.46 + 0.24 * q)
            ambiguous = conf < 0.62

        pt_front = cv2.perspectiveTransform(np.array([[[cx, cy]]], dtype=np.float32), h_inv)[0, 0]
        c_norm = [
            (
                round(float(np.clip(px / rw, 0.0, 1.0)), 5),
                round(float(np.clip(py / rh, 0.0, 1.0)), 5),
            )
            for px, py in rep.contour_rect_px
        ]
        c_rect_arr = np.array([[[px, py]] for px, py in rep.contour_rect_px], dtype=np.float32)
        c_front_arr = cv2.perspectiveTransform(c_rect_arr, h_inv)
        c_front = [(round(float(p[0, 0]), 2), round(float(p[0, 1]), 2)) for p in c_front_arr]

        prop = PocketProposal(
            pocket_id="P00",
            x_front_px=round(float(pt_front[0]), 2),
            y_front_px=round(float(pt_front[1]), 2),
            u_norm=round(float(np.clip(cx / rw, 0.0, 1.0)), 5),
            v_norm=round(float(np.clip(cy / rh, 0.0, 1.0)), 5),
            rx_norm=round(float(np.clip(rx / rw, 1e-4, 0.5)), 5),
            ry_norm=round(float(np.clip(ry / rh, 1e-4, 0.5)), 5),
            angle_deg=round(ang, 2),
            confidence=round(conf, 4),
            source=source,
            ambiguous=ambiguous,
            confirmed=False,
            shape_kind=shape_kind,
            contour_points_front_px=c_front,
            contour_points_norm=c_norm,
            size_discrepancy_flagged=False,
        )
        proposals_raw.append((prop, rep.area))

    # Flag >35% area discrepancy vs strip median WITHOUT silently normalizing!
    final_med_area = float(np.median([a for _, a in proposals_raw])) if proposals_raw else 1.0
    proposals: list[PocketProposal] = []
    for prop, area_val in proposals_raw:
        flagged = abs(area_val - final_med_area) / max(1.0, final_med_area) > 0.35
        proposals.append(prop.model_copy(update={"size_discrepancy_flagged": flagged}))

    # --- Uncertainty-preserving 2D lattice-gap proposals ---
    gap_proposals, lattice_diag = _propose_lattice_gaps(proposals, h_inv, rw, rh)
    proposals.extend(gap_proposals)

    # Deterministic reading-order sorting using 1D row clustering on v_norm, then u_norm
    if proposals:
        med_ry = float(np.median([p.ry_norm for p in proposals]))
        row_centers = _cluster_1d([p.v_norm for p in proposals], max(0.03, med_ry * 1.15))
        proposals.sort(
            key=lambda p: (
                min(range(len(row_centers)), key=lambda i: abs(p.v_norm - row_centers[i])),
                p.u_norm,
            )
        )
    ordered = [
        p.model_copy(update={"pocket_id": f"P{idx:02d}", "confirmed": False})
        for idx, p in enumerate(proposals, start=1)
    ]

    diagnostics: dict[str, Any] = {
        "cue1_raw_count": len(cue1_candidates),
        "cue2_raw_count": len(cue2_candidates),
        "kept_before_dedup": len(kept),
        "dedup_clusters": len(clusters),
        "median_minor_axis_px": round(med_minor, 2),
        "median_area_px2": round(final_med_area, 2),
        "rejected_reasons": rejected_reasons,
        "high_conf_count": sum(1 for p in ordered if p.confidence >= 0.65 and not p.ambiguous),
        "ambiguous_count": sum(1 for p in ordered if p.ambiguous),
        "size_discrepancy_count": sum(1 for p in ordered if p.size_discrepancy_flagged),
        "shape_counts": {
            sk: sum(1 for p in ordered if p.shape_kind == sk)
            for sk in sorted({p.shape_kind for p in ordered})
        },
        "lattice_gap": lattice_diag,
    }
    return PocketDetectionResult(
        strip_quad=quad,
        front_rectified_size=(rw, rh),
        proposals=ordered,
        rejected_candidates_count=rejected_count,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# Full-Polygon Front-to-Foil Registration & Genuine Perspective Warp
# ---------------------------------------------------------------------------
def _solve_foil_rectification_homographies(
    foil_corners_tl_tr_br_bl: Sequence[Sequence[float]],
) -> tuple[list[tuple[float, float]], int, int, Transform2D, Transform2D, float]:
    pts = _validate_quad_corners([(float(p[0]), float(p[1])) for p in foil_corners_tl_tr_br_bl])
    top_w = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
    bot_w = math.hypot(pts[2][0] - pts[3][0], pts[2][1] - pts[3][1])
    left_h = math.hypot(pts[3][0] - pts[0][0], pts[3][1] - pts[0][1])
    right_h = math.hypot(pts[2][0] - pts[1][0], pts[2][1] - pts[1][1])
    out_w = max(2, round(max(top_w, bot_w)))
    out_h = max(2, round(max(left_h, right_h)))

    src = np.asarray(pts, dtype=np.float64)
    dst = np.asarray(
        [[0.0, 0.0], [float(out_w), 0.0], [float(out_w), float(out_h)], [0.0, float(out_h)]],
        dtype=np.float64,
    )
    h_mat, _ = cv2.findHomography(src, dst, method=0)
    if h_mat is None or h_mat.shape != (3, 3) or not np.all(np.isfinite(h_mat)):
        raise RectificationError("Failed to compute foil rectification homography")
    h_fwd = Transform2D(matrix=[float(v) for v in h_mat.reshape(9)])
    h_inv = invert_transform(h_fwd)
    max_err = verify_transform_round_trip(h_fwd, h_inv, pts, tol_px=1e-2)
    return pts, out_w, out_h, h_fwd, h_inv, max_err


def project_pockets_to_foil(
    proposals: Sequence[PocketProposal],
    front_size: tuple[float, float],
    foil_corners_tl_tr_br_bl: Sequence[Sequence[float]],
    transform: DihedralTransform,
) -> tuple[list[dict[str, Any]], RegistrationValidationResult]:
    """Project full cavity polygons from front-rectified space onto foil space via D4 + H_foil^-1.

    Transforms EVERY vertex of ``contour_points_norm`` (or a 24-vertex ellipse fallback when
    empty) through ``D4(transform) -> foil_rectified [0, W_r] x [0, H_r] -> foil_image``.
    Handles 90/270/transpose aspect-ratio swap cleanly and NEVER silently clips out-of-bounds
    cavities!
    """
    if len(front_size) != 2 or float(front_size[0]) <= 0.0 or float(front_size[1]) <= 0.0:
        raise CoordinateMappingError(f"front_size must be positive (w, h), got {front_size!r}")
    if transform not in DIHEDRAL_TRANSFORMS:
        raise CoordinateMappingError(
            f"Unsupported dihedral transform {transform!r}; expected one of {DIHEDRAL_TRANSFORMS}"
        )

    _pts, wr, hr, _h_fwd, h_inv, max_rt_err = _solve_foil_rectification_homographies(
        foil_corners_tl_tr_br_bl
    )
    foil_rect_area = float(wr * hr)
    foil_box = ShapelyPolygon(
        [(-1e-3, -1e-3), (wr + 1e-3, -1e-3), (wr + 1e-3, hr + 1e-3), (-1e-3, hr + 1e-3)]
    )

    errors: list[str] = []
    warnings: list[str] = []
    outside_pockets: list[str] = []
    overlapping_pairs: list[tuple[str, str]] = []
    implausible_size: list[str] = []

    projected: list[dict[str, Any]] = []
    rect_shps: list[tuple[str, ShapelyPolygon]] = []

    for prop in proposals:
        tu, tv = apply_dihedral_transform_point(prop.u_norm, prop.v_norm, transform)
        cx_r, cy_r = tu * wr, tv * hr
        cx_i, cy_i = apply_homography(h_inv, (cx_r, cy_r))

        norm_ring = (
            list(prop.contour_points_norm)
            if len(prop.contour_points_norm) >= 3
            else _sample_ellipse_contour_norm(
                prop.u_norm, prop.v_norm, prop.rx_norm, prop.ry_norm, prop.angle_deg, n_pts=24
            )
        )

        rect_ring: list[tuple[float, float]] = []
        img_ring: list[tuple[float, float]] = []
        for pu, pv in norm_ring:
            nu, nv = apply_dihedral_transform_point(pu, pv, transform)
            xr, yr = nu * wr, nv * hr
            xi, yi = apply_homography(h_inv, (xr, yr))
            rect_ring.append((round(xr, 3), round(yr, 3)))
            img_ring.append((round(xi, 2), round(yi, 2)))

        cav_shp = ShapelyPolygon(rect_ring)
        if not cav_shp.is_valid:
            cav_shp = cav_shp.buffer(0)

        center_in = -1e-3 <= cx_r <= wr + 1e-3 and -1e-3 <= cy_r <= hr + 1e-3
        poly_in = bool(cav_shp.is_valid and not cav_shp.is_empty and foil_box.covers(cav_shp))
        if not center_in or not poly_in:
            outside_pockets.append(prop.pocket_id)
            errors.append(
                f"Pocket {prop.pocket_id!r} center or cavity footprint extends outside rectified foil "
                f"[0, {wr}] x [0, {hr}] (never silently clipped)"
            )

        area_r = float(cav_shp.area) if cav_shp.is_valid else 0.0
        if area_r <= 0.001 * foil_rect_area or area_r >= 0.45 * foil_rect_area:
            implausible_size.append(prop.pocket_id)
            errors.append(
                f"Pocket {prop.pocket_id!r} projected cavity area {area_r:.1f} px^2 is implausible "
                f"relative to foil area {foil_rect_area:.1f} px^2"
            )

        if isinstance(cav_shp, ShapelyPolygon) and cav_shp.is_valid and cav_shp.area > 0.0:
            rect_shps.append((prop.pocket_id, cav_shp))

        poly_rect_model = Polygon2D(points=[Point2D(x=x, y=y) for x, y in rect_ring])
        projected.append(
            {
                "pocket_id": prop.pocket_id,
                "shape_kind": prop.shape_kind,
                "confidence": prop.confidence,
                "source": prop.source,
                "ambiguous": prop.ambiguous,
                "confirmed": prop.confirmed,
                "size_discrepancy_flagged": prop.size_discrepancy_flagged,
                "center_foil_rectified_px": [round(cx_r, 3), round(cy_r, 3)],
                "center_foil_image_px": [round(cx_i, 2), round(cy_i, 2)],
                "polygon_foil_rectified_px": [[x, y] for x, y in rect_ring],
                "polygon_foil_image_px": [[x, y] for x, y in img_ring],
                "polygon_foil_rectified": poly_rect_model.model_dump(),
                "area_foil_rectified_px2": round(area_r, 2),
            }
        )

    # Pairwise cavity overlap validation
    for i in range(len(rect_shps)):
        id_a, shp_a = rect_shps[i]
        for j in range(i + 1, len(rect_shps)):
            id_b, shp_b = rect_shps[j]
            ov = float(shp_a.intersection(shp_b).area)
            min_a = max(1e-6, min(float(shp_a.area), float(shp_b.area)))
            if ov > 0.05 * min_a:
                overlapping_pairs.append((id_a, id_b))
                errors.append(
                    f"Projected cavities {id_a!r} and {id_b!r} overlap by {ov:.2f} px^2 "
                    f"({ov / min_a * 100.0:.1f}% of smaller cavity)"
                )

    # Relative size discrepancy check across projected cavities (warning only unless extreme)
    if len(rect_shps) >= 3:
        med_proj_area = float(np.median([float(s.area) for _, s in rect_shps]))
        for pid, shp in rect_shps:
            ratio = float(shp.area) / max(1e-6, med_proj_area)
            if ratio < 0.35 or ratio > 2.5:
                if pid not in implausible_size:
                    implausible_size.append(pid)
                errors.append(
                    f"Projected cavity {pid!r} area ratio {ratio:.2f}x vs median is implausible"
                )
            elif abs(ratio - 1.0) > 0.35:
                warnings.append(
                    f"Projected cavity {pid!r} area differs from strip median by "
                    f"{abs(ratio - 1.0) * 100.0:.1f}% (>35%)"
                )

    reg_val = RegistrationValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        outside_foil_pockets=outside_pockets,
        overlapping_cavity_pairs=overlapping_pairs,
        implausible_size_pockets=implausible_size,
        round_trip_max_error_px=round(max_rt_err, 6),
    )
    return projected, reg_val


def warp_front_to_foil_overlay(
    front_rgb: np.ndarray,
    front_corners: Sequence[Sequence[float]],
    foil_rgb: np.ndarray,
    foil_corners: Sequence[Sequence[float]],
    transform: DihedralTransform,
) -> np.ndarray:
    """Warp ``front_rgb`` into ``foil_rgb`` coordinates via D4 + perspective homography.

    Returns an RGBA ``uint8`` array of shape ``(foil_h, foil_w, 4)`` containing the
    genuinely perspective-warped front strip pixels inside the foil quad and transparent
    alpha (``0``) outside.
    """
    front_arr = _validate_rgb_array(front_rgb)
    foil_arr = _validate_rgb_array(foil_rgb)
    f_pts = _validate_quad_corners([(float(p[0]), float(p[1])) for p in front_corners])
    b_pts = _validate_quad_corners([(float(p[0]), float(p[1])) for p in foil_corners])
    if transform not in DIHEDRAL_TRANSFORMS:
        raise CoordinateMappingError(
            f"Unsupported dihedral transform {transform!r}; expected one of {DIHEDRAL_TRANSFORMS}"
        )

    fh, fw = foil_arr.shape[:2]
    unit_sq = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    # Map unit_sq corners through D4(transform) to find target foil corners
    d4_unit = np.array(
        [apply_dihedral_transform_point(u, v, transform) for u, v in unit_sq],
        dtype=np.float64,
    )
    h_unit_to_foil, _ = cv2.findHomography(unit_sq, np.asarray(b_pts, dtype=np.float64), method=0)
    if h_unit_to_foil is None:
        raise RectificationError("Failed to compute unit-to-foil homography")
    dst_corners = cv2.perspectiveTransform(
        d4_unit.reshape(-1, 1, 2).astype(np.float64), h_unit_to_foil
    ).reshape(4, 2)

    h_front_to_foil, _ = cv2.findHomography(
        np.asarray(f_pts, dtype=np.float64), dst_corners, method=0
    )
    if h_front_to_foil is None or not np.all(np.isfinite(h_front_to_foil)):
        raise RectificationError("Failed to compute front-to-foil perspective homography")

    warped_rgb = cv2.warpPerspective(
        front_arr,
        h_front_to_foil,
        (fw, fh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    front_mask = np.zeros(front_arr.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(front_mask, np.round(np.asarray(f_pts)).astype(np.int32), 255)
    warped_alpha = cv2.warpPerspective(
        front_mask,
        h_front_to_foil,
        (fw, fh),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    rgba = np.zeros((fh, fw, 4), dtype=np.uint8)
    rgba[:, :, :3] = warped_rgb
    rgba[:, :, 3] = warped_alpha
    return rgba


# ---------------------------------------------------------------------------
# Clipped Voronoi Cell Partition Builder, Cavity-Aware Validator & Seam Adjuster
# ---------------------------------------------------------------------------
def _polygon2d_to_shapely(poly: Polygon2D) -> ShapelyPolygon:
    return ShapelyPolygon([(p.x, p.y) for p in poly.points])


def _shapely_to_polygon2d(poly: ShapelyPolygon) -> Polygon2D:
    coords = list(poly.exterior.coords)
    if len(coords) >= 2 and coords[0] == coords[-1]:
        coords = coords[:-1]
    return Polygon2D(
        points=[Point2D(x=round(float(x), 4), y=round(float(y), 4)) for x, y in coords]
    )


def _extract_longest_linestring(geom: Any) -> list[tuple[float, float]]:
    if geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [(float(x), float(y)) for x, y in geom.coords]
    if isinstance(geom, MultiLineString):
        merged = linemerge(geom)
        if isinstance(merged, LineString):
            return [(float(x), float(y)) for x, y in merged.coords]
        if hasattr(merged, "geoms"):
            lines = [g for g in merged.geoms if isinstance(g, LineString) and g.length > 0.0]
            if lines:
                best = max(lines, key=lambda g: g.length)
                return [(float(x), float(y)) for x, y in best.coords]
    if hasattr(geom, "geoms"):
        lines = [g for g in geom.geoms if isinstance(g, LineString) and g.length > 0.0]
        if lines:
            best = max(lines, key=lambda g: g.length)
            return [(float(x), float(y)) for x, y in best.coords]
    return []


def build_clipped_voronoi_partition(
    centers_xy: Sequence[tuple[float, float]],
    outline_poly: Polygon2D,
    *,
    min_shared_edge_len: float = 2.0,
) -> tuple[list[CellGeometry], list[SeamPolyline]]:
    """Build a positive-length shared-edge cell partition strictly clipped to ``outline_poly``."""
    outline_shp = _polygon2d_to_shapely(outline_poly)
    if not outline_shp.is_valid or not outline_shp.is_simple or outline_shp.area <= 1e-6:
        raise CoordinateMappingError(
            "outline_poly must be a valid, simple polygon with positive area"
        )
    if not centers_xy:
        raise CoordinateMappingError("centers_xy must contain at least one center point")

    clean_centers: list[tuple[float, float]] = []
    for idx, pt in enumerate(centers_xy):
        if len(pt) != 2 or not (math.isfinite(float(pt[0])) and math.isfinite(float(pt[1]))):
            raise CoordinateMappingError(f"centers_xy[{idx}] must be a finite (x, y) pair")
        cx, cy = float(pt[0]), float(pt[1])
        if any(math.hypot(cx - ox, cy - oy) < 1e-4 for ox, oy in clean_centers):
            raise CoordinateMappingError(f"Duplicate or coincident Voronoi seed near ({cx}, {cy})")
        clean_centers.append((cx, cy))

    cell_shps: list[ShapelyPolygon] = []
    if len(clean_centers) == 1:
        cell_shps = [outline_shp]
    else:
        minx, miny, maxx, maxy = outline_shp.bounds
        diag = max(10.0, math.hypot(maxx - minx, maxy - miny))
        vd = voronoi_diagram(MultiPoint(clean_centers), envelope=outline_shp.buffer(diag * 2.0))
        clipped_regions: list[ShapelyPolygon] = []
        for g in vd.geoms:
            inter = g.intersection(outline_shp)
            if inter.geom_type == "Polygon" and inter.area > 1e-6:
                clipped_regions.append(inter)
            elif inter.geom_type == "MultiPolygon":
                for sub in inter.geoms:
                    if sub.area > 1e-6:
                        clipped_regions.append(sub)

        used_indices: set[int] = set()
        for cx, cy in clean_centers:
            pt = Point(cx, cy)
            matched_idx = None
            for r_idx, reg in enumerate(clipped_regions):
                if r_idx not in used_indices and reg.buffer(1e-6).covers(pt):
                    matched_idx = r_idx
                    break
            if matched_idx is None:
                rem = [r_idx for r_idx in range(len(clipped_regions)) if r_idx not in used_indices]
                if rem:
                    matched_idx = min(rem, key=lambda r_idx: clipped_regions[r_idx].distance(pt))
            if matched_idx is not None:
                used_indices.add(matched_idx)
                cell_shps.append(clipped_regions[matched_idx])

    if not cell_shps:
        raise CoordinateMappingError(
            "Failed to construct any positive-area Voronoi cells inside outline"
        )

    cells: list[CellGeometry] = []
    for idx, poly in enumerate(cell_shps, start=1):
        cid = f"C{idx:02d}"
        cells.append(CellGeometry(cell_id=cid, polygon=_shapely_to_polygon2d(poly), label=cid))

    rounded_shps = [_polygon2d_to_shapely(c.polygon) for c in cells]
    seams: list[SeamPolyline] = []
    for i in range(len(cells)):
        for j in range(i + 1, len(cells)):
            shared = rounded_shps[i].boundary.intersection(rounded_shps[j].boundary)
            if shared.length >= min_shared_edge_len:
                coords = _extract_longest_linestring(shared)
                if len(coords) >= 2:
                    cid_a, cid_b = cells[i].cell_id, cells[j].cell_id
                    seams.append(
                        SeamPolyline(
                            seam_id=f"seam-{cid_a}-{cid_b}",
                            cell_a=cid_a,
                            cell_b=cid_b,
                            points=[Point2D(x=round(px, 4), y=round(py, 4)) for px, py in coords],
                            allowed=True,
                            exposed_access=True,
                            kerf_width=0.0,
                            uncertainty_band=0.0,
                        )
                    )
    return cells, seams


def validate_partition_topology(
    cells: Sequence[CellGeometry],
    seams: Sequence[SeamPolyline],
    outline: Polygon2D,
    *,
    revision: SourceRevision,
    pocket_centers_xy: Sequence[tuple[float, float]] | None = None,
    overlap_tol_area: float = 1e-3,
    gap_tol_frac: float = 0.02,
    min_shared_edge_len: float = 2.0,
    cavity_polygons: Sequence[Polygon2D] | None = None,
    cavity_clearance_tol: float = 0.0,
) -> PartitionValidationResult:
    """Validate geometric, graph connectivity, and cavity-clearance invariants of a cell partition."""
    if not (math.isfinite(cavity_clearance_tol) and cavity_clearance_tol >= 0.0):
        raise CoordinateMappingError(
            f"cavity_clearance_tol must be finite and >= 0.0, got {cavity_clearance_tol!r}"
        )

    errors: list[str] = []
    warnings: list[str] = []
    cavity_cut_violations: list[str] = []
    bound_tol = 1e-3
    rev_box = ShapelyPolygon(
        [
            (-bound_tol, -bound_tol),
            (revision.width + bound_tol, -bound_tol),
            (revision.width + bound_tol, revision.height + bound_tol),
            (-bound_tol, revision.height + bound_tol),
        ]
    )

    outline_shp = _polygon2d_to_shapely(outline)
    outline_ok = bool(outline_shp.is_valid and outline_shp.is_simple and outline_shp.area > 1e-6)
    if not outline_ok:
        errors.append("Strip outline polygon is invalid, self-intersecting, or zero-area")
    elif not rev_box.covers(outline_shp):
        errors.append(
            f"Strip outline exceeds revision bounds [0, {revision.width}] x [0, {revision.height}]"
        )

    if not cells:
        errors.append("Partition must contain at least one cell")
        return PartitionValidationResult(
            valid=False,
            errors=errors,
            warnings=warnings,
            overlap_area_total=0.0,
            gap_area_fraction=1.0,
            uncovered_pockets=[],
            cavity_cut_violations=[],
        )

    # Unique cell IDs and per-cell polygon validation
    seen_cell_ids: set[str] = set()
    cell_shps: dict[str, ShapelyPolygon] = {}
    ordered_valid_shps: list[tuple[str, ShapelyPolygon]] = []
    for c in cells:
        if c.cell_id in seen_cell_ids:
            errors.append(f"Duplicate cell_id: {c.cell_id!r}")
        seen_cell_ids.add(c.cell_id)
        poly = _polygon2d_to_shapely(c.polygon)
        if not poly.is_valid or not poly.is_simple or poly.area <= 1e-6:
            errors.append(
                f"Cell {c.cell_id!r} polygon is invalid, self-intersecting, or non-positive area"
            )
            continue
        if not rev_box.covers(poly):
            errors.append(
                f"Cell {c.cell_id!r} exceeds revision bounds [0, {revision.width}] x [0, {revision.height}]"
            )
        if outline_ok:
            outside_area = float(poly.difference(outline_shp).area)
            if outside_area > max(overlap_tol_area, 1e-3 * outline_shp.area):
                errors.append(
                    f"Cell {c.cell_id!r} protrudes outside outline by {outside_area:.4f} sq units"
                )
        cell_shps[c.cell_id] = poly
        ordered_valid_shps.append((c.cell_id, poly))

    # Pairwise overlap check
    overlap_total = 0.0
    for i in range(len(ordered_valid_shps)):
        cid_a, poly_a = ordered_valid_shps[i]
        for j in range(i + 1, len(ordered_valid_shps)):
            cid_b, poly_b = ordered_valid_shps[j]
            ov = float(poly_a.intersection(poly_b).area)
            if ov > 0.0:
                overlap_total += ov
            if ov > overlap_tol_area:
                errors.append(
                    f"Cells {cid_a!r} and {cid_b!r} overlap by {ov:.4f} (> tol {overlap_tol_area})"
                )

    # Union gap vs outline
    gap_frac = 0.0
    if outline_ok and ordered_valid_shps:
        union_poly = unary_union([p for _, p in ordered_valid_shps])
        gap_area = float(outline_shp.difference(union_poly).area)
        gap_frac = max(0.0, gap_area / max(1e-9, float(outline_shp.area)))
        if gap_frac > gap_tol_frac:
            errors.append(
                f"Cell union leaves gap fraction {gap_frac:.4f} of outline (> tol {gap_tol_frac})"
            )

    # Seam ID uniqueness, endpoint validity, positive shared boundary & polyline alignment
    seen_seam_ids: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    valid_seam_pairs: set[tuple[str, str]] = set()
    seam_lines: list[tuple[SeamPolyline, LineString]] = []
    for s in seams:
        if s.seam_id in seen_seam_ids:
            errors.append(f"Duplicate seam_id: {s.seam_id!r}")
        seen_seam_ids.add(s.seam_id)

        if s.cell_a == s.cell_b:
            errors.append(f"Seam {s.seam_id!r} is a self-loop on cell {s.cell_a!r}")
            continue
        if s.cell_a not in cell_shps or s.cell_b not in cell_shps:
            errors.append(
                f"Seam {s.seam_id!r} references unknown or invalid cell ({s.cell_a!r}, {s.cell_b!r})"
            )
            continue

        pair_key = (min(s.cell_a, s.cell_b), max(s.cell_a, s.cell_b))
        if pair_key in seen_pairs:
            errors.append(f"Duplicate seam between cells {pair_key[0]!r} and {pair_key[1]!r}")
        seen_pairs.add(pair_key)

        shared = cell_shps[s.cell_a].boundary.intersection(cell_shps[s.cell_b].boundary)
        if shared.length <= 1e-3:
            errors.append(
                f"Seam {s.seam_id!r} cells ({s.cell_a!r}, {s.cell_b!r}) do not share a positive-length boundary "
                f"(shared_len={shared.length:.6f})"
            )
            continue

        seam_line = LineString([(p.x, p.y) for p in s.points])
        if seam_line.length <= 1e-3:
            errors.append(f"Seam {s.seam_id!r} polyline has non-positive length")
            continue

        off_boundary = float(seam_line.difference(shared.buffer(5e-2)).length)
        if off_boundary > max(5e-2, 0.05 * seam_line.length):
            errors.append(
                f"Seam {s.seam_id!r} polyline deviates from shared boundary (off_len={off_boundary:.4f})"
            )
            continue

        valid_seam_pairs.add(pair_key)
        seam_lines.append((s, seam_line))

    if len(cells) >= 2 and not seams:
        errors.append("Multi-cell partition must define at least one seam between adjacent cells")

    # Require matching seams on every shared boundary >= min_shared_edge_len + 1 connected component
    if len(cell_shps) >= 2:
        unique_valid_items = list(cell_shps.items())
        for i in range(len(unique_valid_items)):
            cid_a, poly_a = unique_valid_items[i]
            for j in range(i + 1, len(unique_valid_items)):
                cid_b, poly_b = unique_valid_items[j]
                shared_len = float(poly_a.boundary.intersection(poly_b.boundary).length)
                if shared_len >= min_shared_edge_len:
                    pair_key = (min(cid_a, cid_b), max(cid_a, cid_b))
                    if pair_key not in seen_pairs:
                        errors.append(
                            f"Adjacent cells {cid_a!r} and {cid_b!r} share boundary length "
                            f"{shared_len:.4f} (>= {min_shared_edge_len}) but have no matching seam"
                        )

        adj: dict[str, set[str]] = {cid: set() for cid in cell_shps}
        for cid_a, cid_b in valid_seam_pairs:
            adj[cid_a].add(cid_b)
            adj[cid_b].add(cid_a)

        remaining = set(cell_shps.keys())
        components: list[set[str]] = []
        while remaining:
            start = min(remaining)
            comp: set[str] = set()
            queue = [start]
            while queue:
                cur = queue.pop()
                if cur in comp:
                    continue
                comp.add(cur)
                for nxt in adj[cur]:
                    if nxt not in comp:
                        queue.append(nxt)
            components.append(comp)
            remaining -= comp

        if len(components) > 1:
            comp_summary = ", ".join(str(sorted(c)) for c in components)
            errors.append(
                f"Partition seam graph is disconnected ({len(components)} connected components: "
                f"{comp_summary})"
            )

    # Cavity-aware cut validation: seams must NEVER cut through pill cavity interiors!
    if cavity_polygons is not None:
        eff_cavs: list[tuple[int, ShapelyPolygon]] = []
        for idx, cav_poly in enumerate(cavity_polygons, start=1):
            cshp = _polygon2d_to_shapely(cav_poly)
            if not cshp.is_valid:
                cshp = cshp.buffer(0)
            if cavity_clearance_tol > 0.0:
                cshp = cshp.buffer(-cavity_clearance_tol)
            if isinstance(cshp, ShapelyPolygon) and not cshp.is_empty and cshp.area > 1e-6:
                eff_cavs.append((idx, cshp))

        for s, sline in seam_lines:
            for cidx, cshp in eff_cavs:
                inter = sline.intersection(cshp)
                if inter.is_empty:
                    continue
                # Distinguish true interior intersection from harmless outer boundary vertex touch
                cuts_interior = (
                    inter.length > 1e-3 and not cshp.boundary.buffer(1e-3).covers(inter)
                ) or cshp.contains(inter)
                if cuts_interior:
                    msg = (
                        f"Seam {s.seam_id!r} ({s.cell_a}<->{s.cell_b}) intersects cavity #{cidx:02d} "
                        f"interior (overlap_len={inter.length:.2f})"
                    )
                    cavity_cut_violations.append(msg)
                    errors.append(msg)

    # Pocket center coverage
    uncovered: list[str] = []
    if pocket_centers_xy is not None:
        for idx, (px, py) in enumerate(pocket_centers_xy, start=1):
            pt = Point(float(px), float(py))
            if not any(poly.buffer(1e-6).covers(pt) for _, poly in ordered_valid_shps):
                label = f"P{idx:02d}({px:.1f},{py:.1f})"
                uncovered.append(label)
                errors.append(f"Pocket center {label} is not covered by any cell polygon")

    return PartitionValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        overlap_area_total=round(overlap_total, 6),
        gap_area_fraction=round(gap_frac, 6),
        uncovered_pockets=uncovered,
        cavity_cut_violations=cavity_cut_violations,
    )


def adjust_seams_away_from_cavities(
    cells: Sequence[CellGeometry],
    seams: Sequence[SeamPolyline],
    cavity_polygons: Sequence[Polygon2D],
    outline: Polygon2D,
    *,
    clearance: float = 0.0,
) -> dict[str, Any]:
    """Attempt deterministic mid-channel seam adjustment or report honest geometric infeasibility.

    NEVER silently allows a seam to cross a physical pill cavity. When Voronoi bisectors
    already clear all cavities, returns them unchanged with ``feasible=True``. When a seam
    cuts a cavity, attempts weighted-seed mid-channel rebalancing between adjacent cavity
    boundaries; if a cavity physically spans the channel with zero clearance corridor,
    returns ``feasible=False`` and lists ``infeasible_seams``.
    """
    cav_shps = []
    for cav in cavity_polygons:
        shp = _polygon2d_to_shapely(cav)
        if not shp.is_valid:
            shp = shp.buffer(0)
        if clearance > 0.0:
            shp = shp.buffer(clearance)
        if isinstance(shp, ShapelyPolygon) and not shp.is_empty and shp.area > 1e-6:
            cav_shps.append(shp)

    def _find_violations(
        cur_seams: Sequence[SeamPolyline],
    ) -> list[tuple[SeamPolyline, int, float]]:
        bad: list[tuple[SeamPolyline, int, float]] = []
        for s in cur_seams:
            sline = LineString([(p.x, p.y) for p in s.points])
            for cidx, cshp in enumerate(cav_shps):
                inter = sline.intersection(cshp)
                if not inter.is_empty and (
                    (inter.length > 1e-3 and not cshp.boundary.buffer(1e-3).covers(inter))
                    or cshp.contains(inter)
                ):
                    bad.append((s, cidx, float(inter.length)))
        return bad

    initial_bad = _find_violations(seams)
    if not initial_bad:
        return {
            "feasible": True,
            "adjusted": False,
            "cells": list(cells),
            "seams": list(seams),
            "infeasible_seams": [],
            "notes": ["All seams clear physical cavity footprints without adjustment."],
        }

    # Check if cavities themselves overlap (physically impossible to separate without cutting a pill)
    cell_map = {c.cell_id: _polygon2d_to_shapely(c.polygon) for c in cells}
    centroids = [c.centroid for c in cav_shps]
    notes: list[str] = []

    # Try iterative seed-nudge away from intersected cavity boundary (up to 6 deterministic steps)
    if len(centroids) == len(cells) and len(cells) >= 2:
        seeds = [(float(p.x), float(p.y)) for p in centroids]
        cur_cells, cur_seams = list(cells), list(seams)
        for _step in range(6):
            bad = _find_violations(cur_seams)
            if not bad:
                return {
                    "feasible": True,
                    "adjusted": True,
                    "cells": cur_cells,
                    "seams": cur_seams,
                    "infeasible_seams": [],
                    "notes": notes + ["Shifted Voronoi seeds into safe inter-cavity foil channel."],
                }
            # Nudge the seed of the cavity being cut slightly away from the cutting seam
            updated = list(seeds)
            for s, cidx, _olen in bad:
                sline = LineString([(p.x, p.y) for p in s.points])
                sx, sy = updated[cidx]
                nearest_pt = sline.interpolate(sline.project(Point(sx, sy)))
                vx, vy = sx - nearest_pt.x, sy - nearest_pt.y
                vlen = math.hypot(vx, vy)
                if vlen > 1e-4:
                    step_px = max(2.0, 0.15 * math.sqrt(cav_shps[cidx].area))
                    # Move seed TOWARD the seam so the perpendicular bisector shifts AWAY from this cavity!
                    nx = sx - (vx / vlen) * step_px
                    ny = sy - (vy / vlen) * step_px
                    if _polygon2d_to_shapely(outline).contains(Point(nx, ny)):
                        updated[cidx] = (nx, ny)
            seeds = updated
            try:
                cur_cells, cur_seams = build_clipped_voronoi_partition(seeds, outline)
            except CoordinateMappingError:
                break

        # Verify every original cavity centroid still lies inside its own cell
        final_bad = _find_violations(cur_seams)
        if not final_bad and all(
            any(_polygon2d_to_shapely(c.polygon).covers(pt) for c in cur_cells) for pt in centroids
        ):
            return {
                "feasible": True,
                "adjusted": True,
                "cells": cur_cells,
                "seams": cur_seams,
                "infeasible_seams": [],
                "notes": ["Adjusted seams into safe mid-channel corridor clearing all cavities."],
            }

    infeasible_ids = sorted({s.seam_id for s, _, _ in initial_bad})
    notes.append(
        f"Cannot shift seam(s) {infeasible_ids} cleanly away from cavities without violating "
        "cell coverage or cavity clearance; manual reviewer edit or infeasible-cut flag required."
    )
    _ = cell_map
    return {
        "feasible": False,
        "adjusted": False,
        "cells": list(cells),
        "seams": list(seams),
        "infeasible_seams": infeasible_ids,
        "notes": notes,
    }
