"""Generic blister-strip pocket detection, D4 dihedral transforms, and partition validation.

Strictly deterministic and strip-agnostic: zero LLM calls, zero hardcoded pocket
counts, medicine names, filenames, or coordinates. All detected pockets and
Voronoi partitions remain ``confirmed=False`` until explicitly confirmed by a
human reviewer.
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
# Typed Result Models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StripQuadProposal:
    """Unconfirmed 4-corner blister-strip localization proposal in source image pixels."""

    found: bool
    corners_tl_tr_br_bl: list[tuple[float, float]]
    bbox_xywh: tuple[int, int, int, int]
    mask: np.ndarray


class PocketProposal(BaseModel):
    """One unconfirmed candidate blister pocket detected on the front face."""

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


@dataclass(frozen=True)
class PocketDetectionResult:
    """Complete output of generic multi-cue pocket detection on one front image."""

    strip_quad: StripQuadProposal
    front_rectified_size: tuple[int, int]
    proposals: list[PocketProposal]
    rejected_candidates_count: int
    diagnostics: dict[str, Any] = field(default_factory=dict)


class PartitionValidationResult(BaseModel):
    """Deterministic topology validation outcome for a candidate cell partition."""

    model_config = ConfigDict(frozen=True)

    valid: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    overlap_area_total: float = Field(default=0.0, ge=0.0)
    gap_area_fraction: float = Field(default=0.0, ge=0.0)
    uncovered_pockets: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Generic Strip Quad Localization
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
    # Guard against degenerate duplicate picks on axis-aligned/45-deg boxes
    if len({(round(x, 3), round(y, 3)) for x, y in ordered}) < 4:
        cx, cy = float(arr[:, 0].mean()), float(arr[:, 1].mean())
        by_ang = sorted(arr.tolist(), key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
        # atan2 in image coords (+y down): top-left has smallest angle near -3*pi/4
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


def detect_strip_quad(rgb: np.ndarray) -> StripQuadProposal:
    """Locate the blister-strip 4-corner quad using background-adaptive Lab & texture cues.

    Avoids desk specular-glare bleed by estimating the outer-border background Lab
    distribution and scoring foreground contours by rectangularity and area.
    """
    arr = _validate_rgb_array(rgb)
    h, w = arr.shape[:2]
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # Estimate background appearance from image border strips (outer 5% ring)
    bm_y = max(4, round(h * 0.05))
    bm_x = max(4, round(w * 0.05))
    border_pixels = np.concatenate(
        [
            lab[:bm_y, :, :].reshape(-1, 3),
            lab[h - bm_y :, :, :].reshape(-1, 3),
            lab[:, :bm_x, :].reshape(-1, 3),
            lab[:, w - bm_x :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_lab = np.median(border_pixels, axis=0)
    bg_l_hi = float(np.percentile(border_pixels[:, 0], 92.0))

    # Weighted Lab distance from background + local texture energy (embossed foil/PVC)
    dl = np.maximum(0.0, lab[:, :, 0] - bg_lab[0])
    da = lab[:, :, 1] - bg_lab[1]
    db = lab[:, :, 2] - bg_lab[2]
    chroma_dist = np.sqrt(da * da + db * db)
    lab_dist = np.sqrt(dl * dl + 2.25 * (da * da + db * db))

    lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_32F, ksize=3))
    tex_k = max(9, round(min(h, w) * 0.02) | 1)
    tex_energy = cv2.GaussianBlur(lap, (tex_k, tex_k), 0)
    border_tex = np.concatenate(
        [
            tex_energy[:bm_y, :].ravel(),
            tex_energy[h - bm_y :, :].ravel(),
            tex_energy[:, :bm_x].ravel(),
            tex_energy[:, w - bm_x :].ravel(),
        ]
    )
    tex_bg_hi = float(np.percentile(border_tex, 95.0))

    # Two complementary foreground masks:
    # (a) strong perceptual Lab chroma above background lightness (avoids dark glossy desk reflections
    #     that have artificially high HSV saturation at low brightness)
    # (b) bright above border background OR strong embossed texture
    l_thresh = max(145.0, min(195.0, bg_l_hi + 32.0))
    bright_fg = lab[:, :, 0] >= l_thresh
    chroma_fg = (chroma_dist >= 28.0) & (lab[:, :, 0] >= float(bg_lab[0]) + 22.0)
    tex_fg = (tex_energy >= max(10.0, tex_bg_hi * 2.5 + 5.0)) & (lab_dist >= 22.0)

    # Also evaluate Otsu on lab_dist as a clean fallback for synthetic or inverted-contrast strips
    dist_u8 = np.clip(lab_dist * 1.5, 0, 255).astype(np.uint8)
    otsu_val, otsu_mask = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    use_otsu = otsu_val >= 35.0

    raw_mask = ((bright_fg | chroma_fg | tex_fg).astype(np.uint8)) * 255
    chroma_mask = (chroma_fg.astype(np.uint8)) * 255
    candidate_masks: list[tuple[np.ndarray, float]] = [(chroma_mask, 1.15), (raw_mask, 1.0)]
    if use_otsu:
        candidate_masks.append((otsu_mask, 0.85))

    k_close = max(11, round(min(h, w) * 0.025) | 1)
    k_open = max(9, round(min(h, w) * 0.018) | 1)
    se_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    se_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))

    best_contour: np.ndarray | None = None
    best_score = -1.0

    for cmask, mask_weight in candidate_masks:
        cleaned = cv2.morphologyEx(cmask, cv2.MORPH_CLOSE, se_close)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, se_open)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            area_frac = area / float(h * w)
            if area_frac < 0.04 or area_frac > 0.88:
                continue
            bx, by, bbw, bbh = cv2.boundingRect(cnt)
            edges_touched = (
                int(bx <= 2) + int(by <= 2) + int(bx + bbw >= w - 2) + int(by + bbh >= h - 2)
            )
            rect = cv2.minAreaRect(cnt)
            rw, rh = float(rect[1][0]), float(rect[1][1])
            if rw < 10.0 or rh < 10.0:
                continue
            aspect = max(rw, rh) / min(rw, rh)
            if aspect > 4.0:
                continue
            rect_fill = area / max(1.0, rw * rh)
            if rect_fill < 0.58:
                continue
            # Strongly prefer clean interior rectangular strips over border-touching desk glare
            border_penalty = 1.0 if edges_touched == 0 else (0.65 if edges_touched == 1 else 0.15)
            score = mask_weight * border_penalty * area_frac * (rect_fill**2.0)
            if score > best_score:
                best_score = score
                best_contour = cnt

    if best_contour is None:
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
        )

    hull = cv2.convexHull(best_contour)
    rect = cv2.minAreaRect(hull)
    box = cv2.boxPoints(rect)
    box[:, 0] = np.clip(box[:, 0], 1.0, float(w - 1))
    box[:, 1] = np.clip(box[:, 1], 1.0, float(h - 1))
    corners = _order_quad_tl_tr_br_bl(box)
    x, y, bw, bh = cv2.boundingRect(hull)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [hull], -1, 255, thickness=cv2.FILLED)
    return StripQuadProposal(
        found=True,
        corners_tl_tr_br_bl=corners,
        bbox_xywh=(int(x), int(y), int(bw), int(bh)),
        mask=mask,
    )


# ---------------------------------------------------------------------------
# Generic Multi-Cue Pocket Detection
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
    cue: Literal["smooth", "dome"]
    quality: float


def _extract_candidates_from_mask(
    binary_mask: np.ndarray,
    rect_area: float,
    cue: Literal["smooth", "dome"],
    *,
    min_dim_px: float,
) -> list[_RawCandidate]:
    """Extract elliptical cavity candidates from a binary mask, splitting merged domes via EDT."""
    h, w = binary_mask.shape[:2]
    out: list[_RawCandidate] = []
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 0.005 * rect_area or area > 0.45 * rect_area:
            continue

        # Only attempt EDT watershed splitting on non-convex (pinched) merged blobs,
        # never on a clean convex single oval/oblong capsule!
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
            if solidity < 0.72:
                continue

            if len(scnt) >= 5:
                (cx, cy), (d1, d2), ang = cv2.fitEllipse(scnt)
                # Reject degenerate ellipse fits
                if not (math.isfinite(cx) and math.isfinite(cy) and d1 > 2.0 and d2 > 2.0):
                    continue
                major = max(d1, d2)
                minor = min(d1, d2)
                # Convert ellipse axes to approximate x/y half-extents for normalized reporting
                rad = math.radians(ang)
                rx = math.hypot((d1 * 0.5) * math.cos(rad), (d2 * 0.5) * math.sin(rad))
                ry = math.hypot((d1 * 0.5) * math.sin(rad), (d2 * 0.5) * math.cos(rad))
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
            # Ensure center lies inside rectified strip bounds
            if not (0.0 <= cx <= float(w) and 0.0 <= cy <= float(h)):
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
                    cue=cue,
                    quality=quality,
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

    # Snap every existing proposal (including medium-confidence) to nearest lattice slot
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

    # Require >= 90% of high-conf points on lattice AND >= 75% grid occupancy
    # (rejects irregular quincunx 2-1-2 whose 3x3 occupancy is 5/9 = 55.6%!)
    if fit_ratio < 0.90 or occupancy < 0.75:
        return [], diag

    diag["regular_lattice_detected"] = True
    if len(occupied) == total_slots:
        return [], diag

    med_ang = float(np.median([p.angle_deg for p in high_conf]))
    gaps: list[PocketProposal] = []
    for ri, vc in enumerate(row_centers):
        for ci, uc in enumerate(col_centers):
            if (ri, ci) in occupied:
                continue
            rx_px, ry_px = uc * rw, vc * rh
            pt_front = cv2.perspectiveTransform(
                np.array([[[rx_px, ry_px]]], dtype=np.float32), h_inv
            )[0, 0]
            gaps.append(
                PocketProposal(
                    pocket_id=f"P_GAP_{ri}_{ci}",
                    x_front_px=round(float(pt_front[0]), 2),
                    y_front_px=round(float(pt_front[1]), 2),
                    u_norm=round(float(np.clip(uc, 0.0, 1.0)), 5),
                    v_norm=round(float(np.clip(vc, 0.0, 1.0)), 5),
                    rx_norm=round(float(np.clip(med_rx, 1e-4, 0.5)), 5),
                    ry_norm=round(float(np.clip(med_ry, 1e-4, 0.5)), 5),
                    angle_deg=round(med_ang, 2),
                    confidence=0.35,
                    source="lattice_gap_proposal",
                    ambiguous=True,
                    confirmed=False,
                )
            )
    diag["gaps_added"] = len(gaps)
    return gaps, diag


def detect_pocket_proposals(
    rgb: np.ndarray,
    strip_quad: StripQuadProposal | None = None,
) -> PocketDetectionResult:
    """Detect candidate blister pockets generically using two complementary CV cues.

    Zero hardcoded pocket counts or strip templates. Supports regular grids and
    irregular staggered layouts while rejecting thin stiffening ribs and glare noise.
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

    # Scale rectified working space cleanly up to max side 900 px while preserving aspect ratio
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

    # Warp the actual strip foreground mask into rectified space and inset mildly (~2.5%)
    # to exclude outer desk corners and heat-seal bevel reflections while keeping edge-row pockets.
    warped_quad_mask = cv2.warpPerspective(quad.mask, h_fwd, (rw, rh), flags=cv2.INTER_NEAREST)
    warped_quad_mask = (warped_quad_mask > 127).astype(np.uint8) * 255
    erode_k = max(5, round(min_dim * 0.028) | 1)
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

    # --- Cue 1: Smooth-interior segmentation (preserving knurled-foil texture) ---
    # Compute high-frequency texture energy BEFORE any morphological closing so
    # periodic knurled foil embossing is never flattened into a false smooth plateau.
    tex_k = max(9, round(min_dim * 0.024) | 1)
    l_blur3 = cv2.GaussianBlur(l_chan, (3, 3), 0)
    lap = np.abs(cv2.Laplacian(l_blur3, cv2.CV_32F, ksize=3))
    gx = cv2.Sobel(l_blur3, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(l_blur3, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    energy = cv2.GaussianBlur(0.65 * lap + 0.35 * grad, (tex_k, tex_k), 0)

    # Median + bilateral smoothing reduces specular knurl peaks without inflating
    # foil brightness above matte tablet domes.
    med_k = max(5, min(9, round(min_dim * 0.012) | 1))
    l_smooth = cv2.medianBlur(l_chan, med_k)
    l_smooth = cv2.bilateralFilter(l_smooth, d=7, sigmaColor=25, sigmaSpace=25)

    e_vals = energy[valid_mask > 0]
    l_vals = l_smooth[valid_mask > 0]
    cue1_candidates: list[_RawCandidate] = []
    if e_vals.size > 0 and l_vals.size > 0:
        # Exclude dark printed text / dark crevices using brightness floor on un-closed L
        l_floor = float(np.percentile(l_vals, 35.0))
        open_k = max(7, round(min_dim * 0.022) | 1)
        heal_k = max(9, round(min_dim * 0.026) | 1)
        se_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
        se_heal = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (heal_k, heal_k))
        e_thr = float(np.percentile(e_vals, 42.0))
        m = ((energy <= e_thr) & (l_smooth >= l_floor) & (valid_mask > 0)).astype(np.uint8) * 255
        # Close binary mask first to heal thin 1D score lines / glare streaks inside domes,
        # then open to remove thin foil bridges and edge slivers.
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, se_heal)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, se_open)
        cue1_candidates.extend(
            _extract_candidates_from_mask(m, rect_area, "smooth", min_dim_px=min_dim)
        )

    # --- Cue 2: CLAHE local bright-dome / dark-rim & chroma-contrast segmentation ---
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 6))
    l_clahe = clahe.apply(l_smooth).astype(np.float32)
    bg_k = max(31, round(min_dim * 0.18) | 1)
    l_local_bg = cv2.GaussianBlur(l_clahe, (bg_k, bg_k), 0)
    dome_resp = l_clahe - l_local_bg

    # On colored PVC strips, pale tablets also have lower saturation than the deep-colored foil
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
        # Reject heavily knurled inter-pocket foil patches while keeping smooth domes
        knurl_ceil = float(np.percentile(e_vals, 68.0)) if e_vals.size > 0 else float("inf")
        open_k2 = max(7, round(min_dim * 0.020) | 1)
        heal_k2 = max(9, round(min_dim * 0.024) | 1)
        se_open2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k2, open_k2))
        se_heal2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (heal_k2, heal_k2))
        dm = (
            (dome_resp >= d_mean + 0.30 * d_std) & (energy <= knurl_ceil) & (valid_mask > 0)
        ).astype(np.uint8) * 255
        dm = cv2.morphologyEx(dm, cv2.MORPH_CLOSE, se_heal2)
        dm = cv2.morphologyEx(dm, cv2.MORPH_OPEN, se_open2)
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

    # First-pass coarse deduplication per cue to compute unbiased median minor axis & area
    prelim_clean = [c for c in all_raw if c.aspect <= 3.2]
    ref_pool = prelim_clean if prelim_clean else all_raw
    med_minor = float(np.median([min(c.rx, c.ry) * 2.0 for c in ref_pool]))
    med_area = float(np.median([c.area for c in ref_pool]))

    # --- Support-rib & noise rejection ---
    kept: list[_RawCandidate] = []
    rejected_count = 0
    rejected_reasons = {"aspect_rib": 0, "thin_minor_axis": 0, "small_area": 0, "oversized_blob": 0}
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
        kept.append(c)

    # --- Multi-cue spatial clustering / deduplication ---
    # Re-estimate median minor axis from surviving cavities
    if kept:
        med_minor = float(np.median([min(c.rx, c.ry) * 2.0 for c in kept]))
    merge_dist = max(10.0, 0.85 * med_minor)

    # Sort highest quality first for deterministic greedy clustering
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

    # Build PocketProposal objects
    proposals: list[PocketProposal] = []
    for cl in clusters:
        cues_seen = {k.cue for k in cl}
        cx = float(np.median([k.cx for k in cl]))
        cy = float(np.median([k.cy for k in cl]))
        rx = float(np.median([k.rx for k in cl]))
        ry = float(np.median([k.ry for k in cl]))
        ang = float(np.median([k.angle_deg for k in cl]))
        q = float(np.mean([k.quality for k in cl]))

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
        proposals.append(
            PocketProposal(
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
            )
        )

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
        "median_area_px2": round(med_area, 2),
        "rejected_reasons": rejected_reasons,
        "high_conf_count": sum(1 for p in ordered if p.confidence >= 0.65 and not p.ambiguous),
        "ambiguous_count": sum(1 for p in ordered if p.ambiguous),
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
# Clipped Voronoi Cell Partition Builder & Deterministic Topology Validator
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
                # Fallback to nearest unused clipped region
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

    # Re-parse rounded polygons so seam polylines match exact serialized cell vertices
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
) -> PartitionValidationResult:
    """Validate geometric and graph invariants of a candidate blister-strip cell partition."""
    errors: list[str] = []
    warnings: list[str] = []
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

    if len(cells) >= 2 and not seams:
        errors.append("Multi-cell partition must define at least one seam between adjacent cells")

    # Require every pair of distinct cells sharing a positive-length boundary (>= min_shared_edge_len)
    # to have a matching declared seam, and require the seam graph to be 1 connected component.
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
    )
