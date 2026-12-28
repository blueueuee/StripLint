"""Deterministic synthetic blister-strip renderer with separated ground truth.

Renders arbitrary r x c grids and irregular cell graphs into realistic,
metadata-free PNG/JPEG images paired with a physically separated
``SyntheticStripManifest``. Ground-truth labels, filenames, and metadata are
never embedded in rendered image bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.geometry.base import BaseGeometry

from backend.vision.errors import VisualTestError
from backend.vision.types import (
    ImageMimeType,
    SyntheticCondition,
    SyntheticOccurrenceGT,
    SyntheticRenderResult,
    SyntheticStripManifest,
)
from shared.schemas.enums import FieldType, LayerType, ObservationState
from shared.schemas.fixtures.builder import build_canonical_2x5_design
from shared.schemas.geometry import Box2D, Point2D, Polygon2D, Transform2D
from shared.schemas.models import DesignSnapshot, Instance

DEFAULT_NEUTRAL_BG: tuple[int, int, int] = (232, 235, 238)
_BASE_TEXTURE_SEED = 0x51A1
_FIT_TOLERANCE_PX = 0.5
_MIN_BOX_SPAN = 1e-3

_INK_COLORS: dict[str, tuple[int, int, int]] = {
    FieldType.NAME.value: (14, 35, 66),
    FieldType.STRENGTH.value: (18, 72, 92),
    FieldType.BATCH.value: (28, 32, 38),
    FieldType.EXPIRY.value: (74, 24, 36),
}
_DEFAULT_INK_COLOR: tuple[int, int, int] = (24, 28, 34)


@dataclass(frozen=True)
class _ScaleSpec:
    px_per_unit: float
    mm_per_unit: float
    px_per_mm: float
    origin_x: float
    origin_y: float
    clean_width_px: int
    clean_height_px: int
    physical_width_mm: float
    physical_height_mm: float

    def to_clean_px(self, x: float, y: float) -> tuple[float, float]:
        return (
            (x - self.origin_x) * self.px_per_unit,
            (y - self.origin_y) * self.px_per_unit,
        )


def _poly_bounds(poly: Polygon2D) -> tuple[float, float, float, float]:
    xs = [p.x for p in poly.points]
    ys = [p.y for p in poly.points]
    return min(xs), min(ys), max(xs), max(ys)


def _compute_scale_spec(snapshot: DesignSnapshot, dpi: int) -> _ScaleSpec:
    if dpi <= 0:
        raise ValueError(f"dpi must be positive, got {dpi}")
    unit = snapshot.geometry.unit
    px_per_mm = dpi / 25.4
    if unit == "mm":
        px_per_unit = px_per_mm
        mm_per_unit = 1.0
    elif unit == "um":
        px_per_unit = px_per_mm / 1000.0
        mm_per_unit = 0.001
    elif unit == "px":
        px_per_unit = 1.0
        mm_per_unit = 25.4 / dpi
    else:  # "normalized"
        px_per_unit = float(dpi)
        mm_per_unit = 25.4

    ox0, oy0, ox1, oy1 = _poly_bounds(snapshot.geometry.oriented_outline)
    span_x = ox1 - ox0
    span_y = oy1 - oy0
    if span_x <= 0.0 or span_y <= 0.0:
        raise ValueError("oriented_outline must have positive width and height")

    clean_width_px = max(1, round(span_x * px_per_unit))
    clean_height_px = max(1, round(span_y * px_per_unit))
    return _ScaleSpec(
        px_per_unit=px_per_unit,
        mm_per_unit=mm_per_unit,
        px_per_mm=px_per_mm,
        origin_x=ox0,
        origin_y=oy0,
        clean_width_px=clean_width_px,
        clean_height_px=clean_height_px,
        physical_width_mm=span_x * mm_per_unit,
        physical_height_mm=span_y * mm_per_unit,
    )


def _normalize_homography(mat: np.ndarray) -> np.ndarray:
    m = np.asarray(mat, dtype=np.float64).reshape(3, 3)
    if abs(m[2, 2]) > 1e-12:
        m = m / m[2, 2]
    return m


def _mat_to_transform(mat: np.ndarray) -> Transform2D:
    m = _normalize_homography(mat)
    return Transform2D(matrix=[float(v) for v in m.reshape(9)])


def _apply_homography(mat: np.ndarray, poly: Polygon2D) -> Polygon2D:
    pts: list[Point2D] = []
    for p in poly.points:
        vec = mat @ np.array([p.x, p.y, 1.0], dtype=np.float64)
        w = vec[2] if abs(vec[2]) > 1e-12 else 1e-12
        pts.append(Point2D(x=float(vec[0] / w), y=float(vec[1] / w)))
    return Polygon2D(points=pts)


def _bounds_to_safe_box_2d(
    xs: list[float],
    ys: list[float],
    *,
    width: int,
    height: int,
) -> Box2D:
    """Convert pixel coordinate arrays into a strictly valid clamped Gemini Box2D."""
    scale_x = 1000.0 / float(width)
    scale_y = 1000.0 / float(height)
    x0 = max(0.0, min(1000.0, min(xs) * scale_x))
    x1 = max(0.0, min(1000.0, max(xs) * scale_x))
    y0 = max(0.0, min(1000.0, min(ys) * scale_y))
    y1 = max(0.0, min(1000.0, max(ys) * scale_y))

    if x0 >= x1:
        if x0 >= 1000.0 - _MIN_BOX_SPAN:
            x0, x1 = 1000.0 - _MIN_BOX_SPAN, 1000.0
        else:
            x1 = min(1000.0, x0 + _MIN_BOX_SPAN)
    if y0 >= y1:
        if y0 >= 1000.0 - _MIN_BOX_SPAN:
            y0, y1 = 1000.0 - _MIN_BOX_SPAN, 1000.0
        else:
            y1 = min(1000.0, y0 + _MIN_BOX_SPAN)

    return Box2D(y0=y0, x0=x0, y1=y1, x1=x1)


def _load_font(field_type: str, px_per_mm: float) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    nominal_mm = 2.2 if field_type == FieldType.NAME.value else 2.0
    size_px = max(8, round(nominal_mm * px_per_mm))
    return ImageFont.load_default(size=size_px)


def _build_foil_canvas(width: int, height: int) -> Image.Image:
    """Generate a subtle deterministic brushed-aluminum blister foil background."""
    rng = np.random.default_rng(_BASE_TEXTURE_SEED)
    yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    # Subtle diagonal metallic sheen + vertical falloff
    base = 216.0 - 14.0 * yy + 10.0 * np.exp(-((xx - 0.35) ** 2 + (yy - 0.3) ** 2) / 0.18)
    # Brushed horizontal grain (low amplitude so text contrast stays high)
    row_streaks = rng.normal(0.0, 2.2, size=(height, 1)).astype(np.float32)
    fine_noise = rng.normal(0.0, 1.3, size=(height, width)).astype(np.float32)
    gray = np.clip(base + row_streaks + fine_noise, 180.0, 240.0)

    rgb = np.stack([gray - 2.0, gray, gray + 4.0], axis=-1)
    rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def _draw_dashed_polyline(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    *,
    color: tuple[int, int, int],
    width: int,
    dash_px: float,
    gap_px: float,
) -> None:
    if len(pts) < 2:
        return
    step = dash_px + gap_px
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        dx, dy = x1 - x0, y1 - y0
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-6:
            continue
        ux, uy = dx / seg_len, dy / seg_len
        pos = 0.0
        while pos < seg_len:
            end = min(pos + dash_px, seg_len)
            sx, sy = x0 + ux * pos, y0 + uy * pos
            ex, ey = x0 + ux * end, y0 + uy * end
            draw.line([(sx, sy), (ex, ey)], fill=color, width=width)
            pos += step


@dataclass(frozen=True)
class _RenderedRecord:
    inst: Instance
    clean_poly: Polygon2D
    clean_glyph_poly: Polygon2D | None
    fit_mismatch: str | None


def _largest_polygon_to_poly2d(geom: BaseGeometry) -> Polygon2D | None:
    """Convert a Shapely geometry (or largest polygonal member) into a Polygon2D."""
    if geom.is_empty:
        return None
    if geom.geom_type == "Polygon":
        poly = geom
    elif geom.geom_type in ("MultiPolygon", "GeometryCollection"):
        polys = [g for g in geom.geoms if g.geom_type == "Polygon" and g.area > 0.0]
        if not polys:
            return None
        poly = max(polys, key=lambda g: g.area)
    else:
        return None

    coords = list(poly.exterior.coords)
    if len(coords) >= 2 and coords[0] == coords[-1]:
        coords = coords[:-1]
    if len(coords) < 3:
        return None
    return Polygon2D(points=[Point2D(x=float(x), y=float(y)) for x, y in coords])


def _render_clean_canvas(
    snapshot: DesignSnapshot,
    spec: _ScaleSpec,
) -> tuple[Image.Image, list[_RenderedRecord], list[str]]:
    """Render the flat, un-stressed blister strip canvas and measure glyph fits."""
    img = _build_foil_canvas(spec.clean_width_px, spec.clean_height_px)
    draw = ImageDraw.Draw(img, "RGBA")

    line_w = max(1, round(0.22 * spec.px_per_mm))
    dash_px = max(3.0, 1.3 * spec.px_per_mm)
    gap_px = max(2.0, 0.9 * spec.px_per_mm)

    # Subtle foil cells and embossed pocket wells (kept low-contrast under printed ink)
    for cell in snapshot.geometry.cells:
        cpts = [spec.to_clean_px(p.x, p.y) for p in cell.polygon.points]
        draw.polygon(cpts, fill=(214, 219, 226, 48), outline=(146, 156, 168, 170))
        if cell.pocket_keep_out is not None:
            kpts = [spec.to_clean_px(p.x, p.y) for p in cell.pocket_keep_out.points]
            kxs = [p[0] for p in kpts]
            kys = [p[1] for p in kpts]
            kx0, ky0, kx1, ky1 = min(kxs), min(kys), max(kxs), max(kys)
            radius = max(2.0, 0.14 * min(kx1 - kx0, ky1 - ky0))
            draw.rounded_rectangle(
                [kx0, ky0, kx1, ky1],
                radius=radius,
                fill=(198, 205, 214, 90),
                outline=(168, 176, 186, 150),
                width=max(1, line_w // 2),
            )
            inset = max(1.0, 0.4 * spec.px_per_mm)
            if kx1 - kx0 > 2 * inset and ky1 - ky0 > 2 * inset:
                draw.rounded_rectangle(
                    [kx0 + inset, ky0 + inset, kx1 - inset, ky1 - inset],
                    radius=max(1.0, radius - inset),
                    fill=(206, 212, 220, 60),
                    outline=(232, 236, 240, 120),
                    width=1,
                )

    # Tear-perforation seams along shared edges
    if snapshot.geometry.seam_polylines:
        for seam in snapshot.geometry.seam_polylines:
            spts = [spec.to_clean_px(p.x, p.y) for p in seam.points]
            if seam.allowed:
                _draw_dashed_polyline(
                    draw,
                    spts,
                    color=(102, 112, 124),
                    width=line_w,
                    dash_px=dash_px,
                    gap_px=gap_px,
                )
            else:
                draw.line(spts, fill=(134, 142, 152, 180), width=max(1, line_w))

    # Crisp outer foil border
    opts = [spec.to_clean_px(p.x, p.y) for p in snapshot.geometry.oriented_outline.points]
    draw.polygon(opts, outline=(104, 114, 126, 255), width=max(2, line_w))

    # Print each text occurrence at its exact DPI-derived nominal size (never shrink)
    rendered_records: list[_RenderedRecord] = []
    fit_mismatches: list[str] = []

    for inst in snapshot.instances:
        clean_pts = [
            Point2D(x=px, y=py)
            for px, py in (spec.to_clean_px(p.x, p.y) for p in inst.polygon.points)
        ]
        clean_poly = Polygon2D(points=clean_pts)
        clean_glyph_poly: Polygon2D | None = None
        fit_mismatch: str | None = None

        text = inst.raw or ""
        if inst.observation_state != ObservationState.ABSENT and text:
            px0, py0, px1, py1 = _poly_bounds(clean_poly)
            pw = px1 - px0
            ph = py1 - py0

            if inst.layer == LayerType.VARIABLE_CODER:
                draw.polygon(
                    [(p.x, p.y) for p in clean_pts],
                    fill=(238, 240, 242, 68),
                )

            field_key = inst.type.value
            font = _load_font(field_key, spec.px_per_mm)
            bbox = draw.textbbox((0, 0), text, font=font)
            gw = float(bbox[2] - bbox[0])
            gh = float(bbox[3] - bbox[1])

            if gw > pw + _FIT_TOLERANCE_PX or gh > ph + _FIT_TOLERANCE_PX:
                fit_mismatch = (
                    f"{inst.instance_id}: glyph bbox {gw:.1f}x{gh:.1f}px overflows "
                    f"polygon {pw:.1f}x{ph:.1f}px"
                )
                fit_mismatches.append(fit_mismatch)

            tx = px0 + (pw - gw) / 2.0 - bbox[0]
            ty = py0 + (ph - gh) / 2.0 - bbox[1]
            ink = _INK_COLORS.get(field_key, _DEFAULT_INK_COLOR)
            draw.text((tx, ty), text, font=font, fill=(*ink, 255))

            # Measure exact tight ink envelope from a text-only alpha mask
            mask_img = Image.new("L", (spec.clean_width_px, spec.clean_height_px), 0)
            mask_draw = ImageDraw.Draw(mask_img)
            mask_draw.text((tx, ty), text, font=font, fill=255)
            ys, xs = np.nonzero(np.asarray(mask_img) > 0)
            if xs.size > 0 and ys.size > 0:
                gx0 = float(xs.min())
                gy0 = float(ys.min())
                gx1 = float(xs.max()) + 1.0
                gy1 = float(ys.max()) + 1.0
                clean_glyph_poly = Polygon2D(
                    points=[
                        Point2D(x=gx0, y=gy0),
                        Point2D(x=gx1, y=gy0),
                        Point2D(x=gx1, y=gy1),
                        Point2D(x=gx0, y=gy1),
                    ]
                )

        rendered_records.append(
            _RenderedRecord(
                inst=inst,
                clean_poly=clean_poly,
                clean_glyph_poly=clean_glyph_poly,
                fit_mismatch=fit_mismatch,
            )
        )

    return img.convert("RGB"), rendered_records, fit_mismatches


def _build_rotation_homography(
    clean_w: int,
    clean_h: int,
    angle_deg: float,
) -> tuple[np.ndarray, int, int]:
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    cx, cy = clean_w / 2.0, clean_h / 2.0

    t_to_origin = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    rot = np.array([[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    raw = rot @ t_to_origin

    corners = np.array(
        [[0.0, 0.0, 1.0], [clean_w, 0.0, 1.0], [clean_w, clean_h, 1.0], [0.0, clean_h, 1.0]],
        dtype=np.float64,
    ).T
    warped = raw @ corners
    margin = max(12, round(0.06 * min(clean_w, clean_h)))
    min_x, max_x = float(warped[0].min()), float(warped[0].max())
    min_y, max_y = float(warped[1].min()), float(warped[1].max())

    out_w = max(1, math.ceil(max_x - min_x + 2 * margin))
    out_h = max(1, math.ceil(max_y - min_y + 2 * margin))
    t_fit = np.array(
        [[1.0, 0.0, margin - min_x], [0.0, 1.0, margin - min_y], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return _normalize_homography(t_fit @ raw), out_w, out_h


def _build_perspective_homography(
    clean_w: int,
    clean_h: int,
    rng: np.random.Generator,
    *,
    jitter_low: float = 0.06,
    jitter_high: float = 0.14,
) -> tuple[np.ndarray, int, int, float]:
    jitter_frac = float(rng.uniform(jitter_low, jitter_high))
    min_dim = float(min(clean_w, clean_h))
    margin = max(12, round(0.08 * min_dim))
    max_shift = jitter_frac * min_dim

    # Deterministic asymmetric projective tilt so H[2, :2] is genuinely non-zero
    tilt_side = int(rng.choice([-1, 1]))
    src_quad = np.array(
        [
            [0.0, 0.0],
            [float(clean_w), 0.0],
            [float(clean_w), float(clean_h)],
            [0.0, float(clean_h)],
        ],
        dtype=np.float32,
    )
    if tilt_side > 0:
        offsets = np.array(
            [
                [0.85 * max_shift, 0.35 * max_shift],
                [-0.75 * max_shift, 0.12 * max_shift],
                [-0.10 * max_shift, -0.35 * max_shift],
                [0.10 * max_shift, -0.10 * max_shift],
            ],
            dtype=np.float32,
        )
    else:
        offsets = np.array(
            [
                [0.15 * max_shift, 0.15 * max_shift],
                [-0.15 * max_shift, 0.45 * max_shift],
                [-0.90 * max_shift, -0.25 * max_shift],
                [0.75 * max_shift, -0.15 * max_shift],
            ],
            dtype=np.float32,
        )
    dst_quad = src_quad + offsets
    min_x = float(dst_quad[:, 0].min())
    min_y = float(dst_quad[:, 1].min())
    dst_quad[:, 0] += margin - min_x
    dst_quad[:, 1] += margin - min_y

    out_w = max(1, math.ceil(float(dst_quad[:, 0].max()) + margin))
    out_h = max(1, math.ceil(float(dst_quad[:, 1].max()) + margin))
    h = cv2.getPerspectiveTransform(src_quad, dst_quad)
    return _normalize_homography(h), out_w, out_h, jitter_frac


def _build_combined_homography(
    clean_w: int,
    clean_h: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int, int, float, float]:
    angle_deg = float(rng.choice([-1, 1]) * rng.uniform(4.0, 10.0))
    h_rot, rot_w, rot_h = _build_rotation_homography(clean_w, clean_h, angle_deg)
    h_persp, out_w, out_h, jitter_frac = _build_perspective_homography(
        rot_w, rot_h, rng, jitter_low=0.05, jitter_high=0.10
    )
    h_combined = _normalize_homography(h_persp @ h_rot)
    return h_combined, out_w, out_h, angle_deg, jitter_frac


def _apply_glare(
    arr: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, Polygon2D, dict[str, float | int | str | bool]]:
    h, w = arr.shape[:2]
    cx = float(rng.uniform(0.25 * w, 0.75 * w))
    cy = float(rng.uniform(0.25 * h, 0.75 * h))
    angle_deg = float(rng.uniform(-42.0, 42.0))
    sigma_x = float(rng.uniform(0.18 * w, 0.34 * w))
    sigma_y = float(rng.uniform(0.08 * h, 0.16 * h))
    peak_alpha = float(rng.uniform(0.65, 0.90))

    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    xr = cos_a * dx + sin_a * dy
    yr = -sin_a * dx + cos_a * dy
    gauss = np.exp(-0.5 * ((xr / max(sigma_x, 1.0)) ** 2 + (yr / max(sigma_y, 1.0)) ** 2))
    alpha = np.clip(peak_alpha * gauss, 0.0, 0.95)[..., None]

    glare_color = np.array([252.0, 253.0, 255.0], dtype=np.float32)
    out = arr.astype(np.float32) * (1.0 - alpha) + glare_color * alpha
    out_u8 = np.clip(out, 0.0, 255.0).astype(np.uint8)

    pts: list[Point2D] = []
    for k in range(16):
        theta = 2.0 * math.pi * k / 16.0
        lx = sigma_x * math.cos(theta)
        ly = sigma_y * math.sin(theta)
        gx = cx + cos_a * lx - sin_a * ly
        gy = cy + sin_a * lx + cos_a * ly
        pts.append(Point2D(x=float(gx), y=float(gy)))
    region = Polygon2D(points=pts)

    params: dict[str, float | int | str | bool] = {
        "glare_center_x_px": round(cx, 2),
        "glare_center_y_px": round(cy, 2),
        "glare_angle_deg": round(angle_deg, 2),
        "glare_sigma_x_px": round(sigma_x, 2),
        "glare_sigma_y_px": round(sigma_y, 2),
        "glare_peak_alpha": round(peak_alpha, 3),
    }
    return out_u8, region, params


def _apply_blur(
    arr: np.ndarray,
    rng: np.random.Generator,
    *,
    dpi: int,
    sigma_low: float = 1.8,
    sigma_high: float = 3.0,
) -> tuple[np.ndarray, float, int]:
    scale = max(0.5, dpi / 300.0)
    sigma = float(rng.uniform(sigma_low, sigma_high)) * scale
    ksize = max(3, round(sigma * 4.0) | 1)
    blurred = cv2.GaussianBlur(arr, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
    return blurred, sigma, ksize


def _apply_partial_occlusion(
    arr: np.ndarray,
    rendered_polys: list[Polygon2D],
    rng: np.random.Generator,
) -> tuple[np.ndarray, Polygon2D, dict[str, float | int | str | bool]]:
    h, w = arr.shape[:2]
    if rendered_polys:
        target = rendered_polys[int(rng.integers(0, len(rendered_polys)))]
        tx0, ty0, tx1, ty1 = _poly_bounds(target)
        tw = max(4.0, tx1 - tx0)
        th = max(4.0, ty1 - ty0)
        cov_w = tw * float(rng.uniform(0.55, 0.85))
        cov_h = th * float(rng.uniform(1.15, 1.50))
        ox0 = tx0 + float(rng.uniform(0.0, max(1.0, tw - cov_w)))
        oy0 = ty0 - 0.5 * (cov_h - th)
        ox1 = ox0 + cov_w
        oy1 = oy0 + cov_h
    else:
        ox0, oy0 = 0.35 * w, 0.30 * h
        ox1, oy1 = 0.55 * w, 0.70 * h

    ox0 = max(0.0, min(float(w - 2), ox0))
    oy0 = max(0.0, min(float(h - 2), oy0))
    ox1 = max(ox0 + 1.0, min(float(w), ox1))
    oy1 = max(oy0 + 1.0, min(float(h), oy1))

    region = Polygon2D(
        points=[
            Point2D(x=ox0, y=oy0),
            Point2D(x=ox1, y=oy0),
            Point2D(x=ox1, y=oy1),
            Point2D(x=ox0, y=oy1),
        ]
    )

    out_img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(out_img, "RGBA")
    shadow_pad = max(2.0, 0.08 * min(ox1 - ox0, oy1 - oy0))
    draw.rectangle(
        [ox0 - shadow_pad, oy0 - shadow_pad, ox1 + shadow_pad, oy1 + shadow_pad],
        fill=(32, 36, 40, 64),
    )
    draw.rectangle([ox0, oy0, ox1, oy1], fill=(56, 60, 66, 255), outline=(40, 44, 48, 255))

    params: dict[str, float | int | str | bool] = {
        "occluder_x0_px": round(ox0, 2),
        "occluder_y0_px": round(oy0, 2),
        "occluder_x1_px": round(ox1, 2),
        "occluder_y1_px": round(oy1, 2),
    }
    return np.asarray(out_img.convert("RGB"), dtype=np.uint8), region, params


def _shapely_poly(poly: Polygon2D) -> ShapelyPolygon:
    sp = ShapelyPolygon([(p.x, p.y) for p in poly.points])
    if not sp.is_valid:
        sp = sp.buffer(0)
    return sp


def _encode_image_bytes(
    arr: np.ndarray,
    *,
    mime_type: ImageMimeType,
    jpeg_quality: int = 95,
) -> bytes:
    """Encode RGB array strictly without EXIF, PNG text chunks, or metadata."""
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    if mime_type == "image/png":
        img.save(buf, format="PNG", pnginfo=None)
    elif mime_type == "image/jpeg":
        img.save(buf, format="JPEG", quality=jpeg_quality, subsampling=0)
    else:
        raise ValueError(f"Unsupported mime_type: {mime_type!r}")
    return buf.getvalue()


def render_synthetic_strip(
    snapshot: DesignSnapshot,
    *,
    condition: SyntheticCondition = "clean",
    seed: int = 42,
    dpi: int = 300,
    mime_type: ImageMimeType = "image/png",
    jpeg_quality: int = 95,
) -> SyntheticRenderResult:
    """Render a synthetic blister strip with a physically separated ground-truth manifest."""
    rng = np.random.default_rng(seed)
    spec = _compute_scale_spec(snapshot, dpi)
    clean_img, rendered_records, fit_mismatches = _render_clean_canvas(snapshot, spec)
    clean_arr = np.asarray(clean_img, dtype=np.uint8)

    h_fwd = np.eye(3, dtype=np.float64)
    out_w, out_h = spec.clean_width_px, spec.clean_height_px
    rendered_arr = clean_arr
    affected_regions: list[Polygon2D] = []
    stress_params: dict[str, float | int | str | bool] = {"condition": condition}
    occluder_poly: ShapelyPolygon | None = None
    glare_poly: ShapelyPolygon | None = None
    global_blur = False

    if condition == "clean":
        pass
    elif condition == "glare":
        rendered_arr, g_region, g_params = _apply_glare(clean_arr, rng)
        affected_regions.append(g_region)
        stress_params.update(g_params)
        glare_poly = _shapely_poly(g_region)
    elif condition == "blur":
        rendered_arr, sigma, ksize = _apply_blur(clean_arr, rng, dpi=dpi)
        stress_params["blur_sigma_px"] = round(sigma, 3)
        stress_params["blur_kernel_size"] = ksize
        global_blur = True
        affected_regions.append(
            Polygon2D(
                points=[
                    Point2D(x=0.0, y=0.0),
                    Point2D(x=float(out_w), y=0.0),
                    Point2D(x=float(out_w), y=float(out_h)),
                    Point2D(x=0.0, y=float(out_h)),
                ]
            )
        )
    elif condition == "rotation":
        angle_deg = float(rng.choice([-1, 1]) * rng.uniform(6.0, 18.0))
        h_fwd, out_w, out_h = _build_rotation_homography(
            spec.clean_width_px, spec.clean_height_px, angle_deg
        )
        rendered_arr = cv2.warpPerspective(
            clean_arr,
            h_fwd,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=DEFAULT_NEUTRAL_BG,
        )
        stress_params["rotation_deg"] = round(angle_deg, 3)
    elif condition == "perspective":
        h_fwd, out_w, out_h, jitter_frac = _build_perspective_homography(
            spec.clean_width_px, spec.clean_height_px, rng
        )
        rendered_arr = cv2.warpPerspective(
            clean_arr,
            h_fwd,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=DEFAULT_NEUTRAL_BG,
        )
        stress_params["perspective_jitter_frac"] = round(jitter_frac, 4)
    elif condition == "combined":
        h_fwd, out_w, out_h, angle_deg, jitter_frac = _build_combined_homography(
            spec.clean_width_px, spec.clean_height_px, rng
        )
        warped = cv2.warpPerspective(
            clean_arr,
            h_fwd,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=DEFAULT_NEUTRAL_BG,
        )
        glared, g_region, g_params = _apply_glare(warped, rng)
        rendered_arr, sigma, ksize = _apply_blur(
            glared, rng, dpi=dpi, sigma_low=1.0, sigma_high=2.0
        )
        affected_regions.append(g_region)
        stress_params.update(g_params)
        stress_params["rotation_deg"] = round(angle_deg, 3)
        stress_params["perspective_jitter_frac"] = round(jitter_frac, 4)
        stress_params["blur_sigma_px"] = round(sigma, 3)
        stress_params["blur_kernel_size"] = ksize
        glare_poly = _shapely_poly(g_region)
        global_blur = True
    elif condition == "partial_occlusion":
        pre_polys = [_apply_homography(h_fwd, rec.clean_poly) for rec in rendered_records]
        rendered_arr, occ_region, occ_params = _apply_partial_occlusion(clean_arr, pre_polys, rng)
        affected_regions.append(occ_region)
        stress_params.update(occ_params)
        occluder_poly = _shapely_poly(occ_region)
    else:
        raise ValueError(f"Unsupported synthetic condition: {condition!r}")

    h_inv = _normalize_homography(np.linalg.inv(h_fwd))
    frame_poly = ShapelyPolygon([(0.0, 0.0), (out_w, 0.0), (out_w, out_h), (0.0, out_h)])

    occurrences: list[SyntheticOccurrenceGT] = []
    occluded_count = 0

    for rec in rendered_records:
        inst = rec.inst
        clean_poly = rec.clean_poly
        clean_glyph_poly = rec.clean_glyph_poly
        fit_mismatch = rec.fit_mismatch

        rendered_poly = _apply_homography(h_fwd, clean_poly)
        rxs = [p.x for p in rendered_poly.points]
        rys = [p.y for p in rendered_poly.points]
        rendered_box = _bounds_to_safe_box_2d(rxs, rys, width=out_w, height=out_h)

        # Transform exact text-only glyph envelope (never enlarged by glare/blur)
        rendered_glyph_poly: Polygon2D | None = None
        rendered_glyph_box: Box2D | None = None
        visible_glyph_poly: Polygon2D | None = None
        glyph_occlusion_frac = 1.0

        if clean_glyph_poly is not None:
            rendered_glyph_poly = _apply_homography(h_fwd, clean_glyph_poly)
            gxs = [p.x for p in rendered_glyph_poly.points]
            gys = [p.y for p in rendered_glyph_poly.points]
            rendered_glyph_box = _bounds_to_safe_box_2d(gxs, gys, width=out_w, height=out_h)

            sp_glyph = _shapely_poly(rendered_glyph_poly)
            glyph_area = sp_glyph.area
            if glyph_area > 0.0:
                vis_glyph_geom = sp_glyph.intersection(frame_poly)
                if occluder_poly is not None:
                    vis_glyph_geom = vis_glyph_geom.difference(occluder_poly)
                vis_glyph_area = vis_glyph_geom.area
                if vis_glyph_area / glyph_area < 0.01:
                    visible_glyph_poly = None
                    glyph_occlusion_frac = 1.0
                else:
                    visible_glyph_poly = _largest_polygon_to_poly2d(vis_glyph_geom)
                    if visible_glyph_poly is None:
                        glyph_occlusion_frac = 1.0
                    else:
                        glyph_occlusion_frac = max(0.0, min(1.0, 1.0 - vis_glyph_area / glyph_area))
                        if glyph_occlusion_frac <= 1e-6:
                            glyph_occlusion_frac = 0.0

        sp_occ = _shapely_poly(rendered_poly)
        occ_area = sp_occ.area
        in_frame_poly = sp_occ.intersection(frame_poly) if occ_area > 0.0 else None
        clipped_frac = (
            max(0.0, min(1.0, 1.0 - in_frame_poly.area / occ_area))
            if in_frame_poly is not None
            else 0.0
        )
        if clipped_frac <= 1e-6:
            clipped_frac = 0.0
        out_of_frame = (
            occ_area > 0.0 and in_frame_poly is not None and in_frame_poly.area / occ_area < 0.01
        )

        occlusion_frac = 0.0
        occluded = False
        stress_affected = global_blur or out_of_frame or clipped_frac > 0.0

        if out_of_frame:
            occlusion_frac = 1.0
            occluded = True
        elif in_frame_poly is not None and (occluder_poly is not None or clipped_frac > 0.0):
            visible_poly = (
                in_frame_poly.difference(occluder_poly)
                if occluder_poly is not None
                else in_frame_poly
            )
            occlusion_frac = max(0.0, min(1.0, 1.0 - visible_poly.area / occ_area))
            if occlusion_frac <= 1e-6:
                occlusion_frac = 0.0
            occluded = clipped_frac > 0.0 or occlusion_frac >= 0.15
            if occlusion_frac > 0.0:
                stress_affected = True

        if glare_poly is not None and occ_area > 0.0 and sp_occ.intersects(glare_poly):
            stress_affected = True

        if occluded:
            occluded_count += 1

        occurrences.append(
            SyntheticOccurrenceGT(
                instance_id=inst.instance_id,
                type=inst.type.value,
                expected_raw=inst.raw or "",
                cell_hint=inst.cell_hint,
                semantic_group=inst.semantic_group,
                layer=inst.layer.value,
                clean_polygon_px=clean_poly,
                rendered_polygon_px=rendered_poly,
                rendered_box_2d=rendered_box,
                source_polygon_mm=inst.polygon,
                clean_glyph_polygon_px=clean_glyph_poly,
                rendered_glyph_polygon_px=rendered_glyph_poly,
                rendered_glyph_box_2d=rendered_glyph_box,
                visible_glyph_polygon_px=visible_glyph_poly,
                glyph_occlusion_fraction=glyph_occlusion_frac,
                occluded=occluded,
                occlusion_fraction=occlusion_frac,
                stress_affected=stress_affected,
                fit_mismatch=fit_mismatch,
            )
        )

    if condition == "partial_occlusion":
        stress_params["occluded_count"] = occluded_count

    image_bytes = _encode_image_bytes(
        rendered_arr,
        mime_type=mime_type,
        jpeg_quality=jpeg_quality,
    )
    image_digest = hashlib.sha256(image_bytes).hexdigest()

    manifest = SyntheticStripManifest(
        design_label=snapshot.design_label,
        source_revision_id=snapshot.revision.revision_id,
        source_geometry_id=snapshot.geometry.geometry_id,
        condition=condition,
        seed=seed,
        dpi=dpi,
        width_px=out_w,
        height_px=out_h,
        clean_width_px=spec.clean_width_px,
        clean_height_px=spec.clean_height_px,
        physical_width_mm=spec.physical_width_mm,
        physical_height_mm=spec.physical_height_mm,
        forward_transform_clean_to_rendered=_mat_to_transform(h_fwd),
        inverse_transform_rendered_to_clean=_mat_to_transform(h_inv),
        stress_params=stress_params,
        affected_regions_px=affected_regions,
        fit_mismatches=fit_mismatches,
        occurrences=occurrences,
        image_digest=image_digest,
    )

    return SyntheticRenderResult(
        image_bytes=image_bytes,
        mime_type=mime_type,
        manifest=manifest,
    )


def render_masked_fragment(
    snapshot: DesignSnapshot,
    retained_polygon_mm: Polygon2D,
    *,
    dpi: int = 300,
    condition: SyntheticCondition = "clean",
    seed: int = 42,
    neutral_bg: tuple[int, int, int] = DEFAULT_NEUTRAL_BG,
) -> bytes:
    """Mask pixels outside ``retained_polygon_mm`` onto ``neutral_bg`` without stretching.

    Preserves the exact rendered canvas dimensions, DPI, color profile, and
    antialiasing of ``render_synthetic_strip`` so blind visual evaluations never
    leak fragment geometry via resizing.
    """
    rendered = render_synthetic_strip(
        snapshot,
        condition=condition,
        seed=seed,
        dpi=dpi,
        mime_type="image/png",
    )
    manifest = rendered.manifest
    spec = _compute_scale_spec(snapshot, dpi)
    clean_poly = Polygon2D(
        points=[
            Point2D(x=cx, y=cy)
            for cx, cy in (spec.to_clean_px(p.x, p.y) for p in retained_polygon_mm.points)
        ]
    )
    h_fwd = np.asarray(
        manifest.forward_transform_clean_to_rendered.matrix,
        dtype=np.float64,
    ).reshape(3, 3)
    rendered_poly = _apply_homography(h_fwd, clean_poly)

    with Image.open(io.BytesIO(rendered.image_bytes)) as img:
        fg = img.convert("RGB")
        bg = Image.new("RGB", fg.size, color=neutral_bg)
        mask = Image.new("L", fg.size, color=0)
        mask_draw = ImageDraw.Draw(mask)
        mask_draw.polygon([(p.x, p.y) for p in rendered_poly.points], fill=255)
        composited = Image.composite(fg, bg, mask)
        out = np.asarray(composited, dtype=np.uint8)

    return _encode_image_bytes(out, mime_type="image/png")


def _rasterize_retained_mask(retained_geometry: BaseGeometry, spec: _ScaleSpec) -> np.ndarray:
    """Rasterize any Shapely geometry (with holes, MultiPolygon, GeometryCollection) to 0/255 mask."""
    mask = np.zeros((spec.clean_height_px, spec.clean_width_px), dtype=np.uint8)

    def _to_pts(coords: Sequence[tuple[float, ...]]) -> np.ndarray:
        return np.array(
            [
                [round(cx), round(cy)]
                for cx, cy in (spec.to_clean_px(float(c[0]), float(c[1])) for c in coords)
            ],
            dtype=np.int32,
        )

    def _draw_geom(geom: BaseGeometry) -> None:
        if geom.is_empty:
            return
        if geom.geom_type == "Polygon":
            poly_mask = np.zeros_like(mask)
            ext_pts = _to_pts(list(geom.exterior.coords))
            if len(ext_pts) >= 3:
                cv2.fillPoly(poly_mask, [ext_pts], 255, lineType=cv2.LINE_8)
            for interior in geom.interiors:
                hole_pts = _to_pts(list(interior.coords))
                if len(hole_pts) >= 3:
                    cv2.fillPoly(poly_mask, [hole_pts], 0, lineType=cv2.LINE_8)
            np.maximum(mask, poly_mask, out=mask)
        elif geom.geom_type in ("MultiPolygon", "GeometryCollection"):
            for sub in geom.geoms:
                _draw_geom(sub)

    _draw_geom(retained_geometry)
    return mask


def render_retained_geometry_fragment(
    snapshot: DesignSnapshot,
    retained_geometry: BaseGeometry,
    *,
    realized_instances: Sequence[Instance] | None = None,
    dpi: int = 300,
    condition: SyntheticCondition = "clean",
    seed: int = 42,
    neutral_bg: tuple[int, int, int] = DEFAULT_NEUTRAL_BG,
) -> tuple[bytes, Transform2D, Transform2D, tuple[int, int]]:
    """Render a physically scaled fragment masked strictly to ``retained_geometry``.

    Anti-leakage pipeline order:
      1. Validate physical unit (``mm`` or ``um`` only) and positive ``dpi``.
      2. Render clean canvas using ``realized_instances`` when provided (never stretched).
      3. Pre-mask clean pixels outside ``retained_geometry`` (and inside all holes)
         to ``neutral_bg`` *before* warping, blurring, or applying glare so removed
         text can never bleed into retained regions via interpolation or filter kernels.
      4. Warp both pre-masked image and binary mask (``INTER_NEAREST``) by ``h_fwd``.
      5. Apply optical stress after warping and re-apply the warped binary mask so
         excluded regions remain strictly exact ``neutral_bg``.
    """
    if snapshot.geometry.unit not in ("mm", "um"):
        raise VisualTestError(
            "Physical DPI rendering requires unit 'mm' or 'um'; "
            "uncalibrated coordinates cannot be converted to physical pixels."
        )
    if dpi <= 0:
        raise VisualTestError(f"dpi must be positive, got {dpi}")

    rng = np.random.default_rng(seed)
    spec = _compute_scale_spec(snapshot, dpi)
    effective_snapshot = (
        snapshot.model_copy(update={"instances": list(realized_instances)})
        if realized_instances is not None
        else snapshot
    )
    clean_img, rendered_records, _ = _render_clean_canvas(effective_snapshot, spec)
    clean_arr = np.asarray(clean_img, dtype=np.uint8)
    clean_mask = _rasterize_retained_mask(retained_geometry, spec)

    # Pre-mask BEFORE any warp/blur/glare so removed pixels are destroyed immediately
    clean_bg = np.full_like(clean_arr, neutral_bg, dtype=np.uint8)
    premasked_arr = np.where(clean_mask[..., None] > 0, clean_arr, clean_bg)

    h_fwd = np.eye(3, dtype=np.float64)
    out_w, out_h = spec.clean_width_px, spec.clean_height_px
    warped_arr = premasked_arr
    warped_mask = clean_mask

    if condition == "rotation":
        angle_deg = float(rng.choice([-1, 1]) * rng.uniform(6.0, 18.0))
        h_fwd, out_w, out_h = _build_rotation_homography(
            spec.clean_width_px, spec.clean_height_px, angle_deg
        )
        warped_arr = cv2.warpPerspective(
            premasked_arr,
            h_fwd,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=neutral_bg,
        )
        warped_mask = cv2.warpPerspective(
            clean_mask,
            h_fwd,
            (out_w, out_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    elif condition == "perspective":
        h_fwd, out_w, out_h, _ = _build_perspective_homography(
            spec.clean_width_px, spec.clean_height_px, rng
        )
        warped_arr = cv2.warpPerspective(
            premasked_arr,
            h_fwd,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=neutral_bg,
        )
        warped_mask = cv2.warpPerspective(
            clean_mask,
            h_fwd,
            (out_w, out_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    elif condition == "combined":
        h_fwd, out_w, out_h, _, _ = _build_combined_homography(
            spec.clean_width_px, spec.clean_height_px, rng
        )
        warped_arr = cv2.warpPerspective(
            premasked_arr,
            h_fwd,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=neutral_bg,
        )
        warped_mask = cv2.warpPerspective(
            clean_mask,
            h_fwd,
            (out_w, out_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    elif condition not in ("clean", "glare", "blur", "partial_occlusion"):
        raise ValueError(f"Unsupported synthetic condition: {condition!r}")

    out_bg = np.full((out_h, out_w, 3), neutral_bg, dtype=np.uint8)
    warped_arr = np.where(warped_mask[..., None] > 0, warped_arr, out_bg)

    if condition == "glare":
        stressed_arr, _, _ = _apply_glare(warped_arr, rng)
    elif condition == "blur":
        stressed_arr, _, _ = _apply_blur(warped_arr, rng, dpi=dpi)
    elif condition == "combined":
        glared, _, _ = _apply_glare(warped_arr, rng)
        stressed_arr, _, _ = _apply_blur(glared, rng, dpi=dpi, sigma_low=1.0, sigma_high=2.0)
    elif condition == "partial_occlusion":
        pre_polys = [_apply_homography(h_fwd, rec.clean_poly) for rec in rendered_records]
        stressed_arr, _, _ = _apply_partial_occlusion(warped_arr, pre_polys, rng)
    else:
        stressed_arr = warped_arr

    # Re-apply binary mask strictly at the end so zero glare/blur/shadow leaks out
    final_arr = np.where(warped_mask[..., None] > 0, stressed_arr, out_bg)
    h_inv = _normalize_homography(np.linalg.inv(h_fwd))
    png_bytes = _encode_image_bytes(final_arr, mime_type="image/png")
    return png_bytes, _mat_to_transform(h_fwd), _mat_to_transform(h_inv), (out_w, out_h)


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render neutral-named synthetic blister strip PNGs and separate GT manifests."
    )
    parser.add_argument(
        "--designs",
        nargs="+",
        default=["CG", "CH", "DG", "CGJ", "BEG"],
        help="Canonical 2x5 packet design codes to render.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["clean", "glare", "blur", "rotation", "perspective", "combined"],
        choices=[
            "clean",
            "glare",
            "blur",
            "rotation",
            "perspective",
            "combined",
            "partial_occlusion",
        ],
        help="Stress/render variants to generate per design.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("tmp/synthetic_samples"),
        help="Output directory for neutral-named PNGs (manifests saved under <out>/manifests/).",
    )
    parser.add_argument(
        "--dpi", type=int, default=300, help="Rendering DPI (px = mm * dpi / 25.4)."
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_cli_parser().parse_args(argv)
    out_dir: Path = args.out
    manifest_dir = out_dir / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    idx = 0
    for design_code in args.designs:
        snapshot = build_canonical_2x5_design(design_code)
        for variant in args.variants:
            idx += 1
            sample_name = f"sample_{idx:03d}"
            result = render_synthetic_strip(
                snapshot,
                condition=variant,
                seed=args.seed,
                dpi=args.dpi,
                mime_type="image/png",
            )
            (out_dir / f"{sample_name}.png").write_bytes(result.image_bytes)
            (manifest_dir / f"{sample_name}.json").write_text(
                result.manifest.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )
    print(f"Wrote {idx} neutral samples to {out_dir} and manifests to {manifest_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
