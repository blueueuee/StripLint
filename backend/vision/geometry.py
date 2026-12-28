"""Deterministic planar rectification and view-coordinate mapping for StripLint.

Named coordinate frame chain (origin top-left, +x right, +y down):
    original -> oriented -> rectified_foil -> model_view -> optional_calibrated_physical

All projective transforms are represented using frozen shared ``Transform2D``
3x3 row-major homographies. Normalized model boxes (``Box2D`` in ``[0, 1000]``)
are validated strictly and mapped without silent clipping or double-applied
homographies.
"""

from __future__ import annotations

import io
import math
from collections.abc import Mapping, Sequence
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.ops import unary_union

from backend.vision.errors import CoordinateMappingError, RectificationError
from backend.vision.types import ImageMimeType, RectificationResult, ViewTransformSpec
from shared.schemas.enums import ObservationState, ReviewState
from shared.schemas.geometry import (
    Box2D,
    CellGeometry,
    GridShape,
    Point2D,
    Polygon2D,
    SeamPolyline,
    StripGeometry,
    Transform2D,
)
from shared.schemas.models import Instance, SourceRevision

_MIN_PROJECTIVE_W = 1e-12
_MIN_CORNER_SEPARATION_PX = 1e-3
_MIN_QUAD_AREA_PX2 = 1.0
_MIN_SIN_INTERIOR_ANGLE = 1e-3
_MAX_RECTIFIED_SIDE_PX = 6000
_MAX_RECTIFIED_PIXELS = 24_000_000


def _to_matrix(transform: Transform2D) -> np.ndarray:
    mat = np.asarray(transform.matrix, dtype=np.float64).reshape((3, 3))
    if not np.all(np.isfinite(mat)):
        raise CoordinateMappingError("Transform matrix contains non-finite entries")
    return mat


def _from_matrix(mat: np.ndarray) -> Transform2D:
    flat = [float(v) for v in mat.reshape(9)]
    if not all(math.isfinite(v) for v in flat):
        raise CoordinateMappingError("Computed transform matrix contains non-finite entries")
    return Transform2D(matrix=flat)


def _validate_finite_point(point: tuple[float, float], label: str = "point") -> tuple[float, float]:
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        raise CoordinateMappingError(f"{label} must be a 2-element (x, y) pair")
    x, y = point[0], point[1]
    if isinstance(x, bool) or isinstance(y, bool):
        raise CoordinateMappingError(f"{label} coordinates must be numeric, not bool")
    try:
        xf = float(x)
        yf = float(y)
    except (TypeError, ValueError) as exc:
        raise CoordinateMappingError(f"{label} coordinates must be numeric") from exc
    if not (math.isfinite(xf) and math.isfinite(yf)):
        raise CoordinateMappingError(f"{label} coordinates must be finite")
    return xf, yf


def compose_transforms(t_second: Transform2D, t_first: Transform2D) -> Transform2D:
    """Compose two homographies as ``t_second @ t_first`` (applies ``t_first`` then ``t_second``)."""
    m_second = _to_matrix(t_second)
    m_first = _to_matrix(t_first)
    return _from_matrix(m_second @ m_first)


def invert_transform(
    transform: Transform2D,
    *,
    min_abs_det: float = 1e-10,
    max_cond: float = 1e8,
) -> Transform2D:
    """Invert a 3x3 planar homography, rejecting singular or ill-conditioned matrices."""
    if not (math.isfinite(min_abs_det) and min_abs_det > 0.0):
        raise CoordinateMappingError("min_abs_det must be finite and positive")
    if not (math.isfinite(max_cond) and max_cond >= 1.0):
        raise CoordinateMappingError("max_cond must be finite and >= 1.0")

    mat = _to_matrix(transform)
    det = float(np.linalg.det(mat))
    if not math.isfinite(det) or abs(det) < min_abs_det:
        raise CoordinateMappingError(
            f"Homography is singular or near-singular (|det|={abs(det):.3e} < {min_abs_det:.3e})"
        )

    cond = float(np.linalg.cond(mat))
    if not math.isfinite(cond) or cond > max_cond:
        raise CoordinateMappingError(
            f"Homography is ill-conditioned (cond={cond:.3e} > {max_cond:.3e})"
        )

    try:
        inv = np.linalg.inv(mat)
    except np.linalg.LinAlgError as exc:
        raise CoordinateMappingError("Homography matrix inversion failed") from exc

    if not np.all(np.isfinite(inv)):
        raise CoordinateMappingError("Inverted homography contains non-finite entries")

    residual = float(np.max(np.abs(mat @ inv - np.eye(3, dtype=np.float64))))
    if not math.isfinite(residual) or residual > 1e-4:
        raise CoordinateMappingError(
            f"Inverted homography failed numerical identity check (residual={residual:.3e})"
        )

    return _from_matrix(inv)


def apply_homography(transform: Transform2D, point: tuple[float, float]) -> tuple[float, float]:
    """Project a 2D point ``(x, y)`` through a 3x3 homography ``transform``."""
    x, y = _validate_finite_point(point, "homography input point")
    m = transform.matrix
    x_h = m[0] * x + m[1] * y + m[2]
    y_h = m[3] * x + m[4] * y + m[5]
    w = m[6] * x + m[7] * y + m[8]

    if not math.isfinite(w) or abs(w) < _MIN_PROJECTIVE_W:
        raise CoordinateMappingError(
            "Homography projection hit projective horizon (w near zero or non-finite)"
        )

    out_x = x_h / w
    out_y = y_h / w
    if not (math.isfinite(out_x) and math.isfinite(out_y)):
        raise CoordinateMappingError("Homography produced non-finite coordinates")

    return float(out_x), float(out_y)


def verify_transform_round_trip(
    forward: Transform2D,
    inverse: Transform2D,
    sample_points: Sequence[tuple[float, float]],
    tol_px: float = 1e-3,
) -> float:
    """Verify ``inverse(forward(p)) == p`` within ``tol_px`` and return max Euclidean error."""
    if not sample_points:
        raise CoordinateMappingError("sample_points must contain at least one point")
    if not (math.isfinite(tol_px) and tol_px >= 0.0):
        raise CoordinateMappingError("tol_px must be finite and non-negative")

    max_err = 0.0
    for pt in sample_points:
        x, y = _validate_finite_point(pt, "round-trip sample point")
        fx, fy = apply_homography(forward, (x, y))
        rx, ry = apply_homography(inverse, (fx, fy))
        err = math.hypot(rx - x, ry - y)
        if not math.isfinite(err):
            raise CoordinateMappingError("Round-trip error is non-finite")
        max_err = max(max_err, err)

    if max_err > tol_px:
        raise CoordinateMappingError(
            f"Transform round-trip error {max_err:.6g} px exceeds tolerance {tol_px:.6g} px"
        )
    return float(max_err)


def _validate_quad_corners(
    corners: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    if len(corners) != 4:
        raise RectificationError(
            f"Expected exactly 4 corner points (TL, TR, BR, BL), got {len(corners)}"
        )

    pts: list[tuple[float, float]] = []
    for idx, raw_pt in enumerate(corners):
        try:
            pts.append(_validate_finite_point(raw_pt, f"corner[{idx}]"))
        except CoordinateMappingError as exc:
            raise RectificationError(str(exc)) from exc

    # Verify all vertices are pairwise distinct.
    for i in range(4):
        for j in range(i + 1, 4):
            dist = math.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1])
            if dist < _MIN_CORNER_SEPARATION_PX:
                raise RectificationError(
                    f"Corner points {i} and {j} are coincident or too close ({dist:.6g} px)"
                )

    # In top-left origin (+x right, +y down), clockwise TL -> TR -> BR -> BL -> TL
    # yields strictly positive 2D cross products at every vertex.
    crosses: list[float] = []
    for i in range(4):
        p_prev = pts[i]
        p_curr = pts[(i + 1) % 4]
        p_next = pts[(i + 2) % 4]
        e1x, e1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        e2x, e2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        len1 = math.hypot(e1x, e1y)
        len2 = math.hypot(e2x, e2y)
        cross = e1x * e2y - e1y * e2x
        if abs(cross) <= _MIN_SIN_INTERIOR_ANGLE * len1 * len2:
            raise RectificationError("Corner points are collinear or near-collinear")
        crosses.append(cross)

    if all(c < 0.0 for c in crosses):
        raise RectificationError(
            "Corner winding is reversed/mirrored; expected clockwise TL, TR, BR, BL order"
        )
    if not all(c > 0.0 for c in crosses):
        raise RectificationError(
            "Corners do not form a strictly convex quadrilateral in TL, TR, BR, BL order"
        )

    poly = ShapelyPolygon(pts)
    if not poly.is_valid or not poly.is_simple or poly.area < _MIN_QUAD_AREA_PX2:
        raise RectificationError(
            f"Corner quadrilateral is invalid, self-intersecting, or degenerate (area={poly.area:.4g})"
        )

    return pts


def rectify_four_point(
    image_bytes: bytes,
    corners: Sequence[tuple[float, float]],
    *,
    mime_type: ImageMimeType = "image/png",
    output_size: tuple[int, int] | None = None,
    known_physical_size_mm: tuple[float, float] | None = None,
    check_landmarks: Sequence[tuple[tuple[float, float], tuple[float, float]]] | None = None,
    asymmetric_marker_expected: str | None = None,
    asymmetric_marker_observed: str | None = None,
    max_residual_px: float = 5.0,
) -> RectificationResult:
    """Rectify an oriented foil face image via a 4-point planar homography.

    Calibration honesty:
    - Four corners alone NEVER establish physical scale (``scale_calibrated=False``,
      ``unit="px"``, ``scale_evidence="uncalibrated_rectified_pixels"``).
    - ``scale_calibrated=True`` and ``unit="mm"`` are set ONLY when
      ``known_physical_size_mm`` is provided AND non-empty ``check_landmarks``
      pass ``residual <= max_residual_px`` AND ``mirror_verified=True``.
    - If ``check_landmarks`` are missing/fail or mirror orientation is unverified,
      ``scale_calibrated`` is forced to ``False`` with an explicit issue.

    Mirror orientation:
    - ``mirror_verified=True`` and ``mirror_ambiguous=False`` require BOTH
      ``asymmetric_marker_expected`` and ``asymmetric_marker_observed`` to match.
    - A mismatch raises ``RectificationError("mirror_orientation_mismatch")``.
    """
    if mime_type not in ("image/png", "image/jpeg"):
        raise RectificationError(f"Unsupported output mime_type: {mime_type!r}")
    if not (math.isfinite(max_residual_px) and max_residual_px > 0.0):
        raise RectificationError("max_residual_px must be finite and strictly positive")

    pts = _validate_quad_corners(corners)

    phys_w_mm: float | None = None
    phys_h_mm: float | None = None
    if known_physical_size_mm is not None:
        if len(known_physical_size_mm) != 2:
            raise RectificationError("known_physical_size_mm must be a (width_mm, height_mm) pair")
        pw, ph = known_physical_size_mm
        if isinstance(pw, bool) or isinstance(ph, bool):
            raise RectificationError("known_physical_size_mm entries must be positive numbers")
        try:
            phys_w_mm = float(pw)
            phys_h_mm = float(ph)
        except (TypeError, ValueError) as exc:
            raise RectificationError("known_physical_size_mm entries must be numeric") from exc
        if not (
            math.isfinite(phys_w_mm)
            and math.isfinite(phys_h_mm)
            and phys_w_mm > 0.0
            and phys_h_mm > 0.0
        ):
            raise RectificationError("known_physical_size_mm must be strictly positive and finite")

    # Mirror orientation check before warping.
    exp_marker = asymmetric_marker_expected.strip() if asymmetric_marker_expected else None
    obs_marker = asymmetric_marker_observed.strip() if asymmetric_marker_observed else None
    issues: list[str] = []
    if exp_marker and obs_marker:
        if exp_marker != obs_marker:
            raise RectificationError("mirror_orientation_mismatch")
        mirror_verified = True
        mirror_ambiguous = False
    else:
        mirror_verified = False
        mirror_ambiguous = True
        issues.append(
            "Mirror orientation is ambiguous: asymmetric reference marker was not confirmed"
        )

    # Determine output dimensions preserving aspect ratio when omitted.
    if output_size is not None:
        if not isinstance(output_size, (tuple, list)) or len(output_size) != 2:
            raise RectificationError("output_size must be a (width, height) pair")
        ow, oh = output_size
        for dim_name, dim_val in (("width", ow), ("height", oh)):
            if isinstance(dim_val, bool) or not isinstance(dim_val, (int, float)):
                raise RectificationError(
                    f"output_size {dim_name} must be a finite positive integer"
                )
            if not math.isfinite(dim_val):
                raise RectificationError(f"output_size {dim_name} must be finite, got {dim_val!r}")
            if isinstance(dim_val, float) and not dim_val.is_integer():
                raise RectificationError(
                    f"output_size {dim_name} must be an integer, got {dim_val!r}"
                )
            if dim_val < 2:
                raise RectificationError(f"output_size {dim_name} must be >= 2, got {dim_val!r}")
        out_w, out_h = int(ow), int(oh)
    else:
        top_w = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
        bot_w = math.hypot(pts[2][0] - pts[3][0], pts[2][1] - pts[3][1])
        left_h = math.hypot(pts[3][0] - pts[0][0], pts[3][1] - pts[0][1])
        right_h = math.hypot(pts[2][0] - pts[1][0], pts[2][1] - pts[1][1])
        est_w = max(top_w, bot_w)
        est_h = max(left_h, right_h)
        out_w = max(2, round(est_w))
        if phys_w_mm is not None and phys_h_mm is not None:
            out_h = max(2, round(out_w * (phys_h_mm / phys_w_mm)))
        else:
            out_h = max(2, round(est_h))

    if out_w > _MAX_RECTIFIED_SIDE_PX or out_h > _MAX_RECTIFIED_SIDE_PX:
        raise RectificationError(
            f"Rectified output_size ({out_w}x{out_h}) exceeds maximum side length "
            f"({_MAX_RECTIFIED_SIDE_PX} px)"
        )
    if out_w * out_h > _MAX_RECTIFIED_PIXELS:
        raise RectificationError(
            f"Rectified output_size ({out_w}x{out_h} = {out_w * out_h} px) exceeds "
            f"maximum pixel budget ({_MAX_RECTIFIED_PIXELS} px)"
        )

    src = np.asarray(pts, dtype=np.float64)
    dst = np.asarray(
        [
            [0.0, 0.0],
            [float(out_w), 0.0],
            [float(out_w), float(out_h)],
            [0.0, float(out_h)],
        ],
        dtype=np.float64,
    )

    h_mat, _ = cv2.findHomography(src, dst, method=0)
    if h_mat is None or h_mat.shape != (3, 3) or not np.all(np.isfinite(h_mat)):
        raise RectificationError("Failed to solve a valid planar homography from the 4 corners")

    try:
        forward_transform = _from_matrix(h_mat)
        inverse_transform = invert_transform(forward_transform)
        verify_transform_round_trip(forward_transform, inverse_transform, pts, tol_px=1e-3)
    except CoordinateMappingError as exc:
        raise RectificationError(f"Homography invertibility check failed: {exc}") from exc

    # Independent landmark reprojection residuals (if provided).
    landmark_residuals: list[float] = []
    computed_max_residual: float | None = None
    landmarks_passed = True
    if check_landmarks:
        for idx, pair in enumerate(check_landmarks):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise RectificationError(
                    f"Landmark entry {idx} must be a (src_xy, expected_rectified_xy) pair"
                )
            try:
                src_pt = _validate_finite_point(pair[0], f"landmark[{idx}].src")
                exp_pt = _validate_finite_point(pair[1], f"landmark[{idx}].expected")
                pred_x, pred_y = apply_homography(forward_transform, src_pt)
            except CoordinateMappingError as exc:
                raise RectificationError(str(exc)) from exc
            residual = math.hypot(pred_x - exp_pt[0], pred_y - exp_pt[1])
            if not math.isfinite(residual):
                raise RectificationError(f"Landmark {idx} produced a non-finite residual")
            landmark_residuals.append(float(residual))

        computed_max_residual = max(landmark_residuals)
        if computed_max_residual > max_residual_px:
            landmarks_passed = False
            issues.append(
                f"Landmark reprojection residual {computed_max_residual:.3f} px exceeds "
                f"max_residual_px={max_residual_px:.3f} px (possible nonplanarity or corner error)"
            )
    else:
        issues.append("Planarity not independently verified: no check_landmarks were supplied")

    # Honest physical scale calibration gating: requires known physical size,
    # non-empty passing check_landmarks, AND verified mirror orientation.
    has_passing_landmarks = bool(check_landmarks) and landmarks_passed
    if (
        phys_w_mm is not None
        and phys_h_mm is not None
        and has_passing_landmarks
        and mirror_verified
    ):
        scale_calibrated = True
        unit: str = "mm"
        scale_evidence = "known_physical_size_verified_landmarks_and_mirror"
    else:
        scale_calibrated = False
        unit = "px"
        scale_evidence = "uncalibrated_rectified_pixels"
        if phys_w_mm is None or phys_h_mm is None:
            issues.append(
                "Physical scale is uncalibrated: 4 corners alone yield pixel coordinates only"
            )
        else:
            withheld_reasons: list[str] = []
            if not check_landmarks:
                withheld_reasons.append("missing check_landmarks")
            elif not landmarks_passed:
                withheld_reasons.append("landmark residual exceeded max_residual_px")
            if not mirror_verified:
                withheld_reasons.append("unverified mirror orientation")
            issues.append(
                "Physical scale calibration withheld ("
                + ", ".join(withheld_reasons)
                + "); retaining uncalibrated pixel coordinates"
            )

    # Decode source pixels, warp via float64 homography, and encode cleanly without metadata.
    if not isinstance(image_bytes, (bytes, bytearray)) or len(image_bytes) == 0:
        raise RectificationError("Source image bytes must be non-empty")
    try:
        with Image.open(io.BytesIO(bytes(image_bytes))) as src_img:
            src_img.load()
            rgb_arr = np.asarray(src_img.convert("RGB"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError, EOFError) as exc:
        raise RectificationError("Unable to decode image bytes for rectification") from exc

    warped = cv2.warpPerspective(
        rgb_arr,
        h_mat,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    out_img = Image.fromarray(warped, mode="RGB")
    out_buf = io.BytesIO()
    if mime_type == "image/jpeg":
        out_img.save(out_buf, format="JPEG", quality=95)
    else:
        out_img.save(out_buf, format="PNG")

    return RectificationResult(
        rectified_image_bytes=out_buf.getvalue(),
        mime_type=mime_type,
        width=out_w,
        height=out_h,
        forward_transform=forward_transform,
        inverse_transform=inverse_transform,
        unit="mm" if unit == "mm" else "px",
        scale_calibrated=scale_calibrated,
        scale_evidence=scale_evidence,
        physical_width_mm=phys_w_mm if scale_calibrated else None,
        physical_height_mm=phys_h_mm if scale_calibrated else None,
        landmark_residuals_px=landmark_residuals,
        max_residual_px=computed_max_residual,
        mirror_verified=mirror_verified,
        mirror_ambiguous=mirror_ambiguous,
        issues=issues,
    )


def map_box2d_to_rectified_polygon(
    raw_box: Sequence[float] | Box2D,
    view_spec: ViewTransformSpec,
) -> tuple[Box2D, Polygon2D]:
    """Map a normalized Gemini ``box_2d`` ``[y0, x0, y1, x1]`` into rectified foil space.

    Steps:
    1. Validate strict finite bounds in ``[0, 1000]`` via shared ``Box2D``.
    2. Scale ``x`` by ``view_width / 1000`` and ``y`` by ``view_height / 1000``.
    3. Undo padding ``(pad_left, pad_top)`` and reject out-of-content boxes
       beyond ``allow_out_of_bounds_tolerance_px`` (never silently clip).
    4. Undo scale ``(scale_x, scale_y)`` and crop offset ``(crop_x, crop_y)``.
    5. Apply ``view_to_rectified_homography`` to all 4 corners ONLY when
       ``view_spec.view_is_rectified`` is ``False`` (never double-apply).
    6. Validate finiteness, Shapely validity/simplicity, positive area, and
       rectified-frame bounds without silent clipping.
    """
    if isinstance(raw_box, Box2D):
        box_model = raw_box
    else:
        if isinstance(raw_box, (str, bytes)) or not isinstance(raw_box, Sequence):
            raise CoordinateMappingError("raw_box must be a 4-element sequence or Box2D")
        if len(raw_box) != 4:
            raise CoordinateMappingError(
                f"raw_box must contain exactly 4 coordinates [y0, x0, y1, x1], got {len(raw_box)}"
            )
        if any(isinstance(v, bool) for v in raw_box):
            raise CoordinateMappingError("raw_box coordinates must be numeric, not bool")
        try:
            box_model = Box2D(
                y0=float(raw_box[0]),
                x0=float(raw_box[1]),
                y1=float(raw_box[2]),
                x1=float(raw_box[3]),
            )
        except (ValidationError, TypeError, ValueError) as exc:
            raise CoordinateMappingError(f"Invalid normalized box_2d: {exc}") from exc

    content_w = float(view_spec.view_width) - view_spec.pad_left - view_spec.pad_right
    content_h = float(view_spec.view_height) - view_spec.pad_top - view_spec.pad_bottom
    if content_w <= 0.0 or content_h <= 0.0:
        raise CoordinateMappingError(
            "Invalid ViewTransformSpec: unpadded content width and height must be positive"
        )

    if not view_spec.view_is_rectified and view_spec.view_to_rectified_homography is None:
        raise CoordinateMappingError(
            "view_to_rectified_homography is required when view_is_rectified is False"
        )

    # 1. Scale normalized [0, 1000] box into model_view pixels.
    vx0, vy0, vx1, vy1 = box_model.to_pixel_bounds(
        float(view_spec.view_width),
        float(view_spec.view_height),
    )

    # 2. Undo padding and verify bounds within unpadded content region (no silent clipping).
    tol = view_spec.allow_out_of_bounds_tolerance_px
    ux0 = vx0 - view_spec.pad_left
    uy0 = vy0 - view_spec.pad_top
    ux1 = vx1 - view_spec.pad_left
    uy1 = vy1 - view_spec.pad_top

    if ux0 < -tol or uy0 < -tol or ux1 > content_w + tol or uy1 > content_h + tol:
        raise CoordinateMappingError(
            "Normalized box falls outside the unpadded model view content region"
        )

    # 3. Undo scale and crop offset.
    sx0 = ux0 / view_spec.scale_x + view_spec.crop_x
    sy0 = uy0 / view_spec.scale_y + view_spec.crop_y
    sx1 = ux1 / view_spec.scale_x + view_spec.crop_x
    sy1 = uy1 / view_spec.scale_y + view_spec.crop_y

    corners_pre = [(sx0, sy0), (sx1, sy0), (sx1, sy1), (sx0, sy1)]

    # 4. Transform all 4 corners via homography ONLY if the view is not already rectified.
    if view_spec.view_is_rectified:
        rect_corners = corners_pre
    else:
        assert view_spec.view_to_rectified_homography is not None
        rect_corners = [
            apply_homography(view_spec.view_to_rectified_homography, pt) for pt in corners_pre
        ]

    # 5. Validate finiteness and rectified-frame bounds (never silently clip).
    max_x = float(view_spec.rectified_width) + tol
    max_y = float(view_spec.rectified_height) + tol
    for rx, ry in rect_corners:
        if not (math.isfinite(rx) and math.isfinite(ry)):
            raise CoordinateMappingError("Mapped polygon contains non-finite coordinates")
        if rx < -tol or ry < -tol or rx > max_x or ry > max_y:
            raise CoordinateMappingError(
                "Mapped polygon extends outside the rectified foil frame bounds"
            )

    shapely_poly = ShapelyPolygon(rect_corners)
    if (
        not shapely_poly.is_valid
        or not shapely_poly.is_simple
        or not math.isfinite(shapely_poly.area)
        or shapely_poly.area <= 1e-9
    ):
        raise CoordinateMappingError(
            "Mapped polygon is invalid, self-intersecting, or has non-positive area"
        )

    polygon = Polygon2D(points=[Point2D(x=rx, y=ry) for rx, ry in rect_corners])
    return box_model, polygon


def polygon_iou(poly_a: Polygon2D, poly_b: Polygon2D) -> float:
    """Compute exact Shapely Intersection-over-Union in ``[0.0, 1.0]`` for two polygons."""
    sa = ShapelyPolygon([(p.x, p.y) for p in poly_a.points])
    sb = ShapelyPolygon([(p.x, p.y) for p in poly_b.points])

    if not sa.is_valid or not sa.is_simple or not sb.is_valid or not sb.is_simple:
        raise CoordinateMappingError("polygon_iou requires valid, simple polygons")

    if sa.area <= 0.0 or sb.area <= 0.0:
        return 0.0

    inter_area = float(sa.intersection(sb).area)
    if inter_area <= 0.0:
        return 0.0

    union_area = float(sa.union(sb).area)
    if union_area <= 0.0 or not math.isfinite(union_area):
        return 0.0

    return float(max(0.0, min(1.0, inter_area / union_area)))


def _validate_polygon_in_revision_bounds(
    polygon: Polygon2D,
    revision: SourceRevision,
    *,
    label: str,
    tol: float = 1e-3,
) -> ShapelyPolygon:
    """Validate finiteness, Shapely validity/simplicity, positive area, and revision bounds."""
    coords = [(float(p.x), float(p.y)) for p in polygon.points]
    for x, y in coords:
        if not (math.isfinite(x) and math.isfinite(y)):
            raise CoordinateMappingError(f"{label} contains non-finite coordinates")
        if x < -tol or y < -tol or x > revision.width + tol or y > revision.height + tol:
            raise CoordinateMappingError(
                f"{label} coordinate ({x:.4g}, {y:.4g}) lies outside revision bounds "
                f"[0, {revision.width:.4g}] x [0, {revision.height:.4g}] ({revision.unit})"
            )

    sp = ShapelyPolygon(coords)
    if not sp.is_valid or not sp.is_simple or not math.isfinite(sp.area) or sp.area <= 1e-9:
        raise CoordinateMappingError(
            f"{label} must be a valid, simple polygon with strictly positive area"
        )
    return sp


def build_reviewer_strip_geometry(
    revision: SourceRevision,
    cells: Sequence[CellGeometry],
    *,
    geometry_id: str,
    neighbor_pairs: Sequence[tuple[str, str]] | None = None,
    seam_polylines: Sequence[SeamPolyline] | None = None,
    oriented_outline: Polygon2D | None = None,
    grid_shape: GridShape | None = None,
    path_policy: str = "unrestricted_shared_edge",
    default_loss_band: float = 0.0,
    pre_existing_edges: Sequence[str] | None = None,
    bounds_tolerance: float = 1e-3,
) -> StripGeometry:
    """Build a frozen ``StripGeometry`` from reviewer-supplied pocket/cell polygons.

    Supports arbitrary regular (e.g. 15-pocket, 25-pocket) and irregular
    (e.g. 2-1-2 quincunx) layouts with zero hardcoded grid dimensions. Enforces
    ``unit == revision.unit`` so uncalibrated ``px``/``normalized`` photo audits
    are never silently promoted to physical ``mm`` units.
    """
    if not isinstance(geometry_id, str) or not geometry_id.strip():
        raise CoordinateMappingError("geometry_id must be a non-empty string")
    if not cells:
        raise CoordinateMappingError("cells must contain at least one CellGeometry")
    if not (math.isfinite(default_loss_band) and default_loss_band >= 0.0):
        raise CoordinateMappingError("default_loss_band must be finite and >= 0.0")
    if not (math.isfinite(bounds_tolerance) and bounds_tolerance >= 0.0):
        raise CoordinateMappingError("bounds_tolerance must be finite and >= 0.0")

    seen_ids: set[str] = set()
    cell_polys: list[ShapelyPolygon] = []
    for cell in cells:
        if cell.cell_id in seen_ids:
            raise CoordinateMappingError(f"Duplicate cell_id in reviewer cells: {cell.cell_id!r}")
        seen_ids.add(cell.cell_id)
        sp = _validate_polygon_in_revision_bounds(
            cell.polygon,
            revision,
            label=f"cell {cell.cell_id!r} polygon",
            tol=bounds_tolerance,
        )
        if cell.pocket_keep_out is not None:
            _validate_polygon_in_revision_bounds(
                cell.pocket_keep_out,
                revision,
                label=f"cell {cell.cell_id!r} pocket_keep_out",
                tol=bounds_tolerance,
            )
        cell_polys.append(sp)

    if oriented_outline is not None:
        _validate_polygon_in_revision_bounds(
            oriented_outline,
            revision,
            label="oriented_outline",
            tol=bounds_tolerance,
        )
        resolved_outline = oriented_outline
    else:
        merged = unary_union(cell_polys)
        outline_geom = merged if merged.geom_type == "Polygon" else merged.convex_hull
        if outline_geom.geom_type != "Polygon" or not outline_geom.is_valid:
            raise CoordinateMappingError("Could not derive a valid oriented_outline from cells")
        ring = list(outline_geom.exterior.coords)[:-1]
        resolved_outline = Polygon2D(points=[Point2D(x=float(x), y=float(y)) for x, y in ring])

    try:
        return StripGeometry(
            geometry_id=geometry_id.strip(),
            unit=revision.unit,
            oriented_outline=resolved_outline,
            grid_shape=grid_shape,
            cells=list(cells),
            neighbor_pairs=list(neighbor_pairs) if neighbor_pairs is not None else [],
            seam_polylines=list(seam_polylines) if seam_polylines is not None else [],
            path_policy=path_policy,
            default_loss_band=default_loss_band,
            pre_existing_edges=list(pre_existing_edges) if pre_existing_edges is not None else [],
        )
    except (ValidationError, ValueError) as exc:
        raise CoordinateMappingError(f"Invalid reviewer StripGeometry: {exc}") from exc


_ALLOWED_REVIEWER_EDIT_KEYS: frozenset[str] = frozenset(
    {
        "polygon",
        "raw_box_2d",
        "raw",
        "approved_value_ref",
        "semantic_group",
        "review_state",
        "layer",
        "observation_state",
        "permission",
        "issue",
        "reason",
        "cell_hint",
    }
)


def apply_reviewer_instance_edits(
    revision: SourceRevision,
    instances: Sequence[Instance],
    edits: Mapping[str, Mapping[str, Any]],
    *,
    reviewer: str,
    notes: str | None = None,
    bounds_tolerance: float = 1e-3,
) -> tuple[SourceRevision, list[Instance]]:
    """Apply reviewer corrections to instances and derive an immutable child ``SourceRevision``.

    Validates edited polygons within ``revision`` bounds (never silently
    clipping), clears stale ``raw_box_2d`` when a polygon is moved without an
    explicit replacement box, and strictly preserves ``original_raw``.
    """
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise CoordinateMappingError("reviewer must be a non-empty string")
    if not edits:
        raise CoordinateMappingError("edits must contain at least one instance update")

    known_ids = {inst.instance_id for inst in instances}
    for target_id in edits:
        if target_id not in known_ids:
            raise CoordinateMappingError(f"Unknown instance_id in reviewer edits: {target_id!r}")

    updated: list[Instance] = []
    for inst in instances:
        patch = edits.get(inst.instance_id)
        if patch is None:
            updated.append(inst)
            continue

        disallowed = set(patch.keys()) - _ALLOWED_REVIEWER_EDIT_KEYS
        if disallowed:
            raise CoordinateMappingError(
                f"Disallowed edit fields for {inst.instance_id!r}: {sorted(disallowed)}"
            )

        updates: dict[str, Any] = dict(patch)
        # Strictly preserve original_raw across reviewer edits.
        updates["original_raw"] = inst.original_raw if inst.original_raw is not None else inst.raw

        if "polygon" in updates:
            poly_val = updates["polygon"]
            if not isinstance(poly_val, Polygon2D):
                raise CoordinateMappingError(
                    f"Edited polygon for {inst.instance_id!r} must be a Polygon2D"
                )
            _validate_polygon_in_revision_bounds(
                poly_val,
                revision,
                label=f"edited instance {inst.instance_id!r} polygon",
                tol=bounds_tolerance,
            )
            if "raw_box_2d" not in patch:
                updates["raw_box_2d"] = None

        if "raw" in patch and "review_state" not in patch:
            updates["review_state"] = ReviewState.EDITED

        target_obs = updates.get("observation_state", inst.observation_state)
        if "observation_state" in patch and target_obs in (
            ObservationState.UNREADABLE,
            ObservationState.ABSENT,
        ):
            if "raw" in patch and patch["raw"] is not None:
                raise ValueError(
                    f"Edited instance {inst.instance_id!r} cannot carry non-null raw text "
                    f"under observation_state={target_obs.value}"
                )
            if "raw" not in patch:
                updates["raw"] = None
        elif (
            "raw" in patch
            and isinstance(patch["raw"], str)
            and patch["raw"].strip()
            and "observation_state" not in patch
            and inst.observation_state in (ObservationState.UNREADABLE, ObservationState.ABSENT)
        ):
            updates["observation_state"] = ObservationState.VISIBLE

        try:
            updated.append(inst.model_copy(update=updates))
        except (ValidationError, ValueError) as exc:
            raise CoordinateMappingError(
                f"Invalid reviewer edit for {inst.instance_id!r}: {exc}"
            ) from exc

    derive_kwargs: dict[str, object] = {"reviewer": reviewer.strip()}
    if notes is not None:
        derive_kwargs["notes"] = notes
    child_revision = revision.derive(**derive_kwargs)
    return child_revision, updated
