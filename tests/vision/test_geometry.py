"""TDD tests for rectification and view coordinate mapping (backend.vision.geometry)."""

from __future__ import annotations

import io
import math

import cv2
import numpy as np
import pytest
from PIL import Image

from backend.vision.errors import CoordinateMappingError, RectificationError
from backend.vision.geometry import (
    apply_homography,
    apply_reviewer_instance_edits,
    build_reviewer_strip_geometry,
    compose_transforms,
    invert_transform,
    map_box2d_to_rectified_polygon,
    polygon_iou,
    rectify_four_point,
    verify_transform_round_trip,
)
from backend.vision.types import ViewTransformSpec
from shared.schemas.enums import (
    EvidenceLevel,
    FieldType,
    LayerType,
    ObservationState,
    PlacementPermission,
    ReviewState,
)
from shared.schemas.geometry import Box2D, CellGeometry, Point2D, Polygon2D, Transform2D
from shared.schemas.models import Instance, SourceRevision


def _make_png_bytes(width: int = 400, height: int = 200) -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :, 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    arr[:, :, 1] = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    arr[:, :, 2] = 128
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _polygon_bounds(poly: Polygon2D) -> tuple[float, float, float, float]:
    xs = [p.x for p in poly.points]
    ys = [p.y for p in poly.points]
    return min(xs), min(ys), max(xs), max(ys)


class TestHomographyPrimitives:
    def test_compose_and_invert_and_round_trip(self) -> None:
        # Translation by (+25, -10) then scale by (2, 0.5)
        t_translate = Transform2D(matrix=[1.0, 0.0, 25.0, 0.0, 1.0, -10.0, 0.0, 0.0, 1.0])
        t_scale = Transform2D(matrix=[2.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0])
        composed = compose_transforms(t_scale, t_translate)

        # Applying t_translate then t_scale to (10, 40) -> (35, 30) -> (70, 15)
        px, py = apply_homography(composed, (10.0, 40.0))
        assert math.isclose(px, 70.0, abs_tol=1e-9)
        assert math.isclose(py, 15.0, abs_tol=1e-9)

        inv = invert_transform(composed)
        max_err = verify_transform_round_trip(
            composed,
            inv,
            [(0.0, 0.0), (10.0, 40.0), (500.0, 250.0), (1999.0, 999.0)],
            tol_px=1e-6,
        )
        assert max_err < 1e-9

    def test_invert_rejects_singular_and_ill_conditioned_matrices(self) -> None:
        singular = Transform2D(matrix=[1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 0.0, 0.0, 1.0])
        with pytest.raises(CoordinateMappingError):
            invert_transform(singular)

        ill_cond = Transform2D(matrix=[1.0, 0.0, 0.0, 0.0, 1e-12, 0.0, 0.0, 0.0, 1.0])
        with pytest.raises(CoordinateMappingError):
            invert_transform(ill_cond)

    def test_apply_homography_rejects_zero_w_and_non_finite_point(self) -> None:
        # w = x - 10; at x = 10, w = 0
        projective = Transform2D(matrix=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -10.0])
        with pytest.raises(CoordinateMappingError):
            apply_homography(projective, (10.0, 5.0))

        with pytest.raises(CoordinateMappingError):
            apply_homography(Transform2D.identity(), (float("nan"), 1.0))

        with pytest.raises(CoordinateMappingError):
            apply_homography(Transform2D.identity(), (1.0, float("inf")))

    def test_verify_round_trip_raises_when_inverse_is_wrong(self) -> None:
        fwd = Transform2D(matrix=[1.0, 0.0, 10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
        wrong_inv = Transform2D.identity()
        with pytest.raises(CoordinateMappingError):
            verify_transform_round_trip(fwd, wrong_inv, [(5.0, 5.0)], tol_px=1e-3)


class TestMapBox2DToRectifiedPolygon:
    def test_exact_technical_report_p6_example(self) -> None:
        """Report p. 6: 2000x1000 unpadded view, [200, 680, 260, 920] -> (1360,200)-(1840,260)."""
        spec = ViewTransformSpec(
            view_id="foil-1",
            view_width=2000,
            view_height=1000,
            rectified_width=2000,
            rectified_height=1000,
            view_is_rectified=True,
        )
        box, poly = map_box2d_to_rectified_polygon([200, 680, 260, 920], spec)

        assert box == Box2D(y0=200.0, x0=680.0, y1=260.0, x1=920.0)
        assert box.as_list() == [200.0, 680.0, 260.0, 920.0]
        assert len(poly.points) == 4
        assert poly.points[0] == Point2D(x=1360.0, y=200.0)
        assert poly.points[1] == Point2D(x=1840.0, y=200.0)
        assert poly.points[2] == Point2D(x=1840.0, y=260.0)
        assert poly.points[3] == Point2D(x=1360.0, y=260.0)

        # Accepting an already-validated Box2D instance produces identical result
        box2, poly2 = map_box2d_to_rectified_polygon(box, spec)
        assert box2 == box
        assert poly2 == poly

    def test_non_square_boundary_and_near_boundary_precision(self) -> None:
        spec = ViewTransformSpec(
            view_id="foil-nonsq",
            view_width=1500,
            view_height=600,
            rectified_width=1500,
            rectified_height=600,
            view_is_rectified=True,
            allow_out_of_bounds_tolerance_px=0.5,
        )
        _, poly = map_box2d_to_rectified_polygon([0.0, 0.0, 1000.0, 1000.0], spec)
        assert _polygon_bounds(poly) == (0.0, 0.0, 1500.0, 600.0)

        # Tiny near-boundary box
        _, tiny = map_box2d_to_rectified_polygon([999.0, 998.0, 1000.0, 1000.0], spec)
        x0, y0, x1, y1 = _polygon_bounds(tiny)
        assert math.isclose(x0, 1497.0, abs_tol=1e-9)
        assert math.isclose(y0, 599.4, abs_tol=1e-9)
        assert math.isclose(x1, 1500.0, abs_tol=1e-9)
        assert math.isclose(y1, 600.0, abs_tol=1e-9)

    def test_crop_offset_letterboxing_and_resizing_round_trip(self) -> None:
        # Original rectified foil: 1000x500
        # Take crop at (200, 100) of size 400x200, scale by (2.0, 1.5) -> 800x300,
        # pad left=100, right=100, top=50, bottom=50 -> model view 1000x400.
        spec = ViewTransformSpec(
            view_id="crop-padded",
            view_width=1000,
            view_height=400,
            rectified_width=1000,
            rectified_height=500,
            crop_x=200.0,
            crop_y=100.0,
            scale_x=2.0,
            scale_y=1.5,
            pad_left=100.0,
            pad_right=100.0,
            pad_top=50.0,
            pad_bottom=50.0,
            view_is_rectified=True,
        )
        # Rectified target box: x in [300, 500], y in [140, 240]
        # After crop (-200, -100): x in [100, 300], y in [40, 140]
        # After scale (2.0, 1.5): x in [200, 600], y in [60, 210]
        # After pad (+100, +50): vx in [300, 700], vy in [110, 260]
        # Normalized on 1000x400: x0=300, x1=700, y0=275, y1=650
        _, poly = map_box2d_to_rectified_polygon([275.0, 300.0, 650.0, 700.0], spec)
        x0, y0, x1, y1 = _polygon_bounds(poly)
        assert math.isclose(x0, 300.0, abs_tol=1e-9)
        assert math.isclose(y0, 140.0, abs_tol=1e-9)
        assert math.isclose(x1, 500.0, abs_tol=1e-9)
        assert math.isclose(y1, 240.0, abs_tol=1e-9)

    def test_rejects_box_in_letterbox_padding_without_silent_clipping(self) -> None:
        spec = ViewTransformSpec(
            view_id="letterboxed",
            view_width=1000,
            view_height=500,
            rectified_width=1000,
            rectified_height=500,
            pad_left=100.0,
            pad_right=100.0,
            pad_top=50.0,
            pad_bottom=50.0,
            view_is_rectified=True,
            allow_out_of_bounds_tolerance_px=1.0,
        )
        # vx0 = 50 < pad_left=100 -> ux0 = -50 < -1.0 -> must reject, not clip!
        with pytest.raises(CoordinateMappingError):
            map_box2d_to_rectified_polygon([200.0, 50.0, 400.0, 300.0], spec)

    def test_no_double_homography_when_view_is_rectified_true(self) -> None:
        non_identity = Transform2D(matrix=[1.0, 0.0, 50.0, 0.0, 1.0, 25.0, 0.0, 0.0, 1.0])
        spec_rectified = ViewTransformSpec(
            view_id="already-rectified",
            view_width=1000,
            view_height=500,
            rectified_width=1000,
            rectified_height=500,
            view_is_rectified=True,
            view_to_rectified_homography=non_identity,
        )
        _, poly = map_box2d_to_rectified_polygon([100.0, 200.0, 300.0, 400.0], spec_rectified)
        # Must NOT add (+50, +25) because view_is_rectified=True
        assert _polygon_bounds(poly) == (200.0, 50.0, 400.0, 150.0)

        spec_unrectified = spec_rectified.model_copy(update={"view_is_rectified": False})
        _, poly_mapped = map_box2d_to_rectified_polygon(
            [100.0, 200.0, 300.0, 400.0], spec_unrectified
        )
        # Applies homography exactly once when view_is_rectified=False
        assert _polygon_bounds(poly_mapped) == (250.0, 75.0, 450.0, 175.0)

    def test_unrectified_view_requires_homography_and_rejects_out_of_bounds_projection(
        self,
    ) -> None:
        spec_missing_h = ViewTransformSpec(
            view_id="unrect-no-h",
            view_width=1000,
            view_height=500,
            rectified_width=1000,
            rectified_height=500,
            view_is_rectified=False,
            view_to_rectified_homography=None,
        )
        with pytest.raises(CoordinateMappingError):
            map_box2d_to_rectified_polygon([100.0, 100.0, 200.0, 200.0], spec_missing_h)

        # Shift by +950 px pushes box outside rectified_width=1000 -> must reject, never clip
        shift_out = Transform2D(matrix=[1.0, 0.0, 950.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
        spec_oob = ViewTransformSpec(
            view_id="unrect-oob",
            view_width=1000,
            view_height=500,
            rectified_width=1000,
            rectified_height=500,
            view_is_rectified=False,
            view_to_rectified_homography=shift_out,
        )
        with pytest.raises(CoordinateMappingError):
            map_box2d_to_rectified_polygon([100.0, 100.0, 200.0, 200.0], spec_oob)

    def test_rotated_and_perspective_unrectified_view_maps_all_four_corners(self) -> None:
        # 90-degree clockwise rotation around center of 200x200 image:
        # (x, y) -> (200 - y, x)
        rot90 = Transform2D(matrix=[0.0, -1.0, 200.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        spec_rot = ViewTransformSpec(
            view_id="rot-90",
            view_width=200,
            view_height=200,
            rectified_width=200,
            rectified_height=200,
            view_is_rectified=False,
            view_to_rectified_homography=rot90,
        )
        # Box in unrectified view: x in [20, 60], y in [40, 80]
        _, poly_rot = map_box2d_to_rectified_polygon([200.0, 100.0, 400.0, 300.0], spec_rot)
        x0, y0, x1, y1 = _polygon_bounds(poly_rot)
        assert math.isclose(x0, 120.0, abs_tol=1e-9)
        assert math.isclose(x1, 160.0, abs_tol=1e-9)
        assert math.isclose(y0, 20.0, abs_tol=1e-9)
        assert math.isclose(y1, 60.0, abs_tol=1e-9)

        # Perspective homography maps axis-aligned box to a non-rectangular quad
        src = np.array([[40, 30], [360, 50], [380, 190], [20, 170]], dtype=np.float64)
        dst = np.array([[0, 0], [400, 0], [400, 200], [0, 200]], dtype=np.float64)
        h_mat, _ = cv2.findHomography(src, dst, method=0)
        h_tr = Transform2D(matrix=[float(v) for v in h_mat.reshape(9)])
        spec_persp = ViewTransformSpec(
            view_id="persp-view",
            view_width=400,
            view_height=200,
            rectified_width=400,
            rectified_height=200,
            view_is_rectified=False,
            view_to_rectified_homography=h_tr,
        )
        _, poly_p = map_box2d_to_rectified_polygon([350.0, 250.0, 650.0, 750.0], spec_persp)
        assert len(poly_p.points) == 4
        # Top edge and bottom edge should not have identical y coordinates under perspective
        assert not math.isclose(poly_p.points[0].y, poly_p.points[1].y, abs_tol=1e-3)

    @pytest.mark.parametrize(
        "bad_box",
        [
            [],
            [10.0, 20.0, 30.0],
            [10.0, 20.0, 30.0, 40.0, 50.0],
            [float("nan"), 10.0, 50.0, 60.0],
            [10.0, float("inf"), 50.0, 60.0],
            [10.0, 20.0, float("-inf"), 60.0],
            [-1.0, 10.0, 50.0, 60.0],
            [10.0, 20.0, 1000.1, 60.0],
            [200.0, 100.0, 150.0, 300.0],  # reversed y
            [100.0, 400.0, 200.0, 300.0],  # reversed x
            [100.0, 200.0, 100.0, 300.0],  # zero-height
            [100.0, 200.0, 200.0, 200.0],  # zero-width
            [True, 10.0, 50.0, 60.0],  # bool masquerading as int
        ],
    )
    def test_rejects_malformed_boxes(self, bad_box: list[object]) -> None:
        spec = ViewTransformSpec(
            view_id="foil-1",
            view_width=1000,
            view_height=500,
            rectified_width=1000,
            rectified_height=500,
        )
        with pytest.raises(CoordinateMappingError):
            map_box2d_to_rectified_polygon(bad_box, spec)  # type: ignore[arg-type]


class TestRectifyFourPoint:
    def test_perspective_rectification_preserves_aspect_and_is_honestly_uncalibrated(self) -> None:
        img_bytes = _make_png_bytes(400, 200)
        corners = [(40.0, 25.0), (360.0, 35.0), (380.0, 185.0), (20.0, 175.0)]
        res = rectify_four_point(img_bytes, corners, mime_type="image/png")

        assert res.mime_type == "image/png"
        assert res.width > res.height
        assert res.scale_calibrated is False
        assert res.unit == "px"
        assert res.scale_evidence == "uncalibrated_rectified_pixels"
        assert res.mirror_verified is False
        assert res.mirror_ambiguous is True
        assert any("uncalibrated" in issue.lower() for issue in res.issues)
        assert any("mirror" in issue.lower() for issue in res.issues)

        # Round trip must hold on corners
        err = verify_transform_round_trip(
            res.forward_transform, res.inverse_transform, corners, tol_px=1e-3
        )
        assert err < 1e-6

        # Output image decodes to declared dimensions
        with Image.open(io.BytesIO(res.rectified_image_bytes)) as out_img:
            assert out_img.size == (res.width, res.height)

    def test_rectification_warps_pixel_content_accurately_including_180_rotation(self) -> None:
        # Build a 200x100 image with colored quadrants inside [20..180] x [10..90]
        arr = np.full((100, 200, 3), 255, dtype=np.uint8)
        arr[10:50, 20:100] = (230, 20, 20)  # image TL = red
        arr[10:50, 100:180] = (20, 220, 20)  # image TR = green
        arr[50:90, 20:100] = (20, 20, 230)  # image BL = blue
        arr[50:90, 100:180] = (230, 230, 20)  # image BR = yellow
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")

        # Pass corners rotated 180 deg so image BR (yellow) becomes rectified TL
        rotated_corners = [(180.0, 90.0), (20.0, 90.0), (20.0, 10.0), (180.0, 10.0)]
        res = rectify_four_point(buf.getvalue(), rotated_corners, output_size=(160, 80))

        with Image.open(io.BytesIO(res.rectified_image_bytes)) as out_img:
            tl = out_img.getpixel((20, 15))
            br = out_img.getpixel((140, 65))
            # Rectified TL should be yellow; rectified BR should be red
            assert tl[0] > 200 and tl[1] > 200 and tl[2] < 50
            assert br[0] > 200 and br[1] < 50 and br[2] < 50

    def test_calibrated_with_known_physical_size_and_passing_landmarks(self) -> None:
        img_bytes = _make_png_bytes(400, 200)
        corners = [(50.0, 25.0), (350.0, 25.0), (350.0, 175.0), (50.0, 175.0)]
        # Exact mapping from [50..350]x[25..175] -> [0..300]x[0..150]:
        # center (200, 100) -> (150, 75), offset landmark (125, 62.5) -> (75, 37.5)
        landmarks = [
            ((200.0, 100.0), (150.0, 75.0)),
            ((125.0, 62.5), (75.5, 37.0)),  # ~0.71 px residual
        ]
        res = rectify_four_point(
            img_bytes,
            corners,
            output_size=(300, 150),
            known_physical_size_mm=(100.0, 50.0),
            check_landmarks=landmarks,
            asymmetric_marker_expected="NOTCH_TOP_RIGHT",
            asymmetric_marker_observed="NOTCH_TOP_RIGHT",
            max_residual_px=5.0,
        )

        assert res.scale_calibrated is True
        assert res.unit == "mm"
        assert res.physical_width_mm == 100.0
        assert res.physical_height_mm == 50.0
        assert res.mirror_verified is True
        assert res.mirror_ambiguous is False
        assert len(res.landmark_residuals_px) == 2
        assert res.max_residual_px is not None
        assert res.max_residual_px < 1.0

    def test_landmark_residual_exceeding_threshold_revokes_calibration(self) -> None:
        img_bytes = _make_png_bytes(400, 200)
        corners = [(50.0, 25.0), (350.0, 25.0), (350.0, 175.0), (50.0, 175.0)]
        bad_landmarks = [((200.0, 100.0), (165.0, 75.0))]  # 15 px error > 5 px

        res = rectify_four_point(
            img_bytes,
            corners,
            output_size=(300, 150),
            known_physical_size_mm=(100.0, 50.0),
            check_landmarks=bad_landmarks,
            max_residual_px=5.0,
        )

        assert res.scale_calibrated is False
        assert res.unit == "px"
        assert res.max_residual_px is not None
        assert res.max_residual_px > 5.0
        assert any("residual" in issue.lower() for issue in res.issues)

    def test_known_physical_size_without_landmarks_or_mirror_remains_uncalibrated_px(self) -> None:
        img_bytes = _make_png_bytes(400, 200)
        corners = [(50.0, 25.0), (350.0, 25.0), (350.0, 175.0), (50.0, 175.0)]

        # Known physical size + mirror verified, but NO check_landmarks -> uncalibrated px
        res_no_lm = rectify_four_point(
            img_bytes,
            corners,
            output_size=(300, 150),
            known_physical_size_mm=(100.0, 50.0),
            asymmetric_marker_expected="NOTCH_TR",
            asymmetric_marker_observed="NOTCH_TR",
        )
        assert res_no_lm.scale_calibrated is False
        assert res_no_lm.unit == "px"
        assert res_no_lm.scale_evidence == "uncalibrated_rectified_pixels"
        assert res_no_lm.physical_width_mm is None
        assert res_no_lm.physical_height_mm is None
        assert any("withheld" in issue.lower() for issue in res_no_lm.issues)

        # Known physical size + passing landmarks, but mirror NOT verified -> uncalibrated px
        res_no_mirror = rectify_four_point(
            img_bytes,
            corners,
            output_size=(300, 150),
            known_physical_size_mm=(100.0, 50.0),
            check_landmarks=[((200.0, 100.0), (150.0, 75.0))],
        )
        assert res_no_mirror.scale_calibrated is False
        assert res_no_mirror.unit == "px"
        assert res_no_mirror.scale_evidence == "uncalibrated_rectified_pixels"
        assert res_no_mirror.mirror_ambiguous is True
        assert any("withheld" in issue.lower() for issue in res_no_mirror.issues)

    @pytest.mark.parametrize(
        "bad_size",
        [
            (float("nan"), 100),
            (100, float("nan")),
            (float("inf"), 100),
            (100, float("-inf")),
            (0, 100),
            (-50, 100),
            (1, 100),
            (100.5, 100),
            (True, 100),
            (6001, 100),
            (100, 6001),
            (5000, 5000),  # 25_000_000 > 24_000_000 pixel cap
        ],
    )
    def test_rejects_non_finite_invalid_or_oversized_output_size(
        self,
        bad_size: tuple[object, object],
    ) -> None:
        img_bytes = _make_png_bytes(400, 200)
        corners = [(50.0, 25.0), (350.0, 25.0), (350.0, 175.0), (50.0, 175.0)]
        with pytest.raises(RectificationError):
            rectify_four_point(
                img_bytes,
                corners,
                output_size=bad_size,  # type: ignore[arg-type]
            )

    def test_mirror_orientation_verified_ambiguous_and_mismatch(self) -> None:
        img_bytes = _make_png_bytes(300, 150)
        corners = [(10.0, 10.0), (290.0, 10.0), (290.0, 140.0), (10.0, 140.0)]

        # Mismatch raises RectificationError("mirror_orientation_mismatch")
        with pytest.raises(RectificationError, match="mirror_orientation_mismatch"):
            rectify_four_point(
                img_bytes,
                corners,
                asymmetric_marker_expected="NOTCH_TL",
                asymmetric_marker_observed="NOTCH_TR",
            )

        # Partial marker (only one provided) stays ambiguous
        res_partial = rectify_four_point(
            img_bytes,
            corners,
            asymmetric_marker_expected="NOTCH_TL",
        )
        assert res_partial.mirror_verified is False
        assert res_partial.mirror_ambiguous is True

    @pytest.mark.parametrize(
        "bad_corners",
        [
            [(0.0, 0.0), (100.0, 0.0), (100.0, 50.0)],  # only 3 points
            [(0.0, 0.0), (100.0, 0.0), (200.0, 0.0), (300.0, 0.0)],  # collinear
            [(0.0, 0.0), (100.0, 0.0), (100.0, 0.0), (0.0, 50.0)],  # duplicate vertex
            [(0.0, 0.0), (100.0, 0.0), (0.0, 50.0), (100.0, 50.0)],  # bow-tie / twisted
            [(0.0, 0.0), (100.0, 0.0), (40.0, 40.0), (0.0, 100.0)],  # concave
            [(0.0, 0.0), (0.0, 50.0), (100.0, 50.0), (100.0, 0.0)],  # mirrored / CCW order
            [(float("nan"), 0.0), (100.0, 0.0), (100.0, 50.0), (0.0, 50.0)],  # NaN
        ],
    )
    def test_rejects_degenerate_collinear_twisted_concave_and_mirrored_quads(
        self,
        bad_corners: list[tuple[float, float]],
    ) -> None:
        img_bytes = _make_png_bytes(400, 200)
        with pytest.raises(RectificationError):
            rectify_four_point(img_bytes, bad_corners)


class TestPolygonIoU:
    def test_identical_partial_and_disjoint_polygons(self) -> None:
        a = Polygon2D(
            points=[
                Point2D(x=0.0, y=0.0),
                Point2D(x=10.0, y=0.0),
                Point2D(x=10.0, y=10.0),
                Point2D(x=0.0, y=10.0),
            ]
        )
        b_half = Polygon2D(
            points=[
                Point2D(x=5.0, y=0.0),
                Point2D(x=15.0, y=0.0),
                Point2D(x=15.0, y=10.0),
                Point2D(x=5.0, y=10.0),
            ]
        )
        c_disjoint = Polygon2D(
            points=[
                Point2D(x=20.0, y=0.0),
                Point2D(x=30.0, y=0.0),
                Point2D(x=30.0, y=10.0),
                Point2D(x=20.0, y=10.0),
            ]
        )

        assert math.isclose(polygon_iou(a, a), 1.0, abs_tol=1e-12)
        # Intersection=50, Union=150 -> 1/3
        assert math.isclose(polygon_iou(a, b_half), 1.0 / 3.0, abs_tol=1e-12)
        assert polygon_iou(a, c_disjoint) == 0.0

    def test_rejects_self_intersecting_polygon(self) -> None:
        bowtie = Polygon2D(
            points=[
                Point2D(x=0.0, y=0.0),
                Point2D(x=10.0, y=10.0),
                Point2D(x=10.0, y=0.0),
                Point2D(x=0.0, y=10.0),
            ]
        )
        valid = Polygon2D(
            points=[
                Point2D(x=0.0, y=0.0),
                Point2D(x=10.0, y=0.0),
                Point2D(x=10.0, y=10.0),
                Point2D(x=0.0, y=10.0),
            ]
        )
        with pytest.raises(CoordinateMappingError):
            polygon_iou(bowtie, valid)


def _rect_poly(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(
        points=[
            Point2D(x=x0, y=y0),
            Point2D(x=x1, y=y0),
            Point2D(x=x1, y=y1),
            Point2D(x=x0, y=y1),
        ]
    )


def _make_photo_revision(width: float = 900.0, height: float = 1600.0) -> SourceRevision:
    return SourceRevision(
        revision_id="rev-photo-001",
        design_id="design-photo-001",
        product_id="prod-photo-001",
        source_permission="authorized_test",
        artifact_digest="a" * 64,
        side="foil_back",
        width=width,
        height=height,
        unit="px",
        scale_evidence="uncalibrated_rectified_pixels",
        evidence_level=EvidenceLevel.PHOTO_AUDIT,
        reviewer="striplint_vision",
    )


class TestReviewerAssistedGeometry:
    def test_builds_15_pocket_and_25_pocket_regular_px_geometries_without_promoting_units(
        self,
    ) -> None:
        # 15-pocket (5x3) pixel-space photo revision
        rev15 = _make_photo_revision(width=900.0, height=1500.0)
        cells15 = [
            CellGeometry(
                cell_id=f"R{r + 1}C{c + 1}",
                row=r,
                col=c,
                polygon=_rect_poly(c * 300.0, r * 300.0, (c + 1) * 300.0, (r + 1) * 300.0),
            )
            for r in range(5)
            for c in range(3)
        ]
        geom15 = build_reviewer_strip_geometry(rev15, cells15, geometry_id="geom-15-px")
        assert geom15.unit == "px"  # Never silently promotes px -> mm
        assert len(geom15.cells) == 15
        assert geom15.grid_shape is None

        # 25-pocket (5x5) pixel-space photo revision
        rev25 = _make_photo_revision(width=1000.0, height=1000.0)
        cells25 = [
            CellGeometry(
                cell_id=f"P{r * 5 + c + 1:02d}",
                row=r,
                col=c,
                polygon=_rect_poly(c * 200.0, r * 200.0, (c + 1) * 200.0, (r + 1) * 200.0),
            )
            for r in range(5)
            for c in range(5)
        ]
        geom25 = build_reviewer_strip_geometry(rev25, cells25, geometry_id="geom-25-px")
        assert geom25.unit == "px"
        assert len(geom25.cells) == 25

    def test_builds_irregular_2_1_2_quincunx_geometry_and_rejects_oob_or_invalid_cells(
        self,
    ) -> None:
        rev = _make_photo_revision(width=600.0, height=900.0)
        # Irregular 2-1-2 quincunx (5 non-grid abutting foil regions covering 600x900)
        cells_q = [
            CellGeometry(cell_id="Q_TL", polygon=_rect_poly(0.0, 0.0, 300.0, 300.0)),
            CellGeometry(cell_id="Q_TR", polygon=_rect_poly(300.0, 0.0, 600.0, 300.0)),
            CellGeometry(cell_id="Q_MID", polygon=_rect_poly(0.0, 300.0, 600.0, 600.0)),
            CellGeometry(cell_id="Q_BL", polygon=_rect_poly(0.0, 600.0, 300.0, 900.0)),
            CellGeometry(cell_id="Q_BR", polygon=_rect_poly(300.0, 600.0, 600.0, 900.0)),
        ]
        geom_q = build_reviewer_strip_geometry(rev, cells_q, geometry_id="geom-quincunx")
        assert geom_q.unit == "px"
        assert geom_q.grid_shape is None
        assert len(geom_q.cells) == 5

        # Out-of-bounds cell rejected without silent clipping
        oob_cells = [
            CellGeometry(cell_id="BAD", polygon=_rect_poly(500.0, 0.0, 750.0, 300.0)),
        ]
        with pytest.raises(CoordinateMappingError, match="outside revision bounds"):
            build_reviewer_strip_geometry(rev, oob_cells, geometry_id="geom-oob")

        # Empty cells rejected
        with pytest.raises(CoordinateMappingError):
            build_reviewer_strip_geometry(rev, [], geometry_id="geom-empty")

    def test_apply_reviewer_instance_edits_derives_child_revision_and_preserves_original_raw(
        self,
    ) -> None:
        rev = _make_photo_revision(width=1000.0, height=500.0)
        inst = Instance(
            instance_id="inst-001",
            type=FieldType.BATCH,
            raw="LOT 00?",
            original_raw="LOT 00?",
            polygon=_rect_poly(100.0, 100.0, 220.0, 150.0),
            raw_box_2d=Box2D(y0=200.0, x0=100.0, y1=300.0, x1=220.0),
            layer=LayerType.VARIABLE_CODER,
            permission=PlacementPermission.LOCKED,
            observation_state=ObservationState.PARTIAL,
            review_state=ReviewState.UNREVIEWED,
        )

        new_poly = _rect_poly(105.0, 102.0, 240.0, 152.0)
        child_rev, updated = apply_reviewer_instance_edits(
            rev,
            [inst],
            {
                "inst-001": {
                    "raw": "LOT 001",
                    "approved_value_ref": "LOT 001",
                    "polygon": new_poly,
                    "observation_state": ObservationState.VISIBLE,
                    "review_state": ReviewState.CONFIRMED,
                    "semantic_group": "pkt-1",
                }
            },
            reviewer="qa_engineer",
            notes="Verified batch on physical strip and tightened box",
        )

        assert child_rev.parent_revision_id == rev.revision_id
        assert child_rev.revision_id != rev.revision_id
        assert child_rev.revision_digest != rev.revision_digest
        assert child_rev.reviewer == "qa_engineer"
        assert len(updated) == 1
        edited = updated[0]
        assert edited.raw == "LOT 001"
        assert edited.original_raw == "LOT 00?"  # Strictly preserved!
        assert edited.approved_value_ref == "LOT 001"
        assert edited.polygon == new_poly
        assert edited.raw_box_2d is None  # Cleared because polygon moved
        assert edited.observation_state == ObservationState.VISIBLE
        assert edited.review_state == ReviewState.CONFIRMED
        assert edited.semantic_group == "pkt-1"
        # Input instance remained immutable
        assert inst.raw == "LOT 00?"

        # Rejects out-of-bounds edited polygon and unknown instance ID
        with pytest.raises(CoordinateMappingError, match="outside revision bounds"):
            apply_reviewer_instance_edits(
                rev,
                [inst],
                {"inst-001": {"polygon": _rect_poly(900.0, 100.0, 1200.0, 150.0)}},
                reviewer="qa_engineer",
            )
        with pytest.raises(CoordinateMappingError, match="Unknown instance_id"):
            apply_reviewer_instance_edits(
                rev,
                [inst],
                {"inst-missing": {"raw": "X"}},
                reviewer="qa_engineer",
            )

    def test_stage3c_7d_reviewer_edits_keep_raw_and_observation_state_consistent(self) -> None:
        rev = _make_photo_revision(width=1000.0, height=500.0)
        unreadable = Instance(
            instance_id="u1",
            type=FieldType.BATCH,
            raw=None,
            polygon=_rect_poly(100.0, 100.0, 300.0, 150.0),
            observation_state=ObservationState.UNREADABLE,
            review_state=ReviewState.UNREVIEWED,
        )
        # Patching non-empty raw without explicit observation_state promotes to VISIBLE
        _r1, ed1 = apply_reviewer_instance_edits(
            rev, [unreadable], {"u1": {"raw": "LOT SL2601"}}, reviewer="alice"
        )
        assert ed1[0].raw == "LOT SL2601"
        assert ed1[0].observation_state == ObservationState.VISIBLE

        # Patching observation_state to UNREADABLE without raw clears raw=None
        visible = ed1[0]
        _r2, ed2 = apply_reviewer_instance_edits(
            rev,
            [visible],
            {"u1": {"observation_state": ObservationState.UNREADABLE}},
            reviewer="alice",
        )
        assert ed2[0].raw is None
        assert ed2[0].observation_state == ObservationState.UNREADABLE

        # Explicitly supplying non-null raw WITH UNREADABLE/ABSENT raises ValueError
        with pytest.raises(ValueError, match="unreadable|absent"):
            apply_reviewer_instance_edits(
                rev,
                [visible],
                {"u1": {"raw": "LOT 99", "observation_state": ObservationState.UNREADABLE}},
                reviewer="alice",
            )
        with pytest.raises(ValueError, match="unreadable|absent"):
            apply_reviewer_instance_edits(
                rev,
                [visible],
                {"u1": {"raw": "LOT 99", "observation_state": ObservationState.ABSENT}},
                reviewer="alice",
            )
