"""Unit tests for generic pocket detection, D4 dihedral transforms, and partition topology validation."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from backend.vision.errors import CoordinateMappingError
from backend.vision.geometry import (
    apply_homography,
    invert_transform,
    verify_transform_round_trip,
)
from backend.vision.pocket_geometry import (
    DIHEDRAL_TRANSFORMS,
    DihedralTransform,
    apply_dihedral_transform_point,
    build_clipped_voronoi_partition,
    detect_pocket_proposals,
    detect_strip_quad,
    dihedral_homography,
    validate_partition_topology,
)
from shared.schemas.enums import EvidenceLevel
from shared.schemas.geometry import CellGeometry, Point2D, Polygon2D, SeamPolyline
from shared.schemas.models import SourceRevision


# ---------------------------------------------------------------------------
# Synthetic Blister Strip Renderers (Pure NumPy / OpenCV, Zero External Files)
# ---------------------------------------------------------------------------
def _make_knurled_foil_strip(
    img_w: int,
    img_h: int,
    strip_rect: tuple[int, int, int, int],
    *,
    bg_rgb: tuple[int, int, int] = (28, 30, 34),
    foil_base_rgb: tuple[int, int, int] = (178, 182, 188),
    knurl_amp: int = 28,
) -> np.ndarray:
    canvas = np.full((img_h, img_w, 3), bg_rgb, dtype=np.uint8)
    x0, y0, sw, sh = strip_rect
    yy, xx = np.mgrid[0:sh, 0:sw]
    # Periodic diamond knurled foil embossing (period ~6 px)
    knurl = (((xx + yy) % 6 < 3).astype(np.int16) ^ ((xx - yy) % 6 < 3).astype(np.int16)) * 2 - 1
    patch = np.empty((sh, sw, 3), dtype=np.int16)
    for c in range(3):
        patch[:, :, c] = foil_base_rgb[c] + knurl * knurl_amp
    canvas[y0 : y0 + sh, x0 : x0 + sw] = np.clip(patch, 0, 255).astype(np.uint8)
    return canvas


def _draw_pocket_dome(
    img: np.ndarray,
    cx: int,
    cy: int,
    rx: int,
    ry: int,
    *,
    dome_rgb: tuple[int, int, int] = (242, 244, 246),
    rim_rgb: tuple[int, int, int] = (112, 116, 122),
    score_line: bool = False,
    glare_streak: bool = False,
) -> None:
    cv2.ellipse(
        img, (cx, cy), (rx + 4, ry + 4), 0, 0, 360, rim_rgb, thickness=-1, lineType=cv2.LINE_AA
    )
    cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, dome_rgb, thickness=-1, lineType=cv2.LINE_AA)
    if score_line:
        cv2.line(
            img,
            (cx - int(rx * 0.7), cy - int(ry * 0.2)),
            (cx + int(rx * 0.7), cy + int(ry * 0.2)),
            (185, 188, 192),
            thickness=2,
            lineType=cv2.LINE_AA,
        )
    if glare_streak:
        cv2.line(
            img,
            (cx - int(rx * 0.8), cy - int(ry * 0.35)),
            (cx + int(rx * 0.8), cy - int(ry * 0.15)),
            (255, 255, 255),
            thickness=3,
            lineType=cv2.LINE_AA,
        )


def _make_revision(width: float = 400.0, height: float = 600.0) -> SourceRevision:
    return SourceRevision(
        revision_id="rev-test-pocket",
        design_id="design-test",
        product_id="prod-test",
        source_permission="synthetic_fixture",
        artifact_digest="0123456789abcdef" * 4,
        side="foil_back",
        width=width,
        height=height,
        unit="px",
        scale_evidence="uncalibrated_px",
        evidence_level=EvidenceLevel.PHOTO_AUDIT,
        reviewer="pytest",
    )


# ---------------------------------------------------------------------------
# 1. D4 Dihedral Symmetry Group Tests
# ---------------------------------------------------------------------------
def test_d4_all_eight_transforms_distinct_bijections() -> None:
    assert len(DIHEDRAL_TRANSFORMS) == 8
    assert len(set(DIHEDRAL_TRANSFORMS)) == 8

    u0, v0 = 0.21, 0.37
    images = {t: apply_dihedral_transform_point(u0, v0, t) for t in DIHEDRAL_TRANSFORMS}
    # All 8 D4 images of a generic interior point must be pairwise distinct and inside [0, 1]^2
    rounded = {(round(p[0], 6), round(p[1], 6)) for p in images.values()}
    assert len(rounded) == 8
    for p in images.values():
        assert 0.0 <= p[0] <= 1.0
        assert 0.0 <= p[1] <= 1.0

    # Verify exact documented formulas
    assert images["0deg"] == pytest.approx((u0, v0))
    assert images["90deg"] == pytest.approx((1.0 - v0, u0))
    assert images["180deg"] == pytest.approx((1.0 - u0, 1.0 - v0))
    assert images["270deg"] == pytest.approx((v0, 1.0 - u0))
    assert images["h_flip"] == pytest.approx((1.0 - u0, v0))
    assert images["v_flip"] == pytest.approx((u0, 1.0 - v0))
    assert images["h_flip_90deg"] == pytest.approx((v0, u0))
    assert images["v_flip_90deg"] == pytest.approx((1.0 - v0, 1.0 - u0))


@pytest.mark.parametrize("transform", DIHEDRAL_TRANSFORMS)
def test_dihedral_homography_matches_point_map_and_round_trips(
    transform: DihedralTransform,
) -> None:
    src_size = (640.0, 960.0)
    dst_size = (900.0, 1600.0)
    h_fwd = dihedral_homography(src_size, dst_size, transform)
    h_inv = invert_transform(h_fwd)

    samples = [(64.0, 120.0), (500.0, 300.0), (320.0, 480.0), (580.0, 880.0)]
    for x, y in samples:
        expected_u, expected_v = apply_dihedral_transform_point(
            x / src_size[0], y / src_size[1], transform
        )
        got_x, got_y = apply_homography(h_fwd, (x, y))
        assert got_x == pytest.approx(expected_u * dst_size[0], abs=1e-6)
        assert got_y == pytest.approx(expected_v * dst_size[1], abs=1e-6)

    max_err = verify_transform_round_trip(h_fwd, h_inv, samples, tol_px=1e-6)
    assert max_err < 1e-6


def test_dihedral_invalid_inputs_rejected() -> None:
    with pytest.raises(CoordinateMappingError):
        apply_dihedral_transform_point(0.5, 0.5, "45deg")  # type: ignore[arg-type]
    with pytest.raises(CoordinateMappingError):
        apply_dihedral_transform_point(math.nan, 0.5, "0deg")
    with pytest.raises(CoordinateMappingError):
        apply_dihedral_transform_point(True, 0.5, "0deg")  # type: ignore[arg-type]
    with pytest.raises(CoordinateMappingError):
        dihedral_homography((0.0, 100.0), (100.0, 100.0), "0deg")
    with pytest.raises(CoordinateMappingError):
        dihedral_homography((100.0, 100.0), (100.0, -5.0), "90deg")


# ---------------------------------------------------------------------------
# 2. Generic Multi-Cue Pocket Detection Tests
# ---------------------------------------------------------------------------
def test_detect_regular_5x3_with_score_lines_and_glare() -> None:
    img = _make_knurled_foil_strip(700, 1000, (100, 100, 500, 800))
    for r in range(5):
        for c in range(3):
            cx = 100 + int((c + 0.5) * 500 / 3)
            cy = 100 + int((r + 0.5) * 800 / 5)
            _draw_pocket_dome(img, cx, cy, 52, 42, score_line=True, glare_streak=(r == 2))

    res = detect_pocket_proposals(img)
    assert res.strip_quad.found is True
    assert len(res.proposals) == 15
    assert all(p.confirmed is False for p in res.proposals)
    assert res.diagnostics["lattice_gap"]["regular_lattice_detected"] is True
    assert res.diagnostics["lattice_gap"]["lattice_shape"] == [5, 3]


def test_detect_regular_5x3_glare_missing_slot_triggers_ambiguous_lattice_gap() -> None:
    # Obscure 1 of 15 pockets completely so 14/15 = 93.3% >= 75% regular lattice triggers gap proposal
    img = _make_knurled_foil_strip(700, 1000, (100, 100, 500, 800))
    for r in range(5):
        for c in range(3):
            if (r, c) == (2, 1):
                continue
            cx = 100 + int((c + 0.5) * 500 / 3)
            cy = 100 + int((r + 0.5) * 800 / 5)
            _draw_pocket_dome(img, cx, cy, 52, 42, score_line=True)

    res = detect_pocket_proposals(img)
    assert len(res.proposals) == 15
    gap_props = [p for p in res.proposals if p.source == "lattice_gap_proposal"]
    assert len(gap_props) == 1
    assert gap_props[0].ambiguous is True
    assert gap_props[0].confidence < 0.5
    assert gap_props[0].confirmed is False
    # Center of missing slot (2, 1) is near (0.5, 0.5)
    assert gap_props[0].u_norm == pytest.approx(0.5, abs=0.06)
    assert gap_props[0].v_norm == pytest.approx(0.5, abs=0.06)


def test_detect_regular_5x5_circular_with_score_lines() -> None:
    img = _make_knurled_foil_strip(860, 860, (80, 80, 700, 700))
    for r in range(5):
        for c in range(5):
            cx = 80 + int((c + 0.5) * 700 / 5)
            cy = 80 + int((r + 0.5) * 700 / 5)
            _draw_pocket_dome(img, cx, cy, 40, 40, score_line=True)

    res = detect_pocket_proposals(img)
    assert res.strip_quad.found is True
    assert len(res.proposals) == 25
    assert all(p.confirmed is False for p in res.proposals)
    assert res.diagnostics["lattice_gap"]["lattice_shape"] == [5, 5]


def test_detect_irregular_quincunx_2_1_2_rejects_vertical_ribs_and_never_forces_grid() -> None:
    img = _make_knurled_foil_strip(640, 960, (100, 100, 440, 760))
    # 5 oblong pockets in 2-1-2 quincunx
    quincunx = [
        (100 + 105, 100 + 150),
        (100 + 335, 100 + 150),
        (100 + 220, 100 + 380),
        (100 + 105, 100 + 610),
        (100 + 335, 100 + 610),
    ]
    for cx, cy in quincunx:
        _draw_pocket_dome(img, cx, cy, 46, 78, score_line=(cx == 320))

    # Add 2 thin vertical stiffening ribs (aspect ~6:1, narrow minor axis) that MUST be rejected
    for rx_pos in (100 + 55, 100 + 385):
        cv2.ellipse(img, (rx_pos, 100 + 380), (11, 74), 0, 0, 360, (238, 240, 244), thickness=-1)

    res = detect_pocket_proposals(img)
    assert res.strip_quad.found is True
    assert len(res.proposals) == 5
    assert res.diagnostics["lattice_gap"]["regular_lattice_detected"] is False
    assert all(p.source != "lattice_gap_proposal" for p in res.proposals)
    assert all(p.confirmed is False for p in res.proposals)


def test_detect_colored_pvc_strip_rejects_dark_glossy_desk_reflection() -> None:
    # Deep blue PVC strip on dark desk with a dim blue reflection below the strip
    img = _make_knurled_foil_strip(
        600,
        900,
        (100, 120, 380, 520),
        bg_rgb=(16, 18, 22),
        foil_base_rgb=(28, 120, 210),
        knurl_amp=20,
    )
    # Dim dark-blue reflection on desk below strip (high HSV S, low Lab L)
    img[650:880, 110:520] = (14, 24, 46)
    quad = detect_strip_quad(img)
    assert quad.found is True
    _bx, by, bw, bh = quad.bbox_xywh
    # Strip ends at y=640; reflection extends to y=880 and must NOT be swallowed
    assert by + bh < 680
    assert bw == pytest.approx(380, abs=30)
    assert bh == pytest.approx(520, abs=30)


# ---------------------------------------------------------------------------
# 3. Clipped Voronoi Builder & Partition Topology Validation Tests
# ---------------------------------------------------------------------------
def test_voronoi_partition_valid_regular_and_irregular() -> None:
    rev = _make_revision(400.0, 600.0)
    outline = Polygon2D(
        points=[
            Point2D(x=40.0, y=50.0),
            Point2D(x=360.0, y=50.0),
            Point2D(x=360.0, y=550.0),
            Point2D(x=40.0, y=550.0),
        ]
    )
    centers = [
        (110.0, 140.0),
        (290.0, 140.0),
        (200.0, 300.0),
        (110.0, 460.0),
        (290.0, 460.0),
    ]
    cells, seams = build_clipped_voronoi_partition(centers, outline)
    assert len(cells) == 5
    assert len(seams) >= 6

    val = validate_partition_topology(
        cells,
        seams,
        outline,
        revision=rev,
        pocket_centers_xy=centers,
    )
    assert val.valid is True
    assert val.errors == []
    assert val.overlap_area_total <= 1e-3
    assert val.gap_area_fraction <= 0.02
    assert val.uncovered_pockets == []


def test_validate_partition_topology_catches_all_defect_classes() -> None:
    rev = _make_revision(200.0, 200.0)
    outline = Polygon2D(
        points=[
            Point2D(x=0.0, y=0.0),
            Point2D(x=200.0, y=0.0),
            Point2D(x=200.0, y=200.0),
            Point2D(x=0.0, y=200.0),
        ]
    )
    c1 = CellGeometry(
        cell_id="C01",
        polygon=Polygon2D(
            points=[
                Point2D(x=0.0, y=0.0),
                Point2D(x=110.0, y=0.0),
                Point2D(x=110.0, y=200.0),
                Point2D(x=0.0, y=200.0),
            ]
        ),
    )
    c2_overlap = CellGeometry(
        cell_id="C02",
        polygon=Polygon2D(
            points=[
                Point2D(x=90.0, y=0.0),
                Point2D(x=200.0, y=0.0),
                Point2D(x=200.0, y=200.0),
                Point2D(x=90.0, y=200.0),
            ]
        ),
    )
    # 1. Overlap detected
    res_ov = validate_partition_topology([c1, c2_overlap], [], outline, revision=rev)
    assert res_ov.valid is False
    assert res_ov.overlap_area_total > 1000.0
    assert any("overlap" in e.lower() for e in res_ov.errors)

    # 2. Gap detected + uncovered pocket
    c_left = CellGeometry(
        cell_id="C01",
        polygon=Polygon2D(
            points=[
                Point2D(x=0.0, y=0.0),
                Point2D(x=80.0, y=0.0),
                Point2D(x=80.0, y=200.0),
                Point2D(x=0.0, y=200.0),
            ]
        ),
    )
    c_right = CellGeometry(
        cell_id="C02",
        polygon=Polygon2D(
            points=[
                Point2D(x=120.0, y=0.0),
                Point2D(x=200.0, y=0.0),
                Point2D(x=200.0, y=200.0),
                Point2D(x=120.0, y=200.0),
            ]
        ),
    )
    res_gap = validate_partition_topology(
        [c_left, c_right],
        [
            SeamPolyline(
                seam_id="seam-bad",
                cell_a="C01",
                cell_b="C02",
                points=[Point2D(x=80.0, y=0.0), Point2D(x=80.0, y=200.0)],
            )
        ],
        outline,
        revision=rev,
        pocket_centers_xy=[(40.0, 100.0), (100.0, 100.0)],
    )
    assert res_gap.valid is False
    assert res_gap.gap_area_fraction == pytest.approx(0.20, abs=1e-3)
    assert len(res_gap.uncovered_pockets) == 1
    assert any("positive-length boundary" in e for e in res_gap.errors)

    # 3. Duplicate cell_id, duplicate seam_id, and off-boundary seam polyline
    c_a = CellGeometry(
        cell_id="C01",
        polygon=Polygon2D(
            points=[
                Point2D(x=0.0, y=0.0),
                Point2D(x=100.0, y=0.0),
                Point2D(x=100.0, y=200.0),
                Point2D(x=0.0, y=200.0),
            ]
        ),
    )
    c_b = CellGeometry(
        cell_id="C02",
        polygon=Polygon2D(
            points=[
                Point2D(x=100.0, y=0.0),
                Point2D(x=200.0, y=0.0),
                Point2D(x=200.0, y=200.0),
                Point2D(x=100.0, y=200.0),
            ]
        ),
    )
    bad_seam = SeamPolyline(
        seam_id="s1",
        cell_a="C01",
        cell_b="C02",
        points=[Point2D(x=50.0, y=0.0), Point2D(x=50.0, y=200.0)],  # floating inside C01!
    )
    dup_seam = SeamPolyline(
        seam_id="s1",
        cell_a="C01",
        cell_b="C02",
        points=[Point2D(x=100.0, y=0.0), Point2D(x=100.0, y=200.0)],
    )
    res_bad = validate_partition_topology(
        [c_a, c_a, c_b], [bad_seam, dup_seam], outline, revision=rev
    )
    assert res_bad.valid is False
    assert any("Duplicate cell_id" in e for e in res_bad.errors)
    assert any("Duplicate seam_id" in e for e in res_bad.errors)
    assert any("deviates from shared boundary" in e for e in res_bad.errors)

    # 4. Self-loop seam, unknown cell ref, and out-of-bounds cell
    c_oob = CellGeometry(
        cell_id="C03",
        polygon=Polygon2D(
            points=[
                Point2D(x=150.0, y=0.0),
                Point2D(x=250.0, y=0.0),
                Point2D(x=250.0, y=200.0),
                Point2D(x=150.0, y=200.0),
            ]
        ),
    )
    self_seam = SeamPolyline(
        seam_id="s-self",
        cell_a="C01",
        cell_b="C01",
        points=[Point2D(x=0.0, y=0.0), Point2D(x=0.0, y=200.0)],
    )
    unk_seam = SeamPolyline(
        seam_id="s-unk",
        cell_a="C01",
        cell_b="C99",
        points=[Point2D(x=100.0, y=0.0), Point2D(x=100.0, y=200.0)],
    )
    res_oob = validate_partition_topology(
        [c_a, c_oob], [self_seam, unk_seam], outline, revision=rev
    )
    assert res_oob.valid is False
    assert any("exceeds revision bounds" in e for e in res_oob.errors)
    assert any("self-loop" in e for e in res_oob.errors)
    assert any("unknown" in e for e in res_oob.errors)


def test_voronoi_partition_on_tilted_convex_quad_validates_cleanly() -> None:
    rev = _make_revision(500.0, 500.0)
    tilted_outline = Polygon2D(
        points=[
            Point2D(x=120.0, y=60.0),
            Point2D(x=380.0, y=90.0),
            Point2D(x=340.0, y=420.0),
            Point2D(x=80.0, y=390.0),
        ]
    )
    centers = [(190.0, 150.0), (295.0, 165.0), (175.0, 310.0), (280.0, 325.0)]
    cells, seams = build_clipped_voronoi_partition(centers, tilted_outline)
    assert len(cells) == 4
    assert len(seams) >= 4
    val = validate_partition_topology(
        cells, seams, tilted_outline, revision=rev, pocket_centers_xy=centers
    )
    assert val.valid is True
    assert val.overlap_area_total <= 1e-3
    assert val.gap_area_fraction <= 0.01
    assert val.uncovered_pockets == []


def test_validate_partition_topology_rejects_zero_seam_partial_seam_and_disconnected_graphs() -> (
    None
):
    rev = _make_revision(600.0, 440.0)
    outline = Polygon2D(
        points=[
            Point2D(x=0.0, y=0.0),
            Point2D(x=600.0, y=0.0),
            Point2D(x=600.0, y=440.0),
            Point2D(x=0.0, y=440.0),
        ]
    )
    c1 = CellGeometry(
        cell_id="C01",
        polygon=Polygon2D(
            points=[
                Point2D(x=0.0, y=0.0),
                Point2D(x=200.0, y=0.0),
                Point2D(x=200.0, y=440.0),
                Point2D(x=0.0, y=440.0),
            ]
        ),
    )
    c2 = CellGeometry(
        cell_id="C02",
        polygon=Polygon2D(
            points=[
                Point2D(x=200.0, y=0.0),
                Point2D(x=400.0, y=0.0),
                Point2D(x=400.0, y=440.0),
                Point2D(x=200.0, y=440.0),
            ]
        ),
    )
    c3 = CellGeometry(
        cell_id="C03",
        polygon=Polygon2D(
            points=[
                Point2D(x=400.0, y=0.0),
                Point2D(x=600.0, y=0.0),
                Point2D(x=600.0, y=440.0),
                Point2D(x=400.0, y=440.0),
            ]
        ),
    )
    s12 = SeamPolyline(
        seam_id="seam-C01-C02",
        cell_a="C01",
        cell_b="C02",
        points=[Point2D(x=200.0, y=0.0), Point2D(x=200.0, y=440.0)],
    )
    s23 = SeamPolyline(
        seam_id="seam-C02-C03",
        cell_a="C02",
        cell_b="C03",
        points=[Point2D(x=400.0, y=0.0), Point2D(x=400.0, y=440.0)],
    )

    # (a) Zero-seam multi-cell partition MUST be rejected
    res_zero = validate_partition_topology([c1, c2, c3], [], outline, revision=rev)
    assert res_zero.valid is False
    assert any("at least one seam" in e for e in res_zero.errors)
    assert any("disconnected" in e for e in res_zero.errors)

    # (b) Partial/omitted shared-boundary seam (C01-C02 only, omitting C02-C03) MUST be rejected
    res_partial = validate_partition_topology([c1, c2, c3], [s12], outline, revision=rev)
    assert res_partial.valid is False
    assert any("C02" in e and "C03" in e and "no matching seam" in e for e in res_partial.errors)
    assert any("disconnected" in e for e in res_partial.errors)

    # (c) Valid complete seam graph passes cleanly
    res_ok = validate_partition_topology([c1, c2, c3], [s12, s23], outline, revision=rev)
    assert res_ok.valid is True

    # (d) 4-cell 2x2 with two separate components {C01, C02} and {C03, C04} MUST be rejected
    rev4 = _make_revision(200.0, 200.0)
    out4 = Polygon2D(
        points=[
            Point2D(x=0.0, y=0.0),
            Point2D(x=200.0, y=0.0),
            Point2D(x=200.0, y=200.0),
            Point2D(x=0.0, y=200.0),
        ]
    )
    q1 = CellGeometry(
        cell_id="C01",
        polygon=Polygon2D(
            points=[
                Point2D(x=0, y=0),
                Point2D(x=100, y=0),
                Point2D(x=100, y=100),
                Point2D(x=0, y=100),
            ]
        ),
    )
    q2 = CellGeometry(
        cell_id="C02",
        polygon=Polygon2D(
            points=[
                Point2D(x=100, y=0),
                Point2D(x=200, y=0),
                Point2D(x=200, y=100),
                Point2D(x=100, y=100),
            ]
        ),
    )
    q3 = CellGeometry(
        cell_id="C03",
        polygon=Polygon2D(
            points=[
                Point2D(x=0, y=100),
                Point2D(x=100, y=100),
                Point2D(x=100, y=200),
                Point2D(x=0, y=200),
            ]
        ),
    )
    q4 = CellGeometry(
        cell_id="C04",
        polygon=Polygon2D(
            points=[
                Point2D(x=100, y=100),
                Point2D(x=200, y=100),
                Point2D(x=200, y=200),
                Point2D(x=100, y=200),
            ]
        ),
    )
    st = SeamPolyline(
        seam_id="s-top",
        cell_a="C01",
        cell_b="C02",
        points=[Point2D(x=100, y=0), Point2D(x=100, y=100)],
    )
    sb = SeamPolyline(
        seam_id="s-bot",
        cell_a="C03",
        cell_b="C04",
        points=[Point2D(x=100, y=100), Point2D(x=100, y=200)],
    )
    res_disc = validate_partition_topology([q1, q2, q3, q4], [st, sb], out4, revision=rev4)
    assert res_disc.valid is False
    assert any("disconnected" in e for e in res_disc.errors)
    assert any("no matching seam" in e for e in res_disc.errors)


def test_detect_pocket_proposals_row_cluster_ordering_stays_left_to_right() -> None:
    # Subtle tilt (~10 px vertical drift across row 5) that crosses fixed quantization buckets
    img = _make_knurled_foil_strip(860, 860, (80, 80, 700, 700))
    for r in range(5):
        for c in range(5):
            cx = 80 + int((c + 0.5) * 700 / 5)
            # Slight downward-to-upward slope on the bottom row (rightmost dome slightly higher)
            drift = -8 if (r == 4 and c == 4) else (4 if r == 4 else 0)
            cy = 80 + int((r + 0.5) * 700 / 5) + drift
            _draw_pocket_dome(img, cx, cy, 40, 40, score_line=True)

    res = detect_pocket_proposals(img)
    assert len(res.proposals) == 25
    # Every 5-pocket row P01..P05, ..., P21..P25 must be strictly increasing in u_norm!
    for r in range(5):
        row_u = [p.u_norm for p in res.proposals[r * 5 : (r + 1) * 5]]
        assert row_u == sorted(row_u), f"Row {r} out of left-to-right order: {row_u}"
