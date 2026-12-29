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
    PocketProposal,
    StripQuadProposal,
    _extract_candidates_from_mask,
    _propose_lattice_gaps,
    adjust_seams_away_from_cavities,
    apply_dihedral_transform_point,
    build_clipped_voronoi_partition,
    build_grid_or_voronoi_partition,
    detect_pocket_proposals,
    detect_strip_quad,
    dihedral_homography,
    project_pockets_to_foil,
    rank_front_to_foil_orientations,
    validate_partition_topology,
    warp_front_to_foil_overlay,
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


# ---------------------------------------------------------------------------
# 4. Stage 5 Multi-Signal Strip Segmentation, Cavity Footprints, Registration & Cuts
# ---------------------------------------------------------------------------
def test_detect_strip_quad_resists_illumination_gradient_right_glare_and_interior_label() -> None:
    # Build dark desk with strong vertical overhead-lamp gradient + right-edge specular glare band
    h, w = 900, 600
    yy, xx = np.mgrid[0:h, 0:w]
    desk_val = np.clip(95.0 - 75.0 * (yy / float(h)), 15.0, 105.0)
    # Add smooth bright specular reflection band along the right edge (x=520..599, L~110)
    right_glare = np.where(xx >= 515, 45.0, 0.0)
    bg = np.clip(desk_val + right_glare, 0, 255).astype(np.uint8)
    img = np.stack([bg, bg, bg], axis=-1)

    # Place bright knurled silver foil strip in [90..430] x [160..700]
    strip = _make_knurled_foil_strip(
        w, h, (90, 160, 340, 540), bg_rgb=(25, 25, 25), foil_base_rgb=(196, 198, 202), knurl_amp=22
    )
    img[160:700, 90:430] = strip[160:700, 90:430]
    # Add a vivid red printed interior label inside the strip (MUST NOT be mistaken for whole strip!)
    cv2.rectangle(img, (130, 380), (390, 460), (210, 38, 42), thickness=-1)

    quad = detect_strip_quad(img)
    assert quad.found is True
    assert quad.touches_image_border is False
    assert quad.cropped_review_required is False
    assert len(quad.physical_outline_px) >= 4
    xs = [p[0] for p in quad.corners_tl_tr_br_bl]
    ys = [p[1] for p in quad.corners_tl_tr_br_bl]
    # Must stop tightly at physical foil right edge ~430 (NOT expand into right desk glare x=599!)
    assert max(xs) < 465.0
    assert min(xs) == pytest.approx(90.0, abs=25.0)
    assert min(ys) == pytest.approx(160.0, abs=25.0)
    assert max(ys) == pytest.approx(700.0, abs=25.0)
    assert quad.quality_diagnostics["perim_bg_contamination"] < 0.20


def test_detect_strip_quad_flags_cropped_image_border_contact() -> None:
    # Strip flush with left image border x=0
    img = _make_knurled_foil_strip(600, 700, (0, 120, 420, 460))
    quad = detect_strip_quad(img)
    assert quad.found is True
    assert quad.touches_image_border is True
    assert "left" in quad.border_contact_edges
    assert quad.cropped_review_required is True


def test_detect_pocket_proposals_emits_actual_cavity_contours_shapes_and_size_discrepancy() -> None:
    img = _make_knurled_foil_strip(700, 1000, (100, 100, 500, 800))
    for r in range(4):
        for c in range(3):
            cx = 100 + int((c + 0.5) * 500 / 3)
            cy = 100 + int((r + 0.5) * 800 / 4)
            # Make one pocket deliberately much larger (>35% area discrepancy)
            if (r, c) == (1, 1):
                _draw_pocket_dome(img, cx, cy, 66, 74)
            else:
                _draw_pocket_dome(img, cx, cy, 46, 52)

    res = detect_pocket_proposals(img)
    assert len(res.proposals) == 12
    for p in res.proposals:
        assert len(p.contour_points_front_px) >= 4
        assert len(p.contour_points_norm) >= 4
        assert p.shape_kind in ("circle", "ellipse", "oblong", "rounded_rect", "irregular")
    assert any(p.size_discrepancy_flagged for p in res.proposals)


@pytest.mark.parametrize("transform", DIHEDRAL_TRANSFORMS)
def test_project_pockets_to_foil_full_polygons_and_aspect_swap(
    transform: DihedralTransform,
) -> None:
    p1 = PocketProposal(
        pocket_id="P01",
        x_front_px=150.0,
        y_front_px=200.0,
        u_norm=0.25,
        v_norm=0.25,
        rx_norm=0.08,
        ry_norm=0.12,
        angle_deg=0.0,
        confidence=0.92,
        source="multi_cue_cv",
        shape_kind="oblong",
        contour_points_norm=[
            (0.17, 0.13),
            (0.33, 0.13),
            (0.33, 0.37),
            (0.17, 0.37),
        ],
    )
    p2 = PocketProposal(
        pocket_id="P02",
        x_front_px=450.0,
        y_front_px=600.0,
        u_norm=0.75,
        v_norm=0.75,
        rx_norm=0.08,
        ry_norm=0.12,
        angle_deg=0.0,
        confidence=0.92,
        source="multi_cue_cv",
        shape_kind="oblong",
        contour_points_norm=[
            (0.67, 0.63),
            (0.83, 0.63),
            (0.83, 0.87),
            (0.67, 0.87),
        ],
    )
    # Landscape foil quad to exercise 90/270/transpose aspect swap cleanly
    foil_quad = [(80.0, 120.0), (880.0, 130.0), (870.0, 630.0), (90.0, 620.0)]
    projected, reg_val = project_pockets_to_foil([p1, p2], (500.0, 800.0), foil_quad, transform)
    assert len(projected) == 2
    assert reg_val.valid is True
    assert reg_val.round_trip_max_error_px < 1e-2
    assert reg_val.outside_foil_pockets == []
    assert reg_val.overlapping_cavity_pairs == []
    assert len(projected[0]["polygon_foil_rectified_px"]) == 4
    assert len(projected[0]["polygon_foil_image_px"]) == 4


def test_project_pockets_to_foil_flags_outside_overlapping_and_implausible_without_clipping() -> (
    None
):
    foil_quad = [(50.0, 50.0), (450.0, 50.0), (450.0, 450.0), (50.0, 450.0)]
    # Overlapping pair + one protruding past foil edge (via rx_norm ellipse fallback)
    p_out = PocketProposal(
        pocket_id="P_OUT",
        x_front_px=10.0,
        y_front_px=10.0,
        u_norm=0.02,
        v_norm=0.02,
        rx_norm=0.10,
        ry_norm=0.10,
        angle_deg=0.0,
        confidence=0.8,
        source="multi_cue_cv",
    )
    p_ov_a = PocketProposal(
        pocket_id="P_A",
        x_front_px=200.0,
        y_front_px=200.0,
        u_norm=0.50,
        v_norm=0.50,
        rx_norm=0.12,
        ry_norm=0.12,
        angle_deg=0.0,
        confidence=0.9,
        source="multi_cue_cv",
        contour_points_norm=[(0.38, 0.38), (0.62, 0.38), (0.62, 0.62), (0.38, 0.62)],
    )
    p_ov_b = PocketProposal(
        pocket_id="P_B",
        x_front_px=220.0,
        y_front_px=220.0,
        u_norm=0.55,
        v_norm=0.55,
        rx_norm=0.12,
        ry_norm=0.12,
        angle_deg=0.0,
        confidence=0.9,
        source="multi_cue_cv",
        contour_points_norm=[(0.43, 0.43), (0.67, 0.43), (0.67, 0.67), (0.43, 0.67)],
    )
    projected, reg_val = project_pockets_to_foil(
        [p_out, p_ov_a, p_ov_b], (400.0, 400.0), foil_quad, "0deg"
    )
    assert reg_val.valid is False
    assert "P_OUT" in reg_val.outside_foil_pockets
    assert ("P_A", "P_B") in reg_val.overlapping_cavity_pairs
    # Verify P_OUT was NOT silently clipped inside [0, 400]
    min_x = min(pt[0] for pt in projected[0]["polygon_foil_rectified_px"])
    assert min_x < 0.0


def test_warp_front_to_foil_overlay_perspective_rgba_and_orientation() -> None:
    front = np.zeros((200, 120, 3), dtype=np.uint8)
    # Paint top-left red and bottom-right blue on front strip
    front[20:100, 10:60] = (240, 20, 20)
    front[100:180, 60:110] = (20, 40, 240)
    foil = np.full((300, 300, 3), 180, dtype=np.uint8)
    front_quad = [(10.0, 20.0), (110.0, 20.0), (110.0, 180.0), (10.0, 180.0)]
    foil_quad = [(50.0, 40.0), (250.0, 40.0), (250.0, 240.0), (50.0, 240.0)]

    rgba_0 = warp_front_to_foil_overlay(front, front_quad, foil, foil_quad, "0deg")
    rgba_h = warp_front_to_foil_overlay(front, front_quad, foil, foil_quad, "h_flip")
    assert rgba_0.shape == (300, 300, 4)
    assert rgba_0.dtype == np.uint8
    # Outside foil quad must be fully transparent (alpha == 0)
    assert int(rgba_0[5, 5, 3]) == 0
    assert int(rgba_0[290, 290, 3]) == 0
    # Inside foil quad must be opaque (alpha == 255)
    assert int(rgba_0[90, 100, 3]) == 255
    # Under 0deg, top-left quadrant (y=80, x=90) is red; under h_flip, top-right (y=80, x=210) is red
    assert int(rgba_0[80, 90, 0]) > 200 and int(rgba_0[80, 210, 0]) < 40
    assert int(rgba_h[80, 210, 0]) > 200 and int(rgba_h[80, 90, 0]) < 40


def test_cavity_aware_cut_validation_and_seam_adjustment() -> None:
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
                Point2D(x=100.0, y=0.0),
                Point2D(x=100.0, y=200.0),
                Point2D(x=0.0, y=200.0),
            ]
        ),
    )
    c2 = CellGeometry(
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
    seam = SeamPolyline(
        seam_id="seam-C01-C02",
        cell_a="C01",
        cell_b="C02",
        points=[Point2D(x=100.0, y=0.0), Point2D(x=100.0, y=200.0)],
    )

    # 1. Clean cavities well away from x=100 -> PASS
    cav_clean_1 = Polygon2D(
        points=[
            Point2D(x=20, y=60),
            Point2D(x=70, y=60),
            Point2D(x=70, y=140),
            Point2D(x=20, y=140),
        ]
    )
    cav_clean_2 = Polygon2D(
        points=[
            Point2D(x=130, y=60),
            Point2D(x=180, y=60),
            Point2D(x=180, y=140),
            Point2D(x=130, y=140),
        ]
    )
    v_ok = validate_partition_topology(
        [c1, c2], [seam], outline, revision=rev, cavity_polygons=[cav_clean_1, cav_clean_2]
    )
    assert v_ok.valid is True
    assert v_ok.cavity_cut_violations == []

    # 2. Cavity crossing x=100 -> MUST FAIL with cavity_cut_violations!
    cav_cut_1 = Polygon2D(
        points=[
            Point2D(x=65, y=60),
            Point2D(x=115, y=60),
            Point2D(x=115, y=140),
            Point2D(x=65, y=140),
        ]
    )
    cav_right = Polygon2D(
        points=[
            Point2D(x=155, y=60),
            Point2D(x=190, y=60),
            Point2D(x=190, y=140),
            Point2D(x=155, y=140),
        ]
    )
    v_bad = validate_partition_topology(
        [c1, c2], [seam], outline, revision=rev, cavity_polygons=[cav_cut_1, cav_right]
    )
    assert v_bad.valid is False
    assert len(v_bad.cavity_cut_violations) == 1
    assert "seam-C01-C02" in v_bad.cavity_cut_violations[0]

    # Adjuster shifts seam into safe channel [115..155] cleanly!
    adj = adjust_seams_away_from_cavities([c1, c2], [seam], [cav_cut_1, cav_right], outline)
    assert adj["feasible"] is True
    assert adj["adjusted"] is True
    v_fixed = validate_partition_topology(
        adj["cells"], adj["seams"], outline, revision=rev, cavity_polygons=[cav_cut_1, cav_right]
    )
    assert v_fixed.valid is True
    assert v_fixed.cavity_cut_violations == []

    # 3. Physically impossible single cavity spanning x=40..160 -> honestly reports infeasible!
    cav_giant = Polygon2D(
        points=[
            Point2D(x=40, y=60),
            Point2D(x=160, y=60),
            Point2D(x=160, y=140),
            Point2D(x=40, y=140),
        ]
    )
    adj_inf = adjust_seams_away_from_cavities([c1, c2], [seam], [cav_giant], outline)
    assert adj_inf["feasible"] is False
    assert "seam-C01-C02" in adj_inf["infeasible_seams"]


# ---------------------------------------------------------------------------
# Stage 5B: Rim-supported contour refinement & D4 orientation ranking
# ---------------------------------------------------------------------------
def test_glare_protrusion_clipped_and_raw_contour_preserved() -> None:
    # Build a synthetic 2x2 knurled silver strip with 4 circular white domes,
    # where the top-left dome has an artificial bright outward glare wing.
    img = _make_knurled_foil_strip(480, 600, (60, 60, 360, 480))
    for cx, cy in ((160, 190), (320, 190), (160, 400), (320, 400)):
        _draw_pocket_dome(img, cx, cy, 46, 46)

    # Inject a bright glare wing extending left/up out of top-left pocket
    wing = np.array([[120, 152], [86, 108], [152, 104], [160, 148]], dtype=np.int32)
    cv2.fillPoly(img, [wing], (248, 248, 248))

    quad = StripQuadProposal(
        found=True,
        corners_tl_tr_br_bl=[(60.0, 60.0), (420.0, 60.0), (420.0, 540.0), (60.0, 540.0)],
        bbox_xywh=(60, 60, 360, 480),
        mask=np.zeros((600, 480), dtype=np.uint8),
    )
    quad.mask[60:540, 60:420] = 255
    res = detect_pocket_proposals(img, strip_quad=quad)
    assert len(res.proposals) == 4

    for p in res.proposals:
        assert len(p.raw_contour_points_front_px) >= 3
        assert len(p.raw_contour_points_norm) >= 3
        assert 0.0 < p.contour_confidence <= 1.0
        assert 0.0 <= p.contour_disagreement_iou <= 1.0

    p_tl = min(res.proposals, key=lambda p: p.u_norm + p.v_norm)
    assert p_tl.glare_protrusion_clipped is True
    assert p_tl.contour_refinement_method == "rim_gradient_glare_clip"
    assert p_tl.contour_disagreement_iou < 0.985


def test_irregular_standalone_cavity_not_blindly_flattened() -> None:
    # Single L-shaped/kidney cavity (n=1 < 3 siblings) must stay preserved without sibling clipping.
    img = np.full((360, 360, 3), 24, dtype=np.uint8)
    strip = np.full((280, 280, 3), 170, dtype=np.uint8)
    strip[::5, ::5] = (110, 110, 110)
    img[40:320, 40:320] = strip
    kidney = np.array(
        [[110, 130], [210, 120], [240, 165], [220, 230], [150, 235], [105, 195]],
        dtype=np.int32,
    )
    cv2.polylines(img, [kidney], True, (95, 95, 95), 3)
    cv2.fillPoly(img, [kidney], (242, 242, 240))

    quad = StripQuadProposal(
        found=True,
        corners_tl_tr_br_bl=[(40.0, 40.0), (320.0, 40.0), (320.0, 320.0), (40.0, 320.0)],
        bbox_xywh=(40, 40, 280, 280),
        mask=np.zeros((360, 360), dtype=np.uint8),
    )
    quad.mask[40:320, 40:320] = 255
    res = detect_pocket_proposals(img, strip_quad=quad)
    assert len(res.proposals) == 1
    p = res.proposals[0]
    assert p.glare_protrusion_clipped is False
    assert p.contour_disagreement_iou == pytest.approx(1.0, abs=1e-6)
    assert p.contour_refinement_method == "raw_rim_verified"


def test_rank_front_to_foil_orientations_aspect_and_symmetry_honesty() -> None:
    # Portrait front (300x500) vs landscape foil (500x300) -> 90deg family MUST beat 0/180/h/v
    front_p = np.full((600, 400, 3), 200, dtype=np.uint8)
    foil_l = np.full((400, 600, 3), 210, dtype=np.uint8)
    fq_p = [(50.0, 50.0), (350.0, 50.0), (350.0, 550.0), (50.0, 550.0)]
    bq_l = [(50.0, 50.0), (550.0, 50.0), (550.0, 350.0), (50.0, 350.0)]
    sym_pockets = [
        PocketProposal(
            pocket_id=f"P0{i}",
            x_front_px=u * 300.0 + 50.0,
            y_front_px=v * 500.0 + 50.0,
            u_norm=u,
            v_norm=v,
            rx_norm=0.10,
            ry_norm=0.08,
            angle_deg=0.0,
            confidence=0.9,
            source="multi_cue_cv",
        )
        for i, (u, v) in enumerate(
            [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)], start=1
        )
    ]
    ranking = rank_front_to_foil_orientations(front_p, fq_p, foil_l, bq_l, sym_pockets)
    assert len(ranking.candidates) == 8
    assert ranking.recommended_transform in ("90deg", "270deg", "h_flip_90deg", "v_flip_90deg")
    # Score order strictly non-increasing
    scores = [c.total_score for c in ranking.candidates]
    assert scores == sorted(scores, reverse=True)
    # Symmetric 2x2 pocket layout must disclose equivalence & ambiguity honestly
    assert ranking.requires_user_choice is True
    assert ranking.ambiguous is True
    assert len(ranking.equivalent_transforms) >= 2
    assert ranking.symmetry_explanation is not None


def test_build_grid_or_voronoi_partition_3x5_exact_22_seams() -> None:
    outline = Polygon2D(
        points=[
            Point2D(x=0.0, y=0.0),
            Point2D(x=500.0, y=0.0),
            Point2D(x=500.0, y=300.0),
            Point2D(x=0.0, y=300.0),
        ]
    )
    rng = np.random.default_rng(7)
    centers = [
        (50.0 + c * 100.0 + float(rng.uniform(-4.0, 4.0)), 50.0 + r * 100.0 + float(rng.uniform(-4.0, 4.0)))
        for r in range(3)
        for c in range(5)
    ]
    cells, seams = build_grid_or_voronoi_partition(centers, outline)
    assert len(cells) == 15
    assert len(seams) == 22
    for seam in seams:
        xs = [p.x for p in seam.points]
        ys = [p.y for p in seam.points]
        is_horiz = (max(ys) - min(ys)) < 1e-3
        is_vert = (max(xs) - min(xs)) < 1e-3
        assert is_horiz or is_vert, f"Expected orthogonal seam, got {seam.points}"


def test_build_grid_or_voronoi_partition_falls_back_to_voronoi_for_irregular() -> None:
    outline = Polygon2D(
        points=[
            Point2D(x=0.0, y=0.0),
            Point2D(x=300.0, y=0.0),
            Point2D(x=300.0, y=300.0),
            Point2D(x=0.0, y=300.0),
        ]
    )
    quincunx = [(75.0, 75.0), (225.0, 75.0), (150.0, 150.0), (75.0, 225.0), (225.0, 225.0)]
    cells_gv, seams_gv = build_grid_or_voronoi_partition(quincunx, outline)
    cells_v, seams_v = build_clipped_voronoi_partition(quincunx, outline)
    assert len(cells_gv) == len(cells_v) == 5
    assert len(seams_gv) == len(seams_v)


def test_extract_candidates_splits_merged_pair_by_area_and_aspect() -> None:
    mask = np.zeros((400, 600), dtype=np.uint8)
    for cx, cy in [(80, 90), (200, 90), (320, 90), (440, 90)]:
        cv2.circle(mask, (cx, cy), 34, 255, thickness=-1)
    # Pinched merged pair: aspect > 1.9, solidity < 0.90, area > 1.65 * single circle area
    cv2.circle(mask, (200, 260), 34, 255, thickness=-1)
    cv2.circle(mask, (262, 260), 34, 255, thickness=-1)
    cands = _extract_candidates_from_mask(mask, float(400 * 600), "smooth", min_dim_px=400.0)
    assert len(cands) == 6


def test_detect_pocket_proposals_colored_pvc_cue3_under_glare() -> None:
    img = np.full((380, 620, 3), (38, 42, 48), dtype=np.uint8)
    # Blue PVC web
    img[50:330, 50:570] = (32, 82, 168)
    # Warm/amber-tinted domes (high LAB chroma contrast vs blue PVC)
    for r in range(2):
        for c in range(4):
            cx = 120 + c * 125
            cy = 130 + r * 120
            cv2.ellipse(img, (cx, cy), (40, 32), 0, 0, 360, (195, 168, 120), -1)
    # Specular white glare patch on one corner
    cv2.ellipse(img, (150, 95), (60, 28), -15, 0, 360, (250, 252, 255), -1)
    res = detect_pocket_proposals(img)
    assert res.diagnostics["cue3_raw_count"] > 0
    assert len(res.proposals) >= 6


def test_propose_lattice_gaps_partial_grid_occupancy_060() -> None:
    # 9 of 15 slots in a regular 3x5 lattice (occupancy = 0.60, confidence = 0.56)
    present_slots = [
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 4),
        (1, 0),
        (1, 2),
        (1, 3),
        (2, 1),
        (2, 4),
    ]
    proposals = [
        PocketProposal(
            pocket_id=f"P{idx:02d}",
            x_front_px=float((0.1 + 0.2 * ci) * 500.0),
            y_front_px=float((0.2 + 0.3 * ri) * 300.0),
            u_norm=0.1 + 0.2 * ci,
            v_norm=0.2 + 0.3 * ri,
            rx_norm=0.06,
            ry_norm=0.08,
            angle_deg=0.0,
            confidence=0.56,
            source="smooth_interior_cue",
        )
        for idx, (ri, ci) in enumerate(present_slots, start=1)
    ]
    gaps, diag = _propose_lattice_gaps(proposals, np.eye(3, dtype=np.float32), 500, 300)
    assert diag["regular_lattice_detected"] is True
    assert diag["occupancy"] == pytest.approx(0.60, abs=1e-4)
    assert len(gaps) == 6
    assert all(g.ambiguous is True and g.confirmed is False for g in gaps)


def test_build_grid_or_voronoi_partition_prunes_outlier_and_sets_row_col() -> None:
    outline = Polygon2D(
        points=[
            Point2D(x=0.0, y=0.0),
            Point2D(x=500.0, y=0.0),
            Point2D(x=500.0, y=300.0),
            Point2D(x=0.0, y=300.0),
        ]
    )
    rng = np.random.default_rng(19)
    centers = [
        (
            50.0 + c * 100.0 + float(rng.uniform(-3.0, 3.0)),
            50.0 + r * 100.0 + float(rng.uniform(-3.0, 3.0)),
        )
        for r in range(3)
        for c in range(5)
    ]
    # Add 1 spurious off-grid blob sitting > 0.30 * pitch from all 15 regular lattice nodes
    centers.append((198.0, 102.0))

    cells, seams = build_grid_or_voronoi_partition(centers, outline)
    assert len(cells) == 15
    assert len(seams) == 22
    assert {(c.row, c.col) for c in cells} == {(r, c) for r in range(3) for c in range(5)}
    for seam in seams:
        xs = [p.x for p in seam.points]
        ys = [p.y for p in seam.points]
        assert (max(ys) - min(ys)) < 1e-3 or (max(xs) - min(xs)) < 1e-3

