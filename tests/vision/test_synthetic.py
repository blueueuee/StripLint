"""Unit tests for deterministic synthetic blister-strip rendering and GT separation."""

from __future__ import annotations

import hashlib
import io
import json
import struct
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import GeometryCollection, MultiPolygon
from shapely.geometry import Point as ShapelyPoint
from shapely.geometry import Polygon as ShapelyPolygon

from backend.vision.errors import VisualTestError
from backend.vision.synthetic import (
    _bounds_to_safe_box_2d,
    render_masked_fragment,
    render_retained_geometry_fragment,
    render_synthetic_strip,
)
from backend.vision.types import SyntheticCondition
from shared.schemas.digest import compute_canonical_digest
from shared.schemas.enums import (
    EvidenceLevel,
    FieldType,
    LayerType,
    ObservationState,
    PlacementPermission,
    ReviewState,
)
from shared.schemas.fixtures.builder import build_canonical_2x5_design, build_grid_geometry
from shared.schemas.geometry import CellGeometry, Point2D, Polygon2D, StripGeometry, Transform2D
from shared.schemas.models import DesignSnapshot, Instance, SourceRevision

ALL_CONDITIONS: tuple[SyntheticCondition, ...] = (
    "clean",
    "glare",
    "blur",
    "rotation",
    "perspective",
    "combined",
    "partial_occlusion",
)


def _rect(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(
        points=[
            Point2D(x=x0, y=y0),
            Point2D(x=x1, y=y0),
            Point2D(x=x1, y=y1),
            Point2D(x=x0, y=y1),
        ]
    )


def _parse_png_chunk_types(data: bytes) -> list[str]:
    assert data.startswith(b"\x89PNG\r\n\x1a\n"), "Not a valid PNG signature"
    offset = 8
    chunks: list[str] = []
    while offset + 8 <= len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        chunk_type = data[offset + 4 : offset + 8].decode("ascii")
        chunks.append(chunk_type)
        offset += 12 + length
    return chunks


def _apply_h(transform: Transform2D, x: float, y: float) -> tuple[float, float]:
    m = np.asarray(transform.matrix, dtype=np.float64).reshape(3, 3)
    vec = m @ np.array([x, y, 1.0], dtype=np.float64)
    assert abs(vec[2]) > 1e-12
    return float(vec[0] / vec[2]), float(vec[1] / vec[2])


def _make_grid_snapshot(
    rows: int, cols: int, label: str, packet_indices: list[int]
) -> DesignSnapshot:
    geom = build_grid_geometry(rows=rows, cols=cols, cell_width_mm=20.0, cell_height_mm=20.0)
    values = {
        FieldType.NAME: "MEDTEST",
        FieldType.STRENGTH: "250 mg",
        FieldType.BATCH: "LOT T001",
        FieldType.EXPIRY: "EXP 06/2029",
    }
    instances: list[Instance] = []
    for idx in packet_indices:
        cell = geom.cells[idx]
        x0 = min(p.x for p in cell.polygon.points)
        y0 = min(p.y for p in cell.polygon.points)
        for fi, ftype in enumerate(FieldType):
            fy0 = y0 + 2.0 + fi * 4.0
            instances.append(
                Instance(
                    instance_id=f"inst-{label}-{cell.cell_id}-{ftype.value.lower()}",
                    type=ftype,
                    raw=values[ftype],
                    approved_value_ref=values[ftype],
                    semantic_group=f"pkt-{cell.cell_id}",
                    polygon=_rect(x0 + 2.0, fy0, x0 + 18.0, fy0 + 3.0),
                    layer=(
                        LayerType.VARIABLE_CODER
                        if ftype in (FieldType.BATCH, FieldType.EXPIRY)
                        else LayerType.REGISTERED_ARTWORK
                    ),
                    permission=PlacementPermission.MOVABLE,
                    observation_state=ObservationState.VISIBLE,
                    review_state=ReviewState.CONFIRMED,
                    cell_hint=cell.cell_id,
                )
            )
    width = max(p.x for p in geom.oriented_outline.points) - min(
        p.x for p in geom.oriented_outline.points
    )
    height = max(p.y for p in geom.oriented_outline.points) - min(
        p.y for p in geom.oriented_outline.points
    )
    rev = SourceRevision(
        revision_id=f"rev-{label}-v1",
        design_id=f"design-{label}",
        product_id="prod-medtest",
        source_permission="authorized_synthetic_fixture",
        artifact_digest=compute_canonical_digest({"fixture": label, "rows": rows, "cols": cols}),
        side="synthetic_flat",
        width=width,
        height=height,
        unit="mm",
        scale_evidence="declared_synthetic_mm",
        evidence_level=EvidenceLevel.DESIGN_SIMULATION,
        reviewer="test",
        timestamp=datetime(2026, 12, 28, 12, 0, tzinfo=UTC),
    )
    return DesignSnapshot(design_label=label, revision=rev, geometry=geom, instances=instances)


# ---------------------------------------------------------------------------
# Determinism & Canonical Fixtures
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("condition", ALL_CONDITIONS)
def test_render_determinism_identical_bytes_and_manifest(condition: SyntheticCondition) -> None:
    snap = build_canonical_2x5_design("CG")
    r1 = render_synthetic_strip(snap, condition=condition, seed=123, dpi=150)
    r2 = render_synthetic_strip(snap, condition=condition, seed=123, dpi=150)
    assert r1.image_bytes == r2.image_bytes
    assert r1.manifest == r2.manifest


def test_different_seed_changes_stressed_output() -> None:
    snap = build_canonical_2x5_design("CG")
    r1 = render_synthetic_strip(snap, condition="glare", seed=1, dpi=150)
    r2 = render_synthetic_strip(snap, condition="glare", seed=99, dpi=150)
    assert r1.image_bytes != r2.image_bytes
    assert r1.manifest.stress_params != r2.manifest.stress_params


@pytest.mark.parametrize(
    ("design", "expected_count"),
    [("CG", 8), ("CH", 8), ("DG", 8), ("CGJ", 12), ("BEG", 12)],
)
def test_all_five_canonical_designs_render_with_exact_repeat_counts(
    design: str, expected_count: int
) -> None:
    snap = build_canonical_2x5_design(design)
    result = render_synthetic_strip(snap, condition="clean", seed=42, dpi=300)
    assert result.mime_type == "image/png"
    assert result.manifest.design_label == design
    assert len(result.manifest.occurrences) == expected_count
    assert result.manifest.fit_mismatches == []
    assert result.manifest.clean_width_px == round(100.0 * 300 / 25.4)
    assert result.manifest.clean_height_px == round(40.0 * 300 / 25.4)
    assert result.manifest.width_px == result.manifest.clean_width_px
    assert result.manifest.height_px == result.manifest.clean_height_px
    with Image.open(io.BytesIO(result.image_bytes)) as img:
        assert img.size == (result.manifest.width_px, result.manifest.height_px)
        assert img.mode == "RGB"


# ---------------------------------------------------------------------------
# Grid-Agnostic & Irregular Geometry
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("rows", "cols", "packet_indices"),
    [(3, 4, [0, 5, 11]), (1, 4, [0, 3])],
)
def test_non_2x5_grids_render_cleanly(rows: int, cols: int, packet_indices: list[int]) -> None:
    snap = _make_grid_snapshot(rows, cols, f"{rows}x{cols}", packet_indices)
    result = render_synthetic_strip(snap, condition="clean", seed=7, dpi=200)
    assert len(result.manifest.occurrences) == len(packet_indices) * 4
    expected_w = round(cols * 20.0 * 200 / 25.4)
    expected_h = round(rows * 20.0 * 200 / 25.4)
    assert result.manifest.clean_width_px == expected_w
    assert result.manifest.clean_height_px == expected_h
    assert result.manifest.fit_mismatches == []


def test_irregular_non_grid_strip_with_nonzero_origin() -> None:
    cells = [
        CellGeometry(cell_id="P1", polygon=_rect(10.0, 5.0, 30.0, 25.0)),
        CellGeometry(cell_id="P2", polygon=_rect(30.0, 12.0, 50.0, 32.0)),
    ]
    geom = StripGeometry(
        geometry_id="irregular-2cell",
        unit="mm",
        oriented_outline=_rect(10.0, 5.0, 50.0, 32.0),
        grid_shape=None,
        cells=cells,
        neighbor_pairs=[("P1", "P2")],
    )
    inst = Instance(
        instance_id="inst-irr-1",
        type=FieldType.NAME,
        raw="APEX",
        polygon=_rect(12.0, 8.0, 28.0, 11.0),
        cell_hint="P1",
    )
    rev = SourceRevision(
        revision_id="rev-irr-1",
        design_id="design-irr",
        product_id="prod-irr",
        source_permission="authorized_synthetic_fixture",
        artifact_digest=compute_canonical_digest({"irregular": True}),
        side="synthetic_flat",
        width=40.0,
        height=27.0,
        unit="mm",
        scale_evidence="declared_synthetic_mm",
        evidence_level=EvidenceLevel.DESIGN_SIMULATION,
        reviewer="test",
        timestamp=datetime(2026, 12, 28, 12, 0, tzinfo=UTC),
    )
    snap = DesignSnapshot(design_label="IRR", revision=rev, geometry=geom, instances=[inst])
    res = render_synthetic_strip(snap, condition="rotation", seed=5, dpi=150)
    assert res.manifest.clean_width_px == round(40.0 * 150 / 25.4)
    assert res.manifest.clean_height_px == round(27.0 * 150 / 25.4)
    assert len(res.manifest.occurrences) == 1
    assert res.manifest.fit_mismatches == []


# ---------------------------------------------------------------------------
# All 7 Variants, Transforms & Safe Clamping
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("condition", ALL_CONDITIONS)
def test_all_seven_variants_valid_transforms_and_boxes(condition: SyntheticCondition) -> None:
    snap = build_canonical_2x5_design("CG")
    res = render_synthetic_strip(snap, condition=condition, seed=42, dpi=180)
    m = res.manifest

    # Image decodes and matches manifest size
    with Image.open(io.BytesIO(res.image_bytes)) as img:
        assert img.size == (m.width_px, m.height_px)

    # Forward and inverse transforms compose to identity
    fwd = np.asarray(m.forward_transform_clean_to_rendered.matrix, dtype=np.float64).reshape(3, 3)
    inv = np.asarray(m.inverse_transform_rendered_to_clean.matrix, dtype=np.float64).reshape(3, 3)
    prod = inv @ fwd
    prod /= prod[2, 2]
    assert np.allclose(prod, np.eye(3), atol=1e-5)

    assert m.stress_params.get("condition") == condition
    assert len(m.occurrences) == 8

    for occ in m.occurrences:
        assert len(occ.rendered_polygon_px.points) == len(occ.clean_polygon_px.points)
        for cp, rp in zip(occ.clean_polygon_px.points, occ.rendered_polygon_px.points, strict=True):
            tx, ty = _apply_h(m.forward_transform_clean_to_rendered, cp.x, cp.y)
            assert rp.x == pytest.approx(tx, abs=1e-3)
            assert rp.y == pytest.approx(ty, abs=1e-3)
        b = occ.rendered_box_2d
        assert 0.0 <= b.y0 < b.y1 <= 1000.0
        assert 0.0 <= b.x0 < b.x1 <= 1000.0

    if condition == "clean":
        assert np.allclose(fwd, np.eye(3), atol=1e-9)
        assert not any(o.occluded or o.stress_affected for o in m.occurrences)
    elif condition == "glare":
        assert "glare_peak_alpha" in m.stress_params
        assert m.affected_regions_px
    elif condition == "blur":
        assert float(m.stress_params["blur_sigma_px"]) > 0.0
        assert all(o.stress_affected for o in m.occurrences)
    elif condition == "rotation":
        angle = float(m.stress_params["rotation_deg"])
        assert abs(angle) >= 5.0
        assert m.width_px >= m.clean_width_px or m.height_px >= m.clean_height_px
    elif condition == "perspective":
        assert not np.allclose(fwd[2, :2], 0.0, atol=1e-9)
        assert "perspective_jitter_frac" in m.stress_params
    elif condition == "combined":
        assert abs(float(m.stress_params["rotation_deg"])) >= 1.0
        assert float(m.stress_params["blur_sigma_px"]) > 0.0
        assert "glare_peak_alpha" in m.stress_params
    elif condition == "partial_occlusion":
        assert m.affected_regions_px
        assert "occluded_count" in m.stress_params
        assert any(o.occluded and 0.0 < o.occlusion_fraction <= 1.0 for o in m.occurrences)


def test_out_of_frame_box_clamping_never_crashes() -> None:
    # Completely to the left / above frame
    b_left = _bounds_to_safe_box_2d([-200.0, -50.0], [-100.0, -20.0], width=1000, height=500)
    assert 0.0 <= b_left.x0 < b_left.x1 <= 1000.0
    assert 0.0 <= b_left.y0 < b_left.y1 <= 1000.0
    # Completely past bottom-right corner
    b_right = _bounds_to_safe_box_2d([1500.0, 2000.0], [900.0, 1200.0], width=1000, height=500)
    assert 0.0 <= b_right.x0 < b_right.x1 <= 1000.0
    assert 0.0 <= b_right.y0 < b_right.y1 <= 1000.0


def test_partially_out_of_frame_occurrence_marks_occluded_and_stress_affected() -> None:
    base = build_canonical_2x5_design("CG")
    half_clipped = base.instances[0].model_copy(
        update={
            "instance_id": "inst-half-clipped",
            "raw": "SYNTHAMOL",
            "polygon": _rect(-8.0, 2.0, 8.0, 5.0),  # 50% outside left edge (x < 0)
        }
    )
    snap = base.model_copy(update={"instances": [half_clipped]})
    res = render_synthetic_strip(snap, condition="clean", seed=42, dpi=300)

    occ = res.manifest.occurrences[0]
    assert occ.rendered_box_2d.x0 == 0.0
    assert occ.occluded is True
    assert occ.occlusion_fraction == pytest.approx(0.5, abs=0.01)
    assert occ.stress_affected is True


def test_jpeg_output_encoding() -> None:
    snap = build_canonical_2x5_design("CG")
    res = render_synthetic_strip(snap, condition="clean", seed=42, dpi=150, mime_type="image/jpeg")
    assert res.mime_type == "image/jpeg"
    assert res.image_bytes[:3] == b"\xff\xd8\xff"
    with Image.open(io.BytesIO(res.image_bytes)) as img:
        assert img.format == "JPEG"
        assert img.info.get("exif") is None


# ---------------------------------------------------------------------------
# Glyph Fit Checking (Never Silently Shrink)
# ---------------------------------------------------------------------------
def test_tiny_polygon_records_fit_mismatch_without_shrinking_or_mutating() -> None:
    base = build_canonical_2x5_design("CG")
    tiny_inst = base.instances[0].model_copy(
        update={
            "instance_id": "inst-tiny-name",
            "raw": "SYNTHAMOL",
            "polygon": _rect(2.0, 2.0, 4.0, 3.0),  # 2mm x 1mm — far too small for text
        }
    )
    orig_poly = tiny_inst.polygon.model_dump()
    snap = base.model_copy(update={"instances": [tiny_inst]})
    res = render_synthetic_strip(snap, condition="clean", seed=42, dpi=300)

    # Original snapshot polygon untouched
    assert snap.instances[0].polygon.model_dump() == orig_poly
    assert len(res.manifest.fit_mismatches) == 1
    assert "inst-tiny-name" in res.manifest.fit_mismatches[0]
    assert res.manifest.occurrences[0].fit_mismatch is not None
    assert "overflow" in res.manifest.occurrences[0].fit_mismatch.lower()


# ---------------------------------------------------------------------------
# Zero Ground-Truth Leakage into PNG Metadata
# ---------------------------------------------------------------------------
def test_zero_gt_leakage_in_png_metadata_and_chunks() -> None:
    snap = build_canonical_2x5_design("CG")
    res = render_synthetic_strip(snap, condition="clean", seed=42, dpi=150)

    chunk_types = _parse_png_chunk_types(res.image_bytes)
    forbidden = {"tEXt", "iTXt", "zTXt", "eXIf"}
    assert forbidden.isdisjoint(chunk_types), f"Found forbidden PNG metadata chunks: {chunk_types}"

    with Image.open(io.BytesIO(res.image_bytes)) as img:
        assert img.info == {}

    raw_lower = res.image_bytes.lower()
    for needle in (b"synthamol", b"sl2601", b"12/2028", b"inst-cg", b"rev-2x5"):
        assert needle not in raw_lower, f"Ground truth leaked into PNG bytes: {needle!r}"


# ---------------------------------------------------------------------------
# CP4-Ready Masked Fragment Helper
# ---------------------------------------------------------------------------
def test_render_masked_fragment_preserves_canvas_and_masks_exterior() -> None:
    snap = build_canonical_2x5_design("CG")
    neutral = (232, 235, 238)
    dpi = 150
    full = render_synthetic_strip(snap, condition="clean", seed=42, dpi=dpi)
    # Retain only cell C (x=[40..60], y=[0..20] mm)
    retained_mm = _rect(40.0, 0.0, 60.0, 20.0)
    frag_bytes = render_masked_fragment(
        snap,
        retained_mm,
        dpi=dpi,
        condition="clean",
        seed=42,
        neutral_bg=neutral,
    )

    assert {"tEXt", "iTXt", "zTXt", "eXIf"}.isdisjoint(_parse_png_chunk_types(frag_bytes))

    with (
        Image.open(io.BytesIO(full.image_bytes)) as full_img,
        Image.open(io.BytesIO(frag_bytes)) as frag_img,
    ):
        assert frag_img.size == full_img.size
        full_arr = np.asarray(full_img)
        frag_arr = np.asarray(frag_img)

    # Exterior region (cell A center) must be exact neutral_bg
    ax, ay = round(10.0 * dpi / 25.4), round(10.0 * dpi / 25.4)
    assert tuple(int(v) for v in frag_arr[ay, ax]) == neutral

    # Interior region (cell C interior) must match full clean render identically
    cx, cy = round(50.0 * dpi / 25.4), round(10.0 * dpi / 25.4)
    assert np.array_equal(
        frag_arr[cy - 5 : cy + 5, cx - 5 : cx + 5], full_arr[cy - 5 : cy + 5, cx - 5 : cx + 5]
    )


def test_render_masked_fragment_follows_rendered_transform() -> None:
    snap = build_canonical_2x5_design("CG")
    neutral = (232, 235, 238)
    dpi = 120
    full = render_synthetic_strip(snap, condition="rotation", seed=11, dpi=dpi)
    retained_mm = _rect(40.0, 0.0, 60.0, 20.0)
    frag_bytes = render_masked_fragment(
        snap,
        retained_mm,
        dpi=dpi,
        condition="rotation",
        seed=11,
        neutral_bg=neutral,
    )
    with Image.open(io.BytesIO(frag_bytes)) as frag_img:
        assert frag_img.size == (full.manifest.width_px, full.manifest.height_px)
        arr = np.asarray(frag_img)
    # Corners of the rotated frame remain neutral_bg
    assert tuple(int(v) for v in arr[0, 0]) == neutral
    # Center of retained cell C transformed into rendered coords matches unmasked image
    px_per_mm = dpi / 25.4
    rx, ry = _apply_h(
        full.manifest.forward_transform_clean_to_rendered, 50.0 * px_per_mm, 10.0 * px_per_mm
    )
    with Image.open(io.BytesIO(full.image_bytes)) as full_img:
        full_arr = np.asarray(full_img)
    assert np.array_equal(arr[int(ry), int(rx)], full_arr[int(ry), int(rx)])


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def test_cli_writes_neutral_pngs_and_separate_manifests(tmp_path: Path) -> None:
    out_dir = tmp_path / "samples"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.vision.synthetic",
            "--designs",
            "CG",
            "BEG",
            "--variants",
            "clean",
            "glare",
            "--out",
            str(out_dir),
            "--dpi",
            "120",
            "--seed",
            "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    pngs = sorted(out_dir.glob("*.png"))
    manifests = sorted((out_dir / "manifests").glob("*.json"))
    assert len(pngs) == 4
    assert len(manifests) == 4

    for png in pngs:
        lower_name = png.name.lower()
        for forbidden in ("cg", "beg", "clean", "glare", "synthamol", "batch", "expiry"):
            assert forbidden not in lower_name, f"Image filename leaked GT: {png.name}"
        assert {"tEXt", "iTXt", "zTXt", "eXIf"}.isdisjoint(_parse_png_chunk_types(png.read_bytes()))

    for manifest_path in manifests:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert payload["design_label"] in {"CG", "BEG"}
        assert payload["condition"] in {"clean", "glare"}
        assert payload["dpi"] == 120
        assert payload["seed"] == 42


# ---------------------------------------------------------------------------
# CP2 Correction A — Glyph-Accurate Ground Truth & Image Digest
# ---------------------------------------------------------------------------
def _poly_area(poly: Polygon2D) -> float:
    return ShapelyPolygon([(p.x, p.y) for p in poly.points]).area


def test_glyph_polygon_tighter_than_slot_and_contains_ink_pixels() -> None:
    snap = build_canonical_2x5_design("CG")
    res = render_synthetic_strip(snap, condition="clean", seed=42, dpi=300)
    with Image.open(io.BytesIO(res.image_bytes)) as img:
        arr = np.asarray(img.convert("L"))

    for occ in res.manifest.occurrences:
        assert occ.clean_glyph_polygon_px is not None
        assert occ.rendered_glyph_polygon_px is not None
        assert occ.rendered_glyph_box_2d is not None
        assert occ.visible_glyph_polygon_px is not None
        assert occ.glyph_occlusion_fraction == 0.0
        # Glyph box is strictly tighter than intended printable slot
        assert _poly_area(occ.rendered_glyph_polygon_px) < _poly_area(occ.rendered_polygon_px)
        # Actual dark ink pixels exist strictly inside rendered_glyph_polygon_px
        xs = [p.x for p in occ.rendered_glyph_polygon_px.points]
        ys = [p.y for p in occ.rendered_glyph_polygon_px.points]
        x0, y0 = int(np.floor(min(xs))), int(np.floor(min(ys)))
        x1, y1 = int(np.ceil(max(xs))), int(np.ceil(max(ys)))
        crop = arr[y0:y1, x0:x1]
        assert crop.size > 0
        assert int(crop.min()) < 100, f"No dark ink found inside glyph bbox for {occ.instance_id}"
        # Edge rows/cols touch real ink (tight envelope, no bloated padding)
        assert int(crop[0, :].min()) < 200
        assert int(crop[-1, :].min()) < 200
        assert int(crop[:, 0].min()) < 200
        assert int(crop[:, -1].min()) < 200


@pytest.mark.parametrize("condition", ("rotation", "perspective", "combined"))
def test_glyph_polygon_matches_forward_transform_on_geometric_variants(
    condition: SyntheticCondition,
) -> None:
    snap = build_canonical_2x5_design("CG")
    res = render_synthetic_strip(snap, condition=condition, seed=42, dpi=180)
    fwd = res.manifest.forward_transform_clean_to_rendered
    for occ in res.manifest.occurrences:
        assert occ.clean_glyph_polygon_px is not None
        assert occ.rendered_glyph_polygon_px is not None
        assert occ.rendered_glyph_box_2d is not None
        assert len(occ.rendered_glyph_polygon_px.points) == len(occ.clean_glyph_polygon_px.points)
        for cp, rp in zip(
            occ.clean_glyph_polygon_px.points, occ.rendered_glyph_polygon_px.points, strict=True
        ):
            tx, ty = _apply_h(fwd, cp.x, cp.y)
            assert rp.x == pytest.approx(tx, abs=1e-3)
            assert rp.y == pytest.approx(ty, abs=1e-3)
        b = occ.rendered_glyph_box_2d
        assert 0.0 <= b.y0 < b.y1 <= 1000.0
        assert 0.0 <= b.x0 < b.x1 <= 1000.0


def test_glare_does_not_enlarge_glyph_polygon() -> None:
    snap = build_canonical_2x5_design("CG")
    clean = render_synthetic_strip(snap, condition="clean", seed=42, dpi=200)
    glare = render_synthetic_strip(snap, condition="glare", seed=42, dpi=200)
    assert len(clean.manifest.occurrences) == len(glare.manifest.occurrences)
    for c_occ, g_occ in zip(clean.manifest.occurrences, glare.manifest.occurrences, strict=True):
        assert g_occ.rendered_glyph_polygon_px == c_occ.rendered_glyph_polygon_px
        assert g_occ.rendered_glyph_box_2d == c_occ.rendered_glyph_box_2d
        assert g_occ.visible_glyph_polygon_px == c_occ.visible_glyph_polygon_px
        assert g_occ.glyph_occlusion_fraction == 0.0


def test_partial_occlusion_shrinks_visible_glyph_only() -> None:
    snap = build_canonical_2x5_design("CG")
    clean = render_synthetic_strip(snap, condition="clean", seed=42, dpi=200)
    occ_res = render_synthetic_strip(snap, condition="partial_occlusion", seed=42, dpi=200)

    saw_partial = False
    for c_occ, o_occ in zip(clean.manifest.occurrences, occ_res.manifest.occurrences, strict=True):
        # Full original glyph envelope is unchanged by the occluder
        assert o_occ.rendered_glyph_polygon_px == c_occ.rendered_glyph_polygon_px
        assert o_occ.rendered_glyph_box_2d == c_occ.rendered_glyph_box_2d
        if o_occ.glyph_occlusion_fraction > 0.0:
            saw_partial = True
            assert o_occ.glyph_occlusion_fraction <= 1.0
            if o_occ.visible_glyph_polygon_px is not None:
                assert _poly_area(o_occ.visible_glyph_polygon_px) < _poly_area(
                    o_occ.rendered_glyph_polygon_px
                )
    assert saw_partial, "Expected at least one occurrence with glyph_occlusion_fraction > 0"


def test_partial_out_of_frame_records_absent_or_clipped_glyph() -> None:
    base = build_canonical_2x5_design("CG")
    # Place text far past left edge so zero glyph ink lands on the clean canvas
    off_inst = base.instances[0].model_copy(
        update={
            "instance_id": "inst-off-canvas",
            "raw": "SYNTHAMOL",
            "polygon": _rect(-30.0, 2.0, -14.0, 5.0),
        }
    )
    snap = base.model_copy(update={"instances": [off_inst]})
    res = render_synthetic_strip(snap, condition="clean", seed=42, dpi=200)
    occ = res.manifest.occurrences[0]
    assert occ.clean_glyph_polygon_px is None
    assert occ.rendered_glyph_polygon_px is None
    assert occ.rendered_glyph_box_2d is None
    assert occ.visible_glyph_polygon_px is None
    assert occ.glyph_occlusion_fraction == 1.0


def test_manifest_image_digest_matches_sha256() -> None:
    snap = build_canonical_2x5_design("CG")
    for condition, mime_type in (
        ("clean", "image/png"),
        ("glare", "image/png"),
        ("clean", "image/jpeg"),
    ):
        res = render_synthetic_strip(
            snap, condition=condition, seed=42, dpi=150, mime_type=mime_type
        )
        expected = hashlib.sha256(res.image_bytes).hexdigest()
        assert res.manifest.image_digest == expected


# ---------------------------------------------------------------------------
# CP4B — Complex Retained-Geometry Masking (Anti-Leakage)
# ---------------------------------------------------------------------------
def _mm_rect_sp(x0: float, y0: float, x1: float, y1: float) -> ShapelyPolygon:
    return ShapelyPolygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def test_retained_geometry_hides_removed_text_completely() -> None:
    snap = build_canonical_2x5_design("CG")
    neutral = (232, 235, 238)
    dpi = 150
    # Retain cell C only (x=[40..60], y=[0..20] mm); cell G (x=[20..40], y=[20..40]) removed
    retained = _mm_rect_sp(40.0, 0.0, 60.0, 20.0)
    png_bytes, fwd, inv, size = render_retained_geometry_fragment(
        snap, retained, dpi=dpi, condition="clean", seed=42, neutral_bg=neutral
    )
    assert {"tEXt", "iTXt", "zTXt", "eXIf"}.isdisjoint(_parse_png_chunk_types(png_bytes))
    full = render_synthetic_strip(snap, condition="clean", seed=42, dpi=dpi)
    assert size == (full.manifest.width_px, full.manifest.height_px)
    assert np.allclose(
        np.asarray(inv.matrix).reshape(3, 3) @ np.asarray(fwd.matrix).reshape(3, 3), np.eye(3)
    )

    with (
        Image.open(io.BytesIO(png_bytes)) as frag_img,
        Image.open(io.BytesIO(full.image_bytes)) as full_img,
    ):
        assert frag_img.size == full_img.size
        frag_arr = np.asarray(frag_img)
        full_arr = np.asarray(full_img)

    # Every pixel strictly outside retained cell C is exact neutral_bg
    px_per_mm = dpi / 25.4
    rx0, ry0 = round(40.0 * px_per_mm) + 2, round(0.0 * px_per_mm) + 2
    rx1, ry1 = round(60.0 * px_per_mm) - 2, round(20.0 * px_per_mm) - 2
    # Entire bottom row (contains cell G text) must be strictly neutral_bg
    bot_y = round(20.0 * px_per_mm) + 2
    assert np.all(frag_arr[bot_y:, :, :] == np.array(neutral, dtype=np.uint8))
    # Interior of retained cell C matches unmasked render identically
    assert np.array_equal(frag_arr[ry0:ry1, rx0:rx1], full_arr[ry0:ry1, rx0:rx1])


def test_retained_geometry_punches_interior_holes_to_neutral_bg() -> None:
    snap = build_canonical_2x5_design("CG")
    neutral = (232, 235, 238)
    dpi = 180
    # Whole strip with a hole directly over cell C's text region (x=[42..58], y=[2..17] mm)
    hole = [(42.0, 2.0), (58.0, 2.0), (58.0, 17.0), (42.0, 17.0)]
    retained = ShapelyPolygon([(0.0, 0.0), (100.0, 0.0), (100.0, 40.0), (0.0, 40.0)], holes=[hole])
    png_bytes, _, _, _ = render_retained_geometry_fragment(
        snap, retained, dpi=dpi, condition="clean", seed=42, neutral_bg=neutral
    )
    px_per_mm = dpi / 25.4
    hx0, hy0 = round(42.0 * px_per_mm) + 2, round(2.0 * px_per_mm) + 2
    hx1, hy1 = round(58.0 * px_per_mm) - 2, round(17.0 * px_per_mm) - 2
    with Image.open(io.BytesIO(png_bytes)) as img:
        arr = np.asarray(img)
    assert np.all(arr[hy0:hy1, hx0:hx1] == np.array(neutral, dtype=np.uint8))
    # Cell G (outside the hole) still renders dark ink text
    gx0, gy0 = round(22.0 * px_per_mm), round(22.0 * px_per_mm)
    gx1, gy1 = round(38.0 * px_per_mm), round(38.0 * px_per_mm)
    assert int(arr[gy0:gy1, gx0:gx1].min()) < 100


def test_retained_geometry_multipolygon_and_collection_preserve_regions_hide_gap() -> None:
    snap = build_canonical_2x5_design("CG")
    neutral = (232, 235, 238)
    dpi = 150
    cell_a = _mm_rect_sp(0.0, 0.0, 20.0, 20.0)
    cell_c = _mm_rect_sp(40.0, 0.0, 60.0, 20.0)
    # Include a non-polygonal Point inside GeometryCollection to verify ignored cleanly
    retained = GeometryCollection([MultiPolygon([cell_a, cell_c]), ShapelyPoint(30.0, 10.0)])
    png_bytes, _, _, _ = render_retained_geometry_fragment(
        snap, retained, dpi=dpi, condition="clean", seed=42, neutral_bg=neutral
    )
    px_per_mm = dpi / 25.4
    with Image.open(io.BytesIO(png_bytes)) as img:
        arr = np.asarray(img)
    # Gap (cell B: x=[20..40], y=[0..20]) is strictly neutral_bg
    bx0, bx1 = round(20.0 * px_per_mm) + 2, round(40.0 * px_per_mm) - 2
    by1 = round(20.0 * px_per_mm) - 2
    assert np.all(arr[2:by1, bx0:bx1] == np.array(neutral, dtype=np.uint8))
    # Cell C retains dark ink text
    cx0, cx1 = round(42.0 * px_per_mm), round(58.0 * px_per_mm)
    assert int(arr[2:by1, cx0:cx1].min()) < 100


def test_retained_geometry_empty_polygon_returns_solid_neutral_canvas() -> None:
    snap = build_canonical_2x5_design("CG")
    neutral = (232, 235, 238)
    dpi = 150
    full = render_synthetic_strip(snap, condition="clean", seed=42, dpi=dpi)
    png_bytes, _, _, size = render_retained_geometry_fragment(
        snap, ShapelyPolygon(), dpi=dpi, condition="clean", seed=42, neutral_bg=neutral
    )
    assert size == (full.manifest.width_px, full.manifest.height_px)
    with Image.open(io.BytesIO(png_bytes)) as img:
        assert img.size == size
        arr = np.asarray(img)
    assert np.all(arr == np.array(neutral, dtype=np.uint8))


@pytest.mark.parametrize("condition", ("blur", "glare"))
def test_retained_geometry_no_bleed_under_blur_and_glare(condition: SyntheticCondition) -> None:
    snap = build_canonical_2x5_design("CG")
    neutral = (232, 235, 238)
    dpi = 150
    # Retain only cell C; adjacent cell G right below seam y=20 mm must never bleed upward
    retained = _mm_rect_sp(40.0, 0.0, 60.0, 20.0)
    png_bytes, _, _, _ = render_retained_geometry_fragment(
        snap, retained, dpi=dpi, condition=condition, seed=42, neutral_bg=neutral
    )
    px_per_mm = dpi / 25.4
    seam_y = round(20.0 * px_per_mm)
    with Image.open(io.BytesIO(png_bytes)) as img:
        arr = np.asarray(img)
    # Entire excluded bottom strip stays strictly exact neutral_bg
    assert np.all(arr[seam_y + 2 :, :, :] == np.array(neutral, dtype=np.uint8))
    # Left excluded region (cells A, B) stays strictly exact neutral_bg
    left_x = round(40.0 * px_per_mm) - 2
    assert np.all(arr[:, :left_x, :] == np.array(neutral, dtype=np.uint8))


def test_retained_geometry_physical_scale_never_stretched() -> None:
    snap = build_canonical_2x5_design("CG")
    dpi = 200
    full = render_synthetic_strip(snap, condition="clean", seed=42, dpi=dpi)
    tiny_retained = _mm_rect_sp(45.0, 2.0, 55.0, 8.0)  # tiny 10x6 mm slice
    png_bytes, _, _, size = render_retained_geometry_fragment(
        snap, tiny_retained, dpi=dpi, condition="clean", seed=42
    )
    assert size == (round(100.0 * dpi / 25.4), round(40.0 * dpi / 25.4))
    assert size == (full.manifest.width_px, full.manifest.height_px)
    with Image.open(io.BytesIO(png_bytes)) as img:
        assert img.size == size


@pytest.mark.parametrize("condition", ("rotation", "perspective"))
def test_retained_geometry_mask_alignment_under_warp(condition: SyntheticCondition) -> None:
    snap = build_canonical_2x5_design("CG")
    neutral = (232, 235, 238)
    dpi = 150
    retained = _mm_rect_sp(40.0, 0.0, 60.0, 20.0)
    full = render_synthetic_strip(snap, condition=condition, seed=17, dpi=dpi)
    png_bytes, fwd, _, size = render_retained_geometry_fragment(
        snap, retained, dpi=dpi, condition=condition, seed=17, neutral_bg=neutral
    )
    assert size == (full.manifest.width_px, full.manifest.height_px)
    px_per_mm = dpi / 25.4
    # Transformed center of excluded cell G must be exact neutral_bg
    gx, gy = _apply_h(fwd, 30.0 * px_per_mm, 30.0 * px_per_mm)
    # Transformed center of retained cell C must match full render's foreground region
    cx, cy = _apply_h(fwd, 50.0 * px_per_mm, 10.0 * px_per_mm)
    with (
        Image.open(io.BytesIO(png_bytes)) as frag_img,
        Image.open(io.BytesIO(full.image_bytes)) as full_img,
    ):
        frag_arr = np.asarray(frag_img)
        full_arr = np.asarray(full_img)
    assert tuple(int(v) for v in frag_arr[int(gy), int(gx)]) == neutral
    # Sample a small interior patch far from edges — matches unmasked warp
    assert np.allclose(
        frag_arr[int(cy) - 4 : int(cy) + 4, int(cx) - 4 : int(cx) + 4].astype(np.float32),
        full_arr[int(cy) - 4 : int(cy) + 4, int(cx) - 4 : int(cx) + 4].astype(np.float32),
        atol=2.0,
    )


def test_retained_geometry_excludes_cutting_loss_band() -> None:
    snap = build_canonical_2x5_design("CG")
    neutral = (232, 235, 238)
    dpi = 200
    # Two adjacent cells C and D separated by a 2.0 mm cutting loss band (x=[59..61] mm)
    left = _mm_rect_sp(40.0, 0.0, 59.0, 20.0)
    right = _mm_rect_sp(61.0, 0.0, 80.0, 20.0)
    retained = MultiPolygon([left, right])
    png_bytes, _, _, _ = render_retained_geometry_fragment(
        snap, retained, dpi=dpi, condition="clean", seed=42, neutral_bg=neutral
    )
    px_per_mm = dpi / 25.4
    band_x0 = round(59.0 * px_per_mm) + 1
    band_x1 = round(61.0 * px_per_mm) - 1
    with Image.open(io.BytesIO(png_bytes)) as img:
        arr = np.asarray(img)
    assert band_x1 > band_x0
    assert np.all(arr[:, band_x0:band_x1, :] == np.array(neutral, dtype=np.uint8))


@pytest.mark.parametrize("bad_unit", ("px", "normalized"))
def test_retained_geometry_rejects_uncalibrated_units(bad_unit: str) -> None:
    snap = build_canonical_2x5_design("CG")
    bad_geom = snap.geometry.model_copy(update={"unit": bad_unit})
    bad_snap = snap.model_copy(update={"geometry": bad_geom})
    with pytest.raises(VisualTestError, match="mm|um"):
        render_retained_geometry_fragment(bad_snap, _mm_rect_sp(0.0, 0.0, 20.0, 20.0), dpi=300)


def test_retained_geometry_multipolygon_island_inside_hole_preserved() -> None:
    snap = build_canonical_2x5_design("CG")
    neutral = (232, 235, 238)
    dpi = 180
    # Outer strip with a hole covering cell C (x=[38..62], y=[0..22] mm), plus an island
    # placed INSIDE that hole over cell C's text (x=[42..58], y=[2..17] mm).
    # Put island FIRST so naive sequential fillPoly would erase it when punching the hole.
    hole = [(38.0, 0.0), (62.0, 0.0), (62.0, 22.0), (38.0, 22.0)]
    outer_with_hole = ShapelyPolygon(
        [(0.0, 0.0), (100.0, 0.0), (100.0, 40.0), (0.0, 40.0)],
        holes=[hole],
    )
    island = _mm_rect_sp(42.0, 2.0, 58.0, 17.0)
    retained = MultiPolygon([island, outer_with_hole])

    png_bytes, _, _, _ = render_retained_geometry_fragment(
        snap, retained, dpi=dpi, condition="clean", seed=42, neutral_bg=neutral
    )
    px_per_mm = dpi / 25.4
    with Image.open(io.BytesIO(png_bytes)) as img:
        arr = np.asarray(img)

    # Island pixels over cell C text MUST be preserved (contains dark ink, non-neutral)
    ix0, iy0 = round(42.0 * px_per_mm) + 2, round(2.0 * px_per_mm) + 2
    ix1, iy1 = round(58.0 * px_per_mm) - 2, round(17.0 * px_per_mm) - 2
    island_crop = arr[iy0:iy1, ix0:ix1]
    assert int(island_crop.min()) < 100
    assert not np.all(island_crop == np.array(neutral, dtype=np.uint8))

    # Surrounding hole moat (x=[39..41], y=[4..16] mm) MUST be strictly neutral_bg
    mx0, mx1 = round(39.0 * px_per_mm), round(41.0 * px_per_mm)
    my0, my1 = round(4.0 * px_per_mm), round(16.0 * px_per_mm)
    assert np.all(arr[my0:my1, mx0:mx1] == np.array(neutral, dtype=np.uint8))
