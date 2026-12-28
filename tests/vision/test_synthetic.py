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
from shapely.geometry import Polygon as ShapelyPolygon

from backend.vision.synthetic import (
    _bounds_to_safe_box_2d,
    render_masked_fragment,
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
