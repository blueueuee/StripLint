"""FastAPI localhost server powering the standalone StripLint Stage 5 engineering workbench.

Connects directly to real ``backend.vision.*`` and ``backend.engine.*`` functions without
modifying ``backend/api/`` or ``frontend/``. Strictly offline: ZERO Gemini API calls,
ZERO ``.env`` reads, ZERO hardcoded solver solutions.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from backend.engine.audit import resolve_primary_events_and_weights, run_audit
from backend.engine.verifier import VerificationDiscrepancyError
from backend.vision.errors import CoordinateMappingError, RectificationError, ReviewerWorkflowError
from backend.vision.ingestion import ingest_image_bytes
from backend.vision.ocr_evidence import (
    extract_partial_ocr_evidence,
    generate_deterministic_crop_previews,
)
from backend.vision.pocket_geometry import (
    DIHEDRAL_TRANSFORMS,
    DihedralTransform,
    PocketProposal,
    adjust_seams_away_from_cavities,
    build_clipped_voronoi_partition,
    detect_pocket_proposals,
    detect_strip_quad,
    project_pockets_to_foil,
    validate_partition_topology,
    warp_front_to_foil_overlay,
)
from backend.vision.redesign_simulation import (
    FieldTemplateAssumptions,
    HypotheticalRedesignAssumptions,
    build_canonical_synthetic_simulation,
    build_design_simulation_snapshot,
    compare_fragment_before_after,
    run_redesign_optimization,
)
from backend.vision.reviewer_workflow import (
    ConfirmedDesignHandoff,
    ReviewerConfirmationBundle,
    compute_foil_corners_digest,
    run_confirmed_offline_audit,
    validate_and_apply_reviewer_confirmation,
)
from shared.schemas.api import AuditRequest, ExtractResponse
from shared.schemas.geometry import Point2D, Polygon2D
from shared.schemas.models import AuditPlan, DesignSnapshot, SourceRevision

REPO_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLES_DIR = REPO_ROOT / "tmp" / "real_samples"
STAGE4_LIVE_DIR = REPO_ROOT / "tmp" / "real_results_stage4" / "live_runs"
STAGE5_DIR = REPO_ROOT / "tmp" / "real_results_stage5"
REVIEWS_DIR = STAGE5_DIR / "reviews"
EXPORTS_DIR = STAGE5_DIR / "exports"

REAL_STRIP_FILES: dict[str, dict[str, str]] = {
    "strip01": {
        "label": "Strip 01 — Dolo-650 (15 pockets)",
        "foil": "strip01_foil.jpg",
        "front": "strip01_front.jpg",
        "ruler": "strip01_ruler.jpg",
    },
    "strip02": {
        "label": "Strip 02 — Azimax-500 (5 pockets, irregular)",
        "foil": "strip02_foil.jpg",
        "front": "strip02_front.jpg",
        "ruler": "strip02_ruler.jpg",
    },
    "strip03": {
        "label": "Strip 03 — Diamox-250 (15 pockets)",
        "foil": "strip03_foil.png",
        "front": "strip03_front.jpg",
        "ruler": "strip03_ruler.jpg",
    },
    "strip04": {
        "label": "Strip 04 — Vertiron (25 pockets, PII HOLD)",
        "foil": "strip04_foil.jpg",
        "front": "strip04_front.jpg",
        "ruler": "strip04_ruler.jpg",
    },
}

SYNTH_SAMPLES: dict[str, dict[str, str]] = {
    "synth_cg": {"label": "Synthetic 2x5 Baseline (CG)", "preset": "CG"},
    "synth_ab": {"label": "Synthetic 2x5 Suboptimal (AB)", "preset": "AB"},
}

DEFAULT_D4_BY_STRIP: dict[str, DihedralTransform] = {
    "strip01": "h_flip",
    "strip02": "h_flip",
    "strip03": "h_flip_90deg",
    "strip04": "h_flip",
}

PREVIEW_VARIANTS = frozenset(
    {
        "original",
        "oriented_magnified",
        "oriented_magnified_alt",
        "clahe_contrast",
        "sharpened",
        "grayscale",
        "adaptive_threshold",
    }
)

app = FastAPI(title="StripLint Stage 5 Local Engineering Workbench", docs_url="/api/docs")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory cache of last optimization run per sample for fast interactive fragment comparison.
_LAST_OPT_CACHE: dict[str, dict[str, Any]] = {}
_REAL_DETECTION_CACHE: dict[str, dict[str, Any]] = {}
_RGB_CACHE: dict[Path, np.ndarray] = {}


def _load_rgb(path: Path) -> np.ndarray:
    cached = _RGB_CACHE.get(path)
    if cached is not None:
        return cached
    with Image.open(path) as img:
        arr = np.asarray(ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8)
    _RGB_CACHE[path] = arr
    return arr


def _encode_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _load_cached_extract(strip_id: str) -> tuple[ExtractResponse | None, dict | None, dict | None]:
    strip_dir = STAGE4_LIVE_DIR / strip_id
    ext_path = strip_dir / "extraction.json"
    if not ext_path.exists():
        return None, None, None
    raw = json.loads(ext_path.read_text(encoding="utf-8"))
    if raw.get("status") == "EXCLUDED_PENDING_PII_CONFIRMATION":
        return None, None, None
    ext = ExtractResponse.model_validate(raw)
    p1_path = strip_dir / "pass1_extraction.json"
    trace_path = strip_dir / "call_trace.json"
    p1 = json.loads(p1_path.read_text(encoding="utf-8")) if p1_path.exists() else None
    tr = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else None
    return ext, p1, tr


def _rectified_dims_from_corners(corners: list[list[float]]) -> tuple[int, int]:
    pts = [(float(p[0]), float(p[1])) for p in corners]
    top_w = float(np.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]))
    bot_w = float(np.hypot(pts[2][0] - pts[3][0], pts[2][1] - pts[3][1]))
    left_h = float(np.hypot(pts[3][0] - pts[0][0], pts[3][1] - pts[0][1]))
    right_h = float(np.hypot(pts[2][0] - pts[1][0], pts[2][1] - pts[1][1]))
    return max(2, round(max(top_w, bot_w))), max(2, round(max(left_h, right_h)))


def _find_out_of_quad_instances(
    ext: ExtractResponse | None, foil_corners: list[list[float]]
) -> list[dict[str, Any]]:
    """Flag extracted instances whose polygons fall outside the current foil quad bounds."""
    if ext is None or not ext.instances or len(foil_corners) != 4:
        return []
    wr, hr = _rectified_dims_from_corners(foil_corners)
    src = np.asarray(foil_corners, dtype=np.float64)
    dst = np.asarray([[0.0, 0.0], [float(wr), 0.0], [float(wr), float(hr)], [0.0, float(hr)]])
    h_mat, _ = cv2.findHomography(src, dst, method=0)
    if h_mat is None:
        return []
    tol = 1.0
    out: list[dict[str, Any]] = []
    for inst in ext.instances:
        pts = np.asarray([[[p.x, p.y] for p in inst.polygon.points]], dtype=np.float64)
        warped = cv2.perspectiveTransform(pts, h_mat)[0]
        xs, ys = warped[:, 0], warped[:, 1]
        if xs.min() < -tol or ys.min() < -tol or xs.max() > wr + tol or ys.max() > hr + tol:
            out.append(
                {
                    "instance_id": inst.instance_id,
                    "type": inst.type.value,
                    "raw": inst.raw,
                    "rect_bbox": [
                        round(float(xs.min()), 1),
                        round(float(ys.min()), 1),
                        round(float(xs.max()), 1),
                        round(float(ys.max()), 1),
                    ],
                    "rect_size": [wr, hr],
                }
            )
    return out


def _serialize_extract_with_digest(ext: ExtractResponse | None) -> dict[str, Any] | None:
    if ext is None:
        return None
    d = ext.model_dump(mode="json")
    d["revision"]["revision_digest"] = ext.revision.revision_digest
    return d


def _detect_real_strip_bundle(strip_id: str) -> dict[str, Any]:
    cached = _REAL_DETECTION_CACHE.get(strip_id)
    if cached is not None:
        return cached
    meta = REAL_STRIP_FILES[strip_id]
    foil_path = SAMPLES_DIR / meta["foil"]
    front_path = SAMPLES_DIR / meta["front"]
    if not foil_path.exists() or not front_path.exists():
        raise HTTPException(status_code=404, detail=f"Missing local sample photos for {strip_id}")

    foil_rgb = _load_rgb(foil_path)
    front_rgb = _load_rgb(front_path)
    foil_quad = detect_strip_quad(foil_rgb)
    front_quad = detect_strip_quad(front_rgb)
    pockets_res = detect_pocket_proposals(front_rgb, front_quad)
    ext, p1, tr = _load_cached_extract(strip_id)
    ocr_ev = (
        [
            e.model_dump(mode="json")
            for e in extract_partial_ocr_evidence(ext, pass1_extract=p1, call_trace=tr)
        ]
        if ext is not None
        else []
    )
    foil_corners = [[round(x, 2), round(y, 2)] for x, y in foil_quad.corners_tl_tr_br_bl]
    front_corners = [[round(x, 2), round(y, 2)] for x, y in front_quad.corners_tl_tr_br_bl]
    d4_default = DEFAULT_D4_BY_STRIP[strip_id]
    proj, reg = project_pockets_to_foil(
        pockets_res.proposals,
        (front_rgb.shape[1], front_rgb.shape[0]),
        [(c[0], c[1]) for c in foil_corners],
        d4_default,
    )
    wr, hr = _rectified_dims_from_corners(foil_corners)
    outline = Polygon2D(
        points=[
            Point2D(x=0.0, y=0.0),
            Point2D(x=float(wr), y=0.0),
            Point2D(x=float(wr), y=float(hr)),
            Point2D(x=0.0, y=float(hr)),
        ]
    )
    centers_rect = [tuple(item["center_foil_rectified_px"]) for item in proj]
    cells, seams = build_clipped_voronoi_partition(centers_rect, outline)
    cavity_polys = [Polygon2D.model_validate(item["polygon_foil_rectified"]) for item in proj]
    dummy_rev = SourceRevision(
        revision_id=f"rev-preview-{strip_id}",
        design_id=strip_id,
        product_id=strip_id,
        source_permission="authorized_buildathon_real_photo_eval",
        artifact_digest="preview00000000",
        side="foil_back",
        width=float(wr),
        height=float(hr),
        unit="px",
        scale_evidence="uncalibrated_rectified_pixels",
        reviewer="workbench_preview",
    )
    topo = validate_partition_topology(
        cells,
        seams,
        outline,
        revision=dummy_rev,
        pocket_centers_xy=centers_rect,
        cavity_polygons=cavity_polys,
    )
    bundle = {
        "sample_id": strip_id,
        "kind": "real_photo",
        "label": meta["label"],
        "cloud_status": "stage4_live_extracted"
        if ext is not None
        else "EXCLUDED_PENDING_PII_CONFIRMATION",
        "foil_size_px": [int(foil_rgb.shape[1]), int(foil_rgb.shape[0])],
        "front_size_px": [int(front_rgb.shape[1]), int(front_rgb.shape[0])],
        "rectified_size_px": [wr, hr],
        "foil_quad": {
            "corners_tl_tr_br_bl_px": foil_corners,
            "physical_outline_px": [
                [round(x, 1), round(y, 1)] for x, y in foil_quad.physical_outline_px
            ],
            "touches_image_border": foil_quad.touches_image_border,
            "border_contact_edges": foil_quad.border_contact_edges,
            "cropped_review_required": foil_quad.cropped_review_required,
            "boundary_source": foil_quad.boundary_source,
            "quality_diagnostics": foil_quad.quality_diagnostics,
            "applied_foil_corners_digest": compute_foil_corners_digest(foil_corners),
        },
        "front_quad": {
            "corners_tl_tr_br_bl_px": front_corners,
            "physical_outline_px": [
                [round(x, 1), round(y, 1)] for x, y in front_quad.physical_outline_px
            ],
            "touches_image_border": front_quad.touches_image_border,
            "border_contact_edges": front_quad.border_contact_edges,
            "cropped_review_required": front_quad.cropped_review_required,
            "boundary_source": front_quad.boundary_source,
            "quality_diagnostics": front_quad.quality_diagnostics,
        },
        "pockets": [p.model_dump(mode="json") for p in pockets_res.proposals],
        "pocket_diagnostics": pockets_res.diagnostics,
        "default_transform": d4_default,
        "d4_transforms": list(DIHEDRAL_TRANSFORMS),
        "projected_cavities": proj,
        "registration_validation": reg.model_dump(mode="json"),
        "outline_polygon": outline.model_dump(mode="json"),
        "cells": [c.model_dump(mode="json") for c in cells],
        "seam_polylines": [s.model_dump(mode="json") for s in seams],
        "topology_validation": topo.model_dump(mode="json"),
        "extraction": _serialize_extract_with_digest(ext),
        "ocr_evidence": ocr_ev,
        "out_of_quad_instances": _find_out_of_quad_instances(ext, foil_corners),
    }
    _REAL_DETECTION_CACHE[strip_id] = bundle
    return bundle


# ---------------------------------------------------------------------------
# Request DTOs
# ---------------------------------------------------------------------------
class ProjectRequest(BaseModel):
    front_size_px: list[int]
    foil_corners_tl_tr_br_bl_px: list[list[float]]
    transform: DihedralTransform
    pockets: list[PocketProposal]
    adjust_cavities: bool = False
    sample_id: str | None = None


class SaveReviewRequest(BaseModel):
    review_state: dict[str, Any]


class RealAuditRequest(BaseModel):
    bundle: dict[str, Any]


class OptimizeApiRequest(BaseModel):
    mode: Literal["fixed_budget", "additional_budget", "min_budget_target"] = "additional_budget"
    granularity: Literal["grouped_packets", "independent_fields"] = "grouped_packets"
    extra_copies: int = Field(default=1, ge=0, le=10)
    extra_area_mm2: float | None = Field(default=None, gt=0.0)
    target_joint_fraction: float | None = Field(default=None, gt=0.0, le=1.0)
    allow_relocation: bool = True
    protect_floors: bool = True
    fixed_sites_only: bool = False
    # For real-photo hypothetical DESIGN_SIMULATION:
    bundle: dict[str, Any] | None = None
    assumptions: dict[str, Any] | None = None


class FragmentCompareRequest(BaseModel):
    outgoing_cells: list[str]
    scenario_id: str | None = None


class ExportReportRequest(BaseModel):
    payload: dict[str, Any]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "mode": "offline_local_workbench", "gemini_calls_made": 0}


@app.get("/api/samples")
def list_samples() -> dict[str, Any]:
    items = []
    for sid, meta in SYNTH_SAMPLES.items():
        items.append(
            {
                "sample_id": sid,
                "kind": "synthetic",
                "label": meta["label"],
                "cloud_status": "synthetic_calibrated",
            }
        )
    for sid, meta in REAL_STRIP_FILES.items():
        ext, _, _ = _load_cached_extract(sid)
        items.append(
            {
                "sample_id": sid,
                "kind": "real_photo",
                "label": meta["label"],
                "cloud_status": "stage4_live_extracted"
                if ext is not None
                else "EXCLUDED_PENDING_PII_CONFIRMATION",
            }
        )
    return {"samples": items, "gemini_calls_budget_remaining": 0}


@app.get("/api/samples/{sample_id}")
def get_sample(sample_id: str) -> dict[str, Any]:
    if sample_id in SYNTH_SAMPLES:
        preset = SYNTH_SAMPLES[sample_id]["preset"]
        sim = build_canonical_synthetic_simulation(preset=preset, granularity="grouped_packets")  # type: ignore[arg-type]
        events, _, _ = resolve_primary_events_and_weights(sim.snapshot.geometry, sim.plan)
        aud = run_audit(
            AuditRequest(
                revision=sim.snapshot.revision,
                geometry=sim.snapshot.geometry,
                instances=sim.snapshot.instances,
                process_profile=sim.snapshot.process_profile,
                plan=sim.plan,
            )
        )
        return {
            "sample_id": sample_id,
            "kind": "synthetic",
            "label": SYNTH_SAMPLES[sample_id]["label"],
            "preset": preset,
            "evidence_level": sim.snapshot.revision.evidence_level.value,
            "snapshot": sim.snapshot.model_dump(mode="json"),
            "plan": sim.plan.model_dump(mode="json"),
            "audit_bundle": aud.bundle.model_dump(mode="json"),
            "event_ids": [e.event_id for e in events],
            "event_cells": {e.event_id: list(e.outgoing_cells) for e in events},
        }
    if sample_id in REAL_STRIP_FILES:
        data = dict(_detect_real_strip_bundle(sample_id))
        rev_file = REVIEWS_DIR / f"{sample_id}.json"
        data["saved_review"] = (
            json.loads(rev_file.read_text(encoding="utf-8")) if rev_file.exists() else None
        )
        return data
    raise HTTPException(status_code=404, detail=f"Unknown sample_id: {sample_id}")


@app.get("/api/media/{sample_id}/{kind}")
def get_media(sample_id: str, kind: Literal["front", "foil", "ruler"]) -> FileResponse:
    if sample_id not in REAL_STRIP_FILES:
        raise HTTPException(status_code=404, detail="Media only exists for real_photo samples")
    path = (SAMPLES_DIR / REAL_STRIP_FILES[sample_id][kind]).resolve()
    if path.parent != SAMPLES_DIR.resolve() or not path.exists():
        raise HTTPException(status_code=404, detail="Sample media file not found")
    return FileResponse(path)


@app.get("/api/warp/{sample_id}")
def get_warped_overlay(
    sample_id: str,
    transform: DihedralTransform = "h_flip",
    foil_corners: str | None = None,
    front_corners: str | None = None,
) -> Response:
    if sample_id not in REAL_STRIP_FILES:
        raise HTTPException(status_code=404, detail="Warp only supported for real_photo samples")
    det = _detect_real_strip_bundle(sample_id)
    meta = REAL_STRIP_FILES[sample_id]
    front_rgb = _load_rgb(SAMPLES_DIR / meta["front"])
    foil_rgb = _load_rgb(SAMPLES_DIR / meta["foil"])
    try:
        fc = (
            [(float(p[0]), float(p[1])) for p in json.loads(front_corners)]
            if front_corners
            else [(float(p[0]), float(p[1])) for p in det["front_quad"]["corners_tl_tr_br_bl_px"]]
        )
        bc = (
            [(float(p[0]), float(p[1])) for p in json.loads(foil_corners)]
            if foil_corners
            else [(float(p[0]), float(p[1])) for p in det["foil_quad"]["corners_tl_tr_br_bl_px"]]
        )
        rgba = warp_front_to_foil_overlay(front_rgb, fc, foil_rgb, bc, transform)
    except (ValueError, json.JSONDecodeError, RectificationError, CoordinateMappingError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return Response(content=_encode_png(rgba), media_type="image/png")


@app.get("/api/ocr-preview/{sample_id}/{instance_id}/{variant}")
def get_ocr_preview(sample_id: str, instance_id: str, variant: str) -> Response:
    if sample_id not in REAL_STRIP_FILES:
        raise HTTPException(
            status_code=404, detail="OCR preview only exists for real_photo samples"
        )
    if variant not in PREVIEW_VARIANTS:
        raise HTTPException(status_code=400, detail=f"Unknown variant {variant!r}")
    ext, _, _ = _load_cached_extract(sample_id)
    if ext is None:
        raise HTTPException(status_code=404, detail=f"No cached extraction for {sample_id}")
    inst = next((i for i in ext.instances if i.instance_id == instance_id), None)
    if inst is None:
        raise HTTPException(status_code=404, detail=f"Unknown instance_id {instance_id!r}")
    foil_rgb = _load_rgb(SAMPLES_DIR / REAL_STRIP_FILES[sample_id]["foil"])
    previews = generate_deterministic_crop_previews(foil_rgb, inst.polygon, pad_px=16, scale=4)
    return Response(content=previews[variant], media_type="image/png")


@app.post("/api/geometry/project")
def project_geometry(req: ProjectRequest) -> dict[str, Any]:
    try:
        corners = [(float(p[0]), float(p[1])) for p in req.foil_corners_tl_tr_br_bl_px]
        proj, reg = project_pockets_to_foil(
            req.pockets,
            (float(req.front_size_px[0]), float(req.front_size_px[1])),
            corners,
            req.transform,
        )
        wr, hr = _rectified_dims_from_corners(req.foil_corners_tl_tr_br_bl_px)
        outline = Polygon2D(
            points=[
                Point2D(x=0.0, y=0.0),
                Point2D(x=float(wr), y=0.0),
                Point2D(x=float(wr), y=float(hr)),
                Point2D(x=0.0, y=float(hr)),
            ]
        )
        centers_rect = [tuple(item["center_foil_rectified_px"]) for item in proj]
        cells, seams = build_clipped_voronoi_partition(centers_rect, outline)
        cavity_polys = [Polygon2D.model_validate(item["polygon_foil_rectified"]) for item in proj]
        adjust_info: dict[str, Any] | None = None
        if req.adjust_cavities and cavity_polys:
            adjust_info = adjust_seams_away_from_cavities(cells, seams, cavity_polys, outline)
            if adjust_info.get("adjusted") and adjust_info.get("cells") is not None:
                cells = adjust_info["cells"]
                seams = adjust_info["seams"]
        dummy_rev = SourceRevision(
            revision_id="rev-live-project",
            design_id="preview",
            product_id="preview",
            source_permission="authorized_buildathon_real_photo_eval",
            artifact_digest="preview00000000",
            side="foil_back",
            width=float(wr),
            height=float(hr),
            unit="px",
            scale_evidence="uncalibrated_rectified_pixels",
            reviewer="workbench_preview",
        )
        topo = validate_partition_topology(
            cells,
            seams,
            outline,
            revision=dummy_rev,
            pocket_centers_xy=centers_rect,
            cavity_polygons=cavity_polys,
        )
    except (ValueError, CoordinateMappingError, RectificationError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    out_of_quad: list[dict[str, Any]] = []
    if req.sample_id and req.sample_id in REAL_STRIP_FILES:
        ext, _, _ = _load_cached_extract(req.sample_id)
        out_of_quad = _find_out_of_quad_instances(ext, req.foil_corners_tl_tr_br_bl_px)
    return {
        "rectified_size_px": [wr, hr],
        "foil_corners_digest": compute_foil_corners_digest(req.foil_corners_tl_tr_br_bl_px),
        "projected_cavities": proj,
        "registration_validation": reg.model_dump(mode="json"),
        "outline_polygon": outline.model_dump(mode="json"),
        "cells": [c.model_dump(mode="json") for c in cells],
        "seam_polylines": [s.model_dump(mode="json") for s in seams],
        "topology_validation": topo.model_dump(mode="json"),
        "out_of_quad_instances": out_of_quad,
        "seam_adjustment": (
            {
                "feasible": bool(adjust_info.get("feasible", False)),
                "adjusted": bool(adjust_info.get("adjusted", False)),
                "infeasible_seams": list(adjust_info.get("infeasible_seams", [])),
                "notes": list(adjust_info.get("notes", [])),
            }
            if adjust_info is not None
            else None
        ),
    }


_MAX_LOCAL_JSON_BYTES = 2_000_000


@app.post("/api/reviews/{sample_id}/save")
def save_review(sample_id: str, req: SaveReviewRequest) -> dict[str, Any]:
    if sample_id not in REAL_STRIP_FILES:
        raise HTTPException(status_code=404, detail="Reviews apply to real_photo samples")
    encoded = json.dumps(req.review_state, indent=2) + "\n"
    if len(encoded.encode("utf-8")) > _MAX_LOCAL_JSON_BYTES:
        raise HTTPException(status_code=413, detail="Review payload exceeds 2 MB local limit")
    REVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REVIEWS_DIR / f"{sample_id}.json"
    out_path.write_text(encoded, encoding="utf-8")
    return {"saved": True, "path": str(out_path.relative_to(REPO_ROOT)).replace("\\", "/")}


def _run_real_handoff(sample_id: str, bundle_dict: dict[str, Any]) -> ConfirmedDesignHandoff:
    ext, _, _ = _load_cached_extract(sample_id)
    if ext is None:
        raise ReviewerWorkflowError(
            f"{sample_id} has no authorized extraction (EXCLUDED_PENDING_PII_CONFIRMATION)."
        )
    bundle = ReviewerConfirmationBundle.model_validate(bundle_dict)
    raw_foil_bytes = (SAMPLES_DIR / REAL_STRIP_FILES[sample_id]["foil"]).read_bytes()
    sanitized_bytes = ingest_image_bytes(raw_foil_bytes).image_bytes
    return validate_and_apply_reviewer_confirmation(
        bundle, ext, expected_strip_id=sample_id, foil_image_bytes=sanitized_bytes
    )


@app.post("/api/audit/{sample_id}")
def audit_sample(sample_id: str, req: RealAuditRequest | None = None) -> dict[str, Any]:
    if sample_id in SYNTH_SAMPLES:
        preset = SYNTH_SAMPLES[sample_id]["preset"]
        sim = build_canonical_synthetic_simulation(preset=preset)  # type: ignore[arg-type]
        aud = run_audit(
            AuditRequest(
                revision=sim.snapshot.revision,
                geometry=sim.snapshot.geometry,
                instances=sim.snapshot.instances,
                process_profile=sim.snapshot.process_profile,
                plan=sim.plan,
            )
        )
        return {
            "sample_id": sample_id,
            "evidence_level": sim.snapshot.revision.evidence_level.value,
            "audit": aud.model_dump(mode="json"),
        }

    if sample_id not in REAL_STRIP_FILES:
        raise HTTPException(status_code=404, detail=f"Unknown sample_id: {sample_id}")
    if req is None or not req.bundle:
        raise HTTPException(
            status_code=422, detail="Confirmed stage4b.v1 bundle required for real-photo audit."
        )
    try:
        handoff = _run_real_handoff(sample_id, req.bundle)
        result = run_confirmed_offline_audit(handoff)
    except (ReviewerWorkflowError, VerificationDiscrepancyError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "sample_id": sample_id,
        "evidence_level": handoff.child_revision.evidence_level.value,
        "child_revision_id": handoff.child_revision.revision_id,
        "audit": result.audit_response.model_dump(mode="json"),
        "vision_validation": handoff.vision_validation.model_dump(mode="json"),
        "engine_validation": handoff.engine_validation.model_dump(mode="json"),
    }


@app.post("/api/optimize/{sample_id}")
def optimize_sample(sample_id: str, req: OptimizeApiRequest) -> dict[str, Any]:
    try:
        if sample_id in SYNTH_SAMPLES:
            preset = SYNTH_SAMPLES[sample_id]["preset"]
            sim = build_canonical_synthetic_simulation(preset=preset, granularity=req.granularity)  # type: ignore[arg-type]
        elif sample_id in REAL_STRIP_FILES:
            if not req.bundle or not req.assumptions:
                raise HTTPException(
                    status_code=422,
                    detail="Real-photo DESIGN_SIMULATION requires both confirmed bundle and accepted hypothetical assumptions.",
                )
            handoff = _run_real_handoff(sample_id, req.bundle)
            a_in = dict(req.assumptions)
            a_in.setdefault("source_strip_id", sample_id)
            a_in.setdefault("source_photo_revision_id", handoff.child_revision.revision_id)
            a_in.setdefault("source_photo_revision_digest", handoff.child_revision.revision_digest)
            if "field_templates" in a_in and isinstance(a_in["field_templates"], list):
                a_in["field_templates"] = [
                    FieldTemplateAssumptions.model_validate(ft) for ft in a_in["field_templates"]
                ]
            assumptions = HypotheticalRedesignAssumptions.model_validate(a_in)
            sim = build_design_simulation_snapshot(handoff, assumptions)
            if sim.blockers:
                raise HTTPException(status_code=422, detail=f"Simulation blockers: {sim.blockers}")
        else:
            raise HTTPException(status_code=404, detail=f"Unknown sample_id: {sample_id}")

        res = run_redesign_optimization(
            sim,
            mode=req.mode,
            extra_copies=req.extra_copies,
            extra_area_mm2=req.extra_area_mm2,
            target_joint_fraction=req.target_joint_fraction,
            allow_relocation=req.allow_relocation,
            protect_floors=req.protect_floors,
            fixed_sites_only=req.fixed_sites_only,
        )
    except HTTPException:
        raise
    except (ReviewerWorkflowError, VerificationDiscrepancyError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    events, _, _ = resolve_primary_events_and_weights(res.baseline_snapshot.geometry, res.plan)
    _LAST_OPT_CACHE[sample_id] = {
        "baseline_snapshot": res.baseline_snapshot,
        "optimized_snapshot": res.optimized_snapshot,
        "plan": res.plan,
    }
    return {
        "sample_id": sample_id,
        "result": res.model_dump(mode="json"),
        "fit_warnings": sim.fit_warnings,
        "anchor_count_by_field": sim.anchor_count_by_field,
        "event_cells": {e.event_id: list(e.outgoing_cells) for e in events},
    }


@app.post("/api/compare-fragment/{sample_id}")
def compare_fragment(sample_id: str, req: FragmentCompareRequest) -> dict[str, Any]:
    cached = _LAST_OPT_CACHE.get(sample_id)
    if cached is None or cached.get("optimized_snapshot") is None:
        raise HTTPException(
            status_code=409,
            detail="Run Optimize first for this sample so baseline and optimized snapshots exist.",
        )
    base_snap: DesignSnapshot = cached["baseline_snapshot"]
    opt_snap: DesignSnapshot = cached["optimized_snapshot"]
    plan: AuditPlan = cached["plan"]
    try:
        comp = compare_fragment_before_after(
            base_snap, opt_snap, plan, req.outgoing_cells, scenario_id=req.scenario_id
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return comp.model_dump(mode="json")


@app.post("/api/export/{sample_id}")
def export_report(sample_id: str, req: ExportReportRequest) -> dict[str, Any]:
    if sample_id not in SYNTH_SAMPLES and sample_id not in REAL_STRIP_FILES:
        raise HTTPException(status_code=404, detail=f"Unknown sample_id: {sample_id}")
    encoded = json.dumps(req.payload, indent=2) + "\n"
    if len(encoded.encode("utf-8")) > _MAX_LOCAL_JSON_BYTES:
        raise HTTPException(status_code=413, detail="Export payload exceeds 2 MB local limit")
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = EXPORTS_DIR / f"{sample_id}_stage5_report.json"
    out.write_text(encoded, encoding="utf-8")
    return {"exported": True, "path": str(out.relative_to(REPO_ROOT)).replace("\\", "/")}
