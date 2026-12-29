"""FastAPI localhost server powering the standalone StripLint Stage 5 engineering workbench.

Connects directly to real ``backend.vision.*`` and ``backend.engine.*`` functions without
modifying ``backend/api/`` or ``frontend/``. Strictly offline: ZERO Gemini API calls,
ZERO ``.env`` reads, ZERO hardcoded solver solutions.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import uuid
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
from backend.vision.geometry import _validate_quad_corners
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
    attach_cavity_keep_outs,
    build_clipped_voronoi_partition,
    detect_pocket_proposals,
    detect_strip_quad,
    project_pockets_to_foil,
    rank_front_to_foil_orientations,
    validate_partition_topology,
    warp_front_to_foil_overlay,
)
from backend.vision.redesign_simulation import (
    FieldTemplateAssumptions,
    HypotheticalRedesignAssumptions,
    build_canonical_synthetic_simulation,
    build_design_simulation_snapshot,
    build_provisional_real_photo_simulation,
    build_smart_review_summary,
    compare_fragment_before_after,
    derive_cell_proportional_templates,
    run_provisional_real_photo_redesign,
    run_redesign_optimization,
)
from backend.vision.reviewer_workflow import (
    ConfirmedDesignHandoff,
    ReviewerConfirmationBundle,
    compute_foil_corners_digest,
    run_confirmed_offline_audit,
    validate_and_apply_reviewer_confirmation,
)
from backend.vision.ruler_calibration import (
    RulerCalibrationResult,
    calibrate_from_two_points,
    detect_ruler_and_measure_strip,
    render_ruler_calibration_overlay,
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

# Run-scoped optimization cache: opt_run_id -> {sample_id, input_fingerprint, baseline_snapshot, optimized_snapshot, plan}.
# NEVER keyed solely by sample_id so stale results cannot leak across geometry, review, assumption, or budget edits.
_OPT_RUN_CACHE: dict[str, dict[str, Any]] = {}
_REAL_DETECTION_CACHE: dict[str, dict[str, Any]] = {}
_RULER_CACHE: dict[str, Any] = {}
_RULER_CUSTOM_CACHE: dict[str, dict[str, Any]] = {}
_RGB_CACHE: dict[Path, np.ndarray] = {}


def _invalidate_sample_opt_runs(sample_id: str) -> None:
    stale = [rid for rid, entry in _OPT_RUN_CACHE.items() if entry.get("sample_id") == sample_id]
    for rid in stale:
        _OPT_RUN_CACHE.pop(rid, None)


def _compute_input_fingerprint(sample_id: str, payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        {"sample_id": sample_id, "payload": payload}, sort_keys=True, default=str
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _friendly_error(
    summary: str,
    items: list[dict[str, str]] | None = None,
    technical_details: str = "",
) -> dict[str, Any]:
    return {
        "summary": summary,
        "items": items or [],
        "technical_details": technical_details,
    }


def _build_confirmation_checklist(bundle_dict: dict[str, Any] | None) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    if not bundle_dict:
        return [
            {
                "message": "Complete review in Stage 2 (or use ANALYZE & OPTIMIZE for a provisional hypothetical simulation).",
                "action_stage": "review",
                "action_target": "smartReviewCard",
            }
        ]
    if not (bundle_dict.get("reviewer") or "").strip():
        items.append(
            {
                "message": "Enter a reviewer name before running a formal confirmed audit.",
                "action_stage": "review",
                "action_target": "revName",
            }
        )
    fq = bundle_dict.get("foil_rectification_proposal") or {}
    if not fq.get("confirmed"):
        items.append(
            {
                "message": "Confirm the foil boundary quadrilateral.",
                "action_stage": "review",
                "action_target": "chkFoil",
            }
        )
    oc = bundle_dict.get("orientation_correspondence") or {}
    if not oc.get("confirmed") or not oc.get("mirror_verified"):
        items.append(
            {
                "message": "Confirm the front-to-foil D4 orientation and mirror direction.",
                "action_stage": "detect",
                "action_target": "d4Buttons",
            }
        )
    pp = bundle_dict.get("pocket_proposals") or {}
    if not pp.get("confirmed"):
        items.append(
            {
                "message": "Confirm the detected cavity outlines.",
                "action_stage": "detect",
                "action_target": "frontCanvas",
            }
        )
    cp = bundle_dict.get("cell_partition_proposal") or {}
    if not cp.get("confirmed"):
        items.append(
            {
                "message": "Confirm the cell partition and cutting seams.",
                "action_stage": "detect",
                "action_target": "foilCanvas",
            }
        )
    insts = bundle_dict.get("instance_confirmations") or []
    unconfirmed = [i for i in insts if not i.get("confirmed")]
    if unconfirmed:
        items.append(
            {
                "message": f"Confirm or resolve {len(unconfirmed)} extracted text occurrence(s) (keep ambiguous chars unresolved).",
                "action_stage": "review",
                "action_target": "ocrTableBody",
            }
        )
    if not bundle_dict.get("confirmed"):
        items.append(
            {
                "message": "Check TOP-LEVEL confirmed once all items above are verified.",
                "action_stage": "review",
                "action_target": "chkTop",
            }
        )
    return items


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
    d4_ranking = rank_front_to_foil_orientations(
        front_rgb, front_quad, foil_rgb, foil_quad, pockets_res.proposals
    )
    d4_default = d4_ranking.recommended_transform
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
    cells = attach_cavity_keep_outs(cells, cavity_polys)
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
        "orientation_ranking": d4_ranking.model_dump(mode="json"),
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
    allow_printing_over_cavities: bool = True
    # For real-photo hypothetical DESIGN_SIMULATION:
    bundle: dict[str, Any] | None = None
    assumptions: dict[str, Any] | None = None


class FragmentCompareRequest(BaseModel):
    outgoing_cells: list[str]
    opt_run_id: str | None = None
    scenario_id: str | None = None


class ExportReportRequest(BaseModel):
    payload: dict[str, Any]


class TwoPointRequest(BaseModel):
    p1_px: list[float]
    p2_px: list[float]
    known_distance_mm: float = Field(gt=0.0, le=500.0)


class AutoAnalyzeRequest(BaseModel):
    mode: Literal["fixed_budget", "additional_budget", "min_budget_target"] = "additional_budget"
    granularity: Literal["grouped_packets", "independent_fields"] = "independent_fields"
    extra_copies: int = Field(default=1, ge=0, le=10)
    extra_area_mm2: float | None = Field(default=None, gt=0.0)
    target_joint_fraction: float | None = Field(default=None, gt=0.0, le=1.0)
    allow_relocation: bool = True
    protect_floors: bool = True
    fixed_sites_only: bool = False
    allow_printing_over_cavities: bool = True
    selected_transform: DihedralTransform | None = None
    foil_corners_tl_tr_br_bl_px: list[list[float]] | None = None
    front_corners_tl_tr_br_bl_px: list[list[float]] | None = None
    pockets: list[PocketProposal] | None = None
    override_width_mm: float | None = Field(default=None, gt=0.0, le=500.0)
    override_height_mm: float | None = Field(default=None, gt=0.0, le=500.0)
    pocket_margin_mm: float = Field(default=0.5, ge=0.0, le=10.0)


def _get_ruler_result(sample_id: str) -> RulerCalibrationResult:
    if sample_id not in REAL_STRIP_FILES:
        raise HTTPException(
            status_code=404, detail="Ruler photo only exists for real_photo samples"
        )
    cached = _RULER_CACHE.get(sample_id)
    if cached is not None:
        return cached
    det = _detect_real_strip_bundle(sample_id)
    ruler_rgb = _load_rgb(SAMPLES_DIR / REAL_STRIP_FILES[sample_id]["ruler"])
    pockets = [PocketProposal.model_validate(p) for p in det["pockets"]]
    res = detect_ruler_and_measure_strip(ruler_rgb, front_pockets=pockets)
    _RULER_CACHE[sample_id] = res
    return res


def _align_ruler_dims_to_foil(
    w_mm: float, h_mm: float, rect_w_px: float, rect_h_px: float
) -> tuple[float, float, bool]:
    """Match ruler (w_mm, h_mm) orientation to the rectified foil aspect ratio."""
    foil_ar = rect_w_px / max(1e-6, rect_h_px)
    ar_same = w_mm / max(1e-6, h_mm)
    ar_swap = h_mm / max(1e-6, w_mm)
    if abs(math.log(foil_ar / ar_swap)) < abs(math.log(foil_ar / ar_same)):
        return h_mm, w_mm, True
    return w_mm, h_mm, False


def _serialize_ruler_for_ui(
    sample_id: str,
    res: RulerCalibrationResult | dict[str, Any],
    *,
    rect_size_px: list[int] | None = None,
) -> dict[str, Any]:
    if isinstance(res, dict):
        return {**res, "sample_id": sample_id}
    d = res.model_dump(mode="json")
    d["sample_id"] = sample_id
    d["reliable"] = res.status == "calibrated_single_axis"
    w_mm = res.strip_width_mm
    h_mm = res.strip_height_mm
    swapped = False
    if rect_size_px and w_mm and h_mm:
        w_mm, h_mm, swapped = _align_ruler_dims_to_foil(
            w_mm, h_mm, float(rect_size_px[0]), float(rect_size_px[1])
        )
    d["foil_aligned_width_mm"] = round(w_mm, 2) if w_mm else None
    d["foil_aligned_height_mm"] = round(h_mm, 2) if h_mm else None
    d["axes_swapped_for_foil"] = swapped
    d["measurement_summary"] = (
        f"direct {res.parallel_measurement.axis} {res.parallel_measurement.mm:.1f}±{res.parallel_measurement.uncertainty_mm:.1f} mm"
        if res.parallel_measurement
        else res.status
    )
    return d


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
        # Include cached/custom ruler dimensions (auto-detect once & cache so UI avoids fake 100x60!)
        custom_r = _RULER_CUSTOM_CACHE.get(sample_id)
        if custom_r is not None:
            data["ruler_summary"] = _serialize_ruler_for_ui(
                sample_id, custom_r, rect_size_px=data["rectified_size_px"]
            )
        else:
            r_res = _get_ruler_result(sample_id)
            data["ruler_summary"] = _serialize_ruler_for_ui(
                sample_id, r_res, rect_size_px=data["rectified_size_px"]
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


@app.get("/api/rectified-foil/{sample_id}")
def get_rectified_foil(sample_id: str, foil_corners: str | None = None) -> Response:
    if sample_id not in REAL_STRIP_FILES:
        raise HTTPException(
            status_code=404, detail="Rectified foil only exists for real_photo samples"
        )
    det = _detect_real_strip_bundle(sample_id)
    foil_rgb = _load_rgb(SAMPLES_DIR / REAL_STRIP_FILES[sample_id]["foil"])
    try:
        raw_corners = (
            [(float(p[0]), float(p[1])) for p in json.loads(foil_corners)]
            if foil_corners
            else [(float(p[0]), float(p[1])) for p in det["foil_quad"]["corners_tl_tr_br_bl_px"]]
        )
        valid_corners = _validate_quad_corners(raw_corners)
        wr, hr = _rectified_dims_from_corners([[p[0], p[1]] for p in valid_corners])
        if wr > 6000 or hr > 6000:
            raise ValueError(f"Rectified foil size {wr}x{hr} exceeds maximum allowed 6000 px.")
        src = np.asarray(valid_corners, dtype=np.float32)
        dst = np.asarray(
            [[0.0, 0.0], [float(wr), 0.0], [float(wr), float(hr)], [0.0, float(hr)]],
            dtype=np.float32,
        )
        mat = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(foil_rgb, mat, (wr, hr))
    except (ValueError, json.JSONDecodeError, CoordinateMappingError, cv2.error) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return Response(content=_encode_png(warped), media_type="image/png")


@app.get("/api/ruler/{sample_id}")
def get_ruler(sample_id: str) -> dict[str, Any]:
    det = _detect_real_strip_bundle(sample_id)
    custom = _RULER_CUSTOM_CACHE.get(sample_id)
    if custom is not None:
        return _serialize_ruler_for_ui(sample_id, custom, rect_size_px=det["rectified_size_px"])
    res = _get_ruler_result(sample_id)
    return _serialize_ruler_for_ui(sample_id, res, rect_size_px=det["rectified_size_px"])


@app.get("/api/ruler/{sample_id}/overlay")
def get_ruler_overlay(sample_id: str) -> Response:
    res = _get_ruler_result(sample_id)
    ruler_rgb = _load_rgb(SAMPLES_DIR / REAL_STRIP_FILES[sample_id]["ruler"])
    overlay = render_ruler_calibration_overlay(ruler_rgb, res)
    return Response(content=_encode_png(overlay), media_type="image/png")


@app.post("/api/ruler/{sample_id}/two-point")
def apply_two_point_calibration(sample_id: str, req: TwoPointRequest) -> dict[str, Any]:
    if sample_id not in REAL_STRIP_FILES:
        raise HTTPException(
            status_code=404, detail="Two-point calibration only applies to real_photo samples"
        )
    if len(req.p1_px) != 2 or len(req.p2_px) != 2:
        raise HTTPException(status_code=422, detail="p1_px and p2_px must be [x, y] pairs.")
    det = _detect_real_strip_bundle(sample_id)
    auto_res = _get_ruler_result(sample_id)
    ruler_rgb = _load_rgb(SAMPLES_DIR / REAL_STRIP_FILES[sample_id]["ruler"])
    if len(auto_res.strip_quad_px) != 4:
        raise HTTPException(
            status_code=422,
            detail="Could not locate the blister strip inside the ruler photograph; enter known W/H manually instead.",
        )
    quad = auto_res.strip_quad_px
    pockets = [PocketProposal.model_validate(p) for p in det["pockets"]]
    try:
        tp = calibrate_from_two_points(
            (float(req.p1_px[0]), float(req.p1_px[1])),
            (float(req.p2_px[0]), float(req.p2_px[1])),
            req.known_distance_mm,
            quad,
            front_pockets=pockets,
            image_size_px=(int(ruler_rgb.shape[1]), int(ruler_rgb.shape[0])),
        )
    except (ValueError, CoordinateMappingError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    _invalidate_sample_opt_runs(sample_id)
    w_f, h_f, swapped = _align_ruler_dims_to_foil(
        tp.strip_width_mm,
        tp.strip_height_mm,
        float(det["rectified_size_px"][0]),
        float(det["rectified_size_px"][1]),
    )
    ui_dict = {
        **tp.model_dump(mode="json"),
        "sample_id": sample_id,
        "status": "calibrated_two_point",
        "confidence": 0.90,
        "reliable": True,
        "foil_aligned_width_mm": round(w_f, 2),
        "foil_aligned_height_mm": round(h_f, 2),
        "axes_swapped_for_foil": swapped,
        "ruler_orientation": "manual_span",
        "measurement_summary": f"2-point manual ({tp.known_distance_mm:.1f} mm span)",
    }
    _RULER_CUSTOM_CACHE[sample_id] = ui_dict
    return ui_dict


@app.post("/api/auto-analyze/{sample_id}")
def auto_analyze_sample(sample_id: str, req: AutoAnalyzeRequest) -> dict[str, Any]:
    """One-click ANALYZE & OPTIMIZE orchestrating geometry, ruler, D4, review, and provisional CP-SAT."""
    _invalidate_sample_opt_runs(sample_id)

    if sample_id in SYNTH_SAMPLES:
        preset = SYNTH_SAMPLES[sample_id]["preset"]
        sim = build_canonical_synthetic_simulation(preset=preset, granularity=req.granularity)  # type: ignore[arg-type]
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
        events, _, _ = resolve_primary_events_and_weights(res.baseline_snapshot.geometry, res.plan)
        opt_run_id = f"run-{uuid.uuid4().hex[:12]}"
        input_fp = _compute_input_fingerprint(sample_id, req.model_dump(mode="json"))
        _OPT_RUN_CACHE[opt_run_id] = {
            "sample_id": sample_id,
            "input_fingerprint": input_fp,
            "baseline_snapshot": res.baseline_snapshot,
            "optimized_snapshot": res.optimized_snapshot,
            "plan": res.plan,
        }
        return {
            "sample_id": sample_id,
            "stage_statuses": {
                "boundary": "done",
                "pockets": "done",
                "ruler": "done",
                "align": "done",
                "ocr": "done",
                "review": "done",
                "optimize": "done",
                "verify": "done" if res.independent_check_passed else "warn",
            },
            "optimization": {
                "sample_id": sample_id,
                "opt_run_id": opt_run_id,
                "input_fingerprint": input_fp,
                "is_provisional_simulation": False,
                "result": res.model_dump(mode="json"),
                "fit_warnings": sim.fit_warnings,
                "anchor_count_by_field": sim.anchor_count_by_field,
                "event_cells": {e.event_id: list(e.outgoing_cells) for e in events},
            },
        }

    if sample_id not in REAL_STRIP_FILES:
        raise HTTPException(status_code=404, detail=f"Unknown sample_id: {sample_id}")

    det = _detect_real_strip_bundle(sample_id)
    ext, _, _ = _load_cached_extract(sample_id)
    foil_corners = req.foil_corners_tl_tr_br_bl_px or det["foil_quad"]["corners_tl_tr_br_bl_px"]
    selected_tf = req.selected_transform or det["default_transform"]
    pockets = req.pockets or [PocketProposal.model_validate(p) for p in det["pockets"]]

    # Project pockets using active foil quad & D4 transform
    proj, _ = project_pockets_to_foil(
        pockets,
        (float(det["front_size_px"][0]), float(det["front_size_px"][1])),
        [(float(p[0]), float(p[1])) for p in foil_corners],
        selected_tf,
    )
    wr, hr = _rectified_dims_from_corners(foil_corners)
    ruler_obj = _RULER_CUSTOM_CACHE.get(sample_id) or _get_ruler_result(sample_id)
    ruler_ui = _serialize_ruler_for_ui(sample_id, ruler_obj, rect_size_px=[wr, hr])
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
    if cavity_polys:
        adj = adjust_seams_away_from_cavities(cells, seams, cavity_polys, outline)
        if adj.get("adjusted") and adj.get("cells") is not None:
            cells = adj["cells"]
            seams = adj["seams"]
    cells = attach_cavity_keep_outs(cells, cavity_polys)

    # Smart Review Summary works even on strip04 PII hold!
    sr = build_smart_review_summary(
        ext,
        pockets,
        det["foil_quad"],
        ocr_evidence=det.get("ocr_evidence") or [],
        ruler_result=ruler_ui,
        orientation_ranking=det.get("orientation_ranking"),
    )

    ruler_stage = "done" if ruler_ui.get("reliable") else "warn"
    if ext is None:
        return {
            "sample_id": sample_id,
            "pii_hold": True,
            "message": f"{sample_id} is on PII HOLD (0 cloud calls). Front geometry, cavities, and ruler scale were analyzed offline.",
            "ruler_result": ruler_ui,
            "orientation_ranking": det.get("orientation_ranking"),
            "smart_review": sr.model_dump(mode="json"),
            "stage_statuses": {
                "boundary": "done",
                "pockets": "done",
                "ruler": ruler_stage,
                "align": "done",
                "ocr": "warn",
                "review": "warn",
                "optimize": "",
                "verify": "",
            },
            "error_payload": _friendly_error(
                f"{sample_id} OCR & optimization are paused pending PII review.",
                [
                    {
                        "message": "Inspect offline geometry, refined cavities, and ruler measurements in Stage 1.",
                        "action_stage": "detect",
                        "action_target": "frontCanvas",
                    }
                ],
                "EXCLUDED_PENDING_PII_CONFIRMATION",
            ),
            "optimization": None,
        }

    # Resolve physical dimensions: explicit override -> ruler foil-aligned -> aspect-inferred fallback
    meas_source = "aspect_ratio_provisional_inferred"
    w_mm: float | None = req.override_width_mm
    h_mm: float | None = req.override_height_mm
    if w_mm and h_mm:
        meas_source = (
            "ruler_direct_parallel"
            if ruler_ui.get("reliable")
            and abs(w_mm - (ruler_ui.get("foil_aligned_width_mm") or 0.0)) < 0.2
            and abs(h_mm - (ruler_ui.get("foil_aligned_height_mm") or 0.0)) < 0.2
            else "known_dimension_manual"
        )
    elif ruler_ui.get("foil_aligned_width_mm") and ruler_ui.get("foil_aligned_height_mm"):
        w_mm = float(ruler_ui["foil_aligned_width_mm"])
        h_mm = float(ruler_ui["foil_aligned_height_mm"])
        meas_source = (
            "two_point_manual"
            if ruler_ui.get("status") == "calibrated_two_point"
            else "ruler_direct_parallel"
        )
    else:
        aspect = float(wr) / max(1.0, float(hr))
        w_mm, h_mm = (
            (85.0, round(85.0 / aspect, 2)) if aspect >= 1.0 else (round(85.0 * aspect, 2), 85.0)
        )
        meas_source = "aspect_ratio_provisional_inferred"

    eff_allow_reloc = False if req.fixed_sites_only else req.allow_relocation
    parallel_axis: Literal["width", "height"] | None = None
    if meas_source == "ruler_direct_parallel":
        ruler_horiz = ruler_ui.get("ruler_orientation") == "horizontal"
        swapped = bool(ruler_ui.get("axes_swapped_for_foil"))
        parallel_is_width = (not ruler_horiz) if swapped else ruler_horiz
        parallel_axis = "width" if parallel_is_width else "height"

    try:
        sim = build_provisional_real_photo_simulation(
            strip_id=sample_id,
            ext=ext,
            strip_width_mm=float(w_mm),
            strip_height_mm=float(h_mm),
            cells=cells,
            seams=seams,
            outline=outline,
            measurement_source=meas_source,
            parallel_axis=parallel_axis,
            selected_transform=selected_tf,
            pockets=pockets,
            foil_corners_px=foil_corners,
            ocr_evidence=det.get("ocr_evidence") or [],
            placement_granularity=req.granularity,
            allow_printing_over_cavities=req.allow_printing_over_cavities,
            allow_relocation_of_existing=eff_allow_reloc,
            pocket_margin_mm=req.pocket_margin_mm,
        )
        if sim.blockers:
            raise ValueError("; ".join(sim.blockers))
        res = run_provisional_real_photo_redesign(
            sim,
            mode=req.mode,
            extra_copies=req.extra_copies,
            extra_area_mm2=req.extra_area_mm2,
            target_joint_fraction=req.target_joint_fraction,
            allow_relocation=req.allow_relocation,
            protect_floors=req.protect_floors,
            fixed_sites_only=req.fixed_sites_only,
        )
    except (ValueError, VerificationDiscrepancyError) as exc:
        raise HTTPException(
            status_code=422,
            detail=_friendly_error(
                "Provisional simulation could not finish automatically.",
                [
                    {
                        "message": "Check strip dimensions in mm or click 2-Point Fallback on the ruler photo.",
                        "action_stage": "detect",
                        "action_target": "rulerCard",
                    }
                ],
                str(exc),
            ),
        ) from exc

    events, _, _ = resolve_primary_events_and_weights(res.baseline_snapshot.geometry, res.plan)
    opt_run_id = f"run-{uuid.uuid4().hex[:12]}"
    input_fp = _compute_input_fingerprint(sample_id, req.model_dump(mode="json"))
    _OPT_RUN_CACHE[opt_run_id] = {
        "sample_id": sample_id,
        "input_fingerprint": input_fp,
        "baseline_snapshot": res.baseline_snapshot,
        "optimized_snapshot": res.optimized_snapshot,
        "plan": res.plan,
    }
    return {
        "sample_id": sample_id,
        "pii_hold": False,
        "measurement_source": meas_source,
        "strip_width_mm": round(float(w_mm), 2),
        "strip_height_mm": round(float(h_mm), 2),
        "ruler_result": ruler_ui,
        "orientation_ranking": det.get("orientation_ranking"),
        "smart_review": sr.model_dump(mode="json"),
        "stage_statuses": {
            "boundary": "done",
            "pockets": "done",
            "ruler": ruler_stage,
            "align": "done",
            "ocr": "done",
            "review": "warn" if sr.required_actions_count > 0 else "done",
            "optimize": "done",
            "verify": "done" if res.independent_check_passed else "warn",
        },
        "optimization": {
            "sample_id": sample_id,
            "opt_run_id": opt_run_id,
            "input_fingerprint": input_fp,
            "is_provisional_simulation": True,
            "result": res.model_dump(mode="json"),
            "fit_warnings": sim.fit_warnings,
            "anchor_count_by_field": sim.anchor_count_by_field,
            "event_cells": {e.event_id: list(e.outgoing_cells) for e in events},
            "assumptions_summary": sim.assumptions_summary,
        },
    }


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
        cells = attach_cavity_keep_outs(cells, cavity_polys)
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
    _invalidate_sample_opt_runs(sample_id)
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
            status_code=422,
            detail=_friendly_error(
                "Formal PHOTO_AUDIT requires explicit human confirmation first.",
                _build_confirmation_checklist(None),
                "Confirmed stage4b.v1 bundle required for real-photo audit.",
            ),
        )
    try:
        handoff = _run_real_handoff(sample_id, req.bundle)
        result = run_confirmed_offline_audit(handoff)
    except (ReviewerWorkflowError, VerificationDiscrepancyError, ValueError) as exc:
        items = _build_confirmation_checklist(req.bundle)
        raise HTTPException(
            status_code=422,
            detail=_friendly_error(
                f"{len(items)} item(s) require review before running a formal audit."
                if items
                else "Formal audit validation failed.",
                items,
                str(exc),
            ),
        ) from exc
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
    _invalidate_sample_opt_runs(sample_id)
    try:
        if sample_id in SYNTH_SAMPLES:
            preset = SYNTH_SAMPLES[sample_id]["preset"]
            sim = build_canonical_synthetic_simulation(preset=preset, granularity=req.granularity)  # type: ignore[arg-type]
        elif sample_id in REAL_STRIP_FILES:
            if not req.bundle or not req.assumptions:
                items = _build_confirmation_checklist(req.bundle)
                items.append(
                    {
                        "message": "Accept the hypothetical simulation assumptions — or click ANALYZE & OPTIMIZE for a provisional simulation.",
                        "action_stage": "optimize",
                        "action_target": "simAcceptAssumptions",
                    }
                )
                raise HTTPException(
                    status_code=422,
                    detail=_friendly_error(
                        "Formal real-photo optimization needs review confirmations and accepted assumptions.",
                        items,
                        "Real-photo DESIGN_SIMULATION requires both confirmed bundle and accepted hypothetical assumptions.",
                    ),
                )
            if not req.assumptions.get("assumptions_accepted_by_reviewer"):
                raise HTTPException(
                    status_code=422,
                    detail=_friendly_error(
                        "Accept the hypothetical simulation assumptions before optimizing.",
                        [
                            {
                                "message": "Check 'I accept these hypothetical assumptions' in Stage 4 OPTIMIZE.",
                                "action_stage": "optimize",
                                "action_target": "simAcceptAssumptions",
                            }
                        ],
                        "assumptions_accepted_by_reviewer=False",
                    ),
                )
            handoff = _run_real_handoff(sample_id, req.bundle)
            eff_allow_reloc = False if req.fixed_sites_only else req.allow_relocation
            a_in = dict(req.assumptions)
            a_in.setdefault("source_strip_id", sample_id)
            a_in.setdefault("source_photo_revision_id", handoff.child_revision.revision_id)
            a_in.setdefault("source_photo_revision_digest", handoff.child_revision.revision_digest)
            a_in.setdefault("allow_printing_over_cavities", req.allow_printing_over_cavities)
            a_in["allow_relocation_of_existing"] = eff_allow_reloc
            if "field_templates" in a_in and isinstance(a_in["field_templates"], list):
                a_in["field_templates"] = [
                    FieldTemplateAssumptions.model_validate(ft) for ft in a_in["field_templates"]
                ]
            else:
                oxs = [p.x for p in handoff.geometry.oriented_outline.points]
                oys = [p.y for p in handoff.geometry.oriented_outline.points]
                a_in["field_templates"] = derive_cell_proportional_templates(
                    handoff.geometry.cells,
                    float(a_in.get("strip_width_mm", 85.0)),
                    float(a_in.get("strip_height_mm", 65.0)),
                    max(oxs) - min(oxs),
                    max(oys) - min(oys),
                    printable_margin_mm=float(a_in.get("printable_margin_mm", 1.0)),
                )
            assumptions = HypotheticalRedesignAssumptions.model_validate(a_in)
            sim = build_design_simulation_snapshot(handoff, assumptions)
            if sim.blockers:
                raise HTTPException(
                    status_code=422,
                    detail=_friendly_error(
                        f"{len(sim.blockers)} simulation blocker(s) prevented optimization.",
                        [
                            {
                                "message": b,
                                "action_stage": "optimize",
                                "action_target": "simAssumptionsBox",
                            }
                            for b in sim.blockers
                        ],
                        f"Simulation blockers: {sim.blockers}",
                    ),
                )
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
        items = _build_confirmation_checklist(req.bundle) if sample_id in REAL_STRIP_FILES else []
        raise HTTPException(
            status_code=422,
            detail=_friendly_error(
                f"{len(items)} item(s) require review before formal optimization."
                if items
                else "Optimization request could not be completed.",
                items,
                str(exc),
            ),
        ) from exc

    events, _, _ = resolve_primary_events_and_weights(res.baseline_snapshot.geometry, res.plan)
    opt_run_id = f"run-{uuid.uuid4().hex[:12]}"
    input_fp = _compute_input_fingerprint(sample_id, req.model_dump(mode="json"))
    _OPT_RUN_CACHE[opt_run_id] = {
        "sample_id": sample_id,
        "input_fingerprint": input_fp,
        "baseline_snapshot": res.baseline_snapshot,
        "optimized_snapshot": res.optimized_snapshot,
        "plan": res.plan,
    }
    return {
        "sample_id": sample_id,
        "opt_run_id": opt_run_id,
        "input_fingerprint": input_fp,
        "is_provisional_simulation": False,
        "result": res.model_dump(mode="json"),
        "fit_warnings": sim.fit_warnings,
        "anchor_count_by_field": sim.anchor_count_by_field,
        "event_cells": {e.event_id: list(e.outgoing_cells) for e in events},
    }


@app.post("/api/compare-fragment/{sample_id}")
def compare_fragment(sample_id: str, req: FragmentCompareRequest) -> dict[str, Any]:
    if not req.opt_run_id:
        raise HTTPException(
            status_code=409,
            detail="Missing opt_run_id — run Optimize for the active sample first (stale comparisons are rejected).",
        )
    cached = _OPT_RUN_CACHE.get(req.opt_run_id)
    if cached is None:
        raise HTTPException(
            status_code=409,
            detail=f"Optimization run {req.opt_run_id!r} is missing or invalidated — re-run Optimize.",
        )
    if cached.get("sample_id") != sample_id:
        raise HTTPException(
            status_code=409,
            detail=f"Optimization run {req.opt_run_id!r} belongs to {cached.get('sample_id')!r}, not {sample_id!r}.",
        )
    if cached.get("optimized_snapshot") is None:
        raise HTTPException(
            status_code=409,
            detail="This optimization run did not produce an optimized snapshot to compare.",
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
