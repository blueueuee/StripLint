"""Deterministic OCR partial-evidence recovery, crop previews, and extraction audit.

Strictly offline and non-generative: zero LLM calls, zero invented characters,
zero mutation of historical Stage 4 extractions, and zero hardcoded medicine names.
"""

from __future__ import annotations

import io
import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field

from backend.vision.geometry import polygon_iou
from backend.vision.validation import _analyze_field_consistency
from shared.schemas.api import ExtractResponse
from shared.schemas.enums import FieldType, ObservationState, ReviewState
from shared.schemas.geometry import Polygon2D

_BETWEEN_RE = re.compile(
    r"between\s+['\"]([^'\"]+)['\"]\s+and\s+['\"]([^'\"]+)['\"]",
    re.IGNORECASE,
)
_QUOTED_PLACEHOLDER_RE = re.compile(
    r"['\"]([A-Za-z0-9./:_\- ]*(?:\.\.\.|…|\[\?\])[A-Za-z0-9./:_\- ]*)['\"]"
)
_PLACEHOLDER_SPAN_RE = re.compile(r"(?:\.\.\.+|…+|\[\?\])")
_CROP_ISSUE_RE = re.compile(
    r"^(inst-crop-[A-Za-z0-9\-]+):\s*([A-Z]+)\s+marked\s+([a-z_]+)\s+with no readable text(?:\s*\((.*)\))?$",
    re.IGNORECASE,
)
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_MFG_RE = re.compile(r"\b(?:mfg|mfd|dom)\.?\b", re.IGNORECASE)
_MRP_RE = re.compile(r"\b(?:mrp|m\.r\.p|rs\.?|inr)\b", re.IGNORECASE)
_QTY_RE = re.compile(r"\b\d+\s*(?:tabs?|tablets?|caps?|capsules?|units?)\b", re.IGNORECASE)
_CUT_OFF_ISSUE_RE = re.compile(
    r"\b(?:cut off|truncated|edge|prefix is cut|suffix)\b", re.IGNORECASE
)


class OcrPartialEvidence(BaseModel):
    """Non-mutating partial OCR evidence attached to an extracted packaging field."""

    model_config = ConfigDict(frozen=True)

    instance_id: str = Field(min_length=1)
    field_type: str = Field(min_length=1)
    raw: str | None = None
    original_raw: str | None = None
    previous_pass_candidates: list[dict[str, Any]] = Field(default_factory=list)
    visible_prefix: str | None = None
    visible_suffix: str | None = None
    display_candidate: str | None = None
    display_is_placeholder: bool = False
    uncertainty_status: str = "clear"
    uncertainty_reason: str | None = None
    verified_value: str | None = None
    is_incomplete_fragment: bool = False
    is_vertical_text: bool = False
    crop_bbox_px: list[int] | None = None
    requires_human_confirmation: bool = True


def _poly_bbox(poly: Polygon2D) -> tuple[float, float, float, float]:
    xs = [float(p.x) for p in poly.points]
    ys = [float(p.y) for p in poly.points]
    return min(xs), min(ys), max(xs), max(ys)


def _is_vertical_polygon(poly: Polygon2D) -> bool:
    x0, y0, x1, y1 = _poly_bbox(poly)
    w = max(1e-6, x1 - x0)
    h = max(1e-6, y1 - y0)
    return h > 1.6 * w


def is_incomplete_fragment_text(
    raw: str | None,
    observation_state: str = "visible",
    issue: str | None = None,
) -> bool:
    """Detect truncated leading/trailing stubs (e.g. ``'-500'``, ``'Dolo-'``, ``'...'``)."""
    if raw is None:
        return observation_state in ("partial", "unreadable")
    s = raw.strip()
    if not s:
        return True
    if s.startswith(("-", "–", "—", "…", "...")) or s.endswith(("-", "–", "—", "…", "...")):
        return True
    if _PLACEHOLDER_SPAN_RE.search(s):
        return True
    if observation_state == "partial":
        return True
    return bool(issue and _CUT_OFF_ISSUE_RE.search(issue))


def _normalize_display_placeholder(candidate: str) -> str:
    """Collapse ``...``, ``…``, or ``[?]`` to a single display-only ``?`` (never inventing length)."""
    return _PLACEHOLDER_SPAN_RE.sub("?", candidate.strip())


def _parse_partial_evidence_from_texts(
    texts: Sequence[str | None],
) -> tuple[str | None, str | None, str | None, bool]:
    """Extract generic ``(visible_prefix, visible_suffix, display_candidate, is_placeholder)``."""
    prefix: str | None = None
    suffix: str | None = None
    display_cand: str | None = None
    is_placeholder = False

    for text in texts:
        if not text:
            continue
        if prefix is None or suffix is None:
            m_bet = _BETWEEN_RE.search(text)
            if m_bet:
                prefix = m_bet.group(1).strip() or None
                suffix = m_bet.group(2).strip() or None
        if display_cand is None:
            m_qp = _QUOTED_PLACEHOLDER_RE.search(text)
            if m_qp:
                display_cand = _normalize_display_placeholder(m_qp.group(1))
                is_placeholder = True
            elif _PLACEHOLDER_SPAN_RE.search(text):
                display_cand = _normalize_display_placeholder(text)
                is_placeholder = True

    if display_cand is None and (prefix is not None and suffix is not None):
        display_cand = f"{prefix}?{suffix}"
        is_placeholder = True
    return prefix, suffix, display_cand, is_placeholder


def _load_pass1_instances(pass1_extract: dict[str, Any] | None) -> tuple[str, list[dict[str, Any]]]:
    if not isinstance(pass1_extract, dict):
        return "pass1", []
    resp = pass1_extract.get("response")
    if isinstance(resp, dict):
        model_id = str(resp.get("model_used") or "pass1")
        insts = resp.get("instances")
        if isinstance(insts, list):
            return model_id, [i for i in insts if isinstance(i, dict)]
    model_id = str(pass1_extract.get("model_used") or "pass1")
    insts = pass1_extract.get("instances")
    if isinstance(insts, list):
        return model_id, [i for i in insts if isinstance(i, dict)]
    return model_id, []


def _extract_crop_pass_issues(call_trace: dict[str, Any] | None) -> dict[str, list[dict[str, Any]]]:
    by_field: dict[str, list[dict[str, Any]]] = {}
    if not isinstance(call_trace, dict):
        return by_field
    for msg in call_trace.get("unresolved_issues") or []:
        if not isinstance(msg, str):
            continue
        m = _CROP_ISSUE_RE.match(msg.strip())
        if not m:
            continue
        cid, ft, obs_state, issue_text = (
            m.group(1),
            m.group(2).upper(),
            m.group(3).lower(),
            m.group(4),
        )
        by_field.setdefault(ft, []).append(
            {
                "pass": "targeted_crop",
                "instance_id": cid,
                "field_type": ft,
                "raw": None,
                "observation_state": obs_state,
                "issue": issue_text.strip() if issue_text else None,
            }
        )
    return by_field


def extract_partial_ocr_evidence(
    final_extract: ExtractResponse,
    *,
    pass1_extract: dict[str, Any] | None = None,
    call_trace: dict[str, Any] | None = None,
) -> list[OcrPartialEvidence]:
    """Recover non-mutating partial OCR evidence across Pass 1, Pass 2, and targeted crop."""
    pass1_model, pass1_insts = _load_pass1_instances(pass1_extract)
    crop_issues_by_field = _extract_crop_pass_issues(call_trace)

    crop_bbox_by_id: dict[str, list[int]] = {}
    if isinstance(call_trace, dict):
        for c in call_trace.get("crops") or []:
            if isinstance(c, dict) and isinstance(c.get("instance_id"), str):
                bb = c.get("crop_bbox_px")
                if isinstance(bb, list) and len(bb) == 4:
                    crop_bbox_by_id[c["instance_id"]] = [int(v) for v in bb]

    out: list[OcrPartialEvidence] = []
    for inst in final_extract.instances:
        ft = inst.type.value
        obs = inst.observation_state.value
        raw_kept = (
            None
            if inst.observation_state in (ObservationState.UNREADABLE, ObservationState.ABSENT)
            else inst.raw
        )

        # Match Pass 1 candidates strictly by same FieldType and spatial IoU (or identical ID)
        prev_cands: list[dict[str, Any]] = []
        matched_p1_texts: list[str | None] = []
        for p1 in pass1_insts:
            if p1.get("type") != ft:
                continue
            same_id = p1.get("instance_id") == inst.instance_id
            iou_val = 0.0
            if not same_id and isinstance(p1.get("polygon"), dict):
                try:
                    p1_poly = Polygon2D.model_validate(p1["polygon"])
                    iou_val = polygon_iou(inst.polygon, p1_poly)
                except Exception:  # noqa: BLE001
                    iou_val = 0.0
            if same_id or iou_val >= 0.30:
                prev_cands.append(
                    {
                        "pass": "pass1",
                        "model_used": pass1_model,
                        "instance_id": p1.get("instance_id"),
                        "raw": p1.get("raw"),
                        "observation_state": p1.get("observation_state"),
                        "issue": p1.get("issue"),
                        "iou_with_final": round(iou_val if not same_id else 1.0, 4),
                    }
                )
                matched_p1_texts.extend([p1.get("raw"), p1.get("issue")])

        crop_cands: list[dict[str, Any]] = []
        if obs in ("unreadable", "partial") or inst.issue:
            crop_cands = list(crop_issues_by_field.get(ft, []))
            prev_cands.extend(crop_cands)

        candidate_texts: list[str | None] = [
            inst.issue,
            inst.raw,
            *[c.get("issue") for c in crop_cands],
            *matched_p1_texts,
        ]
        vis_prefix, vis_suffix, disp_cand, disp_is_placeholder = _parse_partial_evidence_from_texts(
            candidate_texts
        )

        # If final raw is already visible/partial without a placeholder, keep disp_cand clear
        if raw_kept is not None and not _PLACEHOLDER_SPAN_RE.search(raw_kept):
            if obs == "visible" and not disp_is_placeholder:
                disp_cand = raw_kept
                disp_is_placeholder = False
            elif obs == "partial" and not disp_is_placeholder:
                disp_cand = raw_kept

        incomplete = is_incomplete_fragment_text(raw_kept, obs, inst.issue)

        if obs == "absent":
            status = "absent"
        elif obs == "unreadable":
            status = (
                "unreadable_with_partial_evidence"
                if (vis_prefix or vis_suffix or disp_cand)
                else "unreadable_no_text"
            )
        elif incomplete or obs == "partial":
            status = "partial_fragment"
        elif inst.issue:
            status = "flagged_uncertain"
        else:
            status = "clear"

        x0, y0, x1, y1 = _poly_bbox(inst.polygon)
        fallback_bbox = [
            math.floor(x0),
            math.floor(y0),
            math.ceil(x1),
            math.ceil(y1),
        ]
        crop_bbox = crop_bbox_by_id.get(inst.instance_id, fallback_bbox)

        verified_val = (
            inst.approved_value_ref
            if (
                inst.review_state in (ReviewState.CONFIRMED, ReviewState.EDITED)
                and inst.approved_value_ref
                and not incomplete
            )
            else None
        )
        requires_confirm = (
            inst.review_state not in (ReviewState.CONFIRMED, ReviewState.EDITED)
            or incomplete
            or inst.observation_state != ObservationState.VISIBLE
            or bool(inst.issue)
        )

        out.append(
            OcrPartialEvidence(
                instance_id=inst.instance_id,
                field_type=ft,
                raw=raw_kept,
                original_raw=inst.original_raw,
                previous_pass_candidates=prev_cands,
                visible_prefix=vis_prefix,
                visible_suffix=vis_suffix,
                display_candidate=disp_cand,
                display_is_placeholder=disp_is_placeholder,
                uncertainty_status=status,
                uncertainty_reason=inst.issue,
                verified_value=verified_val,
                is_incomplete_fragment=incomplete,
                is_vertical_text=_is_vertical_polygon(inst.polygon),
                crop_bbox_px=crop_bbox,
                requires_human_confirmation=requires_confirm,
            )
        )
    return out


def _encode_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    if arr.ndim == 2:
        Image.fromarray(arr, mode="L").save(buf, format="PNG")
    else:
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def generate_deterministic_crop_previews(
    foil_rgb: np.ndarray,
    polygon: Polygon2D,
    *,
    pad_px: int = 16,
    scale: int = 3,
) -> dict[str, bytes]:
    """Generate deterministic non-generative PNG inspection variants for a text box."""
    if foil_rgb.ndim != 3 or foil_rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB array (H, W, 3), got {foil_rgb.shape!r}")
    pad = max(0, int(pad_px))
    sc = max(1, min(8, int(scale)))
    h, w = foil_rgb.shape[:2]

    x0, y0, x1, y1 = _poly_bbox(polygon)
    cx0 = max(0, math.floor(x0) - pad)
    cy0 = max(0, math.floor(y0) - pad)
    cx1 = min(w, math.ceil(x1) + pad)
    cy1 = min(h, math.ceil(y1) + pad)
    if cx1 <= cx0 or cy1 <= cy0:
        raise ValueError("Polygon crop region is empty or outside image bounds")

    orig = np.ascontiguousarray(foil_rgb[cy0:cy1, cx0:cx1], dtype=np.uint8)
    is_vertical = (y1 - y0) > 1.6 * max(1.0, (x1 - x0))

    if is_vertical:
        oriented = cv2.rotate(orig, cv2.ROTATE_90_COUNTERCLOCKWISE)
        oriented_alt = cv2.rotate(orig, cv2.ROTATE_90_CLOCKWISE)
    else:
        oriented = orig
        oriented_alt = cv2.rotate(orig, cv2.ROTATE_180)

    ow, oh = max(1, oriented.shape[1] * sc), max(1, oriented.shape[0] * sc)
    mag = np.asarray(
        Image.fromarray(oriented, mode="RGB").resize((ow, oh), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )
    mag_alt = np.asarray(
        Image.fromarray(oriented_alt, mode="RGB").resize((ow, oh), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )

    # Derive enhanced inspection variants from the -90 CW upright rotation for vertical crops
    # (keeps both +90 CCW and -90 CW previews intact for human inspection).
    enhanced_base = mag_alt if is_vertical else mag

    # CLAHE contrast enhancement on LAB luminance channel
    lab = cv2.cvtColor(enhanced_base, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(4, 4))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    clahe_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    # Conservative unsharp mask (deterministic, zero hallucinated strokes)
    blur = cv2.GaussianBlur(enhanced_base, (0, 0), sigmaX=1.0)
    sharpened = cv2.addWeighted(enhanced_base, 1.45, blur, -0.45, 0)

    # Grayscale and adaptive threshold
    gray = cv2.cvtColor(enhanced_base, cv2.COLOR_RGB2GRAY)
    block = min(31, max(11, (min(gray.shape[0], gray.shape[1]) // 4) | 1))
    if block % 2 == 0:
        block += 1
    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=block,
        C=8,
    )

    return {
        "original": _encode_png(orig),
        "oriented_magnified": _encode_png(mag),
        "oriented_magnified_alt": _encode_png(mag_alt),
        "clahe_contrast": _encode_png(clahe_rgb),
        "sharpened": _encode_png(sharpened),
        "grayscale": _encode_png(gray),
        "adaptive_threshold": _encode_png(adaptive),
    }


def _classify_script(text: str | None) -> str:
    if not text:
        return "none"
    has_dev = bool(_DEVANAGARI_RE.search(text))
    has_lat = bool(_LATIN_RE.search(text))
    if has_dev and has_lat:
        return "mixed"
    if has_dev:
        return "devanagari"
    if has_lat:
        return "latin"
    return "numeric_or_symbol"


def _audit_single_strip(strip_id: str, strip_dir: Path, samples_dir: Path) -> dict[str, Any]:
    ext_path = strip_dir / "extraction.json"
    if not ext_path.exists():
        return {"strip_id": strip_id, "status": "MISSING_EXTRACTION"}

    raw_json = json.loads(ext_path.read_text(encoding="utf-8"))
    if raw_json.get("status") == "EXCLUDED_PENDING_PII_CONFIRMATION":
        return {
            "strip_id": strip_id,
            "status": "EXCLUDED_PENDING_PII_CONFIRMATION",
            "cloud_calls_made": 0,
            "reason": raw_json.get(
                "reason",
                "Excluded pending human PII review of handwritten annotations.",
            ),
            "requires_human_confirmation": True,
        }

    ext_resp = ExtractResponse.model_validate(raw_json)
    p1_path = strip_dir / "pass1_extraction.json"
    ct_path = strip_dir / "call_trace.json"
    pass1_json = json.loads(p1_path.read_text(encoding="utf-8")) if p1_path.exists() else None
    trace_json = json.loads(ct_path.read_text(encoding="utf-8")) if ct_path.exists() else None

    evidence = extract_partial_ocr_evidence(
        ext_resp, pass1_extract=pass1_json, call_trace=trace_json
    )
    ev_by_id = {e.instance_id: e for e in evidence}

    # Check source image dims
    rev_w, rev_h = float(ext_resp.revision.width), float(ext_resp.revision.height)
    source_name = (
        trace_json.get("source_filename") if isinstance(trace_json, dict) else None
    ) or f"{strip_id}_foil.jpg"
    sample_file = samples_dir / source_name
    img_dims: list[int] | None = None
    if sample_file.exists():
        with Image.open(sample_file) as im:
            im = ImageOps.exif_transpose(im)
            img_dims = [im.width, im.height]

    # Consistency / alias analysis (reusing production validation helper)
    contradictory_fields, blockers, alias_notes = _analyze_field_consistency(ext_resp.instances)

    # Duplicate overlap pairs (same FieldType, IoU >= 0.40)
    dup_pairs: list[dict[str, Any]] = []
    for i in range(len(ext_resp.instances)):
        for j in range(i + 1, len(ext_resp.instances)):
            a, b = ext_resp.instances[i], ext_resp.instances[j]
            if a.type != b.type:
                continue
            iou = polygon_iou(a.polygon, b.polygon)
            if iou >= 0.40:
                dup_pairs.append(
                    {
                        "instance_a": a.instance_id,
                        "instance_b": b.instance_id,
                        "field_type": a.type.value,
                        "iou": round(iou, 4),
                    }
                )

    per_occurrence: list[dict[str, Any]] = []
    mfg_mrp_qty_leaks: list[dict[str, Any]] = []
    incomplete_fragments: list[dict[str, Any]] = []
    script_counts: Counter[str] = Counter()
    uncertainty_counts: Counter[str] = Counter()
    field_counts: Counter[str] = Counter()

    for inst in ext_resp.instances:
        ev = ev_by_id[inst.instance_id]
        x0, y0, x1, y1 = _poly_bbox(inst.polygon)
        bw, bh = max(0.0, x1 - x0), max(0.0, y1 - y0)
        area = bw * bh
        script = _classify_script(inst.raw)
        script_counts[script] += 1
        uncertainty_counts[ev.uncertainty_status] += 1
        field_counts[inst.type.value] += 1

        # Generic MFG/MRP/QTY misclassification checks
        leak_flags: list[str] = []
        if inst.raw:
            if inst.type == FieldType.EXPIRY and _MFG_RE.search(inst.raw):
                leak_flags.append("mfg_labeled_as_expiry")
            if inst.type == FieldType.BATCH and _MRP_RE.search(inst.raw):
                leak_flags.append("mrp_labeled_as_batch")
            if inst.type == FieldType.STRENGTH and _QTY_RE.search(inst.raw):
                leak_flags.append("qty_labeled_as_strength")
        if leak_flags:
            mfg_mrp_qty_leaks.append(
                {
                    "instance_id": inst.instance_id,
                    "field_type": inst.type.value,
                    "raw": inst.raw,
                    "flags": leak_flags,
                }
            )
        if ev.is_incomplete_fragment:
            incomplete_fragments.append(
                {
                    "instance_id": inst.instance_id,
                    "field_type": inst.type.value,
                    "raw": ev.raw,
                    "display_candidate": ev.display_candidate,
                    "observation_state": inst.observation_state.value,
                    "reason": ev.uncertainty_reason,
                }
            )

        touches_border = x0 <= 2.0 or y0 <= 2.0 or x1 >= rev_w - 2.0 or y1 >= rev_h - 2.0
        per_occurrence.append(
            {
                "instance_id": inst.instance_id,
                "field_type": inst.type.value,
                "raw": ev.raw,
                "display_candidate": ev.display_candidate,
                "display_is_placeholder": ev.display_is_placeholder,
                "observation_state": inst.observation_state.value,
                "review_state": inst.review_state.value,
                "script": script,
                "is_vertical_text": ev.is_vertical_text,
                "is_incomplete_fragment": ev.is_incomplete_fragment,
                "bbox_px": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                "size_px": [round(bw, 2), round(bh, 2)],
                "area_px2": round(area, 2),
                "touches_image_border": touches_border,
                "uncertainty_status": ev.uncertainty_status,
                "uncertainty_reason": ev.uncertainty_reason,
                "visible_prefix": ev.visible_prefix,
                "visible_suffix": ev.visible_suffix,
                "previous_pass_candidates": ev.previous_pass_candidates,
                "leak_flags": leak_flags,
                "requires_human_confirmation": ev.requires_human_confirmation,
            }
        )

    return {
        "strip_id": strip_id,
        "status": "AUDITED_OFFLINE",
        "source_filename": source_name,
        "sample_image_size_px": img_dims,
        "revision_id": ext_resp.revision.revision_id,
        "revision_size_px": [rev_w, rev_h],
        "model_used": ext_resp.model_used,
        "evidence_level": ext_resp.revision.evidence_level.value,
        "instance_count": len(ext_resp.instances),
        "field_counts": dict(field_counts),
        "script_counts": dict(script_counts),
        "uncertainty_counts": dict(uncertainty_counts),
        "incomplete_fragments": incomplete_fragments,
        "mfg_mrp_qty_leaks": mfg_mrp_qty_leaks,
        "duplicate_overlap_pairs": dup_pairs,
        "contradictory_fields": contradictory_fields,
        "consistency_blockers": blockers,
        "name_alias_notes": alias_notes,
        "partial_evidence": [e.model_dump() for e in evidence],
        "occurrences": per_occurrence,
        "vertical_text_count": sum(1 for e in evidence if e.is_vertical_text),
        "unreadable_count": sum(
            1 for i in ext_resp.instances if i.observation_state == ObservationState.UNREADABLE
        ),
        "partial_count": sum(
            1 for i in ext_resp.instances if i.observation_state == ObservationState.PARTIAL
        ),
    }


def audit_cached_extractions(live_runs_dir: Path, samples_dir: Path) -> dict[str, Any]:
    """Audit all cached Stage 4 live extractions deterministically (zero API calls)."""
    strip_dirs = sorted(p for p in live_runs_dir.iterdir() if p.is_dir())
    strips_report: dict[str, Any] = {}
    for sd in strip_dirs:
        strips_report[sd.name] = _audit_single_strip(sd.name, sd, samples_dir)

    return {
        "schema_version": "stage5.ocr_audit.v1",
        "gemini_calls_made": 0,
        "reference_status": "ai_candidate_unconfirmed",
        "formal_metrics_allowed": False,
        "disclaimer": (
            "Offline deterministic audit of cached Stage 4 extractions. Zero historical "
            "records were mutated and zero characters were invented. Unreadable values "
            "remain raw=null internally pending explicit human physical-strip verification."
        ),
        "strips": strips_report,
    }
