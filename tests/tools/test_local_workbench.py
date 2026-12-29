"""Tests for the standalone localhost StripLint Stage 5 engineering workbench."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tools.local_workbench.app import app

client = TestClient(app)


def test_health_and_samples_listing() -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["gemini_calls_made"] == 0

    sr = client.get("/api/samples")
    assert sr.status_code == 200
    ids = {s["sample_id"] for s in sr.json()["samples"]}
    assert {"synth_cg", "synth_ab", "strip01", "strip02", "strip03", "strip04"}.issubset(ids)
    assert sr.json()["gemini_calls_budget_remaining"] == 0


def test_index_has_zero_external_urls() -> None:
    r = client.get("/")
    assert r.status_code == 200
    body = r.text
    assert "http://" not in body and "https://" not in body
    assert "1. DETECT" in body and "4. OPTIMIZE" in body and "5. COMPARE" in body


def test_synthetic_ab_fixed_budget_and_cg_additional_budget_real_solver() -> None:
    # Mode A: AB -> CH (0.0 mm^2 extra area)
    r_ab = client.post(
        "/api/optimize/synth_ab",
        json={"mode": "fixed_budget", "allow_relocation": True, "protect_floors": True},
    )
    assert r_ab.status_code == 200
    res_ab = r_ab.json()["result"]
    assert res_ab["solver_status"] == "OPTIMAL"
    assert res_ab["independent_check_passed"] is True
    assert res_ab["added_area_mm2"] == pytest.approx(0.0, abs=1e-6)
    assert res_ab["optimized_kpi"]["joint_successes"] == 50

    # Mode B: CG -> BEG (+240 mm^2 movable)
    r_cg = client.post(
        "/api/optimize/synth_cg",
        json={
            "mode": "additional_budget",
            "extra_copies": 1,
            "allow_relocation": True,
            "protect_floors": True,
        },
    )
    assert r_cg.status_code == 200
    res_cg = r_cg.json()["result"]
    assert res_cg["solver_status"] == "OPTIMAL"
    assert res_cg["independent_check_passed"] is True
    assert res_cg["optimized_kpi"]["joint_successes"] == 114
    assert res_cg["added_area_mm2"] == pytest.approx(240.0, abs=1e-3)

    # Fragment comparison on a newly recovered event requires the matching opt_run_id
    opt_run_id = r_cg.json()["opt_run_id"]
    assert opt_run_id
    assert res_cg["newly_recovered_event_ids"]
    eid = res_cg["newly_recovered_event_ids"][0]
    cells = r_cg.json()["event_cells"][eid]
    r_cmp = client.post(
        "/api/compare-fragment/synth_cg",
        json={"opt_run_id": opt_run_id, "outgoing_cells": cells},
    )
    assert r_cmp.status_code == 200
    assert r_cmp.json()["recovered_joint"] is True

    # Missing, bogus, or cross-sample opt_run_id MUST be rejected (409) to prevent stale results
    assert (
        client.post("/api/compare-fragment/synth_cg", json={"outgoing_cells": cells}).status_code
        == 409
    )
    assert (
        client.post(
            "/api/compare-fragment/synth_cg",
            json={"opt_run_id": "run-nonexistent", "outgoing_cells": cells},
        ).status_code
        == 409
    )
    assert (
        client.post(
            "/api/compare-fragment/synth_ab",
            json={"opt_run_id": opt_run_id, "outgoing_cells": cells},
        ).status_code
        == 409
    )

    # A subsequent failed optimization on synth_cg invalidates the prior run!
    r_bad = client.post(
        "/api/optimize/synth_cg",
        json={"mode": "additional_budget", "extra_copies": -1},
    )
    assert r_bad.status_code == 422
    # Next request on unknown sample or failing validation invalidates cached synth_cg runs too:
    assert client.post(
        "/api/optimize/synth_cg",
        json={"mode": "min_budget_target", "target_joint_fraction": 0.999999, "extra_copies": 0},
    ).status_code in (200, 422)
    # Verify previous run_id is gone after new optimize call
    assert (
        client.post(
            "/api/compare-fragment/synth_cg",
            json={"opt_run_id": opt_run_id, "outgoing_cells": cells},
        ).status_code
        == 409
    )


def test_synthetic_cg_mode_c_min_budget_frontier() -> None:
    r = client.post(
        "/api/optimize/synth_cg",
        json={
            "mode": "min_budget_target",
            "target_joint_fraction": 0.35,
            "extra_copies": 2,
            "allow_relocation": True,
            "protect_floors": True,
        },
    )
    assert r.status_code == 200
    res = r.json()["result"]
    assert res["frontier"]
    assert res["frontier"][0]["independent_check_passed"] is True
    assert res["frontier"][0]["selected_instances"]


@pytest.mark.skipif(
    not Path("tmp/real_samples/strip02_foil.jpg").exists(),
    reason="Local gitignored real sample photos absent",
)
def test_real_photo_detection_warp_ocr_preview_and_unconfirmed_audit_refusal() -> None:
    r = client.get("/api/samples/strip02")
    assert r.status_code == 200
    d = r.json()
    assert len(d["pockets"]) == 5
    # Verify tight Stage 5 foil quad does not extend to desk right edge x=899
    max_x = max(p[0] for p in d["foil_quad"]["corners_tl_tr_br_bl_px"])
    assert max_x < 780.0
    # Verify partial batch OCR evidence recovered
    batch_ev = next(e for e in d["ocr_evidence"] if e["field_type"] == "BATCH")
    assert batch_ev["raw"] is None
    assert batch_ev["visible_prefix"] == "5S"
    assert batch_ev["visible_suffix"] == "2437"
    assert batch_ev["display_is_placeholder"] is True

    # Deterministic crop preview PNG
    r_crop = client.get(
        f"/api/ocr-preview/strip02/{batch_ev['instance_id']}/oriented_magnified_alt"
    )
    assert r_crop.status_code == 200
    assert r_crop.content.startswith(b"\x89PNG")

    # Genuine perspective-warped RGBA overlay PNG
    r_warp = client.get("/api/warp/strip02?transform=h_flip")
    assert r_warp.status_code == 200
    assert r_warp.content.startswith(b"\x89PNG")

    # Unconfirmed real-photo audit MUST be refused (422)
    r_aud = client.post("/api/audit/strip02", json={"bundle": {}})
    assert r_aud.status_code == 422

    # strip04 remains excluded from cloud extraction
    r4 = client.get("/api/samples/strip04")
    assert r4.status_code == 200
    assert r4.json()["cloud_status"] == "EXCLUDED_PENDING_PII_CONFIRMATION"
    assert r4.json()["extraction"] is None

    # strip04 seam adjustment MUST return real adjusted cells/seams clearing cavity cuts
    d4 = r4.json()
    r_adj = client.post(
        "/api/geometry/project",
        json={
            "sample_id": "strip04",
            "front_size_px": d4["front_size_px"],
            "foil_corners_tl_tr_br_bl_px": d4["foil_quad"]["corners_tl_tr_br_bl_px"],
            "transform": d4["default_transform"],
            "pockets": d4["pockets"],
            "adjust_cavities": True,
        },
    )
    assert r_adj.status_code == 200
    adj_data = r_adj.json()
    assert adj_data["seam_adjustment"]["feasible"] is True
    # Track B's glare-protrusion clipping may already leave zero cavity-cut violations,
    # so adjustment is only needed when the raw Voronoi partition had violations.
    assert adj_data["topology_validation"]["cavity_cut_violations"] == []


@pytest.mark.skipif(
    not Path("tmp/real_samples/strip03_foil.png").exists(),
    reason="Local gitignored real sample photos absent",
)
def test_real_photo_confirmed_audit_and_design_simulation_e2e_via_api() -> None:
    """Prove revision_digest + sanitized artifact_digest + LOCKED overlaps work end-to-end."""
    r = client.get("/api/samples/strip03")
    assert r.status_code == 200
    d = r.json()
    ext = d["extraction"]
    assert ext["revision"].get("revision_digest")

    # Build a synthetic confirmation purely in memory for API plumbing test
    # (never persisted to disk or presented as human confirmation).
    bundle = {
        "schema_version": "stage4b.v1",
        "status": "REVIEWER_CONFIRMED",
        "strip_id": "strip03",
        "human_confirmation_required": True,
        "confirmed": True,
        "reviewer": "pytest_e2e_api",
        "review_notes": "In-memory API wiring check only",
        "source_extraction_path": "tmp/real_results_stage4/live_runs/strip03/extraction.json",
        "cloud_status": d["cloud_status"],
        "source_revision_id": ext["revision"]["revision_id"],
        "source_revision_digest": ext["revision"]["revision_digest"],
        "source_artifact_digest": ext["revision"]["artifact_digest"],
        "foil_rectification_proposal": {
            "confirmed": True,
            "corners_tl_tr_br_bl_px": d["foil_quad"]["corners_tl_tr_br_bl_px"],
            "applied_foil_corners_digest": d["foil_quad"]["applied_foil_corners_digest"],
            "unit": "px",
            "scale_calibrated": False,
        },
        "orientation_correspondence": {
            "confirmed": True,
            "selected_transform": d["default_transform"],
            "mirror_verified": True,
        },
        "pocket_proposals": {
            "confirmed": True,
            "front_strip_quad_px": d["front_quad"]["corners_tl_tr_br_bl_px"],
            "front_rectified_size_px": d["front_size_px"],
            "items": [{**p, "confirmed": True} for p in d["pockets"]],
        },
        "cell_partition_proposal": {
            "confirmed": True,
            "status": "REVIEWER_CONFIRMED",
            "partition_mode": "voronoi_from_front_pockets",
            "geometry_id": "geom-strip03-api-test",
            "unit": "px",
            "path_policy": "unrestricted_shared_edge",
            "applied_transform": d["default_transform"],
            "applied_foil_corners_digest": d["foil_quad"]["applied_foil_corners_digest"],
            "outline_polygon": d["outline_polygon"],
            "cells": d["cells"],
            "seam_polylines": d["seam_polylines"],
        },
        "instance_confirmations": [
            {
                "confirmed": True,
                "coordinate_frame": "foil_image",
                "instance_id": inst["instance_id"],
                "type": inst["type"],
                "original_raw": inst["original_raw"],
                "raw": inst["raw"],
                "approved_value_ref": (
                    "REF_NAME_TEST" if inst["type"] == "NAME" else inst.get("approved_value_ref")
                ),
                "semantic_group": inst.get("semantic_group"),
                "observation_state": inst["observation_state"],
                "review_state": "confirmed",
                "polygon": inst["polygon"],
                "issue": inst.get("issue"),
            }
            for inst in ext["instances"]
        ],
    }
    # Slightly pad foil corners in memory if any cached extraction polygon touches outer border
    r_aud = client.post("/api/audit/strip03", json={"bundle": bundle})
    assert r_aud.status_code == 200, r_aud.text
    aud = r_aud.json()
    assert aud["evidence_level"] == "photo_audit"

    # Real-photo -> hypothetical DESIGN_SIMULATION -> real CP-SAT optimize (with LOCKED overlaps!)
    r_opt = client.post(
        "/api/optimize/strip03",
        json={
            "mode": "additional_budget",
            "granularity": "independent_fields",
            "extra_copies": 1,
            "bundle": bundle,
            "assumptions": {
                "assumptions_accepted_by_reviewer": True,
                "reviewer": "pytest_e2e_api",
                "strip_width_mm": 100.0,
                "strip_height_mm": 75.0,
                "pocket_margin_mm": 0.5,
                "placement_granularity": "independent_fields",
            },
        },
    )
    assert r_opt.status_code == 200, r_opt.text
    opt_res = r_opt.json()["result"]
    assert opt_res["evidence_level"] == "design_simulation"
    assert opt_res["independent_check_passed"] is True


@pytest.mark.skipif(
    not Path("tmp/real_samples/strip02_ruler.jpg").exists(),
    reason="Local gitignored real sample photos absent",
)
def test_stage5b_ruler_endpoints_and_one_click_auto_analyze_real_strips() -> None:
    # 1. Ruler endpoint + PNG overlay + 2-point fallback
    r_ruler = client.get("/api/ruler/strip02")
    assert r_ruler.status_code == 200
    rd = r_ruler.json()
    assert rd["status"] == "calibrated_single_axis"
    assert rd["reliable"] is True
    assert 40.0 < rd["strip_width_mm"] < 55.0
    assert 70.0 < rd["strip_height_mm"] < 82.0

    r_ov = client.get("/api/ruler/strip02/overlay")
    assert r_ov.status_code == 200
    assert r_ov.content.startswith(b"\x89PNG")

    # 2. One-click auto-analyze for Azimax (strip02: 5 irregular pockets, BATCH placeholder preserved!)
    r_az = client.post(
        "/api/auto-analyze/strip02",
        json={"mode": "additional_budget", "granularity": "independent_fields", "extra_copies": 1},
    )
    assert r_az.status_code == 200, r_az.text
    az = r_az.json()
    assert az["sample_id"] == "strip02"
    assert az["pii_hold"] is False
    assert az["measurement_source"] == "ruler_direct_parallel"
    az_opt = az["optimization"]
    assert az_opt["is_provisional_simulation"] is True
    assert az_opt["opt_run_id"]
    az_geom = az_opt["result"]["baseline_snapshot"]["geometry"]
    assert len(az_geom["cells"]) == 5
    # Cavity keep-out polygons MUST be populated on real cells so allow_printing_over_cavities works!
    assert sum(1 for c in az_geom["cells"] if c.get("pocket_keep_out") is not None) == 5
    assert az_opt["result"]["independent_check_passed"] is True
    assert az_opt["result"]["solver_status"] in ("OPTIMAL", "FEASIBLE")
    assert any(
        "SYNTHETIC_PLACEHOLDER" in (inst["raw"] or "")
        for inst in az_opt["result"]["baseline_snapshot"]["instances"]
        if inst["type"] == "BATCH"
    )
    # Fixed-sites-only MUST NOT spuriously return INFEASIBLE on real photos!
    r_az_fix = client.post(
        "/api/auto-analyze/strip02",
        json={
            "mode": "additional_budget",
            "granularity": "independent_fields",
            "extra_copies": 1,
            "fixed_sites_only": True,
        },
    )
    assert r_az_fix.status_code == 200, r_az_fix.text
    assert r_az_fix.json()["optimization"]["result"]["solver_status"] == "OPTIMAL"

    # allow_printing_over_cavities=False MUST actually restrict anchors relative to True!
    r_az_nocav = client.post(
        "/api/auto-analyze/strip02",
        json={
            "mode": "additional_budget",
            "granularity": "independent_fields",
            "extra_copies": 1,
            "allow_printing_over_cavities": False,
            "pocket_margin_mm": 0.5,
        },
    )
    assert r_az_nocav.status_code in (200, 422)
    if r_az_nocav.status_code == 200:
        n_true = sum(az_opt["anchor_count_by_field"].values())
        n_false = sum(r_az_nocav.json()["optimization"]["anchor_count_by_field"].values())
        assert n_false < n_true

    # Original cached extraction stays completely unmutated with raw=None on BATCH
    s2 = client.get("/api/samples/strip02").json()
    b_ev = next(e for e in s2["ocr_evidence"] if e["field_type"] == "BATCH")
    assert b_ev["raw"] is None
    assert b_ev["visible_prefix"] == "5S" and b_ev["visible_suffix"] == "2437"

    # 3. One-click auto-analyze for Dolo (strip01: 15 pockets)
    r_do = client.post(
        "/api/auto-analyze/strip01",
        json={"mode": "additional_budget", "granularity": "independent_fields", "extra_copies": 1},
    )
    assert r_do.status_code == 200, r_do.text
    do_opt = r_do.json()["optimization"]
    assert len(do_opt["result"]["baseline_snapshot"]["geometry"]["cells"]) == 15
    assert do_opt["result"]["independent_check_passed"] is True

    # 4. One-click auto-analyze for Diamox (strip03: 15 pockets)
    r_di = client.post(
        "/api/auto-analyze/strip03",
        json={"mode": "additional_budget", "granularity": "independent_fields", "extra_copies": 1},
    )
    assert r_di.status_code == 200, r_di.text
    di_opt = r_di.json()["optimization"]
    assert len(di_opt["result"]["baseline_snapshot"]["geometry"]["cells"]) == 15
    assert di_opt["result"]["independent_check_passed"] is True

    # 5. strip04 stays strictly on PII HOLD (zero optimization run)
    r_v4 = client.post("/api/auto-analyze/strip04", json={})
    assert r_v4.status_code == 200
    v4 = r_v4.json()
    assert v4["pii_hold"] is True
    assert v4["optimization"] is None

    # 6. Rectified foil photo overlay PNG
    r_rf = client.get("/api/rectified-foil/strip02")
    assert r_rf.status_code == 200
    assert r_rf.content.startswith(b"\x89PNG")

    # 7. Friendly error structure when formal real-photo optimize is called without confirmations
    r_ref = client.post("/api/optimize/strip02", json={"mode": "additional_budget"})
    assert r_ref.status_code == 422
    detail = r_ref.json()["detail"]
    assert isinstance(detail, dict)
    assert "summary" in detail and isinstance(detail["items"], list) and detail["items"]

    # 8. Two-point fallback invalidates prior opt_run_id!
    r_tp = client.post(
        "/api/ruler/strip02/two-point",
        json={"p1_px": [100.0, 100.0], "p2_px": [100.0, 470.0], "known_distance_mm": 50.0},
    )
    assert r_tp.status_code == 200
    assert r_tp.json()["status"] == "calibrated_two_point"
    assert (
        client.post(
            "/api/compare-fragment/strip02",
            json={"opt_run_id": az_opt["opt_run_id"], "outgoing_cells": ["C01"]},
        ).status_code
        == 409
    )
