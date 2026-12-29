"""Tests for StripLint's core deterministic engine and mocked vision endpoints."""

from __future__ import annotations

import base64
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from backend.api.errors import MAX_EXTRACT_BASE64_CHARS
from backend.api.main import APP_VERSION, _request_body_limit, app
from backend.vision import (
    AuthorizationDeniedError,
    ImageSecurityError,
    ModelOperationalError,
    VisualTestError,
)
from shared.schemas import (
    AuditPlan,
    ExtractResponse,
    VisualTestResponse,
)
from shared.schemas.enums import (
    FieldType,
    ObservationState,
    ReviewState,
)
from shared.schemas.fixtures.builder import build_canonical_2x5_design
from shared.schemas.geometry import Point2D, Polygon2D
from shared.schemas.models import Instance, ProcessProfile, RepetitionBounds

client = TestClient(app)


def _make_sample_extract_response(design_id: str = "d-1") -> ExtractResponse:
    snap = build_canonical_2x5_design("CG")
    inst = Instance(
        instance_id="inst-name-1",
        type=FieldType.NAME,
        raw="DemoDrug",
        observation_state=ObservationState.VISIBLE,
        review_state=ReviewState.UNREVIEWED,
        polygon=Polygon2D(
            points=[
                Point2D(x=5.0, y=5.0),
                Point2D(x=25.0, y=5.0),
                Point2D(x=25.0, y=15.0),
                Point2D(x=5.0, y=15.0),
            ]
        ),
    )
    return ExtractResponse(
        revision=snap.revision.model_copy(update={"design_id": design_id}),
        instances=[inst],
        model_used="gemini-helium",
        fallback_triggered=False,
        unresolved_issues=[],
        manual_review_required=False,
    )


def test_health_and_security_headers() -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "version": APP_VERSION, "ready": True}
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["referrer-policy"] == "strict-origin-when-cross-origin"


def test_api_prefix_parity_and_cors() -> None:
    r = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert r.status_code == 200
    assert r.json()["ready"] is True
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"

    # Unlisted origin must not receive allow-origin header
    r_bad_origin = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert r_bad_origin.status_code == 200
    assert "access-control-allow-origin" not in r_bad_origin.headers


def test_fixtures_and_alias_and_404() -> None:
    r1 = client.get("/fixtures/CG")
    r2 = client.get("/fixture/cg")
    r3 = client.get("/api/fixtures/BEG")
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 200
    assert r1.json()["revision_digest"] == r2.json()["revision_digest"]
    assert r3.json()["revision"]["design_id"]

    assert client.get("/fixtures/INVALID").status_code == 404
    assert client.get("/fixture/INVALID").status_code == 404


def test_compare_and_alias() -> None:
    r1 = client.get("/compare/BEG?baseline_code=CG")
    r2 = client.get("/compare?candidate_code=BEG&baseline_code=CG")
    r3 = client.get("/api/compare/BEG?baseline_code=CG")
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 200
    assert r1.json() == r2.json() == r3.json()
    delta = r1.json()
    assert len(delta["joint_gained_ids"]) - len(delta["joint_lost_ids"]) == 66  # 114 - 48

    assert client.get("/compare/NOPE?baseline_code=CG").status_code == 404


def test_validate_and_audit_canonical_cg() -> None:
    snap = build_canonical_2x5_design("CG")
    r_val = client.post(
        "/validate",
        json={
            "revision": snap.revision.model_dump(mode="json"),
            "geometry": snap.geometry.model_dump(mode="json"),
            "instances": [i.model_dump(mode="json") for i in snap.instances],
            "process_profile": snap.process_profile.model_dump(mode="json"),
        },
    )
    assert r_val.status_code == 200
    assert r_val.json()["valid"] is True

    plan = AuditPlan(plan_id="api-test-cg")
    r_aud = client.post(
        "/audit",
        json={
            "revision": snap.revision.model_dump(mode="json"),
            "geometry": snap.geometry.model_dump(mode="json"),
            "instances": [i.model_dump(mode="json") for i in snap.instances],
            "process_profile": snap.process_profile.model_dump(mode="json"),
            "plan": plan.model_dump(mode="json"),
        },
    )
    assert r_aud.status_code == 200
    body = r_aud.json()
    pops = body["bundle"]["population_summary"]
    assert pops["rectangular"]["total_events"] == 44
    assert pops["all_connected"]["total_events"] == 274
    assert pops["connected_stock"]["total_events"] == 90
    assert pops["all_connected"]["joint_successes"] == 48
    assert len(body["bundle_digest"]) >= 8
    assert body["revision_digest"] == snap.revision.revision_digest


def test_replay_abc_fg_deij_h_peak_5() -> None:
    snap = build_canonical_2x5_design("CG")
    plan = AuditPlan(plan_id="api-replay-cg")
    r = client.post(
        "/replay",
        json={
            "revision": snap.revision.model_dump(mode="json"),
            "geometry": snap.geometry.model_dump(mode="json"),
            "instances": [i.model_dump(mode="json") for i in snap.instances],
            "plan": plan.model_dump(mode="json"),
            "traces": [
                {
                    "trace_id": "trace-1",
                    "steps": [
                        {
                            "parent_component_cells": [
                                "A",
                                "B",
                                "C",
                                "D",
                                "E",
                                "F",
                                "G",
                                "H",
                                "I",
                                "J",
                            ],
                            "outgoing_cells": ["A", "B", "C"],
                        },
                        {
                            "parent_component_cells": ["D", "E", "F", "G", "H", "I", "J"],
                            "outgoing_cells": ["F", "G"],
                        },
                        {
                            "parent_component_cells": ["D", "E", "H", "I", "J"],
                            "outgoing_cells": ["D", "E", "I", "J"],
                        },
                    ],
                }
            ],
        },
    )
    assert r.status_code == 200
    trace_res = r.json()["results"][0]
    assert trace_res["peak_incomplete_stock_units"] == 5


def test_optimize_cgj_beg_and_stale_digest_400() -> None:
    snap = build_canonical_2x5_design("CG")
    plan = AuditPlan(plan_id="api-opt-cg")
    # Fixed-site CGJ -> 106/274 (3-packet budget = 3 * 240 mm^2)
    proc_3pkt = ProcessProfile.model_validate(
        {
            **snap.process_profile.model_dump(mode="json"),
            "repetition_bounds": [
                RepetitionBounds(field=rb.field, min_copies=rb.min_copies, max_copies=3).model_dump(
                    mode="json"
                )
                for rb in snap.process_profile.repetition_bounds
            ],
            "area_limits_mm2": {"registered_artwork": 720.0},
        }
    )
    r_aud = client.post(
        "/audit",
        json={
            "revision": snap.revision.model_dump(mode="json"),
            "geometry": snap.geometry.model_dump(mode="json"),
            "instances": [i.model_dump(mode="json") for i in snap.instances],
            "process_profile": proc_3pkt.model_dump(mode="json"),
            "plan": plan.model_dump(mode="json"),
        },
    )
    assert r_aud.status_code == 200
    audit_digest = r_aud.json()["bundle_digest"]

    proc_fixed = proc_3pkt
    r_cgj = client.post(
        "/optimize",
        json={
            "revision": snap.revision.model_dump(mode="json"),
            "geometry": snap.geometry.model_dump(mode="json"),
            "instances": [i.model_dump(mode="json") for i in snap.instances],
            "process_profile": proc_fixed.model_dump(mode="json"),
            "plan": plan.model_dump(mode="json"),
            "audit_digest": audit_digest,
            "allow_relocation": False,
        },
    )
    assert r_cgj.status_code == 200
    cgj_body = r_cgj.json()
    assert cgj_body["independent_check_passed"] is True
    assert cgj_body["bundle"]["population_summary"]["all_connected"]["joint_successes"] == 106

    # Relocated BEG -> 114/274
    proc_reloc = proc_3pkt
    r_beg = client.post(
        "/optimize",
        json={
            "revision": snap.revision.model_dump(mode="json"),
            "geometry": snap.geometry.model_dump(mode="json"),
            "instances": [i.model_dump(mode="json") for i in snap.instances],
            "process_profile": proc_reloc.model_dump(mode="json"),
            "plan": plan.model_dump(mode="json"),
            "audit_digest": audit_digest,
            "allow_relocation": True,
        },
    )
    assert r_beg.status_code == 200
    beg_body = r_beg.json()
    assert beg_body["independent_check_passed"] is True
    assert beg_body["bundle"]["population_summary"]["all_connected"]["joint_successes"] == 114

    # Stale audit_digest rejected with 400
    r_stale = client.post(
        "/optimize",
        json={
            "revision": snap.revision.model_dump(mode="json"),
            "geometry": snap.geometry.model_dump(mode="json"),
            "instances": [i.model_dump(mode="json") for i in snap.instances],
            "process_profile": proc_reloc.model_dump(mode="json"),
            "plan": plan.model_dump(mode="json"),
            "audit_digest": "deadbeefdeadbeef",
            "allow_relocation": True,
        },
    )
    assert r_stale.status_code == 400


def test_budget_target_035() -> None:
    snap = build_canonical_2x5_design("CG")
    plan = AuditPlan(plan_id="api-budget-cg")
    r_aud = client.post(
        "/audit",
        json={
            "revision": snap.revision.model_dump(mode="json"),
            "geometry": snap.geometry.model_dump(mode="json"),
            "instances": [i.model_dump(mode="json") for i in snap.instances],
            "process_profile": snap.process_profile.model_dump(mode="json"),
            "plan": plan.model_dump(mode="json"),
        },
    )
    audit_digest = r_aud.json()["bundle_digest"]
    r_bud = client.post(
        "/budget",
        json={
            "revision": snap.revision.model_dump(mode="json"),
            "geometry": snap.geometry.model_dump(mode="json"),
            "instances": [i.model_dump(mode="json") for i in snap.instances],
            "process_profile": snap.process_profile.model_dump(mode="json"),
            "plan": plan.model_dump(mode="json"),
            "audit_digest": audit_digest,
            "target_joint_fraction": 0.35,
            "max_extra_copies": 4,
            "allow_relocation": True,
        },
    )
    assert r_bud.status_code == 200
    frontier = r_bud.json()["frontier"]
    assert frontier
    assert any(pt["achieved_joint_fraction"] >= 0.35 for pt in frontier)


def test_extract_mocked_and_error_mappings(monkeypatch: pytest.MonkeyPatch) -> None:
    sample_resp = _make_sample_extract_response("ext-ok")
    mock_ok = AsyncMock(return_value=sample_resp)
    monkeypatch.setattr("backend.api.main.extract", mock_ok)

    payload = {
        "design_id": "ext-ok",
        "product_id": "prod-1",
        "source_authorized": True,
        "source_permission": "authorized_user_upload",
        "image_base64": base64.b64encode(b"fake-png").decode("ascii"),
        "mime_type": "image/png",
    }
    r_ok = client.post("/extract", json=payload)
    assert r_ok.status_code == 200
    assert r_ok.json()["model_used"] == "gemini-helium"

    # Oversized base64 rejected BEFORE calling extract
    mock_ok.reset_mock()
    oversized = {**payload, "image_base64": "A" * (MAX_EXTRACT_BASE64_CHARS + 1)}
    r_413 = client.post("/extract", json=oversized)
    assert r_413.status_code == 413
    mock_ok.assert_not_called()

    # AuthorizationDeniedError -> 403
    monkeypatch.setattr(
        "backend.api.main.extract",
        AsyncMock(side_effect=AuthorizationDeniedError("Source not authorized.")),
    )
    assert client.post("/extract", json=payload).status_code == 403

    # ImageSecurityError -> 415
    monkeypatch.setattr(
        "backend.api.main.extract",
        AsyncMock(side_effect=ImageSecurityError("Unsupported format.")),
    )
    assert client.post("/extract", json=payload).status_code == 415

    # ModelOperationalError sanitizes secrets & honors http_status_hint
    monkeypatch.setattr(
        "backend.api.main.extract",
        AsyncMock(
            side_effect=ModelOperationalError(
                "Upstream failed with AIzaFakeSecret1234567890",
                kind="rate_limit",
            )
        ),
    )
    r_429 = client.post("/extract", json=payload)
    assert r_429.status_code == 429
    assert "AIzaFakeSecret" not in r_429.text


def test_visual_test_mocked_and_error_422(monkeypatch: pytest.MonkeyPatch) -> None:
    snap = build_canonical_2x5_design("CG")
    vt_resp = VisualTestResponse(
        revision_digest=snap.revision.revision_digest,
        trials=[],
        matrix_counts={},
        total_model_calls=0,
    )
    monkeypatch.setattr("backend.api.main.visual_test", AsyncMock(return_value=vt_resp))

    req_body = {
        "revision": snap.revision.model_dump(mode="json"),
        "geometry": snap.geometry.model_dump(mode="json"),
        "instances": [i.model_dump(mode="json") for i in snap.instances],
        "event_ids": ["evt-1"],
        "conditions": ["clean"],
    }
    r_ok = client.post("/visual-test", json=req_body)
    assert r_ok.status_code == 200
    assert r_ok.json()["total_model_calls"] == 0

    monkeypatch.setattr(
        "backend.api.main.visual_test",
        AsyncMock(side_effect=VisualTestError("Invalid event_id.")),
    )
    assert client.post("/visual-test", json=req_body).status_code == 422


def test_asgi_body_size_limit_middleware() -> None:
    # > 2 MiB JSON route rejected before parsing with 413
    oversized_json = b'{"x":"' + b"a" * (2 * 1024 * 1024 + 10) + b'"}'
    r_cl = client.post(
        "/validate",
        content=oversized_json,
        headers={"Content-Type": "application/json"},
    )
    assert r_cl.status_code == 413
    assert "exceeds maximum" in r_cl.json()["detail"].lower()

    # Streaming body without Content-Length header rejected with 413
    def _chunks():
        for _ in range(5):
            yield b"a" * (600 * 1024)

    r_stream = client.post(
        "/validate",
        content=_chunks(),
        headers={"Content-Type": "application/json"},
    )
    assert r_stream.status_code == 413

    # > 16 MiB on /extract rejected by middleware with 413
    r_ext_big = client.post(
        "/extract",
        content=b'{"x":"' + b"b" * (16 * 1024 * 1024 + 10) + b'"}',
        headers={"Content-Type": "application/json"},
    )
    assert r_ext_big.status_code == 413

    # Verify per-route body size limits
    assert _request_body_limit("POST", "/photo/sessions") == 32 * 1024 * 1024
    assert _request_body_limit("POST", "/api/photo/sessions") == 32 * 1024 * 1024
    assert _request_body_limit("POST", "/extract") == 16 * 1024 * 1024
    assert _request_body_limit("PUT", "/photo/sessions/ps-1/media/foil") == 16 * 1024 * 1024
    assert _request_body_limit("POST", "/validate") == 2 * 1024 * 1024

    # Multipart POST /photo/sessions slightly over 16 MiB (2 x 9 MiB) passes middleware
    # (fails image validation with 400/415, NOT 413)
    nine_mib = b"0" * (9 * 1024 * 1024)
    r_multi_ok = client.post(
        "/photo/sessions",
        files={
            "foil": ("foil.txt", nine_mib, "text/plain"),
            "front": ("front.txt", nine_mib, "text/plain"),
        },
    )
    assert r_multi_ok.status_code in (400, 415)

    # > 32 MiB on /photo/sessions rejected by middleware with 413
    r_multi_big = client.post(
        "/photo/sessions",
        content=b"",
        headers={
            "Content-Type": "multipart/form-data; boundary=test",
            "Content-Length": str(32 * 1024 * 1024 + 1),
        },
    )
    assert r_multi_big.status_code == 413

