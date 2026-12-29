"""Production hardening tests: persistence, IDOR, rate limiting, Gemini config, synthetic demos."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.api import photo_workflow as pw
from backend.api.main import app
from backend.api.rate_limit import (
    RateLimitBucket,
    SlidingWindowRateLimiter,
    default_rate_limiter,
)
from backend.api.storage import (
    OWNER_COOKIE_NAME,
    PersistentBlobDB,
    hash_owner_token,
)
from backend.vision.config import VisionConfig, load_local_env
from shared.schemas.api import ExtractResponse, VisualTestResponse
from shared.schemas.fixtures.builder import build_canonical_2x5_design


def _make_png(width: int = 320, height: int = 200) -> bytes:
    img = Image.new("RGB", (width, height), (35, 40, 48))
    draw = ImageDraw.Draw(img)
    draw.rectangle([24, 20, width - 24, height - 20], fill=(215, 220, 228))
    draw.rectangle([50, 45, 150, 68], fill=(30, 35, 45))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def _clean_stores() -> None:
    pw.session_store.clear()
    default_rate_limiter.clear()


def test_sqlite_blob_persistence_across_store_restart(tmp_path: Path) -> None:
    db1 = PersistentBlobDB(data_dir=tmp_path)
    store1 = pw.PhotoSessionStore(db=db1)
    foil = _make_png()
    sess = pw._new_photo_session(
        session_id="ps-persist-test-1",
        label="Restart Test Strip",
        source_kind="upload",
        owner_token_hash=hash_owner_token("secret-owner-token-123456"),
        foil_bytes=foil,
        foil_mime_type="image/png",
        foil_size_px=[320, 200],
    )
    store1.put_session(sess)
    # Raw bytes flushed to disk and cleared from RAM.
    assert sess._foil_bytes is None
    assert sess._foil_relpath is not None
    store1.close()

    # Simulate process restart with a brand-new DB & store instance.
    db2 = PersistentBlobDB(data_dir=tmp_path)
    store2 = pw.PhotoSessionStore(db=db2)
    reloaded = store2.get_session("ps-persist-test-1")
    assert reloaded.label == "Restart Test Strip"
    assert reloaded.foil_size_px == [320, 200]
    assert reloaded.foil_bytes == foil
    assert store2.delete_session("ps-persist-test-1") is True
    assert not (tmp_path / "blobs" / "ps-persist-test-1").exists()
    store2.close()


def test_synthetic_demos_do_not_evict_uploads(tmp_path: Path) -> None:
    db = PersistentBlobDB(
        data_dir=tmp_path,
        max_upload_sessions=2,
        max_synthetic_sessions=2,
    )
    store = pw.PhotoSessionStore(db=db)
    upload = pw._new_photo_session(
        session_id="ps-real-upload-keep",
        label="Real Upload",
        source_kind="upload",
        owner_token_hash=hash_owner_token("owner-token-abcdef1234"),
        foil_bytes=_make_png(),
        foil_mime_type="image/png",
        foil_size_px=[320, 200],
    )
    store.put_session(upload)

    for i in range(6):
        demo = pw._new_photo_session(
            session_id=f"ps-synth-{i}",
            label=f"Synth {i}",
            source_kind="synthetic",
            preset="CG",
            owner_token_hash=hash_owner_token("owner-token-abcdef1234"),
        )
        store.put_session(demo)

    # Real user upload MUST still survive synthetic burst.
    assert store.get_session("ps-real-upload-keep").label == "Real Upload"
    store.close()


def test_owner_cookie_idor_isolation_and_delete() -> None:
    client_a = TestClient(app)
    client_b = TestClient(app)

    r_create = client_a.post(
        "/photo/sessions",
        files={"foil": ("foil.png", _make_png(), "image/png")},
    )
    assert r_create.status_code == 200
    assert OWNER_COOKIE_NAME in r_create.cookies
    sid = r_create.json()["session_id"]

    # Owner A can access and export.
    assert client_a.get(f"/photo/sessions/{sid}").status_code == 200
    assert client_a.get(f"/photo/sessions/{sid}/media/foil").status_code == 200

    # Client B (different/no cookie) gets 404 everywhere (no existence leak).
    assert client_b.get(f"/photo/sessions/{sid}").status_code == 404
    assert client_b.get(f"/photo/sessions/{sid}/media/foil").status_code == 404
    assert client_b.post(f"/photo/sessions/{sid}/export", json={"payload": {}}).status_code == 404
    assert client_b.delete(f"/photo/sessions/{sid}").status_code == 404

    # Owner A can delete session cleanly.
    r_del = client_a.delete(f"/photo/sessions/{sid}")
    assert r_del.status_code == 200
    assert r_del.json() == {"deleted": True, "session_id": sid}
    assert client_a.get(f"/photo/sessions/{sid}").status_code == 404


def test_compare_fragment_409_does_not_leak_other_session_id() -> None:
    c = TestClient(app)
    s1 = c.post("/photo/sessions/from-demo/synth_cg").json()["session_id"]
    s2 = c.post("/photo/sessions/from-demo/synth_ab").json()["session_id"]
    opt = c.post(f"/photo/sessions/{s1}/auto-analyze", json={}).json()
    run_id = opt["optimization"]["opt_run_id"]

    r = c.post(
        f"/photo/sessions/{s2}/compare-fragment",
        json={"outgoing_cells": ["A", "B"], "opt_run_id": run_id},
    )
    assert r.status_code == 409
    assert s1 not in r.text


def test_security_headers_probes_and_no_store() -> None:
    c = TestClient(app)
    r_live = c.get("/live")
    assert r_live.status_code == 200
    assert r_live.json()["live"] is True

    r_ready = c.get("/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["ready"] is True

    r_https = c.get("/health", headers={"X-Forwarded-Proto": "https"})
    assert r_https.status_code == 200
    assert "content-security-policy" in r_https.headers
    assert r_https.headers["permissions-policy"] == "camera=(), microphone=(), geolocation=()"
    assert r_https.headers["x-request-id"]
    assert "max-age=" in r_https.headers.get("strict-transport-security", "")

    rs = c.post("/photo/sessions/from-demo/synth_cg")
    assert rs.headers.get("cache-control") == "no-store"


def test_rate_limiter_unit_and_middleware(monkeypatch: pytest.MonkeyPatch) -> None:
    lim = SlidingWindowRateLimiter()
    bucket = RateLimitBucket(name="test", max_requests=2, window_s=60.0)
    assert lim.check("1.2.3.4", bucket) == (True, 0)
    assert lim.check("1.2.3.4", bucket) == (True, 0)
    allowed, retry = lim.check("1.2.3.4", bucket)
    assert allowed is False
    assert retry >= 1

    monkeypatch.setenv("STRIPLINT_ENABLE_RATE_LIMIT", "true")
    default_rate_limiter.clear()
    c = TestClient(app)
    # Health/live/ready are exempt from rate limiting.
    assert c.get("/health").status_code == 200
    assert c.get("/live").status_code == 200
    assert c.get("/ready").status_code == 200


def test_gemini_config_placeholder_fallback_and_empty_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Placeholder key rejected
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert VisionConfig.from_env().has_api_key() is False

    # GOOGLE_API_KEY fallback accepted
    monkeypatch.setenv("GOOGLE_API_KEY", "AIzaGoogleFallbackTestKey123456")
    cfg = VisionConfig.from_env()
    assert cfg.has_api_key() is True
    assert cfg.get_api_key_value() == "AIzaGoogleFallbackTestKey123456"

    # load_local_env fills empty shell env var from .env without overriding non-empty
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=AIzaFromDotEnvTest123456\nSTRIPLINT_FIRST_PASS_MODEL=gemini-other\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    monkeypatch.setenv("STRIPLINT_FIRST_PASS_MODEL", "gemini-keep-me")
    assert load_local_env(dotenv_path=env_file) is True
    assert VisionConfig.from_env().get_api_key_value() == "AIzaFromDotEnvTest123456"
    assert VisionConfig.from_env().first_pass_model == "gemini-keep-me"


def test_demos_flags_separate_key_present_vs_cloud_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy_key = "AIzaDummySecretValueForUnitTest987654"
    monkeypatch.setenv("GEMINI_API_KEY", dummy_key)
    monkeypatch.setenv("STRIPLINT_ALLOW_CLOUD_EXTRACTION", "false")
    r = TestClient(app).get("/photo/demos")
    assert r.status_code == 200
    body = r.json()
    assert body["gemini_key_present"] is True
    assert body["cloud_extraction_enabled"] is False
    assert body["gemini_ready"] is False
    assert body["gemini_configured"] is False
    assert dummy_key not in r.text


def test_extract_offline_manual_returns_503_not_extracted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    c = TestClient(app)
    r = c.post("/photo/sessions", files={"foil": ("foil.png", _make_png(), "image/png")})
    sid = r.json()["session_id"]
    snap = build_canonical_2x5_design("CG")
    offline_resp = ExtractResponse(
        revision=snap.revision,
        instances=[],
        model_used="offline_manual",
        fallback_triggered=False,
        unresolved_issues=["missing_credentials: GEMINI_API_KEY is not set"],
        manual_review_required=True,
    )
    monkeypatch.setattr(pw, "extract", AsyncMock(return_value=offline_resp))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    re = c.post(f"/photo/sessions/{sid}/extract", json={"source_authorized": True})
    assert re.status_code == 503
    assert pw.session_store.get_session(sid).cloud_status == "extraction_failed"


def test_synthetic_demos_expose_all_four_fields_ruler_and_media() -> None:
    c = TestClient(app)
    for demo_id in ("synth_cg", "synth_ab"):
        r = c.post(f"/photo/sessions/from-demo/{demo_id}")
        assert r.status_code == 200
        data = r.json()
        sid = data["session_id"]
        assert data["ruler_summary"]["status"] == "synthetic_exact"
        assert data["ruler_summary"]["foil_aligned_width_mm"] == 100.0
        assert data["ruler_summary"]["foil_aligned_height_mm"] == 40.0
        assert len(data["cells"]) == 10
        assert len(data["seam_polylines"]) == 13
        assert len(data["ocr_evidence"]) == 8
        field_types = {e["field_type"] for e in data["ocr_evidence"]}
        assert field_types == {"NAME", "STRENGTH", "BATCH", "EXPIRY"}

        rm = c.get(f"/photo/sessions/{sid}/media/foil")
        assert rm.status_code == 200
        assert rm.headers["content-type"] == "image/png"

        inst_id = data["ocr_evidence"][0]["instance_id"]
        rp = c.get(f"/photo/sessions/{sid}/ocr-preview/{inst_id}/original")
        assert rp.status_code == 200
        assert rp.headers["content-type"] == "image/png"

        # Echoing serialized synthetic pockets back into /auto-analyze must pass Pydantic validation.
        ra = c.post(
            f"/photo/sessions/{sid}/auto-analyze",
            json={
                "granularity": "independent_fields",
                "mode": "additional_budget",
                "extra_copies": 1,
                "pockets": data["pockets"],
            },
        )
        assert ra.status_code == 200, ra.text
        assert ra.json()["optimization"] is not None


def test_malformed_query_json_and_nan_return_422_not_500() -> None:
    c = TestClient(app)
    sid = c.post(
        "/photo/sessions",
        files={
            "foil": ("foil.png", _make_png(), "image/png"),
            "front": ("front.png", _make_png(), "image/png"),
        },
    ).json()["session_id"]

    for bad_json in ("123", "{}", "[[1,2]]", '[[0,0],[1,0],[1,1],["x",1]]'):
        assert (
            c.get(f"/photo/sessions/{sid}/rectified-foil", params={"foil_corners": bad_json}).status_code
            == 422
        )
        assert (
            c.get(f"/photo/sessions/{sid}/warp", params={"foil_corners": bad_json}).status_code
            == 422
        )

    r_nan = c.post(
        f"/photo/sessions/{sid}/ruler/two-point",
        content='{"p1_px":[0,0],"p2_px":[10,10],"known_distance_mm":50}',
        headers={"Content-Type": "application/json"},
    )
    assert r_nan.status_code in (404, 422)


def test_visual_test_authorizes_design_simulation(monkeypatch: pytest.MonkeyPatch) -> None:
    snap = build_canonical_2x5_design("CG")
    seen: list[bool] = []

    async def fake_vt(req, **kwargs):
        seen.append(bool(kwargs.get("source_authorized")))
        return VisualTestResponse(
            revision_digest=snap.revision.revision_digest,
            trials=[],
            matrix_counts={},
            total_model_calls=0,
        )

    monkeypatch.setattr("backend.api.main.visual_test", fake_vt)
    c = TestClient(app)
    r = c.post(
        "/visual-test",
        json={
            "revision": snap.revision.model_dump(mode="json"),
            "geometry": snap.geometry.model_dump(mode="json"),
            "instances": [i.model_dump(mode="json") for i in snap.instances],
            "event_ids": ["evt-1"],
            "conditions": ["clean"],
        },
    )
    assert r.status_code == 200
    assert seen == [True]
