"""TDD integration tests for StripLint's public VisionService extraction facade."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import os
import re
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from backend.vision import (
    ImageSecurityError,
    InvalidImageError,
    VisionConfig,
    VisionService,
    extract,
    render_detection_overlay,
)
from backend.vision.client import FakeGeminiVisionClient
from backend.vision.errors import CoordinateMappingError, RectificationError
from backend.vision.types import RawDetectedInstance, RawExtractionPayload
from backend.vision.validation import derive_reviewed_revision
from shared.schemas.api import ExtractRequest, ExtractResponse
from shared.schemas.enums import (
    EvidenceLevel,
    PlacementPermission,
    ReviewState,
    allowed_operations,
)
from shared.schemas.geometry import Transform2D


def _make_png_bytes(width: int = 400, height: int = 200) -> bytes:
    img = Image.new("RGB", (width, height), color=(230, 234, 238))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _sample_valid_payload(view_id: str = "foil-1") -> RawExtractionPayload:
    return RawExtractionPayload(
        instances=[
            RawDetectedInstance(
                type="NAME",
                raw="ACMEZOL",
                observation_state="visible",
                box_2d=[100.0, 60.0, 230.0, 360.0],
                view_id=view_id,
            ),
            RawDetectedInstance(
                type="STRENGTH",
                raw="500 mg",
                observation_state="visible",
                box_2d=[260.0, 60.0, 380.0, 280.0],
                view_id=view_id,
            ),
            RawDetectedInstance(
                type="BATCH",
                raw="LOT 4821A",
                observation_state="visible",
                box_2d=[520.0, 60.0, 640.0, 340.0],
                view_id=view_id,
            ),
            RawDetectedInstance(
                type="EXPIRY",
                raw="EXP 10/2027",
                observation_state="visible",
                box_2d=[680.0, 60.0, 800.0, 360.0],
                view_id=view_id,
            ),
        ],
        repeat_counts={"NAME": 1, "STRENGTH": 1, "BATCH": 1, "EXPIRY": 1},
        issues=[],
    )


class TestVisionServiceIntegration:
    def test_happy_path_extract_request_to_response_and_json_roundtrip(self) -> None:
        raw_png = _make_png_bytes(400, 200)
        fake = FakeGeminiVisionClient([_sample_valid_payload("foil-1")])
        service = VisionService(config=VisionConfig(), client=fake)

        req = ExtractRequest(
            design_id="design-001",
            product_id="prod-001",
            source_authorized=True,
            source_permission="synthetic_demo_authorized",
            image_base64=_b64(raw_png),
            mime_type="image/png",
            view_id="foil-1",
        )

        resp = asyncio.run(extract(req, service=service))

        assert len(fake.calls) == 1
        assert resp.model_used == "gemini-helium"
        assert resp.fallback_triggered is False
        assert resp.manual_review_required is False
        assert resp.unresolved_issues == []
        assert len(resp.instances) == 4
        assert all(i.review_state == ReviewState.UNREVIEWED for i in resp.instances)
        assert all(i.permission == PlacementPermission.LOCKED for i in resp.instances)

        rev = resp.revision
        assert rev.revision_id.startswith("rev-")
        assert rev.parent_revision_id is None
        assert rev.design_id == "design-001"
        assert rev.product_id == "prod-001"
        assert rev.evidence_level == EvidenceLevel.PHOTO_AUDIT
        assert rev.unit == "px"
        assert rev.width == 400.0
        assert rev.height == 200.0
        assert rev.scale_evidence == "uncalibrated_rectified_pixels"
        assert rev.model_provenance == "gemini-helium"
        assert len(rev.artifact_digest) == 64
        int(rev.artifact_digest, 16)  # valid hex SHA-256

        # Strict Pydantic JSON round-trip
        json_str = resp.model_dump_json()
        reloaded = ExtractResponse.model_validate_json(json_str)
        assert reloaded == resp

    def test_unauthorized_request_never_invokes_gemini(self) -> None:
        fake = FakeGeminiVisionClient([_sample_valid_payload("foil-1")])
        service = VisionService(config=VisionConfig(), client=fake)
        req = ExtractRequest(
            design_id="design-unauth",
            product_id="prod-001",
            source_authorized=False,
            image_base64=_b64(_make_png_bytes()),
            mime_type="image/png",
        )

        resp = asyncio.run(service.extract(req))

        assert len(fake.calls) == 0
        assert resp.model_used == "offline_manual"
        assert resp.fallback_triggered is False
        assert resp.manual_review_required is True
        assert resp.instances == []
        assert resp.revision.model_provenance == "offline_manual"
        assert resp.revision.evidence_level == EvidenceLevel.PHOTO_AUDIT
        assert any("source_authorized" in issue for issue in resp.unresolved_issues)

    def test_cloud_disabled_never_invokes_gemini(self) -> None:
        fake = FakeGeminiVisionClient([_sample_valid_payload("foil-1")])
        cfg = VisionConfig(allow_cloud_extraction=False)
        service = VisionService(config=cfg, client=fake)
        req = ExtractRequest(
            design_id="design-offline",
            product_id="prod-001",
            source_authorized=True,
            source_permission="authorized_demo",
            image_base64=_b64(_make_png_bytes()),
            mime_type="image/png",
        )

        resp = asyncio.run(service.extract(req))

        assert len(fake.calls) == 0
        assert resp.model_used == "offline_manual"
        assert resp.fallback_triggered is False
        assert resp.manual_review_required is True
        assert resp.instances == []
        assert any("disabled" in issue.lower() for issue in resp.unresolved_issues)

    @pytest.mark.parametrize(
        ("bad_b64", "expected_exc"),
        [
            (None, InvalidImageError),
            ("   ", InvalidImageError),
            ("not!valid!base64!!!", InvalidImageError),
            (_b64(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20), InvalidImageError),
            ("https://example.com/strip.png", ImageSecurityError),
            ("data:image/png;base64," + _b64(b"abc"), ImageSecurityError),
            (_b64(b"<svg xmlns='http://www.w3.org/2000/svg'></svg>"), ImageSecurityError),
        ],
    )
    def test_bad_or_insecure_images_raise_typed_error_with_zero_gemini_calls(
        self, bad_b64: str | None, expected_exc: type[Exception]
    ) -> None:
        fake = FakeGeminiVisionClient([_sample_valid_payload("foil-1")])
        service = VisionService(config=VisionConfig(), client=fake)
        req = ExtractRequest(
            design_id="design-bad",
            product_id="prod-001",
            source_authorized=True,
            image_base64=bad_b64,
            mime_type="image/png",
        )

        with pytest.raises(expected_exc):
            asyncio.run(service.extract(req))
        assert len(fake.calls) == 0

    def test_oversized_image_raises_security_error_with_zero_gemini_calls(self) -> None:
        fake = FakeGeminiVisionClient([_sample_valid_payload("foil-1")])
        cfg = VisionConfig(max_image_bytes=1024)
        service = VisionService(config=cfg, client=fake)
        # Random-ish noisy PNG > 1024 bytes
        rng = np.random.default_rng(7)
        arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        big_png = buf.getvalue()
        assert len(big_png) > 1024

        req = ExtractRequest(
            design_id="design-big",
            product_id="prod-001",
            source_authorized=True,
            image_base64=_b64(big_png),
            mime_type="image/png",
        )

        with pytest.raises(ImageSecurityError):
            asyncio.run(service.extract(req))
        assert len(fake.calls) == 0

    def test_singular_view_transform_rejected_without_gemini_calls(self) -> None:
        fake = FakeGeminiVisionClient([_sample_valid_payload("foil-1")])
        service = VisionService(config=VisionConfig(), client=fake)
        singular = Transform2D(matrix=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        req = ExtractRequest(
            design_id="design-sing",
            product_id="prod-001",
            source_authorized=True,
            image_base64=_b64(_make_png_bytes()),
            mime_type="image/png",
            view_transform=singular,
        )

        with pytest.raises(CoordinateMappingError):
            asyncio.run(service.extract(req))
        assert len(fake.calls) == 0

    def test_extract_from_bytes_four_point_rectification_and_calibration_honesty(self) -> None:
        raw_png = _make_png_bytes(600, 300)
        corners = [(60.0, 40.0), (540.0, 50.0), (560.0, 250.0), (40.0, 260.0)]

        # Case A: 4 corners alone -> uncalibrated px, rectified view, no double homography
        fake_uncal = FakeGeminiVisionClient([_sample_valid_payload("foil-rect")])
        svc_uncal = VisionService(config=VisionConfig(), client=fake_uncal)
        resp_uncal = svc_uncal.extract_from_bytes(
            raw_png,
            design_id="design-rect",
            product_id="prod-rect",
            mime_type="image/png",
            source_authorized=True,
            source_permission="authorized_synthetic",
            view_id="foil-rect",
            corners=corners,
            output_size=(400, 200),
        )

        assert len(fake_uncal.calls) == 1
        assert resp_uncal.revision.unit == "px"
        assert resp_uncal.revision.width == 400.0
        assert resp_uncal.revision.height == 200.0
        assert resp_uncal.revision.scale_evidence == "uncalibrated_rectified_pixels"
        # Mirror orientation not confirmed -> must require manual review (R3.2)
        assert resp_uncal.manual_review_required is True
        assert resp_uncal.revision.forward_transform != Transform2D.identity()
        assert resp_uncal.revision.inverse_transform != Transform2D.identity()
        # Verify the NAME box [100, 60, 230, 360] mapped directly on 400x200 rectified view
        # (x in [24, 144], y in [20, 46]) without double-applying the homography!
        name_inst = next(i for i in resp_uncal.instances if i.type.value == "NAME")
        xs = [p.x for p in name_inst.polygon.points]
        ys = [p.y for p in name_inst.polygon.points]
        assert min(xs) == pytest.approx(24.0, abs=1e-3)
        assert max(xs) == pytest.approx(144.0, abs=1e-3)
        assert min(ys) == pytest.approx(20.0, abs=1e-3)
        assert max(ys) == pytest.approx(46.0, abs=1e-3)

        # Case B: 4 corners + known_physical_size_mm + exact check_landmarks -> calibrated mm
        src = np.asarray(corners, dtype=np.float64)
        dst = np.asarray([[0.0, 0.0], [400.0, 0.0], [400.0, 200.0], [0.0, 200.0]], dtype=np.float64)
        h_mat, _ = cv2.findHomography(src, dst, method=0)
        h_inv = np.linalg.inv(h_mat)
        center_src_h = h_inv @ np.array([200.0, 100.0, 1.0])
        center_src = (
            float(center_src_h[0] / center_src_h[2]),
            float(center_src_h[1] / center_src_h[2]),
        )

        fake_cal = FakeGeminiVisionClient([_sample_valid_payload("foil-cal")])
        svc_cal = VisionService(config=VisionConfig(), client=fake_cal)
        resp_cal = svc_cal.extract_from_bytes(
            raw_png,
            design_id="design-cal",
            product_id="prod-cal",
            mime_type="image/png",
            source_authorized=True,
            source_permission="authorized_synthetic",
            view_id="foil-cal",
            corners=corners,
            output_size=(400, 200),
            known_physical_size_mm=(100.0, 50.0),
            check_landmarks=[(center_src, (200.0, 100.0))],
            asymmetric_marker_expected="notch_top_left",
            asymmetric_marker_observed="notch_top_left",
        )

        assert resp_cal.revision.unit == "mm"
        assert resp_cal.revision.width == 100.0
        assert resp_cal.revision.height == 50.0
        assert (
            resp_cal.revision.scale_evidence == "known_physical_size_verified_landmarks_and_mirror"
        )
        assert resp_cal.revision.evidence_level == EvidenceLevel.PHOTO_AUDIT
        assert resp_cal.manual_review_required is False

        # C1: calibrated mm revision MUST have Instance.polygon in [0..100] x [0..50] mm
        # and forward_transform mapping source corners into [0..100] x [0..50] mm!
        for inst in resp_cal.instances:
            for pt in inst.polygon.points:
                assert 0.0 <= pt.x <= 100.0
                assert 0.0 <= pt.y <= 50.0
        cal_name = next(i for i in resp_cal.instances if i.type.value == "NAME")
        cal_xs = [p.x for p in cal_name.polygon.points]
        cal_ys = [p.y for p in cal_name.polygon.points]
        assert min(cal_xs) == pytest.approx(6.0, abs=1e-3)
        assert max(cal_xs) == pytest.approx(36.0, abs=1e-3)
        assert min(cal_ys) == pytest.approx(5.0, abs=1e-3)
        assert max(cal_ys) == pytest.approx(11.5, abs=1e-3)

        from backend.vision.geometry import apply_homography, verify_transform_round_trip

        tl_mm = apply_homography(resp_cal.revision.forward_transform, corners[0])
        br_mm = apply_homography(resp_cal.revision.forward_transform, corners[2])
        assert tl_mm == pytest.approx((0.0, 0.0), abs=1e-3)
        assert br_mm == pytest.approx((100.0, 50.0), abs=1e-3)
        verify_transform_round_trip(
            resp_cal.revision.forward_transform,
            resp_cal.revision.inverse_transform,
            corners,
            tol_px=1e-3,
        )

    def test_non_identity_view_transform_applied_and_conflict_with_corners_rejected(self) -> None:
        raw_png = _make_png_bytes(400, 200)
        shift_h = Transform2D(matrix=[1.0, 0.0, 50.0, 0.0, 1.0, 25.0, 0.0, 0.0, 1.0])
        fake = FakeGeminiVisionClient([_sample_valid_payload("foil-shift")])
        service = VisionService(config=VisionConfig(), client=fake)

        req = ExtractRequest(
            design_id="design-shift",
            product_id="prod-shift",
            source_authorized=True,
            image_base64=_b64(raw_png),
            mime_type="image/png",
            view_id="foil-shift",
            view_transform=shift_h,
        )
        resp = asyncio.run(service.extract(req))
        name_inst = next(i for i in resp.instances if i.type.value == "NAME")
        # Box [100, 60, 230, 360] on 400x200 is x=[24, 144], y=[20, 46]; shifted by (+50, +25) -> x=[74, 194], y=[45, 71]
        assert min(p.x for p in name_inst.polygon.points) == pytest.approx(74.0, abs=1e-3)
        assert max(p.x for p in name_inst.polygon.points) == pytest.approx(194.0, abs=1e-3)
        assert min(p.y for p in name_inst.polygon.points) == pytest.approx(45.0, abs=1e-3)
        assert max(p.y for p in name_inst.polygon.points) == pytest.approx(71.0, abs=1e-3)

        # Passing both corners and non-identity view_transform raises RectificationError
        with pytest.raises(RectificationError):
            service.extract_from_bytes(
                raw_png,
                design_id="design-conflict",
                product_id="prod-conflict",
                mime_type="image/png",
                source_authorized=True,
                view_transform=shift_h,
                corners=[(20.0, 20.0), (380.0, 20.0), (380.0, 180.0), (20.0, 180.0)],
            )

    def test_evidence_level_forbids_process_optimization_and_release(self) -> None:
        fake = FakeGeminiVisionClient([_sample_valid_payload("foil-1")])
        service = VisionService(config=VisionConfig(), client=fake)
        req = ExtractRequest(
            design_id="design-ev",
            product_id="prod-ev",
            source_authorized=True,
            image_base64=_b64(_make_png_bytes()),
            mime_type="image/png",
        )
        resp = asyncio.run(service.extract(req))

        ops = allowed_operations(resp.revision.evidence_level)
        assert "extract" in ops
        assert "audit" in ops
        assert "optimize_process" not in ops
        assert "physical_budget" not in ops
        assert "production_release" not in ops
        assert "regulatory_approval" not in ops

    def test_derive_reviewed_revision_links_parent_and_preserves_original_raw(self) -> None:
        fake = FakeGeminiVisionClient([_sample_valid_payload("foil-1")])
        service = VisionService(config=VisionConfig(), client=fake)
        req = ExtractRequest(
            design_id="design-rev",
            product_id="prod-rev",
            source_authorized=True,
            image_base64=_b64(_make_png_bytes()),
            mime_type="image/png",
        )
        resp = asyncio.run(service.extract(req))
        parent_rev = resp.revision

        edited_instances = [
            inst.model_copy(update={"raw": "ACMEZOL-R", "review_state": ReviewState.EDITED})
            if idx == 0
            else inst.model_copy(update={"review_state": ReviewState.CONFIRMED})
            for idx, inst in enumerate(resp.instances)
        ]

        child_rev, child_instances = derive_reviewed_revision(
            parent_rev,
            edited_instances,
            reviewer="qa_reviewer_1",
            notes="Verified foil transcription",
        )

        assert child_rev.parent_revision_id == parent_rev.revision_id
        assert child_rev.revision_id != parent_rev.revision_id
        assert child_rev.revision_digest != parent_rev.revision_digest
        assert child_instances[0].raw == "ACMEZOL-R"
        assert child_instances[0].original_raw == "ACMEZOL"

    def test_render_detection_overlay_preserves_dimensions_and_draws_detected_boxes(self) -> None:
        raw_png = _make_png_bytes(400, 200)
        fake = FakeGeminiVisionClient([_sample_valid_payload("foil-1")])
        service = VisionService(config=VisionConfig(), client=fake)
        resp = service.extract_from_bytes(
            raw_png,
            design_id="design-ov",
            product_id="prod-ov",
            mime_type="image/png",
            source_authorized=True,
        )

        empty_overlay = render_detection_overlay(raw_png, [])
        annotated_overlay = render_detection_overlay(raw_png, resp.instances)

        with Image.open(io.BytesIO(empty_overlay)) as img_empty:
            assert img_empty.format == "PNG"
            assert img_empty.size == (400, 200)
            empty_pixels = img_empty.tobytes()

        with Image.open(io.BytesIO(annotated_overlay)) as img_ann:
            assert img_ann.format == "PNG"
            assert img_ann.size == (400, 200)
            ann_pixels = img_ann.tobytes()

        assert hashlib.sha256(empty_pixels).hexdigest() != hashlib.sha256(ann_pixels).hexdigest()

    def test_render_detection_overlay_applies_exif_transpose(self) -> None:
        # 400x200 image with EXIF Orientation=6 (90 deg CW -> becomes 200x400 after transpose)
        img = Image.new("RGB", (400, 200), color=(220, 225, 230))
        exif = img.getexif()
        exif[274] = 6
        buf = io.BytesIO()
        img.save(buf, format="JPEG", exif=exif.tobytes())
        exif_jpg = buf.getvalue()

        overlay = render_detection_overlay(exif_jpg, [])
        with Image.open(io.BytesIO(overlay)) as out_img:
            assert out_img.size == (200, 400)

    def test_no_live_credentials_required_for_import_or_offline_mode(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        cfg = VisionConfig.from_env(load_dotenv_file=False)
        assert cfg.has_api_key() is False

        # VisionService constructs and executes unauthorized/offline path with zero credentials
        service = VisionService(config=cfg)
        req = ExtractRequest(
            design_id="design-nokey",
            product_id="prod-nokey",
            source_authorized=False,
            image_base64=_b64(_make_png_bytes()),
            mime_type="image/png",
        )
        resp = asyncio.run(service.extract(req))
        assert resp.model_used == "offline_manual"
        assert resp.manual_review_required is True

        # Ensure no backend/vision/*.py file hardcodes an API key
        vision_dir = Path("backend/vision")
        for py_file in vision_dir.glob("*.py"):
            source = py_file.read_text(encoding="utf-8")
            assert re.search(r"AIza[0-9A-Za-z_\-]{20,}", source) is None, (
                f"Found hardcoded API key in {py_file}"
            )

    def test_cli_unauthorized_never_loads_dotenv(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from backend.vision.service import _cli_main

        img_file = tmp_path / "strip.png"
        out_file = tmp_path / "out.json"
        img_file.write_bytes(_make_png_bytes(200, 100))

        called_from_env = False

        def _forbid_from_env(*args: object, **kwargs: object) -> VisionConfig:
            nonlocal called_from_env
            called_from_env = True
            raise AssertionError("from_env/load_dotenv must not run when unauthorized")

        monkeypatch.setattr(VisionConfig, "from_env", classmethod(_forbid_from_env))
        exit_code = _cli_main(["--image", str(img_file), "--out", str(out_file)])

        assert exit_code == 0
        assert called_from_env is False
        reloaded = ExtractResponse.model_validate_json(out_file.read_text(encoding="utf-8"))
        assert reloaded.model_used == "offline_manual"
        assert reloaded.manual_review_required is True


class TestRuntimeEnvAndConfigIntegration:
    def test_1_process_env_consumed_by_default_vision_service_and_extract(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "test-env-key-12345")
        monkeypatch.setenv("STRIPLINT_FIRST_PASS_MODEL", "gemini-helium")
        monkeypatch.setenv("STRIPLINT_FALLBACK_MODEL", "gemini-4-neon")
        monkeypatch.setenv("STRIPLINT_ALLOW_CLOUD_EXTRACTION", "true")

        observed_configs: list[VisionConfig] = []

        def _factory(cfg: VisionConfig) -> FakeGeminiVisionClient:
            observed_configs.append(cfg)
            return FakeGeminiVisionClient([_sample_valid_payload("foil-1")])

        service = VisionService(client_factory=_factory)
        req = ExtractRequest(
            design_id="design-env",
            product_id="prod-env",
            source_authorized=True,
            image_base64=_b64(_make_png_bytes()),
            mime_type="image/png",
        )
        resp = asyncio.run(extract(req, service=service))

        assert len(observed_configs) == 1
        assert observed_configs[0].get_api_key_value() == "test-env-key-12345"
        assert observed_configs[0].allow_cloud_extraction is True
        assert resp.model_used == "gemini-helium"
        assert resp.manual_review_required is False
        assert len(resp.instances) == 4

    def test_2_explicit_vision_config_overrides_env_vars(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from pydantic import SecretStr

        monkeypatch.setenv("GEMINI_API_KEY", "env-key-should-not-win")
        monkeypatch.setenv("STRIPLINT_FIRST_PASS_MODEL", "env-model-a")
        monkeypatch.setenv("STRIPLINT_FALLBACK_MODEL", "env-model-b")
        monkeypatch.setenv("STRIPLINT_ALLOW_CLOUD_EXTRACTION", "false")

        explicit_cfg = VisionConfig(
            gemini_api_key=SecretStr("explicit-key-wins"),
            first_pass_model="gemini-helium",
            fallback_model="gemini-4-neon",
            allow_cloud_extraction=True,
        )
        observed_configs: list[VisionConfig] = []

        def _factory(cfg: VisionConfig) -> FakeGeminiVisionClient:
            observed_configs.append(cfg)
            return FakeGeminiVisionClient([_sample_valid_payload("foil-1")])

        service = VisionService(config=explicit_cfg, client_factory=_factory)
        req = ExtractRequest(
            design_id="design-exp",
            product_id="prod-exp",
            source_authorized=True,
            image_base64=_b64(_make_png_bytes()),
            mime_type="image/png",
        )
        resp = asyncio.run(service.extract(req))

        assert len(observed_configs) == 1
        assert observed_configs[0].get_api_key_value() == "explicit-key-wins"
        assert observed_configs[0].first_pass_model == "gemini-helium"
        assert resp.model_used == "gemini-helium"
        assert resp.manual_review_required is False

    @pytest.mark.parametrize("raw_val", ["false", "0", "off", "maybe", "invalid_bool"])
    def test_3_allow_cloud_extraction_false_or_invalid_makes_zero_sdk_calls(
        self, monkeypatch: pytest.MonkeyPatch, raw_val: str
    ) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "test-key-unused")
        monkeypatch.setenv("STRIPLINT_ALLOW_CLOUD_EXTRACTION", raw_val)

        factory_called = False

        def _forbid_factory(_cfg: VisionConfig) -> FakeGeminiVisionClient:
            nonlocal factory_called
            factory_called = True
            raise AssertionError("SDK client must not be constructed when cloud is disabled")

        service = VisionService(client_factory=_forbid_factory)
        req = ExtractRequest(
            design_id="design-disabled",
            product_id="prod-disabled",
            source_authorized=True,
            image_base64=_b64(_make_png_bytes()),
            mime_type="image/png",
        )
        resp = asyncio.run(service.extract(req))

        assert factory_called is False
        assert resp.model_used == "offline_manual"
        assert resp.manual_review_required is True
        assert resp.instances == []

    def test_4_source_authorized_false_makes_zero_sdk_calls_even_with_env_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "test-key-present")
        monkeypatch.setenv("STRIPLINT_ALLOW_CLOUD_EXTRACTION", "true")

        factory_called = False

        def _forbid_factory(_cfg: VisionConfig) -> FakeGeminiVisionClient:
            nonlocal factory_called
            factory_called = True
            raise AssertionError("SDK client must not be constructed when unauthorized")

        service = VisionService(client_factory=_forbid_factory)
        req = ExtractRequest(
            design_id="design-unauth-env",
            product_id="prod-unauth-env",
            source_authorized=False,
            image_base64=_b64(_make_png_bytes()),
            mime_type="image/png",
        )
        resp = asyncio.run(service.extract(req))

        assert factory_called is False
        assert resp.model_used == "offline_manual"
        assert resp.manual_review_required is True
        assert resp.instances == []

    def test_5_missing_gemini_api_key_returns_honest_manual_review_missing_credentials(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setenv("STRIPLINT_ALLOW_CLOUD_EXTRACTION", "true")
        monkeypatch.delenv("STRIPLINT_LOAD_DOTENV", raising=False)

        req = ExtractRequest(
            design_id="design-missing-key",
            product_id="prod-missing-key",
            source_authorized=True,
            image_base64=_b64(_make_png_bytes()),
            mime_type="image/png",
        )
        resp = asyncio.run(extract(req))

        assert resp.manual_review_required is True
        assert resp.instances == []
        assert resp.fallback_triggered is False
        assert any("missing_credentials" in issue for issue in resp.unresolved_issues)
        assert any("model_missing_credentials" in issue for issue in resp.unresolved_issues)

    def test_6_model_env_overrides_are_respected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "test-key-models")
        monkeypatch.setenv("STRIPLINT_FIRST_PASS_MODEL", "custom-first-pass-model")
        monkeypatch.setenv("STRIPLINT_FALLBACK_MODEL", "custom-fallback-model")
        monkeypatch.setenv("STRIPLINT_ALLOW_CLOUD_EXTRACTION", "true")

        fake = FakeGeminiVisionClient(["{invalid json", _sample_valid_payload("foil-1")])
        service = VisionService(client_factory=lambda _cfg: fake)
        req = ExtractRequest(
            design_id="design-models",
            product_id="prod-models",
            source_authorized=True,
            image_base64=_b64(_make_png_bytes()),
            mime_type="image/png",
        )
        resp = asyncio.run(service.extract(req))

        assert len(fake.calls) == 2
        assert fake.calls[0].model_id == "custom-first-pass-model"
        assert fake.calls[1].model_id == "custom-fallback-model"
        assert resp.model_used == "custom-fallback-model"
        assert resp.fallback_triggered is True

    def test_7_secret_api_key_never_appears_in_repr_errors_or_response(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from types import SimpleNamespace

        from backend.vision.client import LiveGeminiVisionClient

        sentinel = "AIzaSyENV_SECRET_SENTINEL_77331"
        monkeypatch.setenv("GEMINI_API_KEY", sentinel)
        monkeypatch.setenv("STRIPLINT_ALLOW_CLOUD_EXTRACTION", "true")

        cfg = VisionConfig.from_env(load_dotenv_file=False)
        assert sentinel not in repr(cfg)
        assert sentinel not in str(cfg)

        class _LeakyApiErr(Exception):
            status_code = 403

        class _StubInteractions:
            def create(self, **_kwargs: object) -> object:
                raise _LeakyApiErr(f"Forbidden for api_key={sentinel}")

        def _client_factory(active_cfg: VisionConfig) -> LiveGeminiVisionClient:
            return LiveGeminiVisionClient(
                config=active_cfg,
                client_factory=lambda _k: SimpleNamespace(interactions=_StubInteractions()),
            )

        service = VisionService(client_factory=_client_factory)
        assert sentinel not in repr(service)
        assert sentinel not in str(service)

        req = ExtractRequest(
            design_id="design-sec",
            product_id="prod-sec",
            source_authorized=True,
            image_base64=_b64(_make_png_bytes()),
            mime_type="image/png",
        )
        resp = asyncio.run(service.extract(req))

        assert resp.manual_review_required is True
        assert sentinel not in repr(resp)
        assert sentinel not in resp.model_dump_json()

    def test_8_module_level_extract_works_end_to_end_with_env_and_patched_live_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from types import SimpleNamespace

        import backend.vision.service as service_mod
        from backend.vision.client import LiveGeminiVisionClient

        monkeypatch.setenv("GEMINI_API_KEY", "test-e2e-env-key")
        monkeypatch.setenv("STRIPLINT_FIRST_PASS_MODEL", "gemini-helium")
        monkeypatch.setenv("STRIPLINT_ALLOW_CLOUD_EXTRACTION", "true")

        payload_json = _sample_valid_payload("foil-e2e").model_dump_json()
        sdk_calls: list[dict[str, object]] = []

        class _StubInteractions:
            def create(self, **kwargs: object) -> object:
                sdk_calls.append(kwargs)
                return SimpleNamespace(
                    status="completed",
                    output_text=payload_json,
                    errors=None,
                    usage=SimpleNamespace(
                        total_input_tokens=80,
                        total_output_tokens=30,
                        total_thought_tokens=10,
                        total_tokens=120,
                    ),
                )

        def _patched_live_client(*, config: VisionConfig) -> LiveGeminiVisionClient:
            return LiveGeminiVisionClient(
                config=config,
                client_factory=lambda key: SimpleNamespace(
                    _key_ok=(key == "test-e2e-env-key"),
                    interactions=_StubInteractions(),
                ),
            )

        monkeypatch.setattr(service_mod, "LiveGeminiVisionClient", _patched_live_client)

        req = ExtractRequest(
            design_id="design-e2e",
            product_id="prod-e2e",
            source_authorized=True,
            source_permission="authorized_e2e_test",
            image_base64=_b64(_make_png_bytes()),
            mime_type="image/png",
            view_id="foil-e2e",
        )
        resp = asyncio.run(extract(req))

        assert len(sdk_calls) == 1
        assert sdk_calls[0]["model"] == "gemini-helium"
        assert sdk_calls[0]["store"] is False
        assert resp.model_used == "gemini-helium"
        assert resp.manual_review_required is False
        assert len(resp.instances) == 4

    def test_load_local_env_reads_explicit_path_without_walking_parents(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from backend.vision.config import load_local_env

        # Put a .env in parent dir and verify missing child path does NOT walk up!
        parent_env = tmp_path / ".env"
        parent_env.write_text("STRIPLINT_TEST_WALK_VAR=from_parent\n", encoding="utf-8")
        child_dir = tmp_path / "nested"
        child_dir.mkdir()
        missing_child_env = child_dir / ".env"

        monkeypatch.delenv("STRIPLINT_TEST_WALK_VAR", raising=False)
        assert load_local_env(dotenv_path=missing_child_env) is False
        assert "STRIPLINT_TEST_WALK_VAR" not in os.environ

        # Explicit existing dotenv_path loads without overriding existing env vars
        explicit_env = child_dir / "custom.env"
        explicit_env.write_text(
            "STRIPLINT_TEST_LOADED_VAR=loaded_value\nSTRIPLINT_TEST_KEEP_VAR=from_file\n",
            encoding="utf-8",
        )
        monkeypatch.delenv("STRIPLINT_TEST_LOADED_VAR", raising=False)
        monkeypatch.setenv("STRIPLINT_TEST_KEEP_VAR", "from_process")

        assert load_local_env(dotenv_path=explicit_env) is True
        assert os.environ.get("STRIPLINT_TEST_LOADED_VAR") == "loaded_value"
        assert os.environ.get("STRIPLINT_TEST_KEEP_VAR") == "from_process"
        monkeypatch.delenv("STRIPLINT_TEST_LOADED_VAR", raising=False)
