"""Regression tests for ExtractionRouter missing-field escalation and Pass 2 ranking."""

from __future__ import annotations

import io
from typing import Any

from PIL import Image

from backend.vision.client import FakeGeminiVisionClient
from backend.vision.prompts import EXTRACTION_SYSTEM_INSTRUCTION, build_extraction_prompt
from backend.vision.router import ExtractionRouter
from backend.vision.types import (
    RawDetectedInstance,
    RawExtractionPayload,
    ViewTransformSpec,
)
from shared.schemas.enums import FieldType, ObservationState


def _make_test_png(width: int = 400, height: int = 200) -> bytes:
    img = Image.new("RGB", (width, height), color=(235, 238, 242))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_view_spec(
    *,
    view_id: str = "foil-1",
    width: int = 400,
    height: int = 200,
) -> ViewTransformSpec:
    return ViewTransformSpec(
        view_id=view_id,
        view_width=width,
        view_height=height,
        rectified_width=width,
        rectified_height=height,
        view_is_rectified=True,
    )


def _name_only_payload(count: int, *, view_id: str = "foil-1") -> RawExtractionPayload:
    """Build a valid payload containing only repeated NAME boxes (zero STRENGTH/BATCH/EXPIRY)."""
    instances = []
    for idx in range(count):
        col = idx % 7
        row = idx // 7
        x0 = 20.0 + col * 130.0
        y0 = 100.0 + row * 400.0
        instances.append(
            RawDetectedInstance(
                type="NAME",
                raw="PRODX",
                observation_state="visible",
                box_2d=[y0, x0, y0 + 180.0, x0 + 110.0],
                view_id=view_id,
            )
        )
    return RawExtractionPayload(
        instances=instances,
        repeat_counts={"NAME": count},
        issues=[],
    )


def _four_field_12_box_payload(
    *,
    view_id: str = "foil-1",
    all_batch_partial: bool = False,
) -> RawExtractionPayload:
    """Build a 12-instance payload covering all 4 required fields (3 occurrences each)."""
    specs = [
        ("NAME", "PRODX", "visible"),
        ("STRENGTH", "650 mg", "visible"),
        ("BATCH", "B.No. AB123", "partial" if all_batch_partial else "visible"),
        ("EXPIRY", "EXP. 12/2028", "visible"),
    ]
    instances = []
    for row_idx, (field_type, raw, state) in enumerate(specs):
        y0 = 50.0 + row_idx * 230.0
        for col_idx in range(3):
            x0 = 40.0 + col_idx * 310.0
            issue = "embossed margin faint" if state == "partial" else None
            instances.append(
                RawDetectedInstance(
                    type=field_type,
                    raw=raw,
                    observation_state=state,
                    box_2d=[y0, x0, y0 + 150.0, x0 + 260.0],
                    view_id=view_id,
                    issue=issue,
                )
            )
    return RawExtractionPayload(
        instances=instances,
        repeat_counts={"NAME": 3, "STRENGTH": 3, "BATCH": 3, "EXPIRY": 3},
        issues=[],
    )


def test_pass1_name_only_escalates_to_neon_with_missing_required_fields_feedback() -> None:
    p1 = _name_only_payload(14)
    p2 = _four_field_12_box_payload(all_batch_partial=False)
    fake = FakeGeminiVisionClient([p1, p2])
    router = ExtractionRouter(client=fake)

    outcome = router.run(
        _make_test_png(),
        "image/png",
        _make_view_spec(),
        allow_fallback_neon=True,
        enable_targeted_crop=False,
    )

    assert len(fake.calls) == 2
    assert fake.calls[0].model_id == "gemini-helium"
    assert fake.calls[1].model_id == "gemini-4-neon"
    assert fake.calls[1].pass_kind == "neon_retry"
    retry_prompt = fake.calls[1].prompt
    assert "missing_required_fields" in retry_prompt
    for missing in ("STRENGTH", "BATCH", "EXPIRY"):
        assert missing in retry_prompt
    assert "90-degree" in retry_prompt
    assert "composition" in retry_prompt

    assert outcome.fallback_triggered is True
    assert outcome.model_used == "gemini-4-neon"
    assert outcome.manual_review_required is False
    assert len(outcome.instances) == 12
    assert {inst.type for inst in outcome.instances} == {
        FieldType.NAME,
        FieldType.STRENGTH,
        FieldType.BATCH,
        FieldType.EXPIRY,
    }


def test_pass2_four_field_12_box_beats_pass1_14_name_only_in_else_ranking() -> None:
    """Even when Pass 2 needs fallback (all BATCH boxes partial), 4-field/12 beats 1-field/14."""
    p1 = _name_only_payload(14)
    p2 = _four_field_12_box_payload(all_batch_partial=True)
    fake = FakeGeminiVisionClient([p1, p2])
    router = ExtractionRouter(client=fake)

    outcome = router.run(
        _make_test_png(),
        "image/png",
        _make_view_spec(),
        allow_fallback_neon=True,
        enable_targeted_crop=False,
    )

    assert len(fake.calls) == 2
    assert outcome.fallback_triggered is True
    assert outcome.model_used == "gemini-4-neon"
    assert len(outcome.instances) == 12
    assert {inst.type for inst in outcome.instances} == {
        FieldType.NAME,
        FieldType.STRENGTH,
        FieldType.BATCH,
        FieldType.EXPIRY,
    }
    assert all(inst.instance_id.startswith("inst-p2-") for inst in outcome.instances)
    # Still honest about manual review because one BATCH repeat is partial
    assert outcome.manual_review_required is True


def test_pass2_tie_breaks_in_favor_of_pass2() -> None:
    p1 = _four_field_12_box_payload(all_batch_partial=True)
    p2 = _four_field_12_box_payload(all_batch_partial=True)
    fake = FakeGeminiVisionClient([p1, p2])
    router = ExtractionRouter(client=fake)

    outcome = router.run(
        _make_test_png(),
        "image/png",
        _make_view_spec(),
        allow_fallback_neon=True,
        enable_targeted_crop=False,
    )

    assert len(fake.calls) == 2
    assert outcome.model_used == "gemini-4-neon"
    assert all(inst.instance_id.startswith("inst-p2-") for inst in outcome.instances)


def test_final_assembly_requires_manual_review_when_any_required_field_has_zero_visible() -> None:
    # Both passes omit EXPIRY -> must still require manual review and report missing field.
    p1 = _name_only_payload(1)
    p2 = RawExtractionPayload(
        instances=[
            RawDetectedInstance(
                type="NAME",
                raw="PRODX",
                observation_state="visible",
                box_2d=[100.0, 50.0, 220.0, 350.0],
                view_id="foil-1",
            ),
            RawDetectedInstance(
                type="STRENGTH",
                raw="500 mg",
                observation_state="visible",
                box_2d=[260.0, 50.0, 360.0, 250.0],
                view_id="foil-1",
            ),
            RawDetectedInstance(
                type="BATCH",
                raw="B.No. AB123",
                observation_state="visible",
                box_2d=[450.0, 50.0, 570.0, 350.0],
                view_id="foil-1",
            ),
        ],
        repeat_counts={"NAME": 1, "STRENGTH": 1, "BATCH": 1},
        issues=[],
    )
    fake = FakeGeminiVisionClient([p1, p2])
    router = ExtractionRouter(client=fake)

    outcome = router.run(
        _make_test_png(),
        "image/png",
        _make_view_spec(),
        allow_fallback_neon=True,
        enable_targeted_crop=False,
    )

    assert len(fake.calls) == 2
    assert outcome.manual_review_required is True
    assert any(
        "missing_required_fields" in issue and "EXPIRY" in issue
        for issue in outcome.unresolved_issues
    )
    assert not any(
        inst.type == FieldType.EXPIRY and inst.observation_state == ObservationState.VISIBLE
        for inst in outcome.instances
    )


def test_prompts_instruct_margin_rotation_and_composition_strength_scans() -> None:
    sys_text = EXTRACTION_SYSTEM_INSTRUCTION.lower()
    p1 = build_extraction_prompt("foil-1", pass_kind="first_pass").lower()
    p2 = build_extraction_prompt(
        "foil-1",
        pass_kind="neon_retry",
        issues_to_fix=["missing_required_fields: Pass 1 returned zero occurrences for BATCH"],
    ).lower()
    p3 = build_extraction_prompt(
        "crop-1",
        pass_kind="targeted_crop",
        crop_hint="Field type hint: BATCH",
    ).lower()

    for text in (sys_text, p1, p2):
        assert "90°" in text or "90-degree" in text
        assert "vertical" in text
        assert "margin" in text
        assert "dot-matrix" in text
        assert "b.no." in text
        assert "composition" in text
        assert "strength" in text

    # Targeted crop stays focused on the zoomed region instead of repeating full-strip edge instructions.
    assert "all 4 strip edges" not in p3
    assert "<brand>-650" not in sys_text
    assert "<brand>-650" not in p1
    assert "explicit measurement unit" in sys_text
    assert "explicit measurement unit" in p1


def test_pass1_18_unitless_strength_issues_collapse_and_never_truncate_missing_fields() -> None:
    """When Pass 1 emits 18 unitless STRENGTH boxes and misses BATCH/EXPIRY, Pass 2 sees both."""
    instances = []
    for idx in range(18):
        col = idx % 6
        row = idx // 6
        x0 = 20.0 + col * 160.0
        y0 = 40.0 + row * 310.0
        instances.append(
            RawDetectedInstance(
                type="STRENGTH",
                raw="650",
                observation_state="visible",
                box_2d=[y0, x0, y0 + 180.0, x0 + 120.0],
                view_id="foil-1",
            )
        )
    p1 = RawExtractionPayload(
        instances=instances,
        repeat_counts={"STRENGTH": 18},
        issues=[],
    )
    p2 = _four_field_12_box_payload(all_batch_partial=False)
    fake = FakeGeminiVisionClient([p1, p2])
    router = ExtractionRouter(client=fake)

    outcome = router.run(
        _make_test_png(),
        "image/png",
        _make_view_spec(),
        allow_fallback_neon=True,
        enable_targeted_crop=False,
    )

    assert len(fake.calls) == 2
    retry_prompt = fake.calls[1].prompt
    assert "- Issue 1: missing_required_fields:" in retry_prompt
    assert "BATCH" in retry_prompt
    assert "EXPIRY" in retry_prompt
    assert "18× STRENGTH missing measurement unit ('650')" in retry_prompt
    assert retry_prompt.count("STRENGTH missing measurement unit") == 1
    assert outcome.model_used == "gemini-4-neon"
    assert outcome.manual_review_required is False


def test_pass3_targeted_crop_routes_to_first_pass_model_at_low_thinking() -> None:
    p1 = RawExtractionPayload(
        instances=[
            RawDetectedInstance(
                type="NAME",
                raw="PRODX",
                observation_state="visible",
                box_2d=[100.0, 50.0, 220.0, 350.0],
                view_id="foil-1",
            ),
            RawDetectedInstance(
                type="STRENGTH",
                raw="500 mg",
                observation_state="visible",
                box_2d=[260.0, 50.0, 360.0, 250.0],
                view_id="foil-1",
            ),
            RawDetectedInstance(
                type="BATCH",
                raw="B.No. AB...",
                observation_state="partial",
                box_2d=[500.0, 50.0, 660.0, 350.0],
                view_id="foil-1",
                issue="foil crease obscures middle character",
            ),
            RawDetectedInstance(
                type="EXPIRY",
                raw="EXP. 12/2028",
                observation_state="visible",
                box_2d=[700.0, 50.0, 820.0, 350.0],
                view_id="foil-1",
            ),
        ],
        repeat_counts={"NAME": 1, "STRENGTH": 1, "BATCH": 1, "EXPIRY": 1},
        issues=[],
    )
    p2 = p1.model_copy(deep=True)

    def _crop_reply(call: Any) -> RawExtractionPayload:
        view_id = call.view_id
        return RawExtractionPayload(
            instances=[
                RawDetectedInstance(
                    type="BATCH",
                    raw="B.No. AB123",
                    observation_state="visible",
                    box_2d=[150.0, 150.0, 850.0, 850.0],
                    view_id=view_id,
                )
            ],
            repeat_counts={"BATCH": 1},
            issues=[],
        )

    fake = FakeGeminiVisionClient([p1, p2, _crop_reply])
    router = ExtractionRouter(client=fake)

    outcome = router.run(
        _make_test_png(),
        "image/png",
        _make_view_spec(),
        allow_fallback_neon=True,
        enable_targeted_crop=True,
    )

    assert len(fake.calls) == 3
    assert fake.calls[2].pass_kind == "targeted_crop"
    assert fake.calls[2].model_id == "gemini-helium"
    assert fake.calls[2].thinking_level == "low"
    assert outcome.targeted_crop_used is True
