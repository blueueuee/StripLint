"""Complete 20-step combined backend E2E tests across backend.vision and backend.engine.

Exercises the full deterministic + mocked-perception pipeline with ZERO live
Gemini API calls, covering:
  1-8.  Synthetic strip render -> secure ingestion -> 4-pt rectification -> Box2D mapping ->
        offline fail-closed extract -> mocked Helium->Neon extract -> vision+engine /validate ->
        reviewer edit & immutable child SourceRevision derivation.
  9.    Reviewer-assisted PHOTO_AUDIT pixel-space geometry with zero physical tolerances.
  10-15. Canonical 2x5 topology oracle (1023/274/44/90/13/10), CG/CH/DG/CGJ/BEG exact counts,
        sequential dispensing replay (Report p. 12), scarcity & bipartite bounds, CP-SAT
        optimization & budget frontier, independent verifier pass + tampered candidate rejection.
  16-19. Evidence-level gating (PHOTO_AUDIT blocks optimize/budget/visual_test), CP4 engine
        adapter multi-stock resolution, complex retained-geometry masking (zero pixel leakage),
        and blinded paired CG vs CGJ visual evaluation.
  20.   Section 18 physical truncation vs simulated fragmentation distinction (incomplete
        original artwork never earns PRESERVED credit; severed complete artwork loses credit
        with SEVERED/WITHIN_LOSS_BAND distinct from TRUNCATED_ON_SOURCE).
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import math

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import Polygon as ShapelyPolygon

from backend.engine.audit import compute_design_delta, run_audit
from backend.engine.bounds import compute_bipartite_singleton_bound, compute_scarcity_bound
from backend.engine.containment import evaluate_component
from backend.engine.replay import run_replay
from backend.engine.solver import run_budget, run_optimize
from backend.engine.topology import (
    enumerate_connected_events,
    enumerate_connected_events_bitmask,
    enumerate_rectangular_events,
    filter_connected_stock,
    route_execution_mode,
)
from backend.engine.validate import validate_design
from backend.engine.verifier import VerificationDiscrepancyError, verify_candidate_independently
from backend.vision.blind_eval import VisualTestService, run_paired_visual_test
from backend.vision.client import FakeGeminiVisionClient
from backend.vision.config import VisionConfig
from backend.vision.engine_adapter import resolve_events_for_visual_test
from backend.vision.errors import AuthorizationDeniedError
from backend.vision.geometry import (
    apply_reviewer_instance_edits,
    build_reviewer_strip_geometry,
    map_box2d_to_rectified_polygon,
    rectify_four_point,
    verify_transform_round_trip,
)
from backend.vision.ingestion import decode_base64_image, ingest_image_bytes
from backend.vision.service import VisionService
from backend.vision.synthetic import render_retained_geometry_fragment, render_synthetic_strip
from backend.vision.types import (
    EngineVisualContext,
    ModelCallResult,
    PairedVisualArm,
    RawDetectedInstance,
    RawExtractionPayload,
    TokenUsage,
    ViewTransformSpec,
    VisualTestLimits,
)
from backend.vision.validation import validate_vision_revision
from shared.schemas.api import (
    AuditRequest,
    BudgetRequest,
    ExtractRequest,
    OptimizeRequest,
    ReplayRequest,
    ReplayStepSpec,
    ReplayTraceSpec,
    ValidateRequest,
    VisualTestRequest,
)
from shared.schemas.enums import (
    ComponentRole,
    ComponentStatus,
    EvidenceLevel,
    ExecutionMode,
    FieldOutcomeState,
    FieldType,
    LayerType,
    MissingReason,
    ObservationState,
    PlacementPermission,
    PopulationProfile,
    ReviewState,
    SolverProofStatus,
    VisualRecognitionOutcome,
    allowed_operations,
)
from shared.schemas.fixtures.builder import build_canonical_2x5_design, build_grid_geometry
from shared.schemas.geometry import CellGeometry, Point2D, Polygon2D
from shared.schemas.models import AuditPlan, Instance, JointScenario, WorkloadLimits


def _rect(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(
        points=[
            Point2D(x=x0, y=y0),
            Point2D(x=x1, y=y0),
            Point2D(x=x1, y=y1),
            Point2D(x=x0, y=y1),
        ]
    )


class _PixelAwareBlindStub(FakeGeminiVisionClient):
    """Offline stub reading only rendered fragment pixels (zero GT passed to inference)."""

    def extract_view(self, **kwargs: object) -> ModelCallResult:
        self.calls.append(dict(kwargs))
        img_bytes = kwargs["image_bytes"]
        assert isinstance(img_bytes, bytes)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        arr = np.asarray(img)
        w, h = img.size
        cell_coords = {"C": (2, 0), "G": (1, 1), "J": (4, 1)}
        observations: list[dict[str, object]] = []
        for col, row in cell_coords.values():
            x0, x1 = int(col * w / 5), int((col + 1) * w / 5)
            y0, y1 = int(row * h / 2), int((row + 1) * h / 2)
            patch = arr[y0:y1, x0:x1]
            if np.any(np.all(patch < 90, axis=-1)):
                bx0, bx1 = col * 200 + 20, col * 200 + 180
                by_base = row * 500
                for idx, (ft, val) in enumerate(
                    [
                        ("NAME", "SYNTHAMOL"),
                        ("STRENGTH", "500 mg"),
                        ("BATCH", "LOT SL2601"),
                        ("EXPIRY", "EXP 12/2028"),
                    ]
                ):
                    by0 = by_base + 50 + idx * 100
                    observations.append(
                        {
                            "type": ft,
                            "raw": val,
                            "observation_state": "visible",
                            "box_2d": [by0, bx0, by0 + 75, bx1],
                        }
                    )
        return ModelCallResult(
            model_id=str(kwargs["model_id"]),
            view_id=str(kwargs["view_id"]),
            pass_kind=kwargs["pass_kind"],  # type: ignore[arg-type]
            raw_text=json.dumps({"observations": observations, "issues": []}),
            parsed_payload=None,
            latency_s=0.001,
            usage=TokenUsage(),
            status="completed",
        )


class TestCombinedBackend20StepE2E:
    def test_steps_01_to_09_perception_validation_edits_and_pixel_photo_audit(self) -> None:
        cg = build_canonical_2x5_design("CG")

        # Step 1: Render clean synthetic strip with zero GT leakage in PNG metadata
        rendered = render_synthetic_strip(cg, condition="clean", seed=42, dpi=150)
        assert b"SYNTHAMOL" not in rendered.image_bytes
        assert b"SL2601" not in rendered.image_bytes

        # Step 2: Secure base64 decode & ingestion + SHA-256 digest
        b64 = base64.b64encode(rendered.image_bytes).decode("ascii")
        raw_bytes = decode_base64_image(b64)
        sanitized = ingest_image_bytes(raw_bytes, declared_mime="image/png")
        assert sanitized.artifact_digest == hashlib.sha256(sanitized.image_bytes).hexdigest()
        assert sanitized.metadata_stripped is True

        # Step 3: 4-point rectification — uncalibrated vs calibrated with landmarks + mirror
        w, h = float(sanitized.width), float(sanitized.height)
        corners = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
        rect_uncal = rectify_four_point(sanitized.image_bytes, corners)
        assert rect_uncal.scale_calibrated is False
        assert rect_uncal.unit == "px"

        rect_cal = rectify_four_point(
            sanitized.image_bytes,
            corners,
            output_size=(sanitized.width, sanitized.height),
            known_physical_size_mm=(100.0, 40.0),
            check_landmarks=[((w / 2.0, h / 2.0), (w / 2.0, h / 2.0))],
            asymmetric_marker_expected="NOTCH_BR",
            asymmetric_marker_observed="NOTCH_BR",
        )
        assert rect_cal.scale_calibrated is True
        assert rect_cal.unit == "mm"
        assert (
            verify_transform_round_trip(
                rect_cal.forward_transform, rect_cal.inverse_transform, corners
            )
            < 1e-6
        )

        # Step 4: Box2D -> Polygon2D exact Report p. 6 verification
        p6_spec = ViewTransformSpec(
            view_id="foil-1",
            view_width=2000,
            view_height=1000,
            rectified_width=2000,
            rectified_height=1000,
            view_is_rectified=True,
        )
        _, p6_poly = map_box2d_to_rectified_polygon([200, 680, 260, 920], p6_spec)
        assert p6_poly.points[0] == Point2D(x=1360.0, y=200.0)
        assert p6_poly.points[2] == Point2D(x=1840.0, y=260.0)

        # Step 5: Fail-closed offline extract (source_authorized=False -> 0 cloud calls)
        fake_offline = FakeGeminiVisionClient(responses=[])
        svc_offline = VisionService(
            config=VisionConfig(allow_cloud_extraction=True),
            client=fake_offline,
        )
        offline_resp = asyncio.run(
            svc_offline.extract(
                ExtractRequest(
                    design_id="e2e-photo",
                    product_id="prod-e2e",
                    source_authorized=False,
                    source_permission="unverified",
                    image_base64=b64,
                    mime_type="image/png",
                )
            )
        )
        assert offline_resp.model_used == "offline_manual"
        assert offline_resp.manual_review_required is True
        assert len(fake_offline.calls) == 0

        # Step 6: Authorized mocked extract (Helium bad box -> Neon valid 4-field packet in cell C)
        bad_pass1 = RawExtractionPayload(
            instances=[
                RawDetectedInstance(
                    type="NAME", raw="SYNTHAMOL", box_2d=[900.0, 900.0, 100.0, 100.0]
                )
            ]
        )
        good_pass2 = RawExtractionPayload(
            instances=[
                RawDetectedInstance(
                    type="NAME", raw="SYNTHAMOL", box_2d=[50.0, 420.0, 125.0, 580.0]
                ),
                RawDetectedInstance(
                    type="STRENGTH", raw="500 mg", box_2d=[150.0, 420.0, 225.0, 580.0]
                ),
                RawDetectedInstance(
                    type="BATCH", raw="LOT SL2601", box_2d=[250.0, 420.0, 325.0, 580.0]
                ),
                RawDetectedInstance(
                    type="EXPIRY", raw="EXP 12/2028", box_2d=[350.0, 420.0, 425.0, 580.0]
                ),
            ]
        )
        fake_auth = FakeGeminiVisionClient(responses=[bad_pass1, good_pass2])
        svc_auth = VisionService(
            config=VisionConfig(allow_cloud_extraction=True),
            client=fake_auth,
        )
        ext_resp = asyncio.run(
            svc_auth.extract(
                ExtractRequest(
                    design_id="e2e-photo",
                    product_id="prod-e2e",
                    source_authorized=True,
                    source_permission="authorized_synthetic",
                    image_base64=b64,
                    mime_type="image/png",
                )
            )
        )
        assert ext_resp.fallback_triggered is True
        assert ext_resp.model_used == "gemini-4-neon"
        assert ext_resp.revision.evidence_level == EvidenceLevel.PHOTO_AUDIT
        assert ext_resp.revision.unit == "px"
        assert len(ext_resp.instances) == 4
        assert all(i.review_state == ReviewState.UNREVIEWED for i in ext_resp.instances)
        assert all(i.permission == PlacementPermission.LOCKED for i in ext_resp.instances)

        # Step 7 & 8: Reviewer builds pixel-space StripGeometry + confirms instances -> child revision
        cw, ch = ext_resp.revision.width / 5.0, ext_resp.revision.height / 2.0
        px_cells = [
            CellGeometry(
                cell_id=chr(ord("A") + r * 5 + c),
                row=r,
                col=c,
                polygon=_rect(c * cw, r * ch, (c + 1) * cw, (r + 1) * ch),
            )
            for r in range(2)
            for c in range(5)
        ]
        px_geom = build_reviewer_strip_geometry(
            ext_resp.revision,
            px_cells,
            geometry_id="geom-photo-px",
        )
        assert px_geom.unit == "px"

        edit_map = {
            inst.instance_id: {
                "review_state": ReviewState.CONFIRMED,
                "approved_value_ref": inst.raw,
            }
            for inst in ext_resp.instances
        }
        child_rev, confirmed_insts = apply_reviewer_instance_edits(
            ext_resp.revision,
            ext_resp.instances,
            edit_map,
            reviewer="qa_lead",
            notes="Confirmed extracted 4-field packet in cell C",
        )
        assert child_rev.parent_revision_id == ext_resp.revision.revision_id
        assert child_rev.revision_digest != ext_resp.revision.revision_digest

        # Compose vision + engine /validate
        val_req = ValidateRequest(
            revision=child_rev,
            geometry=px_geom,
            instances=confirmed_insts,
            process_profile=None,
        )
        vis_val = validate_vision_revision(val_req)
        eng_val = validate_design(val_req)
        assert vis_val.valid is True
        assert vis_val.scale_calibrated is False
        assert eng_val.valid is True
        assert eng_val.allowed_evidence_level == EvidenceLevel.PHOTO_AUDIT
        assert "optimize_process" not in eng_val.permitted_operations
        assert "physical_budget" not in eng_val.permitted_operations
        assert "visual_test" not in eng_val.permitted_operations

        # Step 9: Pixel-space PHOTO_AUDIT runs cleanly with zero physical tolerances
        px_audit = run_audit(
            AuditRequest(
                revision=child_rev,
                geometry=px_geom,
                instances=confirmed_insts,
                process_profile=None,
                plan=AuditPlan(plan_id="plan-photo-px"),
            )
        )
        assert px_audit.bundle.intact_control is not None
        assert px_audit.bundle.intact_control.status == ComponentStatus.COMPLETE
        # Single packet in C -> 0/274 joint successes
        assert (
            px_audit.bundle.population_summary[PopulationProfile.ALL_CONNECTED].joint_successes == 0
        )

    def test_steps_10_to_16_canonical_oracles_replay_bounds_cpsat_verifier_and_gating(self) -> None:
        cg = build_canonical_2x5_design("CG")
        ch = build_canonical_2x5_design("CH")
        dg = build_canonical_2x5_design("DG")
        cgj = build_canonical_2x5_design("CGJ")
        beg = build_canonical_2x5_design("BEG")
        plan = AuditPlan(plan_id="plan-oracle", target_joint_fraction=0.35)

        # Step 10: Exact 2x5 topology oracle numbers (Report pp. 10, 14, 25-27)
        events_bitmask, nonempty_masks = enumerate_connected_events_bitmask(cg.geometry)
        events_redelmeier = enumerate_connected_events(cg.geometry)
        rect_events = enumerate_rectangular_events(cg.geometry)
        conn_stock = filter_connected_stock(events_redelmeier)
        assert nonempty_masks == 1023
        assert len(events_bitmask) == len(events_redelmeier) == 274
        assert len(rect_events) == 44
        assert len(conn_stock) == 90
        assert sum(1 for e in events_redelmeier if len(e.outgoing_cells) == 2) == 13
        assert sum(1 for e in events_redelmeier if len(e.outgoing_cells) == 1) == 10

        # Step 11: Exact canonical design audit counts & baseline floor delta rejections
        def _all_conn(snap: object) -> object:
            aud = run_audit(
                AuditRequest(
                    revision=snap.revision,  # type: ignore[attr-defined]
                    geometry=snap.geometry,  # type: ignore[attr-defined]
                    instances=snap.instances,  # type: ignore[attr-defined]
                    process_profile=snap.process_profile,  # type: ignore[attr-defined]
                    plan=plan,
                )
            )
            return aud, aud.bundle.population_summary[PopulationProfile.ALL_CONNECTED]

        cg_aud, s_cg = _all_conn(cg)
        _, s_ch = _all_conn(ch)
        _, s_dg = _all_conn(dg)
        _, s_cgj = _all_conn(cgj)
        _, s_beg = _all_conn(beg)

        assert (
            s_cg.outgoing_successes,
            s_cg.pair_successes,
            s_cg.singleton_successes,
            s_cg.joint_successes,
        ) == (
            247,
            6,
            2,
            48,
        )
        assert math.isclose(s_cg.joint_successes / 274, 0.17518248, rel_tol=1e-4)
        assert (s_ch.outgoing_successes, s_ch.pair_successes, s_ch.joint_successes) == (248, 5, 50)
        assert (s_dg.outgoing_successes, s_dg.pair_successes, s_dg.joint_successes) == (238, 6, 50)
        assert (
            s_cgj.outgoing_successes,
            s_cgj.pair_successes,
            s_cgj.singleton_successes,
            s_cgj.joint_successes,
        ) == (
            258,
            8,
            3,
            106,
        )
        assert (
            s_beg.outgoing_successes,
            s_beg.pair_successes,
            s_beg.singleton_successes,
            s_beg.joint_successes,
        ) == (
            250,
            7,
            3,
            114,
        )

        # Pair regression on CH and outgoing regression on DG rejected under baseline floors
        assert compute_design_delta(cg, ch, plan).accepted_under_floors is False
        assert compute_design_delta(cg, dg, plan).accepted_under_floors is False
        assert compute_design_delta(cg, cgj, plan).accepted_under_floors is True
        assert compute_design_delta(cg, beg, plan).accepted_under_floors is True

        # Step 12: Report p. 12 sequential dispensing replay trace on CG
        trace = ReplayTraceSpec(
            trace_id="trace-p12-cg",
            steps=[
                ReplayStepSpec(
                    parent_component_cells=list("ABCDEFGHIJ"), outgoing_cells=["A", "B", "C"]
                ),
                ReplayStepSpec(parent_component_cells=list("DEFGHIJ"), outgoing_cells=["F", "G"]),
                ReplayStepSpec(
                    parent_component_cells=list("DEHIJ"), outgoing_cells=["D", "E", "I", "J"]
                ),
                ReplayStepSpec(parent_component_cells=["H"], outgoing_cells=["H"]),
            ],
        )
        rep = run_replay(
            ReplayRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan,
                traces=[trace],
            )
        )
        tr = rep.results[0]
        assert (tr.complete_issues, tr.total_issues) == (2, 4)
        assert (tr.joint_proper_splits, tr.total_proper_splits) == (1, 3)
        assert tr.first_stock_failure_step == 2
        assert tr.peak_incomplete_stock_units == 5

        # Step 13: Pre-search scarcity & bipartite bounds
        assert cg.process_profile is not None
        scarcity = compute_scarcity_bound(
            cg.geometry, {f: 2 for f in FieldType}, target_joint_fraction=0.35
        )
        assert scarcity.max_joint_events_by_count == 90
        assert scarcity.rules_out_target is True
        bip = compute_bipartite_singleton_bound(cg.geometry, cg.process_profile.anchors)
        assert bip.max_matched_singletons == 10

        # Step 14: CP-SAT optimization (relocated BEG=114 & fixed-site CGJ=106) + budget frontier
        prof3 = cg.process_profile.model_copy(
            update={
                "repetition_bounds": [
                    rb.model_copy(update={"max_copies": 3})
                    for rb in cg.process_profile.repetition_bounds
                ],
                "area_limits_mm2": {LayerType.REGISTERED_ARTWORK.value: 720.0},
            }
        )
        cg_aud3 = run_audit(
            AuditRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=prof3,
                plan=plan,
            )
        )
        opt_reloc = run_optimize(
            OptimizeRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=prof3,
                plan=plan,
                audit_digest=cg_aud3.bundle.bundle_digest,
                allow_relocation=True,
            )
        )
        assert opt_reloc.solver_status == SolverProofStatus.OPTIMAL
        assert opt_reloc.independent_check_passed is True
        assert opt_reloc.bundle is not None
        assert (
            opt_reloc.bundle.population_summary[PopulationProfile.ALL_CONNECTED].joint_successes
            == 114
        )

        bud = run_budget(
            BudgetRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan,
                audit_digest=cg_aud.bundle.bundle_digest,
                target_joint_fraction=0.35,
                max_extra_copies=1,
            )
        )
        assert bud.scarcity_bound.rules_out_target is True
        assert any(
            pt.extra_copies == 1 and pt.achieved_joint_fraction >= 0.35 for pt in bud.frontier
        )

        # Step 15: Independent verifier passes valid candidate and rejects tampered candidates
        verify_candidate_independently(
            cg.geometry,
            opt_reloc.selected_instances,
            prof3,
            plan,
            claimed_joint_successes=114,
        )
        # Tampered claimed score (115 != 114) MUST fail
        with pytest.raises(VerificationDiscrepancyError):
            verify_candidate_independently(
                cg.geometry,
                opt_reloc.selected_instances,
                prof3,
                plan,
                claimed_joint_successes=115,
            )
        # Tampered locked baseline instance MUST fail
        locked_base = [
            i.model_copy(update={"permission": PlacementPermission.LOCKED}) for i in cg.instances
        ]
        tampered = list(locked_base)
        tampered[0] = tampered[0].model_copy(update={"raw": "TAMPERED_NAME"})
        with pytest.raises(VerificationDiscrepancyError):
            verify_candidate_independently(
                cg.geometry,
                tampered,
                prof3,
                plan,
                baseline_instances=locked_base,
            )

        # Step 16: Evidence-level gating — PHOTO_AUDIT forbids visual_test / optimize_process
        assert "visual_test" not in allowed_operations(EvidenceLevel.PHOTO_AUDIT)
        assert "optimize_process" not in allowed_operations(EvidenceLevel.PHOTO_AUDIT)
        photo_rev = cg.revision.model_copy(update={"evidence_level": EvidenceLevel.PHOTO_AUDIT})
        svc_vt = VisualTestService(
            config=VisionConfig(allow_cloud_extraction=True),
            client=_PixelAwareBlindStub(),
            limits=VisualTestLimits(max_live_calls=10),
        )
        with pytest.raises(AuthorizationDeniedError):
            svc_vt.run(
                VisualTestRequest(
                    revision=photo_rev,
                    geometry=cg.geometry,
                    instances=cg.instances,
                    event_ids=["evt-CH"],
                    conditions=["clean"],
                    render_dpi=150,
                    seed=42,
                ),
                source_authorized=True,
            )

    def test_steps_17_to_20_cp4_blind_paired_eval_and_section_18_truncation_semantics(
        self,
    ) -> None:
        cg = build_canonical_2x5_design("CG")
        cgj = build_canonical_2x5_design("CGJ")

        # Step 17: CP4 engine adapter resolves evt-CH into 3 non-pooled fragments
        frags_cg = resolve_events_for_visual_test(
            cg.geometry,
            cg.instances,
            ["evt-CH"],
            context=EngineVisualContext(process_profile=cg.process_profile),
        )
        assert [f.component_id for f in frags_cg] == [
            "out-C_H",
            "stock-0-A_B_F_G",
            "stock-1-D_E_I_J",
        ]
        assert [f.geometry_complete for f in frags_cg] == [True, True, False]

        # Step 18: Complex retained-geometry masking (Polygon with interior hole) — zero leaked text
        outer_box = ShapelyPolygon([(0.0, 0.0), (100.0, 0.0), (100.0, 40.0), (0.0, 40.0)])
        hole_over_c = [(40.0, 0.0), (60.0, 0.0), (60.0, 20.0), (40.0, 20.0)]
        holed_poly = ShapelyPolygon(outer_box.exterior.coords, [hole_over_c])
        neutral = (232, 235, 238)
        png_hole, _, _, (pw, ph) = render_retained_geometry_fragment(
            cg,
            holed_poly,
            dpi=150,
            condition="blur",
            seed=42,
            neutral_bg=neutral,
        )
        arr = np.asarray(Image.open(io.BytesIO(png_hole)).convert("RGB"))
        # Center of cell C (column 2 of 5, row 0 of 2) MUST be strictly exact neutral_bg even under blur!
        cx0, cx1 = int(0.45 * pw), int(0.55 * pw)
        cy0, cy1 = int(0.10 * ph), int(0.40 * ph)
        assert np.all(arr[cy0:cy1, cx0:cx1] == np.array(neutral, dtype=np.uint8))

        # Step 19: Blinded paired CG vs CGJ visual evaluation (6 exact calls, separate columns)
        stub = _PixelAwareBlindStub()
        vt_svc = VisualTestService(
            config=VisionConfig(allow_cloud_extraction=True),
            client=stub,
            limits=VisualTestLimits(max_live_calls=20, max_dpi=300),
        )
        req_cg = VisualTestRequest(
            revision=cg.revision,
            geometry=cg.geometry,
            instances=cg.instances,
            event_ids=["evt-CH"],
            conditions=["clean"],
            render_dpi=150,
            seed=42,
            model_id="gemini-helium",
        )
        req_cgj = VisualTestRequest(
            revision=cgj.revision,
            geometry=cgj.geometry,
            instances=cgj.instances,
            event_ids=["evt-CH"],
            conditions=["clean"],
            render_dpi=150,
            seed=42,
            model_id="gemini-helium",
        )
        paired = run_paired_visual_test(
            PairedVisualArm(
                arm_label="CG",
                request=req_cg,
                context=EngineVisualContext(process_profile=cg.process_profile),
            ),
            PairedVisualArm(
                arm_label="CGJ",
                request=req_cgj,
                context=EngineVisualContext(process_profile=cgj.process_profile),
            ),
            service=vt_svc,
            source_authorized=True,
        )
        assert paired.total_model_calls == len(stub.calls) == 6
        assert paired.arm_a_response.matrix_counts == {
            "complete_exact_localized": 2,
            "incomplete_missing_or_partial": 1,
        }
        assert paired.arm_b_response.matrix_counts == {"complete_exact_localized": 3}
        assert all(d.human_legibility_measured is False for d in paired.detailed_trials)
        assert any(
            t.recognition_outcome == VisualRecognitionOutcome.MISSING
            for t in paired.arm_a_response.trials
        )

        # Step 20: Section 18 Physical Truncation vs Simulated Fragmentation Loss Distinction
        # 20a. Incomplete original artwork (PARTIAL + CONFIRMED on C's EXPIRY) cannot earn PRESERVED
        #      credit and cannot improve fragmentation retention score!
        partial_cg_instances = [
            inst.model_copy(
                update={
                    "raw": "EXP 12/20",
                    "observation_state": ObservationState.PARTIAL,
                    "review_state": ReviewState.CONFIRMED,
                }
            )
            if inst.instance_id == "inst-CG-C-expiry"
            else inst
            for inst in cg.instances
        ]
        frags_partial = resolve_events_for_visual_test(
            cg.geometry,
            partial_cg_instances,
            ["evt-CH"],
            context=EngineVisualContext(process_profile=cg.process_profile),
        )
        out_partial = next(f for f in frags_partial if f.role == ComponentRole.OUTGOING)
        assert out_partial.geometry_complete is False
        exp_fo_partial = next(
            fo
            for fo in out_partial.component_outcome.field_outcomes
            if fo.field == FieldType.EXPIRY
        )
        assert exp_fo_partial.state == FieldOutcomeState.MISSING
        assert exp_fo_partial.missing_reason == MissingReason.TRUNCATED_ON_SOURCE

        # Verify fragmentation audit score with partial original C-EXPIRY strictly degrades vs baseline CG
        plan = AuditPlan(plan_id="plan-trunc")
        base_joint = (
            run_audit(
                AuditRequest(
                    revision=cg.revision,
                    geometry=cg.geometry,
                    instances=cg.instances,
                    process_profile=cg.process_profile,
                    plan=plan,
                )
            )
            .bundle.population_summary[PopulationProfile.ALL_CONNECTED]
            .joint_successes
        )
        partial_joint = (
            run_audit(
                AuditRequest(
                    revision=cg.revision,
                    geometry=cg.geometry,
                    instances=partial_cg_instances,
                    process_profile=cg.process_profile,
                    plan=plan,
                )
            )
            .bundle.population_summary[PopulationProfile.ALL_CONNECTED]
            .joint_successes
        )
        assert partial_joint == 0 < base_joint == 48

        # 20b. Complete VISIBLE+CONFIRMED occurrence spanning cut seam x=60 (between C and D)
        #      loses COMPLETE credit after simulated cut with MissingReason.SEVERED (distinct from
        #      MissingReason.TRUNCATED_ON_SOURCE!).
        seam_straddling = [
            inst.model_copy(update={"polygon": _rect(52.0, 14.0, 68.0, 17.0)})
            if inst.instance_id == "inst-CG-C-expiry"
            else inst
            for inst in cg.instances
        ]
        frags_severed = resolve_events_for_visual_test(
            cg.geometry,
            seam_straddling,
            ["evt-CH"],
            context=EngineVisualContext(process_profile=cg.process_profile),
        )
        out_severed = next(f for f in frags_severed if f.role == ComponentRole.OUTGOING)
        assert out_severed.geometry_complete is False
        exp_fo_severed = next(
            fo
            for fo in out_severed.component_outcome.field_outcomes
            if fo.field == FieldType.EXPIRY
        )
        assert exp_fo_severed.state == FieldOutcomeState.MISSING
        assert exp_fo_severed.missing_reason == MissingReason.SEVERED
        assert exp_fo_severed.missing_reason != exp_fo_partial.missing_reason

        # 20c. Complete VISIBLE+CONFIRMED occurrence intact on unclipped cell C but cut by a
        #      simulated seam loss band fails with MissingReason.WITHIN_LOSS_BAND (also distinct
        #      from TRUNCATED_ON_SOURCE!).
        frags_band = resolve_events_for_visual_test(
            cg.geometry,
            cg.instances,
            ["evt-CH"],
            context=EngineVisualContext(
                process_profile=cg.process_profile,
                scenario=JointScenario(scenario_id="loss-3mm", seam_loss_band=3.0),
            ),
        )
        out_band = next(f for f in frags_band if f.role == ComponentRole.OUTGOING)
        exp_fo_band = next(
            fo for fo in out_band.component_outcome.field_outcomes if fo.field == FieldType.EXPIRY
        )
        assert exp_fo_band.state == FieldOutcomeState.MISSING
        assert exp_fo_band.missing_reason == MissingReason.WITHIN_LOSS_BAND
        assert exp_fo_band.missing_reason != MissingReason.TRUNCATED_ON_SOURCE

        # 20d. Unreviewed PARTIAL occurrence yields UNKNOWN (zero PRESERVED credit)
        unrev_partial = Instance(
            instance_id="inst-unrev-partial",
            type=FieldType.EXPIRY,
            raw="EXP 12/",
            polygon=_rect(42.0, 14.0, 58.0, 17.0),
            layer=LayerType.VARIABLE_CODER,
            observation_state=ObservationState.PARTIAL,
            review_state=ReviewState.UNREVIEWED,
        )
        cell_c_poly = ShapelyPolygon([(40.0, 0.0), (60.0, 0.0), (60.0, 20.0), (40.0, 20.0)])
        comp_unrev = evaluate_component(
            component_id="out-C",
            cell_ids=["C"],
            retained_poly=cell_c_poly,
            unclipped_poly=cell_c_poly,
            instances=[unrev_partial],
            required_fields=[FieldType.EXPIRY],
            geometry_unit="mm",
        )
        assert comp_unrev.status == ComponentStatus.UNRESOLVED_UNKNOWN
        assert comp_unrev.field_outcomes[0].state == FieldOutcomeState.UNKNOWN

    def test_two_partial_occurrences_cannot_combine_even_when_confirmed(self) -> None:
        cg = build_canonical_2x5_design("CG")
        # Two complementary PARTIAL halves of EXPIRY ("EXP 12/" + "2028") with CONFIRMED
        # identity + approved_value_ref MUST NEVER combine to earn PRESERVED credit!
        partial_left = Instance(
            instance_id="inst-partial-left",
            type=FieldType.EXPIRY,
            raw="EXP 12/",
            approved_value_ref="EXP 12/2028",
            polygon=_rect(42.0, 14.0, 50.0, 17.0),
            layer=LayerType.VARIABLE_CODER,
            observation_state=ObservationState.PARTIAL,
            review_state=ReviewState.CONFIRMED,
        )
        partial_right = Instance(
            instance_id="inst-partial-right",
            type=FieldType.EXPIRY,
            raw="2028",
            approved_value_ref="EXP 12/2028",
            polygon=_rect(50.5, 14.0, 58.0, 17.0),
            layer=LayerType.VARIABLE_CODER,
            observation_state=ObservationState.PARTIAL,
            review_state=ReviewState.CONFIRMED,
        )
        cell_c = ShapelyPolygon([(40.0, 0.0), (60.0, 0.0), (60.0, 20.0), (40.0, 20.0)])
        comp = evaluate_component(
            component_id="out-C-partials",
            cell_ids=["C"],
            retained_poly=cell_c,
            unclipped_poly=cell_c,
            instances=[partial_left, partial_right],
            required_fields=[FieldType.EXPIRY],
            geometry_unit="mm",
        )
        assert comp.status == ComponentStatus.FAILED_MISSING
        assert comp.field_outcomes[0].state == FieldOutcomeState.MISSING
        assert comp.field_outcomes[0].missing_reason == MissingReason.TRUNCATED_ON_SOURCE
        assert comp.field_outcomes[0].retained_instance_id is None

        # Even inside a full strip audit (replacing C's EXPIRY), both halves fail to grant PRESERVED
        swapped = [i for i in cg.instances if i.instance_id != "inst-CG-C-expiry"] + [
            partial_left,
            partial_right,
        ]
        frags = resolve_events_for_visual_test(
            cg.geometry,
            swapped,
            ["evt-CH"],
            context=EngineVisualContext(process_profile=cg.process_profile),
        )
        out_frag = next(f for f in frags if f.role == ComponentRole.OUTGOING)
        assert out_frag.geometry_complete is False
        exp_fo = next(
            fo for fo in out_frag.component_outcome.field_outcomes if fo.field == FieldType.EXPIRY
        )
        assert exp_fo.state == FieldOutcomeState.MISSING
        assert exp_fo.missing_reason == MissingReason.TRUNCATED_ON_SOURCE

    def test_independent_verifier_rejects_all_violation_classes_and_stale_digest(self) -> None:
        cg = build_canonical_2x5_design("CG")
        assert cg.process_profile is not None
        plan = AuditPlan(plan_id="plan-ver-neg", target_joint_fraction=0.35)
        prof = cg.process_profile.model_copy(
            update={
                "repetition_bounds": [
                    rb.model_copy(update={"max_copies": 4})
                    for rb in cg.process_profile.repetition_bounds
                ]
            }
        )

        # 1. Overlapping movable placements on same layer (different semantic groups)
        overlapping = list(cg.instances) + [
            Instance(
                instance_id="inst-overlap-dup",
                type=FieldType.NAME,
                raw="SYNTHAMOL",
                approved_value_ref="SYNTHAMOL",
                semantic_group="pkt-overlap",
                polygon=cg.instances[0].polygon,
                layer=LayerType.REGISTERED_ARTWORK,
                permission=PlacementPermission.MOVABLE,
                observation_state=ObservationState.VISIBLE,
                review_state=ReviewState.CONFIRMED,
            )
        ]
        with pytest.raises(VerificationDiscrepancyError, match="overlap"):
            verify_candidate_independently(cg.geometry, overlapping, prof, plan)

        # 2. Out-of-bounds / outside-anchor movable placement
        oob_insts = list(cg.instances)
        oob_insts[0] = oob_insts[0].model_copy(update={"polygon": _rect(150.0, 2.0, 166.0, 5.0)})
        with pytest.raises(VerificationDiscrepancyError, match="AnchorSites"):
            verify_candidate_independently(cg.geometry, oob_insts, prof, plan)

        # 3. Reserved fixture collision
        prof_res = prof.model_copy(update={"reserved_fixtures": [cg.instances[0].polygon]})
        with pytest.raises(VerificationDiscrepancyError, match="reserved fixture"):
            verify_candidate_independently(cg.geometry, cg.instances, prof_res, plan)

        # 4. Tampered locked baseline geometry / value
        locked_base = [
            i.model_copy(update={"permission": PlacementPermission.LOCKED}) for i in cg.instances
        ]
        tampered = list(locked_base)
        tampered[0] = tampered[0].model_copy(update={"polygon": _rect(43.0, 2.0, 59.0, 5.0)})
        with pytest.raises(VerificationDiscrepancyError, match="locked baseline"):
            verify_candidate_independently(
                cg.geometry, tampered, prof, plan, baseline_instances=locked_base
            )

        # 5. Wrong claimed objective / joint score
        with pytest.raises(VerificationDiscrepancyError):
            verify_candidate_independently(
                cg.geometry, cg.instances, prof, plan, claimed_joint_successes=99
            )

        # 6. Stale audit_digest rejected by run_optimize
        with pytest.raises(ValueError, match="digest|stale"):
            run_optimize(
                OptimizeRequest(
                    revision=cg.revision,
                    geometry=cg.geometry,
                    instances=cg.instances,
                    process_profile=prof,
                    plan=plan,
                    audit_digest="stale-digest-0000",
                    allow_relocation=True,
                )
            )

    def test_large_grid_execution_routing_and_solver_time_limit_honesty(self) -> None:
        # 4x4 = 16 cells exceeds default max_cells_exhaustive=15 -> AUTO routes to SAMPLED,
        # explicit EXHAUSTIVE raises ValueError (no unbounded blowup).
        large_geom = build_grid_geometry(4, 4, cell_width_mm=20.0, cell_height_mm=20.0)
        limits = WorkloadLimits(max_cells_exhaustive=15, max_events_interactive=5000)
        assert route_execution_mode(large_geom, ExecutionMode.AUTO, limits) == ExecutionMode.SAMPLED
        with pytest.raises(ValueError, match="exceeds max_cells_exhaustive"):
            route_execution_mode(large_geom, ExecutionMode.EXHAUSTIVE, limits)

        # Very tight solver_time_limit_s returns an honest valid SolverProofStatus without fabricating
        # invalid solutions or crashing.
        cg = build_canonical_2x5_design("CG")
        assert cg.process_profile is not None
        tight_plan = AuditPlan(
            plan_id="plan-tight-timeout",
            target_joint_fraction=0.35,
            limits=WorkloadLimits(solver_time_limit_s=0.05),
        )
        prof3 = cg.process_profile.model_copy(
            update={
                "repetition_bounds": [
                    rb.model_copy(update={"max_copies": 3})
                    for rb in cg.process_profile.repetition_bounds
                ],
                "area_limits_mm2": {LayerType.REGISTERED_ARTWORK.value: 720.0},
            }
        )
        aud = run_audit(
            AuditRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=prof3,
                plan=tight_plan,
            )
        )
        opt = run_optimize(
            OptimizeRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=prof3,
                plan=tight_plan,
                audit_digest=aud.bundle.bundle_digest,
                allow_relocation=True,
            )
        )
        assert opt.solver_status in (
            SolverProofStatus.OPTIMAL,
            SolverProofStatus.FEASIBLE,
            SolverProofStatus.UNKNOWN,
        )
        assert opt.elapsed_s >= 0.0
        if opt.solver_status in (SolverProofStatus.OPTIMAL, SolverProofStatus.FEASIBLE):
            assert opt.independent_check_passed is True
