"""TDD tests for backend/vision/redesign_simulation.py (Stage 5 Track C)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from backend.engine.validate import validate_design
from backend.engine.verifier import VerificationDiscrepancyError, verify_candidate_independently
from backend.vision.redesign_simulation import (
    FieldTemplateAssumptions,
    HypotheticalRedesignAssumptions,
    ProvisionalAutoAnalysisResult,
    SmartReviewGroup,
    SmartReviewSummary,
    build_canonical_synthetic_simulation,
    build_design_simulation_snapshot,
    build_provisional_real_photo_simulation,
    build_smart_review_summary,
    check_template_overflow,
    compare_fragment_before_after,
    derive_cell_proportional_templates,
    run_provisional_real_photo_redesign,
    run_redesign_optimization,
    select_auto_audit_plan,
)
from backend.vision.reviewer_workflow import ConfirmedDesignHandoff
from backend.vision.types import VisionValidationReport
from shared.schemas import (
    CellGeometry,
    EvidenceLevel,
    ExtractResponse,
    FieldOutcomeState,
    FieldType,
    Instance,
    LayerType,
    ObservationState,
    PlacementPermission,
    Point2D,
    Polygon2D,
    ReviewState,
    SeamPolyline,
    SolverProofStatus,
    SourceRevision,
    StripGeometry,
    Transform2D,
    ValidateRequest,
    compute_canonical_digest,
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


def _make_photo_audit_handoff(
    *,
    batch_unreadable: bool = False,
    large_keep_out_in_cell_a: bool = False,
) -> ConfirmedDesignHandoff:
    """Build a realistic immutable PHOTO_AUDIT ConfirmedDesignHandoff (2x3 strip in px)."""
    # 600 x 400 px foil -> 3 cols x 2 rows (200 x 200 px per cell)
    w_px, h_px = 600.0, 400.0
    cw, ch = 200.0, 200.0
    cells: list[CellGeometry] = []
    labels = [["A", "B", "C"], ["D", "E", "F"]]
    for r in range(2):
        for c in range(3):
            cid = labels[r][c]
            x0, y0 = c * cw, r * ch
            if large_keep_out_in_cell_a and cid == "A":
                # Keep-out covers almost the entire cell A so templates cannot fit!
                ko = _rect(x0 + 8.0, y0 + 8.0, x0 + cw - 8.0, y0 + ch - 8.0)
            else:
                # Central circular-like pocket keep-out leaving generous top & bottom print bands
                ko = _rect(x0 + 55.0, y0 + 65.0, x0 + 145.0, y0 + 135.0)
            cells.append(
                CellGeometry(
                    cell_id=cid,
                    row=r,
                    col=c,
                    polygon=_rect(x0, y0, x0 + cw, y0 + ch),
                    pocket_keep_out=ko,
                    label=cid,
                )
            )

    seams: list[SeamPolyline] = []
    neighbors: list[tuple[str, str]] = []
    for r in range(2):
        for c in range(2):
            a, b = labels[r][c], labels[r][c + 1]
            neighbors.append((a, b))
            x = (c + 1) * cw
            seams.append(
                SeamPolyline(
                    seam_id=f"seam-{a}-{b}",
                    cell_a=a,
                    cell_b=b,
                    points=[Point2D(x=x, y=r * ch), Point2D(x=x, y=(r + 1) * ch)],
                )
            )
    for c in range(3):
        a, b = labels[0][c], labels[1][c]
        neighbors.append((a, b))
        seams.append(
            SeamPolyline(
                seam_id=f"seam-{a}-{b}",
                cell_a=a,
                cell_b=b,
                points=[Point2D(x=c * cw, y=ch), Point2D(x=(c + 1) * cw, y=ch)],
            )
        )

    geom = StripGeometry(
        geometry_id="geom-photo-strip99",
        unit="px",
        oriented_outline=_rect(0.0, 0.0, w_px, h_px),
        cells=cells,
        neighbor_pairs=neighbors,
        seam_polylines=seams,
        path_policy="unrestricted_shared_edge",
    )

    rev = SourceRevision(
        revision_id="rev-photo-strip99-v2",
        parent_revision_id="rev-photo-strip99-v1",
        design_id="design-photo-strip99",
        product_id="prod-demo-photo",
        source_permission="authorized_synthetic_demo",
        artifact_digest=compute_canonical_digest({"strip": "strip99"}),
        side="foil_back",
        width=w_px,
        height=h_px,
        unit="px",
        forward_transform=Transform2D.identity(),
        inverse_transform=Transform2D.identity(),
        scale_evidence="uncalibrated_photo_px",
        evidence_level=EvidenceLevel.PHOTO_AUDIT,
        reviewer="reviewer-alice",
        timestamp=datetime(2026, 12, 29, 10, 0, tzinfo=UTC),
        model_provenance="test-fixture",
    )

    # Seed instances in cell B (x in [200, 400], y in [0, 200])
    instances: list[Instance] = [
        Instance(
            instance_id="inst-name-b",
            type=FieldType.NAME,
            raw="DEMOSTAT-500",
            approved_value_ref="DEMOSTAT-500",
            polygon=_rect(220.0, 15.0, 360.0, 40.0),
            layer=LayerType.REGISTERED_ARTWORK,
            permission=PlacementPermission.LOCKED,
            observation_state=ObservationState.VISIBLE,
            review_state=ReviewState.CONFIRMED,
            cell_hint="B",
        ),
        Instance(
            instance_id="inst-str-b",
            type=FieldType.STRENGTH,
            raw="500 mg",
            approved_value_ref="500 mg",
            polygon=_rect(220.0, 150.0, 340.0, 175.0),
            layer=LayerType.REGISTERED_ARTWORK,
            permission=PlacementPermission.LOCKED,
            observation_state=ObservationState.VISIBLE,
            review_state=ReviewState.CONFIRMED,
            cell_hint="B",
        ),
        Instance(
            instance_id="inst-batch-b",
            type=FieldType.BATCH,
            raw=None if batch_unreadable else "B.NO.DM2601",
            approved_value_ref=None if batch_unreadable else "B.NO.DM2601",
            polygon=_rect(220.0, 16.0, 360.0, 42.0),
            layer=LayerType.VARIABLE_CODER,
            permission=PlacementPermission.LOCKED,
            observation_state=(
                ObservationState.UNREADABLE if batch_unreadable else ObservationState.VISIBLE
            ),
            review_state=ReviewState.CONFIRMED,
            cell_hint="B",
            issue="Crease across interior digits" if batch_unreadable else None,
        ),
        Instance(
            instance_id="inst-exp-b",
            type=FieldType.EXPIRY,
            raw="EXP 12/2028",
            approved_value_ref="EXP 12/2028",
            polygon=_rect(220.0, 152.0, 360.0, 178.0),
            layer=LayerType.VARIABLE_CODER,
            permission=PlacementPermission.LOCKED,
            observation_state=ObservationState.VISIBLE,
            review_state=ReviewState.CONFIRMED,
            cell_hint="B",
        ),
    ]

    eng_val = validate_design(ValidateRequest(revision=rev, geometry=geom, instances=instances))
    vis_val = VisionValidationReport(valid=True, scale_calibrated=False)

    return ConfirmedDesignHandoff(
        strip_id="strip99",
        child_revision=rev,
        geometry=geom,
        instances=instances,
        vision_validation=vis_val,
        engine_validation=eng_val,
        foil_corners_digest="0" * 64,
        selected_transform="0deg",
    )


class TestCanonicalRealSolverModes:
    def test_mode_a_fixed_budget_ab_to_ch_zero_added_area(self) -> None:
        sim = build_canonical_synthetic_simulation("AB", granularity="grouped_packets")
        assert sim.snapshot.revision.evidence_level == EvidenceLevel.DESIGN_SIMULATION
        assert not sim.blockers

        res = run_redesign_optimization(
            sim,
            mode="fixed_budget",
            allow_relocation=True,
            protect_floors=True,
        )
        assert res.solver_status == SolverProofStatus.OPTIMAL
        assert res.independent_check_passed is True
        assert res.accepted_under_floors is True
        assert res.optimized_snapshot is not None
        assert res.optimized_kpi is not None
        assert res.baseline_kpi.total_events == 274
        assert res.baseline_kpi.joint_successes == 18
        assert res.optimized_kpi.joint_successes == 50
        assert res.original_area_mm2 == pytest.approx(480.0)
        assert res.optimized_area_mm2 == pytest.approx(480.0)
        assert res.added_area_mm2 == pytest.approx(0.0)
        assert res.template_overflow_violations == []
        # Exact 274-event disjoint partition
        assert (
            len(res.newly_recovered_event_ids)
            + len(res.unchanged_failure_event_ids)
            + len(res.passing_event_ids)
            + len(res.regression_event_ids)
            == 274
        )
        assert res.added_copies_by_field == {f.value: 0 for f in FieldType}
        assert res.relocated_copies_by_field == {f.value: 2 for f in FieldType}

    def test_mode_a_fixed_budget_cg_floor_protected_stays_cg(self) -> None:
        sim = build_canonical_synthetic_simulation("CG", granularity="grouped_packets")
        res = run_redesign_optimization(
            sim,
            mode="fixed_budget",
            allow_relocation=True,
            protect_floors=True,
        )
        assert res.solver_status == SolverProofStatus.OPTIMAL
        assert res.independent_check_passed is True
        assert res.accepted_under_floors is True
        assert res.optimized_kpi is not None
        assert res.baseline_kpi.joint_successes == 48
        assert res.optimized_kpi.joint_successes == 48
        assert res.optimized_kpi.outgoing_successes == 247
        assert res.optimized_kpi.pair_successes == 6
        assert res.added_area_mm2 == pytest.approx(0.0)
        assert res.relocated_copies_by_field == {f.value: 0 for f in FieldType}

    def test_mode_b_additional_budget_cg_fixed_sites_cgj_and_movable_beg(self) -> None:
        sim = build_canonical_synthetic_simulation("CG", granularity="grouped_packets")

        res_cgj = run_redesign_optimization(
            sim,
            mode="additional_budget",
            extra_copies=1,
            fixed_sites_only=True,
            protect_floors=True,
        )
        assert res_cgj.solver_status == SolverProofStatus.OPTIMAL
        assert res_cgj.independent_check_passed is True
        assert res_cgj.accepted_under_floors is True
        assert res_cgj.optimized_kpi is not None
        assert res_cgj.optimized_kpi.joint_successes == 106
        assert res_cgj.optimized_kpi.outgoing_successes == 258
        assert res_cgj.optimized_kpi.pair_successes == 8
        assert res_cgj.optimized_kpi.singleton_successes == 3
        assert res_cgj.added_area_mm2 == pytest.approx(240.0)
        assert res_cgj.added_copies_by_field == {f.value: 1 for f in FieldType}
        assert res_cgj.relocated_copies_by_field == {f.value: 0 for f in FieldType}
        assert len(res_cgj.newly_recovered_event_ids) == 58
        assert res_cgj.regression_event_ids == []

        res_beg = run_redesign_optimization(
            sim,
            mode="additional_budget",
            extra_copies=1,
            fixed_sites_only=False,
            allow_relocation=True,
            protect_floors=True,
        )
        assert res_beg.solver_status == SolverProofStatus.OPTIMAL
        assert res_beg.independent_check_passed is True
        assert res_beg.accepted_under_floors is True
        assert res_beg.optimized_kpi is not None
        assert res_beg.optimized_kpi.joint_successes == 114
        assert res_beg.optimized_kpi.outgoing_successes == 250
        assert res_beg.optimized_kpi.pair_successes == 7
        assert res_beg.optimized_kpi.singleton_successes == 3
        assert res_beg.added_area_mm2 == pytest.approx(240.0)
        assert res_beg.added_copies_by_field == {f.value: 1 for f in FieldType}
        assert res_beg.relocated_copies_by_field == {f.value: 1 for f in FieldType}

    def test_mode_c_min_budget_target_verified_polygons_and_infeasible_reporting(self) -> None:
        sim = build_canonical_synthetic_simulation("CG", granularity="grouped_packets")

        res_ok = run_redesign_optimization(
            sim,
            mode="min_budget_target",
            extra_copies=2,
            target_joint_fraction=0.35,
            allow_relocation=True,
            protect_floors=True,
        )
        assert res_ok.solver_status == SolverProofStatus.OPTIMAL
        assert res_ok.independent_check_passed is True
        assert res_ok.scarcity_bound is not None
        assert res_ok.frontier
        assert res_ok.optimized_snapshot is not None
        assert res_ok.optimized_kpi is not None
        assert res_ok.optimized_kpi.joint_rate >= 0.35
        for fp in res_ok.frontier:
            assert fp.independent_check_passed is True
            assert fp.selected_instances, "Frontier point must contain real verified polygons"
            assert all(len(inst.polygon.points) >= 3 for inst in fp.selected_instances)

        # Infeasible target: 95% joint is impossible with +1 copy (count ceiling < 95%)
        res_inf = run_redesign_optimization(
            sim,
            mode="min_budget_target",
            extra_copies=1,
            target_joint_fraction=0.95,
            allow_relocation=True,
            protect_floors=True,
        )
        assert res_inf.solver_status == SolverProofStatus.INFEASIBLE
        assert res_inf.frontier == []
        assert res_inf.optimized_snapshot is None
        assert res_inf.scarcity_bound is not None
        assert res_inf.failure_reason is not None and "95.0%" in res_inf.failure_reason


class TestIndependentSingleFieldPlacement:
    def test_independent_fields_mode_b_and_mode_c_verified(self) -> None:
        sim = build_canonical_synthetic_simulation("CG", granularity="independent_fields")
        assert not sim.blockers
        assert sim.anchor_count_by_field == {f.value: 10 for f in FieldType}

        res_fixed = run_redesign_optimization(
            sim,
            mode="additional_budget",
            extra_copies=1,
            fixed_sites_only=True,
            protect_floors=True,
        )
        assert res_fixed.solver_status == SolverProofStatus.OPTIMAL
        assert res_fixed.independent_check_passed is True
        assert res_fixed.optimized_kpi is not None
        assert res_fixed.optimized_kpi.joint_successes == 106
        assert res_fixed.added_area_mm2 == pytest.approx(240.0)

        res_move = run_redesign_optimization(
            sim,
            mode="additional_budget",
            extra_copies=1,
            allow_relocation=True,
            protect_floors=True,
        )
        assert res_move.solver_status == SolverProofStatus.OPTIMAL
        assert res_move.independent_check_passed is True
        assert res_move.optimized_kpi is not None
        assert res_move.optimized_kpi.joint_successes == 114

        res_target = run_redesign_optimization(
            sim,
            mode="min_budget_target",
            extra_copies=1,
            target_joint_fraction=0.35,
            fixed_sites_only=True,
            protect_floors=True,
        )
        assert res_target.solver_status == SolverProofStatus.OPTIMAL
        assert res_target.independent_check_passed is True
        assert res_target.frontier
        assert res_target.frontier[0].selected_instances


class TestPhotoAuditToDesignSimulationBridge:
    def test_unaccepted_assumptions_rejected_and_photo_audit_stays_immutable(self) -> None:
        handoff = _make_photo_audit_handoff(batch_unreadable=True)
        before_digest = compute_canonical_digest(handoff)

        unaccepted = HypotheticalRedesignAssumptions(
            source_strip_id=handoff.strip_id,
            source_photo_revision_id=handoff.child_revision.revision_id,
            source_photo_revision_digest=handoff.child_revision.revision_digest,
            assumptions_accepted_by_reviewer=False,
            strip_width_mm=90.0,
            strip_height_mm=60.0,
        )
        with pytest.raises(ValueError, match="accepted"):
            build_design_simulation_snapshot(handoff, unaccepted)

        # Provenance mismatch also fails closed
        wrong_prov = unaccepted.model_copy(
            update={
                "assumptions_accepted_by_reviewer": True,
                "source_photo_revision_digest": "deadbeef",
            }
        )
        with pytest.raises(ValueError, match="digest"):
            build_design_simulation_snapshot(handoff, wrong_prov)

        assert compute_canonical_digest(handoff) == before_digest

    def test_confirmed_photo_handoff_to_simulation_with_labeled_synthetic_placeholder(self) -> None:
        handoff = _make_photo_audit_handoff(batch_unreadable=True)
        before_digest = compute_canonical_digest(handoff)

        # Without synthetic placeholder for unreadable BATCH -> explicit blocker, refuses optimization
        assump_no_ph = HypotheticalRedesignAssumptions(
            source_strip_id=handoff.strip_id,
            source_photo_revision_id=handoff.child_revision.revision_id,
            source_photo_revision_digest=handoff.child_revision.revision_digest,
            assumptions_accepted_by_reviewer=True,
            reviewer="reviewer-alice",
            strip_width_mm=90.0,
            strip_height_mm=60.0,
            pocket_margin_mm=0.5,
            printable_margin_mm=1.0,
            placement_granularity="independent_fields",
            allow_relocation_of_existing=False,
            field_templates=[
                FieldTemplateAssumptions(
                    field=FieldType.NAME,
                    width_mm=18.0,
                    height_mm=4.0,
                    layer=LayerType.REGISTERED_ARTWORK,
                ),
                FieldTemplateAssumptions(
                    field=FieldType.STRENGTH,
                    width_mm=16.0,
                    height_mm=4.0,
                    layer=LayerType.REGISTERED_ARTWORK,
                ),
                FieldTemplateAssumptions(
                    field=FieldType.BATCH,
                    width_mm=18.0,
                    height_mm=4.0,
                    layer=LayerType.VARIABLE_CODER,
                ),
                FieldTemplateAssumptions(
                    field=FieldType.EXPIRY,
                    width_mm=18.0,
                    height_mm=4.0,
                    layer=LayerType.VARIABLE_CODER,
                ),
            ],
        )
        sim_blocked = build_design_simulation_snapshot(handoff, assump_no_ph)
        assert sim_blocked.blockers
        assert any("BATCH" in b for b in sim_blocked.blockers)
        with pytest.raises(ValueError, match="blocker"):
            run_redesign_optimization(sim_blocked, mode="additional_budget", extra_copies=1)

        # With explicit opted-in synthetic placeholder -> clean DESIGN_SIMULATION & real CP-SAT run
        assump_with_ph = assump_no_ph.model_copy(
            update={"synthetic_placeholders": {"BATCH": "B.NO.DM2601"}}
        )
        sim_ok = build_design_simulation_snapshot(handoff, assump_with_ph)
        assert not sim_ok.blockers
        assert sim_ok.snapshot.revision.evidence_level == EvidenceLevel.DESIGN_SIMULATION
        assert sim_ok.snapshot.geometry.unit == "mm"
        assert (
            sim_ok.snapshot.revision.scale_evidence
            == "hypothetical_design_simulation_assumed_dimensions"
        )
        batch_insts = [i for i in sim_ok.snapshot.instances if i.type == FieldType.BATCH]
        assert batch_insts
        assert all((i.raw or "").startswith("[SYNTHETIC_PLACEHOLDER]") for i in batch_insts)
        assert "BATCH" in sim_ok.assumptions_summary["synthetic_placeholders_used"]
        assert sim_ok.assumptions_summary["measured_vs_assumed"]["strip_width_mm"] == "assumed"
        assert (
            sim_ok.assumptions_summary["measured_vs_assumed"]["cell_partition_topology"]
            == "measured"
        )

        # Original PHOTO_AUDIT handoff MUST remain 100% immutable & untouched!
        assert compute_canonical_digest(handoff) == before_digest
        orig_batch = next(i for i in handoff.instances if i.type == FieldType.BATCH)
        assert orig_batch.raw is None
        assert orig_batch.observation_state == ObservationState.UNREADABLE

        # Run real CP-SAT Mode B (+1 extra copy per field) on the simulated photo strip!
        opt = run_redesign_optimization(
            sim_ok,
            mode="additional_budget",
            extra_copies=1,
            fixed_sites_only=True,
            protect_floors=True,
        )
        assert opt.solver_status == SolverProofStatus.OPTIMAL
        assert opt.independent_check_passed is True
        assert opt.optimized_kpi is not None
        assert opt.baseline_kpi.joint_successes == 0
        assert opt.optimized_kpi.joint_successes > 0


class TestFragmentComparisonAndOverflowDetection:
    def test_compare_fragment_before_after_on_evt_deij_recovery(self) -> None:
        sim = build_canonical_synthetic_simulation("CG", granularity="grouped_packets")
        res_cgj = run_redesign_optimization(
            sim,
            mode="additional_budget",
            extra_copies=1,
            fixed_sites_only=True,
            protect_floors=True,
        )
        assert res_cgj.optimized_snapshot is not None
        assert "evt-DEIJ" in res_cgj.newly_recovered_event_ids

        cmp_res = compare_fragment_before_after(
            sim.snapshot,
            res_cgj.optimized_snapshot,
            sim.plan,
            outgoing_cells=["D", "E", "I", "J"],
        )
        assert cmp_res.event_id == "evt-DEIJ"
        assert cmp_res.baseline_event.outgoing_passes is False
        assert cmp_res.baseline_event.joint_passes is False
        assert cmp_res.optimized_event.outgoing_passes is True
        assert cmp_res.optimized_event.joint_passes is True
        assert cmp_res.recovered_outgoing is True
        assert cmp_res.recovered_joint is True
        assert cmp_res.regressed_joint is False
        assert all(
            st == FieldOutcomeState.MISSING for st in cmp_res.baseline_outgoing_fields.values()
        )
        assert all(
            st == FieldOutcomeState.PRESERVED for st in cmp_res.optimized_outgoing_fields.values()
        )
        assert cmp_res.optimized_stock_fields
        assert all(
            all(st == FieldOutcomeState.PRESERVED for st in stock_map.values())
            for stock_map in cmp_res.optimized_stock_fields
        )

    def test_template_fit_warning_never_silently_shrinks_and_overflow_check_flags_oversized(
        self,
    ) -> None:
        handoff = _make_photo_audit_handoff(batch_unreadable=False, large_keep_out_in_cell_a=True)
        assump = HypotheticalRedesignAssumptions(
            source_strip_id=handoff.strip_id,
            source_photo_revision_id=handoff.child_revision.revision_id,
            source_photo_revision_digest=handoff.child_revision.revision_digest,
            assumptions_accepted_by_reviewer=True,
            reviewer="reviewer-alice",
            strip_width_mm=90.0,
            strip_height_mm=60.0,
            pocket_margin_mm=0.5,
            printable_margin_mm=1.0,
            placement_granularity="independent_fields",
            allow_printing_over_cavities=False,
            allow_relocation_of_existing=False,
            field_templates=[
                FieldTemplateAssumptions(
                    field=FieldType.NAME,
                    width_mm=18.0,
                    height_mm=4.0,
                    layer=LayerType.REGISTERED_ARTWORK,
                ),
                FieldTemplateAssumptions(
                    field=FieldType.STRENGTH,
                    width_mm=16.0,
                    height_mm=4.0,
                    layer=LayerType.REGISTERED_ARTWORK,
                ),
                FieldTemplateAssumptions(
                    field=FieldType.BATCH,
                    width_mm=18.0,
                    height_mm=4.0,
                    layer=LayerType.VARIABLE_CODER,
                ),
                FieldTemplateAssumptions(
                    field=FieldType.EXPIRY,
                    width_mm=18.0,
                    height_mm=4.0,
                    layer=LayerType.VARIABLE_CODER,
                ),
            ],
        )
        sim = build_design_simulation_snapshot(handoff, assump)
        # Cell A's pocket_keep_out leaves < 2 mm margin -> ZERO anchors created in cell A when strict!
        assert any("Cell A" in w for w in sim.fit_warnings)
        assert sim.snapshot.process_profile is not None
        assert not any(a.cell_id == "A" for a in sim.snapshot.process_profile.anchors)
        # Templates were NEVER shrunk below declared dimensions
        for tpl in sim.snapshot.process_profile.text_templates:
            assert tpl.height == pytest.approx(4.0)

        # With allow_printing_over_cavities=True (lidding-foil default), Cell A CAN host print anchors
        # while cell.pocket_keep_out stays intact for cutting-seam cavity-cut protection!
        sim_over = build_design_simulation_snapshot(
            handoff, assump.model_copy(update={"allow_printing_over_cavities": True})
        )
        assert sim_over.snapshot.process_profile is not None
        assert any(a.cell_id == "A" for a in sim_over.snapshot.process_profile.anchors)
        cell_a_geom = next(c for c in sim_over.snapshot.geometry.cells if c.cell_id == "A")
        assert cell_a_geom.pocket_keep_out is not None

        # Direct overflow detection catches any instance larger than its template bounds
        sim_cg = build_canonical_synthetic_simulation("CG", granularity="independent_fields")
        assert sim_cg.snapshot.process_profile is not None
        oversized = sim_cg.snapshot.instances[0].model_copy(
            update={"polygon": _rect(0.0, 0.0, 25.0, 10.0)}  # exceeds 16.0 x 3.6 mm template!
        )
        violations = check_template_overflow(
            [oversized, *sim_cg.snapshot.instances[1:]],
            sim_cg.snapshot.process_profile,
            geometry_unit="mm",
        )
        assert len(violations) == 1
        assert violations[0].instance_id == oversized.instance_id
        assert violations[0].instance_width_mm == pytest.approx(25.0)
        assert violations[0].template_width_mm == pytest.approx(16.0)

    def test_preexisting_overlapping_locked_registered_artwork_optimizes_cleanly_while_candidate_overlap_rejected(
        self,
    ) -> None:
        """Finding #4 regression: unchanged baseline LOCKED-vs-LOCKED overlaps pass, candidate/new overlaps fail."""
        base_handoff = _make_photo_audit_handoff(batch_unreadable=False)
        # Overlap NAME and STRENGTH axis-aligned boxes on registered_artwork in cell B
        # (mirroring real strip01/strip02/strip03 L-shaped box_2d overlaps)
        overlapping_instances: list[Instance] = []
        for inst in base_handoff.instances:
            if inst.instance_id == "inst-str-b":
                overlapping_instances.append(
                    inst.model_copy(update={"polygon": _rect(240.0, 25.0, 360.0, 55.0)})
                )
            else:
                overlapping_instances.append(inst)

        eng_val = validate_design(
            ValidateRequest(
                revision=base_handoff.child_revision,
                geometry=base_handoff.geometry,
                instances=overlapping_instances,
            )
        )
        handoff = base_handoff.model_copy(
            update={"instances": overlapping_instances, "engine_validation": eng_val}
        )

        assump = HypotheticalRedesignAssumptions(
            source_strip_id=handoff.strip_id,
            source_photo_revision_id=handoff.child_revision.revision_id,
            source_photo_revision_digest=handoff.child_revision.revision_digest,
            assumptions_accepted_by_reviewer=True,
            reviewer="reviewer-alice",
            strip_width_mm=90.0,
            strip_height_mm=60.0,
            pocket_margin_mm=0.5,
            printable_margin_mm=1.0,
            placement_granularity="independent_fields",
            allow_relocation_of_existing=False,
            field_templates=[
                FieldTemplateAssumptions(
                    field=FieldType.NAME,
                    width_mm=18.0,
                    height_mm=4.0,
                    layer=LayerType.REGISTERED_ARTWORK,
                ),
                FieldTemplateAssumptions(
                    field=FieldType.STRENGTH,
                    width_mm=16.0,
                    height_mm=4.0,
                    layer=LayerType.REGISTERED_ARTWORK,
                ),
                FieldTemplateAssumptions(
                    field=FieldType.BATCH,
                    width_mm=18.0,
                    height_mm=4.0,
                    layer=LayerType.VARIABLE_CODER,
                ),
                FieldTemplateAssumptions(
                    field=FieldType.EXPIRY,
                    width_mm=18.0,
                    height_mm=4.0,
                    layer=LayerType.VARIABLE_CODER,
                ),
            ],
        )

        sim = build_design_simulation_snapshot(handoff, assump)
        assert not sim.blockers

        res = run_redesign_optimization(
            sim,
            mode="additional_budget",
            extra_copies=1,
            fixed_sites_only=True,
            protect_floors=True,
        )
        assert res.solver_status == SolverProofStatus.OPTIMAL
        assert res.independent_check_passed is True
        assert res.optimized_snapshot is not None
        assert res.optimized_kpi is not None
        assert res.optimized_kpi.joint_successes > 0
        assert res.optimized_snapshot.process_profile is not None

        # Candidate (MOVABLE) overlapping a LOCKED baseline instance MUST STILL be rejected!
        locked_name = next(
            i
            for i in sim.snapshot.instances
            if i.type == FieldType.NAME and i.permission == PlacementPermission.LOCKED
        )
        bad_cand = Instance(
            instance_id="cand-bad-overlap-name",
            type=FieldType.NAME,
            raw=locked_name.raw,
            approved_value_ref=locked_name.approved_value_ref,
            polygon=locked_name.polygon,
            layer=LayerType.REGISTERED_ARTWORK,
            permission=PlacementPermission.MOVABLE,
            observation_state=ObservationState.VISIBLE,
            review_state=ReviewState.CONFIRMED,
            cell_hint="B",
        )
        relaxed_prof = res.optimized_snapshot.process_profile.model_copy(update={"anchors": []})
        with pytest.raises(VerificationDiscrepancyError, match="overlap"):
            verify_candidate_independently(
                geometry=sim.snapshot.geometry,
                selected_instances=[*sim.snapshot.instances, bad_cand],
                process_profile=relaxed_prof,
                plan=sim.plan,
                baseline_instances=sim.snapshot.instances,
            )

        # A NEW LOCKED-vs-LOCKED overlap NOT present in baseline_instances MUST STILL be rejected!
        new_locked_overlap = bad_cand.model_copy(
            update={
                "instance_id": "new-locked-overlap-name",
                "permission": PlacementPermission.LOCKED,
            }
        )
        with pytest.raises(VerificationDiscrepancyError, match="overlap"):
            verify_candidate_independently(
                geometry=sim.snapshot.geometry,
                selected_instances=[*sim.snapshot.instances, new_locked_overlap],
                process_profile=relaxed_prof,
                plan=sim.plan,
                baseline_instances=sim.snapshot.instances,
            )

    def test_cached_real_strip03_end_to_end_simulation_when_present(self) -> None:
        """Verify real cached Stage 4 strip03 (with overlapping registered_artwork box_2d) optimizes cleanly."""
        ext_path = (
            Path(__file__).resolve().parents[2]
            / "tmp"
            / "real_results_stage4"
            / "live_runs"
            / "strip03"
            / "extraction.json"
        )
        if not ext_path.exists():
            pytest.skip("Local cached Stage 4 strip03 extraction not present")

        ext = ExtractResponse.model_validate(json.loads(ext_path.read_text(encoding="utf-8")))
        w_px, h_px = ext.revision.width, ext.revision.height
        # Build a clean 3x5 px partition over the foil frame (matching strip03 15-pocket layout)
        rows, cols = 3, 5
        cw, ch = w_px / cols, h_px / rows
        cells: list[CellGeometry] = []
        ids: list[list[str]] = []
        for r in range(rows):
            row_ids: list[str] = []
            for c in range(cols):
                cid = f"C{r * cols + c + 1:02d}"
                row_ids.append(cid)
                x0, y0 = c * cw, r * ch
                cells.append(
                    CellGeometry(
                        cell_id=cid,
                        row=r,
                        col=c,
                        polygon=_rect(x0, y0, x0 + cw, y0 + ch),
                        pocket_keep_out=_rect(
                            x0 + 0.30 * cw, y0 + 0.35 * ch, x0 + 0.70 * cw, y0 + 0.65 * ch
                        ),
                        label=cid,
                    )
                )
            ids.append(row_ids)

        neighbors: list[tuple[str, str]] = []
        seams: list[SeamPolyline] = []
        for r in range(rows):
            for c in range(cols - 1):
                a, b = ids[r][c], ids[r][c + 1]
                neighbors.append((a, b))
                x = (c + 1) * cw
                seams.append(
                    SeamPolyline(
                        seam_id=f"seam-{a}-{b}",
                        cell_a=a,
                        cell_b=b,
                        points=[Point2D(x=x, y=r * ch), Point2D(x=x, y=(r + 1) * ch)],
                    )
                )
        for r in range(rows - 1):
            for c in range(cols):
                a, b = ids[r][c], ids[r + 1][c]
                neighbors.append((a, b))
                y = (r + 1) * ch
                seams.append(
                    SeamPolyline(
                        seam_id=f"seam-{a}-{b}",
                        cell_a=a,
                        cell_b=b,
                        points=[Point2D(x=c * cw, y=y), Point2D(x=(c + 1) * cw, y=y)],
                    )
                )

        geom = StripGeometry(
            geometry_id="geom-cached-strip03-test",
            unit="px",
            oriented_outline=_rect(0.0, 0.0, w_px, h_px),
            cells=cells,
            neighbor_pairs=neighbors,
            seam_polylines=seams,
            path_policy="unrestricted_shared_edge",
        )

        # Harmonize confirmed master text per field (matching human confirmation of aliases on strip03)
        confirmed_insts: list[Instance] = []
        master_by_field: dict[FieldType, str] = {}
        for inst in ext.instances:
            if inst.observation_state == ObservationState.VISIBLE and inst.raw:
                master_by_field.setdefault(inst.type, inst.raw)
                confirmed_insts.append(
                    inst.model_copy(
                        update={
                            "approved_value_ref": master_by_field[inst.type],
                            "review_state": ReviewState.CONFIRMED,
                        }
                    )
                )

        eng_val = validate_design(
            ValidateRequest(revision=ext.revision, geometry=geom, instances=confirmed_insts)
        )
        handoff = ConfirmedDesignHandoff(
            strip_id="strip03",
            child_revision=ext.revision,
            geometry=geom,
            instances=confirmed_insts,
            vision_validation=VisionValidationReport(valid=True, scale_calibrated=False),
            engine_validation=eng_val,
            foil_corners_digest="0" * 64,
            selected_transform="0deg",
        )

        assump = HypotheticalRedesignAssumptions(
            source_strip_id="strip03",
            source_photo_revision_id=ext.revision.revision_id,
            source_photo_revision_digest=ext.revision.revision_digest,
            assumptions_accepted_by_reviewer=True,
            reviewer="reviewer-test",
            strip_width_mm=120.0,
            strip_height_mm=72.0,
            pocket_margin_mm=0.5,
            printable_margin_mm=1.0,
            placement_granularity="independent_fields",
            allow_relocation_of_existing=False,
            field_templates=[
                FieldTemplateAssumptions(
                    field=FieldType.NAME,
                    width_mm=14.0,
                    height_mm=3.5,
                    layer=LayerType.REGISTERED_ARTWORK,
                ),
                FieldTemplateAssumptions(
                    field=FieldType.STRENGTH,
                    width_mm=12.0,
                    height_mm=3.5,
                    layer=LayerType.REGISTERED_ARTWORK,
                ),
                FieldTemplateAssumptions(
                    field=FieldType.BATCH,
                    width_mm=14.0,
                    height_mm=3.5,
                    layer=LayerType.VARIABLE_CODER,
                ),
                FieldTemplateAssumptions(
                    field=FieldType.EXPIRY,
                    width_mm=14.0,
                    height_mm=3.5,
                    layer=LayerType.VARIABLE_CODER,
                ),
            ],
        )
        sim = build_design_simulation_snapshot(handoff, assump)
        assert not sim.blockers

        # Use SAMPLED execution mode on the 15-cell strip so the test runs fast while invoking real CP-SAT + verifier
        from shared.schemas import ExecutionMode, WorkloadLimits

        fast_sim = sim.model_copy(
            update={
                "plan": sim.plan.model_copy(
                    update={
                        "execution_mode": ExecutionMode.SAMPLED,
                        "sampling_size": 30,
                        "sampling_seed": 42,
                        "limits": WorkloadLimits(max_cells_exhaustive=5, solver_time_limit_s=10.0),
                    }
                )
            }
        )
        res = run_redesign_optimization(
            fast_sim,
            mode="additional_budget",
            extra_copies=1,
            fixed_sites_only=True,
            protect_floors=True,
        )
        assert res.solver_status in (SolverProofStatus.OPTIMAL, SolverProofStatus.FEASIBLE)
        assert res.independent_check_passed is True


class TestStage5BProvisionalAutoRedesignAndSmartReview:
    def test_movable_existing_instance_gets_original_site_anchor_and_relocates_cleanly(
        self,
    ) -> None:
        """Stage 5B Req 1: editable VISIBLE instances stay MOVABLE via original-site anchors."""
        handoff = _make_photo_audit_handoff(batch_unreadable=False)
        # Seed 2 copies per field (cells A & B) at custom off-center positions that do NOT lie
        # inside the auto-generated default band anchors (2 copies -> non-zero joint scarcity bound!)
        custom_instances = [
            handoff.instances[0].model_copy(update={"polygon": _rect(235.0, 75.0, 345.0, 100.0)}),
            handoff.instances[1].model_copy(update={"polygon": _rect(235.0, 110.0, 335.0, 132.0)}),
            handoff.instances[2].model_copy(update={"polygon": _rect(235.0, 75.0, 345.0, 100.0)}),
            handoff.instances[3].model_copy(update={"polygon": _rect(235.0, 110.0, 345.0, 135.0)}),
            handoff.instances[0].model_copy(
                update={
                    "instance_id": "inst-name-a",
                    "cell_hint": "A",
                    "polygon": _rect(35.0, 75.0, 145.0, 100.0),
                }
            ),
            handoff.instances[1].model_copy(
                update={
                    "instance_id": "inst-str-a",
                    "cell_hint": "A",
                    "polygon": _rect(35.0, 110.0, 135.0, 132.0),
                }
            ),
            handoff.instances[2].model_copy(
                update={
                    "instance_id": "inst-batch-a",
                    "cell_hint": "A",
                    "polygon": _rect(35.0, 75.0, 145.0, 100.0),
                }
            ),
            handoff.instances[3].model_copy(
                update={
                    "instance_id": "inst-exp-a",
                    "cell_hint": "A",
                    "polygon": _rect(35.0, 110.0, 145.0, 135.0),
                }
            ),
        ]
        eng_val = validate_design(
            ValidateRequest(
                revision=handoff.child_revision,
                geometry=handoff.geometry,
                instances=custom_instances,
            )
        )
        handoff_custom = handoff.model_copy(
            update={"instances": custom_instances, "engine_validation": eng_val}
        )

        assump = HypotheticalRedesignAssumptions(
            source_strip_id=handoff_custom.strip_id,
            source_photo_revision_id=handoff_custom.child_revision.revision_id,
            source_photo_revision_digest=handoff_custom.child_revision.revision_digest,
            assumptions_accepted_by_reviewer=True,
            reviewer="reviewer-alice",
            strip_width_mm=90.0,
            strip_height_mm=60.0,
            printable_margin_mm=1.0,
            allow_printing_over_cavities=True,
            allow_relocation_of_existing=True,
            placement_granularity="independent_fields",
            field_templates=[
                FieldTemplateAssumptions(
                    field=FieldType.NAME,
                    width_mm=16.0,
                    height_mm=4.0,
                    layer=LayerType.REGISTERED_ARTWORK,
                ),
                FieldTemplateAssumptions(
                    field=FieldType.STRENGTH,
                    width_mm=14.0,
                    height_mm=4.0,
                    layer=LayerType.REGISTERED_ARTWORK,
                ),
                FieldTemplateAssumptions(
                    field=FieldType.BATCH,
                    width_mm=16.0,
                    height_mm=4.0,
                    layer=LayerType.VARIABLE_CODER,
                ),
                FieldTemplateAssumptions(
                    field=FieldType.EXPIRY,
                    width_mm=16.0,
                    height_mm=4.0,
                    layer=LayerType.VARIABLE_CODER,
                ),
            ],
        )

        sim = build_design_simulation_snapshot(handoff_custom, assump)
        assert not sim.blockers
        # All 8 editable VISIBLE instances must be MOVABLE (NOT forced LOCKED!)
        assert all(i.permission == PlacementPermission.MOVABLE for i in sim.snapshot.instances)

        res_keep = run_redesign_optimization(
            sim,
            mode="fixed_budget",
            allow_relocation=False,
            protect_floors=True,
        )
        assert res_keep.solver_status == SolverProofStatus.OPTIMAL
        assert res_keep.independent_check_passed is True

        res_move = run_redesign_optimization(
            sim,
            mode="fixed_budget",
            allow_relocation=True,
            protect_floors=True,
        )
        assert res_move.solver_status == SolverProofStatus.OPTIMAL
        assert res_move.independent_check_passed is True
        assert res_move.added_area_mm2 == pytest.approx(0.0)
        assert res_move.optimized_kpi is not None
        assert res_move.optimized_kpi.joint_successes > res_move.baseline_kpi.joint_successes

    def test_select_auto_audit_plan_routes_by_cell_count_and_grid_shape(self) -> None:
        from shared.schemas import ExecutionMode
        from shared.schemas.fixtures.builder import build_grid_geometry

        g_5 = build_grid_geometry(1, 5, 18.0, 20.0)
        p_5 = select_auto_audit_plan(g_5)
        assert p_5.execution_mode == ExecutionMode.EXHAUSTIVE

        g_10 = build_grid_geometry(2, 5, 20.0, 20.0)
        p_10 = select_auto_audit_plan(g_10)
        assert p_10.execution_mode == ExecutionMode.EXHAUSTIVE

        g_15_grid = build_grid_geometry(3, 5, 18.0, 18.0)
        p_15_grid = select_auto_audit_plan(g_15_grid)
        assert p_15_grid.execution_mode == ExecutionMode.RECTANGULAR

        g_15_voronoi = g_15_grid.model_copy(update={"grid_shape": None})
        p_15_vor = select_auto_audit_plan(g_15_voronoi, sampling_seed=99, sampling_size=50)
        assert p_15_vor.execution_mode == ExecutionMode.SAMPLED
        assert p_15_vor.sampling_seed == 99
        assert p_15_vor.sampling_size == 50

    def test_build_smart_review_summary_groups_all_review_dimensions(self) -> None:
        from backend.vision.ocr_evidence import OcrPartialEvidence

        handoff = _make_photo_audit_handoff(batch_unreadable=True)
        # Add trademark variant, multilingual alias, and truncated stub
        extra_insts = [
            *handoff.instances,
            Instance(
                instance_id="inst-name-tm",
                type=FieldType.NAME,
                raw="DEMOSTAT-500®",
                polygon=_rect(20.0, 20.0, 120.0, 40.0),
                layer=LayerType.REGISTERED_ARTWORK,
                observation_state=ObservationState.VISIBLE,
                review_state=ReviewState.UNREVIEWED,
            ),
            Instance(
                instance_id="inst-name-hi",
                type=FieldType.NAME,
                raw="डेमोस्टैट-५००",
                polygon=_rect(20.0, 60.0, 120.0, 80.0),
                layer=LayerType.REGISTERED_ARTWORK,
                observation_state=ObservationState.VISIBLE,
                review_state=ReviewState.UNREVIEWED,
            ),
            Instance(
                instance_id="inst-name-stub",
                type=FieldType.NAME,
                raw="-500",
                polygon=_rect(20.0, 170.0, 60.0, 195.0),
                layer=LayerType.REGISTERED_ARTWORK,
                observation_state=ObservationState.PARTIAL,
                review_state=ReviewState.UNREVIEWED,
                issue="Cut off at bottom edge",
            ),
        ]
        ext = ExtractResponse(
            revision=handoff.child_revision,
            instances=extra_insts,
            model_used="gemini-helium",
            manual_review_required=True,
        )
        ocr_ev = [
            OcrPartialEvidence(
                instance_id="inst-batch-b",
                field_type="BATCH",
                raw=None,
                original_raw=None,
                visible_prefix="5S",
                visible_suffix="2437",
                display_candidate="B.NO.5S?2437",
                display_is_placeholder=True,
                uncertainty_status="unreadable",
                uncertainty_reason="Crease across interior digits",
                requires_human_confirmation=True,
            )
        ]
        pockets = [
            {
                "pocket_id": "P01",
                "confidence": 0.92,
                "ambiguous": False,
                "size_discrepancy_flagged": False,
            },
            {
                "pocket_id": "P02",
                "confidence": 0.42,
                "ambiguous": True,
                "size_discrepancy_flagged": True,
            },
        ]
        foil_quad = {
            "found": True,
            "touches_image_border": True,
            "border_contact_edges": ["left"],
            "cropped_review_required": True,
        }
        ruler_res = {
            "status": "calibrated_single_axis",
            "strip_width_mm": 90.0,
            "strip_height_mm": 60.0,
            "uncertainty_mm": 1.2,
            "requires_human_confirmation": True,
        }
        orient_rank = {
            "ambiguous": True,
            "requires_user_choice": True,
            "top_transform": "0deg",
        }

        summary = build_smart_review_summary(
            ext,
            pockets,
            foil_quad,
            ocr_evidence=ocr_ev,
            ruler_result=ruler_res,
            orientation_ranking=orient_rank,
        )
        assert isinstance(summary, SmartReviewSummary)
        cats = {g.category: g for g in summary.groups}
        assert "consistent_fields" in cats
        assert "ambiguous_characters" in cats
        assert "truncated_fragments" in cats
        assert "possible_aliases" in cats
        assert "geometry_uncertainties" in cats
        assert "ruler_uncertainties" in cats
        assert isinstance(cats["ambiguous_characters"], SmartReviewGroup)
        assert cats["ambiguous_characters"].requires_action is True
        assert any(
            it.get("display_candidate") == "B.NO.5S?2437"
            for it in cats["ambiguous_characters"].items
        )
        assert cats["possible_aliases"].requires_action is True
        assert cats["truncated_fragments"].item_count >= 1
        assert "BATCH" in summary.unresolved_fields
        assert summary.required_actions_count >= 3

    def test_provisional_real_photo_redesign_5pocket_irregular_and_15pocket_voronoi(
        self,
    ) -> None:
        """Stage 5B Req 2 & 5: provisional redesign on 5-pocket irregular 2-1-2 AND 15-pocket strip."""
        from backend.vision.pocket_geometry import build_clipped_voronoi_partition

        # --- Case 1: 5-pocket irregular quincunx (2-1-2, like Azimax) with unreadable BATCH ---
        outline_5 = _rect(0.0, 0.0, 500.0, 900.0)
        centers_5 = [
            (130.0, 180.0),
            (370.0, 180.0),
            (250.0, 450.0),
            (130.0, 720.0),
            (370.0, 720.0),
        ]
        cells_5, seams_5 = build_clipped_voronoi_partition(centers_5, outline_5)
        assert len(cells_5) == 5

        rev_5 = SourceRevision(
            revision_id="rev-5p-photo",
            parent_revision_id=None,
            design_id="design-5p",
            product_id="prod-5p",
            source_permission="authorized_synthetic_demo",
            artifact_digest=compute_canonical_digest({"strip": "5p-quincunx"}),
            side="foil_back",
            width=500.0,
            height=900.0,
            unit="px",
            forward_transform=Transform2D.identity(),
            inverse_transform=Transform2D.identity(),
            scale_evidence="uncalibrated_photo_px",
            evidence_level=EvidenceLevel.PHOTO_AUDIT,
            reviewer="auto_extract",
            timestamp=datetime(2026, 12, 29, 12, 0, tzinfo=UTC),
            model_provenance="test-5p",
        )
        ext_5 = ExtractResponse(
            revision=rev_5,
            instances=[
                Instance(
                    instance_id="p5-name-1",
                    type=FieldType.NAME,
                    raw="QUINCUX™-500",
                    polygon=_rect(160.0, 400.0, 340.0, 440.0),
                    layer=LayerType.REGISTERED_ARTWORK,
                    observation_state=ObservationState.VISIBLE,
                    review_state=ReviewState.UNREVIEWED,
                ),
                Instance(
                    instance_id="p5-name-2",
                    type=FieldType.NAME,
                    raw="QUINCUX-500",
                    polygon=_rect(60.0, 120.0, 200.0, 160.0),
                    layer=LayerType.REGISTERED_ARTWORK,
                    observation_state=ObservationState.VISIBLE,
                    review_state=ReviewState.UNREVIEWED,
                ),
                Instance(
                    instance_id="p5-str-1",
                    type=FieldType.STRENGTH,
                    raw="500 mg",
                    polygon=_rect(160.0, 460.0, 310.0, 495.0),
                    layer=LayerType.REGISTERED_ARTWORK,
                    observation_state=ObservationState.VISIBLE,
                    review_state=ReviewState.UNREVIEWED,
                ),
                Instance(
                    instance_id="p5-batch-1",
                    type=FieldType.BATCH,
                    raw=None,
                    polygon=_rect(160.0, 505.0, 340.0, 540.0),
                    layer=LayerType.VARIABLE_CODER,
                    observation_state=ObservationState.UNREADABLE,
                    review_state=ReviewState.UNREVIEWED,
                    issue="Crease across digits",
                ),
                Instance(
                    instance_id="p5-exp-1",
                    type=FieldType.EXPIRY,
                    raw="EXP 09/2028",
                    polygon=_rect(160.0, 550.0, 340.0, 585.0),
                    layer=LayerType.VARIABLE_CODER,
                    observation_state=ObservationState.VISIBLE,
                    review_state=ReviewState.UNREVIEWED,
                ),
            ],
            model_used="gemini-helium",
            manual_review_required=True,
        )
        ext_5_digest_before = compute_canonical_digest(ext_5)

        sim_5 = build_provisional_real_photo_simulation(
            strip_id="strip-5p-demo",
            ext=ext_5,
            strip_width_mm=42.0,
            strip_height_mm=74.0,
            cells=cells_5,
            seams=seams_5,
            outline=outline_5,
            measurement_source="ruler_direct_parallel",
            selected_transform="0deg",
        )
        assert not sim_5.blockers
        assert len(sim_5.snapshot.geometry.cells) == 5
        assert sim_5.snapshot.revision.evidence_level == EvidenceLevel.DESIGN_SIMULATION
        assert (
            sim_5.assumptions_summary["provisional_status"] == "PROVISIONAL_HYPOTHETICAL_SIMULATION"
        )
        assert sim_5.assumptions_summary["human_confirmed"] is False
        assert (
            sim_5.assumptions_summary["synthetic_placeholders_used"]["BATCH"]
            == "[SYNTHETIC_PLACEHOLDER:BATCH-SIM]"
        )
        # Source PHOTO_AUDIT extract stays 100% untouched
        assert compute_canonical_digest(ext_5) == ext_5_digest_before

        opt_5 = run_provisional_real_photo_redesign(
            sim_5,
            mode="additional_budget",
            extra_copies=1,
            fixed_sites_only=False,
            allow_relocation=True,
        )
        assert opt_5.solver_status == SolverProofStatus.OPTIMAL
        assert opt_5.independent_check_passed is True
        assert opt_5.optimized_kpi is not None
        assert opt_5.optimized_kpi.joint_successes > opt_5.baseline_kpi.joint_successes

        # Verify ProvisionalAutoAnalysisResult wrapper validates cleanly
        auto_bundle = ProvisionalAutoAnalysisResult(
            strip_id="strip-5p-demo",
            measurement_source="ruler_direct_parallel",
            strip_width_mm=42.0,
            strip_height_mm=74.0,
            pocket_count=5,
            selected_transform="0deg",
            smart_review=build_smart_review_summary(ext_5, [], None),
            simulation=sim_5,
            optimization=opt_5,
        )
        assert auto_bundle.human_confirmed is False
        assert auto_bundle.provisional_label == "PROVISIONAL_HYPOTHETICAL_SIMULATION"

        # --- Case 2: 15-pocket irregular Voronoi strip (like Dolo/Diamox) ---
        outline_15 = _rect(0.0, 0.0, 600.0, 950.0)
        centers_15 = [(100.0 + c * 200.0, 95.0 + r * 190.0) for r in range(5) for c in range(3)]
        cells_15, seams_15 = build_clipped_voronoi_partition(centers_15, outline_15)
        assert len(cells_15) == 15

        rev_15 = rev_5.model_copy(
            update={
                "revision_id": "rev-15p-photo",
                "width": 600.0,
                "height": 950.0,
            }
        )
        ext_15 = ExtractResponse(
            revision=rev_15,
            instances=[
                Instance(
                    instance_id="p15-name-1",
                    type=FieldType.NAME,
                    raw="FIFTEEN-500",
                    polygon=_rect(220.0, 400.0, 380.0, 435.0),
                    layer=LayerType.REGISTERED_ARTWORK,
                    observation_state=ObservationState.VISIBLE,
                    review_state=ReviewState.UNREVIEWED,
                ),
                Instance(
                    instance_id="p15-str-1",
                    type=FieldType.STRENGTH,
                    raw="500 mg",
                    polygon=_rect(220.0, 445.0, 360.0, 475.0),
                    layer=LayerType.REGISTERED_ARTWORK,
                    observation_state=ObservationState.VISIBLE,
                    review_state=ReviewState.UNREVIEWED,
                ),
                Instance(
                    instance_id="p15-batch-1",
                    type=FieldType.BATCH,
                    raw="B.NO.F1501",
                    polygon=_rect(220.0, 485.0, 380.0, 515.0),
                    layer=LayerType.VARIABLE_CODER,
                    observation_state=ObservationState.VISIBLE,
                    review_state=ReviewState.UNREVIEWED,
                ),
                Instance(
                    instance_id="p15-exp-1",
                    type=FieldType.EXPIRY,
                    raw="EXP 11/2029",
                    polygon=_rect(220.0, 525.0, 380.0, 555.0),
                    layer=LayerType.VARIABLE_CODER,
                    observation_state=ObservationState.VISIBLE,
                    review_state=ReviewState.UNREVIEWED,
                ),
            ],
            model_used="gemini-helium",
            manual_review_required=True,
        )

        sim_15 = build_provisional_real_photo_simulation(
            strip_id="strip-15p-demo",
            ext=ext_15,
            strip_width_mm=58.0,
            strip_height_mm=93.0,
            cells=cells_15,
            seams=seams_15,
            outline=outline_15,
            measurement_source="ruler_direct_parallel",
            selected_transform="0deg",
            sampling_seed=42,
            sampling_size=40,
        )
        assert not sim_15.blockers
        assert len(sim_15.snapshot.geometry.cells) == 15
        opt_15 = run_provisional_real_photo_redesign(
            sim_15,
            mode="additional_budget",
            extra_copies=1,
            fixed_sites_only=True,
        )
        assert opt_15.solver_status in (SolverProofStatus.OPTIMAL, SolverProofStatus.FEASIBLE)
        assert opt_15.independent_check_passed is True
        assert opt_15.optimized_kpi is not None
        assert opt_15.optimized_kpi.joint_successes > opt_15.baseline_kpi.joint_successes

    def test_anchor_sites_pairwise_disjoint_across_all_layers(self) -> None:
        from shapely.geometry import Polygon as ShapelyPolygon

        sim = build_canonical_synthetic_simulation("CG", granularity="independent_fields")
        assert sim.snapshot.process_profile is not None
        by_cell: dict[str, list[ShapelyPolygon]] = {}
        for anc in sim.snapshot.process_profile.anchors:
            poly = ShapelyPolygon([(p.x, p.y) for p in anc.polygon.points])
            by_cell.setdefault(anc.cell_id, []).append(poly)
        assert by_cell
        for cid, polys in by_cell.items():
            assert len(polys) >= 4
            for i in range(len(polys)):
                for j in range(i + 1, len(polys)):
                    inter_area = polys[i].intersection(polys[j]).area
                    assert inter_area <= 1e-6, f"Cell {cid} anchors {i} and {j} overlap: {inter_area}"

    def test_derive_cell_proportional_templates_uses_4_row_height_budget(self) -> None:
        cell = CellGeometry(cell_id="C01", polygon=_rect(0.0, 0.0, 100.0, 100.0), label="C01")
        tpls = derive_cell_proportional_templates(
            [cell],
            strip_width_mm=20.0,
            strip_height_mm=16.0,
            outline_width=100.0,
            outline_height=100.0,
            printable_margin_mm=1.0,
        )
        expected_h = round(max(1.4, min(3.2, (16.0 - 2.0 - 2.0) / 4.0)), 2)
        expected_coder_h = round(min(2.4, expected_h), 2)
        assert len(tpls) == 4
        for t in tpls:
            if t.layer == LayerType.VARIABLE_CODER:
                assert t.height_mm == pytest.approx(expected_coder_h)
            else:
                assert t.height_mm == pytest.approx(expected_h)

    def test_abundant_registered_artwork_stays_locked_at_observed_positions(self) -> None:
        handoff = _make_photo_audit_handoff(batch_unreadable=False)
        extra_names = [
            handoff.instances[0].model_copy(
                update={
                    "instance_id": "inst-name-a",
                    "cell_hint": "A",
                    "polygon": _rect(20.0, 15.0, 160.0, 40.0),
                }
            ),
            handoff.instances[0].model_copy(
                update={
                    "instance_id": "inst-name-c",
                    "cell_hint": "C",
                    "polygon": _rect(420.0, 15.0, 560.0, 40.0),
                }
            ),
            handoff.instances[0].model_copy(
                update={
                    "instance_id": "inst-name-d",
                    "cell_hint": "D",
                    "polygon": _rect(20.0, 215.0, 160.0, 240.0),
                }
            ),
        ]
        all_insts = [*handoff.instances, *extra_names]
        eng_val = validate_design(
            ValidateRequest(
                revision=handoff.child_revision,
                geometry=handoff.geometry,
                instances=all_insts,
            )
        )
        h_multi = handoff.model_copy(update={"instances": all_insts, "engine_validation": eng_val})
        assump = HypotheticalRedesignAssumptions(
            source_strip_id=h_multi.strip_id,
            source_photo_revision_id=h_multi.child_revision.revision_id,
            source_photo_revision_digest=h_multi.child_revision.revision_digest,
            assumptions_accepted_by_reviewer=True,
            reviewer="reviewer-alice",
            strip_width_mm=90.0,
            strip_height_mm=60.0,
            placement_granularity="independent_fields",
            allow_relocation_of_existing=True,
            field_templates=[
                FieldTemplateAssumptions(
                    field=FieldType.NAME,
                    width_mm=14.0,
                    height_mm=3.0,
                    layer=LayerType.REGISTERED_ARTWORK,
                ),
                FieldTemplateAssumptions(
                    field=FieldType.STRENGTH,
                    width_mm=12.0,
                    height_mm=3.0,
                    layer=LayerType.REGISTERED_ARTWORK,
                ),
                FieldTemplateAssumptions(
                    field=FieldType.BATCH,
                    width_mm=14.0,
                    height_mm=3.0,
                    layer=LayerType.VARIABLE_CODER,
                ),
                FieldTemplateAssumptions(
                    field=FieldType.EXPIRY,
                    width_mm=14.0,
                    height_mm=3.0,
                    layer=LayerType.VARIABLE_CODER,
                ),
            ],
        )
        sim = build_design_simulation_snapshot(h_multi, assump)
        assert sim.snapshot.process_profile is not None
        rb_map = {rb.field: rb.min_copies for rb in sim.snapshot.process_profile.repetition_bounds}
        assert rb_map[FieldType.NAME] == 1
        assert rb_map[FieldType.BATCH] == 1
        assert sim.assumptions_summary["locked_abundant_fields"] == ["NAME"]
        name_insts = [i for i in sim.snapshot.instances if i.type == FieldType.NAME]
        assert len(name_insts) == 4
        assert all(i.permission == PlacementPermission.LOCKED for i in name_insts)
        batch_insts = [i for i in sim.snapshot.instances if i.type == FieldType.BATCH]
        assert len(batch_insts) == 1
        assert batch_insts[0].permission == PlacementPermission.MOVABLE

    def test_provisional_3x5_sets_grid_shape_rectangular_90_and_colocates_placeholders(self) -> None:
        from backend.engine.topology import enumerate_rectangular_events
        from backend.vision.pocket_geometry import build_grid_or_voronoi_partition
        from shared.schemas import ExecutionMode, GridShape

        outline = _rect(0.0, 0.0, 500.0, 300.0)
        centers = [(50.0 + c * 100.0, 50.0 + r * 100.0) for r in range(3) for c in range(5)]
        cells, seams = build_grid_or_voronoi_partition(centers, outline)
        assert all(c.row is not None and c.col is not None for c in cells)

        rev = SourceRevision(
            revision_id="rev-3x5-test",
            design_id="design-3x5-test",
            product_id="prod-3x5-test",
            source_permission="authorized_synthetic_demo",
            artifact_digest=compute_canonical_digest({"strip": "3x5"}),
            side="foil_back",
            width=500.0,
            height=300.0,
            unit="px",
            forward_transform=Transform2D.identity(),
            inverse_transform=Transform2D.identity(),
            scale_evidence="uncalibrated_photo_px",
            evidence_level=EvidenceLevel.PHOTO_AUDIT,
            reviewer="test",
            timestamp=datetime(2026, 12, 29, 12, 0, tzinfo=UTC),
            model_provenance="test-fixture",
        )
        # Seed NAME and STRENGTH visible, plus unreadable BATCH in C01 and EXPIRY in C08
        ext = ExtractResponse(
            revision=rev,
            model_used="test-fixture",
            instances=[
                Instance(
                    instance_id="inst-name",
                    type=FieldType.NAME,
                    raw="DEMOSTAT",
                    polygon=_rect(15.0, 15.0, 85.0, 35.0),
                    layer=LayerType.REGISTERED_ARTWORK,
                    observation_state=ObservationState.VISIBLE,
                    review_state=ReviewState.CONFIRMED,
                    cell_hint="C01",
                ),
                Instance(
                    instance_id="inst-str",
                    type=FieldType.STRENGTH,
                    raw="650 mg",
                    polygon=_rect(15.0, 40.0, 85.0, 60.0),
                    layer=LayerType.REGISTERED_ARTWORK,
                    observation_state=ObservationState.VISIBLE,
                    review_state=ReviewState.CONFIRMED,
                    cell_hint="C01",
                ),
                Instance(
                    instance_id="inst-batch-stub",
                    type=FieldType.BATCH,
                    raw=None,
                    polygon=_rect(15.0, 65.0, 85.0, 85.0),
                    layer=LayerType.VARIABLE_CODER,
                    observation_state=ObservationState.UNREADABLE,
                    review_state=ReviewState.CONFIRMED,
                    cell_hint="C01",
                ),
                Instance(
                    instance_id="inst-exp-stub",
                    type=FieldType.EXPIRY,
                    raw=None,
                    polygon=_rect(215.0, 165.0, 285.0, 185.0),
                    layer=LayerType.VARIABLE_CODER,
                    observation_state=ObservationState.UNREADABLE,
                    review_state=ReviewState.CONFIRMED,
                    cell_hint="C08",
                ),
            ],
        )

        sim = build_provisional_real_photo_simulation(
            strip_id="strip-3x5-test",
            ext=ext,
            strip_width_mm=100.0,
            strip_height_mm=60.0,
            cells=cells,
            seams=seams,
            outline=outline,
        )
        assert not sim.blockers
        assert sim.snapshot.geometry.grid_shape == GridShape(rows=3, cols=5)
        assert sim.plan.execution_mode == ExecutionMode.RECTANGULAR
        # (3*4/2) * (5*6/2) - 1 full strip = 89 proper rectangular subsets
        assert len(enumerate_rectangular_events(sim.snapshot.geometry)) == 89

        # Both BATCH and EXPIRY anchors must exist in every single cell (C01..C15)
        assert sim.snapshot.process_profile is not None
        coder_cells: dict[str, set[str]] = {}
        for anc in sim.snapshot.process_profile.anchors:
            if anc.layer == LayerType.VARIABLE_CODER:
                coder_cells.setdefault(anc.cell_id, set()).update(anc.allowed_template_ids)
        assert len(coder_cells) == 15
        for cid, tids in coder_cells.items():
            assert "tpl-sim-batch" in tids, f"Cell {cid} missing BATCH anchor"
            assert "tpl-sim-expiry" in tids, f"Cell {cid} missing EXPIRY anchor"

        # Missing BATCH & EXPIRY synthetic placeholders must co-locate in the central cell (C08)
        ph_batch = next(i for i in sim.snapshot.instances if i.type == FieldType.BATCH)
        ph_exp = next(i for i in sim.snapshot.instances if i.type == FieldType.EXPIRY)
        assert ph_batch.cell_hint == "C08"
        assert ph_exp.cell_hint == "C08"
        assert ph_batch.cell_hint == ph_exp.cell_hint
