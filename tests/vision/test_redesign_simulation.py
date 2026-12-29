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
    build_canonical_synthetic_simulation,
    build_design_simulation_snapshot,
    check_template_overflow,
    compare_fragment_before_after,
    run_redesign_optimization,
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
        # Cell A's pocket_keep_out leaves < 2 mm margin -> ZERO anchors created in cell A, explicit warnings!
        assert any("Cell A" in w for w in sim.fit_warnings)
        assert sim.snapshot.process_profile is not None
        assert not any(a.cell_id == "A" for a in sim.snapshot.process_profile.anchors)
        # Templates were NEVER shrunk below declared dimensions
        for tpl in sim.snapshot.process_profile.text_templates:
            assert tpl.height == pytest.approx(4.0)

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
