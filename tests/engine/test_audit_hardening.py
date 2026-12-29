from __future__ import annotations

import math

import pytest

from backend.engine.audit import compute_robustness_from_matrix, run_audit
from backend.engine.bounds import compute_scarcity_bound
from backend.engine.containment import (
    MasterContradictionError,
    build_retained_polygon,
    evaluate_component,
    realize_instances_for_scenario,
)
from backend.engine.replay import evaluate_quantity_sequence, run_replay
from backend.engine.solver import run_budget, run_optimize
from backend.engine.topology import evaluate_custom_selection, route_execution_mode
from backend.engine.verifier import VerificationDiscrepancyError, verify_candidate_independently
from shared.schemas import (
    AnchorSite,
    AuditPlan,
    AuditRequest,
    BudgetRequest,
    EvidenceLevel,
    ExecutionMode,
    FieldOutcomeState,
    FieldType,
    Instance,
    JointScenario,
    LayerType,
    MissingReason,
    ObjectiveMode,
    ObservationState,
    OptimizeRequest,
    PlacementPermission,
    Point2D,
    Polygon2D,
    PopulationProfile,
    ProcessProfile,
    RepetitionBounds,
    ReplayRequest,
    ReplayStepSpec,
    ReplayTraceSpec,
    ReviewState,
    SeamPolyline,
    SolverProofStatus,
    StripGeometry,
    TextTemplate,
    WorkloadLimits,
)
from shared.schemas.fixtures.builder import build_canonical_2x5_design, build_grid_geometry


def _rect(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(
        points=[
            Point2D(x=x0, y=y0),
            Point2D(x=x1, y=y0),
            Point2D(x=x1, y=y1),
            Point2D(x=x0, y=y1),
        ]
    )


class TestBlocker1And2GatesDigestAndNoFabrication:
    def test_b1_photo_audit_rejected_by_optimize_and_budget(self) -> None:
        cg = build_canonical_2x5_design("CG")
        assert cg.process_profile is not None
        photo_rev = cg.revision.derive(evidence_level=EvidenceLevel.PHOTO_AUDIT)
        plan = AuditPlan(plan_id="p-photo")
        aud = run_audit(
            AuditRequest(
                revision=photo_rev,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan,
            )
        )
        with pytest.raises(ValueError, match="evidence_level|photo_audit"):
            run_optimize(
                OptimizeRequest(
                    revision=photo_rev,
                    geometry=cg.geometry,
                    instances=cg.instances,
                    process_profile=cg.process_profile,
                    plan=plan,
                    audit_digest=aud.bundle.bundle_digest,
                )
            )
        with pytest.raises(ValueError, match="evidence_level|photo_audit"):
            run_budget(
                BudgetRequest(
                    revision=photo_rev,
                    geometry=cg.geometry,
                    instances=cg.instances,
                    process_profile=cg.process_profile,
                    plan=plan,
                    audit_digest=aud.bundle.bundle_digest,
                    target_joint_fraction=0.35,
                )
            )

    def test_b1_stale_audit_digest_and_contradictory_master_rejected(self) -> None:
        cg = build_canonical_2x5_design("CG")
        assert cg.process_profile is not None
        plan = AuditPlan(plan_id="p-stale")
        with pytest.raises(ValueError, match="audit_digest|stale"):
            run_optimize(
                OptimizeRequest(
                    revision=cg.revision,
                    geometry=cg.geometry,
                    instances=cg.instances,
                    process_profile=cg.process_profile,
                    plan=plan,
                    audit_digest="0" * 64,
                )
            )

        bad_lot = cg.instances[0].model_copy(
            update={"instance_id": "conflict-name", "approved_value_ref": "OTHER_PRODUCT"}
        )
        with pytest.raises(MasterContradictionError):
            run_optimize(
                OptimizeRequest(
                    revision=cg.revision,
                    geometry=cg.geometry,
                    instances=[*cg.instances, bad_lot],
                    process_profile=cg.process_profile,
                    plan=plan,
                    audit_digest="0" * 64,
                )
            )

    def test_b2_missing_master_text_fails_closed_no_synthamol_fabrication(self) -> None:
        cg = build_canonical_2x5_design("CG")
        assert cg.process_profile is not None
        # Strip all EXPIRY instances from baseline -> solver must NOT fabricate "EXP 12/2028"!
        no_expiry = [i for i in cg.instances if i.type != FieldType.EXPIRY]
        plan = AuditPlan(plan_id="p-noexp")
        aud = run_audit(
            AuditRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=no_expiry,
                process_profile=cg.process_profile,
                plan=plan,
            )
        )
        with pytest.raises(ValueError, match="master|confirmed|EXPIRY"):
            run_optimize(
                OptimizeRequest(
                    revision=cg.revision,
                    geometry=cg.geometry,
                    instances=no_expiry,
                    process_profile=cg.process_profile,
                    plan=plan,
                    audit_digest=aud.bundle.bundle_digest,
                )
            )


class TestBlocker3And4RelocationCollisionsAndBudgetMath:
    def test_b3_relocation_false_pins_without_cell_hint_and_handles_multi_template_anchors(
        self,
    ) -> None:
        cg = build_canonical_2x5_design("CG")
        assert cg.process_profile is not None
        # Remove cell_hint from all baseline instances AND add a second allowed template on same layer
        no_hint_instances = [i.model_copy(update={"cell_hint": None}) for i in cg.instances]
        alt_tpl = TextTemplate(
            template_id="tpl-packet-alt",
            fields=list(FieldType),
            layer=LayerType.REGISTERED_ARTWORK,
            width=15.0,
            height=14.0,
            allocated_area_mm2=210.0,
        )
        multi_anchors = [
            a.model_copy(update={"allowed_template_ids": ["tpl-packet-4field", "tpl-packet-alt"]})
            for a in cg.process_profile.anchors
        ]
        prof = cg.process_profile.model_copy(
            update={
                "text_templates": [*cg.process_profile.text_templates, alt_tpl],
                "anchors": multi_anchors,
                "repetition_bounds": [
                    RepetitionBounds(field=f, min_copies=1, max_copies=3) for f in FieldType
                ],
                "area_limits_mm2": {LayerType.REGISTERED_ARTWORK.value: 240.0 * 3},
            }
        )
        plan = AuditPlan(plan_id="p-multi-pin")
        aud = run_audit(
            AuditRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=no_hint_instances,
                process_profile=prof,
                plan=plan,
            )
        )
        opt = run_optimize(
            OptimizeRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=no_hint_instances,
                process_profile=prof,
                plan=plan,
                audit_digest=aud.bundle.bundle_digest,
                allow_relocation=False,
            )
        )
        # Must NOT go falsely INFEASIBLE, and MUST keep C and G pinned -> picks CGJ (106)!
        assert opt.solver_status == SolverProofStatus.OPTIMAL
        chosen = sorted({i.cell_hint for i in opt.selected_instances if i.cell_hint})
        assert {"C", "G"}.issubset(set(chosen))
        assert chosen == ["C", "G", "J"]

    def test_b3_cpsat_avoids_overlapping_locked_instance_instead_of_crashing_verifier(self) -> None:
        cg = build_canonical_2x5_design("CG")
        assert cg.process_profile is not None
        # Add a LOCKED static-artwork instance covering anchor J's region!
        locked_on_j = Instance(
            instance_id="locked-warning-J",
            type=FieldType.NAME,
            raw="SYNTHAMOL",
            approved_value_ref="SYNTHAMOL",
            polygon=_rect(82.0, 22.0, 98.0, 37.0),
            layer=LayerType.REGISTERED_ARTWORK,
            permission=PlacementPermission.LOCKED,
            observation_state=ObservationState.VISIBLE,
            review_state=ReviewState.CONFIRMED,
            cell_hint="J",
        )
        prof_3 = cg.process_profile.model_copy(
            update={
                "repetition_bounds": [
                    RepetitionBounds(field=FieldType.NAME, min_copies=1, max_copies=4),
                    RepetitionBounds(field=FieldType.STRENGTH, min_copies=1, max_copies=3),
                    RepetitionBounds(field=FieldType.BATCH, min_copies=1, max_copies=3),
                    RepetitionBounds(field=FieldType.EXPIRY, min_copies=1, max_copies=3),
                ],
                "area_limits_mm2": {LayerType.REGISTERED_ARTWORK.value: 240.0 * 3},
            }
        )
        plan = AuditPlan(plan_id="p-lock-avoid")
        base_insts = [*cg.instances, locked_on_j]
        aud = run_audit(
            AuditRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=base_insts,
                process_profile=prof_3,
                plan=plan,
            )
        )
        opt = run_optimize(
            OptimizeRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=base_insts,
                process_profile=prof_3,
                plan=plan,
                audit_digest=aud.bundle.bundle_digest,
                allow_relocation=False,
            )
        )
        # Must NOT crash verifier by picking anchor J on REGISTERED_ARTWORK; picks another valid cell!
        assert opt.solver_status == SolverProofStatus.OPTIMAL
        assert opt.independent_check_passed is True
        movable_cells = {
            i.cell_hint
            for i in opt.selected_instances
            if i.permission != PlacementPermission.LOCKED and i.cell_hint
        }
        assert "J" not in movable_cells

    def test_b4_static_artwork_slack_cannot_pay_coder_area_deficit_and_outgoing_not_conflated(
        self,
    ) -> None:
        cg = build_canonical_2x5_design("CG")
        assert cg.process_profile is not None
        # Add huge unused static-artwork area allowance + separate coder allowance on a coder-only template
        geom = cg.geometry
        coder_anchors = [
            AnchorSite(
                anchor_id=f"cslot-{c.cell_id}",
                cell_id=c.cell_id,
                layer=LayerType.VARIABLE_CODER,
                polygon=_rect(
                    min(p.x for p in c.polygon.points) + 2,
                    min(p.y for p in c.polygon.points) + 11,
                    min(p.x for p in c.polygon.points) + 14,
                    min(p.y for p in c.polygon.points) + 14,
                ),
                allowed_template_ids=["tpl-c36"],
            )
            for c in geom.cells
        ]
        insts: list[Instance] = []
        for c in geom.cells:
            x0, y0 = min(p.x for p in c.polygon.points), min(p.y for p in c.polygon.points)
            insts.append(
                Instance(
                    instance_id=f"ln-{c.cell_id}",
                    type=FieldType.NAME,
                    raw="DRUG",
                    approved_value_ref="DRUG",
                    polygon=_rect(x0 + 2, y0 + 2, x0 + 18, y0 + 5),
                    layer=LayerType.REGISTERED_ARTWORK,
                    permission=PlacementPermission.LOCKED,
                    review_state=ReviewState.CONFIRMED,
                    cell_hint=c.cell_id,
                )
            )
            insts.append(
                Instance(
                    instance_id=f"ls-{c.cell_id}",
                    type=FieldType.STRENGTH,
                    raw="10 mg",
                    approved_value_ref="10 mg",
                    polygon=_rect(x0 + 2, y0 + 6, x0 + 18, y0 + 9),
                    layer=LayerType.REGISTERED_ARTWORK,
                    permission=PlacementPermission.LOCKED,
                    review_state=ReviewState.CONFIRMED,
                    cell_hint=c.cell_id,
                )
            )
            if c.cell_id in ("C", "G"):
                # Deliberately omit semantic_group on baseline to test ungrouped copy counting too!
                insts.append(
                    Instance(
                        instance_id=f"cb-{c.cell_id}",
                        type=FieldType.BATCH,
                        raw="LOT 1",
                        approved_value_ref="LOT 1",
                        polygon=_rect(x0 + 2, y0 + 11, x0 + 14, y0 + 12.4),
                        layer=LayerType.VARIABLE_CODER,
                        permission=PlacementPermission.MOVABLE,
                        review_state=ReviewState.CONFIRMED,
                        cell_hint=c.cell_id,
                    )
                )
                insts.append(
                    Instance(
                        instance_id=f"ce-{c.cell_id}",
                        type=FieldType.EXPIRY,
                        raw="EXP 12/28",
                        approved_value_ref="EXP 12/28",
                        polygon=_rect(x0 + 2, y0 + 12.5, x0 + 14, y0 + 13.9),
                        layer=LayerType.VARIABLE_CODER,
                        permission=PlacementPermission.MOVABLE,
                        review_state=ReviewState.CONFIRMED,
                        cell_hint=c.cell_id,
                    )
                )

        prof = ProcessProfile(
            profile_id="prof-cross-layer",
            source="test",
            text_templates=[
                TextTemplate(
                    template_id="tpl-c36",
                    fields=[FieldType.BATCH, FieldType.EXPIRY],
                    layer=LayerType.VARIABLE_CODER,
                    width=12.0,
                    height=3.0,
                    allocated_area_mm2=36.0,
                )
            ],
            anchors=coder_anchors,
            repetition_bounds=[
                RepetitionBounds(field=FieldType.NAME, min_copies=10, max_copies=10),
                RepetitionBounds(field=FieldType.STRENGTH, min_copies=10, max_copies=10),
                RepetitionBounds(field=FieldType.BATCH, min_copies=2, max_copies=2),
                RepetitionBounds(field=FieldType.EXPIRY, min_copies=2, max_copies=2),
            ],
            # 1000 mm^2 slack on REGISTERED_ARTWORK must NOT offset 36 mm^2 deficit on VARIABLE_CODER!
            area_limits_mm2={
                LayerType.REGISTERED_ARTWORK.value: 1000.0,
                LayerType.VARIABLE_CODER.value: 72.0,
            },
        )
        # 90% overall outgoing is ALREADY met by 2 blocks (247/274 = 90.15%) — must NOT force 9 singletons!
        plan = AuditPlan(plan_id="p-cross", target_outgoing_fraction=0.90)
        aud = run_audit(
            AuditRequest(
                revision=cg.revision,
                geometry=geom,
                instances=insts,
                process_profile=prof,
                plan=plan,
            )
        )
        b_resp = run_budget(
            BudgetRequest(
                revision=cg.revision,
                geometry=geom,
                instances=insts,
                process_profile=prof,
                plan=plan,
                audit_digest=aud.bundle.bundle_digest,
                target_joint_fraction=0.35,
                max_extra_copies=2,
                allow_relocation=False,
            )
        )
        assert len(b_resp.frontier) >= 1
        first = b_resp.frontier[0]
        # Exactly +1 extra coder block (+36 mm^2) — NOT 0 mm^2 from static slack and NOT +3 from ungrouped baseline!
        assert first.extra_copies == 1
        assert first.extra_area_mm2 == pytest.approx(36.0)


class TestBlocker5VerifierStructuralChecks:
    def test_b5_verifier_rejects_printable_mask_violation_and_baseline_floor_regression(
        self,
    ) -> None:
        cg = build_canonical_2x5_design("CG")
        ch = build_canonical_2x5_design("CH")
        assert cg.process_profile is not None and ch.process_profile is not None
        plan = AuditPlan(plan_id="p-ver")

        # 1) Baseline floor regression: CH drops pairs 6 -> 5 against CG baseline -> verifier MUST REJECT!
        with pytest.raises(VerificationDiscrepancyError, match="floor|pair"):
            verify_candidate_independently(
                geometry=ch.geometry,
                selected_instances=ch.instances,
                process_profile=ch.process_profile,
                plan=plan,
                claimed_outgoing_successes=248,
                claimed_joint_successes=50,
                baseline_instances=cg.instances,
            )

        # 2) Printable mask violation: restrict REGISTERED_ARTWORK mask to cell C only -> G fails mask!
        mask_prof = cg.process_profile.model_copy(
            update={"printable_masks": {LayerType.REGISTERED_ARTWORK.value: [_rect(40, 0, 60, 20)]}}
        )
        with pytest.raises(VerificationDiscrepancyError, match="mask"):
            verify_candidate_independently(
                geometry=cg.geometry,
                selected_instances=cg.instances,
                process_profile=mask_prof,
                plan=plan,
            )


class TestBlocker6CrashesAndDoSGuards:
    def test_b6_empty_scenarios_bad_weights_tiny_pitch_and_large_grid_fail_cleanly(self) -> None:
        cg = build_canonical_2x5_design("CG")
        # Empty joint_scenarios -> ValueError (not IndexError)
        bad_plan = AuditPlan(plan_id="p-empty-u", joint_scenarios=[])
        with pytest.raises(ValueError, match="scenario"):
            run_audit(
                AuditRequest(
                    revision=cg.revision,
                    geometry=cg.geometry,
                    instances=cg.instances,
                    plan=bad_plan,
                )
            )

        # Negative / NaN weights -> ValueError
        with pytest.raises(ValueError, match="weight"):
            compute_robustness_from_matrix({"s": [1, 0]}, weights=[1.0, -0.5])
        with pytest.raises(ValueError, match="weight"):
            compute_robustness_from_matrix({"s": [1, 0]}, weights=[1.0, math.nan])

        # Tiny repeat_pitch_mm -> ValueError (no OOM!)
        tile = cg.instances[0].model_copy(update={"layer": LayerType.REPEATING_FOIL})
        with pytest.raises(ValueError, match="tile|repeat_pitch"):
            realize_instances_for_scenario(
                [tile],
                cg.geometry,
                JointScenario(scenario_id="u0"),
                repeat_pitch_mm=1e-6,
            )

        # Explicit EXHAUSTIVE on 4x5 (20 cells > max_cells_exhaustive=15) -> ValueError!
        big_geom = build_grid_geometry(4, 5)
        with pytest.raises(ValueError, match="max_cells_exhaustive|exhaustive"):
            route_execution_mode(big_geom, ExecutionMode.EXHAUSTIVE, WorkloadLimits())

        with pytest.raises(ValueError, match="max_cells_exhaustive|events"):
            compute_scarcity_bound(big_geom, {f: 2 for f in FieldType})

        # Blocked step-1 replay must return valid ReplayTraceResult (first_blocked_request_step=1), NOT crash!
        bad_trace = ReplayTraceSpec(
            trace_id="blocked-step1",
            steps=[
                ReplayStepSpec(parent_component_cells=list("ABCDEFGHIJ"), outgoing_cells=["A", "G"])
            ],
        )
        rep = run_replay(
            ReplayRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                plan=AuditPlan(plan_id="p-rep"),
                traces=[bad_trace],
            )
        )
        assert rep.results[0].first_blocked_request_step == 1
        assert len(rep.results[0].steps) == 1

        # Self-intersecting bowtie polygon -> ValueError (not GEOSException)
        bowtie = Polygon2D(
            points=[Point2D(x=0, y=0), Point2D(x=10, y=10), Point2D(x=10, y=0), Point2D(x=0, y=10)]
        )
        bad_inst = cg.instances[0].model_copy(update={"polygon": bowtie})
        ev, _ = evaluate_custom_selection(cg.geometry, ["C"])
        assert ev is not None
        ret_c = build_retained_polygon(cg.geometry, ["C"], ev.cut_seam_ids)
        with pytest.raises(ValueError, match="polygon|valid"):
            evaluate_component("C", ["C"], ret_c, ret_c, [bad_inst], [FieldType.NAME])


class TestMediumFindingsM1ToM5:
    def test_m1_worst_scenario_and_weakest_size_objectives_work(self) -> None:
        cg = build_canonical_2x5_design("CG")
        assert cg.process_profile is not None
        for mode in (ObjectiveMode.WORST_SCENARIO, ObjectiveMode.WEAKEST_SIZE):
            plan = AuditPlan(plan_id=f"p-{mode.value}", objective_mode=mode)
            aud = run_audit(
                AuditRequest(
                    revision=cg.revision,
                    geometry=cg.geometry,
                    instances=cg.instances,
                    process_profile=cg.process_profile,
                    plan=plan,
                )
            )
            opt = run_optimize(
                OptimizeRequest(
                    revision=cg.revision,
                    geometry=cg.geometry,
                    instances=cg.instances,
                    process_profile=cg.process_profile,
                    plan=plan,
                    audit_digest=aud.bundle.bundle_digest,
                )
            )
            assert opt.solver_status == SolverProofStatus.OPTIMAL
            assert opt.independent_check_passed is True

    def test_m2_replay_respects_custom_seam_ids_exterior_policy_and_unknown_forced_cells(
        self,
    ) -> None:
        # 1) Custom 2-token hyphenated seam_id "cut-1" keeps its loss band in replay!
        base = build_grid_geometry(1, 2)
        custom_seams = [
            SeamPolyline(
                seam_id="cut-1",
                cell_a="A",
                cell_b="B",
                points=base.seam_polylines[0].points,
                kerf_width=4.0,  # 2 mm half-loss -> retained A is [0..18]
            )
        ]
        geom = StripGeometry(
            geometry_id="custom-seam-1x2",
            unit="mm",
            oriented_outline=base.oriented_outline,
            grid_shape=base.grid_shape,
            cells=base.cells,
            neighbor_pairs=base.neighbor_pairs,
            seam_polylines=custom_seams,
        )
        # Put EXPIRY in A at x=[15..19] -> fails under 2 mm seam loss band!
        insts = [
            Instance(
                instance_id="n",
                type=FieldType.NAME,
                raw="D",
                approved_value_ref="D",
                polygon=_rect(2, 2, 10, 4),
                review_state=ReviewState.CONFIRMED,
            ),
            Instance(
                instance_id="s",
                type=FieldType.STRENGTH,
                raw="1",
                approved_value_ref="1",
                polygon=_rect(2, 5, 10, 7),
                review_state=ReviewState.CONFIRMED,
            ),
            Instance(
                instance_id="b",
                type=FieldType.BATCH,
                raw="B",
                approved_value_ref="B",
                polygon=_rect(2, 8, 10, 10),
                review_state=ReviewState.CONFIRMED,
            ),
            Instance(
                instance_id="e",
                type=FieldType.EXPIRY,
                raw="E",
                approved_value_ref="E",
                polygon=_rect(15, 11, 19, 13),
                review_state=ReviewState.CONFIRMED,
            ),
        ]
        tr = ReplayTraceSpec(
            trace_id="t-cut1",
            steps=[ReplayStepSpec(parent_component_cells=["A", "B"], outgoing_cells=["A"])],
        )
        cg_rev = build_canonical_2x5_design("CG").revision
        rep = run_replay(
            ReplayRequest(
                revision=cg_rev,
                geometry=geom,
                instances=insts,
                plan=AuditPlan(plan_id="p-cut1"),
                traces=[tr],
            )
        )
        assert rep.results[0].steps[0].outgoing_complete is False

        # 2) Unknown forced_first_outgoing cell ID returns reachable=False (not KeyError)
        q = evaluate_quantity_sequence(geom, insts, [1], forced_first_outgoing=["NO_SUCH_CELL"])
        assert q.reachable is False
        assert q.first_blocked_step == 1

    def test_m3_rectangular_mode_does_not_enumerate_connected_and_sampled_always_stratifies(
        self,
    ) -> None:
        cg = build_canonical_2x5_design("CG")
        rect_plan = AuditPlan(plan_id="p-rect", execution_mode=ExecutionMode.RECTANGULAR)
        res_rect = run_audit(
            AuditRequest(
                revision=cg.revision, geometry=cg.geometry, instances=cg.instances, plan=rect_plan
            )
        )
        assert PopulationProfile.RECTANGULAR in res_rect.bundle.population_summary
        assert PopulationProfile.ALL_CONNECTED not in res_rect.bundle.population_summary

        # SAMPLED mode with sampling_size=None must STILL stratify and mark sampled=True
        samp_plan = AuditPlan(
            plan_id="p-samp", execution_mode=ExecutionMode.SAMPLED, sampling_size=None
        )
        res_samp = run_audit(
            AuditRequest(
                revision=cg.revision, geometry=cg.geometry, instances=cg.instances, plan=samp_plan
            )
        )
        assert res_samp.bundle.population_summary[PopulationProfile.ALL_CONNECTED].sampled is True

    def test_m5_intact_prefix_failure_not_misclassified_as_severed(self) -> None:
        geom = build_grid_geometry(1, 2)
        ret_a = build_retained_polygon(geom, ["A"], ())
        # Fully inside [0..20]x[0..20], but missing mandatory prefix "EXP "
        no_prefix = Instance(
            instance_id="e-np",
            type=FieldType.EXPIRY,
            raw="12/2028",
            approved_value_ref="EXP 12/2028",
            polygon=_rect(4, 4, 12, 8),
            observation_state=ObservationState.VISIBLE,
            review_state=ReviewState.CONFIRMED,
        )
        comp = evaluate_component(
            "A",
            ["A"],
            ret_a,
            ret_a,
            [no_prefix],
            [FieldType.EXPIRY],
            mandatory_prefixes={FieldType.EXPIRY: "EXP "},
        )
        fo = comp.field_outcomes[0]
        assert fo.state == FieldOutcomeState.MISSING
        assert fo.missing_reason != MissingReason.SEVERED
        assert fo.missing_reason == MissingReason.TRUNCATED_ON_SOURCE


def test_compute_robustness_from_matrix_clamps_float_summation_drift() -> None:
    """Floating-point Horvitz-Thompson weights summing to >1.0 in naive loop must not violate le=1.0."""
    from backend.engine.audit import compute_robustness_from_matrix

    # Deliberately pick repeating weights whose naive sequential addition drifts slightly above sum(weights)
    weights = [0.1] * 7 + [0.2] * 3 + [0.3] * 11 + [1.0 / 3.0] * 17
    outcomes = {"nominal": [1] * len(weights), "alt": [1] * len(weights)}
    metrics = compute_robustness_from_matrix(outcomes, weights, nominal_id="nominal")
    assert 0.0 <= metrics.mean <= 1.0
    assert 0.0 <= metrics.worst <= 1.0
    assert 0.0 <= metrics.stable <= 1.0
    assert metrics.nominal is not None and 0.0 <= metrics.nominal <= 1.0
    assert metrics.stable == 1.0
