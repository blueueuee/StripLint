from __future__ import annotations

import math

import pytest

from backend.engine.audit import run_audit
from backend.engine.bounds import (
    compute_bipartite_singleton_bound,
    compute_scarcity_bound,
    compute_singleton_copy_bound,
)
from backend.engine.solver import (
    exhaustive_2x5_packet_limits,
    greedy_with_repair_packets,
    run_budget,
    run_optimize,
    solve_minimum_packets_for_target,
    solve_packet_cpsat,
)
from backend.engine.verifier import VerificationDiscrepancyError, verify_candidate_independently
from shared.schemas import (
    AnchorSite,
    AuditPlan,
    AuditRequest,
    BaselineFloors,
    BudgetRequest,
    FieldType,
    Instance,
    LayerType,
    ObservationState,
    OptimizeRequest,
    PlacementPermission,
    Point2D,
    Polygon2D,
    PopulationProfile,
    ProcessProfile,
    RepetitionBounds,
    ReviewState,
    SolverProofStatus,
    TextTemplate,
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


class TestScarcityAndBipartiteBounds:
    def test_count_ceiling_table_and_one_copy_zero_joint_report_p18_p28(self) -> None:
        geom = build_grid_geometry(rows=2, cols=5)
        expected_ceilings = {1: 0, 2: 90, 3: 256, 4: 274}
        for k, exp_max in expected_ceilings.items():
            bound = compute_scarcity_bound(
                geometry=geom,
                max_copies_by_field={f: k for f in FieldType},
                target_joint_fraction=0.35,
            )
            assert bound.max_joint_events_by_count == exp_max
            assert bound.total_events == 274
            assert bound.rules_out_target is (exp_max < math.ceil(0.35 * 274))

        # Singletons copy bound: 10 singletons, 3 expiry copies -> max 3/10 (30%), needs >= 7 more for 100%
        s_bound = compute_singleton_copy_bound(
            num_singletons=10,
            max_copies_by_field={FieldType.NAME: 10, FieldType.STRENGTH: 10, FieldType.BATCH: 10, FieldType.EXPIRY: 3},
            target_singleton_fraction=1.0,
        )
        assert s_bound.max_covered_singletons == 3
        assert s_bound.min_additional_copies_needed[FieldType.EXPIRY] == 7

    def test_bipartite_slot_matching_detects_blocked_sites_report_p15_p18(self) -> None:
        geom = build_grid_geometry(rows=2, cols=5)
        # Only 8 pockets have eligible coder slots (I and J omitted!)
        eligible_cells = list("ABCDEFGH")
        anchors = [
            AnchorSite(
                anchor_id=f"slot-{cid}",
                cell_id=cid,
                layer=LayerType.VARIABLE_CODER,
                polygon=_rect(
                    min(p.x for p in next(c for c in geom.cells if c.cell_id == cid).polygon.points) + 2,
                    min(p.y for p in next(c for c in geom.cells if c.cell_id == cid).polygon.points) + 12,
                    min(p.x for p in next(c for c in geom.cells if c.cell_id == cid).polygon.points) + 14,
                    min(p.y for p in next(c for c in geom.cells if c.cell_id == cid).polygon.points) + 15,
                ),
                allowed_template_ids=["tpl-coder"],
            )
            for cid in eligible_cells
        ]
        m_bound = compute_bipartite_singleton_bound(geometry=geom, anchors=anchors)
        assert m_bound.max_matched_singletons == 8
        assert m_bound.total_singletons == 10
        assert set(m_bound.unmatched_cell_ids) == {"I", "J"}


class TestExactLimitsTableAndCPSATParity:
    def test_report_p14_exact_limits_1_to_10_packets_exhaustive_and_cpsat_agree(self) -> None:
        expected = {
            1: (17, 3, 184, 0),
            2: (27, 6, 248, 50),
            3: (33, 9, 261, 126),
            4: (36, 11, 265, 166),
            5: (39, 13, 269, 194),
            6: (40, 13, 270, 228),
            7: (41, 13, 271, 239),
            8: (42, 13, 272, 251),
            9: (43, 13, 273, 262),
            10: (44, 13, 274, 274),
        }
        table = exhaustive_2x5_packet_limits()
        for k, exp_tuple in expected.items():
            row = table[k]
            assert (row.max_rect, row.max_pair, row.max_outgoing, row.max_joint) == exp_tuple

            # Verify OR-Tools CP-SAT hits the exact same joint & outgoing maxima for every k!
            cp_joint = solve_packet_cpsat(budget=k, objective="joint")
            assert cp_joint.status == SolverProofStatus.OPTIMAL
            assert cp_joint.objective_value == exp_tuple[3]

            cp_out = solve_packet_cpsat(budget=k, objective="outgoing")
            assert cp_out.status == SolverProofStatus.OPTIMAL
            assert cp_out.objective_value == exp_tuple[2]

        # Greedy with repair also reaches valid equal-budget optima on small cases
        g2 = greedy_with_repair_packets(budget=2, initial_cells=["A", "B"])
        assert len(g2) == 2


class TestWorkedDecisionsAndMinimumBudget:
    def test_equal_budget_keeps_cg_and_3packet_finds_cgj_pinned_and_114_relocated_report_p25_p26(self) -> None:
        cg = build_canonical_2x5_design("CG")
        plan_default = AuditPlan(plan_id="plan-cg-opt")
        audit_resp = run_audit(
            AuditRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan_default,
            )
        )

        # 1) Equal budget (2 packets) with default baseline floors + movement tie-break -> keeps CG!
        assert cg.process_profile is not None
        opt_2 = run_optimize(
            OptimizeRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan_default,
                audit_digest=audit_resp.bundle.bundle_digest,
                allow_relocation=True,
            )
        )
        assert opt_2.solver_status == SolverProofStatus.OPTIMAL
        assert opt_2.independent_check_passed is True
        chosen_2 = sorted({i.cell_hint for i in opt_2.selected_instances if i.cell_hint})
        assert chosen_2 == ["C", "G"]

        # 2) 3-packet budget with strict pinned prior successes -> must find CGJ (106/274)!
        profile_3 = cg.process_profile.model_copy(
            update={
                "repetition_bounds": [RepetitionBounds(field=f, min_copies=1, max_copies=3) for f in FieldType],
                "area_limits_mm2": {LayerType.REGISTERED_ARTWORK.value: 240.0 * 3},
            }
        )
        plan_pinned = AuditPlan(
            plan_id="plan-cg-pinned",
            baseline_floors=BaselineFloors(pin_prior_successes=True),
        )
        audit_pinned = run_audit(
            AuditRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=profile_3,
                plan=plan_pinned,
            )
        )
        opt_3_pinned = run_optimize(
            OptimizeRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=profile_3,
                plan=plan_pinned,
                audit_digest=audit_pinned.bundle.bundle_digest,
                allow_relocation=True,
            )
        )
        assert opt_3_pinned.solver_status == SolverProofStatus.OPTIMAL
        assert opt_3_pinned.independent_check_passed is True
        chosen_3_pin = "".join(sorted({i.cell_hint for i in opt_3_pinned.selected_instances if i.cell_hint}))
        assert chosen_3_pin == "CGJ"
        assert opt_3_pinned.bundle is not None
        assert opt_3_pinned.bundle.population_summary[PopulationProfile.ALL_CONNECTED].joint_successes == 106

        # 3) 3-packet budget with aggregate floors & relocation -> hits 114/274 (one of ADI, BEG, BGJ, DFI)!
        audit_3_reloc = run_audit(
            AuditRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=profile_3,
                plan=plan_default,
            )
        )
        opt_3_reloc = run_optimize(
            OptimizeRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=profile_3,
                plan=plan_default,
                audit_digest=audit_3_reloc.bundle.bundle_digest,
                allow_relocation=True,
            )
        )
        assert opt_3_reloc.solver_status == SolverProofStatus.OPTIMAL
        assert opt_3_reloc.independent_check_passed is True
        chosen_3_reloc = "".join(sorted({i.cell_hint for i in opt_3_reloc.selected_instances if i.cell_hint}))
        assert chosen_3_reloc in {"ADI", "BEG", "BGJ", "DFI"}
        assert opt_3_reloc.bundle is not None
        assert opt_3_reloc.bundle.population_summary[PopulationProfile.ALL_CONNECTED].joint_successes == 114

    def test_report_p15_packet_target_minima_and_field_level_216mm2_budget(self) -> None:
        # Unrestricted minimum packet table (Report p. 15)
        expected_min_packets = [
            (0.60, "rect_out", 2),
            (0.75, "rect_out", 3),
            (0.90, "rect_out", 6),  # 5 gives 39/44 = 88.6% < 90%!
            (1.00, "rect_out", 10),
            (0.60, "conn_out", 1),
            (0.75, "conn_out", 2),
            (0.90, "conn_out", 2),
            (1.00, "conn_out", 10),
            (0.60, "conn_joint", 4),
            (0.75, "conn_joint", 6),
            (0.90, "conn_joint", 8),  # 7 gives 239/274 = 87.2% < 90%!
            (1.00, "conn_joint", 10),
        ]
        for target_frac, mode, exp_k in expected_min_packets:
            assert solve_minimum_packets_for_target(target_frac, mode=mode) == exp_k

        # Field-level budget example (Report p. 15):
        # All 10 pockets have locked NAME+STRENGTH; C and G have 12x3=36 mm^2 BATCH+EXPIRY coder blocks (72 mm^2).
        # 8 total coder slots exist (A..H, omitting I and J).
        geom = build_grid_geometry(rows=2, cols=5)
        instances: list[Instance] = []
        for c in geom.cells:
            x0 = min(p.x for p in c.polygon.points)
            y0 = min(p.y for p in c.polygon.points)
            instances.append(
                Instance(
                    instance_id=f"lock-name-{c.cell_id}",
                    type=FieldType.NAME,
                    raw="SYNTHAMOL",
                    approved_value_ref="SYNTHAMOL",
                    polygon=_rect(x0 + 2, y0 + 2, x0 + 18, y0 + 5),
                    layer=LayerType.REGISTERED_ARTWORK,
                    permission=PlacementPermission.LOCKED,
                    observation_state=ObservationState.VISIBLE,
                    review_state=ReviewState.CONFIRMED,
                    cell_hint=c.cell_id,
                )
            )
            instances.append(
                Instance(
                    instance_id=f"lock-str-{c.cell_id}",
                    type=FieldType.STRENGTH,
                    raw="500 mg",
                    approved_value_ref="500 mg",
                    polygon=_rect(x0 + 2, y0 + 6, x0 + 18, y0 + 9),
                    layer=LayerType.REGISTERED_ARTWORK,
                    permission=PlacementPermission.LOCKED,
                    observation_state=ObservationState.VISIBLE,
                    review_state=ReviewState.CONFIRMED,
                    cell_hint=c.cell_id,
                )
            )
            if c.cell_id in ("C", "G"):
                for idx, ft in enumerate((FieldType.BATCH, FieldType.EXPIRY)):
                    instances.append(
                        Instance(
                            instance_id=f"coder-{c.cell_id}-{ft.value.lower()}",
                            type=ft,
                            raw=f"VAL-{ft.value}",
                            approved_value_ref=f"VAL-{ft.value}",
                            semantic_group=f"blk-{c.cell_id}",
                            polygon=_rect(x0 + 2, y0 + 11 + idx * 1.5, x0 + 14, y0 + 12.4 + idx * 1.5),
                            layer=LayerType.VARIABLE_CODER,
                            permission=PlacementPermission.MOVABLE,
                            observation_state=ObservationState.VISIBLE,
                            review_state=ReviewState.CONFIRMED,
                            cell_hint=c.cell_id,
                        )
                    )

        # 8 approved coder slots (A..H), each accepting the 12x3 = 36 mm^2 grouped BATCH+EXPIRY block
        coder_anchors = [
            AnchorSite(
                anchor_id=f"coder-slot-{c.cell_id}",
                cell_id=c.cell_id,
                layer=LayerType.VARIABLE_CODER,
                polygon=_rect(
                    min(p.x for p in c.polygon.points) + 2,
                    min(p.y for p in c.polygon.points) + 11,
                    min(p.x for p in c.polygon.points) + 14,
                    min(p.y for p in c.polygon.points) + 14,
                ),
                allowed_template_ids=["tpl-coder-36mm2"],
            )
            for c in geom.cells
            if c.cell_id in set("ABCDEFGH")
        ]
        profile_field = ProcessProfile(
            profile_id="prof-field-p15",
            source="Report p. 15 arithmetic example",
            text_templates=[
                TextTemplate(
                    template_id="tpl-coder-36mm2",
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
                RepetitionBounds(field=FieldType.BATCH, min_copies=2, max_copies=10),
                RepetitionBounds(field=FieldType.EXPIRY, min_copies=2, max_copies=10),
            ],
            area_limits_mm2={LayerType.VARIABLE_CODER.value: 72.0},
        )
        cg_rev = build_canonical_2x5_design("CG").revision
        plan = AuditPlan(plan_id="plan-field-p15")
        audit_r = run_audit(
            AuditRequest(revision=cg_rev, geometry=geom, instances=instances, process_profile=profile_field, plan=plan)
        )

        # Request 35% connected joint on CG (2 packets -> 48/274, needs 1 extra packet -> 106/114 >= 96)
        cg = build_canonical_2x5_design("CG")
        assert cg.process_profile is not None
        cg_audit = run_audit(
            AuditRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan,
            )
        )
        b_resp = run_budget(
            BudgetRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan,
                audit_digest=cg_audit.bundle.bundle_digest,
                target_joint_fraction=0.35,
                max_extra_copies=5,
                allow_relocation=False,
            )
        )
        assert b_resp.scarcity_bound.rules_out_target is True  # 2 packets max 90/274 < 35%
        assert len(b_resp.frontier) >= 1
        first_feasible = b_resp.frontier[0]
        assert first_feasible.extra_copies == 1
        assert first_feasible.selected_cells == ["C", "G", "J"]

        # And on the 8-slot coder fixture: 80% singletons -> 6 extra blocks (+216 mm^2); 100% -> impossible (blocked sites I, J)!
        plan_80 = plan.model_copy(update={"target_outgoing_fraction": 0.80})
        audit_r80 = run_audit(
            AuditRequest(revision=cg_rev, geometry=geom, instances=instances, process_profile=profile_field, plan=plan_80)
        )
        b_80 = run_budget(
            BudgetRequest(
                revision=cg_rev,
                geometry=geom,
                instances=instances,
                process_profile=profile_field,
                plan=plan_80,
                audit_digest=audit_r80.bundle.bundle_digest,
                target_joint_fraction=0.50,  # 8 blocks on A..H gives >= 50% joint and 8/10 singletons!
                max_extra_copies=8,
                allow_relocation=True,
            )
        )
        assert any(pt.extra_area_mm2 == pytest.approx(216.0) for pt in b_80.frontier)

        b_100 = run_budget(
            BudgetRequest(
                revision=cg_rev,
                geometry=geom,
                instances=instances,
                process_profile=profile_field,
                plan=plan,
                audit_digest=audit_r.bundle.bundle_digest,
                target_joint_fraction=1.0,
                max_extra_copies=10,
                allow_relocation=True,
            )
        )
        assert b_100.frontier == []
        assert "blocked" in b_100.diagnostic_message.lower() or "slot" in b_100.diagnostic_message.lower()


class TestIndependentReferenceVerifier:
    def test_verifier_accepts_valid_and_rejects_corrupted_witness_collision_and_budget_report_p16_p22(self) -> None:
        cg = build_canonical_2x5_design("CG")
        beg = build_canonical_2x5_design("BEG")
        plan = AuditPlan(plan_id="plan-verify")
        assert cg.process_profile is not None and beg.process_profile is not None

        # Valid BEG with 3-packet profile passes independent check
        verify_candidate_independently(
            geometry=beg.geometry,
            selected_instances=beg.instances,
            process_profile=beg.process_profile,
            plan=plan,
            claimed_outgoing_successes=250,
            claimed_joint_successes=114,
        )

        # 1) Corrupted / inflated witness score (claiming 115 instead of 114) -> MUST REJECT!
        with pytest.raises(VerificationDiscrepancyError, match="joint"):
            verify_candidate_independently(
                geometry=beg.geometry,
                selected_instances=beg.instances,
                process_profile=beg.process_profile,
                plan=plan,
                claimed_outgoing_successes=250,
                claimed_joint_successes=115,
            )

        # 2a) Copy-count overflow -> MUST REJECT!
        with pytest.raises(VerificationDiscrepancyError, match="copies"):
            verify_candidate_independently(
                geometry=beg.geometry,
                selected_instances=beg.instances,
                process_profile=cg.process_profile,
                plan=plan,
                claimed_outgoing_successes=250,
                claimed_joint_successes=114,
            )

        # 2b) Pure area-budget overflow (3 copies permitted, area capped at 480 mm^2 < 720 mm^2) -> MUST REJECT!
        tight_area_prof = beg.process_profile.model_copy(
            update={"area_limits_mm2": {LayerType.REGISTERED_ARTWORK.value: 480.0}}
        )
        with pytest.raises(VerificationDiscrepancyError, match="area"):
            verify_candidate_independently(
                geometry=beg.geometry,
                selected_instances=beg.instances,
                process_profile=tight_area_prof,
                plan=plan,
                claimed_outgoing_successes=250,
                claimed_joint_successes=114,
            )

        # 3) Overlapping/duplicate slot collision on same layer -> MUST REJECT!
        dup_inst = cg.instances[0].model_copy(update={"instance_id": "collision-dup"})
        with pytest.raises(VerificationDiscrepancyError, match="overlap|conflict"):
            verify_candidate_independently(
                geometry=cg.geometry,
                selected_instances=[*cg.instances, dup_inst],
                process_profile=beg.process_profile,
                plan=plan,
                claimed_outgoing_successes=247,
                claimed_joint_successes=48,
            )

        # 4) Missing locked artwork instance -> MUST REJECT!
        locked_base = [
            cg.instances[0].model_copy(update={"permission": PlacementPermission.LOCKED}),
            *cg.instances[1:],
        ]
        with pytest.raises(VerificationDiscrepancyError, match="locked"):
            verify_candidate_independently(
                geometry=cg.geometry,
                selected_instances=cg.instances[1:],  # dropped locked instance[0]!
                process_profile=cg.process_profile,
                plan=plan,
                claimed_outgoing_successes=247,
                claimed_joint_successes=48,
                baseline_instances=locked_base,
            )
