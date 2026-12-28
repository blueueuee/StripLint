from __future__ import annotations

import pytest

from backend.engine.audit import (
    compute_design_delta,
    compute_robustness_from_matrix,
    compute_triage_queue,
    run_audit,
)
from backend.engine.replay import evaluate_quantity_sequence, run_replay
from backend.engine.validate import validate_design
from shared.schemas import (
    AuditPlan,
    AuditRequest,
    EvidenceLevel,
    FieldType,
    Instance,
    JointScenario,
    ObservationState,
    Point2D,
    Polygon2D,
    PopulationProfile,
    ReplayRequest,
    ReplayStepSpec,
    ReplayTraceSpec,
    ReviewState,
    ValidateRequest,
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


class TestWorkedPopulationSensitivityAndDeltas:
    @pytest.mark.parametrize(
        (
            "code",
            "expected_rect",
            "expected_conn",
            "expected_stock",
            "expected_pairs",
            "expected_singles",
        ),
        [
            ("CG", (27, 19), (247, 48), (69, 48), 6, 2),
            ("CH", None, (248, 50), None, 5, 2),
            ("DG", None, (238, 50), None, 6, 2),
            ("CGJ", (32, 28), (258, 106), (78, 66), 8, 3),
            ("BEG", (29, 25), (250, 114), (78, 66), 7, 3),
        ],
    )
    def test_exact_worked_designs_across_all_populations_report_p25_p27(
        self,
        code: str,
        expected_rect: tuple[int, int] | None,
        expected_conn: tuple[int, int],
        expected_stock: tuple[int, int] | None,
        expected_pairs: int,
        expected_singles: int,
    ) -> None:
        snap = build_canonical_2x5_design(code)
        plan = AuditPlan(plan_id=f"plan-{code}")
        resp = run_audit(
            AuditRequest(
                revision=snap.revision,
                geometry=snap.geometry,
                instances=snap.instances,
                process_profile=snap.process_profile,
                plan=plan,
            )
        )
        pop = resp.bundle.population_summary

        conn_sum = pop[PopulationProfile.ALL_CONNECTED]
        assert conn_sum.total_events == 274
        assert (conn_sum.outgoing_successes, conn_sum.joint_successes) == expected_conn
        assert conn_sum.pair_successes == expected_pairs
        assert conn_sum.pair_total == 13
        assert conn_sum.singleton_successes == expected_singles
        assert conn_sum.singleton_total == 10

        if expected_rect is not None:
            rect_sum = pop[PopulationProfile.RECTANGULAR]
            assert rect_sum.total_events == 44
            assert (rect_sum.outgoing_successes, rect_sum.joint_successes) == expected_rect

        if expected_stock is not None:
            stock_sum = pop[PopulationProfile.CONNECTED_STOCK]
            assert stock_sum.total_events == 90
            assert (stock_sum.outgoing_successes, stock_sum.joint_successes) == expected_stock

    def test_design_deltas_cg_vs_cgj_and_beg_report_p26(self) -> None:
        cg = build_canonical_2x5_design("CG")
        cgj = build_canonical_2x5_design("CGJ")
        beg = build_canonical_2x5_design("BEG")
        ch = build_canonical_2x5_design("CH")
        dg = build_canonical_2x5_design("DG")
        plan = AuditPlan(plan_id="plan-compare")

        delta_cgj = compute_design_delta(cg, cgj, plan)
        assert len(delta_cgj.outgoing_lost_ids) == 0
        assert len(delta_cgj.outgoing_gained_ids) == 11
        assert len(delta_cgj.joint_lost_ids) == 0
        assert len(delta_cgj.joint_gained_ids) == 58
        assert delta_cgj.accepted_under_floors is True

        delta_beg = compute_design_delta(cg, beg, plan)
        assert len(delta_beg.outgoing_lost_ids) == 10
        assert len(delta_beg.outgoing_gained_ids) == 13
        assert len(delta_beg.joint_lost_ids) == 4
        assert len(delta_beg.joint_gained_ids) == 70
        assert "evt-C" in delta_beg.outgoing_lost_ids
        assert delta_beg.accepted_under_floors is True

        delta_ch = compute_design_delta(cg, ch, plan)
        assert delta_ch.accepted_under_floors is False
        assert any("pair" in r.lower() for r in delta_ch.rejection_reasons)

        delta_dg = compute_design_delta(cg, dg, plan)
        assert delta_dg.accepted_under_floors is False
        assert any("outgoing" in r.lower() for r in delta_dg.rejection_reasons)


class TestRobustnessTriageAndValidation:
    def test_rotating_failure_matrix_2_3_worst_0_3_stable_and_monotonicity_report_p13_p22(
        self,
    ) -> None:
        # Offset A: [1, 1, 0], Offset B: [0, 1, 1], Offset C: [1, 0, 1]
        matrix = {
            "off-A": [1, 1, 0],
            "off-B": [0, 1, 1],
            "off-C": [1, 0, 1],
        }
        metrics = compute_robustness_from_matrix(
            matrix, weights=[1.0, 1.0, 1.0], nominal_id="off-A"
        )
        assert metrics.mean == pytest.approx(2 / 3)
        assert metrics.worst == pytest.approx(2 / 3)
        assert metrics.stable == pytest.approx(0.0)
        assert metrics.nominal == pytest.approx(2 / 3)

        # Identical scenarios -> identical stable & mean; adding a scenario never increases stable
        m_one = compute_robustness_from_matrix(
            {"s1": [1, 1, 0], "s2": [1, 1, 0]}, weights=[1.0, 1.0, 1.0]
        )
        assert m_one.stable == pytest.approx(m_one.mean)
        m_added = compute_robustness_from_matrix(
            {"s1": [1, 1, 0], "s2": [1, 1, 0], "s3": [0, 1, 1]},
            weights=[1.0, 1.0, 1.0],
        )
        assert m_added.stable <= m_one.stable

    def test_joint_uncertainty_triage_detects_paired_substitutes_report_p7(self) -> None:
        # 1x2 strip (A, B): Cell A has confirmed NAME, STRENGTH, BATCH + TWO uncertain EXPIRY substitutes,
        # plus Cell B has confirmed packet + one redundant uncertain EXPIRY in B!
        geom = build_grid_geometry(rows=1, cols=2)
        base_instances = [
            # Confirmed NAME, STRENGTH, BATCH in A
            Instance(
                instance_id="a-n",
                type=FieldType.NAME,
                raw="DRUG",
                approved_value_ref="DRUG",
                polygon=_rect(2, 2, 18, 5),
                review_state=ReviewState.CONFIRMED,
            ),
            Instance(
                instance_id="a-s",
                type=FieldType.STRENGTH,
                raw="10 mg",
                approved_value_ref="10 mg",
                polygon=_rect(2, 6, 18, 9),
                review_state=ReviewState.CONFIRMED,
            ),
            Instance(
                instance_id="a-b",
                type=FieldType.BATCH,
                raw="LOT 1",
                approved_value_ref="LOT 1",
                polygon=_rect(2, 10, 18, 13),
                review_state=ReviewState.CONFIRMED,
            ),
            # Two uncertain EXPIRY marks in A (losing EITHER alone leaves the other if both could be valid;
            # joint enumeration detects that resolving them changes Cell A!)
            Instance(
                instance_id="a-exp-unc-1",
                type=FieldType.EXPIRY,
                raw=None,
                polygon=_rect(2, 14, 9, 17),
                observation_state=ObservationState.UNREADABLE,
                review_state=ReviewState.UNREVIEWED,
                issue="glare 1",
            ),
            Instance(
                instance_id="a-exp-unc-2",
                type=FieldType.EXPIRY,
                raw=None,
                polygon=_rect(10, 14, 18, 17),
                observation_state=ObservationState.UNREADABLE,
                review_state=ReviewState.UNREVIEWED,
                issue="glare 2",
            ),
            # Full confirmed packet in B + one completely redundant uncertain EXPIRY in B
            Instance(
                instance_id="b-n",
                type=FieldType.NAME,
                raw="DRUG",
                approved_value_ref="DRUG",
                polygon=_rect(22, 2, 38, 5),
                review_state=ReviewState.CONFIRMED,
            ),
            Instance(
                instance_id="b-s",
                type=FieldType.STRENGTH,
                raw="10 mg",
                approved_value_ref="10 mg",
                polygon=_rect(22, 6, 38, 9),
                review_state=ReviewState.CONFIRMED,
            ),
            Instance(
                instance_id="b-b",
                type=FieldType.BATCH,
                raw="LOT 1",
                approved_value_ref="LOT 1",
                polygon=_rect(22, 10, 38, 13),
                review_state=ReviewState.CONFIRMED,
            ),
            Instance(
                instance_id="b-e-confirmed",
                type=FieldType.EXPIRY,
                raw="EXP 12/28",
                approved_value_ref="EXP 12/28",
                polygon=_rect(22, 14, 30, 17),
                review_state=ReviewState.CONFIRMED,
            ),
            Instance(
                instance_id="b-e-redundant-unc",
                type=FieldType.EXPIRY,
                raw=None,
                polygon=_rect(31, 14, 38, 17),
                observation_state=ObservationState.UNREADABLE,
                review_state=ReviewState.UNREVIEWED,
                issue="redundant interior glare",
            ),
        ]

        triage = compute_triage_queue(
            geometry=geom,
            instances=base_instances,
            scenarios=[JointScenario(scenario_id="nominal", is_nominal=True)],
            required_fields=list(FieldType),
        )
        by_id = {t.instance_id: t for t in triage}
        # Both uncertain substitutes in A affect joint outcome and rank BEFORE redundant B mark!
        assert by_id["a-exp-unc-1"].changed_joint_events > 0
        assert by_id["a-exp-unc-2"].changed_joint_events > 0
        assert by_id["b-e-redundant-unc"].changed_joint_events == 0
        assert by_id["a-exp-unc-1"].priority_rank < by_id["b-e-redundant-unc"].priority_rank
        assert by_id["a-exp-unc-2"].priority_rank < by_id["b-e-redundant-unc"].priority_rank

    def test_validate_design_evidence_gating_and_contradiction_blockers_report_p23_p30(
        self,
    ) -> None:
        cg = build_canonical_2x5_design("CG")
        photo_rev = cg.revision.derive(
            unit="normalized",
            scale_evidence="uncalibrated_photo",
            evidence_level=EvidenceLevel.PHOTO_AUDIT,
        )
        photo_geom = cg.geometry.model_copy(update={"unit": "normalized"})
        v_photo = validate_design(
            ValidateRequest(
                revision=photo_rev,
                geometry=photo_geom,
                instances=cg.instances,
                process_profile=None,
            )
        )
        assert v_photo.valid is True
        assert v_photo.allowed_evidence_level == EvidenceLevel.PHOTO_AUDIT
        assert "optimize_process" not in v_photo.permitted_operations
        assert "optimize_process" in v_photo.withheld_reasons

        # Conflicting lot -> valid=False with blocker
        bad_inst = cg.instances[0].model_copy(
            update={"instance_id": "bad-name", "approved_value_ref": "OTHER_DRUG"}
        )
        v_bad = validate_design(
            ValidateRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=[*cg.instances, bad_inst],
                process_profile=cg.process_profile,
            )
        )
        assert v_bad.valid is False
        assert len(v_bad.blockers) >= 1


class TestSequentialReplayAndReachability:
    def test_report_p12_exact_four_step_trace_cg_and_ch(self) -> None:
        cg = build_canonical_2x5_design("CG")
        ch = build_canonical_2x5_design("CH")
        plan = AuditPlan(plan_id="plan-replay")

        trace = ReplayTraceSpec(
            trace_id="report-p12",
            steps=[
                ReplayStepSpec(
                    parent_component_cells=list("ABCDEFGHIJ"), outgoing_cells=list("ABC")
                ),
                ReplayStepSpec(parent_component_cells=list("DEFGHIJ"), outgoing_cells=list("FG")),
                ReplayStepSpec(parent_component_cells=list("DEHIJ"), outgoing_cells=list("DEIJ")),
                ReplayStepSpec(parent_component_cells=["H"], outgoing_cells=["H"]),
            ],
        )

        res_cg = run_replay(
            ReplayRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                plan=plan,
                traces=[trace],
            )
        ).results[0]
        assert [s.outgoing_complete for s in res_cg.steps] == [True, True, False, False]
        assert [s.incomplete_stock_units for s in res_cg.steps] == [0, 5, 1, 0]
        assert res_cg.complete_issues == 2
        assert res_cg.total_issues == 4
        assert res_cg.joint_proper_splits == 1
        assert res_cg.total_proper_splits == 3
        assert res_cg.first_stock_failure_step == 2
        # Peak is 5 — NEVER sum 5 + 1 = 6 (double-counting H)!
        assert res_cg.peak_incomplete_stock_units == 5
        assert res_cg.first_blocked_request_step is None

        # On CH: step 2 outgoing FG fails, while H keeps stock complete through step 3!
        res_ch = run_replay(
            ReplayRequest(
                revision=ch.revision,
                geometry=ch.geometry,
                instances=ch.instances,
                plan=plan,
                traces=[trace],
            )
        ).results[0]
        assert [s.outgoing_complete for s in res_ch.steps] == [True, False, False, True]
        assert res_ch.steps[1].stock_complete is True
        assert res_ch.steps[2].stock_complete is True

    def test_request_larger_than_every_stock_component_is_unreachable_report_p22(self) -> None:
        cg = build_canonical_2x5_design("CG")
        # Step 1: CH splits strip into ABFG (4) and DEIJ (4) -> total 8 stock units, max component size = 4!
        # Step 2: Requesting 5 connected units cannot be satisfied by either 4-pocket component!
        summary = evaluate_quantity_sequence(
            geometry=cg.geometry,
            instances=cg.instances,
            quantities=[2, 5, 3],
            forced_first_outgoing=["C", "H"],
        )
        assert summary.reachable is False
        assert summary.first_blocked_step == 2

        # Frozen benchmark traces [2, 3, 5] and [3, 3, 4] on intact 2x5 are reachable and satisfy worst <= best
        for quantities in ([2, 3, 5], [3, 3, 4], [5, 2, 2, 1]):
            q_res = evaluate_quantity_sequence(
                geometry=cg.geometry,
                instances=cg.instances,
                quantities=quantities,
            )
            assert q_res.reachable is True
            assert 0 <= q_res.worst_complete_issues <= q_res.best_complete_issues <= len(quantities)
