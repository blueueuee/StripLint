"""Tests for exact weighted baseline floor consistency across audit, solver, and verifier."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest

from backend.engine.audit import (
    compute_design_delta,
    compute_robustness_from_matrix,
    exact_weighted_score,
    resolve_primary_events_and_weights,
    run_audit,
)
from backend.engine.solver import _rational_weights_to_reduced_ints, run_budget, run_optimize
from backend.engine.topology import (
    enumerate_connected_events,
    filter_connected_stock,
    sample_events_stratified,
)
from backend.engine.verifier import VerificationDiscrepancyError, verify_candidate_independently
from shared.schemas import (
    AuditPlan,
    AuditRequest,
    BaselineFloors,
    BudgetRequest,
    ExecutionMode,
    FieldType,
    ObjectiveMode,
    OptimizeRequest,
    PopulationProfile,
    SolverProofStatus,
    WorkloadLimits,
)
from shared.schemas.fixtures.builder import build_canonical_2x5_design


class TestWeightedBaselineConsistency:
    def test_uniform_weights_reduce_identically_to_unweighted_counts(self) -> None:
        cg = build_canonical_2x5_design("CG")
        dg = build_canonical_2x5_design("DG")
        ch = build_canonical_2x5_design("CH")
        assert cg.process_profile is not None and dg.process_profile is not None

        plan_default = AuditPlan(plan_id="p-unif-default")
        events = enumerate_connected_events(cg.geometry)
        plan_explicit_ones = AuditPlan(
            plan_id="p-unif-ones",
            event_weights={e.event_id: 1.0 for e in events},
        )

        # DG loses outgoing (238 < 247) under both default and explicit 1.0 weights
        d_def = compute_design_delta(cg, dg, plan_default)
        d_ones = compute_design_delta(cg, dg, plan_explicit_ones)
        assert d_def.accepted_under_floors is False
        assert d_ones.accepted_under_floors is False

        with pytest.raises(VerificationDiscrepancyError, match="outgoing"):
            verify_candidate_independently(
                geometry=dg.geometry,
                selected_instances=dg.instances,
                process_profile=dg.process_profile,
                plan=plan_explicit_ones,
                baseline_instances=cg.instances,
            )

        # CH drops pairs (5 < 6) under uniform weights
        assert compute_design_delta(cg, ch, plan_explicit_ones).accepted_under_floors is False

    def test_equal_weighted_score_with_lower_unweighted_count_is_accepted(self) -> None:
        cg = build_canonical_2x5_design("CG")
        dg = build_canonical_2x5_design("DG")
        assert cg.process_profile is not None and dg.process_profile is not None

        # On 2x5, CG has 247 outgoing, DG has 238 outgoing (-9 net unweighted),
        # and DG gains evt-D (passes outgoing on DG, fails on CG) while matching
        # singletons (2==2), pairs (6==6), and beating joint (50 > 48).
        # Setting w(evt-D) = 10.0 (+9.0 net weight) makes DG's weighted outgoing
        # EXACTLY EQUAL to CG's weighted outgoing despite 238 < 247 unweighted!
        events = enumerate_connected_events(cg.geometry)
        plan = AuditPlan(
            plan_id="p-equal-weighted",
            event_weights={"evt-D": 10.0},
            baseline_floors=BaselineFloors(
                protect_outgoing_overall=True,
                protect_singletons=True,
                protect_pairs=True,
                protect_batch_and_expiry=False,
                protect_joint=True,
            ),
        )

        delta = compute_design_delta(cg, dg, plan, events=events)
        assert delta.accepted_under_floors is True, delta.rejection_reasons

        # Independent verifier MUST accept equal weighted score too
        verify_candidate_independently(
            geometry=dg.geometry,
            selected_instances=dg.instances,
            process_profile=dg.process_profile,
            plan=plan,
            baseline_instances=cg.instances,
            events=events,
        )

    def test_higher_weighted_score_with_lower_unweighted_count_accepted_across_solver_delta_and_verifier(
        self,
    ) -> None:
        cg = build_canonical_2x5_design("CG")
        dg = build_canonical_2x5_design("DG")
        assert cg.process_profile is not None and dg.process_profile is not None

        # Give high-priority weight w=100.0 to evt-D (gained by DG, lost by CG):
        # DG now has MUCH HIGHER weighted outgoing (+91.0) AND higher weighted joint,
        # despite 238 < 247 unweighted outgoing!
        plan = AuditPlan(
            plan_id="p-high-prio-d",
            event_weights={"evt-D": 100.0},
            objective_mode=ObjectiveMode.STABLE_JOINT,
            baseline_floors=BaselineFloors(
                protect_outgoing_overall=True,
                protect_singletons=True,
                protect_pairs=True,
                protect_batch_and_expiry=False,
                protect_joint=True,
            ),
        )

        delta = compute_design_delta(cg, dg, plan)
        assert delta.accepted_under_floors is True, delta.rejection_reasons

        verify_candidate_independently(
            geometry=dg.geometry,
            selected_instances=dg.instances,
            process_profile=dg.process_profile,
            plan=plan,
            baseline_instances=cg.instances,
        )

        # Full CP-SAT optimize from CG baseline with high-priority weights MUST succeed & verify!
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
                allow_relocation=True,
            )
        )
        assert opt.solver_status == SolverProofStatus.OPTIMAL
        assert opt.independent_check_passed is True
        assert opt.delta is not None and opt.delta.accepted_under_floors is True

    def test_lower_weighted_score_with_higher_unweighted_count_rejected_by_all_three(self) -> None:
        cg = build_canonical_2x5_design("CG")
        dg = build_canonical_2x5_design("DG")
        assert cg.process_profile is not None and dg.process_profile is not None

        # 1. Outgoing case: baseline=DG (238 out), candidate=CG (247 out, +9 unweighted).
        #    Give w(evt-D) = 100.0 -> CG has LOWER weighted outgoing despite higher unweighted count!
        plan_out = AuditPlan(
            plan_id="p-lower-w-out",
            event_weights={"evt-D": 100.0},
            baseline_floors=BaselineFloors(
                protect_outgoing_overall=True,
                protect_singletons=True,
                protect_pairs=True,
                protect_batch_and_expiry=False,
                protect_joint=False,
            ),
        )
        delta_out = compute_design_delta(dg, cg, plan_out)
        assert delta_out.accepted_under_floors is False
        assert any("outgoing" in r.lower() for r in delta_out.rejection_reasons)

        with pytest.raises(VerificationDiscrepancyError, match="outgoing"):
            verify_candidate_independently(
                geometry=cg.geometry,
                selected_instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan_out,
                baseline_instances=dg.instances,
            )

        # 2. Joint case: baseline=CG (48 joint), candidate=DG (50 joint, +2 unweighted).
        #    Give w(evt-C) = 100.0 (connected singleton event: passes joint on CG, fails on DG) ->
        #    DG has LOWER weighted joint despite 50 > 48 unweighted joint!
        plan_joint = AuditPlan(
            plan_id="p-lower-w-joint",
            event_weights={"evt-C": 100.0},
            baseline_floors=BaselineFloors(
                protect_outgoing_overall=False,
                protect_singletons=True,
                protect_pairs=True,
                protect_batch_and_expiry=False,
                protect_joint=True,
            ),
        )
        delta_j = compute_design_delta(cg, dg, plan_joint)
        assert "evt-C" in delta_j.joint_lost_ids
        assert delta_j.accepted_under_floors is False
        assert any("joint" in r.lower() for r in delta_j.rejection_reasons)

        with pytest.raises(VerificationDiscrepancyError, match="joint"):
            verify_candidate_independently(
                geometry=dg.geometry,
                selected_instances=dg.instances,
                process_profile=dg.process_profile,
                plan=plan_joint,
                baseline_instances=cg.instances,
            )

        # 3. CP-SAT optimize from CG baseline with w(evt-CG)=100.0 MUST NOT regress weighted joint
        aud_j = run_audit(
            AuditRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan_joint,
            )
        )
        opt_j = run_optimize(
            OptimizeRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan_joint,
                audit_digest=aud_j.bundle.bundle_digest,
                allow_relocation=True,
            )
        )
        assert opt_j.solver_status == SolverProofStatus.OPTIMAL
        assert opt_j.independent_check_passed is True
        # Selected candidate must keep evt-CG or beat its 100.0 weighted joint floor
        assert opt_j.delta is not None and opt_j.delta.accepted_under_floors is True

    def test_zero_weight_events_supported_alongside_positive_weights(self) -> None:
        cg = build_canonical_2x5_design("CG")
        dg = build_canonical_2x5_design("DG")
        assert cg.process_profile is not None and dg.process_profile is not None

        # Unit helpers accept w=0.0 alongside positive weights
        assert _rational_weights_to_reduced_ints([0.0, 2.5, 5.0]) == [0, 1, 2]
        rob = compute_robustness_from_matrix({"s": [0, 1, 1]}, weights=[0.0, 1.0, 3.0])
        assert rob.stable == pytest.approx(1.0)

        # Zero out all events lost by DG (leaving positive weight on everything else)
        events = enumerate_connected_events(cg.geometry)
        base_delta = compute_design_delta(cg, dg, AuditPlan(plan_id="p-find-lost"), events=events)
        zero_lost_weights = {eid: 0.0 for eid in base_delta.outgoing_lost_ids}
        plan_zero = AuditPlan(
            plan_id="p-zero-w",
            event_weights=zero_lost_weights,
            baseline_floors=BaselineFloors(
                protect_outgoing_overall=True,
                protect_singletons=True,
                protect_pairs=True,
                protect_batch_and_expiry=False,
                protect_joint=True,
            ),
        )

        # With lost events zero-weighted, DG no longer regresses weighted outgoing!
        d_zero = compute_design_delta(cg, dg, plan_zero, events=events)
        assert d_zero.accepted_under_floors is True

        verify_candidate_independently(
            geometry=dg.geometry,
            selected_instances=dg.instances,
            process_profile=dg.process_profile,
            plan=plan_zero,
            baseline_instances=cg.instances,
            events=events,
        )

        aud_z = run_audit(
            AuditRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan_zero,
            )
        )
        opt_z = run_optimize(
            OptimizeRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan_zero,
                audit_digest=aud_z.bundle.bundle_digest,
            )
        )
        assert opt_z.solver_status == SolverProofStatus.OPTIMAL
        assert opt_z.independent_check_passed is True

    def test_invalid_weights_rejected_everywhere(self) -> None:
        cg = build_canonical_2x5_design("CG")
        events = enumerate_connected_events(cg.geometry)

        for bad_vec in (
            [-1.0, 1.0],
            [math.nan, 1.0],
            [math.inf, 1.0],
            [-math.inf, 1.0],
            [0.0, 0.0],
        ):
            with pytest.raises(ValueError, match="weight"):
                compute_robustness_from_matrix({"s": [1, 0]}, weights=bad_vec)
            with pytest.raises(ValueError, match="weight"):
                _rational_weights_to_reduced_ints(bad_vec)

        # All-zero weights across an AuditPlan MUST raise ValueError
        all_zero_plan = AuditPlan(
            plan_id="p-all-zero",
            event_weights={e.event_id: 0.0 for e in events},
        )
        with pytest.raises(ValueError, match="weight"):
            run_audit(
                AuditRequest(
                    revision=cg.revision,
                    geometry=cg.geometry,
                    instances=cg.instances,
                    plan=all_zero_plan,
                )
            )
        with pytest.raises(ValueError, match="weight"):
            exact_weighted_score(events[:2], [0.0, 0.0], {events[0].event_id: True})

        # Negative / NaN / inf in AuditPlan.event_weights MUST raise ValueError
        for bad_val in (-0.1, math.nan, math.inf):
            bad_plan = AuditPlan(plan_id="p-bad", event_weights={"evt-C": bad_val})
            with pytest.raises(ValueError, match="weight"):
                run_audit(
                    AuditRequest(
                        revision=cg.revision,
                        geometry=cg.geometry,
                        instances=cg.instances,
                        plan=bad_plan,
                    )
                )

    def test_sampled_mode_with_horvitz_thompson_nonuniform_weights(self) -> None:
        cg = build_canonical_2x5_design("CG")
        assert cg.process_profile is not None

        plan_sampled = AuditPlan(
            plan_id="p-sampled-ht",
            execution_mode=ExecutionMode.SAMPLED,
            sampling_size=30,
            sampling_seed=123,
            limits=WorkloadLimits(max_cells_exhaustive=5),
        )
        aud = run_audit(
            AuditRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan_sampled,
            )
        )
        assert aud.bundle.population_summary[PopulationProfile.ALL_CONNECTED].sampled is True

        opt = run_optimize(
            OptimizeRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan_sampled,
                audit_digest=aud.bundle.bundle_digest,
                allow_relocation=True,
            )
        )
        assert opt.solver_status == SolverProofStatus.OPTIMAL
        assert opt.independent_check_passed is True
        assert opt.delta is not None and opt.delta.accepted_under_floors is True

    def test_existing_baseline_protections_remain_enforced_with_nonuniform_weights(self) -> None:
        cg = build_canonical_2x5_design("CG")
        ch = build_canonical_2x5_design("CH")
        dg = build_canonical_2x5_design("DG")
        assert cg.process_profile is not None and ch.process_profile is not None
        assert dg.process_profile is not None

        # 1. protect_pairs still rejects CH (5 < 6) even when evt-CH gets w=100.0
        plan_pairs = AuditPlan(
            plan_id="p-prot-pairs",
            event_weights={"evt-CH": 100.0},
            baseline_floors=BaselineFloors(protect_pairs=True),
        )
        assert compute_design_delta(cg, ch, plan_pairs).accepted_under_floors is False
        with pytest.raises(VerificationDiscrepancyError, match="pair"):
            verify_candidate_independently(
                geometry=ch.geometry,
                selected_instances=ch.instances,
                process_profile=ch.process_profile,
                plan=plan_pairs,
                baseline_instances=cg.instances,
            )

        # 2. pin_prior_successes still rejects DG losing evt-C even when w(evt-D)=100.0
        plan_pin = AuditPlan(
            plan_id="p-prot-pin",
            event_weights={"evt-D": 100.0},
            baseline_floors=BaselineFloors(
                protect_outgoing_overall=True,
                protect_joint=True,
                pin_prior_successes=True,
            ),
        )
        assert compute_design_delta(cg, dg, plan_pin).accepted_under_floors is False
        with pytest.raises(VerificationDiscrepancyError, match="pinned"):
            verify_candidate_independently(
                geometry=dg.geometry,
                selected_instances=dg.instances,
                process_profile=dg.process_profile,
                plan=plan_pin,
                baseline_instances=cg.instances,
            )

        # 3. protect_singletons & protect_batch_and_expiry remain enforced in CP-SAT
        plan_full = AuditPlan(
            plan_id="p-prot-all",
            event_weights={"evt-CH": 5.0, "evt-FG": 2.5},
            baseline_floors=BaselineFloors(
                protect_outgoing_overall=True,
                protect_singletons=True,
                protect_pairs=True,
                protect_batch_and_expiry=True,
                protect_joint=True,
            ),
        )
        aud = run_audit(
            AuditRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan_full,
            )
        )
        opt = run_optimize(
            OptimizeRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan_full,
                audit_digest=aud.bundle.bundle_digest,
                allow_relocation=True,
            )
        )
        assert opt.solver_status == SolverProofStatus.OPTIMAL
        assert opt.independent_check_passed is True
        assert opt.bundle is not None
        s_opt = opt.bundle.population_summary[PopulationProfile.ALL_CONNECTED]
        assert (s_opt.singleton_successes or 0) >= 2
        assert (s_opt.pair_successes or 0) >= 6
        assert FieldType.BATCH in plan_full.required_fields
        assert FieldType.EXPIRY in plan_full.required_fields

    def test_coprime_large_denominator_weights_stay_int64_safe_in_cpsat(self) -> None:
        cg = build_canonical_2x5_design("CG")
        assert cg.process_profile is not None

        coprime_weights = {
            "evt-A": 1.0 / 999983.0,
            "evt-B": 1.0 / 999979.0,
            "evt-C": 1.0 / 999961.0,
            "evt-D": 100.0,
        }
        w_ints = _rational_weights_to_reduced_ints(list(coprime_weights.values()))
        assert sum(w_ints) <= 10**12

        plan = AuditPlan(plan_id="p-coprime", event_weights=coprime_weights)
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

    def test_compute_design_delta_honors_connected_stock_population_matching_verifier(self) -> None:
        cg = build_canonical_2x5_design("CG")
        dg = build_canonical_2x5_design("DG")
        assert dg.process_profile is not None

        # evt-CH splits stock into 2 components (NOT in CONNECTED_STOCK); evt-D IS in CONNECTED_STOCK.
        # Both compute_design_delta and verify_candidate_independently MUST evaluate the same 90 events.
        plan = AuditPlan(
            plan_id="p-conn-stock-delta",
            populations=[PopulationProfile.CONNECTED_STOCK],
            event_weights={"evt-CH": 1000.0, "evt-D": 50.0},
            baseline_floors=BaselineFloors(
                protect_outgoing_overall=True,
                protect_singletons=False,
                protect_pairs=False,
                protect_batch_and_expiry=False,
                protect_joint=False,
            ),
        )
        verify_candidate_independently(
            geometry=dg.geometry,
            selected_instances=dg.instances,
            process_profile=dg.process_profile,
            plan=plan,
            baseline_instances=cg.instances,
        )
        delta = compute_design_delta(cg, dg, plan)
        assert delta.accepted_under_floors is True, delta.rejection_reasons


class TestSampledCustomEventWeightsComposition:
    """Section 7: exact Horvitz-Thompson composition w_tilde_e = s.weight * v_e under SAMPLED."""

    @staticmethod
    def _exact_ht_ratio(
        strat: list[object],
        event_weights: dict[str, float],
        passing_ids: set[str],
    ) -> Fraction:
        total = Fraction(0)
        passed = Fraction(0)
        for item in strat:
            eid = item.event.event_id  # type: ignore[attr-defined]
            sw = Fraction(str(float(item.weight)))  # type: ignore[attr-defined]
            ve = Fraction(str(float(event_weights.get(eid, 1.0))))
            w_tilde = sw * ve
            total += w_tilde
            if eid in passing_ids:
                passed += w_tilde
        assert total > 0
        return passed / total

    def test_uniform_sampled_reproduces_ht_weights_and_canonical_oracle_counts(self) -> None:
        cg = build_canonical_2x5_design("CG")
        assert cg.process_profile is not None
        all_events = enumerate_connected_events(cg.geometry)
        assert len(all_events) == 274

        plan_default = AuditPlan(
            plan_id="p-samp-unif-def",
            execution_mode=ExecutionMode.SAMPLED,
            sampling_size=40,
            sampling_seed=19,
            limits=WorkloadLimits(max_cells_exhaustive=5),
        )
        plan_ones = AuditPlan(
            plan_id="p-samp-unif-ones",
            execution_mode=ExecutionMode.SAMPLED,
            sampling_size=40,
            sampling_seed=19,
            event_weights={e.event_id: 1.0 for e in all_events},
            limits=WorkloadLimits(max_cells_exhaustive=5),
        )

        ev_d, w_d, samp_d = resolve_primary_events_and_weights(cg.geometry, plan_default)
        ev_1, w_1, samp_1 = resolve_primary_events_and_weights(cg.geometry, plan_ones)
        assert samp_d is True and samp_1 is True
        assert [e.event_id for e in ev_d] == [e.event_id for e in ev_1]
        assert w_d == pytest.approx(w_1)

        strat = sample_events_stratified(all_events, target_sample_size=40, seed=19)
        assert w_d == pytest.approx([s.weight for s in strat])

        aud_d = run_audit(
            AuditRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan_default,
            )
        )
        aud_1 = run_audit(
            AuditRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan_ones,
            )
        )
        s_d = aud_d.bundle.population_summary[PopulationProfile.ALL_CONNECTED]
        s_1 = aud_1.bundle.population_summary[PopulationProfile.ALL_CONNECTED]
        assert s_d.sampled is True and s_1.sampled is True
        assert s_d.outgoing_metrics.stable == pytest.approx(s_1.outgoing_metrics.stable)
        assert s_d.joint_metrics.stable == pytest.approx(s_1.joint_metrics.stable)

        # Canonical exhaustive oracle remains intact (247/274 out, 48/274 joint)
        aud_ex = run_audit(
            AuditRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=AuditPlan(plan_id="p-oracle"),
            )
        )
        s_ex = aud_ex.bundle.population_summary[PopulationProfile.ALL_CONNECTED]
        assert (s_ex.total_events, s_ex.outgoing_successes, s_ex.joint_successes) == (274, 247, 48)

    def test_sampled_custom_weights_exact_ht_agreement_across_audit_delta_optimize_budget_verifier(
        self,
    ) -> None:
        cg = build_canonical_2x5_design("CG")
        dg = build_canonical_2x5_design("DG")
        assert cg.process_profile is not None and dg.process_profile is not None

        all_events = enumerate_connected_events(cg.geometry)
        strat_all = sample_events_stratified(all_events, target_sample_size=45, seed=77)
        conn_stock = filter_connected_stock(all_events)
        strat_cs = sample_events_stratified(conn_stock, target_sample_size=45, seed=77)

        # Mix of zero weight, fractional weight, and high-priority weight on sampled events
        custom_weights: dict[str, float] = {
            "evt-A": 0.0,
            "evt-C": 7.5,
            "evt-D": 25.0,
            strat_all[-1].event.event_id: 3.25,
            strat_all[-2].event.event_id: 0.5,
        }
        plan = AuditPlan(
            plan_id="p-samp-custom-ht",
            execution_mode=ExecutionMode.SAMPLED,
            sampling_size=45,
            sampling_seed=77,
            populations=[PopulationProfile.ALL_CONNECTED, PopulationProfile.CONNECTED_STOCK],
            event_weights=custom_weights,
            limits=WorkloadLimits(max_cells_exhaustive=5),
        )

        # Ensure at least one custom-weighted event has non-unit HT expansion weight s.weight > 1.0
        assert any(s.weight > 1.0 and s.event.event_id in custom_weights for s in strat_all)
        # 1. Helper resolves exact composed weights s.weight * v_e
        ev_list, composed_w, is_sampled = resolve_primary_events_and_weights(cg.geometry, plan)
        assert is_sampled is True
        assert [e.event_id for e in ev_list] == [s.event.event_id for s in strat_all]
        expected_w = [s.weight * custom_weights.get(s.event.event_id, 1.0) for s in strat_all]
        assert composed_w == pytest.approx(expected_w, rel=1e-12)

        # 2. run_audit matches independent exact Fraction HT ratio on BOTH sampled populations
        aud_cg = run_audit(
            AuditRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan,
            )
        )
        # Obtain ground-truth passing event IDs on CG using exact exhaustive evaluation
        aud_cg_ref = compute_design_delta(cg, cg, AuditPlan(plan_id="p-id"), events=all_events)
        assert aud_cg_ref.accepted_under_floors is True
        from backend.engine.audit import _PieceEvaluatorCache

        cache_cg = _PieceEvaluatorCache(
            cg.geometry,
            cg.instances,
            plan.joint_scenarios,
            plan.required_fields,
            cg.process_profile,
        )
        cg_out_pass = {
            e.event_id
            for e in all_events
            if cache_cg.eval_event(plan.joint_scenarios[0].scenario_id, e).outgoing_passes
        }
        cg_joint_pass = {
            e.event_id
            for e in all_events
            if cache_cg.eval_event(plan.joint_scenarios[0].scenario_id, e).joint_passes
        }

        expected_all_out = self._exact_ht_ratio(strat_all, custom_weights, cg_out_pass)
        expected_all_joint = self._exact_ht_ratio(strat_all, custom_weights, cg_joint_pass)
        expected_cs_out = self._exact_ht_ratio(strat_cs, custom_weights, cg_out_pass)
        expected_cs_joint = self._exact_ht_ratio(strat_cs, custom_weights, cg_joint_pass)

        sum_all = aud_cg.bundle.population_summary[PopulationProfile.ALL_CONNECTED]
        sum_cs = aud_cg.bundle.population_summary[PopulationProfile.CONNECTED_STOCK]
        assert sum_all.sampled is True and sum_cs.sampled is True
        assert sum_all.outgoing_metrics.stable == pytest.approx(float(expected_all_out), rel=1e-12)
        assert sum_all.joint_metrics.stable == pytest.approx(float(expected_all_joint), rel=1e-12)
        assert sum_cs.outgoing_metrics.stable == pytest.approx(float(expected_cs_out), rel=1e-12)
        assert sum_cs.joint_metrics.stable == pytest.approx(float(expected_cs_joint), rel=1e-12)

        # 3. run_optimize + compute_design_delta + independent verifier (without passing events/weights!)
        opt = run_optimize(
            OptimizeRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan,
                audit_digest=aud_cg.bundle.bundle_digest,
                allow_relocation=True,
            )
        )
        assert opt.solver_status == SolverProofStatus.OPTIMAL
        assert opt.independent_check_passed is True
        assert opt.delta is not None and opt.delta.accepted_under_floors is True
        assert opt.selected_instances is not None

        # Independent verifier with events=None, event_weights=None must agree on composed HT weights
        verify_candidate_independently(
            geometry=cg.geometry,
            selected_instances=opt.selected_instances,
            process_profile=cg.process_profile,
            plan=plan,
            baseline_instances=cg.instances,
        )

        # compute_design_delta with events=None, event_weights=None must agree too
        cand_snap = cg.model_copy(update={"instances": list(opt.selected_instances)})
        delta_auto = compute_design_delta(cg, cand_snap, plan)
        assert delta_auto.accepted_under_floors is True

        # 4. run_budget under SAMPLED + custom event_weights succeeds and matches exact HT ratio
        bud = run_budget(
            BudgetRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan,
                audit_digest=aud_cg.bundle.bundle_digest,
                target_joint_fraction=float(expected_all_joint) + 0.05,
                max_extra_copies=1,
                allow_relocation=True,
            )
        )
        assert bud.frontier, bud.diagnostic_message
        assert bud.frontier[0].achieved_joint_fraction >= float(expected_all_joint) + 0.05 - 1e-9

    def test_sampled_counterexample_composed_ht_flips_outgoing_and_joint_floor_verdicts(
        self,
    ) -> None:
        cg = build_canonical_2x5_design("CG")
        dg = build_canonical_2x5_design("DG")
        assert cg.process_profile is not None and dg.process_profile is not None

        # 1. OUTGOING counterexample:
        #    Pin evt-D into the sample so it is always included alongside non-pinned strata (s.weight > 1).
        #    Under SAMPLED with uniform s.weight alone, DG regresses outgoing vs CG.
        #    Giving w(evt-D) = 500.0 (passes on DG, fails on CG) makes DG beat CG under
        #    composed s.weight * v_e — and makes CG regress vs DG!
        plan_out_uncomposed = AuditPlan(
            plan_id="p-ce-out-unif",
            execution_mode=ExecutionMode.SAMPLED,
            sampling_size=40,
            sampling_seed=77,
            limits=WorkloadLimits(max_cells_exhaustive=5),
            baseline_floors=BaselineFloors(
                protect_outgoing_overall=True,
                protect_singletons=False,
                protect_pairs=False,
                protect_batch_and_expiry=False,
                protect_joint=False,
                pinned_event_ids=["evt-D"],
            ),
        )
        assert compute_design_delta(cg, dg, plan_out_uncomposed).accepted_under_floors is False

        plan_out_composed = plan_out_uncomposed.model_copy(
            update={"plan_id": "p-ce-out-comp", "event_weights": {"evt-D": 500.0}}
        )
        # Under composed HT weights, DG MUST be accepted vs CG, and CG MUST be rejected vs DG
        assert compute_design_delta(cg, dg, plan_out_composed).accepted_under_floors is True
        verify_candidate_independently(
            geometry=dg.geometry,
            selected_instances=dg.instances,
            process_profile=dg.process_profile,
            plan=plan_out_composed,
            baseline_instances=cg.instances,
        )
        assert compute_design_delta(dg, cg, plan_out_composed).accepted_under_floors is False
        with pytest.raises(VerificationDiscrepancyError, match="outgoing"):
            verify_candidate_independently(
                geometry=cg.geometry,
                selected_instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan_out_composed,
                baseline_instances=dg.instances,
            )

        # 2. JOINT counterexample:
        #    Pin evt-C (CG-only joint) and evt-D (DG-only joint) alongside non-pinned strata.
        #    Under SAMPLED with uniform s.weight alone (seed=77, size=40), CG beats DG on joint
        #    (59/274 vs 54/274), so cg->dg is rejected and dg->cg is accepted.
        #    Setting w(evt-D) = 500.0 flips BOTH verdicts under composed HT s.weight * v_e:
        #    cg->dg becomes ACCEPTED and dg->cg becomes REJECTED on protect_joint!
        plan_joint_uncomposed = AuditPlan(
            plan_id="p-ce-joint-unif",
            execution_mode=ExecutionMode.SAMPLED,
            sampling_size=40,
            sampling_seed=77,
            limits=WorkloadLimits(max_cells_exhaustive=5),
            baseline_floors=BaselineFloors(
                protect_outgoing_overall=False,
                protect_singletons=False,
                protect_pairs=False,
                protect_batch_and_expiry=False,
                protect_joint=True,
                pinned_event_ids=["evt-C", "evt-D"],
            ),
        )
        assert compute_design_delta(cg, dg, plan_joint_uncomposed).accepted_under_floors is False
        assert compute_design_delta(dg, cg, plan_joint_uncomposed).accepted_under_floors is True

        plan_joint_composed = plan_joint_uncomposed.model_copy(
            update={"plan_id": "p-ce-joint-comp", "event_weights": {"evt-D": 500.0}}
        )
        assert compute_design_delta(cg, dg, plan_joint_composed).accepted_under_floors is True
        verify_candidate_independently(
            geometry=dg.geometry,
            selected_instances=dg.instances,
            process_profile=dg.process_profile,
            plan=plan_joint_composed,
            baseline_instances=cg.instances,
        )
        delta_j_rev = compute_design_delta(dg, cg, plan_joint_composed)
        assert delta_j_rev.accepted_under_floors is False
        assert any("joint" in r.lower() for r in delta_j_rev.rejection_reasons)
        with pytest.raises(VerificationDiscrepancyError, match="joint"):
            verify_candidate_independently(
                geometry=cg.geometry,
                selected_instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan_joint_composed,
                baseline_instances=dg.instances,
            )

    def test_sampled_all_zero_and_invalid_weights_rejected_everywhere(self) -> None:
        cg = build_canonical_2x5_design("CG")
        dg = build_canonical_2x5_design("DG")
        assert cg.process_profile is not None and dg.process_profile is not None

        all_events = enumerate_connected_events(cg.geometry)
        strat = sample_events_stratified(all_events, target_sample_size=30, seed=55)
        sampled_ids = {s.event.event_id for s in strat}

        # Zero out ONLY the sampled events (unsampled events keep default 1.0!) -> MUST raise ValueError!
        plan_sampled_zero = AuditPlan(
            plan_id="p-samp-all-zero",
            execution_mode=ExecutionMode.SAMPLED,
            sampling_size=30,
            sampling_seed=55,
            event_weights={eid: 0.0 for eid in sampled_ids},
            limits=WorkloadLimits(max_cells_exhaustive=5),
        )
        with pytest.raises(ValueError, match="weight"):
            resolve_primary_events_and_weights(cg.geometry, plan_sampled_zero)
        with pytest.raises(ValueError, match="weight"):
            run_audit(
                AuditRequest(
                    revision=cg.revision,
                    geometry=cg.geometry,
                    instances=cg.instances,
                    process_profile=cg.process_profile,
                    plan=plan_sampled_zero,
                )
            )
        with pytest.raises(ValueError, match="weight"):
            compute_design_delta(cg, dg, plan_sampled_zero)
        with pytest.raises(ValueError, match="weight"):
            verify_candidate_independently(
                geometry=dg.geometry,
                selected_instances=dg.instances,
                process_profile=dg.process_profile,
                plan=plan_sampled_zero,
                baseline_instances=cg.instances,
            )

        # Bool / negative / NaN / inf rejected in helpers AND in AuditPlan (via model_construct for bool)
        for bad_val in (-1.0, math.nan, math.inf, -math.inf, True, False):
            with pytest.raises(ValueError, match="weight"):
                compute_robustness_from_matrix({"s": [1, 0]}, weights=[bad_val, 1.0])  # type: ignore[list-item]
            with pytest.raises(ValueError, match="weight"):
                _rational_weights_to_reduced_ints([bad_val, 1.0])  # type: ignore[list-item]
            with pytest.raises(ValueError, match="weight"):
                exact_weighted_score(all_events[:2], [bad_val, 1.0], {})  # type: ignore[list-item]

            bad_plan = plan_sampled_zero.model_copy(update={"event_weights": {"evt-A": bad_val}})
            with pytest.raises(ValueError, match="weight"):
                resolve_primary_events_and_weights(cg.geometry, bad_plan)
            with pytest.raises(ValueError, match="weight"):
                verify_candidate_independently(
                    geometry=dg.geometry,
                    selected_instances=dg.instances,
                    process_profile=dg.process_profile,
                    plan=bad_plan,
                    baseline_instances=cg.instances,
                )

    def test_sampled_seed_reproducibility_and_explicit_delta_override(self) -> None:
        cg = build_canonical_2x5_design("CG")
        dg = build_canonical_2x5_design("DG")
        assert cg.process_profile is not None

        plan_s1 = AuditPlan(
            plan_id="p-seed-1",
            execution_mode=ExecutionMode.SAMPLED,
            sampling_size=35,
            sampling_seed=2026,
            event_weights={"evt-C": 4.0, "evt-D": 9.0},
            limits=WorkloadLimits(max_cells_exhaustive=5),
        )
        plan_s2 = plan_s1.model_copy(update={"plan_id": "p-seed-2", "sampling_seed": 2027})

        ev1a, w1a, _ = resolve_primary_events_and_weights(cg.geometry, plan_s1)
        ev1b, w1b, _ = resolve_primary_events_and_weights(cg.geometry, plan_s1)
        ev2, _, _ = resolve_primary_events_and_weights(cg.geometry, plan_s2)

        assert [e.event_id for e in ev1a] == [e.event_id for e in ev1b]
        assert w1a == w1b
        assert [e.event_id for e in ev1a] != [e.event_id for e in ev2]

        aud1a = run_audit(
            AuditRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan_s1,
            )
        )
        aud1b = run_audit(
            AuditRequest(
                revision=cg.revision,
                geometry=cg.geometry,
                instances=cg.instances,
                process_profile=cg.process_profile,
                plan=plan_s1,
            )
        )
        assert aud1a.event_manifest_digest == aud1b.event_manifest_digest
        assert (
            aud1a.bundle.population_summary[PopulationProfile.ALL_CONNECTED].joint_metrics
            == aud1b.bundle.population_summary[PopulationProfile.ALL_CONNECTED].joint_metrics
        )

        # Explicit event_weights override when events=None is preserved by compute_design_delta
        plan_override = AuditPlan(
            plan_id="p-override",
            baseline_floors=BaselineFloors(
                protect_outgoing_overall=True,
                protect_singletons=False,
                protect_pairs=False,
                protect_batch_and_expiry=False,
                protect_joint=False,
            ),
        )
        all_ev = enumerate_connected_events(cg.geometry)
        explicit_w = [100.0 if e.event_id == "evt-D" else 1.0 for e in all_ev]
        d_ovr = compute_design_delta(cg, dg, plan_override, event_weights=explicit_w)
        assert d_ovr.accepted_under_floors is True
