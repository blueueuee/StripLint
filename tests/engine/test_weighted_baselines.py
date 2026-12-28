"""Tests for exact weighted baseline floor consistency across audit, solver, and verifier."""

from __future__ import annotations

import math

import pytest

from backend.engine.audit import (
    compute_design_delta,
    compute_robustness_from_matrix,
    exact_weighted_score,
    run_audit,
)
from backend.engine.solver import _rational_weights_to_reduced_ints, run_optimize
from backend.engine.topology import enumerate_connected_events
from backend.engine.verifier import VerificationDiscrepancyError, verify_candidate_independently
from shared.schemas import (
    AuditPlan,
    AuditRequest,
    BaselineFloors,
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
