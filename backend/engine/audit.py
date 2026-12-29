from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from fractions import Fraction

from backend.engine.containment import (
    build_retained_polygon,
    check_master_consistency,
    evaluate_component,
    realize_instances_for_scenario,
)
from backend.engine.topology import (
    SeparationEventSpec,
    enumerate_connected_events,
    enumerate_rectangular_events,
    filter_connected_stock,
    route_execution_mode,
    sample_events_stratified,
)
from backend.engine.validate import _ALL_POSSIBLE_OPS
from shared.schemas import (
    AuditPlan,
    AuditRequest,
    AuditResponse,
    ComponentOutcome,
    ComponentRole,
    DesignDelta,
    DesignSnapshot,
    EventOutcome,
    ExecutionMode,
    ExportRestrictions,
    FieldOutcomeState,
    FieldType,
    InputDigests,
    Instance,
    JointScenario,
    ObservationState,
    PopulationProfile,
    PopulationSummary,
    ProcessProfile,
    ResultBundle,
    ReviewState,
    RobustnessMetrics,
    StripGeometry,
    TriageItem,
    allowed_operations,
    compute_canonical_digest,
)


def _validate_nonnegative_weights(weights: Sequence[float]) -> tuple[list[Fraction], Fraction]:
    """Validate finite non-negative weights with strictly positive total and return exact Fractions."""
    if not weights:
        raise ValueError("Event weights must be non-empty")
    fracs: list[Fraction] = []
    for w in weights:
        if isinstance(w, bool) or not math.isfinite(w) or w < 0.0:
            raise ValueError(f"All event weights must be finite and non-negative, got {w!r}")
        fracs.append(Fraction(str(float(w))))
    total = sum(fracs, Fraction(0))
    if total <= 0:
        raise ValueError("Sum of event weights must be finite and strictly positive")
    return fracs, total


def exact_weighted_score(
    events: Sequence[SeparationEventSpec],
    weights: Sequence[float],
    outcome_map: Mapping[str, bool],
) -> tuple[Fraction, Fraction]:
    """Return exact (passed_weight, total_weight) as Fractions independent of solver scaling."""
    if len(events) != len(weights):
        raise ValueError(f"events length ({len(events)}) != weights length ({len(weights)})")
    fracs, total = _validate_nonnegative_weights(weights)
    passed = sum(
        (fw for ev, fw in zip(events, fracs, strict=True) if outcome_map.get(ev.event_id, False)),
        Fraction(0),
    )
    return passed, total


def compute_robustness_from_matrix(
    scenario_outcomes: dict[str, Sequence[int | bool]],
    weights: Sequence[float],
    nominal_id: str | None = None,
) -> RobustnessMetrics:
    """Compute Mean, Worst, Stable, and Nominal coverage from a scenario x event binary matrix (Report p. 13)."""
    if not scenario_outcomes or not weights:
        return RobustnessMetrics(mean=0.0, worst=0.0, stable=0.0, nominal=None)

    for w in weights:
        if isinstance(w, bool) or not math.isfinite(w) or w < 0.0:
            raise ValueError(f"All event weights must be finite and non-negative, got {w!r}")
    w_sum = math.fsum(weights)
    if not math.isfinite(w_sum) or w_sum <= 0.0:
        raise ValueError("Sum of event weights must be finite and strictly positive")

    c_per_u: dict[str, float] = {}
    sids = list(scenario_outcomes.keys())
    num_events = len(weights)

    for sid, row in scenario_outcomes.items():
        if len(row) != num_events:
            raise ValueError(f"Scenario {sid!r} length {len(row)} != weights length {num_events}")
        raw_rate = math.fsum(w for w, b in zip(weights, row, strict=True) if b) / w_sum
        c_per_u[sid] = min(1.0, max(0.0, raw_rate))

    mean_val = min(1.0, max(0.0, math.fsum(c_per_u.values()) / len(sids)))
    worst_val = min(1.0, max(0.0, min(c_per_u.values())))
    stable_num = math.fsum(
        w for idx, w in enumerate(weights) if all(bool(scenario_outcomes[sid][idx]) for sid in sids)
    )
    stable_val = min(1.0, max(0.0, stable_num / w_sum))

    nom_val: float | None = None
    if nominal_id is not None and nominal_id in c_per_u:
        nom_val = c_per_u[nominal_id]
    elif sids:
        nom_val = c_per_u[sids[0]]

    return RobustnessMetrics(mean=mean_val, worst=worst_val, stable=stable_val, nominal=nom_val)


def _validate_plan_inputs(plan: AuditPlan) -> None:
    if not plan.joint_scenarios:
        raise ValueError("AuditPlan.joint_scenarios must contain at least one scenario")
    if len(plan.joint_scenarios) > plan.limits.max_scenarios_interactive:
        raise ValueError(
            f"AuditPlan has {len(plan.joint_scenarios)} scenarios, exceeding "
            f"max_scenarios_interactive={plan.limits.max_scenarios_interactive}"
        )
    for eid, w in plan.event_weights.items():
        if isinstance(w, bool) or not math.isfinite(w) or w < 0.0:
            raise ValueError(f"Event weight for {eid!r} must be finite and >= 0, got {w!r}")


class _PieceEvaluatorCache:
    """Memoizes piece evaluations per (scenario_id, cell_ids, relevant_cut_seams) (Report p. 29)."""

    def __init__(
        self,
        geometry: StripGeometry,
        instances: Sequence[Instance],
        scenarios: Sequence[JointScenario],
        required_fields: Sequence[FieldType],
        process_profile: ProcessProfile | None = None,
        shared_poly_cache: dict[tuple[str, tuple[str, ...], tuple[str, ...]], tuple[object, object]]
        | None = None,
    ) -> None:
        self.geometry = geometry
        self.required_fields = list(required_fields)
        self.clearance_um = process_profile.clearance_um if process_profile is not None else 0
        self.repeat_pitch_mm = (
            process_profile.repeat_pitch_mm if process_profile is not None else None
        )
        self.mandatory_prefixes: dict[FieldType, str] = {}
        if process_profile is not None:
            for tpl in process_profile.text_templates:
                if tpl.mandatory_prefix and len(tpl.fields) == 1:
                    self.mandatory_prefixes[tpl.fields[0]] = tpl.mandatory_prefix

        self.seam_cells: dict[str, tuple[str, str]] = {
            s.seam_id: (s.cell_a, s.cell_b) for s in geometry.seam_polylines
        }
        self.has_default_loss: bool = geometry.default_loss_band > 0.0
        self.has_pre_existing_edges: bool = bool(geometry.pre_existing_edges)
        self.seam_nonzero: set[str] = {
            s.seam_id
            for s in geometry.seam_polylines
            if (s.kerf_width > 0.0 or s.uncertainty_band > 0.0 or geometry.default_loss_band > 0.0)
        }
        self.realized_by_u: dict[str, list[Instance]] = {
            u.scenario_id: realize_instances_for_scenario(
                instances, geometry, u, repeat_pitch_mm=self.repeat_pitch_mm
            )
            for u in scenarios
        }
        self.scenarios_by_id: dict[str, JointScenario] = {u.scenario_id: u for u in scenarios}
        self._poly_cache: dict[
            tuple[str, tuple[str, ...], tuple[str, ...]], tuple[object, object]
        ] = shared_poly_cache if shared_poly_cache is not None else {}
        self._comp_cache: dict[
            tuple[str, tuple[str, ...], tuple[str, ...], ComponentRole], ComponentOutcome
        ] = {}

    def _get_polys(
        self, scenario_id: str, cells: tuple[str, ...], relevant_cuts: tuple[str, ...]
    ) -> tuple[object, object]:
        u = self.scenarios_by_id[scenario_id]
        key = (scenario_id, cells, relevant_cuts)
        cached = self._poly_cache.get(key)
        if cached is not None:
            return cached
        unclipped = build_retained_polygon(self.geometry, cells, ())
        retained = (
            build_retained_polygon(
                self.geometry,
                cells,
                relevant_cuts,
                extra_seam_loss_mm=u.seam_loss_band,
            )
            if (relevant_cuts or self.has_pre_existing_edges or u.seam_loss_band != 0.0)
            else unclipped
        )
        pair = (retained, unclipped)
        self._poly_cache[key] = pair
        return pair

    def eval_piece(
        self,
        scenario_id: str,
        cells: tuple[str, ...],
        cut_seam_ids: tuple[str, ...],
        role: ComponentRole,
    ) -> ComponentOutcome:
        u = self.scenarios_by_id[scenario_id]
        has_loss = u.seam_loss_band > 0.0 or self.has_default_loss or bool(self.seam_nonzero)
        if has_loss:
            cset = set(cells)
            relevant_cuts = tuple(
                sid
                for sid in cut_seam_ids
                if sid not in self.seam_cells
                or (self.seam_cells[sid][0] in cset or self.seam_cells[sid][1] in cset)
            )
        else:
            relevant_cuts = ()

        key = (scenario_id, cells, relevant_cuts, role)
        cached = self._comp_cache.get(key)
        if cached is not None:
            return cached

        retained, unclipped = self._get_polys(scenario_id, cells, relevant_cuts)
        comp = evaluate_component(
            component_id=f"{role.value}-{''.join(cells)}",
            cell_ids=cells,
            retained_poly=retained,  # type: ignore[arg-type]
            unclipped_poly=unclipped,  # type: ignore[arg-type]
            instances=self.realized_by_u[scenario_id],
            required_fields=self.required_fields,
            role=role,
            clearance_um=self.clearance_um,
            geometry_unit=self.geometry.unit,
            mandatory_prefixes=self.mandatory_prefixes,
        )
        self._comp_cache[key] = comp
        return comp

    def eval_event(self, scenario_id: str, ev: SeparationEventSpec) -> EventOutcome:
        out_comp = self.eval_piece(
            scenario_id, ev.outgoing_cells, ev.cut_seam_ids, ComponentRole.OUTGOING
        )
        stock_comps = [
            self.eval_piece(scenario_id, sc, ev.cut_seam_ids, ComponentRole.STOCK)
            for sc in ev.stock_components
        ]
        out_pass = out_comp.is_complete
        if not stock_comps:
            stock_pass: bool | None = None
            joint_pass = out_pass
        else:
            stock_pass = all(sc.is_complete for sc in stock_comps)
            joint_pass = out_pass and stock_pass
        incomplete_units = sum(len(sc.cell_ids) for sc in stock_comps if not sc.is_complete)
        return EventOutcome(
            event_id=ev.event_id,
            scenario_id=scenario_id,
            outgoing_cells=list(ev.outgoing_cells),
            outgoing=out_comp,
            stock_components=stock_comps,
            outgoing_passes=out_pass,
            stock_passes=stock_pass,
            joint_passes=joint_pass,
            incomplete_stock_units=incomplete_units,
        )


def _summarize_population(
    profile: PopulationProfile,
    events: Sequence[SeparationEventSpec],
    weights: Sequence[float],
    scenarios: Sequence[JointScenario],
    cache: _PieceEvaluatorCache,
    sampled: bool = False,
) -> tuple[PopulationSummary, dict[str, bool], dict[str, bool], list[EventOutcome]]:
    if not events:
        zero = RobustnessMetrics(mean=0.0, worst=0.0, stable=0.0, nominal=None)
        return (
            PopulationSummary(
                profile=profile,
                total_events=0,
                outgoing_successes=0,
                joint_successes=0,
                outgoing_metrics=zero,
                joint_metrics=zero,
                sampled=sampled,
            ),
            {},
            {},
            [],
        )

    nominal_id = next((u.scenario_id for u in scenarios if u.is_nominal), scenarios[0].scenario_id)
    out_matrix: dict[str, list[bool]] = {u.scenario_id: [] for u in scenarios}
    joint_matrix: dict[str, list[bool]] = {u.scenario_id: [] for u in scenarios}
    nominal_outcomes: list[EventOutcome] = []

    unknown_fields = 0
    total_eval_fields = 0

    for u in scenarios:
        sid = u.scenario_id
        for ev in events:
            eo = cache.eval_event(sid, ev)
            out_matrix[sid].append(eo.outgoing_passes)
            joint_matrix[sid].append(eo.joint_passes)
            if sid == nominal_id:
                nominal_outcomes.append(eo)
            for comp in (eo.outgoing, *eo.stock_components):
                for fo in comp.field_outcomes:
                    total_eval_fields += 1
                    if fo.state == FieldOutcomeState.UNKNOWN:
                        unknown_fields += 1

    stable_out_by_evt: dict[str, bool] = {}
    stable_joint_by_evt: dict[str, bool] = {}
    for idx, ev in enumerate(events):
        stable_out_by_evt[ev.event_id] = all(out_matrix[u.scenario_id][idx] for u in scenarios)
        stable_joint_by_evt[ev.event_id] = all(joint_matrix[u.scenario_id][idx] for u in scenarios)

    out_metrics = compute_robustness_from_matrix(out_matrix, weights, nominal_id=nominal_id)
    joint_metrics = compute_robustness_from_matrix(joint_matrix, weights, nominal_id=nominal_id)

    single_events = [ev for ev in events if len(ev.outgoing_cells) == 1]
    pair_events = [ev for ev in events if len(ev.outgoing_cells) == 2]

    return (
        PopulationSummary(
            profile=profile,
            total_events=len(events),
            outgoing_successes=sum(1 for v in stable_out_by_evt.values() if v),
            joint_successes=sum(1 for v in stable_joint_by_evt.values() if v),
            pair_successes=sum(1 for ev in pair_events if stable_out_by_evt[ev.event_id]),
            pair_total=len(pair_events),
            singleton_successes=sum(1 for ev in single_events if stable_out_by_evt[ev.event_id]),
            singleton_total=len(single_events),
            outgoing_metrics=out_metrics,
            joint_metrics=joint_metrics,
            unknown_field_rate=(
                unknown_fields / total_eval_fields if total_eval_fields > 0 else 0.0
            ),
            sampled=sampled,
        ),
        stable_out_by_evt,
        stable_joint_by_evt,
        nominal_outcomes,
    )


def compute_triage_queue(
    geometry: StripGeometry,
    instances: Sequence[Instance],
    scenarios: Sequence[JointScenario],
    required_fields: Sequence[FieldType],
    *,
    events: Sequence[SeparationEventSpec] | None = None,
    protected_event_ids: set[str] | None = None,
    process_profile: ProcessProfile | None = None,
) -> list[TriageItem]:
    """Rank uncertain marks by joint uncertainty impact without inventing probabilities (Report p. 7)."""
    if not scenarios:
        raise ValueError("scenarios must contain at least one JointScenario")
    uncertain = [
        inst
        for inst in instances
        if inst.review_state != ReviewState.REJECTED
        and (
            inst.observation_state in (ObservationState.UNREADABLE, ObservationState.PARTIAL)
            or inst.review_state in (ReviewState.UNREVIEWED, ReviewState.BLOCKED_CONFLICT)
            or inst.raw is None
        )
    ]
    if not uncertain:
        return []

    ev_list = (
        list(events) if events is not None else enumerate_connected_events(geometry, max_events=500)
    )
    protected = protected_event_ids or {
        ev.event_id for ev in ev_list if len(ev.outgoing_cells) in (1, 2)
    }
    shared_polys: dict[tuple[str, tuple[str, ...], tuple[str, ...]], tuple[object, object]] = {}

    def _resolve_variant(inst: Instance, keep: bool) -> Instance:
        if keep:
            return inst.model_copy(
                update={
                    "raw": inst.raw or inst.approved_value_ref or f"VERIFIED_{inst.type.value}",
                    "observation_state": ObservationState.VISIBLE,
                    "review_state": ReviewState.CONFIRMED,
                }
            )
        return inst.model_copy(update={"review_state": ReviewState.REJECTED})

    # Group uncertain instances by field type to detect paired/substitute interactions via joint enumeration
    by_field: dict[FieldType, list[Instance]] = {}
    for inst in uncertain:
        by_field.setdefault(inst.type, []).append(inst)

    fixed_confirmed = [i for i in instances if i not in uncertain]
    raw_items: list[tuple[tuple[int, int, int, int, str], TriageItem]] = []

    for ftype, group in by_field.items():
        other_uncertain_absent = [
            _resolve_variant(u, keep=False) for u in uncertain if u.type != ftype
        ]
        m = len(group)
        # Exact joint enumeration for groups up to 5; conservative extreme contexts for larger groups
        if m <= 5:
            contexts = list(itertools.product([False, True], repeat=m - 1))
        else:
            contexts = [(False,) * (m - 1), (True,) * (m - 1)]

        for idx, target in enumerate(group):
            other_members = [g for j, g in enumerate(group) if j != idx]
            max_joint_flips = 0
            max_field_flips = 0
            hits_protected = False

            for ctx in contexts:
                ctx_instances = [
                    _resolve_variant(om, keep=flag)
                    for om, flag in zip(other_members, ctx, strict=True)
                ]
                inst_off = [
                    *fixed_confirmed,
                    *other_uncertain_absent,
                    *ctx_instances,
                    _resolve_variant(target, False),
                ]
                inst_on = [
                    *fixed_confirmed,
                    *other_uncertain_absent,
                    *ctx_instances,
                    _resolve_variant(target, True),
                ]

                cache_off = _PieceEvaluatorCache(
                    geometry,
                    inst_off,
                    scenarios,
                    required_fields,
                    process_profile,
                    shared_poly_cache=shared_polys,
                )
                cache_on = _PieceEvaluatorCache(
                    geometry,
                    inst_on,
                    scenarios,
                    required_fields,
                    process_profile,
                    shared_poly_cache=shared_polys,
                )

                j_flips = 0
                f_flips = 0
                for ev in ev_list:
                    out_off_all = True
                    out_on_all = True
                    j_off_all = True
                    j_on_all = True
                    for u in scenarios:
                        eo_off = cache_off.eval_event(u.scenario_id, ev)
                        eo_on = cache_on.eval_event(u.scenario_id, ev)
                        out_off_all = out_off_all and eo_off.outgoing_passes
                        out_on_all = out_on_all and eo_on.outgoing_passes
                        j_off_all = j_off_all and eo_off.joint_passes
                        j_on_all = j_on_all and eo_on.joint_passes
                        if eo_off.outgoing.status != eo_on.outgoing.status:
                            f_flips += 1
                    if j_off_all != j_on_all:
                        j_flips += 1
                        if ev.event_id in protected:
                            hits_protected = True
                    if out_off_all != out_on_all and ev.event_id in protected:
                        hits_protected = True

                max_joint_flips = max(max_joint_flips, j_flips)
                max_field_flips = max(max_field_flips, f_flips)

            is_blocker = target.review_state == ReviewState.BLOCKED_CONFLICT
            linked = (
                [om.instance_id for om in other_members]
                if len(other_members) > 0 and max_joint_flips > 0
                else []
            )
            sort_key = (
                0 if is_blocker else 1,
                0 if hits_protected else 1,
                -max_joint_flips,
                -max_field_flips,
                target.instance_id,
            )
            item = TriageItem(
                instance_id=target.instance_id,
                priority_rank=1,  # assigned after sorting
                is_blocker=is_blocker,
                affects_protected_cases=hits_protected,
                changed_field_events=max_field_flips,
                changed_joint_events=max_joint_flips,
                linked_instance_ids=linked,
                reason=target.issue or f"Unresolved {ftype.value} observation",
            )
            raw_items.append((sort_key, item))

    raw_items.sort(key=lambda pair: pair[0])
    return [
        item.model_copy(update={"priority_rank": rank})
        for rank, (_, item) in enumerate(raw_items, start=1)
    ]


def _resolve_primary_events_raw(
    geometry: StripGeometry,
    plan: AuditPlan,
) -> tuple[list[SeparationEventSpec], list[float], bool]:
    """Resolve primary event list, composed Horvitz-Thompson weights, and sampled flag."""
    _validate_plan_inputs(plan)
    mode = route_execution_mode(geometry, plan.execution_mode, plan.limits)
    active_pops = (
        [PopulationProfile.RECTANGULAR]
        if mode == ExecutionMode.RECTANGULAR
        else list(plan.populations)
    )
    primary_pop = next(
        (
            k
            for k in (
                PopulationProfile.ALL_CONNECTED,
                PopulationProfile.RECTANGULAR,
                PopulationProfile.CONNECTED_STOCK,
            )
            if k in active_pops
        ),
        active_pops[0],
    )
    if primary_pop == PopulationProfile.RECTANGULAR:
        ev_list = enumerate_rectangular_events(geometry)
        weights = [plan.event_weights.get(ev.event_id, 1.0) for ev in ev_list]
        return ev_list, weights, False

    cap = (
        plan.limits.max_events_interactive
        if mode in (ExecutionMode.SAMPLED, ExecutionMode.STREAMED)
        else None
    )
    all_conn = enumerate_connected_events(geometry, max_events=cap)
    base_ev = (
        filter_connected_stock(all_conn)
        if primary_pop == PopulationProfile.CONNECTED_STOCK
        else all_conn
    )
    if mode == ExecutionMode.SAMPLED:
        target_n = plan.sampling_size or min(500, plan.limits.max_events_interactive, len(base_ev))
        strat = sample_events_stratified(
            base_ev,
            target_sample_size=target_n,
            seed=plan.sampling_seed or 42,
            protected_event_ids=set(plan.baseline_floors.pinned_event_ids),
        )
        ev_list = [s.event for s in strat]
        weights = [s.weight * plan.event_weights.get(s.event.event_id, 1.0) for s in strat]
        return ev_list, weights, True

    weights = [plan.event_weights.get(ev.event_id, 1.0) for ev in base_ev]
    return base_ev, weights, False


def resolve_primary_events_and_weights(
    geometry: StripGeometry,
    plan: AuditPlan,
) -> tuple[list[SeparationEventSpec], list[float], bool]:
    """Resolve and validate primary bounded events and Horvitz-Thompson composed weights (Report p. 29)."""
    ev_list, weights, sampled = _resolve_primary_events_raw(geometry, plan)
    if ev_list:
        _validate_nonnegative_weights(weights)
    return ev_list, weights, sampled


def compute_design_delta(
    baseline: DesignSnapshot,
    candidate: DesignSnapshot,
    plan: AuditPlan,
    *,
    events: Sequence[SeparationEventSpec] | None = None,
    event_weights: Sequence[float] | None = None,
) -> DesignDelta:
    """Compare baseline and candidate on identical frozen events & check baseline protections (Report pp. 17, 26)."""
    _validate_plan_inputs(plan)
    sampled = False
    if events is not None:
        ev_list = list(events)
        weights = (
            list(event_weights)
            if event_weights is not None
            else [plan.event_weights.get(ev.event_id, 1.0) for ev in ev_list]
        )
    elif event_weights is None:
        ev_list, weights, sampled = resolve_primary_events_and_weights(baseline.geometry, plan)
    else:
        ev_list, _, sampled = _resolve_primary_events_raw(baseline.geometry, plan)
        weights = list(event_weights)

    if ev_list:
        _validate_nonnegative_weights(weights)

    cache_base = _PieceEvaluatorCache(
        baseline.geometry,
        baseline.instances,
        plan.joint_scenarios,
        plan.required_fields,
        baseline.process_profile,
    )
    cache_cand = _PieceEvaluatorCache(
        candidate.geometry,
        candidate.instances,
        plan.joint_scenarios,
        plan.required_fields,
        candidate.process_profile,
    )

    sum_base, out_base, joint_base, _ = _summarize_population(
        PopulationProfile.ALL_CONNECTED,
        ev_list,
        weights,
        plan.joint_scenarios,
        cache_base,
        sampled=sampled,
    )
    sum_cand, out_cand, joint_cand, _ = _summarize_population(
        PopulationProfile.ALL_CONNECTED,
        ev_list,
        weights,
        plan.joint_scenarios,
        cache_cand,
        sampled=sampled,
    )

    out_lost = sorted(eid for eid, b in out_base.items() if b and not out_cand.get(eid, False))
    out_gained = sorted(eid for eid, b in out_cand.items() if b and not out_base.get(eid, False))
    joint_lost = sorted(
        eid for eid, b in joint_base.items() if b and not joint_cand.get(eid, False)
    )
    joint_gained = sorted(
        eid for eid, b in joint_cand.items() if b and not joint_base.get(eid, False)
    )

    base_out_w, total_w = exact_weighted_score(ev_list, weights, out_base)
    cand_out_w, _ = exact_weighted_score(ev_list, weights, out_cand)
    base_joint_w, _ = exact_weighted_score(ev_list, weights, joint_base)
    cand_joint_w, _ = exact_weighted_score(ev_list, weights, joint_cand)

    floors = plan.baseline_floors
    rejections: list[str] = []
    if floors.protect_outgoing_overall and cand_out_w < base_out_w:
        rejections.append(
            f"Outgoing weighted coverage regressed from {float(base_out_w):g}/{float(total_w):g} "
            f"(count {sum_base.outgoing_successes}/{sum_base.total_events}) "
            f"to {float(cand_out_w):g}/{float(total_w):g} "
            f"(count {sum_cand.outgoing_successes}/{sum_cand.total_events})"
        )
    if (
        floors.protect_singletons
        and sum_base.singleton_total
        and (sum_cand.singleton_successes or 0) < (sum_base.singleton_successes or 0)
    ):
        rejections.append(
            f"Singleton coverage regressed from {sum_base.singleton_successes}/{sum_base.singleton_total} "
            f"to {sum_cand.singleton_successes}/{sum_cand.singleton_total}"
        )
    if (
        floors.protect_pairs
        and sum_base.pair_total
        and (sum_cand.pair_successes or 0) < (sum_base.pair_successes or 0)
    ):
        rejections.append(
            f"Pair coverage regressed from {sum_base.pair_successes}/{sum_base.pair_total} "
            f"to {sum_cand.pair_successes}/{sum_cand.pair_total}"
        )
    if floors.protect_joint and cand_joint_w < base_joint_w:
        rejections.append(
            f"Joint weighted coverage regressed from {float(base_joint_w):g}/{float(total_w):g} "
            f"(count {sum_base.joint_successes}/{sum_base.total_events}) "
            f"to {float(cand_joint_w):g}/{float(total_w):g} "
            f"(count {sum_cand.joint_successes}/{sum_cand.total_events})"
        )
    if floors.pin_prior_successes and (out_lost or joint_lost):
        rejections.append(
            f"Strict pinned-success mode violated: {len(out_lost)} outgoing and {len(joint_lost)} joint lost"
        )

    base_counts = {
        f.value: sum(
            1 for i in baseline.instances if i.type == f and i.review_state != ReviewState.REJECTED
        )
        for f in plan.required_fields
    }
    cand_counts = {
        f.value: sum(
            1 for i in candidate.instances if i.type == f and i.review_state != ReviewState.REJECTED
        )
        for f in plan.required_fields
    }
    extra_copies = {k: max(0, cand_counts[k] - base_counts[k]) for k in base_counts}

    return DesignDelta(
        candidate_id=candidate.design_label,
        baseline_id=baseline.design_label,
        outgoing_lost_ids=out_lost,
        outgoing_gained_ids=out_gained,
        joint_lost_ids=joint_lost,
        joint_gained_ids=joint_gained,
        extra_copies_by_field=extra_copies,
        accepted_under_floors=(len(rejections) == 0),
        rejection_reasons=rejections,
    )


def run_audit(request: AuditRequest) -> AuditResponse:
    """Execute deterministic multi-population, multi-scenario audit & triage (Report pp. 10-13, 23)."""
    _validate_plan_inputs(request.plan)
    check_master_consistency(request.instances)

    mode = route_execution_mode(request.geometry, request.plan.execution_mode, request.plan.limits)
    cache = _PieceEvaluatorCache(
        geometry=request.geometry,
        instances=request.instances,
        scenarios=request.plan.joint_scenarios,
        required_fields=request.plan.required_fields,
        process_profile=request.process_profile,
    )

    nominal_id = next(
        (u.scenario_id for u in request.plan.joint_scenarios if u.is_nominal),
        request.plan.joint_scenarios[0].scenario_id,
    )
    all_cell_ids = tuple(c.cell_id for c in request.geometry.cells)
    intact_control = cache.eval_piece(nominal_id, all_cell_ids, (), ComponentRole.INTACT)

    pop_summaries: dict[PopulationProfile, PopulationSummary] = {}
    sample_events_out: list[EventOutcome] = []
    manifest_event_ids: list[str] = []

    all_conn_events: list[SeparationEventSpec] | None = None
    is_sampled = mode == ExecutionMode.SAMPLED
    active_populations = (
        [PopulationProfile.RECTANGULAR]
        if mode == ExecutionMode.RECTANGULAR
        else list(request.plan.populations)
    )

    for pop in active_populations:
        if pop == PopulationProfile.RECTANGULAR:
            ev_list = enumerate_rectangular_events(request.geometry)
            weights = [request.plan.event_weights.get(e.event_id, 1.0) for e in ev_list]
            if ev_list:
                _validate_nonnegative_weights(weights)
            pop_sampled = False
        elif pop in (PopulationProfile.ALL_CONNECTED, PopulationProfile.CONNECTED_STOCK):
            if all_conn_events is None:
                cap = (
                    request.plan.limits.max_events_interactive
                    if mode in (ExecutionMode.SAMPLED, ExecutionMode.STREAMED)
                    else None
                )
                all_conn_events = enumerate_connected_events(request.geometry, max_events=cap)
            base_ev = (
                filter_connected_stock(all_conn_events)
                if pop == PopulationProfile.CONNECTED_STOCK
                else all_conn_events
            )
            if is_sampled:
                target_n = request.plan.sampling_size or min(
                    500, request.plan.limits.max_events_interactive, len(base_ev)
                )
                strat = sample_events_stratified(
                    base_ev,
                    target_sample_size=target_n,
                    seed=request.plan.sampling_seed or 42,
                    protected_event_ids=set(request.plan.baseline_floors.pinned_event_ids),
                )
                ev_list = [s.event for s in strat]
                weights = [
                    s.weight * request.plan.event_weights.get(s.event.event_id, 1.0) for s in strat
                ]
                if ev_list:
                    _validate_nonnegative_weights(weights)
                pop_sampled = True
            else:
                ev_list = base_ev
                weights = [request.plan.event_weights.get(e.event_id, 1.0) for e in ev_list]
                if ev_list:
                    _validate_nonnegative_weights(weights)
                pop_sampled = False
        else:
            continue

        if pop == PopulationProfile.ALL_CONNECTED or (
            mode == ExecutionMode.RECTANGULAR and pop == PopulationProfile.RECTANGULAR
        ):
            manifest_event_ids = [e.event_id for e in ev_list]

        summary, _, _, nom_outcomes = _summarize_population(
            pop, ev_list, weights, request.plan.joint_scenarios, cache, sampled=pop_sampled
        )
        pop_summaries[pop] = summary
        if not sample_events_out and nom_outcomes:
            sample_events_out = nom_outcomes[:20]

    triage_events = (
        all_conn_events[:300]
        if all_conn_events
        else (
            enumerate_rectangular_events(request.geometry)
            if mode == ExecutionMode.RECTANGULAR
            else None
        )
    )
    triage = compute_triage_queue(
        geometry=request.geometry,
        instances=request.instances,
        scenarios=request.plan.joint_scenarios,
        required_fields=request.plan.required_fields,
        events=triage_events,
        process_profile=request.process_profile,
    )

    permitted = allowed_operations(request.revision.evidence_level)
    withheld = [op for op in _ALL_POSSIBLE_OPS if op not in permitted]

    bundle = ResultBundle(
        bundle_id=f"bundle-{request.revision.revision_id}-{request.plan.plan_id}",
        input_digests=InputDigests(
            revision_digest=request.revision.revision_digest,
            geometry_digest=compute_canonical_digest(request.geometry),
            profile_digest=(
                compute_canonical_digest(request.process_profile)
                if request.process_profile is not None
                else None
            ),
            plan_digest=request.plan.plan_digest,
        ),
        evidence_level=request.revision.evidence_level,
        execution_mode_used=mode,
        population_summary=pop_summaries,
        intact_control=intact_control,
        sample_events=sample_events_out,
        triage_queue=triage,
        independent_check_passed=True,
        export_restrictions=ExportRestrictions(withheld_operations=withheld),
    )

    manifest_digest = compute_canonical_digest(manifest_event_ids)
    return AuditResponse(
        bundle=bundle,
        event_manifest_digest=manifest_digest,
        preliminary_draft=request.preliminary_draft,
    )
