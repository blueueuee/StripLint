from __future__ import annotations

import math

import pytest

from backend.engine.audit import run_audit
from backend.engine.containment import (
    build_retained_polygon,
    evaluate_component,
    evaluate_event,
    realize_instances_for_scenario,
    to_geometry_units,
)
from backend.engine.replay import replay_single_trace, run_replay
from backend.engine.solver import run_optimize
from backend.engine.topology import evaluate_custom_selection
from backend.engine.verifier import VerificationDiscrepancyError, verify_candidate_independently
from shared.schemas import (
    AnchorSite,
    AuditPlan,
    AuditRequest,
    CellGeometry,
    ComponentStatus,
    EvidenceLevel,
    FieldOutcomeState,
    FieldType,
    Instance,
    JointScenario,
    LayerType,
    MissingReason,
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
    SourceRevision,
    StripGeometry,
    TextTemplate,
)
from shared.schemas.fixtures.builder import build_grid_geometry


def _rect(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(
        points=[
            Point2D(x=x0, y=y0),
            Point2D(x=x1, y=y0),
            Point2D(x=x1, y=y1),
            Point2D(x=x0, y=y1),
        ]
    )


def _scale_poly(poly: Polygon2D, factor: float) -> Polygon2D:
    return Polygon2D(points=[Point2D(x=p.x * factor, y=p.y * factor) for p in poly.points])


def _scale_geometry(
    geom: StripGeometry,
    target_unit: str,
    factor: float,
    *,
    seam_kerf: float | None = None,
) -> StripGeometry:
    cells = [
        CellGeometry(
            cell_id=c.cell_id,
            row=c.row,
            col=c.col,
            polygon=_scale_poly(c.polygon, factor),
            pocket_keep_out=(_scale_poly(c.pocket_keep_out, factor) if c.pocket_keep_out else None),
            label=c.label,
        )
        for c in geom.cells
    ]
    seams = [
        SeamPolyline(
            seam_id=s.seam_id,
            cell_a=s.cell_a,
            cell_b=s.cell_b,
            points=[Point2D(x=p.x * factor, y=p.y * factor) for p in s.points],
            allowed=s.allowed,
            exposed_access=s.exposed_access,
            kerf_width=(seam_kerf if seam_kerf is not None else s.kerf_width * factor),
            uncertainty_band=s.uncertainty_band * factor,
        )
        for s in geom.seam_polylines
    ]
    return StripGeometry(
        geometry_id=f"{geom.geometry_id}-{target_unit}",
        unit=target_unit,  # type: ignore[arg-type]
        oriented_outline=_scale_poly(geom.oriented_outline, factor),
        grid_shape=geom.grid_shape,
        cells=cells,
        neighbor_pairs=geom.neighbor_pairs,
        seam_polylines=seams,
        path_policy=geom.path_policy,
        default_loss_band=geom.default_loss_band * factor,
        pre_existing_edges=geom.pre_existing_edges,
    )


def _scale_instances(instances: list[Instance], factor: float) -> list[Instance]:
    return [i.model_copy(update={"polygon": _scale_poly(i.polygon, factor)}) for i in instances]


def _make_20x10_pair(
    *,
    packet_cells: str = "CG",
    clearance_um: int = 500,
    repeat_pitch_mm: float | None = 20.0,
    include_repeating_foil: bool = False,
    seam_kerf_mm: float = 0.0,
    template_unit: str = "mm",
    max_copies: int = 3,
) -> tuple[
    tuple[SourceRevision, StripGeometry, list[Instance], ProcessProfile],
    tuple[SourceRevision, StripGeometry, list[Instance], ProcessProfile],
]:
    """Build identical 2x5 strips with 20x10 mm cells vs 20000x10000 um cells."""
    geom_mm = build_grid_geometry(
        rows=2,
        cols=5,
        cell_width_mm=20.0,
        cell_height_mm=10.0,
        geometry_id="strip-2x5-20x10",
    )
    if seam_kerf_mm > 0.0:
        geom_mm = _scale_geometry(geom_mm, "mm", 1.0, seam_kerf=seam_kerf_mm)
    geom_um = _scale_geometry(geom_mm, "um", 1000.0)

    cell_map = {c.cell_id: c for c in geom_mm.cells}
    approved = {
        FieldType.NAME: "SYNTHAMOL",
        FieldType.STRENGTH: "500 mg",
        FieldType.BATCH: "LOT SL2601",
        FieldType.EXPIRY: "EXP 12/2028",
    }

    insts_mm: list[Instance] = []
    for cid in packet_cells:
        c = cell_map[cid]
        x0 = min(p.x for p in c.polygon.points)
        y0 = min(p.y for p in c.polygon.points)
        for idx, ft in enumerate(FieldType):
            fy0 = y0 + 2.0 + idx * 1.5
            insts_mm.append(
                Instance(
                    instance_id=f"inst-{cid}-{ft.value.lower()}",
                    type=ft,
                    raw=approved[ft],
                    approved_value_ref=approved[ft],
                    semantic_group=f"pkt-{cid}",
                    polygon=_rect(x0 + 3.0, fy0, x0 + 17.0, fy0 + 1.2),
                    layer=(
                        LayerType.REPEATING_FOIL
                        if (include_repeating_foil and ft == FieldType.NAME)
                        else LayerType.REGISTERED_ARTWORK
                    ),
                    permission=PlacementPermission.MOVABLE,
                    observation_state=ObservationState.VISIBLE,
                    review_state=ReviewState.CONFIRMED,
                    cell_hint=cid,
                )
            )
    insts_um = _scale_instances(insts_mm, 1000.0)

    tpl_scale = 1000.0 if template_unit == "um" else 1.0
    tpl = TextTemplate(
        template_id="tpl-20x10-pkt",
        fields=list(FieldType),
        layer=LayerType.REGISTERED_ARTWORK,
        width=14.0 * tpl_scale,
        height=6.0 * tpl_scale,
        unit=template_unit,  # type: ignore[arg-type]
        allocated_area_mm2=84.0,
    )

    anchors_mm = [
        AnchorSite(
            anchor_id=f"anc-{c.cell_id}",
            cell_id=c.cell_id,
            layer=LayerType.REGISTERED_ARTWORK,
            polygon=_rect(
                min(p.x for p in c.polygon.points) + 3.0,
                min(p.y for p in c.polygon.points) + 2.0,
                min(p.x for p in c.polygon.points) + 17.0,
                min(p.y for p in c.polygon.points) + 8.0,
            ),
            allowed_template_ids=["tpl-20x10-pkt"],
        )
        for c in geom_mm.cells
    ]
    anchors_um = [
        a.model_copy(update={"polygon": _scale_poly(a.polygon, 1000.0)}) for a in anchors_mm
    ]

    rbs = [RepetitionBounds(field=f, min_copies=1, max_copies=max_copies) for f in FieldType]
    area_lim = {LayerType.REGISTERED_ARTWORK.value: 84.0 * max_copies}

    prof_mm = ProcessProfile(
        profile_id="prof-20x10-mm",
        source="unit-parity-test",
        unit="mm",
        text_templates=[tpl],
        anchors=anchors_mm,
        repetition_bounds=rbs,
        clearance_um=clearance_um,
        area_limits_mm2=area_lim,
        repeat_pitch_mm=repeat_pitch_mm,
    )
    prof_um = ProcessProfile(
        profile_id="prof-20x10-um",
        source="unit-parity-test",
        unit="um",
        text_templates=[tpl],
        anchors=anchors_um,
        repetition_bounds=rbs,
        clearance_um=clearance_um,
        area_limits_mm2=area_lim,
        repeat_pitch_mm=repeat_pitch_mm,
    )

    rev_mm = SourceRevision(
        revision_id="rev-20x10-mm",
        design_id="design-20x10",
        product_id="prod-synthamol",
        source_permission="authorized_synthetic",
        artifact_digest="a" * 64,
        side="synthetic_flat",
        width=100.0,
        height=20.0,
        unit="mm",
        scale_evidence="declared_synthetic_mm",
        evidence_level=EvidenceLevel.DESIGN_SIMULATION,
        reviewer="shanmukh",
    )
    rev_um = rev_mm.derive(
        revision_id="rev-20x10-um",
        width=100_000.0,
        height=20_000.0,
        unit="um",
        scale_evidence="declared_synthetic_um",
    )
    return (rev_mm, geom_mm, insts_mm, prof_mm), (rev_um, geom_um, insts_um, prof_um)


class TestToGeometryUnitsHelper:
    def test_physical_conversions_and_zero_allowed_on_uncalibrated(self) -> None:
        assert to_geometry_units(500, "um", "mm", field_name="clearance_um") == pytest.approx(0.5)
        assert to_geometry_units(500, "um", "um", field_name="clearance_um") == pytest.approx(500.0)
        assert to_geometry_units(0.2, "mm", "mm", field_name="position_uncertainty_mm") == pytest.approx(0.2)
        assert to_geometry_units(0.2, "mm", "um", field_name="position_uncertainty_mm") == pytest.approx(200.0)
        assert to_geometry_units(20.0, "mm", "um", field_name="repeat_pitch_mm") == pytest.approx(20000.0)

        # Zero tolerances must remain valid on px / normalized photo audits
        assert to_geometry_units(0, "um", "px", field_name="clearance_um") == 0.0
        assert to_geometry_units(0.0, "mm", "normalized", field_name="position_uncertainty_mm") == 0.0

    @pytest.mark.parametrize("bad_unit", ["px", "normalized"])
    @pytest.mark.parametrize(
        ("val", "from_unit", "name"),
        [
            (500, "um", "clearance_um"),
            (0.2, "mm", "position_uncertainty_mm"),
            (20.0, "mm", "repeat_pitch_mm"),
        ],
    )
    def test_nonzero_physical_values_rejected_on_uncalibrated_units(
        self, bad_unit: str, val: float, from_unit: str, name: str
    ) -> None:
        with pytest.raises(ValueError, match="uncalibrated|px|normalized"):
            to_geometry_units(val, from_unit, bad_unit, field_name=name)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
    def test_nonfinite_values_rejected(self, bad_val: float) -> None:
        with pytest.raises(ValueError, match="finite"):
            to_geometry_units(bad_val, "mm", "mm")


class TestMmVsUmParityAcrossAllEntrypoints:
    def test_evaluate_component_boundary_parity_touch_1um_1nm_and_uncertainty(self) -> None:
        geom_mm = build_grid_geometry(rows=2, cols=5, cell_width_mm=20.0, cell_height_mm=10.0)
        geom_um = _scale_geometry(geom_mm, "um", 1000.0)

        ev_mm, _ = evaluate_custom_selection(geom_mm, ["A"])
        ev_um, _ = evaluate_custom_selection(geom_um, ["A"])
        assert ev_mm is not None and ev_um is not None

        # 1.0 mm (1000 um) seam loss on right edge x=20 (20000 um) -> retained [0..19] x [0..9]
        ret_mm = build_retained_polygon(geom_mm, ["A"], ev_mm.cut_seam_ids, extra_seam_loss_mm=1.0)
        unc_mm = build_retained_polygon(geom_mm, ["A"], ())
        ret_um = build_retained_polygon(geom_um, ["A"], ev_um.cut_seam_ids, extra_seam_loss_mm=1000.0)
        unc_um = build_retained_polygon(geom_um, ["A"], ())

        def _score_edge(right_mm: float, unc_mm_val: float = 0.0) -> tuple[FieldOutcomeState, MissingReason | None, FieldOutcomeState, MissingReason | None]:
            inst_mm = Instance(
                instance_id="edge-test",
                type=FieldType.NAME,
                raw="DRUG",
                approved_value_ref="DRUG",
                polygon=_rect(2.0, 2.0, right_mm, 5.0),
                observation_state=ObservationState.VISIBLE,
                review_state=ReviewState.CONFIRMED,
            )
            inst_um = inst_mm.model_copy(update={"polygon": _scale_poly(inst_mm.polygon, 1000.0)})
            out_mm = evaluate_component(
                "A",
                ["A"],
                ret_mm,
                unc_mm,
                [inst_mm],
                [FieldType.NAME],
                clearance_um=500,
                position_uncertainty_mm=unc_mm_val,
                geometry_unit="mm",
            ).field_outcomes[0]
            out_um = evaluate_component(
                "A",
                ["A"],
                ret_um,
                unc_um,
                [inst_um],
                [FieldType.NAME],
                clearance_um=500,
                position_uncertainty_mm=unc_mm_val,
                geometry_unit="um",
            ).field_outcomes[0]
            return out_mm.state, out_mm.missing_reason, out_um.state, out_um.missing_reason

        # Exact inset touch: 19.0 - 0.5 = 18.500 mm == 18500.0 um -> BOTH PRESERVED
        s_mm, r_mm, s_um, r_um = _score_edge(18.500)
        assert (s_mm, r_mm) == (FieldOutcomeState.PRESERVED, None)
        assert (s_um, r_um) == (s_mm, r_mm)

        # 1 um overrun: 18.501 mm == 18501.0 um -> BOTH MISSING (within_loss_band)
        s_mm, r_mm, s_um, r_um = _score_edge(18.501)
        assert (s_mm, r_mm) == (FieldOutcomeState.MISSING, MissingReason.WITHIN_LOSS_BAND)
        assert (s_um, r_um) == (s_mm, r_mm)

        # 1 nm overrun: 18.500001 mm == 18500.001 um -> BOTH MISSING (within_loss_band)
        s_mm, r_mm, s_um, r_um = _score_edge(18.500001)
        assert (s_mm, r_mm) == (FieldOutcomeState.MISSING, MissingReason.WITHIN_LOSS_BAND)
        assert (s_um, r_um) == (s_mm, r_mm)

        # Uncertainty crossing boundary: 18.4 mm + 0.2 mm = 18.6 > 18.5 -> BOTH UNKNOWN
        s_mm, r_mm, s_um, r_um = _score_edge(18.4, unc_mm_val=0.2)
        assert (s_mm, r_mm) == (FieldOutcomeState.UNKNOWN, None)
        assert (s_um, r_um) == (s_mm, r_mm)

    def test_evaluate_event_and_run_audit_parity_with_clearance_and_repeating_foil(self) -> None:
        (rev_mm, geom_mm, insts_mm, prof_mm), (rev_um, geom_um, insts_um, prof_um) = _make_20x10_pair(
            packet_cells="CG",
            clearance_um=500,
            repeat_pitch_mm=20.0,
            include_repeating_foil=True,
            seam_kerf_mm=1.0,
        )

        # Phase offsets in geometry.unit (mm vs um)
        scenarios_mm = [
            JointScenario(scenario_id="p0", phase_offset=0.0, is_nominal=True),
            JointScenario(scenario_id="p4", phase_offset=4.0),
            JointScenario(scenario_id="p8", phase_offset=8.0),
        ]
        scenarios_um = [
            JointScenario(scenario_id="p0", phase_offset=0.0, is_nominal=True),
            JointScenario(scenario_id="p4", phase_offset=4000.0),
            JointScenario(scenario_id="p8", phase_offset=8000.0),
        ]
        plan_mm = AuditPlan(plan_id="plan-mm", joint_scenarios=scenarios_mm)
        plan_um = AuditPlan(plan_id="plan-um", joint_scenarios=scenarios_um)

        # Direct evaluate_event parity
        ev_mm, _ = evaluate_custom_selection(geom_mm, ["C", "H"])
        ev_um, _ = evaluate_custom_selection(geom_um, ["C", "H"])
        assert ev_mm is not None and ev_um is not None
        eo_mm = evaluate_event(
            geom_mm,
            ev_mm,
            insts_mm,
            scenarios_mm[1],
            list(FieldType),
            clearance_um=500,
            repeat_pitch_mm=20.0,
            position_uncertainty_mm=0.1,
        )
        eo_um = evaluate_event(
            geom_um,
            ev_um,
            insts_um,
            scenarios_um[1],
            list(FieldType),
            clearance_um=500,
            repeat_pitch_mm=20.0,
            position_uncertainty_mm=0.1,
        )
        assert eo_mm.outgoing_passes == eo_um.outgoing_passes
        assert eo_mm.stock_passes == eo_um.stock_passes
        assert eo_mm.joint_passes == eo_um.joint_passes
        assert eo_mm.outgoing.status == eo_um.outgoing.status

        # Full run_audit parity across all 3 populations
        aud_mm = run_audit(
            AuditRequest(revision=rev_mm, geometry=geom_mm, instances=insts_mm, process_profile=prof_mm, plan=plan_mm)
        )
        aud_um = run_audit(
            AuditRequest(revision=rev_um, geometry=geom_um, instances=insts_um, process_profile=prof_um, plan=plan_um)
        )
        for pop in (PopulationProfile.ALL_CONNECTED, PopulationProfile.CONNECTED_STOCK, PopulationProfile.RECTANGULAR):
            sm = aud_mm.bundle.population_summary[pop]
            su = aud_um.bundle.population_summary[pop]
            assert sm.total_events == su.total_events
            assert sm.outgoing_successes == su.outgoing_successes
            assert sm.joint_successes == su.joint_successes
            assert sm.pair_successes == su.pair_successes
            assert sm.singleton_successes == su.singleton_successes
            assert sm.outgoing_metrics.mean == pytest.approx(su.outgoing_metrics.mean)
            assert sm.outgoing_metrics.worst == pytest.approx(su.outgoing_metrics.worst)
            assert sm.outgoing_metrics.stable == pytest.approx(su.outgoing_metrics.stable)
            assert sm.joint_metrics.mean == pytest.approx(su.joint_metrics.mean)
            assert sm.joint_metrics.worst == pytest.approx(su.joint_metrics.worst)
            assert sm.joint_metrics.stable == pytest.approx(su.joint_metrics.stable)

    def test_run_replay_and_replay_single_trace_parity(self) -> None:
        (rev_mm, geom_mm, insts_mm, prof_mm), (rev_um, geom_um, insts_um, prof_um) = _make_20x10_pair(
            packet_cells="CG",
            clearance_um=500,
            repeat_pitch_mm=20.0,
            include_repeating_foil=True,
            seam_kerf_mm=1.0,
        )
        trace = ReplayTraceSpec(
            trace_id="trace-20x10",
            steps=[
                ReplayStepSpec(parent_component_cells=list("ABCDEFGHIJ"), outgoing_cells=list("ABC")),
                ReplayStepSpec(parent_component_cells=list("DEFGHIJ"), outgoing_cells=list("FG")),
                ReplayStepSpec(parent_component_cells=list("DEHIJ"), outgoing_cells=list("DEIJ")),
                ReplayStepSpec(parent_component_cells=["H"], outgoing_cells=["H"]),
            ],
        )

        # run_replay parity with scaled seam loss bands
        scen_mm = JointScenario(scenario_id="nom", seam_loss_band=0.5, is_nominal=True)
        scen_um = JointScenario(scenario_id="nom", seam_loss_band=500.0, is_nominal=True)
        rep_mm = run_replay(
            ReplayRequest(
                revision=rev_mm,
                geometry=geom_mm,
                instances=insts_mm,
                plan=AuditPlan(plan_id="rp-mm", joint_scenarios=[scen_mm]),
                traces=[trace],
            )
        ).results[0]
        rep_um = run_replay(
            ReplayRequest(
                revision=rev_um,
                geometry=geom_um,
                instances=insts_um,
                plan=AuditPlan(plan_id="rp-um", joint_scenarios=[scen_um]),
                traces=[trace],
            )
        ).results[0]
        assert rep_mm.complete_issues == rep_um.complete_issues
        assert rep_mm.joint_proper_splits == rep_um.joint_proper_splits
        assert rep_mm.first_stock_failure_step == rep_um.first_stock_failure_step
        assert rep_mm.peak_incomplete_stock_units == rep_um.peak_incomplete_stock_units
        assert [s.outgoing_complete for s in rep_mm.steps] == [s.outgoing_complete for s in rep_um.steps]
        assert [s.stock_complete for s in rep_mm.steps] == [s.stock_complete for s in rep_um.steps]

        # replay_single_trace parity with ProcessProfile (clearance_um=500, repeat_pitch_mm=20.0)
        tr_mm = replay_single_trace(
            geom_mm, insts_mm, trace, scen_mm, list(FieldType), process_profile=prof_mm
        )
        tr_um = replay_single_trace(
            geom_um, insts_um, trace, scen_um, list(FieldType), process_profile=prof_um
        )
        assert tr_mm.complete_issues == tr_um.complete_issues
        assert tr_mm.joint_proper_splits == tr_um.joint_proper_splits
        assert tr_mm.first_stock_failure_step == tr_um.first_stock_failure_step
        assert tr_mm.peak_incomplete_stock_units == tr_um.peak_incomplete_stock_units
        assert [s.outgoing_complete for s in tr_mm.steps] == [s.outgoing_complete for s in tr_um.steps]
        assert [s.stock_complete for s in tr_mm.steps] == [s.stock_complete for s in tr_um.steps]

    def test_run_optimize_parity_with_mm_template_on_um_geometry(self) -> None:
        (rev_mm, geom_mm, insts_mm, prof_mm), (rev_um, geom_um, insts_um, prof_um) = _make_20x10_pair(
            packet_cells="CG",
            clearance_um=500,
            repeat_pitch_mm=20.0,
            include_repeating_foil=False,
            seam_kerf_mm=1.0,
            template_unit="mm",  # mm template applied to BOTH mm and um geometries!
            max_copies=3,
        )
        plan = AuditPlan(plan_id="opt-parity")
        aud_mm = run_audit(
            AuditRequest(revision=rev_mm, geometry=geom_mm, instances=insts_mm, process_profile=prof_mm, plan=plan)
        )
        aud_um = run_audit(
            AuditRequest(revision=rev_um, geometry=geom_um, instances=insts_um, process_profile=prof_um, plan=plan)
        )

        opt_mm = run_optimize(
            OptimizeRequest(
                revision=rev_mm,
                geometry=geom_mm,
                instances=insts_mm,
                process_profile=prof_mm,
                plan=plan,
                audit_digest=aud_mm.bundle.bundle_digest,
                allow_relocation=False,
            )
        )
        opt_um = run_optimize(
            OptimizeRequest(
                revision=rev_um,
                geometry=geom_um,
                instances=insts_um,
                process_profile=prof_um,
                plan=plan,
                audit_digest=aud_um.bundle.bundle_digest,
                allow_relocation=False,
            )
        )
        assert opt_mm.solver_status == SolverProofStatus.OPTIMAL
        assert opt_um.solver_status == SolverProofStatus.OPTIMAL
        assert opt_mm.independent_check_passed is True
        assert opt_um.independent_check_passed is True

        cells_mm = sorted({i.cell_hint for i in opt_mm.selected_instances if i.cell_hint})
        cells_um = sorted({i.cell_hint for i in opt_um.selected_instances if i.cell_hint})
        assert cells_mm == cells_um == ["C", "G", "J"]

        assert opt_mm.bundle is not None and opt_um.bundle is not None
        cm = opt_mm.bundle.population_summary[PopulationProfile.ALL_CONNECTED]
        cu = opt_um.bundle.population_summary[PopulationProfile.ALL_CONNECTED]
        assert cm.outgoing_successes == cu.outgoing_successes
        assert cm.joint_successes == cu.joint_successes

    def test_verify_candidate_independently_parity_clearance_and_fallback_area(self) -> None:
        (_, geom_mm, insts_mm, prof_mm), (_, geom_um, insts_um, prof_um) = _make_20x10_pair(
            packet_cells="CG",
            clearance_um=500,
            repeat_pitch_mm=20.0,
            max_copies=2,
        )
        plan = AuditPlan(plan_id="ver-parity")

        # 1) Valid identical candidate passes on BOTH mm and um
        verify_candidate_independently(geom_mm, insts_mm, prof_mm, plan)
        verify_candidate_independently(geom_um, insts_um, prof_um, plan)

        # 2) Clearance violation: duplicate NAME 0.4 mm (400 um) away < 500 um clearance -> MUST REJECT on BOTH!
        #    Widen anchors to full cell height so AnchorSite check passes and step 4's clearance check isolates the bug.
        full_anchors_mm = [
            a.model_copy(
                update={
                    "polygon": _rect(
                        min(p.x for p in a.polygon.points),
                        min(p.y for p in a.polygon.points) - 2.0,
                        max(p.x for p in a.polygon.points),
                        max(p.y for p in a.polygon.points) + 2.0,
                    )
                }
            )
            for a in prof_mm.anchors
        ]
        full_anchors_um = [
            a.model_copy(update={"polygon": _scale_poly(a.polygon, 1000.0)}) for a in full_anchors_mm
        ]
        close_mm = Instance(
            instance_id="too-close",
            type=FieldType.NAME,
            raw="SYNTHAMOL",
            approved_value_ref="SYNTHAMOL",
            polygon=_rect(43.0, 0.4, 57.0, 1.6),  # distance to C-name y=2.0 is 0.4 mm = 400 um < 500 um!
            layer=LayerType.REGISTERED_ARTWORK,
            permission=PlacementPermission.MOVABLE,
            review_state=ReviewState.CONFIRMED,
            cell_hint="C",
        )
        close_um = close_mm.model_copy(update={"polygon": _scale_poly(close_mm.polygon, 1000.0)})
        prof_mm_3 = prof_mm.model_copy(
            update={
                "anchors": full_anchors_mm,
                "repetition_bounds": [RepetitionBounds(field=f, min_copies=1, max_copies=3) for f in FieldType],
            }
        )
        prof_um_3 = prof_um.model_copy(
            update={
                "anchors": full_anchors_um,
                "repetition_bounds": [RepetitionBounds(field=f, min_copies=1, max_copies=3) for f in FieldType],
            }
        )
        with pytest.raises(VerificationDiscrepancyError, match="overlap|conflict"):
            verify_candidate_independently(geom_mm, [*insts_mm, close_mm], prof_mm_3, plan)
        with pytest.raises(VerificationDiscrepancyError, match="overlap|conflict"):
            verify_candidate_independently(geom_um, [*insts_um, close_um], prof_um_3, plan)

        # 3) Fallback raw polygon area overflow (no text_templates): 2 * 4 * 14 * 1.2 = 134.4 mm^2 > 100.0 mm^2
        #    On um geometry, raw area is 134,400,000 um^2 -> divided by 1e6 = 134.4 mm^2 > 100.0 mm^2!
        notpl_mm = prof_mm.model_copy(
            update={"text_templates": [], "area_limits_mm2": {LayerType.REGISTERED_ARTWORK.value: 100.0}}
        )
        notpl_um = prof_um.model_copy(
            update={"text_templates": [], "area_limits_mm2": {LayerType.REGISTERED_ARTWORK.value: 100.0}}
        )
        with pytest.raises(VerificationDiscrepancyError, match="area"):
            verify_candidate_independently(geom_mm, insts_mm, notpl_mm, plan)
        with pytest.raises(VerificationDiscrepancyError, match="area"):
            verify_candidate_independently(geom_um, insts_um, notpl_um, plan)

        # With area limit 140.0 mm^2 (> 134.4 mm^2), BOTH mm and um MUST pass!
        ok_notpl_mm = notpl_mm.model_copy(
            update={"area_limits_mm2": {LayerType.REGISTERED_ARTWORK.value: 140.0}}
        )
        ok_notpl_um = notpl_um.model_copy(
            update={"area_limits_mm2": {LayerType.REGISTERED_ARTWORK.value: 140.0}}
        )
        verify_candidate_independently(geom_mm, insts_mm, ok_notpl_mm, plan)
        verify_candidate_independently(geom_um, insts_um, ok_notpl_um, plan)


class TestUncalibratedPxAndNormalizedRejection:
    @pytest.mark.parametrize("bad_unit", ["px", "normalized"])
    def test_nonzero_physical_tolerances_and_pitch_raise_while_zero_succeeds(self, bad_unit: str) -> None:
        base_geom = build_grid_geometry(rows=1, cols=2, cell_width_mm=20.0, cell_height_mm=10.0)
        geom = _scale_geometry(base_geom, bad_unit, 1.0)
        ev, _ = evaluate_custom_selection(geom, ["A"])
        assert ev is not None
        ret = build_retained_polygon(geom, ["A"], ev.cut_seam_ids)

        inst = Instance(
            instance_id="px-n",
            type=FieldType.NAME,
            raw="DRUG",
            approved_value_ref="DRUG",
            polygon=_rect(2.0, 2.0, 10.0, 5.0),
            observation_state=ObservationState.VISIBLE,
            review_state=ReviewState.CONFIRMED,
            cell_hint="A",
        )
        insts = [
            inst,
            inst.model_copy(update={"instance_id": "px-s", "type": FieldType.STRENGTH, "raw": "10mg", "approved_value_ref": "10mg"}),
            inst.model_copy(update={"instance_id": "px-b", "type": FieldType.BATCH, "raw": "B1", "approved_value_ref": "B1"}),
            inst.model_copy(update={"instance_id": "px-e", "type": FieldType.EXPIRY, "raw": "E1", "approved_value_ref": "E1"}),
        ]
        rev = SourceRevision(
            revision_id=f"rev-{bad_unit}",
            design_id="d-photo",
            product_id="p-photo",
            source_permission="authorized_synthetic",
            artifact_digest="b" * 64,
            width=40.0,
            height=10.0,
            unit=bad_unit,  # type: ignore[arg-type]
            scale_evidence="uncalibrated_photo",
            evidence_level=EvidenceLevel.PHOTO_AUDIT,
            reviewer="pratham",
        )
        plan = AuditPlan(plan_id=f"plan-{bad_unit}")

        # Zero tolerances on px/normalized MUST succeed (preserves photo_audit flow!)
        ok_comp = evaluate_component(
            "A", ["A"], ret, ret, insts, list(FieldType), clearance_um=0, position_uncertainty_mm=0.0, geometry_unit=bad_unit  # type: ignore[arg-type]
        )
        assert ok_comp.status == ComponentStatus.COMPLETE
        ok_aud = run_audit(AuditRequest(revision=rev, geometry=geom, instances=insts, plan=plan))
        assert ok_aud.bundle.population_summary[PopulationProfile.ALL_CONNECTED].total_events == 2

        # Non-zero clearance_um raises everywhere
        with pytest.raises(ValueError, match="uncalibrated|px|normalized"):
            evaluate_component(
                "A", ["A"], ret, ret, insts, list(FieldType), clearance_um=500, geometry_unit=bad_unit  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="uncalibrated|px|normalized"):
            evaluate_component(
                "A", ["A"], ret, ret, insts, list(FieldType), position_uncertainty_mm=0.2, geometry_unit=bad_unit  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="uncalibrated|px|normalized"):
            realize_instances_for_scenario(insts, geom, JointScenario(scenario_id="u0"), repeat_pitch_mm=20.0)

        prof_clr = ProcessProfile(profile_id="p-clr", source="test", clearance_um=500)
        prof_pitch = ProcessProfile(profile_id="p-pitch", source="test", repeat_pitch_mm=20.0)

        for bad_prof in (prof_clr, prof_pitch):
            with pytest.raises(ValueError, match="uncalibrated|px|normalized"):
                run_audit(AuditRequest(revision=rev, geometry=geom, instances=insts, process_profile=bad_prof, plan=plan))
            with pytest.raises(ValueError, match="uncalibrated|px|normalized"):
                replay_single_trace(
                    geom,
                    insts,
                    ReplayTraceSpec(trace_id="t", steps=[ReplayStepSpec(parent_component_cells=["A", "B"], outgoing_cells=["A"])]),
                    JointScenario(scenario_id="u0", is_nominal=True),
                    list(FieldType),
                    process_profile=bad_prof,
                )
            with pytest.raises(ValueError, match="uncalibrated|px|normalized"):
                verify_candidate_independently(geom, insts, bad_prof, plan)

        # Uncalibrated fallback area_limits_mm2 also rejects
        prof_area = ProcessProfile(
            profile_id="p-area",
            source="test",
            area_limits_mm2={LayerType.REGISTERED_ARTWORK.value: 100.0},
        )
        with pytest.raises(ValueError, match="uncalibrated|px|normalized"):
            verify_candidate_independently(geom, insts, prof_area, plan)

        # run_optimize with uncalibrated geometry + DESIGN_SIMULATION rejects physical clearance/pitch
        sim_rev = rev.derive(evidence_level=EvidenceLevel.DESIGN_SIMULATION)
        with pytest.raises(ValueError, match="uncalibrated|px|normalized"):
            run_optimize(
                OptimizeRequest(
                    revision=sim_rev,
                    geometry=geom,
                    instances=insts,
                    process_profile=prof_clr,
                    plan=plan,
                    audit_digest=ok_aud.bundle.bundle_digest,
                )
            )

        # run_budget with blocked sites (target=1.0, zero anchors) must STILL reject uncalibrated units!
        from backend.engine.solver import run_budget
        from shared.schemas import BudgetRequest

        for bad_prof in (prof_clr, prof_pitch, prof_area):
            with pytest.raises(ValueError, match="uncalibrated|px|normalized"):
                run_budget(
                    BudgetRequest(
                        revision=sim_rev,
                        geometry=geom,
                        instances=insts,
                        process_profile=bad_prof,
                        plan=plan,
                        audit_digest=ok_aud.bundle.bundle_digest,
                        target_joint_fraction=1.0,
                    )
                )

    def test_negative_clearance_and_uncertainty_rejected_in_evaluate_component(self) -> None:
        geom = build_grid_geometry(rows=1, cols=2, cell_width_mm=20.0, cell_height_mm=10.0)
        ret = build_retained_polygon(geom, ["A"], ())
        inst = Instance(
            instance_id="neg-n",
            type=FieldType.NAME,
            raw="DRUG",
            approved_value_ref="DRUG",
            polygon=_rect(2.0, 2.0, 10.0, 5.0),
            observation_state=ObservationState.VISIBLE,
            review_state=ReviewState.CONFIRMED,
        )
        with pytest.raises(ValueError, match="clearance_um"):
            evaluate_component("A", ["A"], ret, ret, [inst], [FieldType.NAME], clearance_um=-1)
        with pytest.raises(ValueError, match="position_uncertainty_mm"):
            evaluate_component(
                "A", ["A"], ret, ret, [inst], [FieldType.NAME], clearance_um=500, position_uncertainty_mm=-0.5
            )

    def test_topology_sliver_parity_mm_vs_um(self) -> None:
        from backend.engine.topology import TopologyValidationError, build_cell_graph

        # 100 pm (1e-7 mm == 1e-4 um) shared boundary is below 1 nm (1e-6 mm == 1e-3 um) eps on BOTH units
        sliver_mm = StripGeometry(
            geometry_id="sliver-mm",
            unit="mm",
            oriented_outline=_rect(0.0, 0.0, 20.0, 20.0),
            cells=[
                CellGeometry(cell_id="C1", polygon=_rect(0.0, 0.0, 10.0, 10.0)),
                CellGeometry(cell_id="C2", polygon=_rect(10.0, 10.0 - 1e-7, 20.0, 20.0)),
            ],
            neighbor_pairs=[("C1", "C2")],
        )
        sliver_um = _scale_geometry(sliver_mm, "um", 1000.0)
        with pytest.raises(TopologyValidationError):
            build_cell_graph(sliver_mm)
        with pytest.raises(TopologyValidationError):
            build_cell_graph(sliver_um)

    def test_um_template_on_mm_geometry_parity(self) -> None:
        (rev_mm, geom_mm, insts_mm, prof_mm), (rev_um, geom_um, insts_um, prof_um) = _make_20x10_pair(
            packet_cells="CG",
            clearance_um=500,
            repeat_pitch_mm=None,
            template_unit="um",
            max_copies=3,
        )
        plan = AuditPlan(plan_id="um-tpl-parity")
        aud_mm = run_audit(AuditRequest(revision=rev_mm, geometry=geom_mm, instances=insts_mm, process_profile=prof_mm, plan=plan))
        aud_um = run_audit(AuditRequest(revision=rev_um, geometry=geom_um, instances=insts_um, process_profile=prof_um, plan=plan))
        opt_mm = run_optimize(
            OptimizeRequest(
                revision=rev_mm,
                geometry=geom_mm,
                instances=insts_mm,
                process_profile=prof_mm,
                plan=plan,
                audit_digest=aud_mm.bundle.bundle_digest,
                allow_relocation=False,
            )
        )
        opt_um = run_optimize(
            OptimizeRequest(
                revision=rev_um,
                geometry=geom_um,
                instances=insts_um,
                process_profile=prof_um,
                plan=plan,
                audit_digest=aud_um.bundle.bundle_digest,
                allow_relocation=False,
            )
        )
        assert opt_mm.solver_status == opt_um.solver_status == SolverProofStatus.OPTIMAL
        assert sorted({i.cell_hint for i in opt_mm.selected_instances if i.cell_hint}) == sorted(
            {i.cell_hint for i in opt_um.selected_instances if i.cell_hint}
        ) == ["C", "G", "J"]
