from __future__ import annotations

import pytest

from backend.engine.containment import (
    MasterContradictionError,
    build_retained_polygon,
    check_master_consistency,
    evaluate_component,
    evaluate_event,
    realize_instances_for_scenario,
)
from backend.engine.topology import evaluate_custom_selection
from shared.schemas import (
    ComponentStatus,
    FieldOutcomeState,
    FieldType,
    Instance,
    JointScenario,
    LayerType,
    MissingReason,
    ObservationState,
    Point2D,
    Polygon2D,
    ReviewState,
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


def _confirmed_inst(
    inst_id: str,
    ftype: FieldType,
    poly: Polygon2D,
    raw: str = "VAL",
    approved: str | None = None,
    layer: LayerType = LayerType.REGISTERED_ARTWORK,
    group: str | None = None,
) -> Instance:
    return Instance(
        instance_id=inst_id,
        type=ftype,
        raw=raw,
        approved_value_ref=approved or raw,
        semantic_group=group,
        polygon=poly,
        layer=layer,
        observation_state=ObservationState.VISIBLE,
        review_state=ReviewState.CONFIRMED,
    )


class TestConcaveAndBoundaryArithmetic:
    def test_concave_l_piece_rejects_absent_corner_and_severed_center_report_p22(self) -> None:
        geom = build_grid_geometry(rows=2, cols=5)  # each cell 20x20 mm
        ev, reason = evaluate_custom_selection(geom, ["A", "F", "G"])
        assert reason is None and ev is not None

        retained = build_retained_polygon(geom, ev.outgoing_cells, ev.cut_seam_ids, extra_seam_loss_mm=1.0)

        # Placed inside absent cell B ([20..40] x [0..20]) -> inside L's bounding box [0..40]x[0..40], MUST FAIL
        in_absent_b = _confirmed_inst("in-B", FieldType.NAME, _rect(22.0, 2.0, 35.0, 6.0), "SYNTHAMOL")
        # Placed straddling removed 1.0 mm seam band on A's right edge x=20: [17.0..19.5], center x=18.25 is inside [0..19]!
        center_inside_over_band = _confirmed_inst("straddle", FieldType.BATCH, _rect(17.0, 5.0, 19.5, 8.0), "LOT 1")
        # Valid interior marks for STRENGTH and EXPIRY inside F
        ok_strength = _confirmed_inst("ok-s", FieldType.STRENGTH, _rect(2.0, 22.0, 15.0, 25.0), "500 mg")
        ok_exp = _confirmed_inst("ok-e", FieldType.EXPIRY, _rect(2.0, 27.0, 15.0, 30.0), "EXP 12/28")

        comp = evaluate_component(
            component_id="out-AFG",
            cell_ids=list(ev.outgoing_cells),
            retained_poly=retained,
            unclipped_poly=build_retained_polygon(geom, ev.outgoing_cells, ()),
            instances=[in_absent_b, center_inside_over_band, ok_strength, ok_exp],
            required_fields=list(FieldType),
        )
        by_field = {fo.field: fo for fo in comp.field_outcomes}
        assert by_field[FieldType.NAME].state == FieldOutcomeState.MISSING
        assert by_field[FieldType.NAME].missing_reason == MissingReason.OUTSIDE
        assert by_field[FieldType.BATCH].state == FieldOutcomeState.MISSING
        assert by_field[FieldType.BATCH].missing_reason == MissingReason.WITHIN_LOSS_BAND
        assert by_field[FieldType.STRENGTH].state == FieldOutcomeState.PRESERVED
        assert by_field[FieldType.EXPIRY].state == FieldOutcomeState.PRESERVED
        assert comp.status == ComponentStatus.FAILED_MISSING

    def test_exact_inset_touch_passes_one_micrometre_overrun_fails_and_uncertainty_unknown_report_p22(self) -> None:
        geom = build_grid_geometry(rows=2, cols=5)
        ev, _ = evaluate_custom_selection(geom, ["A"])
        assert ev is not None
        # Cell A is [0..20]x[0..20]; exposed seams A-B (x=20) and A-F (y=20) lose 1.0 mm -> retained [0..19]x[0..19]
        retained = build_retained_polygon(geom, ev.outgoing_cells, ev.cut_seam_ids, extra_seam_loss_mm=1.0)
        unclipped = build_retained_polygon(geom, ev.outgoing_cells, ())

        # Clearance = 500 um (0.5 mm) -> allowed right edge is x = 18.500 mm
        touch_exact = _confirmed_inst("touch", FieldType.NAME, _rect(2.0, 2.0, 18.5, 5.0), "DRUG")
        overrun_1um = _confirmed_inst("overrun", FieldType.STRENGTH, _rect(2.0, 6.0, 18.501, 9.0), "10 mg")
        ok_b = _confirmed_inst("b", FieldType.BATCH, _rect(2.0, 10.0, 10.0, 12.0), "LOT 1")
        ok_e = _confirmed_inst("e", FieldType.EXPIRY, _rect(2.0, 13.0, 10.0, 15.0), "EXP 01/29")

        comp = evaluate_component(
            component_id="out-A",
            cell_ids=["A"],
            retained_poly=retained,
            unclipped_poly=unclipped,
            instances=[touch_exact, overrun_1um, ok_b, ok_e],
            required_fields=list(FieldType),
            clearance_um=500,
        )
        by_field = {fo.field: fo for fo in comp.field_outcomes}
        assert by_field[FieldType.NAME].state == FieldOutcomeState.PRESERVED
        assert by_field[FieldType.STRENGTH].state == FieldOutcomeState.MISSING
        assert by_field[FieldType.STRENGTH].missing_reason == MissingReason.WITHIN_LOSS_BAND

        # Larger loss band (1.2 mm) cannot improve any field
        retained_worse = build_retained_polygon(geom, ev.outgoing_cells, ev.cut_seam_ids, extra_seam_loss_mm=1.2)
        comp_worse = evaluate_component(
            component_id="out-A-worse",
            cell_ids=["A"],
            retained_poly=retained_worse,
            unclipped_poly=unclipped,
            instances=[touch_exact, overrun_1um, ok_b, ok_e],
            required_fields=list(FieldType),
            clearance_um=500,
        )
        for fo_before, fo_after in zip(comp.field_outcomes, comp_worse.field_outcomes, strict=True):
            if fo_before.state == FieldOutcomeState.MISSING:
                assert fo_after.state == FieldOutcomeState.MISSING

        # Material coordinate uncertainty (0.2 mm) crossing the 18.5 mm inset boundary -> UNKNOWN
        uncertain_edge = _confirmed_inst("unc", FieldType.NAME, _rect(2.0, 2.0, 18.4, 5.0), "DRUG")
        comp_unc = evaluate_component(
            component_id="out-A-unc",
            cell_ids=["A"],
            retained_poly=retained,
            unclipped_poly=unclipped,
            instances=[uncertain_edge, ok_b, ok_e, _confirmed_inst("s", FieldType.STRENGTH, _rect(2, 6, 10, 8), "10 mg")],
            required_fields=list(FieldType),
            clearance_um=500,
            position_uncertainty_mm=0.2,
        )
        by_unc = {fo.field: fo for fo in comp_unc.field_outcomes}
        assert by_unc[FieldType.NAME].state == FieldOutcomeState.UNKNOWN
        assert comp_unc.status == ComponentStatus.UNRESOLVED_UNKNOWN


class TestContextDuplicatesAndMasterConsistency:
    def test_clipped_duplicate_rescued_by_complete_duplicate_and_prefix_enforced_report_p22(self) -> None:
        geom = build_grid_geometry(rows=2, cols=5)
        ev, _ = evaluate_custom_selection(geom, ["A"])
        assert ev is not None
        retained = build_retained_polygon(geom, ["A"], ev.cut_seam_ids)

        partial_exp = Instance(
            instance_id="exp-partial",
            type=FieldType.EXPIRY,
            raw="EXP 12/",
            approved_value_ref="EXP 12/2028",
            polygon=_rect(2, 2, 10, 4),
            observation_state=ObservationState.PARTIAL,
            review_state=ReviewState.CONFIRMED,
        )
        # Missing mandatory prefix "EXP "
        no_prefix_exp = _confirmed_inst("exp-noprefix", FieldType.EXPIRY, _rect(2, 5, 10, 7), "12/2028", "EXP 12/2028")
        others = [
            _confirmed_inst("n", FieldType.NAME, _rect(2, 8, 12, 10), "DRUG", group="pair-1"),
            _confirmed_inst("s", FieldType.STRENGTH, _rect(2, 11, 12, 13), "10 mg", group="pair-2"),  # mismatched group!
            _confirmed_inst("b", FieldType.BATCH, _rect(2, 14, 12, 16), "LOT 1"),
        ]

        comp_fail = evaluate_component(
            component_id="out-A",
            cell_ids=["A"],
            retained_poly=retained,
            unclipped_poly=retained,
            instances=[partial_exp, no_prefix_exp, *others],
            required_fields=list(FieldType),
            mandatory_prefixes={FieldType.EXPIRY: "EXP "},
            require_paired_name_strength=True,
        )
        by_f = {fo.field: fo for fo in comp_fail.field_outcomes}
        assert by_f[FieldType.EXPIRY].state == FieldOutcomeState.MISSING
        assert by_f[FieldType.NAME].state == FieldOutcomeState.MISSING
        assert by_f[FieldType.STRENGTH].state == FieldOutcomeState.MISSING

        # Add valid complete duplicate EXPIRY + matching strength group -> all PRESERVED!
        valid_exp = _confirmed_inst("exp-ok", FieldType.EXPIRY, _rect(2, 17, 15, 19), "EXP 12/2028")
        valid_s = _confirmed_inst("s-ok", FieldType.STRENGTH, _rect(13, 8, 18, 10), "10 mg", group="pair-1")
        comp_ok = evaluate_component(
            component_id="out-A-ok",
            cell_ids=["A"],
            retained_poly=retained,
            unclipped_poly=retained,
            instances=[partial_exp, no_prefix_exp, valid_exp, valid_s, *others],
            required_fields=list(FieldType),
            mandatory_prefixes={FieldType.EXPIRY: "EXP "},
            require_paired_name_strength=True,
        )
        assert comp_ok.status == ComponentStatus.COMPLETE

    def test_conflicting_lots_block_comparison_report_p7_p22(self) -> None:
        b1 = _confirmed_inst("b1", FieldType.BATCH, _rect(2, 2, 10, 4), "LOT A", approved="LOT A")
        b2 = _confirmed_inst("b2", FieldType.BATCH, _rect(22, 2, 30, 4), "LOT B", approved="LOT B")
        with pytest.raises(MasterContradictionError):
            check_master_consistency([b1, b2])


class TestLayerOffsetsRepeatingFoilAndNoStockPooling:
    def test_relative_vs_absolute_coder_offsets_and_repeating_phase_invariance_report_p9_p22(self) -> None:
        geom = build_grid_geometry(rows=1, cols=2)  # [0..40] x [0..20]
        coder_inst = _confirmed_inst(
            "c1",
            FieldType.EXPIRY,
            _rect(10.0, 5.0, 18.0, 8.0),
            "EXP 01/29",
            layer=LayerType.VARIABLE_CODER,
        )

        # Relative to foil: +0.2 artwork + +0.1 coder = +0.3 mm total shift (Report p. 9)
        rel_u = JointScenario(scenario_id="rel", artwork_dx=0.2, coder_dx=0.1, coder_relative_to_foil=True)
        rel_realized = realize_instances_for_scenario([coder_inst], geom, rel_u)
        assert min(p.x for p in rel_realized[0].polygon.points) == pytest.approx(10.3)

        # Absolute to tooling: coder shifts by +0.1 mm only
        abs_u = JointScenario(scenario_id="abs", artwork_dx=0.2, coder_dx=0.1, coder_relative_to_foil=False)
        abs_realized = realize_instances_for_scenario([coder_inst], geom, abs_u)
        assert min(p.x for p in abs_realized[0].polygon.points) == pytest.approx(10.1)

        # Repeating foil tile with pitch L=20 mm across full uniform phase cycle [0, 4, 8, 12, 16]:
        # Global translation d=4 mm permutes the cycle and leaves min and mean invariant!
        tile_inst = _confirmed_inst(
            "tile-name",
            FieldType.NAME,
            _rect(2.0, 2.0, 12.0, 6.0),
            "SYNTHAMOL",
            layer=LayerType.REPEATING_FOIL,
        )
        ev, _ = evaluate_custom_selection(geom, ["A"])
        assert ev is not None
        retained_a = build_retained_polygon(geom, ["A"], ev.cut_seam_ids)

        phases = [0.0, 4.0, 8.0, 12.0, 16.0]
        scores_base: list[int] = []
        scores_shifted: list[int] = []
        for phi in phases:
            u1 = JointScenario(scenario_id=f"p-{phi}", phase_offset=phi)
            r1 = realize_instances_for_scenario([tile_inst], geom, u1, repeat_pitch_mm=20.0)
            c1 = evaluate_component("A", ["A"], retained_a, retained_a, r1, [FieldType.NAME])
            scores_base.append(1 if c1.is_complete else 0)

            u2 = JointScenario(scenario_id=f"ps-{phi}", phase_offset=(phi + 4.0) % 20.0)
            r2 = realize_instances_for_scenario([tile_inst], geom, u2, repeat_pitch_mm=20.0)
            c2 = evaluate_component("A", ["A"], retained_a, retained_a, r2, [FieldType.NAME])
            scores_shifted.append(1 if c2.is_complete else 0)

        assert sorted(scores_base) == sorted(scores_shifted)
        assert min(scores_base) == min(scores_shifted)
        assert sum(scores_base) / len(scores_base) == pytest.approx(sum(scores_shifted) / len(scores_shifted))

    def test_ch_event_on_cg_baseline_and_no_pooling_across_stock_pieces_report_p11_p22(self) -> None:
        cg = build_canonical_2x5_design("CG")
        ev, _ = evaluate_custom_selection(cg.geometry, ["C", "H"])
        assert ev is not None
        outcome = evaluate_event(
            geometry=cg.geometry,
            event=ev,
            instances=cg.instances,
            scenario=JointScenario(scenario_id="nominal", is_nominal=True),
            required_fields=list(FieldType),
        )
        assert outcome.outgoing_passes is True
        assert outcome.stock_passes is False
        assert outcome.joint_passes is False
        assert outcome.incomplete_stock_units == 4  # DEIJ has 4 pockets

        # Split BATCH on ABFG (A) and EXPIRY on DEIJ (J), with NAME+STRENGTH on C, A, J -> still fails stock!
        pooled_trap = [
            *(i for i in cg.instances if i.cell_hint == "C"),
            _confirmed_inst("a-n", FieldType.NAME, _rect(2, 2, 18, 5), "SYNTHAMOL"),
            _confirmed_inst("a-s", FieldType.STRENGTH, _rect(2, 6, 18, 9), "500 mg"),
            _confirmed_inst("a-b", FieldType.BATCH, _rect(2, 10, 18, 13), "LOT SL2601"),
            _confirmed_inst("j-n", FieldType.NAME, _rect(82, 22, 98, 25), "SYNTHAMOL"),
            _confirmed_inst("j-s", FieldType.STRENGTH, _rect(82, 26, 98, 29), "500 mg"),
            _confirmed_inst("j-e", FieldType.EXPIRY, _rect(82, 34, 98, 37), "EXP 12/2028"),
        ]
        trap_outcome = evaluate_event(
            geometry=cg.geometry,
            event=ev,
            instances=pooled_trap,
            scenario=JointScenario(scenario_id="nominal", is_nominal=True),
            required_fields=list(FieldType),
        )
        assert trap_outcome.outgoing_passes is True
        assert trap_outcome.stock_passes is False
        assert trap_outcome.joint_passes is False
        assert trap_outcome.incomplete_stock_units == 8  # Both ABFG (4) and DEIJ (4) are incomplete!
