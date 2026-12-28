"""TDD tests for the CP4A engine-to-vision adapter (backend.vision.engine_adapter)."""

from __future__ import annotations

import pytest

from backend.vision.engine_adapter import (
    ResolvedFragmentSpec,
    resolve_events_for_visual_test,
)
from backend.vision.errors import VisualTestError
from backend.vision.types import EngineVisualContext
from shared.schemas.enums import (
    ComponentRole,
    ComponentStatus,
    FieldOutcomeState,
    FieldType,
    LayerType,
    ObservationState,
    PlacementPermission,
    ReviewState,
)
from shared.schemas.fixtures.builder import build_canonical_2x5_design, build_grid_geometry
from shared.schemas.geometry import (
    CellGeometry,
    Point2D,
    Polygon2D,
    SeamPolyline,
    StripGeometry,
)
from shared.schemas.models import Instance, JointScenario


def _rect(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(
        points=[
            Point2D(x=x0, y=y0),
            Point2D(x=x1, y=y0),
            Point2D(x=x1, y=y1),
            Point2D(x=x0, y=y1),
        ]
    )


def _build_multi_char_strip() -> tuple[StripGeometry, list[Instance]]:
    """Build a 1x3 strip with multi-char cell IDs (P01, P02, P03) and zero A-J assumptions."""
    cells = [
        CellGeometry(cell_id="P01", row=0, col=0, polygon=_rect(0.0, 0.0, 20.0, 20.0)),
        CellGeometry(cell_id="P02", row=0, col=1, polygon=_rect(20.0, 0.0, 40.0, 20.0)),
        CellGeometry(cell_id="P03", row=0, col=2, polygon=_rect(40.0, 0.0, 60.0, 20.0)),
    ]
    seams = [
        SeamPolyline(
            seam_id="seam-P01-P02",
            cell_a="P01",
            cell_b="P02",
            points=[Point2D(x=20.0, y=0.0), Point2D(x=20.0, y=20.0)],
        ),
        SeamPolyline(
            seam_id="seam-P02-P03",
            cell_a="P02",
            cell_b="P03",
            points=[Point2D(x=40.0, y=0.0), Point2D(x=40.0, y=20.0)],
        ),
    ]
    geom = StripGeometry(
        geometry_id="strip-multichar-1x3",
        unit="mm",
        oriented_outline=_rect(0.0, 0.0, 60.0, 20.0),
        cells=cells,
        neighbor_pairs=[("P01", "P02"), ("P02", "P03")],
        seam_polylines=seams,
    )

    values = {
        FieldType.NAME: "SYNTHAMOL",
        FieldType.STRENGTH: "500 mg",
        FieldType.BATCH: "LOT M01",
        FieldType.EXPIRY: "EXP 09/2029",
    }
    instances: list[Instance] = []
    # Put full 4-field packet in P01 only
    for idx, ftype in enumerate(FieldType):
        layer = (
            LayerType.VARIABLE_CODER
            if ftype in (FieldType.BATCH, FieldType.EXPIRY)
            else LayerType.REGISTERED_ARTWORK
        )
        fy0 = 2.0 + idx * 4.0
        instances.append(
            Instance(
                instance_id=f"inst-P01-{ftype.value.lower()}",
                type=ftype,
                raw=values[ftype],
                approved_value_ref=values[ftype],
                polygon=_rect(2.0, fy0, 18.0, fy0 + 3.0),
                layer=layer,
                permission=PlacementPermission.LOCKED,
                observation_state=ObservationState.VISIBLE,
                review_state=ReviewState.CONFIRMED,
                cell_hint="P01",
            )
        )
    return geom, instances


class TestResolveEventsForVisualTest:
    def test_canonical_cg_evt_ch_yields_three_distinct_fragments(self) -> None:
        snap = build_canonical_2x5_design("CG")
        fragments = resolve_events_for_visual_test(
            snap.geometry,
            snap.instances,
            ["evt-CH"],
            context=EngineVisualContext(process_profile=snap.process_profile),
        )

        assert len(fragments) == 3
        assert all(isinstance(f, ResolvedFragmentSpec) for f in fragments)

        by_id = {f.component_id: f for f in fragments}
        assert len(by_id) == 3
        assert set(by_id.keys()) == {"out-C_H", "stock-0-A_B_F_G", "stock-1-D_E_I_J"}

        out_frag = by_id["out-C_H"]
        assert out_frag.event_id == "evt-CH"
        assert out_frag.role == ComponentRole.OUTGOING
        assert out_frag.cell_ids == ("C", "H")
        assert out_frag.component_outcome.status == ComponentStatus.COMPLETE
        assert out_frag.geometry_complete is True
        assert len(out_frag.cut_seam_ids) == 4
        assert out_frag.retained_geometry.area == pytest.approx(800.0)
        assert out_frag.scenario_id == "nominal"

        stock0 = by_id["stock-0-A_B_F_G"]
        assert stock0.role == ComponentRole.STOCK
        assert stock0.cell_ids == ("A", "B", "F", "G")
        assert stock0.component_outcome.status == ComponentStatus.COMPLETE
        assert stock0.geometry_complete is True

        stock1 = by_id["stock-1-D_E_I_J"]
        assert stock1.role == ComponentRole.STOCK
        assert stock1.cell_ids == ("D", "E", "I", "J")
        assert stock1.component_outcome.status == ComponentStatus.FAILED_MISSING
        assert stock1.geometry_complete is False

    def test_default_context_records_nominal_illustrative_assumptions(self) -> None:
        snap = build_canonical_2x5_design("CG")
        fragments = resolve_events_for_visual_test(
            snap.geometry,
            snap.instances,
            ["evt-CH"],
            context=None,
        )
        assert len(fragments) == 3
        for frag in fragments:
            assert "nominal_illustrative_assumptions_used" in frag.assumptions
            assert any("scenario_id=nominal" in a for a in frag.assumptions)

    def test_disallowing_nominal_illustrative_without_profile_raises(self) -> None:
        snap = build_canonical_2x5_design("CG")
        ctx = EngineVisualContext(process_profile=None, allow_nominal_illustrative=False)
        with pytest.raises(VisualTestError, match="process_profile"):
            resolve_events_for_visual_test(snap.geometry, snap.instances, ["evt-CH"], context=ctx)

    @pytest.mark.parametrize(
        "bad_events",
        [
            [],
            [""],
            ["   "],
            ["evt-CH", "evt-CH"],
            ["evt-DOES-NOT-EXIST"],
        ],
    )
    def test_rejects_empty_duplicate_or_unknown_event_ids(self, bad_events: list[str]) -> None:
        snap = build_canonical_2x5_design("CG")
        with pytest.raises(VisualTestError):
            resolve_events_for_visual_test(snap.geometry, snap.instances, bad_events)

    def test_seam_kerf_loss_band_and_outer_trim_shrink_geometry_and_flip_completeness(
        self,
    ) -> None:
        snap = build_canonical_2x5_design("CG")
        # In CG, cell C is x in [40, 60], y in [0, 20]. Text in C spans x in [42, 58], y in [2, 17].
        # Give vertical seams bordering C a 6.0 mm kerf (3.0 mm half-loss on each side),
        # which intrudes to x=43 and x=57, cutting text at x=42..58!
        updated_seams = [
            s.model_copy(update={"kerf_width": 6.0}) if s.seam_id in ("seam-B-C", "seam-C-D") else s
            for s in snap.geometry.seam_polylines
        ]
        kerf_geom = snap.geometry.model_copy(update={"seam_polylines": updated_seams})

        frags_kerf = resolve_events_for_visual_test(
            kerf_geom,
            snap.instances,
            ["evt-CH"],
            context=EngineVisualContext(process_profile=snap.process_profile),
        )
        out_kerf = next(f for f in frags_kerf if f.role == ComponentRole.OUTGOING)
        assert out_kerf.retained_geometry.area < out_kerf.unclipped_geometry.area
        assert out_kerf.component_outcome.status == ComponentStatus.FAILED_MISSING
        assert out_kerf.geometry_complete is False

        # Test scenario.seam_loss_band shrinking geometry and flipping completeness
        ctx_band = EngineVisualContext(
            process_profile=snap.process_profile,
            scenario=JointScenario(scenario_id="loss-3mm", seam_loss_band=3.0),
        )
        frags_band = resolve_events_for_visual_test(
            snap.geometry,
            snap.instances,
            ["evt-CH"],
            context=ctx_band,
        )
        out_band = next(f for f in frags_band if f.role == ComponentRole.OUTGOING)
        assert out_band.retained_geometry.area < out_band.unclipped_geometry.area
        assert out_band.geometry_complete is False
        assert out_band.scenario_id == "loss-3mm"

        # Test outer_trim_mm shrinking outer perimeter (y=0..2.5 cuts top NAME text at y=2..5)
        ctx_trim = EngineVisualContext(
            process_profile=snap.process_profile,
            outer_trim_mm=2.5,
        )
        frags_trim = resolve_events_for_visual_test(
            snap.geometry,
            snap.instances,
            ["evt-CH"],
            context=ctx_trim,
        )
        out_trim = next(f for f in frags_trim if f.role == ComponentRole.OUTGOING)
        assert out_trim.retained_geometry.area < out_trim.unclipped_geometry.area
        assert out_trim.geometry_complete is False

    def test_scenario_drift_reflected_identically_in_realized_instances_and_outcome(self) -> None:
        snap = build_canonical_2x5_design("CG")
        # Artwork shifts +1.0 mm right (still inside [40, 60] since [42, 58] -> [43, 59]),
        # coder shifts +4.0 mm relative to foil -> total +5.0 mm ([42, 58] -> [47, 63], crossing x=60!)
        scenario_rel = JointScenario(
            scenario_id="drift-rel",
            artwork_dx=1.0,
            coder_dx=4.0,
            coder_relative_to_foil=True,
        )
        frags_rel = resolve_events_for_visual_test(
            snap.geometry,
            snap.instances,
            ["evt-CH"],
            context=EngineVisualContext(
                process_profile=snap.process_profile,
                scenario=scenario_rel,
            ),
        )
        out_rel = next(f for f in frags_rel if f.role == ComponentRole.OUTGOING)
        name_inst = next(i for i in out_rel.realized_instances if i.instance_id == "inst-CG-C-name")
        batch_inst = next(
            i for i in out_rel.realized_instances if i.instance_id == "inst-CG-C-batch"
        )
        # Registered artwork moved by +1.0 (42 -> 43); variable coder moved by +1.0 + 4.0 = +5.0 (42 -> 47)
        assert min(p.x for p in name_inst.polygon.points) == pytest.approx(43.0)
        assert min(p.x for p in batch_inst.polygon.points) == pytest.approx(47.0)
        assert max(p.x for p in batch_inst.polygon.points) == pytest.approx(63.0)
        assert out_rel.geometry_complete is False

        # With coder_relative_to_foil=False and coder_dx=1.5, coder moves only +1.5 (42..58 -> 43.5..59.5)
        # so ALL 4 fields stay strictly inside C ([40, 60])!
        scenario_abs = JointScenario(
            scenario_id="drift-abs",
            artwork_dx=1.0,
            coder_dx=1.5,
            coder_relative_to_foil=False,
        )
        frags_abs = resolve_events_for_visual_test(
            snap.geometry,
            snap.instances,
            ["evt-CH"],
            context=EngineVisualContext(
                process_profile=snap.process_profile,
                scenario=scenario_abs,
            ),
        )
        out_abs = next(f for f in frags_abs if f.role == ComponentRole.OUTGOING)
        batch_abs = next(
            i for i in out_abs.realized_instances if i.instance_id == "inst-CG-C-batch"
        )
        assert min(p.x for p in batch_abs.polygon.points) == pytest.approx(43.5)
        assert out_abs.geometry_complete is True

    def test_unresolved_unknown_instance_maps_to_geometry_complete_none(self) -> None:
        snap = build_canonical_2x5_design("CG")
        # Mark C's EXPIRY as UNREVIEWED (still inside C's nominal footprint -> UNKNOWN, not MISSING)
        modified_instances = [
            inst.model_copy(update={"review_state": ReviewState.UNREVIEWED})
            if inst.instance_id == "inst-CG-C-expiry"
            else inst
            for inst in snap.instances
        ]

        frags = resolve_events_for_visual_test(
            snap.geometry,
            modified_instances,
            ["evt-CH"],
            context=EngineVisualContext(process_profile=snap.process_profile),
        )
        out_frag = next(f for f in frags if f.role == ComponentRole.OUTGOING)
        assert out_frag.component_outcome.status == ComponentStatus.UNRESOLVED_UNKNOWN
        assert out_frag.geometry_complete is None
        expiry_fo = next(
            fo for fo in out_frag.component_outcome.field_outcomes if fo.field == FieldType.EXPIRY
        )
        assert expiry_fo.state == FieldOutcomeState.UNKNOWN

    def test_non_2x5_and_multi_char_cell_ids_resolve_strictly_without_aj_assumptions(self) -> None:
        # 1. Multi-char cell IDs resolved from SeparationEventSpec (evt-P01_P02)
        geom, instances = _build_multi_char_strip()
        frags_enum = resolve_events_for_visual_test(geom, instances, ["evt-P01_P02"])
        assert len(frags_enum) == 2
        by_id = {f.component_id: f for f in frags_enum}
        assert set(by_id.keys()) == {"out-P01_P02", "stock-0-P03"}
        assert by_id["out-P01_P02"].cell_ids == ("P01", "P02")
        assert by_id["out-P01_P02"].geometry_complete is True
        assert by_id["stock-0-P03"].cell_ids == ("P03",)
        assert by_id["stock-0-P03"].geometry_complete is False

        # 2. Larger 3x4 grid resolved via custom_selections even with tight enumeration cap
        grid_3x4 = build_grid_geometry(rows=3, cols=4, cell_width_mm=20.0, cell_height_mm=20.0)
        ctx_custom = EngineVisualContext(
            max_cells_enumerate=4,  # 12 > 4, but custom_selections bypasses full enumeration!
            custom_selections={"custom-top-pair": ["A", "B"]},
        )
        frags_custom = resolve_events_for_visual_test(
            grid_3x4,
            [],
            ["custom-top-pair"],
            context=ctx_custom,
        )
        assert len(frags_custom) == 2
        out_custom = next(f for f in frags_custom if f.role == ComponentRole.OUTGOING)
        assert out_custom.event_id == "custom-top-pair"
        assert out_custom.component_id == "out-A_B"
        assert out_custom.cell_ids == ("A", "B")
        assert out_custom.geometry_complete is False

    def test_oversized_grid_guard_rejects_unbounded_enumeration_without_custom_selections(
        self,
    ) -> None:
        # 4x4 = 16 cells > default max_cells_enumerate=15
        grid_4x4 = build_grid_geometry(rows=4, cols=4, cell_width_mm=20.0, cell_height_mm=20.0)
        with pytest.raises(VisualTestError, match="custom_selections"):
            resolve_events_for_visual_test(grid_4x4, [], ["evt-AB"])

        # Also enforce max_events_enumerate even when cell count is within cap (2x5 has 274 events)
        snap = build_canonical_2x5_design("CG")
        ctx_small_cap = EngineVisualContext(
            process_profile=snap.process_profile,
            max_cells_enumerate=10,
            max_events_enumerate=50,
        )
        with pytest.raises(VisualTestError, match="custom_selections"):
            resolve_events_for_visual_test(
                snap.geometry,
                snap.instances,
                ["evt-CH"],
                context=ctx_small_cap,
            )

    def test_invalid_custom_selection_raises_visual_test_error(self) -> None:
        snap = build_canonical_2x5_design("CG")
        # Disconnected cells A and J cannot form a valid outgoing piece
        ctx_bad = EngineVisualContext(
            process_profile=snap.process_profile,
            custom_selections={"bad-disconnected": ["A", "J"]},
        )
        with pytest.raises(VisualTestError, match="disconnected_selection"):
            resolve_events_for_visual_test(
                snap.geometry,
                snap.instances,
                ["bad-disconnected"],
                context=ctx_bad,
            )

    def test_master_contradiction_raises_visual_test_error(self) -> None:
        snap = build_canonical_2x5_design("CG")
        conflicting = [
            inst.model_copy(
                update={
                    "raw": "LOT CONFLICT99",
                    "approved_value_ref": "LOT CONFLICT99",
                }
            )
            if inst.instance_id == "inst-CG-G-batch"
            else inst
            for inst in snap.instances
        ]
        with pytest.raises(VisualTestError, match="Contradictory master values"):
            resolve_events_for_visual_test(
                snap.geometry,
                conflicting,
                ["evt-CH"],
                context=EngineVisualContext(process_profile=snap.process_profile),
            )

    def test_forwards_clearance_uncertainty_prefixes_pairing_and_repeat_pitch(self) -> None:
        snap = build_canonical_2x5_design("CG")
        assert snap.process_profile is not None

        # position_uncertainty_mm=2.5 pushes pessimistic box of [42..58] outside [40..60] -> UNKNOWN
        ctx_uncert = EngineVisualContext(
            process_profile=snap.process_profile,
            position_uncertainty_mm=2.5,
        )
        frags_u = resolve_events_for_visual_test(
            snap.geometry, snap.instances, ["evt-CH"], context=ctx_uncert
        )
        out_u = next(f for f in frags_u if f.role == ComponentRole.OUTGOING)
        assert out_u.component_outcome.status == ComponentStatus.UNRESOLVED_UNKNOWN
        assert out_u.geometry_complete is None

        # clearance_um=2500 (2.5 mm) pushes nominal required box outside [40..60] -> FAILED_MISSING
        profile_clr = snap.process_profile.model_copy(update={"clearance_um": 2500})
        frags_clr = resolve_events_for_visual_test(
            snap.geometry,
            snap.instances,
            ["evt-CH"],
            context=EngineVisualContext(process_profile=profile_clr),
        )
        out_clr = next(f for f in frags_clr if f.role == ComponentRole.OUTGOING)
        assert out_clr.component_outcome.status == ComponentStatus.FAILED_MISSING
        assert out_clr.geometry_complete is False

        # mandatory_prefixes mismatch on BATCH ("BATCH:" vs "LOT SL2601") -> FAILED_MISSING
        ctx_pref = EngineVisualContext(
            process_profile=snap.process_profile,
            mandatory_prefixes={FieldType.BATCH: "BATCH:"},
        )
        frags_pref = resolve_events_for_visual_test(
            snap.geometry, snap.instances, ["evt-CH"], context=ctx_pref
        )
        out_pref = next(f for f in frags_pref if f.role == ComponentRole.OUTGOING)
        assert out_pref.geometry_complete is False
        assert any("mandatory_prefixes=BATCH:BATCH:" in a for a in out_pref.assumptions)

        # Multiple events in one call preserve requested order and distinct fragment counts
        frags_multi = resolve_events_for_visual_test(
            snap.geometry,
            snap.instances,
            ["evt-CH", "evt-C"],
            context=EngineVisualContext(process_profile=snap.process_profile),
        )
        assert len(frags_multi) == 5
        assert [f.event_id for f in frags_multi] == [
            "evt-CH",
            "evt-CH",
            "evt-CH",
            "evt-C",
            "evt-C",
        ]
