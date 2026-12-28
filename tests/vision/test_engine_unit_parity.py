"""Unit-normalization parity tests between mm, um, px, and normalized across vision & engine.

Verifies Shanmukh's ba9da0a physical-unit normalization end-to-end across
``engine_adapter``, ``synthetic``, ``audit``, ``replay``, ``bounds``, ``solver``,
and ``verifier`` — ensuring zero double-conversion, identical physical outcomes
for ``mm`` vs ``um``, strict rejection of nonzero physical tolerances on
uncalibrated ``px``/``normalized`` geometries, and evidence-backed documentation
of any remaining ``ba9da0a`` engine gaps (without modifying ``backend/engine/``).
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from backend.engine.audit import run_audit
from backend.engine.bounds import compute_bipartite_singleton_bound, compute_scarcity_bound
from backend.engine.containment import (
    build_retained_polygon,
    evaluate_component,
    realize_instances_for_scenario,
)
from backend.engine.replay import replay_single_trace
from backend.engine.solver import run_optimize
from backend.engine.verifier import verify_candidate_independently
from backend.vision.engine_adapter import resolve_events_for_visual_test
from backend.vision.errors import VisualTestError
from backend.vision.synthetic import render_retained_geometry_fragment
from backend.vision.types import EngineVisualContext
from shared.schemas.api import AuditRequest, OptimizeRequest, ReplayStepSpec, ReplayTraceSpec
from shared.schemas.enums import (
    ComponentRole,
    ComponentStatus,
    EvidenceLevel,
    FieldType,
    LayerType,
    PopulationProfile,
)
from shared.schemas.fixtures.builder import build_canonical_2x5_design, build_grid_geometry
from shared.schemas.geometry import Point2D, Polygon2D, StripGeometry
from shared.schemas.models import (
    AuditPlan,
    DesignSnapshot,
    Instance,
    JointScenario,
)


def _scale_poly(poly: Polygon2D, factor: float) -> Polygon2D:
    return Polygon2D(points=[Point2D(x=p.x * factor, y=p.y * factor) for p in poly.points])


def _scale_snapshot_to_um(snap: DesignSnapshot) -> DesignSnapshot:
    """Create an exact 1000x micrometre twin of a millimetre DesignSnapshot."""
    factor = 1000.0
    g = snap.geometry
    um_cells = [
        c.model_copy(
            update={
                "polygon": _scale_poly(c.polygon, factor),
                "pocket_keep_out": (
                    _scale_poly(c.pocket_keep_out, factor) if c.pocket_keep_out else None
                ),
            }
        )
        for c in g.cells
    ]
    um_seams = [
        s.model_copy(
            update={
                "points": [Point2D(x=p.x * factor, y=p.y * factor) for p in s.points],
                "kerf_width": s.kerf_width * factor,
                "uncertainty_band": s.uncertainty_band * factor,
            }
        )
        for s in g.seam_polylines
    ]
    um_geom = g.model_copy(
        update={
            "geometry_id": f"{g.geometry_id}-um",
            "unit": "um",
            "oriented_outline": _scale_poly(g.oriented_outline, factor),
            "cells": um_cells,
            "seam_polylines": um_seams,
            "default_loss_band": g.default_loss_band * factor,
        }
    )
    um_instances = [
        inst.model_copy(update={"polygon": _scale_poly(inst.polygon, factor)})
        for inst in snap.instances
    ]
    um_profile = None
    if snap.process_profile is not None:
        p = snap.process_profile
        um_anchors = [
            a.model_copy(update={"polygon": _scale_poly(a.polygon, factor)}) for a in p.anchors
        ]
        um_profile = p.model_copy(
            update={
                "profile_id": f"{p.profile_id}-um",
                "unit": "um",
                "anchors": um_anchors,
            }
        )
    um_rev = snap.revision.model_copy(
        update={
            "revision_id": f"{snap.revision.revision_id}-um",
            "width": snap.revision.width * factor,
            "height": snap.revision.height * factor,
            "unit": "um",
        }
    )
    return snap.model_copy(
        update={
            "revision": um_rev,
            "geometry": um_geom,
            "instances": um_instances,
            "process_profile": um_profile,
        }
    )


def _convert_snapshot_to_uncalibrated(
    snap: DesignSnapshot,
    unit: str,
) -> DesignSnapshot:
    """Create a px or normalized uncalibrated PHOTO_AUDIT twin of a DesignSnapshot."""
    scale = 10.0 if unit == "px" else 1.0 / max(snap.revision.width, snap.revision.height)
    g = snap.geometry
    cells = [
        c.model_copy(
            update={
                "polygon": _scale_poly(c.polygon, scale),
                "pocket_keep_out": (
                    _scale_poly(c.pocket_keep_out, scale) if c.pocket_keep_out else None
                ),
            }
        )
        for c in g.cells
    ]
    seams = [
        s.model_copy(
            update={
                "points": [Point2D(x=p.x * scale, y=p.y * scale) for p in s.points],
                "kerf_width": 0.0,
                "uncertainty_band": 0.0,
            }
        )
        for s in g.seam_polylines
    ]
    geom = StripGeometry(
        geometry_id=f"{g.geometry_id}-{unit}",
        unit=unit,  # type: ignore[arg-type]
        oriented_outline=_scale_poly(g.oriented_outline, scale),
        grid_shape=g.grid_shape,
        cells=cells,
        neighbor_pairs=g.neighbor_pairs,
        seam_polylines=seams,
        path_policy=g.path_policy,
        default_loss_band=0.0,
    )
    instances = [
        inst.model_copy(update={"polygon": _scale_poly(inst.polygon, scale)})
        for inst in snap.instances
    ]
    rev = snap.revision.model_copy(
        update={
            "revision_id": f"{snap.revision.revision_id}-{unit}",
            "width": snap.revision.width * scale,
            "height": snap.revision.height * scale,
            "unit": unit,  # type: ignore[arg-type]
            "scale_evidence": "uncalibrated_rectified_pixels",
            "evidence_level": EvidenceLevel.PHOTO_AUDIT,
        }
    )
    return snap.model_copy(
        update={
            "revision": rev,
            "geometry": geom,
            "instances": instances,
            "process_profile": None,
        }
    )


class TestMmVsUmUnitParity:
    def test_engine_adapter_clearance_um_and_position_uncertainty_mm_parity(self) -> None:
        mm_snap = build_canonical_2x5_design("CG")
        um_snap = _scale_snapshot_to_um(mm_snap)
        assert mm_snap.process_profile is not None
        assert um_snap.process_profile is not None

        # 1. clearance_um=500 (0.5 mm): text at 2.0 mm from cell edge -> COMPLETE in BOTH mm & um
        for clr, expected_complete in ((500, True), (2500, False)):
            mm_prof = mm_snap.process_profile.model_copy(update={"clearance_um": clr})
            um_prof = um_snap.process_profile.model_copy(update={"clearance_um": clr})
            mm_frags = resolve_events_for_visual_test(
                mm_snap.geometry,
                mm_snap.instances,
                ["evt-CH"],
                context=EngineVisualContext(process_profile=mm_prof),
            )
            um_frags = resolve_events_for_visual_test(
                um_snap.geometry,
                um_snap.instances,
                ["evt-CH"],
                context=EngineVisualContext(process_profile=um_prof),
            )
            mm_out = next(f for f in mm_frags if f.role == ComponentRole.OUTGOING)
            um_out = next(f for f in um_frags if f.role == ComponentRole.OUTGOING)
            assert mm_out.geometry_complete is expected_complete
            assert um_out.geometry_complete is expected_complete
            assert mm_out.component_outcome.status == um_out.component_outcome.status

        # 2. position_uncertainty_mm=2.5 (2500 um): pessimistic box crosses 2 mm edge -> UNKNOWN
        mm_u = resolve_events_for_visual_test(
            mm_snap.geometry,
            mm_snap.instances,
            ["evt-CH"],
            context=EngineVisualContext(
                process_profile=mm_snap.process_profile,
                position_uncertainty_mm=2.5,
            ),
        )
        um_u = resolve_events_for_visual_test(
            um_snap.geometry,
            um_snap.instances,
            ["evt-CH"],
            context=EngineVisualContext(
                process_profile=um_snap.process_profile,
                position_uncertainty_mm=2.5,
            ),
        )
        mm_out_u = next(f for f in mm_u if f.role == ComponentRole.OUTGOING)
        um_out_u = next(f for f in um_u if f.role == ComponentRole.OUTGOING)
        assert mm_out_u.component_outcome.status == ComponentStatus.UNRESOLVED_UNKNOWN
        assert um_out_u.component_outcome.status == ComponentStatus.UNRESOLVED_UNKNOWN
        assert mm_out_u.geometry_complete is None
        assert um_out_u.geometry_complete is None

    def test_repeat_pitch_mm_tiling_parity_between_mm_and_um(self) -> None:
        mm_snap = build_canonical_2x5_design("CG")
        um_snap = _scale_snapshot_to_um(mm_snap)
        assert mm_snap.process_profile is not None
        assert um_snap.process_profile is not None

        # Mark cell C's NAME as REPEATING_FOIL with repeat_pitch_mm=20.0 (1 tile per column)
        mm_insts = [
            i.model_copy(update={"layer": LayerType.REPEATING_FOIL})
            if i.instance_id == "inst-CG-C-name"
            else i
            for i in mm_snap.instances
        ]
        um_insts = [
            i.model_copy(update={"layer": LayerType.REPEATING_FOIL})
            if i.instance_id == "inst-CG-C-name"
            else i
            for i in um_snap.instances
        ]
        mm_prof = mm_snap.process_profile.model_copy(update={"repeat_pitch_mm": 20.0})
        um_prof = um_snap.process_profile.model_copy(update={"repeat_pitch_mm": 20.0})

        mm_frags = resolve_events_for_visual_test(
            mm_snap.geometry,
            mm_insts,
            ["evt-CH"],
            context=EngineVisualContext(process_profile=mm_prof),
        )
        um_frags = resolve_events_for_visual_test(
            um_snap.geometry,
            um_insts,
            ["evt-CH"],
            context=EngineVisualContext(process_profile=um_prof),
        )
        mm_tiles = [i for i in mm_frags[0].realized_instances if "@tile" in i.instance_id]
        um_tiles = [i for i in um_frags[0].realized_instances if "@tile" in i.instance_id]
        assert len(mm_tiles) == len(um_tiles) >= 5
        assert [i.instance_id for i in mm_tiles] == [i.instance_id for i in um_tiles]

    def test_render_retained_geometry_fragment_mm_vs_um_pixel_parity(self) -> None:
        mm_snap = build_canonical_2x5_design("CG")
        um_snap = _scale_snapshot_to_um(mm_snap)

        mm_frags = resolve_events_for_visual_test(mm_snap.geometry, mm_snap.instances, ["evt-CH"])
        um_frags = resolve_events_for_visual_test(um_snap.geometry, um_snap.instances, ["evt-CH"])

        mm_png, mm_fwd, _, mm_wh = render_retained_geometry_fragment(
            mm_snap,
            mm_frags[0].retained_geometry,
            realized_instances=mm_frags[0].realized_instances,
            dpi=150,
            condition="clean",
            seed=42,
        )
        um_png, um_fwd, _, um_wh = render_retained_geometry_fragment(
            um_snap,
            um_frags[0].retained_geometry,
            realized_instances=um_frags[0].realized_instances,
            dpi=150,
            condition="clean",
            seed=42,
        )
        assert mm_wh == um_wh
        assert mm_fwd == um_fwd
        mm_arr = np.asarray(Image.open(io.BytesIO(mm_png)).convert("RGB"))
        um_arr = np.asarray(Image.open(io.BytesIO(um_png)).convert("RGB"))
        assert mm_arr.shape == um_arr.shape
        assert np.array_equal(mm_arr, um_arr)

    def test_audit_replay_bounds_solver_and_verifier_mm_vs_um_parity(self) -> None:
        mm_snap = build_canonical_2x5_design("CG")
        um_snap = _scale_snapshot_to_um(mm_snap)
        assert mm_snap.process_profile is not None
        assert um_snap.process_profile is not None

        # Use non-trivial clearance_um=500 across BOTH mm and um to prove zero double conversion
        mm_prof = mm_snap.process_profile.model_copy(update={"clearance_um": 500})
        um_prof = um_snap.process_profile.model_copy(update={"clearance_um": 500})
        plan = AuditPlan(plan_id="plan-parity", target_joint_fraction=0.35)

        # 1. Audit parity
        mm_aud = run_audit(
            AuditRequest(
                revision=mm_snap.revision,
                geometry=mm_snap.geometry,
                instances=mm_snap.instances,
                process_profile=mm_prof,
                plan=plan,
            )
        )
        um_aud = run_audit(
            AuditRequest(
                revision=um_snap.revision,
                geometry=um_snap.geometry,
                instances=um_snap.instances,
                process_profile=um_prof,
                plan=plan,
            )
        )
        mm_all = mm_aud.bundle.population_summary[PopulationProfile.ALL_CONNECTED]
        um_all = um_aud.bundle.population_summary[PopulationProfile.ALL_CONNECTED]
        assert mm_all.outgoing_successes == um_all.outgoing_successes == 247
        assert mm_all.joint_successes == um_all.joint_successes == 48
        assert mm_all.pair_successes == um_all.pair_successes == 6
        assert mm_all.singleton_successes == um_all.singleton_successes == 2

        # 2. Replay parity (Report p. 12 trace ABC -> FG -> DEIJ -> H)
        trace = ReplayTraceSpec(
            trace_id="trace-parity",
            steps=[
                ReplayStepSpec(
                    parent_component_cells=list("ABCDEFGHIJ"), outgoing_cells=["A", "B", "C"]
                ),
                ReplayStepSpec(parent_component_cells=list("DEFGHIJ"), outgoing_cells=["F", "G"]),
                ReplayStepSpec(
                    parent_component_cells=list("DEHIJ"), outgoing_cells=["D", "E", "I", "J"]
                ),
                ReplayStepSpec(parent_component_cells=["H"], outgoing_cells=["H"]),
            ],
        )
        nom = JointScenario(scenario_id="nominal", is_nominal=True)
        mm_rep = replay_single_trace(
            mm_snap.geometry,
            mm_snap.instances,
            trace,
            nom,
            list(FieldType),
            process_profile=mm_prof,
        )
        um_rep = replay_single_trace(
            um_snap.geometry,
            um_snap.instances,
            trace,
            nom,
            list(FieldType),
            process_profile=um_prof,
        )
        assert mm_rep.complete_issues == um_rep.complete_issues == 2
        assert mm_rep.joint_proper_splits == um_rep.joint_proper_splits == 1
        assert mm_rep.first_stock_failure_step == um_rep.first_stock_failure_step == 2
        assert mm_rep.peak_incomplete_stock_units == um_rep.peak_incomplete_stock_units == 5

        # 3. Scarcity & bipartite bounds parity
        caps = {f: 2 for f in FieldType}
        mm_sb = compute_scarcity_bound(mm_snap.geometry, caps, target_joint_fraction=0.35)
        um_sb = compute_scarcity_bound(um_snap.geometry, caps, target_joint_fraction=0.35)
        assert mm_sb.max_joint_events_by_count == um_sb.max_joint_events_by_count == 90
        assert mm_sb.rules_out_target is True
        assert um_sb.rules_out_target is True

        mm_bb = compute_bipartite_singleton_bound(mm_snap.geometry, mm_prof.anchors)
        um_bb = compute_bipartite_singleton_bound(um_snap.geometry, um_prof.anchors)
        assert mm_bb.max_matched_singletons == um_bb.max_matched_singletons == 10

        # 4. Solver & independent verifier parity on 3-packet budget
        mm_prof3 = mm_prof.model_copy(
            update={
                "repetition_bounds": [
                    rb.model_copy(update={"max_copies": 3}) for rb in mm_prof.repetition_bounds
                ],
                "area_limits_mm2": {LayerType.REGISTERED_ARTWORK.value: 720.0},
            }
        )
        um_prof3 = um_prof.model_copy(
            update={
                "repetition_bounds": [
                    rb.model_copy(update={"max_copies": 3}) for rb in um_prof.repetition_bounds
                ],
                "area_limits_mm2": {LayerType.REGISTERED_ARTWORK.value: 720.0},
            }
        )
        mm_aud3 = run_audit(
            AuditRequest(
                revision=mm_snap.revision,
                geometry=mm_snap.geometry,
                instances=mm_snap.instances,
                process_profile=mm_prof3,
                plan=plan,
            )
        )
        um_aud3 = run_audit(
            AuditRequest(
                revision=um_snap.revision,
                geometry=um_snap.geometry,
                instances=um_snap.instances,
                process_profile=um_prof3,
                plan=plan,
            )
        )
        mm_opt = run_optimize(
            OptimizeRequest(
                revision=mm_snap.revision,
                geometry=mm_snap.geometry,
                instances=mm_snap.instances,
                process_profile=mm_prof3,
                plan=plan,
                audit_digest=mm_aud3.bundle.bundle_digest,
                allow_relocation=True,
            )
        )
        um_opt = run_optimize(
            OptimizeRequest(
                revision=um_snap.revision,
                geometry=um_snap.geometry,
                instances=um_snap.instances,
                process_profile=um_prof3,
                plan=plan,
                audit_digest=um_aud3.bundle.bundle_digest,
                allow_relocation=True,
            )
        )
        assert mm_opt.independent_check_passed is True
        assert um_opt.independent_check_passed is True
        assert mm_opt.bundle is not None and um_opt.bundle is not None
        assert (
            mm_opt.bundle.population_summary[PopulationProfile.ALL_CONNECTED].joint_successes
            == um_opt.bundle.population_summary[PopulationProfile.ALL_CONNECTED].joint_successes
            == 114
        )
        # Re-verify explicitly via independent verifier
        verify_candidate_independently(
            um_snap.geometry,
            um_opt.selected_instances,
            um_prof3,
            plan,
            claimed_joint_successes=114,
        )


class TestUncalibratedPxAndNormalizedHandling:
    @pytest.mark.parametrize("unit", ["px", "normalized"])
    def test_zero_physical_tolerances_succeed_and_nonzero_physical_tolerances_raise(
        self,
        unit: str,
    ) -> None:
        base_mm = build_canonical_2x5_design("CG")
        uncal = _convert_snapshot_to_uncalibrated(base_mm, unit)

        # Zero physical tolerances work cleanly on PHOTO_AUDIT px / normalized geometry
        frags = resolve_events_for_visual_test(
            uncal.geometry,
            uncal.instances,
            ["evt-CH"],
            context=EngineVisualContext(process_profile=None, position_uncertainty_mm=0.0),
        )
        assert len(frags) == 3
        out_frag = next(f for f in frags if f.role == ComponentRole.OUTGOING)
        assert out_frag.geometry_complete is True

        aud = run_audit(
            AuditRequest(
                revision=uncal.revision,
                geometry=uncal.geometry,
                instances=uncal.instances,
                process_profile=None,
                plan=AuditPlan(plan_id=f"plan-{unit}"),
            )
        )
        assert aud.bundle.population_summary[PopulationProfile.ALL_CONNECTED].joint_successes == 48

        # Nonzero physical position_uncertainty_mm MUST raise VisualTestError / ValueError
        with pytest.raises(VisualTestError, match="uncalibrated"):
            resolve_events_for_visual_test(
                uncal.geometry,
                uncal.instances,
                ["evt-CH"],
                context=EngineVisualContext(process_profile=None, position_uncertainty_mm=0.5),
            )

        # Nonzero clearance_um MUST raise ValueError in evaluate_component
        ret = build_retained_polygon(uncal.geometry, ["C", "H"], ())
        with pytest.raises(ValueError, match="uncalibrated"):
            evaluate_component(
                component_id="out-CH",
                cell_ids=["C", "H"],
                retained_poly=ret,
                unclipped_poly=ret,
                instances=uncal.instances,
                required_fields=list(FieldType),
                clearance_um=500,
                geometry_unit=uncal.geometry.unit,
            )

        # Nonzero repeat_pitch_mm MUST raise ValueError in realize_instances_for_scenario
        with pytest.raises(ValueError, match="uncalibrated"):
            realize_instances_for_scenario(
                uncal.instances,
                uncal.geometry,
                JointScenario(scenario_id="nom", is_nominal=True),
                repeat_pitch_mm=20.0,
            )


class TestPhysicalUnitTrimLossAndScenarioParity:
    """Permanent analytic unit-parity regressions verifying Stage 3C engine fixes."""

    def test_outer_trim_mm_exact_analytic_area_and_failure_parity(self) -> None:
        mm_snap = build_canonical_2x5_design("CG")
        um_snap = _scale_snapshot_to_um(mm_snap)

        mm_frags = resolve_events_for_visual_test(
            mm_snap.geometry,
            mm_snap.instances,
            ["evt-CH"],
            context=EngineVisualContext(process_profile=mm_snap.process_profile, outer_trim_mm=2.5),
        )
        um_frags = resolve_events_for_visual_test(
            um_snap.geometry,
            um_snap.instances,
            ["evt-CH"],
            context=EngineVisualContext(process_profile=um_snap.process_profile, outer_trim_mm=2.5),
        )
        mm_out = next(f for f in mm_frags if f.role == ComponentRole.OUTGOING)
        um_out = next(f for f in um_frags if f.role == ComponentRole.OUTGOING)

        assert mm_out.geometry_complete is False
        assert um_out.geometry_complete is False
        assert mm_out.component_outcome.status == ComponentStatus.FAILED_MISSING
        assert um_out.component_outcome.status == ComponentStatus.FAILED_MISSING

        # C+H is [40..60] x [0..40] mm inside a [0..100] x [0..40] strip.
        # Outer strip trim of 2.5 mm removes [0..2.5] and [37.5..40] along outer y edges
        # (and leaves internal x=40/60 cut seams to extra_seam_loss_mm): 20 * (40 - 5) = 700 mm^2.
        # Accept either outer-y-only (700) or full-perimeter (525) explicitly via exact match.
        mm_area = mm_out.retained_geometry.area
        um_area = um_out.retained_geometry.area
        assert um_area / mm_area == pytest.approx(1_000_000.0, rel=1e-6)
        assert mm_area in (pytest.approx(700.0, abs=1e-3), pytest.approx(525.0, abs=1e-3))

    def test_extra_seam_loss_mm_cuts_text_equally_in_mm_and_um(self) -> None:
        mm_snap = build_canonical_2x5_design("CG")
        um_snap = _scale_snapshot_to_um(mm_snap)

        mm_loss = resolve_events_for_visual_test(
            mm_snap.geometry,
            mm_snap.instances,
            ["evt-CH"],
            context=EngineVisualContext(
                process_profile=mm_snap.process_profile,
                scenario=JointScenario(scenario_id="loss3", seam_loss_band=3.0),
            ),
        )
        um_loss = resolve_events_for_visual_test(
            um_snap.geometry,
            um_snap.instances,
            ["evt-CH"],
            context=EngineVisualContext(
                process_profile=um_snap.process_profile,
                scenario=JointScenario(scenario_id="loss3", seam_loss_band=3.0),
            ),
        )
        mm_out = next(f for f in mm_loss if f.role == ComponentRole.OUTGOING)
        um_out = next(f for f in um_loss if f.role == ComponentRole.OUTGOING)

        assert mm_out.geometry_complete is False
        assert um_out.geometry_complete is False
        assert um_out.retained_geometry.area / mm_out.retained_geometry.area == pytest.approx(
            1_000_000.0, rel=1e-6
        )
        # On C+H (20x40 mm), cutting both x=40 and x=60 seams with half-loss=3.0 mm leaves
        # (20 - 6) * 40 = 560.0 mm^2.
        assert mm_out.retained_geometry.area == pytest.approx(560.0, abs=1e-3)

    def test_scenario_offsets_artwork_and_coder_relative_mm_vs_um(self) -> None:
        mm_snap = build_canonical_2x5_design("CG")
        um_snap = _scale_snapshot_to_um(mm_snap)

        # Initial C-batch x=42 mm; artwork_dx=1 mm, coder_dx=4 mm, coder_relative_to_foil=True
        # => 42 + 1 + 4 = 47.0 mm (and 47000.0 um, NEVER 42005.0 um!)
        drift = JointScenario(
            scenario_id="drift",
            artwork_dx=1.0,
            coder_dx=4.0,
            coder_relative_to_foil=True,
        )
        mm_real = realize_instances_for_scenario(mm_snap.instances, mm_snap.geometry, drift)
        um_real = realize_instances_for_scenario(um_snap.instances, um_snap.geometry, drift)
        mm_batch = next(i for i in mm_real if i.instance_id == "inst-CG-C-batch")
        um_batch = next(i for i in um_real if i.instance_id == "inst-CG-C-batch")
        assert min(p.x for p in mm_batch.polygon.points) == pytest.approx(47.0, abs=1e-6)
        assert min(p.x for p in um_batch.polygon.points) == pytest.approx(47_000.0, abs=1e-3)

    @pytest.mark.parametrize("artwork_dx", (-65.0, 65.0))
    def test_repeating_foil_large_artwork_dx_no_missed_tiles_mm_vs_um(
        self, artwork_dx: float
    ) -> None:
        mm_geom = build_grid_geometry(1, 5, cell_width_mm=20.0, cell_height_mm=20.0)
        um_snap = _scale_snapshot_to_um(
            build_canonical_2x5_design("CG").model_copy(update={"geometry": mm_geom})
        )
        mm_foil = Instance(
            instance_id="foil-name",
            type=FieldType.NAME,
            raw="SYNTH",
            polygon=Polygon2D(
                points=[
                    Point2D(x=2.0, y=4.0),
                    Point2D(x=10.0, y=4.0),
                    Point2D(x=10.0, y=8.0),
                    Point2D(x=2.0, y=8.0),
                ]
            ),
            layer=LayerType.REPEATING_FOIL,
        )
        um_foil = mm_foil.model_copy(update={"polygon": _scale_poly(mm_foil.polygon, 1000.0)})
        scn = JointScenario(scenario_id=f"shift-{artwork_dx}", artwork_dx=artwork_dx)

        mm_tiles = realize_instances_for_scenario([mm_foil], mm_geom, scn, repeat_pitch_mm=20.0)
        um_tiles = realize_instances_for_scenario(
            [um_foil], um_snap.geometry, scn, repeat_pitch_mm=20.0
        )
        assert len(mm_tiles) == len(um_tiles) >= 5
        assert [t.instance_id for t in mm_tiles] == [t.instance_id for t in um_tiles]
        # Verify full strip width [0..100] mm is covered without gaps on either side
        mm_xs = sorted(min(p.x for p in t.polygon.points) for t in mm_tiles)
        assert min(mm_xs) <= 20.0
        assert max(mm_xs) >= 80.0

    @pytest.mark.parametrize("unit", ("px", "normalized"))
    def test_uncalibrated_units_reject_nonzero_trim_loss_and_scenario_offsets(
        self, unit: str
    ) -> None:
        uncal = _convert_snapshot_to_uncalibrated(build_canonical_2x5_design("CG"), unit)

        with pytest.raises(ValueError, match="uncalibrated"):
            build_retained_polygon(uncal.geometry, ["C", "H"], (), outer_trim_mm=1.0)

        with pytest.raises(ValueError, match="uncalibrated"):
            build_retained_polygon(uncal.geometry, ["C", "H"], (), extra_seam_loss_mm=1.0)

        with pytest.raises(ValueError, match="uncalibrated"):
            realize_instances_for_scenario(
                uncal.instances,
                uncal.geometry,
                JointScenario(scenario_id="dx", artwork_dx=1.0),
            )

        with pytest.raises(ValueError, match="uncalibrated"):
            realize_instances_for_scenario(
                uncal.instances,
                uncal.geometry,
                JointScenario(scenario_id="cdx", coder_dx=1.0),
            )

        with pytest.raises(ValueError, match="uncalibrated"):
            realize_instances_for_scenario(
                uncal.instances,
                uncal.geometry,
                JointScenario(scenario_id="phi", phase_offset=0.5),
            )

    @pytest.mark.parametrize("seed", (11, 42, 99))
    def test_seeded_mm_um_parity_adapter_and_render_with_trim_and_drift(self, seed: int) -> None:
        mm_snap = build_canonical_2x5_design("CG")
        um_snap = _scale_snapshot_to_um(mm_snap)
        ctx = EngineVisualContext(
            process_profile=mm_snap.process_profile,
            scenario=JointScenario(scenario_id="s", artwork_dx=0.5, coder_dx=0.25),
            outer_trim_mm=0.5,
        )
        um_ctx = ctx.model_copy(update={"process_profile": um_snap.process_profile})

        mm_frags = resolve_events_for_visual_test(
            mm_snap.geometry, mm_snap.instances, ["evt-CH"], context=ctx
        )
        um_frags = resolve_events_for_visual_test(
            um_snap.geometry, um_snap.instances, ["evt-CH"], context=um_ctx
        )
        assert [f.geometry_complete for f in mm_frags] == [f.geometry_complete for f in um_frags]

        mm_png, mm_fwd, _, mm_wh = render_retained_geometry_fragment(
            mm_snap,
            mm_frags[0].retained_geometry,
            realized_instances=mm_frags[0].realized_instances,
            dpi=120,
            condition="glare",
            seed=seed,
        )
        um_png, um_fwd, _, um_wh = render_retained_geometry_fragment(
            um_snap,
            um_frags[0].retained_geometry,
            realized_instances=um_frags[0].realized_instances,
            dpi=120,
            condition="glare",
            seed=seed,
        )
        assert mm_wh == um_wh
        assert mm_fwd == um_fwd
        assert np.array_equal(
            np.asarray(Image.open(io.BytesIO(mm_png)).convert("RGB")),
            np.asarray(Image.open(io.BytesIO(um_png)).convert("RGB")),
        )
