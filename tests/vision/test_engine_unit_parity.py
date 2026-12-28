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
from shared.schemas.fixtures.builder import build_canonical_2x5_design
from shared.schemas.geometry import Point2D, Polygon2D, StripGeometry
from shared.schemas.models import (
    AuditPlan,
    DesignSnapshot,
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


class TestDocumentedBa9da0aEngineGapsForShanmukhHandoff:
    """Evidence-backed documenting tests for remaining ba9da0a gaps in backend/engine/.

    Do NOT edit backend/engine/ from this branch; these tests document exact
    current behavior for Shanmukh's follow-up engine patch.
    """

    def test_build_retained_polygon_mm_params_not_yet_converted_to_um(self) -> None:
        mm_snap = build_canonical_2x5_design("CG")
        um_snap = _scale_snapshot_to_um(mm_snap)

        # In mm, outer_trim_mm=2.5 trims 2.5 mm off the 40x20 mm perimeter -> cuts NAME at y=2..5 mm.
        mm_frags = resolve_events_for_visual_test(
            mm_snap.geometry,
            mm_snap.instances,
            ["evt-CH"],
            context=EngineVisualContext(process_profile=mm_snap.process_profile, outer_trim_mm=2.5),
        )
        # In ba9da0a, build_retained_polygon applies outer_trim_mm=2.5 raw (2.5 um instead of 2500 um)
        # so um currently remains COMPLETE instead of FAILED_MISSING.
        um_frags = resolve_events_for_visual_test(
            um_snap.geometry,
            um_snap.instances,
            ["evt-CH"],
            context=EngineVisualContext(process_profile=um_snap.process_profile, outer_trim_mm=2.5),
        )
        mm_out = next(f for f in mm_frags if f.role == ComponentRole.OUTGOING)
        um_out = next(f for f in um_frags if f.role == ComponentRole.OUTGOING)
        assert mm_out.geometry_complete is False
        # Documenting current ba9da0a discrepancy: 2.5 um << 2000 um margin -> stays True in ba9da0a
        assert um_out.geometry_complete is True

        # Same for scenario.seam_loss_band (extra_seam_loss_mm): 3.0 mm cuts mm text, 3.0 um does not.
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
        assert (
            next(f for f in mm_loss if f.role == ComponentRole.OUTGOING).geometry_complete is False
        )
        assert (
            next(f for f in um_loss if f.role == ComponentRole.OUTGOING).geometry_complete is True
        )

    def test_scenario_offsets_currently_applied_in_raw_geometry_units(self) -> None:
        mm_snap = build_canonical_2x5_design("CG")
        um_snap = _scale_snapshot_to_um(mm_snap)

        # In ba9da0a, JointScenario(artwork_dx=1.0, coder_dx=4.0) adds 5.0 raw units:
        # 5.0 mm on mm (crosses x=60 -> FAILED_MISSING) vs 5.0 um on um (stays inside [40000..60000]).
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
        assert min(p.x for p in mm_batch.polygon.points) == pytest.approx(47.0)
        # Raw addition in ba9da0a: 42000.0 + 5.0 = 42005.0 um (rather than 47000.0 um)
        assert min(p.x for p in um_batch.polygon.points) == pytest.approx(42005.0)
