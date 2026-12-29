"""TDD tests for independent single-field TextTemplates in backend/engine/solver.py."""

from __future__ import annotations

from datetime import UTC, datetime

from backend.engine.audit import run_audit
from backend.engine.solver import run_budget, run_optimize
from backend.engine.verifier import verify_candidate_independently
from shared.schemas import (
    AnchorSite,
    AuditPlan,
    AuditRequest,
    BudgetRequest,
    DesignSnapshot,
    EvidenceLevel,
    FieldType,
    Instance,
    LayerOffsetSpec,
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
    SourceRevision,
    TextTemplate,
    Transform2D,
    compute_canonical_digest,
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


def _build_independent_2x5_design(
    seed_cells: str = "CG",
    *,
    overlapping_cross_layer_anchors: bool = False,
) -> DesignSnapshot:
    """Build a 2x5 design with 4 independent single-field templates across 2 layers."""
    geom = build_grid_geometry(
        rows=2, cols=5, cell_width_mm=20.0, cell_height_mm=20.0, geometry_id="strip-2x5-indep"
    )
    cell_map = {c.cell_id: c for c in geom.cells}
    approved = {
        FieldType.NAME: "SYNTHAMOL",
        FieldType.STRENGTH: "500 mg",
        FieldType.BATCH: "LOT SL2601",
        FieldType.EXPIRY: "EXP 12/2028",
    }
    field_layer = {
        FieldType.NAME: LayerType.REGISTERED_ARTWORK,
        FieldType.STRENGTH: LayerType.REGISTERED_ARTWORK,
        FieldType.BATCH: LayerType.VARIABLE_CODER,
        FieldType.EXPIRY: LayerType.VARIABLE_CODER,
    }
    field_tpl = {
        FieldType.NAME: "tpl-name",
        FieldType.STRENGTH: "tpl-strength",
        FieldType.BATCH: "tpl-batch",
        FieldType.EXPIRY: "tpl-expiry",
    }

    instances: list[Instance] = []
    for cid in seed_cells:
        cell = cell_map[cid]
        x0 = min(p.x for p in cell.polygon.points)
        y0 = min(p.y for p in cell.polygon.points)
        for idx, ft in enumerate(FieldType):
            fy0 = y0 + 1.5 + idx * 4.2
            instances.append(
                Instance(
                    instance_id=f"inst-indep-{cid}-{ft.value.lower()}",
                    type=ft,
                    raw=approved[ft],
                    approved_value_ref=approved[ft],
                    semantic_group=None,
                    polygon=_rect(x0 + 2.0, fy0, x0 + 18.0, fy0 + 3.2),
                    layer=field_layer[ft],
                    permission=PlacementPermission.MOVABLE,
                    observation_state=ObservationState.VISIBLE,
                    review_state=ReviewState.CONFIRMED,
                    cell_hint=cid,
                )
            )

    anchors: list[AnchorSite] = []
    for cell in geom.cells:
        x0 = min(p.x for p in cell.polygon.points)
        y0 = min(p.y for p in cell.polygon.points)
        if overlapping_cross_layer_anchors:
            # Same geometric sub-band shared across layers (distinct layer ownership!)
            for idx, ft in enumerate(FieldType):
                fy0 = y0 + 1.5 + idx * 4.2
                anchors.append(
                    AnchorSite(
                        anchor_id=f"anc-{cell.cell_id}-{ft.value.lower()}",
                        cell_id=cell.cell_id,
                        layer=field_layer[ft],
                        polygon=_rect(x0 + 1.5, y0 + 1.0, x0 + 18.5, y0 + 19.0)
                        if ft in (FieldType.NAME, FieldType.BATCH)
                        else _rect(x0 + 1.5, fy0 - 0.2, x0 + 18.5, fy0 + 3.6),
                        allowed_template_ids=[field_tpl[ft]],
                    )
                )
        else:
            for idx, ft in enumerate(FieldType):
                fy0 = y0 + 1.5 + idx * 4.2
                anchors.append(
                    AnchorSite(
                        anchor_id=f"anc-{cell.cell_id}-{ft.value.lower()}",
                        cell_id=cell.cell_id,
                        layer=field_layer[ft],
                        polygon=_rect(x0 + 2.0, fy0, x0 + 18.0, fy0 + 3.6),
                        allowed_template_ids=[field_tpl[ft]],
                    )
                )

    templates = [
        TextTemplate(
            template_id=field_tpl[ft],
            fields=[ft],
            layer=field_layer[ft],
            width=16.0,
            height=3.6,
            allocated_area_mm2=60.0,
        )
        for ft in FieldType
    ]

    n_seed = len(seed_cells)
    profile = ProcessProfile(
        profile_id=f"prof-indep-{seed_cells.lower()}",
        source="independent single-field placement test",
        unit="mm",
        layer_offsets=[
            LayerOffsetSpec(
                layer=LayerType.REGISTERED_ARTWORK,
                relative_to="tooling",
                dx_offsets=[0.0],
                dy_offsets=[0.0],
            ),
            LayerOffsetSpec(
                layer=LayerType.VARIABLE_CODER,
                relative_to="foil",
                dx_offsets=[0.0],
                dy_offsets=[0.0],
            ),
        ],
        text_templates=templates,
        anchors=anchors,
        repetition_bounds=[
            RepetitionBounds(field=ft, min_copies=1, max_copies=n_seed) for ft in FieldType
        ],
        clearance_um=0,
        area_limits_mm2={
            LayerType.REGISTERED_ARTWORK.value: 120.0 * n_seed,
            LayerType.VARIABLE_CODER.value: 120.0 * n_seed,
        },
    )

    rev = SourceRevision(
        revision_id=f"rev-indep-{seed_cells.lower()}",
        parent_revision_id=None,
        design_id=f"design-indep-{seed_cells.lower()}",
        product_id="prod-indep",
        source_permission="authorized_synthetic_fixture",
        artifact_digest=compute_canonical_digest({"fixture": f"indep-{seed_cells}"}),
        side="synthetic_flat",
        width=100.0,
        height=40.0,
        unit="mm",
        forward_transform=Transform2D.identity(),
        inverse_transform=Transform2D.identity(),
        scale_evidence="declared_synthetic_mm",
        evidence_level=EvidenceLevel.DESIGN_SIMULATION,
        reviewer="test",
        timestamp=datetime(2026, 12, 29, 12, 0, tzinfo=UTC),
        model_provenance="test",
    )
    return DesignSnapshot(
        design_label=f"INDEP-{seed_cells}",
        revision=rev,
        geometry=geom,
        instances=instances,
        process_profile=profile,
    )


def test_independent_fields_run_optimize_relocation_and_fixed_sites() -> None:
    snap = _build_independent_2x5_design("CG")
    assert snap.process_profile is not None
    # Relax to 3 copies per field (+120 mm^2 per layer)
    prof_3 = snap.process_profile.model_copy(
        update={
            "repetition_bounds": [
                RepetitionBounds(field=ft, min_copies=1, max_copies=3) for ft in FieldType
            ],
            "area_limits_mm2": {
                LayerType.REGISTERED_ARTWORK.value: 360.0,
                LayerType.VARIABLE_CODER.value: 360.0,
            },
        }
    )
    plan = AuditPlan(plan_id="p-indep-opt")
    aud = run_audit(
        AuditRequest(
            revision=snap.revision,
            geometry=snap.geometry,
            instances=snap.instances,
            process_profile=prof_3,
            plan=plan,
        )
    )

    opt_fixed = run_optimize(
        OptimizeRequest(
            revision=snap.revision,
            geometry=snap.geometry,
            instances=snap.instances,
            process_profile=prof_3,
            plan=plan,
            audit_digest=aud.bundle.bundle_digest,
            allow_relocation=False,
        )
    )
    assert opt_fixed.solver_status == SolverProofStatus.OPTIMAL
    assert opt_fixed.independent_check_passed is True
    assert opt_fixed.bundle is not None
    assert (
        opt_fixed.bundle.population_summary[PopulationProfile.ALL_CONNECTED].joint_successes == 106
    )

    opt_move = run_optimize(
        OptimizeRequest(
            revision=snap.revision,
            geometry=snap.geometry,
            instances=snap.instances,
            process_profile=prof_3,
            plan=plan,
            audit_digest=aud.bundle.bundle_digest,
            allow_relocation=True,
        )
    )
    assert opt_move.solver_status == SolverProofStatus.OPTIMAL
    assert opt_move.independent_check_passed is True
    assert opt_move.bundle is not None
    assert (
        opt_move.bundle.population_summary[PopulationProfile.ALL_CONNECTED].joint_successes == 114
    )


def test_independent_fields_run_budget_relaxes_multi_template_layer_area_per_extra_step() -> None:
    """Regression: run_budget with max_extra_copies=1 must allow +1 copy of EACH single-field template on a shared layer."""
    snap = _build_independent_2x5_design("CG")
    assert snap.process_profile is not None
    plan = AuditPlan(plan_id="p-indep-budget", target_joint_fraction=0.35)
    aud = run_audit(
        AuditRequest(
            revision=snap.revision,
            geometry=snap.geometry,
            instances=snap.instances,
            process_profile=snap.process_profile,
            plan=plan,
        )
    )

    bud = run_budget(
        BudgetRequest(
            revision=snap.revision,
            geometry=snap.geometry,
            instances=snap.instances,
            process_profile=snap.process_profile,
            plan=plan,
            audit_digest=aud.bundle.bundle_digest,
            target_joint_fraction=0.35,
            max_extra_copies=1,
            allow_relocation=False,
        )
    )
    assert bud.frontier, bud.diagnostic_message
    pt = bud.frontier[0]
    assert pt.achieved_joint_fraction >= 0.35
    assert pt.extra_copies == 4
    assert pt.extra_area_mm2 == 240.0


def test_independent_fields_overlapping_cross_layer_anchors_fixed_sites_not_infeasible() -> None:
    """Regression: _group_baseline_movable must match anchors on the instance's own layer."""
    snap = _build_independent_2x5_design("CG", overlapping_cross_layer_anchors=True)
    assert snap.process_profile is not None
    plan = AuditPlan(plan_id="p-indep-cross-layer")
    aud = run_audit(
        AuditRequest(
            revision=snap.revision,
            geometry=snap.geometry,
            instances=snap.instances,
            process_profile=snap.process_profile,
            plan=plan,
        )
    )

    opt = run_optimize(
        OptimizeRequest(
            revision=snap.revision,
            geometry=snap.geometry,
            instances=snap.instances,
            process_profile=snap.process_profile,
            plan=plan,
            audit_digest=aud.bundle.bundle_digest,
            allow_relocation=False,
        )
    )
    assert opt.solver_status == SolverProofStatus.OPTIMAL
    assert opt.independent_check_passed is True
    assert opt.selected_instances is not None
    verify_candidate_independently(
        geometry=snap.geometry,
        selected_instances=opt.selected_instances,
        process_profile=snap.process_profile,
        plan=plan,
        baseline_instances=snap.instances,
    )
