from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from shared.schemas import (
    AuditPlan,
    AuditRequest,
    AuditResponse,
    Box2D,
    BudgetRequest,
    BudgetResponse,
    CellGeometry,
    ComponentOutcome,
    ComponentRole,
    ComponentStatus,
    EvidenceLevel,
    ExecutionMode,
    ExtractRequest,
    ExtractResponse,
    FieldOutcome,
    FieldOutcomeState,
    FieldType,
    GridShape,
    HealthResponse,
    MissingReason,
    ObjectiveMode,
    OptimizeRequest,
    OptimizeResponse,
    Point2D,
    Polygon2D,
    PopulationProfile,
    ReplayRequest,
    ReplayResponse,
    ResultBundle,
    RobustnessMetrics,
    SolverProofStatus,
    SourceRevision,
    StripGeometry,
    Transform2D,
    ValidateRequest,
    ValidateResponse,
    VisualTestRequest,
    VisualTestResponse,
    allowed_operations,
    compute_canonical_digest,
)
from shared.schemas.export_ts import export_json_schema, export_typescript_types
from shared.schemas.fixtures.builder import (
    build_canonical_2x5_bundle,
    build_canonical_2x5_design,
    build_grid_geometry,
)


def _rect(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(
        points=[
            Point2D(x=x0, y=y0),
            Point2D(x=x1, y=y0),
            Point2D(x=x1, y=y1),
            Point2D(x=x0, y=y1),
        ]
    )


class TestBox2DAndGeometry:
    def test_box2d_report_p6_exact_pixel_conversion(self) -> None:
        # Technical Report p. 6: [200, 680, 260, 920] on 2000x1000 -> (1360, 200) to (1840, 260)
        box = Box2D(y0=200, x0=680, y1=260, x1=920)
        x0, y0, x1, y1 = box.to_pixel_bounds(width=2000, height=1000)
        assert (x0, y0, x1, y1) == (1360.0, 200.0, 1840.0, 260.0)
        assert box.as_list() == [200.0, 680.0, 260.0, 920.0]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"y0": -1, "x0": 0, "y1": 100, "x1": 100},
            {"y0": 0, "x0": 0, "y1": 1001, "x1": 100},
            {"y0": 200, "x0": 100, "y1": 200, "x1": 300},  # zero height
            {"y0": 300, "x0": 100, "y1": 200, "x1": 300},  # inverted y
            {"y0": 100, "x0": 500, "y1": 200, "x1": 400},  # inverted x
            {"y0": math.nan, "x0": 0, "y1": 100, "x1": 100},
            {"y0": 0, "x0": 0, "y1": math.inf, "x1": 100},
        ],
    )
    def test_box2d_rejects_malformed_bounds(self, kwargs: dict[str, float]) -> None:
        with pytest.raises(ValidationError):
            Box2D(**kwargs)

    def test_grid_agnostic_arbitrary_dimensions(self) -> None:
        geom_3x5 = build_grid_geometry(rows=3, cols=5)
        assert len(geom_3x5.cells) == 15
        assert geom_3x5.grid_shape == GridShape(rows=3, cols=5)
        # 3x5 grid has 3*4 horizontal + 2*5 vertical = 22 shared-edge neighbor pairs
        assert len(geom_3x5.neighbor_pairs) == 22

        geom_4x6 = build_grid_geometry(rows=4, cols=6)
        assert len(geom_4x6.cells) == 24
        assert len(geom_4x6.neighbor_pairs) == 4 * 5 + 3 * 6

    def test_grid_agnostic_irregular_cell_graph(self) -> None:
        cells = [
            CellGeometry(cell_id="P01", polygon=_rect(0, 0, 10, 10), pocket_keep_out=_rect(2, 2, 8, 8)),
            CellGeometry(cell_id="P02", polygon=_rect(10, 0, 20, 10), pocket_keep_out=_rect(12, 2, 18, 8)),
            CellGeometry(cell_id="P03", polygon=_rect(5, 10, 15, 20), pocket_keep_out=_rect(7, 12, 13, 18)),
        ]
        geom = StripGeometry(
            geometry_id="irregular-3",
            unit="mm",
            oriented_outline=_rect(0, 0, 20, 20),
            grid_shape=None,
            cells=cells,
            neighbor_pairs=[("P01", "P02"), ("P01", "P03"), ("P02", "P03")],
        )
        assert geom.grid_shape is None
        assert len(geom.cells) == 3

    def test_strip_geometry_rejects_invalid_neighbors_and_duplicate_cells(self) -> None:
        c1 = CellGeometry(cell_id="C1", polygon=_rect(0, 0, 10, 10))
        with pytest.raises(ValidationError):
            StripGeometry(
                geometry_id="dup",
                unit="mm",
                oriented_outline=_rect(0, 0, 10, 10),
                cells=[c1, c1],
                neighbor_pairs=[],
            )
        with pytest.raises(ValidationError):
            StripGeometry(
                geometry_id="self-loop",
                unit="mm",
                oriented_outline=_rect(0, 0, 10, 10),
                cells=[c1],
                neighbor_pairs=[("C1", "C1")],
            )
        with pytest.raises(ValidationError):
            StripGeometry(
                geometry_id="unknown-neighbor",
                unit="mm",
                oriented_outline=_rect(0, 0, 10, 10),
                cells=[c1],
                neighbor_pairs=[("C1", "MISSING_CELL")],
            )


class TestThreeStateFieldSemantics:
    def test_preserved_requires_witness_and_forbids_missing_reason(self) -> None:
        ok = FieldOutcome(
            field=FieldType.EXPIRY,
            state=FieldOutcomeState.PRESERVED,
            retained_instance_id="inst-exp-1",
        )
        assert ok.state == FieldOutcomeState.PRESERVED

        with pytest.raises(ValidationError):
            FieldOutcome(field=FieldType.EXPIRY, state=FieldOutcomeState.PRESERVED)

        with pytest.raises(ValidationError):
            FieldOutcome(
                field=FieldType.EXPIRY,
                state=FieldOutcomeState.PRESERVED,
                retained_instance_id="inst-exp-1",
                missing_reason=MissingReason.SEVERED,
            )

    def test_missing_requires_reason_and_forbids_witness(self) -> None:
        ok = FieldOutcome(
            field=FieldType.BATCH,
            state=FieldOutcomeState.MISSING,
            missing_reason=MissingReason.WITHIN_LOSS_BAND,
        )
        assert ok.missing_reason == MissingReason.WITHIN_LOSS_BAND

        with pytest.raises(ValidationError):
            FieldOutcome(field=FieldType.BATCH, state=FieldOutcomeState.MISSING)

        with pytest.raises(ValidationError):
            FieldOutcome(
                field=FieldType.BATCH,
                state=FieldOutcomeState.MISSING,
                retained_instance_id="inst-1",
                missing_reason=MissingReason.SEVERED,
            )

    def test_unknown_earns_zero_success_credit(self) -> None:
        ok = FieldOutcome(
            field=FieldType.EXPIRY,
            state=FieldOutcomeState.UNKNOWN,
            note="glare obscures the date",
        )
        assert ok.retained_instance_id is None

        with pytest.raises(ValidationError):
            FieldOutcome(
                field=FieldType.EXPIRY,
                state=FieldOutcomeState.UNKNOWN,
                retained_instance_id="inst-guess",
            )

    def test_component_outcome_status_rules(self) -> None:
        preserved_all = [
            FieldOutcome(field=f, state=FieldOutcomeState.PRESERVED, retained_instance_id=f"id-{f.value}")
            for f in FieldType
        ]
        comp_ok = ComponentOutcome(
            component_id="outgoing-CH",
            role=ComponentRole.OUTGOING,
            cell_ids=["C", "H"],
            field_outcomes=preserved_all,
            status=ComponentStatus.COMPLETE,
        )
        assert comp_ok.is_complete is True

        # Any MISSING -> definite failure (even when another field is UNKNOWN)
        mixed_fail = [
            FieldOutcome(field=FieldType.NAME, state=FieldOutcomeState.PRESERVED, retained_instance_id="n1"),
            FieldOutcome(field=FieldType.STRENGTH, state=FieldOutcomeState.PRESERVED, retained_instance_id="s1"),
            FieldOutcome(field=FieldType.BATCH, state=FieldOutcomeState.UNKNOWN, note="unverified crop"),
            FieldOutcome(
                field=FieldType.EXPIRY,
                state=FieldOutcomeState.MISSING,
                missing_reason=MissingReason.SEVERED,
            ),
        ]
        comp_fail = ComponentOutcome(
            component_id="stock-DEIJ",
            role=ComponentRole.STOCK,
            cell_ids=["D", "E", "I", "J"],
            field_outcomes=mixed_fail,
            status=ComponentStatus.FAILED_MISSING,
        )
        assert comp_fail.is_complete is False

        # Claiming COMPLETE when a field is UNKNOWN must fail validation
        unknown_one = [
            FieldOutcome(field=FieldType.NAME, state=FieldOutcomeState.PRESERVED, retained_instance_id="n1"),
            FieldOutcome(field=FieldType.STRENGTH, state=FieldOutcomeState.PRESERVED, retained_instance_id="s1"),
            FieldOutcome(field=FieldType.BATCH, state=FieldOutcomeState.PRESERVED, retained_instance_id="b1"),
            FieldOutcome(field=FieldType.EXPIRY, state=FieldOutcomeState.UNKNOWN, note="glare"),
        ]
        with pytest.raises(ValidationError):
            ComponentOutcome(
                component_id="bad-complete",
                role=ComponentRole.OUTGOING,
                cell_ids=["A"],
                field_outcomes=unknown_one,
                status=ComponentStatus.COMPLETE,
            )


class TestRevisionsDigestsAndEvidence:
    def test_source_revision_immutability_and_derivation(self) -> None:
        rev1 = SourceRevision(
            revision_id="rev-001",
            parent_revision_id=None,
            design_id="design-demo-2x5",
            product_id="prod-paracetamol-500",
            source_permission="authorized_synthetic",
            artifact_digest="a" * 64,
            side="foil_back",
            width=100.0,
            height=40.0,
            unit="mm",
            forward_transform=Transform2D.identity(),
            inverse_transform=Transform2D.identity(),
            scale_evidence="declared_synthetic_mm",
            evidence_level=EvidenceLevel.DESIGN_SIMULATION,
            reviewer="shanmukh",
            timestamp=datetime(2026, 12, 28, 12, 0, tzinfo=UTC),
        )
        # Immutable
        with pytest.raises(ValidationError):
            rev1.reviewer = "someone_else"  # type: ignore[misc]

        d1 = compute_canonical_digest(rev1)
        assert len(d1) == 64
        assert d1 == compute_canonical_digest(rev1)

        rev2 = rev1.derive(reviewer="pratham", scale_evidence="calibrated_4pt_homography")
        assert rev2.parent_revision_id == rev1.revision_id
        assert rev2.revision_id != rev1.revision_id
        assert compute_canonical_digest(rev2) != d1

    def test_canonical_digest_is_key_order_independent(self) -> None:
        a = compute_canonical_digest({"b": 2, "a": [1, {"z": 9, "y": 8}]})
        b = compute_canonical_digest({"a": [1, {"y": 8, "z": 9}], "b": 2})
        assert a == b

    def test_robustness_metrics_enforce_stable_le_worst_le_mean(self) -> None:
        # Report p. 13 rotating failure fixture: 2/3 worst & mean, 0/3 stable
        m = RobustnessMetrics(mean=2 / 3, worst=2 / 3, stable=0.0, nominal=2 / 3)
        assert m.stable <= m.worst <= m.mean

        with pytest.raises(ValidationError):
            RobustnessMetrics(mean=0.5, worst=0.6, stable=0.4)

        with pytest.raises(ValidationError):
            RobustnessMetrics(mean=0.8, worst=0.5, stable=0.6)

    def test_evidence_level_gating_and_safety_boundaries(self) -> None:
        photo_ops = allowed_operations(EvidenceLevel.PHOTO_AUDIT)
        assert "audit" in photo_ops
        assert "optimize_process" not in photo_ops
        assert "physical_budget" not in photo_ops
        assert "production_release" not in photo_ops

        sim_ops = allowed_operations(EvidenceLevel.DESIGN_SIMULATION)
        assert "illustrative_optimize" in sim_ops
        assert "production_release" not in sim_ops

        eng_ops = allowed_operations(EvidenceLevel.ENGINEERING_EVALUATION)
        assert "optimize_process" in eng_ops
        assert "physical_budget" in eng_ops
        assert "production_release" not in eng_ops
        assert "regulatory_approval" not in eng_ops


class TestCanonicalFixturesAndExports:
    def test_canonical_2x5_designs_and_bundle_match_report_benchmarks(self) -> None:
        cg = build_canonical_2x5_design("CG")
        assert len(cg.geometry.cells) == 10
        assert [c.cell_id for c in cg.geometry.cells] == list("ABCDEFGHIJ")
        # 2 packets * 4 required fields = 8 instances
        assert len(cg.instances) == 8

        cgj = build_canonical_2x5_design("CGJ")
        assert len(cgj.instances) == 12

        beg = build_canonical_2x5_design("BEG")
        assert len(beg.instances) == 12

        bundle = build_canonical_2x5_bundle()
        assert isinstance(bundle, ResultBundle)
        assert bundle.export_restrictions.non_regulatory_audit_only is True
        assert bundle.export_restrictions.permits_pack_release is False
        assert bundle.solver_proof_status == SolverProofStatus.OPTIMAL
        assert bundle.independent_check_passed is True
        assert bundle.population_summary[PopulationProfile.RECTANGULAR].total_events == 44
        assert bundle.population_summary[PopulationProfile.ALL_CONNECTED].total_events == 274
        assert bundle.population_summary[PopulationProfile.CONNECTED_STOCK].total_events == 90

        # JSON round-trip lossless
        raw = bundle.model_dump_json()
        reloaded = ResultBundle.model_validate_json(raw)
        assert reloaded == bundle

    def test_audit_plan_defaults_support_grid_agnostic_routing(self) -> None:
        plan = AuditPlan(
            plan_id="plan-default",
            required_fields=list(FieldType),
            execution_mode=ExecutionMode.AUTO,
            objective_mode=ObjectiveMode.STABLE_JOINT,
        )
        assert plan.limits.max_cells_exhaustive == 15
        assert plan.limits.max_events_interactive == 5000
        assert plan.limits.max_scenarios_interactive == 25
        assert plan.limits.solver_time_limit_s == 15.0

    def test_all_eight_api_models_instantiable(self) -> None:
        health = HealthResponse(status="ok", version="0.1.0", ready=True)
        assert health.ready is True
        # Ensure all 8 request/response classes are valid Pydantic models
        for cls in (
            ExtractRequest,
            ExtractResponse,
            ValidateRequest,
            ValidateResponse,
            AuditRequest,
            AuditResponse,
            ReplayRequest,
            ReplayResponse,
            OptimizeRequest,
            OptimizeResponse,
            BudgetRequest,
            BudgetResponse,
            VisualTestRequest,
            VisualTestResponse,
        ):
            schema = cls.model_json_schema()
            assert "properties" in schema

    def test_json_schema_and_typescript_export(self) -> None:
        js = export_json_schema()
        parsed = json.loads(js)
        assert "$defs" in parsed or "definitions" in parsed
        for core_name in (
            "SourceRevision",
            "Instance",
            "StripGeometry",
            "ProcessProfile",
            "AuditPlan",
            "ResultBundle",
        ):
            assert core_name in js

        ts = export_typescript_types()
        for core_name in (
            "export interface SourceRevision",
            "export interface Instance",
            "export interface StripGeometry",
            "export interface ProcessProfile",
            "export interface AuditPlan",
            "export interface ResultBundle",
        ):
            assert core_name in ts

    def test_committed_json_fixtures_and_generated_files_stay_in_sync(self) -> None:
        from pathlib import Path

        from shared.schemas import DesignSnapshot

        fixtures_dir = Path("shared/schemas/fixtures")
        for fname in ("strip_2x5_cg.json", "strip_2x5_cgj.json", "strip_2x5_beg.json"):
            snap = DesignSnapshot.model_validate_json((fixtures_dir / fname).read_text(encoding="utf-8"))
            assert len(snap.geometry.cells) == 10

        bundle_path = fixtures_dir / "mock_audit_cg_bundle.json"
        bundle = ResultBundle.model_validate_json(bundle_path.read_text(encoding="utf-8"))
        assert bundle.population_summary[PopulationProfile.ALL_CONNECTED].total_events == 274

        gen_dir = Path("shared/schemas/generated")
        assert (gen_dir / "striplint.schema.json").read_text(encoding="utf-8") == export_json_schema()
        assert (gen_dir / "striplint.d.ts").read_text(encoding="utf-8") == export_typescript_types()
