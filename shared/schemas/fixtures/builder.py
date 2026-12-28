from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from shared.schemas.digest import compute_canonical_digest
from shared.schemas.enums import (
    ComponentRole,
    ComponentStatus,
    EvidenceLevel,
    ExecutionMode,
    FieldOutcomeState,
    FieldType,
    LayerType,
    MissingReason,
    ObservationState,
    PlacementPermission,
    PopulationProfile,
    ReviewState,
    SolverProofStatus,
)
from shared.schemas.geometry import (
    CellGeometry,
    GridShape,
    Point2D,
    Polygon2D,
    SeamPolyline,
    StripGeometry,
    Transform2D,
)
from shared.schemas.models import (
    AnchorSite,
    AuditPlan,
    ComponentOutcome,
    DesignDelta,
    DesignSnapshot,
    EventOutcome,
    FieldOutcome,
    InputDigests,
    Instance,
    LayerOffsetSpec,
    PopulationSummary,
    ProcessProfile,
    RepetitionBounds,
    ReplayStep,
    ReplayTraceResult,
    ResultBundle,
    RobustnessMetrics,
    ScarcityBound,
    SourceRevision,
    TextTemplate,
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


def _default_cell_id(row: int, col: int, cols: int, total_cells: int) -> str:
    idx = row * cols + col
    if total_cells <= 26:
        return chr(ord("A") + idx)
    return f"R{row + 1}C{col + 1}"


def build_grid_geometry(
    rows: int,
    cols: int,
    cell_width_mm: float = 20.0,
    cell_height_mm: float = 20.0,
    geometry_id: str | None = None,
) -> StripGeometry:
    """Build a grid-agnostic r x c StripGeometry with exact shared-edge neighbors & seams."""
    total = rows * cols
    cells: list[CellGeometry] = []
    id_grid: list[list[str]] = []

    for r in range(rows):
        row_ids: list[str] = []
        for c in range(cols):
            cid = _default_cell_id(r, c, cols, total)
            row_ids.append(cid)
            x0, y0 = c * cell_width_mm, r * cell_height_mm
            x1, y1 = x0 + cell_width_mm, y0 + cell_height_mm
            pad_x, pad_y = cell_width_mm * 0.2, cell_height_mm * 0.2
            cells.append(
                CellGeometry(
                    cell_id=cid,
                    row=r,
                    col=c,
                    polygon=_rect(x0, y0, x1, y1),
                    pocket_keep_out=_rect(x0 + pad_x, y0 + pad_y, x1 - pad_x, y1 - pad_y),
                    label=cid,
                )
            )
        id_grid.append(row_ids)

    neighbors: list[tuple[str, str]] = []
    seams: list[SeamPolyline] = []
    # Horizontal neighbors (vertical seam between (r, c) and (r, c+1))
    for r in range(rows):
        for c in range(cols - 1):
            a, b = id_grid[r][c], id_grid[r][c + 1]
            neighbors.append((a, b))
            x = (c + 1) * cell_width_mm
            seams.append(
                SeamPolyline(
                    seam_id=f"seam-{a}-{b}",
                    cell_a=a,
                    cell_b=b,
                    points=[Point2D(x=x, y=r * cell_height_mm), Point2D(x=x, y=(r + 1) * cell_height_mm)],
                )
            )
    # Vertical neighbors (horizontal seam between (r, c) and (r+1, c))
    for r in range(rows - 1):
        for c in range(cols):
            a, b = id_grid[r][c], id_grid[r + 1][c]
            neighbors.append((a, b))
            y = (r + 1) * cell_height_mm
            seams.append(
                SeamPolyline(
                    seam_id=f"seam-{a}-{b}",
                    cell_a=a,
                    cell_b=b,
                    points=[Point2D(x=c * cell_width_mm, y=y), Point2D(x=(c + 1) * cell_width_mm, y=y)],
                )
            )

    return StripGeometry(
        geometry_id=geometry_id or f"grid-{rows}x{cols}",
        unit="mm",
        oriented_outline=_rect(0.0, 0.0, cols * cell_width_mm, rows * cell_height_mm),
        grid_shape=GridShape(rows=rows, cols=cols),
        cells=cells,
        neighbor_pairs=neighbors,
        seam_polylines=seams,
        path_policy="unrestricted_shared_edge",
        default_loss_band=0.0,
    )


def build_canonical_2x5_design(packet_cells: Sequence[str] | str = "CG") -> DesignSnapshot:
    """Build one of the Technical Report's worked 2x5 packet fixtures (e.g. CG, CH, DG, CGJ, BEG)."""
    cell_list = list(packet_cells)
    label = "".join(cell_list)
    geom = build_grid_geometry(rows=2, cols=5, cell_width_mm=20.0, cell_height_mm=20.0, geometry_id="strip-2x5-unrestricted")
    cell_map = {c.cell_id: c for c in geom.cells}

    approved_values = {
        FieldType.NAME: "SYNTHAMOL",
        FieldType.STRENGTH: "500 mg",
        FieldType.BATCH: "LOT SL2601",
        FieldType.EXPIRY: "EXP 12/2028",
    }

    instances: list[Instance] = []
    for cid in cell_list:
        cell = cell_map[cid]
        x0 = min(p.x for p in cell.polygon.points)
        y0 = min(p.y for p in cell.polygon.points)
        for idx, ftype in enumerate(FieldType):
            layer = (
                LayerType.VARIABLE_CODER
                if ftype in (FieldType.BATCH, FieldType.EXPIRY)
                else LayerType.REGISTERED_ARTWORK
            )
            fy0 = y0 + 2.0 + idx * 4.0
            instances.append(
                Instance(
                    instance_id=f"inst-{label}-{cid}-{ftype.value.lower()}",
                    type=ftype,
                    raw=approved_values[ftype],
                    approved_value_ref=approved_values[ftype],
                    semantic_group=f"pkt-{cid}",
                    polygon=_rect(x0 + 2.0, fy0, x0 + 18.0, fy0 + 3.0),
                    layer=layer,
                    permission=PlacementPermission.MOVABLE,
                    observation_state=ObservationState.VISIBLE,
                    review_state=ReviewState.CONFIRMED,
                    cell_hint=cid,
                )
            )

    anchors = [
        AnchorSite(
            anchor_id=f"anchor-{c.cell_id}",
            cell_id=c.cell_id,
            layer=LayerType.REGISTERED_ARTWORK,
            polygon=_rect(
                min(p.x for p in c.polygon.points) + 2.0,
                min(p.y for p in c.polygon.points) + 2.0,
                max(p.x for p in c.polygon.points) - 2.0,
                max(p.y for p in c.polygon.points) - 2.0,
            ),
            allowed_template_ids=["tpl-packet-4field"],
        )
        for c in geom.cells
    ]

    profile = ProcessProfile(
        profile_id=f"profile-2x5-{label.lower()}",
        source="StripLint Technical Report v3 synthetic benchmark (p. 14, 25-27)",
        unit="mm",
        layer_offsets=[
            LayerOffsetSpec(layer=LayerType.REGISTERED_ARTWORK, relative_to="tooling", dx_offsets=[0.0], dy_offsets=[0.0]),
            LayerOffsetSpec(layer=LayerType.VARIABLE_CODER, relative_to="foil", dx_offsets=[0.0], dy_offsets=[0.0]),
        ],
        text_templates=[
            TextTemplate(
                template_id="tpl-packet-4field",
                fields=list(FieldType),
                layer=LayerType.REGISTERED_ARTWORK,
                width=16.0,
                height=15.0,
                allocated_area_mm2=240.0,
            )
        ],
        anchors=anchors,
        repetition_bounds=[
            RepetitionBounds(field=f, min_copies=1, max_copies=len(cell_list)) for f in FieldType
        ],
        clearance_um=0,
        area_limits_mm2={LayerType.REGISTERED_ARTWORK.value: 240.0 * len(cell_list)},
    )

    rev = SourceRevision(
        revision_id=f"rev-2x5-{label.lower()}-v1",
        parent_revision_id=None,
        design_id=f"design-2x5-{label.lower()}",
        product_id="prod-synthamol-500mg",
        source_permission="authorized_synthetic_fixture",
        artifact_digest=compute_canonical_digest({"fixture": label, "grid": "2x5"}),
        side="synthetic_flat",
        width=100.0,
        height=40.0,
        unit="mm",
        forward_transform=Transform2D.identity(),
        inverse_transform=Transform2D.identity(),
        scale_evidence="declared_synthetic_mm",
        evidence_level=EvidenceLevel.DESIGN_SIMULATION,
        reviewer="striplint_reference",
        timestamp=datetime(2026, 12, 28, 12, 0, tzinfo=UTC),
        model_provenance="manual_synthetic_fixture",
    )

    return DesignSnapshot(
        design_label=label,
        revision=rev,
        geometry=geom,
        instances=instances,
        process_profile=profile,
    )


def build_canonical_2x5_bundle() -> ResultBundle:
    """Build a verified mock ResultBundle matching Report pp. 11-14 & 25-28 for UI/API CP0."""
    cg = build_canonical_2x5_design("CG")
    plan = AuditPlan(plan_id="plan-2x5-reference", target_joint_fraction=0.35)

    preserved_c = [
        FieldOutcome(field=f, state=FieldOutcomeState.PRESERVED, retained_instance_id=f"inst-CG-C-{f.value.lower()}")
        for f in FieldType
    ]
    preserved_g = [
        FieldOutcome(field=f, state=FieldOutcomeState.PRESERVED, retained_instance_id=f"inst-CG-G-{f.value.lower()}")
        for f in FieldType
    ]
    missing_deij = [
        FieldOutcome(field=f, state=FieldOutcomeState.MISSING, missing_reason=MissingReason.OUTSIDE)
        for f in FieldType
    ]

    # Report p. 11 witness: outgoing CH splits stock into ABFG (has G) and DEIJ (empty -> joint fails)
    ch_event = EventOutcome(
        event_id="evt-CH",
        scenario_id="nominal",
        outgoing_cells=["C", "H"],
        outgoing=ComponentOutcome(
            component_id="out-CH",
            role=ComponentRole.OUTGOING,
            cell_ids=["C", "H"],
            field_outcomes=preserved_c,
            status=ComponentStatus.COMPLETE,
        ),
        stock_components=[
            ComponentOutcome(
                component_id="stock-ABFG",
                role=ComponentRole.STOCK,
                cell_ids=["A", "B", "F", "G"],
                field_outcomes=preserved_g,
                status=ComponentStatus.COMPLETE,
            ),
            ComponentOutcome(
                component_id="stock-DEIJ",
                role=ComponentRole.STOCK,
                cell_ids=["D", "E", "I", "J"],
                field_outcomes=missing_deij,
                status=ComponentStatus.FAILED_MISSING,
            ),
        ],
        outgoing_passes=True,
        stock_passes=False,
        joint_passes=False,
        incomplete_stock_units=4,
    )

    # Report p. 12 sequential replay trace on CG: ABC -> FG -> DEIJ -> H
    replay_cg = ReplayTraceResult(
        trace_id="trace-report-p12-CG",
        scenario_id="nominal",
        steps=[
            ReplayStep(
                step_index=1,
                parent_component_cells=list("ABCDEFGHIJ"),
                outgoing_cells=["A", "B", "C"],
                outgoing_complete=True,
                remaining_stock_groups=[list("DEFGHIJ")],
                stock_complete=True,
                incomplete_stock_units=0,
                total_stock_units=7,
            ),
            ReplayStep(
                step_index=2,
                parent_component_cells=list("DEFGHIJ"),
                outgoing_cells=["F", "G"],
                outgoing_complete=True,
                remaining_stock_groups=[list("DEHIJ")],
                stock_complete=False,
                incomplete_stock_units=5,
                total_stock_units=5,
            ),
            ReplayStep(
                step_index=3,
                parent_component_cells=list("DEHIJ"),
                outgoing_cells=["D", "E", "I", "J"],
                outgoing_complete=False,
                remaining_stock_groups=[["H"]],
                stock_complete=False,
                incomplete_stock_units=1,
                total_stock_units=1,
            ),
            ReplayStep(
                step_index=4,
                parent_component_cells=["H"],
                outgoing_cells=["H"],
                outgoing_complete=False,
                remaining_stock_groups=[],
                stock_complete=None,
                incomplete_stock_units=0,
                total_stock_units=0,
            ),
        ],
        complete_issues=2,
        total_issues=4,
        joint_proper_splits=1,
        total_proper_splits=3,
        first_stock_failure_step=2,
        peak_incomplete_stock_units=5,
    )

    return ResultBundle(
        bundle_id="bundle-2x5-cg-reference",
        input_digests=InputDigests(
            revision_digest=cg.revision.revision_digest,
            geometry_digest=compute_canonical_digest(cg.geometry),
            profile_digest=compute_canonical_digest(cg.process_profile),
            plan_digest=plan.plan_digest,
        ),
        evidence_level=EvidenceLevel.DESIGN_SIMULATION,
        execution_mode_used=ExecutionMode.EXHAUSTIVE,
        population_summary={
            PopulationProfile.RECTANGULAR: PopulationSummary(
                profile=PopulationProfile.RECTANGULAR,
                total_events=44,
                outgoing_successes=27,
                joint_successes=19,
                pair_successes=6,
                pair_total=13,
                singleton_successes=2,
                singleton_total=10,
                outgoing_metrics=RobustnessMetrics(mean=27 / 44, worst=27 / 44, stable=27 / 44, nominal=27 / 44),
                joint_metrics=RobustnessMetrics(mean=19 / 44, worst=19 / 44, stable=19 / 44, nominal=19 / 44),
            ),
            PopulationProfile.ALL_CONNECTED: PopulationSummary(
                profile=PopulationProfile.ALL_CONNECTED,
                total_events=274,
                outgoing_successes=247,
                joint_successes=48,
                pair_successes=6,
                pair_total=13,
                singleton_successes=2,
                singleton_total=10,
                outgoing_metrics=RobustnessMetrics(mean=247 / 274, worst=247 / 274, stable=247 / 274, nominal=247 / 274),
                joint_metrics=RobustnessMetrics(mean=48 / 274, worst=48 / 274, stable=48 / 274, nominal=48 / 274),
            ),
            PopulationProfile.CONNECTED_STOCK: PopulationSummary(
                profile=PopulationProfile.CONNECTED_STOCK,
                total_events=90,
                outgoing_successes=69,
                joint_successes=48,
                pair_successes=6,
                pair_total=13,
                singleton_successes=2,
                singleton_total=10,
                outgoing_metrics=RobustnessMetrics(mean=69 / 90, worst=69 / 90, stable=69 / 90, nominal=69 / 90),
                joint_metrics=RobustnessMetrics(mean=48 / 90, worst=48 / 90, stable=48 / 90, nominal=48 / 90),
            ),
        },
        intact_control=ComponentOutcome(
            component_id="intact-strip",
            role=ComponentRole.INTACT,
            cell_ids=list("ABCDEFGHIJ"),
            field_outcomes=preserved_c,
            status=ComponentStatus.COMPLETE,
        ),
        sample_events=[ch_event],
        scarcity_bound=ScarcityBound(
            max_joint_events_by_count=90,
            total_events=274,
            count_ceiling_fraction=90 / 274,
            rules_out_target=True,
            explanation=(
                "Two packets allow at most 90/274 (32.85%) joint successes by piece-count ceiling; "
                "a 35% target (96/274) requires at least one additional packet."
            ),
        ),
        solver_proof_status=SolverProofStatus.OPTIMAL,
        solver_elapsed_s=0.012,
        independent_check_passed=True,
        deltas=[
            DesignDelta(
                candidate_id="CH",
                baseline_id="CG",
                accepted_under_floors=False,
                rejection_reasons=["Pair coverage regresses from 6/13 to 5/13"],
            ),
            DesignDelta(
                candidate_id="DG",
                baseline_id="CG",
                accepted_under_floors=False,
                rejection_reasons=["Outgoing coverage regresses from 247/274 to 238/274"],
            ),
            DesignDelta(
                candidate_id="CGJ",
                baseline_id="CG",
                extra_copies_by_field={f.value: 1 for f in FieldType},
                extra_area_by_layer_mm2={LayerType.REGISTERED_ARTWORK.value: 240.0},
                accepted_under_floors=True,
            ),
            DesignDelta(
                candidate_id="BEG",
                baseline_id="CG",
                extra_copies_by_field={f.value: 1 for f in FieldType},
                extra_area_by_layer_mm2={LayerType.REGISTERED_ARTWORK.value: 240.0},
                accepted_under_floors=True,
            ),
        ],
        replay_results=[replay_cg],
    )


def write_canonical_fixture_files(out_dir: Path | None = None) -> list[Path]:
    """Serialize canonical JSON fixtures for UI mocks and cross-team tests."""
    target = out_dir or Path(__file__).resolve().parent
    target.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for code in ("CG", "CGJ", "BEG"):
        snap = build_canonical_2x5_design(code)
        p = target / f"strip_2x5_{code.lower()}.json"
        p.write_text(snap.model_dump_json(indent=2) + "\n", encoding="utf-8")
        written.append(p)
    bundle = build_canonical_2x5_bundle()
    bp = target / "mock_audit_cg_bundle.json"
    bp.write_text(bundle.model_dump_json(indent=2) + "\n", encoding="utf-8")
    written.append(bp)
    return written


if __name__ == "__main__":
    for path in write_canonical_fixture_files():
        print(f"Wrote {path}")
