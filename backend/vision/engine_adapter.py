"""Adapter bridging StripLint's deterministic engine to CP4 blind visual testing.

Delegates ALL separation topology, seam loss bands, scenario realization, and
three-state containment scoring directly to ``backend.engine`` without
re-implementing geometry or scoring logic.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from shapely.geometry.base import BaseGeometry

from backend.engine.containment import (
    MasterContradictionError,
    build_retained_polygon,
    check_master_consistency,
    evaluate_component,
    realize_instances_for_scenario,
)
from backend.engine.topology import (
    SeparationEventSpec,
    TopologyValidationError,
    enumerate_connected_events,
    evaluate_custom_selection,
    route_execution_mode,
)
from backend.vision.errors import VisualTestError
from backend.vision.types import EngineVisualContext
from shared.schemas.enums import ComponentRole, ComponentStatus, ExecutionMode
from shared.schemas.geometry import StripGeometry
from shared.schemas.models import ComponentOutcome, Instance, WorkloadLimits


@dataclass(frozen=True)
class ResolvedFragmentSpec:
    """Engine-resolved retained piece specification ready for blind fragment rendering."""

    event_id: str
    component_id: str
    role: ComponentRole
    cell_ids: tuple[str, ...]
    cut_seam_ids: tuple[str, ...]
    retained_geometry: BaseGeometry
    unclipped_geometry: BaseGeometry
    component_outcome: ComponentOutcome
    geometry_complete: bool | None
    realized_instances: tuple[Instance, ...]
    scenario_id: str
    assumptions: tuple[str, ...]


def _status_to_geometry_complete(status: ComponentStatus) -> bool | None:
    if status == ComponentStatus.COMPLETE:
        return True
    if status == ComponentStatus.FAILED_MISSING:
        return False
    return None


def _build_assumptions(
    geometry: StripGeometry,
    ctx: EngineVisualContext,
    *,
    used_default_context: bool,
    clearance_um: int,
    repeat_pitch_mm: float | None,
) -> tuple[str, ...]:
    scenario = ctx.scenario
    profile = ctx.process_profile
    notes: list[str] = []
    if used_default_context or profile is None:
        notes.append("nominal_illustrative_assumptions_used")
    notes.extend(
        [
            f"geometry_unit={geometry.unit}",
            f"scenario_id={scenario.scenario_id}",
            f"artwork_offset_mm=({scenario.artwork_dx},{scenario.artwork_dy})",
            f"coder_offset_mm=({scenario.coder_dx},{scenario.coder_dy})",
            f"coder_relative_to_foil={scenario.coder_relative_to_foil}",
            f"seam_loss_band_mm={scenario.seam_loss_band}",
            f"default_loss_band_mm={geometry.default_loss_band}",
            f"outer_trim_mm={ctx.outer_trim_mm}",
            f"clearance_um={clearance_um}",
            f"position_uncertainty_mm={ctx.position_uncertainty_mm}",
            f"repeat_pitch_mm={repeat_pitch_mm if repeat_pitch_mm is not None else 'none'}",
            f"process_profile_id={profile.profile_id if profile is not None else 'none'}",
            f"require_paired_name_strength={ctx.require_paired_name_strength}",
        ]
    )
    if ctx.mandatory_prefixes:
        prefix_desc = ",".join(
            f"{field.value}:{prefix}"
            for field, prefix in sorted(ctx.mandatory_prefixes.items(), key=lambda kv: kv[0].value)
        )
        notes.append(f"mandatory_prefixes={prefix_desc}")
    return tuple(notes)


def _validate_event_ids(event_ids: Sequence[str]) -> list[str]:
    if not event_ids:
        raise VisualTestError("event_ids must contain at least one separation event ID")
    validated: list[str] = []
    seen: set[str] = set()
    for raw_eid in event_ids:
        if not isinstance(raw_eid, str) or not raw_eid.strip():
            raise VisualTestError("Each event_id must be a non-empty string")
        eid = raw_eid.strip()
        if eid in seen:
            raise VisualTestError(f"Duplicate event_id requested: {eid!r}")
        seen.add(eid)
        validated.append(eid)
    return validated


def _resolve_event_specs(
    geometry: StripGeometry,
    requested_event_ids: Sequence[str],
    ctx: EngineVisualContext,
) -> dict[str, SeparationEventSpec]:
    resolved: dict[str, SeparationEventSpec] = {}
    custom = ctx.custom_selections or {}

    for eid in requested_event_ids:
        if eid in custom:
            try:
                spec, reason = evaluate_custom_selection(geometry, custom[eid])
            except (TopologyValidationError, ValueError) as exc:
                raise VisualTestError(
                    f"Failed validating custom selection for event {eid!r}: {exc}"
                ) from exc
            if spec is None or reason is not None:
                raise VisualTestError(
                    f"Custom selection for event {eid!r} rejected by topology engine: {reason}"
                )
            resolved[eid] = spec

    remaining = [eid for eid in requested_event_ids if eid not in resolved]
    if not remaining:
        return resolved

    limits = WorkloadLimits(
        max_cells_exhaustive=ctx.max_cells_enumerate,
        max_events_interactive=ctx.max_events_enumerate,
    )
    try:
        mode = route_execution_mode(geometry, ExecutionMode.AUTO, limits)
    except (TopologyValidationError, ValueError) as exc:
        raise VisualTestError(f"Topology routing failed: {exc}") from exc

    if mode != ExecutionMode.EXHAUSTIVE:
        raise VisualTestError(
            f"Strip ({len(geometry.cells)} cells) exceeds interactive enumeration caps "
            f"(max_cells_enumerate={ctx.max_cells_enumerate}, "
            f"max_events_enumerate={ctx.max_events_enumerate}; routed mode={mode.value}). "
            "Supply explicit context.custom_selections for requested event_ids."
        )

    try:
        events = enumerate_connected_events(geometry, max_events=ctx.max_events_enumerate + 1)
    except (TopologyValidationError, ValueError) as exc:
        raise VisualTestError(f"Connected event enumeration failed: {exc}") from exc

    if len(events) > ctx.max_events_enumerate:
        raise VisualTestError(
            f"Enumerated connected events exceeded max_events_enumerate={ctx.max_events_enumerate}. "
            "Supply explicit context.custom_selections for requested event_ids."
        )

    by_id = {ev.event_id: ev for ev in events}
    for eid in remaining:
        if eid not in by_id:
            raise VisualTestError(
                f"Unknown or invalid separation event_id {eid!r} for geometry "
                f"{geometry.geometry_id!r}"
            )
        resolved[eid] = by_id[eid]

    return resolved


def resolve_events_for_visual_test(
    geometry: StripGeometry,
    instances: Sequence[Instance],
    event_ids: Sequence[str],
    *,
    context: EngineVisualContext | None = None,
) -> list[ResolvedFragmentSpec]:
    """Resolve requested separation events into scored outgoing and stock fragment specs.

    Evaluates outgoing piece and every remaining stock component separately
    (never pooling across pieces) under exact ``backend.engine`` geometry,
    loss-band, scenario-realization, and three-state containment rules.
    """
    validated_eids = _validate_event_ids(event_ids)

    try:
        check_master_consistency(instances)
    except MasterContradictionError as exc:
        raise VisualTestError(str(exc)) from exc

    used_default_context = context is None
    ctx = EngineVisualContext() if context is None else context

    if not ctx.allow_nominal_illustrative and ctx.process_profile is None:
        raise VisualTestError(
            "Explicit process_profile is required when allow_nominal_illustrative is False"
        )

    profile = ctx.process_profile
    clearance_um = profile.clearance_um if profile is not None else 0
    repeat_pitch_mm = profile.repeat_pitch_mm if profile is not None else None
    scenario = ctx.scenario

    event_specs = _resolve_event_specs(geometry, validated_eids, ctx)

    try:
        realized = realize_instances_for_scenario(
            instances=instances,
            geometry=geometry,
            scenario=scenario,
            repeat_pitch_mm=repeat_pitch_mm,
        )
    except ValueError as exc:
        raise VisualTestError(f"Scenario instance realization failed: {exc}") from exc

    realized_tuple = tuple(realized)
    assumptions = _build_assumptions(
        geometry,
        ctx,
        used_default_context=used_default_context,
        clearance_um=clearance_um,
        repeat_pitch_mm=repeat_pitch_mm,
    )

    fragments: list[ResolvedFragmentSpec] = []
    for eid in validated_eids:
        spec = event_specs[eid]
        pieces: list[tuple[str, ComponentRole, tuple[str, ...]]] = [
            (f"out-{'_'.join(spec.outgoing_cells)}", ComponentRole.OUTGOING, spec.outgoing_cells),
        ]
        for idx, stock_cells in enumerate(spec.stock_components):
            pieces.append(
                (
                    f"stock-{idx}-{'_'.join(stock_cells)}",
                    ComponentRole.STOCK,
                    stock_cells,
                )
            )

        for component_id, role, cell_ids in pieces:
            try:
                retained = build_retained_polygon(
                    geometry,
                    cell_ids,
                    spec.cut_seam_ids,
                    extra_seam_loss_mm=scenario.seam_loss_band,
                    outer_trim_mm=ctx.outer_trim_mm,
                )
                unclipped = build_retained_polygon(geometry, cell_ids, ())
                outcome = evaluate_component(
                    component_id=component_id,
                    cell_ids=cell_ids,
                    retained_poly=retained,
                    unclipped_poly=unclipped,
                    instances=realized_tuple,
                    required_fields=ctx.required_fields,
                    role=role,
                    clearance_um=clearance_um,
                    position_uncertainty_mm=ctx.position_uncertainty_mm,
                    geometry_unit=geometry.unit,
                    mandatory_prefixes=ctx.mandatory_prefixes,
                    require_paired_name_strength=ctx.require_paired_name_strength,
                )
            except ValueError as exc:
                raise VisualTestError(
                    f"Engine evaluation failed for event {eid!r} component {component_id!r}: {exc}"
                ) from exc

            fragments.append(
                ResolvedFragmentSpec(
                    event_id=eid,
                    component_id=component_id,
                    role=role,
                    cell_ids=cell_ids,
                    cut_seam_ids=spec.cut_seam_ids,
                    retained_geometry=retained,
                    unclipped_geometry=unclipped,
                    component_outcome=outcome,
                    geometry_complete=_status_to_geometry_complete(outcome.status),
                    realized_instances=realized_tuple,
                    scenario_id=scenario.scenario_id,
                    assumptions=assumptions,
                )
            )

    return fragments
