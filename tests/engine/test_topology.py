from __future__ import annotations

from collections import Counter

import pytest

from backend.engine.topology import (
    TopologyValidationError,
    build_cell_graph,
    enumerate_connected_events,
    enumerate_connected_events_bitmask,
    enumerate_rectangular_events,
    evaluate_custom_selection,
    filter_connected_stock,
    route_execution_mode,
    sample_events_stratified,
)
from shared.schemas import (
    CellGeometry,
    ExecutionMode,
    Point2D,
    Polygon2D,
    SeamPolyline,
    StripGeometry,
    WorkloadLimits,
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


class TestReference2x5And3x5Enumeration:
    def test_2x5_exact_counts_and_histograms_report_p10_p28(self) -> None:
        geom = build_grid_geometry(rows=2, cols=5)

        rect_events = enumerate_rectangular_events(geom)
        assert len(rect_events) == 44
        rect_by_size = [sum(1 for e in rect_events if len(e.outgoing_cells) == k) for k in range(1, 10)]
        assert rect_by_size == [10, 13, 6, 8, 2, 3, 0, 2, 0]

        conn_growth, rejected = enumerate_connected_events(geom, return_rejected=True)
        assert rejected == []
        assert len(conn_growth) == 274
        conn_by_size = [sum(1 for e in conn_growth if len(e.outgoing_cells) == k) for k in range(1, 10)]
        assert conn_by_size == [10, 13, 22, 32, 44, 55, 54, 34, 10]

        # Singletons = 10, Adjacent pairs = 13
        assert conn_by_size[0] == 10
        assert conn_by_size[1] == 13

        # Independent bitmask + flood-fill check over all 1,023 nonempty masks (Report p. 14)
        conn_mask, nonempty_mask_count = enumerate_connected_events_bitmask(geom)
        assert nonempty_mask_count == 1023
        assert {e.outgoing_cells for e in conn_mask} == {e.outgoing_cells for e in conn_growth}

        # Stock piece distribution (Report p. 28): 90 two-piece (1 stock), 166 three-piece, 18 four-piece
        conn_stock = filter_connected_stock(conn_growth)
        assert len(conn_stock) == 90
        piece_counts = Counter(1 + len(e.stock_components) for e in conn_growth)
        assert piece_counts == {2: 90, 3: 166, 4: 18}

    def test_3x5_exact_5725_connected_sets_and_routing_report_p29(self) -> None:
        geom = build_grid_geometry(rows=3, cols=5)
        conn_growth = enumerate_connected_events(geom)
        conn_mask, mask_count = enumerate_connected_events_bitmask(geom)
        assert mask_count == 32767
        assert len(conn_growth) == 5725
        assert len(conn_mask) == 5725

        # Auto routing: 2x5 (274 <= 5000) -> EXHAUSTIVE; 3x5 (5725 > 5000) -> STREAMED; 4x5 (20 > 15 cells) -> SAMPLED
        limits = WorkloadLimits()
        assert route_execution_mode(build_grid_geometry(2, 5), ExecutionMode.AUTO, limits) == ExecutionMode.EXHAUSTIVE
        assert route_execution_mode(geom, ExecutionMode.AUTO, limits) == ExecutionMode.STREAMED
        assert route_execution_mode(build_grid_geometry(4, 5), ExecutionMode.AUTO, limits) == ExecutionMode.SAMPLED

    def test_ch_outgoing_splits_stock_into_abfg_and_deij_report_p11(self) -> None:
        geom = build_grid_geometry(rows=2, cols=5)
        ev, reason = evaluate_custom_selection(geom, ["C", "H"])
        assert reason is None
        assert ev is not None
        assert ev.outgoing_cells == ("C", "H")
        assert ev.stock_components == (("A", "B", "F", "G"), ("D", "E", "I", "J"))


class TestAdjacencyForbiddenSeamsAndAccess:
    def test_diagonal_pair_is_disconnected_and_corner_touch_rejected_report_p22(self) -> None:
        geom = build_grid_geometry(rows=2, cols=5)
        ev, reason = evaluate_custom_selection(geom, ["A", "G"])
        assert ev is None
        assert reason == "disconnected_selection"

        # Explicit corner-only neighbor pair must fail topology check
        c1 = CellGeometry(cell_id="C1", polygon=_rect(0, 0, 10, 10))
        c2 = CellGeometry(cell_id="C2", polygon=_rect(10, 10, 20, 20))  # touches only at (10, 10)
        bad_geom = StripGeometry(
            geometry_id="corner-only",
            unit="mm",
            oriented_outline=_rect(0, 0, 20, 20),
            cells=[c1, c2],
            neighbor_pairs=[("C1", "C2")],
        )
        with pytest.raises(TopologyValidationError):
            build_cell_graph(bad_geom)

    def test_forbidden_seam_rejects_crossing_but_preserves_internal_connectivity_report_p10_p22(self) -> None:
        base = build_grid_geometry(rows=2, cols=5)
        updated_seams = [
            SeamPolyline(
                seam_id=s.seam_id,
                cell_a=s.cell_a,
                cell_b=s.cell_b,
                points=s.points,
                allowed=(False if {s.cell_a, s.cell_b} == {"C", "D"} else s.allowed),
                exposed_access=s.exposed_access,
            )
            for s in base.seam_polylines
        ]
        geom = StripGeometry(
            geometry_id="forbid-CD",
            unit=base.unit,
            oriented_outline=base.oriented_outline,
            grid_shape=base.grid_shape,
            cells=base.cells,
            neighbor_pairs=base.neighbor_pairs,
            seam_polylines=updated_seams,
        )

        # {A, B, C} must separate C from D across forbidden seam -> rejected
        ev_abc, reason_abc = evaluate_custom_selection(geom, ["A", "B", "C"])
        assert ev_abc is None
        assert reason_abc == "forbidden_seam_crossed"

        # {C, D} keeps forbidden seam internal to outgoing -> accepted
        ev_cd, reason_cd = evaluate_custom_selection(geom, ["C", "D"])
        assert reason_cd is None
        assert ev_cd is not None

        # {A, F} cuts A-B and F-G; forbidden C-D stays inside stock and must NOT disconnect stock
        ev_af, reason_af = evaluate_custom_selection(geom, ["A", "F"])
        assert reason_af is None
        assert ev_af is not None
        assert len(ev_af.stock_components) == 1

    def test_inaccessible_interface_rejected_report_p10_p22(self) -> None:
        # 3x3 strip under exterior_accessible policy: center cell E has an internal loop with zero exterior access
        base_3x3 = build_grid_geometry(rows=3, cols=3)
        geom_ext = StripGeometry(
            geometry_id="3x3-ext",
            unit=base_3x3.unit,
            oriented_outline=base_3x3.oriented_outline,
            grid_shape=base_3x3.grid_shape,
            cells=base_3x3.cells,
            neighbor_pairs=base_3x3.neighbor_pairs,
            seam_polylines=base_3x3.seam_polylines,
            path_policy="exterior_accessible",
        )
        ev_center, reason_center = evaluate_custom_selection(geom_ext, ["E"])
        assert ev_center is None
        assert reason_center == "inaccessible_interface"

        # Corner cell A touches exterior boundary -> accepted
        ev_corner, reason_corner = evaluate_custom_selection(geom_ext, ["A"])
        assert reason_corner is None
        assert ev_corner is not None


class TestStratifiedSampling:
    def test_stratified_fallback_preserves_protected_and_total_weight_report_p29(self) -> None:
        geom = build_grid_geometry(rows=2, cols=5)
        events = enumerate_connected_events(geom)
        protected = {events[0].event_id, events[10].event_id}

        sampled = sample_events_stratified(
            events=events,
            target_sample_size=60,
            seed=12345,
            protected_event_ids=protected,
        )
        sampled_ids = {se.event.event_id for se in sampled}
        assert protected.issubset(sampled_ids)

        # Everyprotected case gets exact weight 1.0
        for se in sampled:
            if se.event.event_id in protected:
                assert se.weight == pytest.approx(1.0)
                assert se.inclusion_probability == pytest.approx(1.0)

        # Every nonempty remainder stratum (size, stock_count) is represented
        all_strata = {(len(e.outgoing_cells), len(e.stock_components)) for e in events if e.event_id not in protected}
        sampled_strata = {
            (len(se.event.outgoing_cells), len(se.event.stock_components))
            for se in sampled
            if se.event.event_id not in protected
        }
        assert sampled_strata == all_strata

        # Sum of Horvitz-Thompson weights equals exact full population size (274)
        total_weight = sum(se.weight for se in sampled)
        assert total_weight == pytest.approx(float(len(events)))


class TestBoundedEnumerationFairness:
    def test_enumerate_connected_events_max_events_samples_symmetrically_across_cells(self) -> None:
        geom = build_grid_geometry(rows=3, cols=5)
        all_cell_ids = {c.cell_id for c in geom.cells}
        events = enumerate_connected_events(geom, max_events=60)
        assert 0 < len(events) <= 60
        assert len({e.outgoing_cells for e in events}) == len(events)

        outgoing_seen = {cid for e in events for cid in e.outgoing_cells}
        stock_seen = {cid for e in events for comp in e.stock_components for cid in comp}
        assert outgoing_seen == all_cell_ids
        assert stock_seen == all_cell_ids

        # First cell must not dominate 100% of events as in uncapped-per-start DFS
        first_cid = geom.cells[0].cell_id
        first_count = sum(1 for e in events if first_cid in e.outgoing_cells)
        assert first_count < len(events) * 0.5

