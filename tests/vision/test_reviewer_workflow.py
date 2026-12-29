"""TDD tests for production reviewer confirmation workflow (Stage 4B Track B)."""

from __future__ import annotations

import hashlib
from typing import Any

import pytest

from backend.vision.errors import ReviewerWorkflowError
from backend.vision.geometry import apply_homography
from backend.vision.pocket_geometry import (
    apply_dihedral_transform_point,
    build_clipped_voronoi_partition,
)
from backend.vision.reviewer_workflow import (
    ReviewerConfirmationBundle,
    compute_foil_corners_digest,
    run_confirmed_offline_audit,
    validate_and_apply_reviewer_confirmation,
)
from shared.schemas.api import ExtractResponse, ReplayStepSpec, ReplayTraceSpec
from shared.schemas.enums import (
    EvidenceLevel,
    FieldType,
    ObservationState,
    PopulationProfile,
    ReviewState,
)
from shared.schemas.geometry import Box2D, CellGeometry, Point2D, Polygon2D, SeamPolyline
from shared.schemas.models import AuditPlan, Instance, SourceRevision


def _rect_poly(x0: float, y0: float, x1: float, y1: float) -> Polygon2D:
    return Polygon2D(
        points=[
            Point2D(x=x0, y=y0),
            Point2D(x=x1, y=y0),
            Point2D(x=x1, y=y1),
            Point2D(x=x0, y=y1),
        ]
    )


def _make_synthetic_extract(
    *,
    width: float = 800.0,
    height: float = 600.0,
    batch_raw: str = "B.No. SYN1234",
    extra_instances: list[Instance] | None = None,
) -> ExtractResponse:
    rev = SourceRevision(
        revision_id="rev-syn-4b-001",
        design_id="design-syn-4b",
        product_id="prod-syn-4b",
        source_permission="synthetic_fixture",
        artifact_digest=hashlib.sha256(b"synthetic-foil-bytes").hexdigest(),
        side="foil_back",
        width=width,
        height=height,
        unit="px",
        scale_evidence="uncalibrated_px",
        evidence_level=EvidenceLevel.PHOTO_AUDIT,
        reviewer="model:gemini-helium",
    )
    # Placed inside foil quad [[100, 80], [700, 80], [700, 520], [100, 520]]
    # (normalized quad coords roughly x in [0.10..0.38], y in [0.10..0.42])
    instances = [
        Instance(
            instance_id="inst-name-1",
            type=FieldType.NAME,
            raw="SynMed 500",
            original_raw="SynMed 500",
            polygon=_rect_poly(160.0, 120.0, 260.0, 150.0),
            raw_box_2d=Box2D(y0=200.0, x0=200.0, y1=250.0, x1=325.0),
            observation_state=ObservationState.VISIBLE,
            review_state=ReviewState.UNREVIEWED,
        ),
        Instance(
            instance_id="inst-str-1",
            type=FieldType.STRENGTH,
            raw="500 mg",
            original_raw="500 mg",
            polygon=_rect_poly(165.0, 165.0, 240.0, 190.0),
            raw_box_2d=Box2D(y0=275.0, x0=206.25, y1=316.67, x1=300.0),
            observation_state=ObservationState.VISIBLE,
            review_state=ReviewState.UNREVIEWED,
        ),
        Instance(
            instance_id="inst-bat-1",
            type=FieldType.BATCH,
            raw=batch_raw,
            original_raw=batch_raw,
            polygon=_rect_poly(170.0, 205.0, 290.0, 230.0),
            raw_box_2d=Box2D(y0=341.67, x0=212.5, y1=383.33, x1=362.5),
            observation_state=ObservationState.VISIBLE,
            review_state=ReviewState.UNREVIEWED,
        ),
        Instance(
            instance_id="inst-exp-1",
            type=FieldType.EXPIRY,
            raw="EXP 12/2028",
            original_raw="EXP 12/2028",
            polygon=_rect_poly(520.0, 410.0, 650.0, 440.0),
            raw_box_2d=Box2D(y0=683.33, x0=650.0, y1=733.33, x1=812.5),
            observation_state=ObservationState.VISIBLE,
            review_state=ReviewState.UNREVIEWED,
        ),
    ]
    if extra_instances:
        instances.extend(extra_instances)
    return ExtractResponse(
        revision=rev,
        instances=instances,
        model_used="gemini-helium",
        manual_review_required=True,
    )


def _make_confirmed_bundle_dict(
    extract: ExtractResponse,
    *,
    strip_id: str = "syn01",
    corners: list[list[float]] | None = None,
    selected_transform: str = "0deg",
    pockets: list[tuple[str, float, float]] | None = None,
) -> dict[str, Any]:
    quad = (
        corners
        if corners is not None
        else [[100.0, 80.0], [700.0, 80.0], [700.0, 520.0], [100.0, 520.0]]
    )
    digest = compute_foil_corners_digest(quad)
    # Asymmetric 3-pocket arrangement so every D4 transform yields a distinct partition
    pocket_pts = (
        pockets
        if pockets is not None
        else [("P01", 0.18, 0.22), ("P02", 0.72, 0.20), ("P03", 0.80, 0.82)]
    )
    outline = _rect_poly(0.0, 0.0, 600.0, 440.0)
    return {
        "schema_version": "stage4b.v1",
        "status": "CONFIRMED_FOR_AUDIT",
        "strip_id": strip_id,
        "human_confirmation_required": True,
        "confirmed": True,
        "reviewer": "qa-engineer",
        "review_notes": "Verified synthetic strip",
        "source_extraction_path": "synthetic://extract.json",
        "cloud_status": "synthetic_fixture",
        "source_revision_id": extract.revision.revision_id,
        "source_revision_digest": extract.revision.revision_digest,
        "source_artifact_digest": extract.revision.artifact_digest,
        "foil_rectification_proposal": {
            "confirmed": True,
            "corners_tl_tr_br_bl_px": quad,
            "applied_foil_corners_digest": digest,
            "unit": "px",
            "scale_calibrated": False,
            "known_physical_size_mm": None,
            "asymmetric_marker_expected": None,
            "asymmetric_marker_observed": None,
        },
        "orientation_correspondence": {
            "confirmed": True,
            "selected_transform": selected_transform,
            "alternatives": [
                "0deg",
                "90deg",
                "180deg",
                "270deg",
                "h_flip",
                "v_flip",
                "h_flip_90deg",
                "v_flip_90deg",
            ],
            "mirror_verified": True,
            "note": "Checked physical orientation",
        },
        "pocket_proposals": {
            "confirmed": True,
            "front_image_path": "synthetic://front.png",
            "front_strip_quad_px": [[0.0, 0.0], [600.0, 0.0], [600.0, 440.0], [0.0, 440.0]],
            "front_rectified_size_px": [600, 440],
            "items": [
                {
                    "pocket_id": pid,
                    "x_front_px": u * 600.0,
                    "y_front_px": v * 440.0,
                    "u_norm": u,
                    "v_norm": v,
                    "rx_norm": 0.08,
                    "ry_norm": 0.08,
                    "angle_deg": 0.0,
                    "confidence": 0.95,
                    "source": "multi_cue_cv",
                    "ambiguous": False,
                    "confirmed": True,
                }
                for pid, u, v in pocket_pts
            ],
        },
        "cell_partition_proposal": {
            "confirmed": True,
            "status": "CONFIRMED",
            "partition_mode": "voronoi_from_front_pockets",
            "geometry_id": f"geom-{strip_id}-px",
            "unit": "px",
            "path_policy": "unrestricted_shared_edge",
            "outline_polygon": outline.model_dump(),
            "cells": [],
            "seam_polylines": [],
            "topology_validation": None,
        },
        "instance_confirmations": [
            {
                "confirmed": True,
                "coordinate_frame": "foil_image",
                "instance_id": inst.instance_id,
                "type": inst.type.value,
                "original_raw": inst.original_raw,
                "raw": inst.raw,
                "approved_value_ref": inst.raw,
                "semantic_group": None,
                "observation_state": inst.observation_state.value,
                "review_state": ReviewState.CONFIRMED.value,
                "polygon": inst.polygon.model_dump(),
                "issue": inst.issue,
            }
            for inst in extract.instances
        ],
        "replay_trace_proposal": {
            "trace_id": f"trace-{strip_id}",
            "outgoing_cells_step1": ["C01"],
        },
    }


def _cell_signature(handoff_geom) -> list[tuple[tuple[float, float], ...]]:
    return [
        tuple((round(p.x, 3), round(p.y, 3)) for p in c.polygon.points) for c in handoff_geom.cells
    ]


# ---------------------------------------------------------------------------
# (a) D4 orientation changes geometry, seams, and fragmentation outcomes
# ---------------------------------------------------------------------------
def test_d4_transforms_change_geometry_and_fragmentation_outcomes() -> None:
    # Place all 4 required fields together in the top-left corner of the foil quad
    # (u in [0.10..0.34], v in [0.12..0.32]).
    rev = _make_synthetic_extract().revision
    tight_instances = [
        Instance(
            instance_id="inst-name-1",
            type=FieldType.NAME,
            raw="SynMed 500",
            original_raw="SynMed 500",
            polygon=_rect_poly(160.0, 130.0, 300.0, 155.0),
            raw_box_2d=Box2D(y0=216.67, x0=200.0, y1=258.33, x1=375.0),
            observation_state=ObservationState.VISIBLE,
            review_state=ReviewState.UNREVIEWED,
        ),
        Instance(
            instance_id="inst-str-1",
            type=FieldType.STRENGTH,
            raw="500 mg",
            original_raw="500 mg",
            polygon=_rect_poly(160.0, 160.0, 260.0, 180.0),
            raw_box_2d=Box2D(y0=266.67, x0=200.0, y1=300.0, x1=325.0),
            observation_state=ObservationState.VISIBLE,
            review_state=ReviewState.UNREVIEWED,
        ),
        Instance(
            instance_id="inst-bat-1",
            type=FieldType.BATCH,
            raw="B.No. SYN1234",
            original_raw="B.No. SYN1234",
            polygon=_rect_poly(160.0, 185.0, 290.0, 205.0),
            raw_box_2d=Box2D(y0=308.33, x0=200.0, y1=341.67, x1=362.5),
            observation_state=ObservationState.VISIBLE,
            review_state=ReviewState.UNREVIEWED,
        ),
        Instance(
            instance_id="inst-exp-1",
            type=FieldType.EXPIRY,
            raw="EXP 12/2028",
            original_raw="EXP 12/2028",
            polygon=_rect_poly(160.0, 210.0, 290.0, 230.0),
            raw_box_2d=Box2D(y0=350.0, x0=200.0, y1=383.33, x1=362.5),
            observation_state=ObservationState.VISIBLE,
            review_state=ReviewState.UNREVIEWED,
        ),
    ]
    ext = ExtractResponse(
        revision=rev,
        instances=tight_instances,
        model_used="gemini-helium",
        manual_review_required=True,
    )
    signatures: dict[str, list[tuple[tuple[float, float], ...]]] = {}
    audit_outcomes: dict[str, tuple[int, int]] = {}

    # Under 0deg, P01 & P02 sit side-by-side at u=0.14 & u=0.30, so their vertical Voronoi
    # seam cuts right through u=0.22 (severing every text box!).
    # Under 180deg, P03 flips to (0.18, 0.22) forming one large unsevered cell covering all 4 fields.
    pockets = [
        ("P01", 0.14, 0.24),
        ("P02", 0.30, 0.24),
        ("P03", 0.82, 0.78),
    ]
    for tf in ("0deg", "h_flip", "180deg", "h_flip_90deg"):
        data = _make_confirmed_bundle_dict(ext, selected_transform=tf, pockets=pockets)
        bundle = ReviewerConfirmationBundle.model_validate(data)
        handoff = validate_and_apply_reviewer_confirmation(bundle, ext, expected_strip_id="syn01")
        signatures[tf] = _cell_signature(handoff.geometry)
        res = run_confirmed_offline_audit(handoff)
        pop = res.audit_response.bundle.population_summary[PopulationProfile.ALL_CONNECTED]
        audit_outcomes[tf] = (pop.outgoing_successes, pop.joint_successes)
        assert res.audit_response.bundle.evidence_level == EvidenceLevel.PHOTO_AUDIT

    # All 4 D4 transforms must yield distinct cell polygons AND distinct fragmentation outcomes
    assert len({tuple(sig) for sig in signatures.values()}) == 4
    assert audit_outcomes["0deg"][0] < audit_outcomes["180deg"][0]
    assert len(set(audit_outcomes.values())) >= 2


# ---------------------------------------------------------------------------
# (b) Editing foil corners updates H_foil, rectified dims, and mapped polygons
# ---------------------------------------------------------------------------
def test_editing_foil_corners_updates_homography_and_mapped_polygons() -> None:
    ext = _make_synthetic_extract()
    base_data = _make_confirmed_bundle_dict(
        ext, corners=[[100.0, 80.0], [700.0, 80.0], [700.0, 520.0], [100.0, 520.0]]
    )
    shifted_data = _make_confirmed_bundle_dict(
        ext, corners=[[120.0, 60.0], [740.0, 90.0], [720.0, 540.0], [100.0, 510.0]]
    )

    h1 = validate_and_apply_reviewer_confirmation(
        ReviewerConfirmationBundle.model_validate(base_data), ext
    )
    h2 = validate_and_apply_reviewer_confirmation(
        ReviewerConfirmationBundle.model_validate(shifted_data), ext
    )

    assert h1.foil_corners_digest != h2.foil_corners_digest
    assert (h1.child_revision.width, h1.child_revision.height) != (
        h2.child_revision.width,
        h2.child_revision.height,
    )
    assert h1.child_revision.forward_transform.matrix != h2.child_revision.forward_transform.matrix
    # Mapped polygons must match H_foil applied exactly once
    src_pt = (ext.instances[0].polygon.points[0].x, ext.instances[0].polygon.points[0].y)
    exp_x, exp_y = apply_homography(h2.child_revision.forward_transform, src_pt)
    got_pt = h2.instances[0].polygon.points[0]
    assert got_pt.x == pytest.approx(exp_x, abs=1e-4)
    assert got_pt.y == pytest.approx(exp_y, abs=1e-4)
    assert h2.instances[0].raw_box_2d is None


# ---------------------------------------------------------------------------
# (c) Zero double-transform for coordinate_frame == "foil_rectified"
# ---------------------------------------------------------------------------
def test_foil_rectified_instances_not_double_transformed_and_stale_digest_rejected() -> None:
    ext = _make_synthetic_extract()
    quad = [[100.0, 80.0], [700.0, 80.0], [700.0, 520.0], [100.0, 520.0]]
    digest = compute_foil_corners_digest(quad)
    data = _make_confirmed_bundle_dict(ext, corners=quad)

    # First instance already in foil_rectified coordinates (shifted by -100, -80)
    rect_poly = _rect_poly(60.0, 40.0, 160.0, 70.0)
    data["instance_confirmations"][0]["coordinate_frame"] = "foil_rectified"
    data["instance_confirmations"][0]["applied_foil_corners_digest"] = digest
    data["instance_confirmations"][0]["polygon"] = rect_poly.model_dump()

    handoff = validate_and_apply_reviewer_confirmation(
        ReviewerConfirmationBundle.model_validate(data), ext
    )
    inst0 = next(i for i in handoff.instances if i.instance_id == "inst-name-1")
    # Must NOT subtract (100, 80) a second time!
    assert inst0.polygon.points[0].x == pytest.approx(60.0, abs=1e-4)
    assert inst0.polygon.points[0].y == pytest.approx(40.0, abs=1e-4)

    # Missing or stale digest on foil_rectified instance must be rejected
    stale_data = _make_confirmed_bundle_dict(ext, corners=quad)
    stale_data["instance_confirmations"][0]["coordinate_frame"] = "foil_rectified"
    stale_data["instance_confirmations"][0]["applied_foil_corners_digest"] = "deadbeef" * 8
    stale_data["instance_confirmations"][0]["polygon"] = rect_poly.model_dump()
    with pytest.raises(ReviewerWorkflowError, match="digest"):
        validate_and_apply_reviewer_confirmation(
            ReviewerConfirmationBundle.model_validate(stale_data), ext
        )

    missing_digest_data = _make_confirmed_bundle_dict(ext, corners=quad)
    missing_digest_data["instance_confirmations"][0]["coordinate_frame"] = "foil_rectified"
    missing_digest_data["instance_confirmations"][0]["applied_foil_corners_digest"] = None
    missing_digest_data["instance_confirmations"][0]["polygon"] = rect_poly.model_dump()
    with pytest.raises(ReviewerWorkflowError, match="digest"):
        validate_and_apply_reviewer_confirmation(
            ReviewerConfirmationBundle.model_validate(missing_digest_data), ext
        )


# ---------------------------------------------------------------------------
# (d) Stale digests, revision mismatches, wrong strip_id, bad transform
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (
            lambda d: d["foil_rectification_proposal"].update(
                {"applied_foil_corners_digest": "0" * 64}
            ),
            "digest",
        ),
        (lambda d: d.update({"source_revision_id": "rev-other"}), "source_revision_id"),
        (lambda d: d.update({"source_revision_digest": "a" * 64}), "source_revision_digest"),
        (lambda d: d.update({"source_artifact_digest": "b" * 64}), "source_artifact_digest"),
        (lambda d: d.update({"strip_id": "wrong-strip"}), "strip_id"),
        (
            lambda d: d["orientation_correspondence"].update({"selected_transform": "flip_45"}),
            "transform",
        ),
        (
            lambda d: d["orientation_correspondence"].update({"selected_transform": None}),
            "selected_transform",
        ),
    ],
)
def test_mismatched_digests_revisions_strip_and_transform_rejected(mutator, match: str) -> None:
    ext = _make_synthetic_extract()
    data = _make_confirmed_bundle_dict(ext)
    mutator(data)
    with pytest.raises((ReviewerWorkflowError, ValueError), match=match):
        bundle = ReviewerConfirmationBundle.model_validate(data)
        validate_and_apply_reviewer_confirmation(bundle, ext, expected_strip_id="syn01")


def test_foil_image_bytes_sha256_mismatch_rejected() -> None:
    ext = _make_synthetic_extract()
    bundle = ReviewerConfirmationBundle.model_validate(_make_confirmed_bundle_dict(ext))
    with pytest.raises(ReviewerWorkflowError, match="artifact_digest"):
        validate_and_apply_reviewer_confirmation(
            bundle, ext, foil_image_bytes=b"tampered-image-bytes"
        )
    # Matching bytes succeed
    handoff = validate_and_apply_reviewer_confirmation(
        bundle, ext, foil_image_bytes=b"synthetic-foil-bytes"
    )
    assert handoff.strip_id == "syn01"


# ---------------------------------------------------------------------------
# (e) Missing confirmations, IDs, states, calibration dishonesty
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda d: d.update({"confirmed": False}), "confirmed"),
        (lambda d: d.update({"reviewer": "   "}), "reviewer"),
        (lambda d: d["foil_rectification_proposal"].update({"confirmed": False}), "foil"),
        (lambda d: d["orientation_correspondence"].update({"confirmed": False}), "orientation"),
        (lambda d: d["pocket_proposals"].update({"confirmed": False}), "pocket"),
        (lambda d: d["pocket_proposals"]["items"][0].update({"confirmed": False}), "P01"),
        (lambda d: d["cell_partition_proposal"].update({"confirmed": False}), "cell_partition"),
        (lambda d: d["instance_confirmations"][0].update({"confirmed": False}), "inst-name-1"),
        (
            lambda d: d["instance_confirmations"].append(d["instance_confirmations"][0].copy()),
            "Duplicate",
        ),
        (
            lambda d: d["instance_confirmations"][0].update({"instance_id": "inst-unknown"}),
            "Unknown|mismatch|omitted",
        ),
        (lambda d: d["instance_confirmations"].pop(), "Omitted|omitted|mismatch"),
        (
            lambda d: d["instance_confirmations"][0].update(
                {"review_state": ReviewState.UNREVIEWED.value}
            ),
            "unreviewed",
        ),
        (
            lambda d: d["instance_confirmations"][0].update(
                {"review_state": ReviewState.BLOCKED_CONFLICT.value}
            ),
            "blocked_conflict",
        ),
        (
            lambda d: d["instance_confirmations"][2].update(
                {"observation_state": "unreadable", "raw": "SHOULD_BE_NULL"}
            ),
            "unreadable",
        ),
        (
            lambda d: d["instance_confirmations"][2].update(
                {"observation_state": "absent", "raw": "GHOST"}
            ),
            "absent",
        ),
        (
            lambda d: d["instance_confirmations"][2].update(
                {"observation_state": "visible", "raw": None}
            ),
            "visible",
        ),
        (
            lambda d: d["instance_confirmations"][2].update(
                {"observation_state": "partial", "raw": "   "}
            ),
            "partial",
        ),
        (
            lambda d: d["foil_rectification_proposal"].update({"scale_calibrated": True}),
            "calibration",
        ),
        (
            lambda d: d["foil_rectification_proposal"].update({"unit": "mm"}),
            "calibration",
        ),
    ],
)
def test_confirmation_integrity_and_calibration_honesty_enforced(mutator, match: str) -> None:
    ext = _make_synthetic_extract()
    data = _make_confirmed_bundle_dict(ext)
    mutator(data)
    with pytest.raises(ReviewerWorkflowError, match=match):
        bundle = ReviewerConfirmationBundle.model_validate(data)
        validate_and_apply_reviewer_confirmation(bundle, ext)


# ---------------------------------------------------------------------------
# (f) Invalid / overlapping / gapped / uncovered custom partitions rejected
# ---------------------------------------------------------------------------
def test_custom_partition_stale_digest_and_bad_topology_rejected() -> None:
    ext = _make_synthetic_extract()
    quad = [[100.0, 80.0], [700.0, 80.0], [700.0, 520.0], [100.0, 520.0]]
    digest = compute_foil_corners_digest(quad)
    outline = _rect_poly(0.0, 0.0, 600.0, 440.0)

    # Overlapping cells
    bad_overlap = _make_confirmed_bundle_dict(ext, corners=quad)
    bad_overlap["cell_partition_proposal"].update(
        {
            "partition_mode": "custom_foil_rectified",
            "applied_transform": "0deg",
            "applied_foil_corners_digest": digest,
            "outline_polygon": outline.model_dump(),
            "cells": [
                CellGeometry(cell_id="C01", polygon=_rect_poly(0, 0, 350, 440)).model_dump(),
                CellGeometry(cell_id="C02", polygon=_rect_poly(250, 0, 600, 440)).model_dump(),
            ],
            "seam_polylines": [],
        }
    )
    with pytest.raises(ReviewerWorkflowError, match="overlap"):
        validate_and_apply_reviewer_confirmation(
            ReviewerConfirmationBundle.model_validate(bad_overlap), ext
        )

    # Gapped cells (leaves huge empty strip in the middle + uncovered pocket)
    bad_gap = _make_confirmed_bundle_dict(
        ext,
        corners=quad,
        pockets=[("P01", 0.15, 0.50), ("P02", 0.50, 0.50), ("P03", 0.85, 0.50)],
    )
    bad_gap["cell_partition_proposal"].update(
        {
            "partition_mode": "custom_foil_rectified",
            "applied_transform": "0deg",
            "applied_foil_corners_digest": digest,
            "outline_polygon": outline.model_dump(),
            "cells": [
                CellGeometry(cell_id="C01", polygon=_rect_poly(0, 0, 180, 440)).model_dump(),
                CellGeometry(cell_id="C02", polygon=_rect_poly(420, 0, 600, 440)).model_dump(),
            ],
            "seam_polylines": [],
        }
    )
    with pytest.raises(ReviewerWorkflowError, match="gap|uncovered"):
        validate_and_apply_reviewer_confirmation(
            ReviewerConfirmationBundle.model_validate(bad_gap), ext
        )

    # Stale custom transform rejected
    stale_tf = _make_confirmed_bundle_dict(ext, corners=quad, selected_transform="180deg")
    t_centers = [
        (
            apply_dihedral_transform_point(p["u_norm"], p["v_norm"], "180deg")[0] * 600.0,
            apply_dihedral_transform_point(p["u_norm"], p["v_norm"], "180deg")[1] * 440.0,
        )
        for p in stale_tf["pocket_proposals"]["items"]
    ]
    cells, seams = build_clipped_voronoi_partition(t_centers, outline)
    stale_tf["cell_partition_proposal"].update(
        {
            "partition_mode": "custom_foil_rectified",
            "applied_transform": "0deg",  # mismatched!
            "applied_foil_corners_digest": digest,
            "outline_polygon": outline.model_dump(),
            "cells": [c.model_dump() for c in cells],
            "seam_polylines": [s.model_dump() for s in seams],
        }
    )
    with pytest.raises(ReviewerWorkflowError, match="applied_transform"):
        validate_and_apply_reviewer_confirmation(
            ReviewerConfirmationBundle.model_validate(stale_tf), ext
        )

    # Valid custom_foil_rectified passes cleanly with zero double-transform
    valid_custom = _make_confirmed_bundle_dict(ext, corners=quad, selected_transform="180deg")
    valid_custom["cell_partition_proposal"].update(
        {
            "partition_mode": "custom_foil_rectified",
            "applied_transform": "180deg",
            "applied_foil_corners_digest": digest,
            "outline_polygon": outline.model_dump(),
            "cells": [c.model_dump() for c in cells],
            "seam_polylines": [s.model_dump() for s in seams],
        }
    )
    handoff = validate_and_apply_reviewer_confirmation(
        ReviewerConfirmationBundle.model_validate(valid_custom), ext
    )
    assert len(handoff.geometry.cells) == 3

    # Disconnected seam rejected
    bad_seam = _make_confirmed_bundle_dict(ext, corners=quad)
    bad_seam["cell_partition_proposal"].update(
        {
            "partition_mode": "custom_foil_rectified",
            "applied_transform": "0deg",
            "applied_foil_corners_digest": digest,
            "outline_polygon": outline.model_dump(),
            "cells": [
                CellGeometry(cell_id="C01", polygon=_rect_poly(0, 0, 200, 440)).model_dump(),
                CellGeometry(cell_id="C02", polygon=_rect_poly(200, 0, 400, 440)).model_dump(),
                CellGeometry(cell_id="C03", polygon=_rect_poly(400, 0, 600, 440)).model_dump(),
            ],
            "seam_polylines": [
                SeamPolyline(
                    seam_id="bad-seam",
                    cell_a="C01",
                    cell_b="C03",
                    points=[Point2D(x=200.0, y=0.0), Point2D(x=200.0, y=440.0)],
                ).model_dump()
            ],
        }
    )
    with pytest.raises(ReviewerWorkflowError, match="boundary"):
        validate_and_apply_reviewer_confirmation(
            ReviewerConfirmationBundle.model_validate(bad_seam), ext
        )


# ---------------------------------------------------------------------------
# (g) Validation blockers (e.g. conflicting BATCH values) strictly block audit/replay
# ---------------------------------------------------------------------------
def test_conflicting_batch_values_strictly_block_confirmation_and_audit() -> None:
    extra_batch = Instance(
        instance_id="inst-bat-2",
        type=FieldType.BATCH,
        raw="B.No. DIFF9999",
        original_raw="B.No. DIFF9999",
        polygon=_rect_poly(350.0, 205.0, 480.0, 230.0),
        raw_box_2d=Box2D(y0=341.67, x0=437.5, y1=383.33, x1=600.0),
        observation_state=ObservationState.VISIBLE,
        review_state=ReviewState.UNREVIEWED,
    )
    ext = _make_synthetic_extract(batch_raw="B.No. SYN1234", extra_instances=[extra_batch])
    data = _make_confirmed_bundle_dict(ext)
    with pytest.raises(ReviewerWorkflowError, match="contradictory|BATCH|conflict"):
        validate_and_apply_reviewer_confirmation(
            ReviewerConfirmationBundle.model_validate(data), ext
        )


# ---------------------------------------------------------------------------
# (h) Isolated synthetic E2E audit + replay stays PHOTO_AUDIT with child lineage
# ---------------------------------------------------------------------------
def test_end_to_end_confirmed_audit_and_replay_photo_audit() -> None:
    ext = _make_synthetic_extract()
    data = _make_confirmed_bundle_dict(ext, strip_id="syn-e2e")
    # Reviewer edits raw text on NAME while original_raw stays preserved!
    data["instance_confirmations"][0]["raw"] = "SynMed® 500"
    data["instance_confirmations"][0]["review_state"] = ReviewState.EDITED.value

    handoff = validate_and_apply_reviewer_confirmation(
        ReviewerConfirmationBundle.model_validate(data),
        ext,
        expected_strip_id="syn-e2e",
    )

    assert handoff.child_revision.parent_revision_id == ext.revision.revision_id
    assert handoff.child_revision.revision_digest != ext.revision.revision_digest
    assert handoff.child_revision.evidence_level == EvidenceLevel.PHOTO_AUDIT
    assert handoff.child_revision.unit == "px"
    assert handoff.vision_validation.valid is True
    assert handoff.engine_validation.valid is True
    assert handoff.engine_validation.allowed_evidence_level == EvidenceLevel.PHOTO_AUDIT
    inst0 = next(i for i in handoff.instances if i.instance_id == "inst-name-1")
    assert inst0.original_raw == "SynMed 500"
    assert inst0.raw == "SynMed® 500"

    all_ids = [c.cell_id for c in handoff.geometry.cells]
    trace = ReplayTraceSpec(
        trace_id="trace-e2e",
        steps=[ReplayStepSpec(parent_component_cells=all_ids, outgoing_cells=[all_ids[0]])],
    )
    res = run_confirmed_offline_audit(handoff, replay_trace=trace)
    assert res.audit_response.bundle.evidence_level == EvidenceLevel.PHOTO_AUDIT
    assert (
        res.audit_response.bundle.population_summary[PopulationProfile.ALL_CONNECTED].total_events
        == 6
    )
    assert res.replay_response is not None
    assert len(res.replay_response.results) == 1
    assert res.replay_response.results[0].total_issues == 1

    # Non-zero physical tolerances rejected at PHOTO_AUDIT
    bad_plan = AuditPlan(
        plan_id="bad-tol",
        joint_scenarios=[
            {
                "scenario_id": "bad",
                "seam_loss_band": 1.5,
                "is_nominal": True,
            }
        ],
    )
    with pytest.raises(ReviewerWorkflowError, match="PHOTO_AUDIT"):
        run_confirmed_offline_audit(handoff, plan=bad_plan)


def test_verified_calibration_does_not_upgrade_photo_audit_and_bad_landmark_rejected() -> None:
    ext = _make_synthetic_extract()
    data = _make_confirmed_bundle_dict(ext)
    # Corner (100, 80) maps to (0, 0), corner (700, 520) maps to (600, 440)
    data["foil_rectification_proposal"].update(
        {
            "scale_calibrated": True,
            "unit": "mm",
            "known_physical_size_mm": [60.0, 44.0],
            "asymmetric_marker_expected": "NOTCH_TL",
            "asymmetric_marker_observed": "NOTCH_TL",
            "check_landmarks": [
                [[100.0, 80.0], [0.0, 0.0]],
                [[700.0, 520.0], [600.0, 440.0]],
            ],
            "max_residual_px": 2.0,
        }
    )
    handoff = validate_and_apply_reviewer_confirmation(
        ReviewerConfirmationBundle.model_validate(data), ext
    )
    # Still MUST NOT silently promote beyond PHOTO_AUDIT
    assert handoff.child_revision.evidence_level == EvidenceLevel.PHOTO_AUDIT
    assert handoff.child_revision.unit == "px"

    # Bad landmark residual must be rejected
    bad_data = _make_confirmed_bundle_dict(ext)
    bad_data["foil_rectification_proposal"].update(
        {
            "scale_calibrated": True,
            "unit": "mm",
            "known_physical_size_mm": [60.0, 44.0],
            "asymmetric_marker_expected": "NOTCH_TL",
            "asymmetric_marker_observed": "NOTCH_TL",
            "check_landmarks": [[[100.0, 80.0], [25.0, 25.0]]],
            "max_residual_px": 2.0,
        }
    )
    with pytest.raises(ReviewerWorkflowError, match="residual"):
        validate_and_apply_reviewer_confirmation(
            ReviewerConfirmationBundle.model_validate(bad_data), ext
        )


def test_run_confirmed_offline_audit_rechecks_validation_gates() -> None:
    ext = _make_synthetic_extract()
    handoff = validate_and_apply_reviewer_confirmation(
        ReviewerConfirmationBundle.model_validate(_make_confirmed_bundle_dict(ext)), ext
    )
    bad_eng = handoff.engine_validation.model_copy(
        update={"valid": False, "blockers": ["injected blocker"]}
    )
    blocked_handoff = handoff.model_copy(update={"engine_validation": bad_eng})
    with pytest.raises(ReviewerWorkflowError, match="injected blocker"):
        run_confirmed_offline_audit(blocked_handoff)

    no_replay_eng = handoff.engine_validation.model_copy(
        update={"permitted_operations": ["audit", "validate"]}
    )
    no_replay_handoff = handoff.model_copy(update={"engine_validation": no_replay_eng})
    all_ids = [c.cell_id for c in handoff.geometry.cells]
    trace = ReplayTraceSpec(
        trace_id="t1",
        steps=[ReplayStepSpec(parent_component_cells=all_ids, outgoing_cells=[all_ids[0]])],
    )
    with pytest.raises(ReviewerWorkflowError, match="replay"):
        run_confirmed_offline_audit(no_replay_handoff, replay_trace=trace)


# ---------------------------------------------------------------------------
# Stage 4B fix pass regressions (#142)
# ---------------------------------------------------------------------------
def test_disconnected_seam_graph_custom_partition_rejected() -> None:
    ext = _make_synthetic_extract()
    quad = [[100.0, 80.0], [700.0, 80.0], [700.0, 520.0], [100.0, 520.0]]
    digest = compute_foil_corners_digest(quad)
    outline = _rect_poly(0.0, 0.0, 600.0, 440.0)
    data = _make_confirmed_bundle_dict(
        ext,
        corners=quad,
        pockets=[("P01", 0.15, 0.50), ("P02", 0.50, 0.50), ("P03", 0.85, 0.50)],
    )
    data["cell_partition_proposal"].update(
        {
            "partition_mode": "custom_foil_rectified",
            "applied_transform": "0deg",
            "applied_foil_corners_digest": digest,
            "outline_polygon": outline.model_dump(),
            "cells": [
                CellGeometry(cell_id="C01", polygon=_rect_poly(0, 0, 200, 440)).model_dump(),
                CellGeometry(cell_id="C02", polygon=_rect_poly(200, 0, 400, 440)).model_dump(),
                CellGeometry(cell_id="C03", polygon=_rect_poly(400, 0, 600, 440)).model_dump(),
            ],
            # Omitting shared boundary seam between C02 and C03 leaves C03 disconnected!
            "seam_polylines": [
                SeamPolyline(
                    seam_id="s12",
                    cell_a="C01",
                    cell_b="C02",
                    points=[Point2D(x=200.0, y=0.0), Point2D(x=200.0, y=440.0)],
                ).model_dump()
            ],
        }
    )
    with pytest.raises(ReviewerWorkflowError, match="seam|connected|boundary"):
        validate_and_apply_reviewer_confirmation(
            ReviewerConfirmationBundle.model_validate(data), ext
        )


def test_zero_seam_multicell_custom_partition_rejected() -> None:
    ext = _make_synthetic_extract()
    quad = [[100.0, 80.0], [700.0, 80.0], [700.0, 520.0], [100.0, 520.0]]
    digest = compute_foil_corners_digest(quad)
    outline = _rect_poly(0.0, 0.0, 600.0, 440.0)
    data = _make_confirmed_bundle_dict(
        ext,
        corners=quad,
        pockets=[("P01", 0.25, 0.50), ("P02", 0.75, 0.50)],
    )
    data["cell_partition_proposal"].update(
        {
            "partition_mode": "custom_foil_rectified",
            "applied_transform": "0deg",
            "applied_foil_corners_digest": digest,
            "outline_polygon": outline.model_dump(),
            "cells": [
                CellGeometry(cell_id="C01", polygon=_rect_poly(0, 0, 300, 440)).model_dump(),
                CellGeometry(cell_id="C02", polygon=_rect_poly(300, 0, 600, 440)).model_dump(),
            ],
            "seam_polylines": [],
        }
    )
    with pytest.raises(ReviewerWorkflowError, match="seam|connected|boundary"):
        validate_and_apply_reviewer_confirmation(
            ReviewerConfirmationBundle.model_validate(data), ext
        )


def test_mutated_instance_type_rejected() -> None:
    ext = _make_synthetic_extract()
    data = _make_confirmed_bundle_dict(ext)
    data["instance_confirmations"][0]["type"] = FieldType.BATCH.value
    with pytest.raises(ReviewerWorkflowError, match="type mismatch"):
        validate_and_apply_reviewer_confirmation(
            ReviewerConfirmationBundle.model_validate(data), ext
        )


def test_non_px_cell_partition_unit_rejected() -> None:
    ext = _make_synthetic_extract()
    data = _make_confirmed_bundle_dict(ext)
    data["cell_partition_proposal"]["unit"] = "mm"
    with pytest.raises(ReviewerWorkflowError, match="unit must be 'px'"):
        validate_and_apply_reviewer_confirmation(
            ReviewerConfirmationBundle.model_validate(data), ext
        )


# ---------------------------------------------------------------------------
# Stage 5 Track B integrations (incomplete fragments + cavity-aware cuts)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("stub", ["-500", "-650", "Brand-"])
def test_incomplete_fragment_cannot_be_confirmed_as_visible_identity(stub: str) -> None:
    ext = _make_synthetic_extract()
    data = _make_confirmed_bundle_dict(ext)
    data["instance_confirmations"][0]["raw"] = stub
    data["instance_confirmations"][0]["observation_state"] = ObservationState.VISIBLE.value
    data["instance_confirmations"][0]["review_state"] = ReviewState.CONFIRMED.value
    with pytest.raises(ReviewerWorkflowError, match="incomplete fragment"):
        validate_and_apply_reviewer_confirmation(
            ReviewerConfirmationBundle.model_validate(data), ext
        )

    # Explicitly marking it partial or rejected is allowed
    data_partial = _make_confirmed_bundle_dict(ext)
    data_partial["instance_confirmations"][0]["raw"] = stub
    data_partial["instance_confirmations"][0]["observation_state"] = ObservationState.PARTIAL.value
    data_partial["instance_confirmations"][0]["review_state"] = ReviewState.EDITED.value
    handoff = validate_and_apply_reviewer_confirmation(
        ReviewerConfirmationBundle.model_validate(data_partial), ext
    )
    assert any(i.observation_state == ObservationState.PARTIAL for i in handoff.instances)


def test_cavity_polygon_registration_and_seam_cut_violation_rejected() -> None:
    ext = _make_synthetic_extract()
    quad = [[100.0, 80.0], [700.0, 80.0], [700.0, 520.0], [100.0, 520.0]]
    digest = compute_foil_corners_digest(quad)
    outline = _rect_poly(0.0, 0.0, 600.0, 440.0)

    def _norm_box(u0: float, v0: float, u1: float, v1: float) -> list[list[float]]:
        return [[u0, v0], [u1, v0], [u1, v1], [u0, v1]]

    # 1. Valid non-overlapping cavities cleanly inside cells pass!
    ok_data = _make_confirmed_bundle_dict(
        ext,
        corners=quad,
        pockets=[("P01", 0.25, 0.50), ("P02", 0.75, 0.50)],
    )
    ok_data["pocket_proposals"]["items"][0]["contour_points_norm"] = _norm_box(
        0.15, 0.35, 0.35, 0.65
    )
    ok_data["pocket_proposals"]["items"][1]["contour_points_norm"] = _norm_box(
        0.65, 0.35, 0.85, 0.65
    )
    handoff = validate_and_apply_reviewer_confirmation(
        ReviewerConfirmationBundle.model_validate(ok_data), ext
    )
    assert len(handoff.geometry.cells) == 2

    # 2. Seam cutting straight through P01's cavity interior MUST be rejected!
    cut_data = _make_confirmed_bundle_dict(
        ext,
        corners=quad,
        pockets=[("P01", 0.25, 0.50), ("P02", 0.75, 0.50)],
    )
    # Enlarge P01 cavity across u=0.50 where the vertical seam sits
    cut_data["pocket_proposals"]["items"][0]["contour_points_norm"] = _norm_box(
        0.18, 0.30, 0.58, 0.70
    )
    cut_data["pocket_proposals"]["items"][1]["contour_points_norm"] = _norm_box(
        0.68, 0.35, 0.85, 0.65
    )
    cut_data["cell_partition_proposal"].update(
        {
            "partition_mode": "custom_foil_rectified",
            "applied_transform": "0deg",
            "applied_foil_corners_digest": digest,
            "outline_polygon": outline.model_dump(),
            "cells": [
                CellGeometry(cell_id="C01", polygon=_rect_poly(0, 0, 300, 440)).model_dump(),
                CellGeometry(cell_id="C02", polygon=_rect_poly(300, 0, 600, 440)).model_dump(),
            ],
            "seam_polylines": [
                SeamPolyline(
                    seam_id="seam-C01-C02",
                    cell_a="C01",
                    cell_b="C02",
                    points=[Point2D(x=300.0, y=0.0), Point2D(x=300.0, y=440.0)],
                ).model_dump()
            ],
        }
    )
    with pytest.raises(ReviewerWorkflowError, match="cavity|cut|intersects"):
        validate_and_apply_reviewer_confirmation(
            ReviewerConfirmationBundle.model_validate(cut_data), ext
        )

    # 3. Overlapping cavity polygons MUST be rejected during registration!
    ov_data = _make_confirmed_bundle_dict(
        ext,
        corners=quad,
        pockets=[("P01", 0.35, 0.50), ("P02", 0.60, 0.50)],
    )
    ov_data["pocket_proposals"]["items"][0]["contour_points_norm"] = _norm_box(
        0.20, 0.30, 0.55, 0.70
    )
    ov_data["pocket_proposals"]["items"][1]["contour_points_norm"] = _norm_box(
        0.45, 0.30, 0.80, 0.70
    )
    with pytest.raises(ReviewerWorkflowError, match="registration|overlap"):
        validate_and_apply_reviewer_confirmation(
            ReviewerConfirmationBundle.model_validate(ov_data), ext
        )
