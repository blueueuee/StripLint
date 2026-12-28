"""Public integration facade for StripLint's AI vision & rectification pipeline.

Provides ``VisionService``, async ``extract``, and ``render_detection_overlay``
for ``backend/api/`` without coupling to FastAPI routes or mutating frozen
``shared/schemas/`` contracts.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import math
import sys
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from backend.vision.client import GeminiVisionClient, LiveGeminiVisionClient
from backend.vision.config import VisionConfig
from backend.vision.errors import InvalidImageError, RectificationError
from backend.vision.geometry import (
    apply_homography,
    compose_transforms,
    invert_transform,
    rectify_four_point,
)
from backend.vision.ingestion import decode_base64_image, ingest_image_bytes
from backend.vision.router import ExtractionRouter
from backend.vision.types import ImageMimeType, ViewTransformSpec
from shared.schemas.api import ExtractRequest, ExtractResponse
from shared.schemas.enums import EvidenceLevel, FieldType
from shared.schemas.geometry import Point2D, Polygon2D, Transform2D
from shared.schemas.models import Instance, SourceRevision

_FIELD_OVERLAY_COLORS: dict[FieldType, tuple[int, int, int]] = {
    FieldType.NAME: (29, 78, 216),  # blue
    FieldType.STRENGTH: (4, 120, 87),  # emerald
    FieldType.BATCH: (180, 83, 9),  # amber
    FieldType.EXPIRY: (185, 28, 28),  # crimson
}
_MAX_LABEL_CHARS = 24


def _dedupe(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def _safe_overlay_label(inst: Instance) -> str:
    if inst.raw:
        snippet = " ".join(inst.raw.split())
        if len(snippet) > _MAX_LABEL_CHARS:
            snippet = snippet[: _MAX_LABEL_CHARS - 3].rstrip() + "..."
        return f"{inst.type.value}: {snippet}"
    return f"{inst.type.value}: [{inst.observation_state.value}]"


def render_detection_overlay(
    image_bytes: bytes,
    instances: Sequence[Instance],
    *,
    mime_type: ImageMimeType = "image/png",
) -> bytes:
    """Render color-coded outlines of ACTUAL detected ``Instance.polygon`` boxes.

    Preserves exact image dimensions, strips ancillary metadata, and never
    draws ground-truth annotations.
    """
    if not isinstance(image_bytes, (bytes, bytearray)) or not image_bytes:
        raise InvalidImageError("Overlay input image bytes must be non-empty", http_status_hint=400)

    try:
        with Image.open(io.BytesIO(bytes(image_bytes))) as src:
            src.load()
            oriented = ImageOps.exif_transpose(src)
            rgb = oriented.convert("RGB")
            canvas = Image.frombytes("RGB", rgb.size, rgb.tobytes())
    except (UnidentifiedImageError, OSError, ValueError, EOFError) as exc:
        raise InvalidImageError(
            "Unable to decode image bytes for detection overlay",
            http_status_hint=400,
        ) from exc

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=14)
    img_w, img_h = canvas.size

    for inst in instances:
        pts = [(float(p.x), float(p.y)) for p in inst.polygon.points]
        if len(pts) < 3:
            continue

        color = _FIELD_OVERLAY_COLORS.get(inst.type, (30, 41, 59))
        closed = [*pts, pts[0]]
        draw.line(closed, fill=color, width=3)

        label = _safe_overlay_label(inst)
        min_x = max(0.0, min(x for x, _ in pts))
        min_y = max(0.0, min(y for _, y in pts))
        text_bbox = draw.textbbox((0, 0), label, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]

        pad = 3
        badge_x0 = min(min_x, max(0.0, float(img_w - text_w - 2 * pad - 1)))
        badge_y0 = max(0.0, min_y - text_h - 2 * pad - 2)
        badge_x1 = min(float(img_w - 1), badge_x0 + text_w + 2 * pad)
        badge_y1 = min(float(img_h - 1), badge_y0 + text_h + 2 * pad)

        draw.rectangle([badge_x0, badge_y0, badge_x1, badge_y1], fill=color)
        draw.text((badge_x0 + pad, badge_y0 + pad - 1), label, fill=(255, 255, 255), font=font)

    out_buf = io.BytesIO()
    if mime_type == "image/jpeg":
        canvas.save(out_buf, format="JPEG", quality=95)
    else:
        canvas.save(out_buf, format="PNG")
    return out_buf.getvalue()


class VisionService:
    """High-level vision perception service implementing ingestion, rectification, and routing.

    Lazily creates ``LiveGeminiVisionClient`` ONLY when a cloud call is both
    explicitly authorized (``source_authorized=True``) and enabled by config
    (``allow_cloud_extraction=True``).
    """

    def __init__(
        self,
        config: VisionConfig | None = None,
        client: GeminiVisionClient | None = None,
        *,
        client_factory: Callable[[VisionConfig], GeminiVisionClient] | None = None,
    ) -> None:
        self._config = (
            config if config is not None else VisionConfig.from_env(load_dotenv_file=False)
        )
        self._client = client
        self._client_factory = client_factory

    def __repr__(self) -> str:
        return (
            f"VisionService(cloud_enabled={self._config.allow_cloud_extraction}, "
            f"custom_client={self._client is not None or self._client_factory is not None})"
        )

    def _get_or_create_client(self) -> GeminiVisionClient:
        if self._client is None:
            if self._client_factory is not None:
                self._client = self._client_factory(self._config)
            else:
                self._client = LiveGeminiVisionClient(config=self._config)
        return self._client

    def extract_from_bytes(
        self,
        image_bytes: bytes,
        *,
        design_id: str,
        product_id: str,
        mime_type: ImageMimeType | None = None,
        source_authorized: bool = False,
        source_permission: str = "unverified",
        view_id: str = "foil-1",
        view_transform: Transform2D | None = None,
        corners: Sequence[tuple[float, float]] | None = None,
        output_size: tuple[int, int] | None = None,
        known_physical_size_mm: tuple[float, float] | None = None,
        check_landmarks: Sequence[tuple[tuple[float, float], tuple[float, float]]] | None = None,
        asymmetric_marker_expected: str | None = None,
        asymmetric_marker_observed: str | None = None,
        allow_fallback_neon: bool = True,
        enable_targeted_crop: bool = True,
        reviewer: str = "striplint_vision",
    ) -> ExtractResponse:
        """Synchronously sanitize, optionally rectify, and extract packaging fields."""
        # 1. Decode, verify magic bytes/limits, normalize EXIF, strip metadata, SHA-256 digest.
        sanitized = ingest_image_bytes(
            image_bytes,
            declared_mime=mime_type,
            config=self._config,
        )

        # 2. Validate supplied view_transform is finite and invertible before any model call.
        identity_transform = Transform2D.identity()
        base_forward = view_transform or identity_transform
        base_inverse = invert_transform(base_forward)
        has_custom_view_transform = base_forward != identity_transform

        if corners is not None and has_custom_view_transform:
            raise RectificationError(
                "Cannot specify both 4-point corners and a non-identity view_transform; "
                "supply a single coordinate transform source."
            )

        # 3. Optional 4-point planar rectification (never double-apply homography downstream).
        rect_issues: list[str] = []
        rect_landmark_failed = False
        rect_mirror_ambiguous = False
        px_to_mm_scale: tuple[float, float] | None = None
        view_is_rectified = True
        view_to_rectified_homography: Transform2D | None = None

        if corners is not None:
            rect = rectify_four_point(
                sanitized.image_bytes,
                corners,
                mime_type=sanitized.mime_type,
                output_size=output_size,
                known_physical_size_mm=known_physical_size_mm,
                check_landmarks=check_landmarks,
                asymmetric_marker_expected=asymmetric_marker_expected,
                asymmetric_marker_observed=asymmetric_marker_observed,
                max_residual_px=self._config.landmark_max_residual_px,
            )
            working_bytes = rect.rectified_image_bytes
            working_mime = rect.mime_type
            working_w = rect.width
            working_h = rect.height
            rectified_w = rect.width
            rectified_h = rect.height
            rect_issues = list(rect.issues)
            rect_mirror_ambiguous = rect.mirror_ambiguous
            if (
                rect.max_residual_px is not None
                and rect.max_residual_px > self._config.landmark_max_residual_px
            ):
                rect_landmark_failed = True

            if (
                rect.scale_calibrated
                and rect.physical_width_mm is not None
                and rect.physical_height_mm is not None
            ):
                sx = rect.physical_width_mm / float(rect.width)
                sy = rect.physical_height_mm / float(rect.height)
                px_to_mm_scale = (sx, sy)
                scale_px_to_mm = Transform2D(matrix=[sx, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, 1.0])
                scale_mm_to_px = Transform2D(
                    matrix=[1.0 / sx, 0.0, 0.0, 0.0, 1.0 / sy, 0.0, 0.0, 0.0, 1.0]
                )
                rev_forward = compose_transforms(scale_px_to_mm, rect.forward_transform)
                rev_inverse = compose_transforms(rect.inverse_transform, scale_mm_to_px)
                rev_width = rect.physical_width_mm
                rev_height = rect.physical_height_mm
                rev_unit: Literal["mm", "px"] = "mm"
                scale_evidence = rect.scale_evidence
            else:
                rev_forward = rect.forward_transform
                rev_inverse = rect.inverse_transform
                rev_width = float(rect.width)
                rev_height = float(rect.height)
                rev_unit = "px"
                scale_evidence = "uncalibrated_rectified_pixels"
        else:
            working_bytes = sanitized.image_bytes
            working_mime = sanitized.mime_type
            working_w = sanitized.width
            working_h = sanitized.height
            rev_forward = base_forward
            rev_inverse = base_inverse
            if has_custom_view_transform:
                view_is_rectified = False
                view_to_rectified_homography = base_forward
                transformed_corners = [
                    apply_homography(base_forward, pt)
                    for pt in (
                        (0.0, 0.0),
                        (float(working_w), 0.0),
                        (float(working_w), float(working_h)),
                        (0.0, float(working_h)),
                    )
                ]
                max_tx = max(x for x, _ in transformed_corners)
                max_ty = max(y for _, y in transformed_corners)
                rectified_w = max(working_w, math.ceil(max_tx)) if max_tx > 0 else working_w
                rectified_h = max(working_h, math.ceil(max_ty)) if max_ty > 0 else working_h
            else:
                rectified_w = working_w
                rectified_h = working_h
            rev_width = float(rectified_w)
            rev_height = float(rectified_h)
            rev_unit = "px"
            scale_evidence = "uncalibrated_rectified_pixels"

        clean_permission = source_permission.strip() or "unverified"
        clean_reviewer = reviewer.strip() or "striplint_vision"

        # 4. Strict authorization & offline gate — zero Gemini calls if blocked/disabled.
        if not source_authorized or not self._config.allow_cloud_extraction:
            offline_reasons: list[str] = []
            if not source_authorized:
                offline_reasons.append(
                    "Cloud Gemini extraction blocked: source_authorized is False; "
                    "manual offline annotation required."
                )
            if not self._config.allow_cloud_extraction:
                offline_reasons.append(
                    "Cloud Gemini extraction disabled by configuration; "
                    "manual offline annotation required."
                )
            offline_revision = SourceRevision(
                revision_id=f"rev-{uuid.uuid4().hex[:12]}",
                parent_revision_id=None,
                design_id=design_id,
                product_id=product_id,
                source_permission=clean_permission,
                artifact_digest=sanitized.artifact_digest,
                side="foil_back",
                width=rev_width,
                height=rev_height,
                unit=rev_unit,
                forward_transform=rev_forward,
                inverse_transform=rev_inverse,
                scale_evidence=scale_evidence,
                evidence_level=EvidenceLevel.PHOTO_AUDIT,
                reviewer=clean_reviewer,
                model_provenance="offline_manual",
            )
            return ExtractResponse(
                revision=offline_revision,
                instances=[],
                model_used="offline_manual",
                fallback_triggered=False,
                unresolved_issues=_dedupe([*offline_reasons, *rect_issues]),
                manual_review_required=True,
            )

        # 5. Authorized two-tier extraction via ExtractionRouter.
        view_spec = ViewTransformSpec(
            view_id=view_id,
            view_width=working_w,
            view_height=working_h,
            rectified_width=rectified_w,
            rectified_height=rectified_h,
            view_is_rectified=view_is_rectified,
            view_to_rectified_homography=view_to_rectified_homography,
        )
        router = ExtractionRouter(client=self._get_or_create_client(), config=self._config)
        outcome = router.run(
            working_bytes,
            working_mime,
            view_spec,
            allow_fallback_neon=allow_fallback_neon,
            enable_targeted_crop=enable_targeted_crop,
        )

        output_instances = list(outcome.instances)
        if px_to_mm_scale is not None:
            sx, sy = px_to_mm_scale
            output_instances = [
                inst.model_copy(
                    update={
                        "polygon": Polygon2D(
                            points=[Point2D(x=pt.x * sx, y=pt.y * sy) for pt in inst.polygon.points]
                        )
                    }
                )
                for inst in output_instances
            ]

        # 6. Build immutable server-side SourceRevision and contract ExtractResponse.
        revision = SourceRevision(
            revision_id=f"rev-{uuid.uuid4().hex[:12]}",
            parent_revision_id=None,
            design_id=design_id,
            product_id=product_id,
            source_permission=clean_permission,
            artifact_digest=sanitized.artifact_digest,
            side="foil_back",
            width=rev_width,
            height=rev_height,
            unit=rev_unit,
            forward_transform=rev_forward,
            inverse_transform=rev_inverse,
            scale_evidence=scale_evidence,
            evidence_level=EvidenceLevel.PHOTO_AUDIT,
            reviewer=clean_reviewer,
            model_provenance=outcome.model_used,
        )

        outcome_issues = list(outcome.unresolved_issues)
        if any(call.error_kind == "missing_credentials" for call in outcome.calls) and not any(
            "model_missing_credentials" in issue for issue in outcome_issues
        ):
            outcome_issues.insert(
                0,
                "model_missing_credentials: GEMINI_API_KEY is not configured; "
                "manual review required.",
            )

        combined_issues = _dedupe([*outcome_issues, *rect_issues])
        return ExtractResponse(
            revision=revision,
            instances=output_instances,
            model_used=outcome.model_used,
            fallback_triggered=outcome.fallback_triggered,
            unresolved_issues=combined_issues,
            manual_review_required=(
                outcome.manual_review_required or rect_landmark_failed or rect_mirror_ambiguous
            ),
        )

    def extract_sync(
        self,
        request: ExtractRequest,
        *,
        enable_targeted_crop: bool = True,
    ) -> ExtractResponse:
        """Synchronously process a frozen ``ExtractRequest`` into an ``ExtractResponse``."""
        raw_bytes = decode_base64_image(request.image_base64, config=self._config)
        return self.extract_from_bytes(
            raw_bytes,
            design_id=request.design_id,
            product_id=request.product_id,
            mime_type=request.mime_type,
            source_authorized=request.source_authorized,
            source_permission=request.source_permission,
            view_id=request.view_id,
            view_transform=request.view_transform,
            allow_fallback_neon=request.allow_fallback_neon,
            enable_targeted_crop=enable_targeted_crop,
        )

    async def extract(
        self,
        request: ExtractRequest,
        *,
        enable_targeted_crop: bool = True,
    ) -> ExtractResponse:
        """Async wrapper offloading blocking CV/SDK work off the FastAPI event loop."""
        return await asyncio.to_thread(
            self.extract_sync,
            request,
            enable_targeted_crop=enable_targeted_crop,
        )


async def extract(
    request: ExtractRequest,
    *,
    service: VisionService | None = None,
) -> ExtractResponse:
    """Module-level async convenience entrypoint for ``POST /extract``."""
    active_service = service if service is not None else VisionService()
    return await active_service.extract(request)


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run StripLint vision extraction on a local blister-strip image."
    )
    parser.add_argument("--image", required=True, help="Path to local JPEG or PNG image.")
    parser.add_argument(
        "--out", default=None, help="Optional output path for ExtractResponse JSON."
    )
    parser.add_argument(
        "--overlay-out",
        default=None,
        help="Optional output PNG path for detected polygon overlay preview.",
    )
    parser.add_argument(
        "--authorized",
        action="store_true",
        help="Confirm explicit authorization for cloud Gemini extraction.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Disable cloud calls and run offline sanitization/manual-review gate only.",
    )
    parser.add_argument("--design-id", default="cli-design")
    parser.add_argument("--product-id", default="cli-product")
    parser.add_argument("--view-id", default="foil-1")
    parser.add_argument("--no-fallback-neon", action="store_true")
    args = parser.parse_args(argv)

    img_path = Path(args.image)
    raw_bytes = img_path.read_bytes()

    if args.offline or not args.authorized:
        cfg = VisionConfig(allow_cloud_extraction=False)
    else:
        cfg = VisionConfig.from_env(load_dotenv_file=True)

    service = VisionService(config=cfg)
    response = service.extract_from_bytes(
        raw_bytes,
        design_id=args.design_id,
        product_id=args.product_id,
        source_authorized=bool(args.authorized),
        source_permission="cli_authorized" if args.authorized else "unverified",
        view_id=args.view_id,
        allow_fallback_neon=not args.no_fallback_neon,
    )

    payload_json = response.model_dump_json(indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload_json, encoding="utf-8")
    else:
        summary = {
            "revision_id": response.revision.revision_id,
            "model_used": response.model_used,
            "instance_count": len(response.instances),
            "fallback_triggered": response.fallback_triggered,
            "manual_review_required": response.manual_review_required,
            "unresolved_issues": response.unresolved_issues,
        }
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")

    if args.overlay_out:
        overlay_bytes = render_detection_overlay(raw_bytes, response.instances)
        overlay_path = Path(args.overlay_out)
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        overlay_path.write_bytes(overlay_bytes)

    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
