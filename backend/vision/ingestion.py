"""Secure, zero-disk-write image ingestion for StripLint's vision subsystem.

Enforces single-frame JPEG/PNG magic-byte verification, base64 and remote-URL
sanitization, pre-decode decompression-bomb and pixel-budget checks, EXIF
orientation normalization, metadata stripping, and SHA-256 artifact digests.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import threading
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError

from backend.vision.config import VisionConfig
from backend.vision.errors import ImageSecurityError, InvalidImageError
from backend.vision.types import ImageMimeType, SanitizedImage

_JPEG_MAGIC = b"\xff\xd8\xff"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_EXIF_ORIENTATION_TAG = 274
_DISALLOWED_URI_PREFIXES = (
    "http://",
    "https://",
    "file://",
    "ftp://",
    "ftps://",
    "data:",
    "javascript:",
    "s3://",
    "gs://",
    "//",
)


def decode_base64_image(
    image_base64: str | None,
    config: VisionConfig | None = None,
) -> bytes:
    """Validate and decode a plain base64-encoded image string into raw bytes.

    Rejects empty/whitespace input, remote URLs, ``data:`` URIs, malformed
    base64, and payloads exceeding ``config.max_base64_chars`` or
    ``config.max_image_bytes``. Never logs or echoes raw base64 data.
    """
    cfg = config or VisionConfig()

    if image_base64 is None or not isinstance(image_base64, str):
        raise InvalidImageError("Image base64 payload is required", http_status_hint=400)

    if len(image_base64) > cfg.max_base64_chars:
        raise ImageSecurityError(
            "Base64 image payload exceeds maximum allowed character limit",
            code="payload_too_large",
            http_status_hint=413,
        )

    stripped = image_base64.strip()
    if not stripped:
        raise InvalidImageError("Image base64 payload must not be empty", http_status_hint=400)

    lowered_head = stripped[:32].lower()
    if lowered_head.startswith(_DISALLOWED_URI_PREFIXES) or "://" in lowered_head:
        raise ImageSecurityError(
            "Remote URLs and data URIs are not permitted; provide plain base64 image bytes",
            code="disallowed_image_reference",
            http_status_hint=415,
        )

    try:
        decoded = base64.b64decode(stripped, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidImageError(
            "Malformed base64 image payload",
            http_status_hint=400,
        ) from exc

    if not decoded:
        raise InvalidImageError("Decoded image payload is empty", http_status_hint=400)

    if len(decoded) > cfg.max_image_bytes:
        raise ImageSecurityError(
            "Decoded image exceeds maximum allowed byte size",
            code="payload_too_large",
            http_status_hint=413,
        )

    return decoded


def _sniff_image_mime(payload: bytes) -> tuple[ImageMimeType, str]:
    if payload.startswith(_JPEG_MAGIC):
        return "image/jpeg", "JPEG"
    if payload.startswith(_PNG_MAGIC):
        return "image/png", "PNG"
    raise ImageSecurityError(
        "Unsupported or disallowed file format; only single-frame JPEG and PNG are accepted",
        code="unsupported_media_type",
        http_status_hint=415,
    )


def _check_dimensions(width: int, height: int, cfg: VisionConfig) -> None:
    if width <= 0 or height <= 0:
        raise InvalidImageError("Image has non-positive dimensions", http_status_hint=400)
    if width > cfg.max_width or height > cfg.max_height:
        raise ImageSecurityError(
            f"Image dimensions ({width}x{height}) exceed configured maximum "
            f"({cfg.max_width}x{cfg.max_height})",
            code="image_dimensions_exceeded",
            http_status_hint=413,
        )
    if width * height > cfg.max_pixels:
        raise ImageSecurityError(
            f"Image pixel count ({width * height}) exceeds configured maximum ({cfg.max_pixels})",
            code="image_pixels_exceeded",
            http_status_hint=413,
        )


_WARNINGS_LOCK = threading.Lock()


def ingest_image_bytes(
    raw_bytes: bytes,
    declared_mime: str | None = None,
    config: VisionConfig | None = None,
) -> SanitizedImage:
    """Validate, decode, EXIF-normalize, and re-encode raw image bytes in memory.

    Performs zero disk writes. Strips all untrusted metadata (EXIF, ICC, XMP,
    PNG text chunks, JPEG comments) by re-encoding a fresh RGB pixel buffer.
    """
    cfg = config or VisionConfig()

    if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) == 0:
        raise InvalidImageError("Image payload must be non-empty bytes", http_status_hint=400)

    payload = bytes(raw_bytes)
    if len(payload) > cfg.max_image_bytes:
        raise ImageSecurityError(
            "Image exceeds maximum allowed byte size",
            code="payload_too_large",
            http_status_hint=413,
        )

    sniffed_mime, expected_format = _sniff_image_mime(payload)

    if declared_mime is not None:
        normalized_declared = declared_mime.strip().lower()
        if normalized_declared != sniffed_mime:
            raise ImageSecurityError(
                "Declared MIME type does not match verified image magic bytes",
                code="mime_mismatch",
                http_status_hint=415,
            )

    try:
        with _WARNINGS_LOCK, warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(payload)) as img:
                if img.format != expected_format:
                    raise ImageSecurityError(
                        "Decoded image container format does not match verified magic bytes",
                        code="format_mismatch",
                        http_status_hint=415,
                    )

                is_animated = (
                    bool(getattr(img, "is_animated", False))
                    or int(getattr(img, "n_frames", 1)) > 1
                    or bool(img.info.get("is_animated", False))
                )
                if is_animated:
                    raise ImageSecurityError(
                        "Multi-frame or animated images are not permitted",
                        code="animated_image_rejected",
                        http_status_hint=415,
                    )

                orig_w, orig_h = img.size
                _check_dimensions(orig_w, orig_h, cfg)

                # Force full pixel decode so truncated or corrupted streams fail here.
                img.load()

                exif = img.getexif()
                raw_orientation = exif.get(_EXIF_ORIENTATION_TAG) if exif else None
                exif_orientation_applied = (
                    isinstance(raw_orientation, int) and 2 <= raw_orientation <= 8
                )

                transposed = ImageOps.exif_transpose(img)
                width, height = transposed.size
                _check_dimensions(width, height, cfg)

                if transposed.mode in ("RGBA", "LA") or (
                    transposed.mode == "P" and "transparency" in transposed.info
                ):
                    rgba = transposed.convert("RGBA")
                    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    rgb = Image.alpha_composite(background, rgba).convert("RGB")
                else:
                    rgb = transposed.convert("RGB")

                # Reconstruct a fresh RGB image from raw pixel bytes to strip all
                # ancillary metadata (EXIF, ICC, XMP, PNG tEXt/iTXt/zTXt, JPEG COM).
                clean_img = Image.frombytes("RGB", rgb.size, rgb.tobytes())
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageSecurityError(
            "Image rejected as potential decompression bomb",
            code="decompression_bomb",
            http_status_hint=413,
        ) from exc
    except (ImageSecurityError, InvalidImageError):
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError) as exc:
        raise InvalidImageError(
            "Corrupted, truncated, or undecodable image payload",
            http_status_hint=400,
        ) from exc

    out_buf = io.BytesIO()
    if sniffed_mime == "image/jpeg":
        clean_img.save(out_buf, format="JPEG", quality=95)
    else:
        clean_img.save(out_buf, format="PNG")

    sanitized_bytes = out_buf.getvalue()
    artifact_digest = hashlib.sha256(sanitized_bytes).hexdigest()

    return SanitizedImage(
        image_bytes=sanitized_bytes,
        mime_type=sniffed_mime,
        width=width,
        height=height,
        original_width=orig_w,
        original_height=orig_h,
        artifact_digest=artifact_digest,
        exif_orientation_applied=exif_orientation_applied,
        metadata_stripped=True,
    )
