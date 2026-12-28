"""TDD tests for secure image ingestion (backend.vision.ingestion)."""

from __future__ import annotations

import base64
import hashlib
import io
import struct

import pytest
from PIL import Image, PngImagePlugin

from backend.vision.config import VisionConfig
from backend.vision.errors import ImageSecurityError, InvalidImageError
from backend.vision.ingestion import decode_base64_image, ingest_image_bytes


def _make_image_bytes(
    fmt: str = "PNG",
    size: tuple[int, int] = (64, 48),
    color: tuple[int, int, int] = (40, 120, 200),
    **save_kwargs: object,
) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def _make_asymmetric_oriented_jpeg(orientation: int) -> tuple[bytes, tuple[int, int]]:
    """Create a 40x20 image with distinct corner colors and an EXIF Orientation tag.

    Visual content after EXIF normalization:
    - Orientation 3 (180 deg): 40x20, original top-left (red) moves to bottom-right.
    - Orientation 6 (90 deg CW / 270 CCW in EXIF): 40x20 stored -> 20x40 normalized.
    - Orientation 8 (270 deg CW / 90 CCW in EXIF): 40x20 stored -> 20x40 normalized.
    """
    img = Image.new("RGB", (40, 20), color=(255, 255, 255))
    # Paint top-left quadrant red, top-right green, bottom-left blue, bottom-right yellow
    for y in range(20):
        for x in range(40):
            if y < 10 and x < 20:
                img.putpixel((x, y), (220, 20, 20))
            elif y < 10 and x >= 20:
                img.putpixel((x, y), (20, 200, 20))
            elif y >= 10 and x < 20:
                img.putpixel((x, y), (20, 20, 220))
            else:
                img.putpixel((x, y), (220, 220, 20))

    exif = img.getexif()
    exif[274] = orientation  # Orientation tag
    exif[270] = "SECRET_EXIF_DESCRIPTION_DO_NOT_KEEP"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=98, exif=exif.tobytes())
    return buf.getvalue(), (40, 20)


def _make_minimal_apng_bytes() -> bytes:
    """Create a valid 2-frame animated PNG (APNG) in memory."""
    f1 = Image.new("RGB", (16, 16), color=(255, 0, 0))
    f2 = Image.new("RGB", (16, 16), color=(0, 0, 255))
    buf = io.BytesIO()
    f1.save(buf, format="PNG", save_all=True, append_images=[f2], duration=100, loop=0)
    return buf.getvalue()


class TestDecodeBase64Image:
    def test_valid_plain_base64_decodes_cleanly(self) -> None:
        raw = _make_image_bytes("PNG", (16, 16))
        encoded = base64.b64encode(raw).decode("ascii")
        assert decode_base64_image(encoded) == raw

    @pytest.mark.parametrize("bad_input", [None, "", "   ", "\t\n"])
    def test_rejects_none_empty_and_whitespace(self, bad_input: str | None) -> None:
        with pytest.raises(InvalidImageError) as exc_info:
            decode_base64_image(bad_input)
        assert exc_info.value.http_status_hint == 400

    @pytest.mark.parametrize(
        "ref",
        [
            "http://example.com/strip.png",
            "https://example.com/strip.jpg",
            "HTTPS://internal.corp/secret.png",
            "file:///etc/passwd",
            "ftp://files.example.com/a.png",
            "data:image/png;base64,iVBORw0KGgo=",
            "data:text/html,<script>alert(1)</script>",
            "//evil.example.com/strip.png",
        ],
    )
    def test_rejects_remote_urls_and_data_uris(self, ref: str) -> None:
        with pytest.raises(ImageSecurityError) as exc_info:
            decode_base64_image(ref)
        assert exc_info.value.http_status_hint == 415
        # Must never echo untrusted reference verbatim in error message
        assert "example.com" not in str(exc_info.value)
        assert "/etc/passwd" not in str(exc_info.value)

    @pytest.mark.parametrize(
        "bad_b64",
        [
            "not-valid-base64!!!",
            "abc",  # invalid padding length
            "AAAA=====",
            "SGVs bG8=",  # internal whitespace fails validate=True
            "éééé",  # non-ASCII input
        ],
    )
    def test_rejects_invalid_base64(self, bad_b64: str) -> None:
        with pytest.raises(InvalidImageError):
            decode_base64_image(bad_b64)

    def test_rejects_oversized_base64_string_with_413(self) -> None:
        cfg = VisionConfig(max_base64_chars=1024)
        oversized = "A" * 2048
        with pytest.raises(ImageSecurityError) as exc_info:
            decode_base64_image(oversized, config=cfg)
        assert exc_info.value.http_status_hint == 413

    def test_rejects_decoded_payload_exceeding_max_image_bytes(self) -> None:
        cfg = VisionConfig(max_image_bytes=1024, max_base64_chars=4096)
        encoded = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * 1500).decode("ascii")
        with pytest.raises(ImageSecurityError) as exc_info:
            decode_base64_image(encoded, config=cfg)
        assert exc_info.value.http_status_hint == 413


class TestIngestImageBytes:
    def test_valid_png_ingestion_and_sha256_digest(self) -> None:
        raw = _make_image_bytes("PNG", (80, 40))
        result = ingest_image_bytes(raw, declared_mime="image/png")

        assert result.mime_type == "image/png"
        assert result.width == 80
        assert result.height == 40
        assert result.original_width == 80
        assert result.original_height == 40
        assert result.exif_orientation_applied is False
        assert result.metadata_stripped is True
        assert result.artifact_digest == hashlib.sha256(result.image_bytes).hexdigest()
        assert result.image_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    def test_valid_jpeg_ingestion_and_sha256_digest(self) -> None:
        raw = _make_image_bytes("JPEG", (90, 50), quality=92)
        result = ingest_image_bytes(raw, declared_mime="image/jpeg")

        assert result.mime_type == "image/jpeg"
        assert result.width == 90
        assert result.height == 50
        assert result.original_width == 90
        assert result.original_height == 50
        assert result.exif_orientation_applied is False
        assert result.metadata_stripped is True
        assert result.artifact_digest == hashlib.sha256(result.image_bytes).hexdigest()
        assert result.image_bytes.startswith(b"\xff\xd8\xff")

    def test_rejects_empty_bytes(self) -> None:
        with pytest.raises(InvalidImageError):
            ingest_image_bytes(b"")

    def test_rejects_oversized_bytes_with_413(self) -> None:
        cfg = VisionConfig(max_image_bytes=1024)
        oversized = b"\x89PNG\r\n\x1a\n" + b"\x00" * 1500
        with pytest.raises(ImageSecurityError) as exc_info:
            ingest_image_bytes(oversized, config=cfg)
        assert exc_info.value.http_status_hint == 413

    @pytest.mark.parametrize(
        "payload",
        [
            b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>',
            b'<?xml version="1.0"?><svg></svg>',
            b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n",
            b"GIF89a\x01\x00\x01\x00\x00\x00\x00;",
            b"RIFF\x18\x00\x00\x00WEBPVP8 \x0c\x00\x00\x00",
            b"MZ\x90\x00\x03\x00\x00\x00",
            b"\x7fELF\x02\x01\x01\x00",
            b"<!DOCTYPE html><html><body>hi</body></html>",
            b"BM\x36\x00\x00\x00\x00\x00\x00\x00",
        ],
    )
    def test_rejects_disallowed_file_formats_with_415(self, payload: bytes) -> None:
        with pytest.raises(ImageSecurityError) as exc_info:
            ingest_image_bytes(payload)
        assert exc_info.value.http_status_hint == 415

    def test_rejects_mismatched_declared_mime_with_415(self) -> None:
        png_bytes = _make_image_bytes("PNG", (32, 32))
        with pytest.raises(ImageSecurityError) as exc_info:
            ingest_image_bytes(png_bytes, declared_mime="image/jpeg")
        assert exc_info.value.http_status_hint == 415

        jpg_bytes = _make_image_bytes("JPEG", (32, 32))
        with pytest.raises(ImageSecurityError) as exc_info2:
            ingest_image_bytes(jpg_bytes, declared_mime="image/png")
        assert exc_info2.value.http_status_hint == 415

    def test_rejects_truncated_and_corrupted_images(self) -> None:
        png_bytes = _make_image_bytes("PNG", (64, 64))
        truncated_png = png_bytes[: len(png_bytes) // 2]
        with pytest.raises(InvalidImageError):
            ingest_image_bytes(truncated_png, declared_mime="image/png")

        jpg_bytes = _make_image_bytes("JPEG", (128, 128), quality=95)
        truncated_jpg = jpg_bytes[: len(jpg_bytes) // 2]
        with pytest.raises(InvalidImageError):
            ingest_image_bytes(truncated_jpg, declared_mime="image/jpeg")

        corrupt_png = b"\x89PNG\r\n\x1a\n" + b"\xff" * 40
        with pytest.raises(InvalidImageError):
            ingest_image_bytes(corrupt_png)

    def test_rejects_oversized_dimensions_and_pixel_budget_before_decode(self) -> None:
        cfg = VisionConfig(max_width=100, max_height=100, max_pixels=8000)

        wide_png = _make_image_bytes("PNG", (120, 40))
        with pytest.raises(ImageSecurityError) as exc_w:
            ingest_image_bytes(wide_png, config=cfg)
        assert exc_w.value.http_status_hint == 413

        tall_png = _make_image_bytes("PNG", (40, 120))
        with pytest.raises(ImageSecurityError) as exc_h:
            ingest_image_bytes(tall_png, config=cfg)
        assert exc_h.value.http_status_hint == 413

        # 95 x 95 = 9025 > max_pixels=8000 even though both dimensions <= 100
        dense_png = _make_image_bytes("PNG", (95, 95))
        with pytest.raises(ImageSecurityError) as exc_px:
            ingest_image_bytes(dense_png, config=cfg)
        assert exc_px.value.http_status_hint == 413

    def test_rejects_png_header_decompression_bomb(self) -> None:
        # Craft a PNG header claiming 50000 x 50000 pixels (2.5 billion pixels)
        sig = b"\x89PNG\r\n\x1a\n"
        ihdr_data = struct.pack(">IIBBBBB", 50000, 50000, 8, 2, 0, 0, 0)
        import zlib

        ihdr_crc = zlib.crc32(b"IHDR" + ihdr_data) & 0xFFFFFFFF
        ihdr = struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + struct.pack(">I", ihdr_crc)
        iend_crc = zlib.crc32(b"IEND") & 0xFFFFFFFF
        iend = struct.pack(">I", 0) + b"IEND" + struct.pack(">I", iend_crc)
        bomb_png = sig + ihdr + iend

        with pytest.raises(ImageSecurityError) as exc_info:
            ingest_image_bytes(bomb_png, declared_mime="image/png")
        assert exc_info.value.http_status_hint == 413

    def test_rejects_multi_frame_apng(self) -> None:
        apng_bytes = _make_minimal_apng_bytes()
        with pytest.raises(ImageSecurityError) as exc_info:
            ingest_image_bytes(apng_bytes, declared_mime="image/png")
        assert exc_info.value.http_status_hint == 415

    @pytest.mark.parametrize(
        ("orientation", "expected_size"),
        [
            (3, (40, 20)),
            (6, (20, 40)),
            (8, (20, 40)),
        ],
    )
    def test_normalizes_exif_orientations_3_6_8(
        self,
        orientation: int,
        expected_size: tuple[int, int],
    ) -> None:
        raw, orig_size = _make_asymmetric_oriented_jpeg(orientation)
        result = ingest_image_bytes(raw, declared_mime="image/jpeg")

        assert result.exif_orientation_applied is True
        assert (result.original_width, result.original_height) == orig_size
        assert (result.width, result.height) == expected_size

        # Verify pixel transformation actually occurred and EXIF was stripped
        with Image.open(io.BytesIO(result.image_bytes)) as clean:
            assert clean.size == expected_size
            assert len(clean.getexif()) == 0
            if orientation == 3:
                # 180-deg rotation: red top-left moved to bottom-right
                r, g, b = clean.getpixel((35, 15))
                assert r > 180 and g < 60 and b < 60
            elif orientation == 6:
                # 90-deg CW: original top-left (red) moves to top-right
                r, g, b = clean.getpixel((15, 5))
                assert r > 180 and g < 60 and b < 60
            elif orientation == 8:
                # 90-deg CCW: original top-left (red) moves to bottom-left
                r, g, b = clean.getpixel((5, 35))
                assert r > 180 and g < 60 and b < 60

    def test_strips_png_text_metadata_and_jpeg_exif(self) -> None:
        # PNG with tEXt/iTXt chunks
        png_img = Image.new("RGBA", (32, 32), color=(10, 20, 30, 128))
        meta = PngImagePlugin.PngInfo()
        meta.add_text("Author", "SENSITIVE_AUTHOR_NAME")
        meta.add_text("GroundTruth", "SECRET_BATCH_B999")
        buf = io.BytesIO()
        png_img.save(buf, format="PNG", pnginfo=meta)

        sanitized_png = ingest_image_bytes(buf.getvalue(), declared_mime="image/png")
        assert b"SENSITIVE_AUTHOR_NAME" not in sanitized_png.image_bytes
        assert b"SECRET_BATCH_B999" not in sanitized_png.image_bytes
        with Image.open(io.BytesIO(sanitized_png.image_bytes)) as reopened:
            assert reopened.mode == "RGB"
            assert "Author" not in reopened.info
            assert "GroundTruth" not in reopened.info

        # JPEG with EXIF secret description and COM comment
        jpg_bytes, _ = _make_asymmetric_oriented_jpeg(6)
        sanitized_jpg = ingest_image_bytes(jpg_bytes, declared_mime="image/jpeg")
        assert b"SECRET_EXIF_DESCRIPTION_DO_NOT_KEEP" not in sanitized_jpg.image_bytes
        with Image.open(io.BytesIO(sanitized_jpg.image_bytes)) as reopened_jpg:
            assert len(reopened_jpg.getexif()) == 0

        # JPEG with EXIF Orientation=1 does not report transpose applied, still strips EXIF
        jpg_orient1, _ = _make_asymmetric_oriented_jpeg(1)
        sanitized_o1 = ingest_image_bytes(jpg_orient1, declared_mime="image/jpeg")
        assert sanitized_o1.exif_orientation_applied is False
        assert (sanitized_o1.width, sanitized_o1.height) == (40, 20)
        assert b"SECRET_EXIF_DESCRIPTION_DO_NOT_KEEP" not in sanitized_o1.image_bytes

    def test_post_transpose_dimension_limit_enforced(self) -> None:
        # 40x20 stored with orientation 6 becomes 20x40 after transpose.
        # Set max_width=100, max_height=64? Wait: VisionConfig requires ge=64.
        # Create a 90x50 JPEG with orientation 6 -> becomes 50x90, exceeding max_height=64.
        img = Image.new("RGB", (90, 50), color=(100, 120, 140))
        exif = img.getexif()
        exif[274] = 6
        buf = io.BytesIO()
        img.save(buf, format="JPEG", exif=exif.tobytes())

        cfg = VisionConfig(max_width=100, max_height=64, max_pixels=10_000)
        with pytest.raises(ImageSecurityError) as exc_info:
            ingest_image_bytes(buf.getvalue(), declared_mime="image/jpeg", config=cfg)
        assert exc_info.value.http_status_hint == 413
