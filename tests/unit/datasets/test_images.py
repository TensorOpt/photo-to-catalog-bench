"""Image preprocessing helpers (DESIGN.md §3.6)."""

from __future__ import annotations

import io
import os
from pathlib import Path

import pytest
from PIL import Image

from benchmark.datasets.images import (
    can_hard_link,
    encode_jpeg,
    link_or_copy,
    normalise_to_rgb,
    resize_long_side,
)

ORIENTATION = 274


def reopen(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    image.load()
    return image


def jpeg(image: Image.Image, **options: object) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", **options)  # type: ignore[arg-type]
    return reopen(buffer.getvalue())


def test_rgba_transparency_becomes_white() -> None:
    image = Image.new("RGBA", (8, 8), (0, 0, 0, 0))  # black but fully transparent
    image.putpixel((0, 0), (255, 0, 0, 255))
    result = normalise_to_rgb(image)
    assert result.mode == "RGB"
    assert result.getpixel((4, 4)) == (255, 255, 255)
    assert result.getpixel((0, 0)) == (255, 0, 0)


def test_la_and_transparent_palette_become_white() -> None:
    grey = Image.new("LA", (4, 4), (0, 0))
    assert normalise_to_rgb(grey).getpixel((1, 1)) == (255, 255, 255)
    palette = Image.new("P", (4, 4), 0)
    palette.putpalette([0, 0, 0, 255, 255, 255])
    palette.info["transparency"] = 0
    assert normalise_to_rgb(palette).getpixel((1, 1)) == (255, 255, 255)


def test_other_modes_convert_to_rgb() -> None:
    for mode in ("L", "1", "CMYK", "RGB", "P"):
        assert normalise_to_rgb(Image.new(mode, (4, 4))).mode == "RGB"


def test_exif_orientation_is_applied() -> None:
    image = Image.new("RGB", (30, 20), (10, 20, 30))
    exif = Image.Exif()
    exif[ORIENTATION] = 6  # rotate 90 degrees clockwise to display
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    result = normalise_to_rgb(reopen(buffer.getvalue()))
    assert result.size == (20, 30)


def test_resize_long_side_scales_down_and_never_up() -> None:
    assert resize_long_side(Image.new("RGB", (300, 200)), 150).size == (150, 100)
    assert resize_long_side(Image.new("RGB", (200, 300)), 150).size == (100, 150)
    small = Image.new("RGB", (60, 40))
    assert resize_long_side(small, 150).size == (60, 40)


def test_encode_jpeg_is_baseline_without_metadata_and_deterministic() -> None:
    image = Image.new("RGB", (40, 30), (200, 100, 50))
    data = encode_jpeg(image, 90)
    assert data == encode_jpeg(image, 90)
    decoded = reopen(data)
    assert decoded.format == "JPEG" and decoded.mode == "RGB"
    assert not decoded.info.get("progressive") and not decoded.info.get("progression")
    assert "exif" not in decoded.info and "icc_profile" not in decoded.info
    assert len(encode_jpeg(image, 20)) < len(data)


@pytest.mark.parametrize(
    ("mode", "options", "expected"),
    [
        ("RGB", {}, True),
        ("L", {}, True),
        ("RGB", {"progressive": True}, False),
        ("CMYK", {}, False),
    ],
)
def test_hard_link_predicate_on_jpegs(mode: str, options: dict[str, object], expected: bool) -> None:
    assert can_hard_link(jpeg(Image.new(mode, (16, 16)), **options)) is expected


def test_hard_link_predicate_orientation_tag() -> None:
    for orientation, expected in ((1, True), (6, False), (3, False)):
        exif = Image.Exif()
        exif[ORIENTATION] = orientation
        assert can_hard_link(jpeg(Image.new("RGB", (16, 16)), exif=exif)) is expected


def test_hard_link_predicate_rejects_other_formats() -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buffer, format="PNG")
    assert can_hard_link(reopen(buffer.getvalue())) is False


def test_link_or_copy_links_and_replaces(tmp_path: Path) -> None:
    source = tmp_path / "raw" / "a.jpg"
    source.parent.mkdir()
    source.write_bytes(b"one")
    destination = tmp_path / "out" / "a.jpg"
    destination.parent.mkdir()
    destination.write_bytes(b"stale")
    link_or_copy(source, destination)
    assert destination.read_bytes() == b"one" and os.path.samefile(source, destination)
    link_or_copy(source, destination)  # again: already the same file
    assert os.path.samefile(source, destination)
    assert sorted(path.name for path in destination.parent.iterdir()) == ["a.jpg"]


def test_link_or_copy_copies_across_file_systems(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "a.jpg"
    source.write_bytes(b"data")
    destination = tmp_path / "b.jpg"

    def cross_device(*_args: object) -> None:
        raise OSError(18, "Invalid cross-device link")  # EXDEV

    monkeypatch.setattr(os, "link", cross_device)
    link_or_copy(source, destination)
    assert destination.read_bytes() == b"data" and not os.path.samefile(source, destination)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["a.jpg", "b.jpg"]


def test_link_or_copy_raises_other_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "a.jpg"
    source.write_bytes(b"data")

    def denied(*_args: object) -> None:
        raise OSError(13, "Permission denied")

    monkeypatch.setattr(os, "link", denied)
    with pytest.raises(PermissionError):
        link_or_copy(source, tmp_path / "b.jpg")


def jpeg_markers(data: bytes) -> list[int]:
    """The marker codes of a JPEG's segments before the scan data."""
    markers, offset = [], 2
    assert data[:2] == b"\xff\xd8"
    while offset < len(data):
        assert data[offset] == 0xFF
        marker = data[offset + 1]
        markers.append(marker)
        if marker == 0xDA:  # start of scan: the rest is image data
            break
        offset += 2 + int.from_bytes(data[offset + 2 : offset + 4], "big")
    return markers


def test_encoded_jpeg_carries_no_comment_exif_or_icc_profile() -> None:
    exif = Image.Exif()
    exif[ORIENTATION] = 1
    exif[270] = "secret description"
    source = io.BytesIO()
    Image.new("RGB", (64, 48), (1, 2, 3)).save(
        source, format="JPEG", exif=exif, icc_profile=b"X" * 600, comment=b"secret comment"
    )
    original = source.getvalue()
    assert {0xE1, 0xE2, 0xFE} <= set(jpeg_markers(original))  # the source does carry all three
    image = resize_long_side(normalise_to_rgb(reopen(original)), 32)
    data = encode_jpeg(image, 90)
    assert not {0xE1, 0xE2, 0xFE} & set(jpeg_markers(data))
    assert b"secret" not in data and b"Exif" not in data and b"ICC_PROFILE" not in data
    assert not set(range(0xE0, 0xF0)) - {0xE0} & set(jpeg_markers(data))  # only JFIF (APP0) may remain
