"""Image preprocessing shared by the prepare steps (DESIGN.md §3.6).

One home for the colour and orientation rule (EXIF transpose, alpha onto white, RGB), the JPEG encoding
(baseline, no metadata), the long-side resize, the hard-link predicate for ``small`` images and the
file writers. Catalog images use it now; query images use it in the same way.
"""

from __future__ import annotations

import errno
import io
import os
import shutil
from pathlib import Path

from PIL import Image, ImageOps

#: The EXIF orientation tag (DESIGN.md §3.6); absent or 1 means upright.
EXIF_ORIENTATION = 274
_ALPHA_MODES = frozenset({"RGBA", "LA", "PA", "RGBa", "La"})
_WHITE = (255, 255, 255)


def normalise_to_rgb(image: Image.Image) -> Image.Image:
    """Apply ``ImageOps.exif_transpose``, composite any alpha channel (RGBA, LA, palette with
    transparency) onto white, and convert every mode to RGB (DESIGN.md §3.6)."""
    upright = ImageOps.exif_transpose(image)  # a copy; ``None`` only with ``in_place=True``
    assert upright is not None
    if upright.mode in _ALPHA_MODES or "transparency" in upright.info:
        rgba = upright.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, _WHITE)
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        return canvas
    return upright.convert("RGB")


def resize_long_side(image: Image.Image, long_side: int) -> Image.Image:
    """Lanczos-resize so the long side is ``long_side`` px; an image that is not larger is returned as is
    (no upscaling)."""
    width, height = image.size
    longest = max(width, height)
    if longest <= long_side:
        return image
    scale = long_side / longest
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def encode_jpeg(image: Image.Image, quality: int) -> bytes:
    """Baseline JPEG of an RGB image at ``quality``, without metadata."""
    if image.mode != "RGB":
        raise ValueError(f"encode_jpeg takes an RGB image, not {image.mode}")
    buffer = io.BytesIO()
    # ``comment=b""``: Pillow would otherwise copy the source's COM comment from ``image.info``; EXIF and ICC
    # are only written when passed, so the output carries no metadata (DESIGN.md §3.6).
    image.save(buffer, format="JPEG", quality=quality, progressive=False, optimize=False, comment=b"")
    return buffer.getvalue()


def can_hard_link(image: Image.Image) -> bool:
    """The exact predicate of DESIGN.md §3.6: a non-progressive RGB or greyscale JPEG with no EXIF rotation."""
    return bool(
        image.format == "JPEG"
        and image.mode in ("RGB", "L")
        and not image.info.get("progressive")
        and image.getexif().get(EXIF_ORIENTATION) in (None, 1)
    )


def link_or_copy(source: Path, destination: Path) -> None:
    """Hard-link ``source`` at ``destination`` (replacing what is there); copy across file systems."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and os.path.samefile(source, destination):
        return
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    temporary.unlink(missing_ok=True)
    try:
        try:
            os.link(source, temporary)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            shutil.copyfile(source, temporary)  # another file system: a copy, as DESIGN.md §3.6 allows
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)

