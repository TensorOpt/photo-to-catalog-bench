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
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

#: The EXIF orientation tag (DESIGN.md §3.6); absent or 1 means upright.
EXIF_ORIENTATION = 274
_ALPHA_MODES = frozenset({"RGBA", "LA", "PA", "RGBa", "La"})
_WHITE = (255, 255, 255)


def _read_umask() -> int:
    """The process umask; the stdlib only reads it by setting it, so this runs once at import."""
    current = os.umask(0)
    os.umask(current)
    return current


#: ``mkstemp`` creates files with mode 0600; written images get what a plain ``open()`` would give.
_FILE_MODE = 0o666 & ~_read_umask()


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
    image.save(buffer, format="JPEG", quality=quality, progressive=False, optimize=False)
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


def write_bytes_atomic(destination: Path, data: bytes) -> None:
    """Write ``data`` to ``destination`` through a temporary name in the same directory."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as temp_file:
            os.fchmod(temp_file.fileno(), _FILE_MODE)
            temp_file.write(data)
        os.replace(temp_name, destination)
    finally:
        Path(temp_name).unlink(missing_ok=True)
