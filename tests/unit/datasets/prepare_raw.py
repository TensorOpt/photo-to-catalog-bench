"""A raw ABO tree (``data/raw/`` as fetch leaves it) built from a few listings, for the prepare tests.

Nothing here touches the network or the real ``data/`` directory: the caller passes a ``tmp_path``.
Images are built in memory; ``Raw.write`` puts the listings, the MVR groups, the image index, the
small and original images, stub archives and ``fetch_manifest.csv`` in place.
"""

from __future__ import annotations

import gzip
import io
import json
import lzma
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from benchmark.datasets.fetch import MANIFEST_COLUMNS, write_manifest

ORIENTATION = 274


def image_bytes(
    size: tuple[int, int] = (64, 48),
    *,
    mode: str = "RGB",
    format: str = "JPEG",
    shade: int = 128,
    orientation: int | None = None,
    **options: object,
) -> bytes:
    """An encoded image; ``orientation`` writes the EXIF tag, ``options`` go to ``Image.save``."""
    color: int | tuple[int, ...]
    if mode == "RGBA":
        color = (shade, shade, shade, 0)
    elif mode == "CMYK":
        color = (shade, 0, 0, 0)
    elif mode == "RGB":
        color = (shade, shade, shade)
    else:
        color = shade
    image = Image.new(mode, size, color)
    if orientation is not None:
        exif = Image.Exif()
        exif[ORIENTATION] = orientation
        options["exif"] = exif
    buffer = io.BytesIO()
    image.save(buffer, format=format, **options)  # type: ignore[arg-type]
    return buffer.getvalue()


def tagged(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    return [{"language_tag": tag, "value": value} for tag, value in pairs]


def listing_row(item_id: str, names: list[dict[str, str]], images: list[str], domain: str = "amazon.com", **extra: object) -> dict[str, object]:
    row: dict[str, object] = {"item_id": item_id, "domain_name": domain, "item_name": names, "product_type": [{"value": "CHAIR"}]}
    if images:
        row["main_image_id"] = images[0]
    if len(images) > 1:
        row["other_image_id"] = images[1:]
    row.update(extra)
    return row


def small_path(image_id: str, extension: str = "jpg") -> str:
    return f"{image_id[:2]}/{image_id}.{extension}"


@dataclass
class Raw:
    root: Path
    listings: list[dict[str, object]] = field(default_factory=list)
    small: dict[str, tuple[str, bytes]] = field(default_factory=dict)  # image_id -> (extension, bytes)
    originals: dict[str, bytes] = field(default_factory=dict)  # fetched, status ok
    manifest_absent_rest: bool = True  # every other small image is listed as absent in the manifest
    manifest_skip: frozenset[str] = frozenset()  # image ids left out of the manifest entirely
    image_groups: dict[str, tuple[str, str]] = field(default_factory=dict)  # image_id -> (group, split_set)

    def add_small(self, image_id: str, data: bytes, extension: str = "jpg") -> None:
        self.small[image_id] = (extension, data)

    def write(self) -> None:
        raw = self.root
        raw.mkdir(parents=True, exist_ok=True)
        listings_dir = raw / "listings" / "metadata"
        listings_dir.mkdir(parents=True, exist_ok=True)
        text = "".join(json.dumps(row) + "\n" for row in self.listings)
        (listings_dir / "listings_0.json.gz").write_bytes(gzip.compress(text.encode(), mtime=0))
        for name, content in (("abo-listings.tar", b"listings tar"), ("abo-images-small.tar", b"small tar")):
            (raw / "archives").mkdir(exist_ok=True)
            (raw / "archives" / name).write_bytes(content)
        (raw / "benchmarks").mkdir(exist_ok=True)
        lines = ["split_set,class_id,group_id,image_id,image_type,path,meta"]
        for image_id, (group, split) in sorted(self.image_groups.items()):
            lines.append(f"{split},0,{group},{image_id},image,{small_path(image_id)},X:main")
        (raw / "benchmarks" / "abo-mvr.csv.xz").write_bytes(lzma.compress(("\n".join(lines) + "\n").encode()))
        index = ["image_id,height,width,path"] + [f"{i},48,64,{small_path(i, ext)}" for i, (ext, _) in sorted(self.small.items())]
        (raw / "images" / "metadata").mkdir(parents=True, exist_ok=True)
        (raw / "images" / "metadata" / "images.csv.gz").write_bytes(gzip.compress(("\n".join(index) + "\n").encode(), mtime=0))
        for image_id, (ext, data) in self.small.items():
            path = raw / "images" / "small" / small_path(image_id, ext)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        manifest: dict[str, dict[str, str]] = {}
        for image_id, (ext, _) in self.small.items():
            if image_id in self.manifest_skip:
                continue
            key = f"images/original/{small_path(image_id, ext)}"
            if image_id in self.originals:
                path = raw / key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(self.originals[image_id])
                status, size = "ok", str(len(self.originals[image_id]))
            elif self.manifest_absent_rest:
                status, size = "absent", ""
            else:
                continue
            manifest[key] = dict.fromkeys(MANIFEST_COLUMNS, "") | {
                "kind": "original", "key": key, "image_id": image_id, "listed_size": size, "status": status,
            }  # fmt: skip
        write_manifest(raw / "fetch_manifest.csv", manifest)
