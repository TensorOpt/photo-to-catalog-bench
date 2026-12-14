"""A raw ABO tree (``data/raw/`` as fetch leaves it) built from a few listings, for the prepare tests.

Nothing here touches the network or the real ``data/`` directory: the caller passes a ``tmp_path``.
Images are built in memory; ``Raw.write`` puts the listings, the MVR groups, the image index, the
small and original images, stub archives and ``fetch_manifest.csv`` in place.
"""

from __future__ import annotations

import csv
import dataclasses
import gzip
import io
import json
import lzma
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from benchmark.config import Config, ReservedGroups, load_config
from benchmark.datasets.fetch import MANIFEST_COLUMNS, write_manifest
from benchmark.datasets.layout import (
    IMAGES_METADATA_KEY,
    KIND_ORIGINAL,
    KIND_RENDER,
    KIND_SPIN_FRAME,
    LISTINGS_DIR,
    MANIFEST_NAME,
    METADATA_ARCHIVES,
    MVR_KEY,
    SMALL_IMAGE_ROOT,
    SPINS_METADATA_KEY,
    STATUS_ABSENT,
    STATUS_OK,
    original_key,
    render_dest,
    render_member_name,
    spin_frame_key,
)
from tests.fixture_files import FIXTURE_CONFIG
from tests.unit.datasets.world import render_rel_path

ORIENTATION = 274
REPO_ROOT = Path(__file__).resolve().parents[3]


def make_config(
    tmp_path: Path, *, full: str = "small", small: str = "small", spin: Mapping[str, Any] | None = None, **dataset: Any
) -> Config:
    """``config.yaml`` pointed at ``tmp_path/data``. The group minimums default to nothing reserved and no
    minimum, so a tiny fixture can run; the query tests pass their own. The spin set is off unless ``spin``
    (``dataset.spin`` fields, for example ``{"max_queries": 5}``) turns it on."""
    base = load_config(FIXTURE_CONFIG)
    spin_config = dataclasses.replace(base.dataset.spin, **({"max_queries": 0} | dict(spin or {})))
    dataset = {"reserved_groups": ReservedGroups(0, 0), "min_usable_groups": 0, "spin": spin_config} | dataset
    dataset_config = dataclasses.replace(base.dataset, doc_template=REPO_ROOT / "config" / "doc_template.txt", **dataset)
    catalog = dataclasses.replace(base.defaults.catalog_images, full=full, small=small)
    return dataclasses.replace(
        base,
        dataset=dataset_config,
        defaults=dataclasses.replace(base.defaults, catalog_images=catalog),
        paths=dataclasses.replace(base.paths, data_dir=tmp_path / "data"),
    )


def prepared_dir(config: Config) -> Path:
    return config.paths.data_dir / "prepared"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_products(config: Config) -> list[dict[str, Any]]:
    text = (prepared_dir(config) / "products.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def snapshot(root: Path) -> dict[str, bytes]:
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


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


def spin_frame_path(spin_id: str, azimuth: int) -> str:
    """Below ``layout.SPIN_FRAME_ROOT``, as in ``spins.csv.gz`` (``docs/data-notes.md`` item 5)."""
    return f"{spin_id[:2]}/{spin_id}/{spin_id}_{azimuth:02d}.jpg"


def spin_azimuths(frames: int) -> tuple[int, ...]:
    """The azimuth indices of a sequence: 0..71 for 72 frames, 0, 3, ..., 69 for 24 frames."""
    return tuple(range(0, 72, 72 // frames))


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
    render_rows: list[tuple[str, str, str, int, int]] = field(default_factory=list)  # (group, split_set, model, env, view)
    #: (model, env, view) -> bytes of a fetched render, or ``None`` for one fetch recorded as absent; a render
    #: with no entry has no row in ``fetch_manifest.csv``
    renders: dict[tuple[str, int, int], bytes | None] = field(default_factory=dict)
    #: ``spin_id`` -> azimuth -> bytes of a fetched frame, or ``None`` for one fetch recorded as absent. Every azimuth
    #: listed is in ``spins.csv.gz``; fetch downloads (and the manifest lists) only those with ``yaw_window``.
    spin_frames: dict[str, dict[int, bytes | None]] = field(default_factory=dict)
    spin_unfetched: set[str] = field(default_factory=set)  # sequences fetch never selected: metadata only
    yaw_window: tuple[int, int] = (45, 135)

    def add_small(self, image_id: str, data: bytes, extension: str = "jpg") -> None:
        self.small[image_id] = (extension, data)

    def write(self) -> None:
        raw = self.root
        raw.mkdir(parents=True, exist_ok=True)
        listings_dir = raw / LISTINGS_DIR
        listings_dir.mkdir(parents=True, exist_ok=True)
        text = "".join(json.dumps(row) + "\n" for row in self.listings)
        (listings_dir / "listings_0.json.gz").write_bytes(gzip.compress(text.encode(), mtime=0))
        for key, content in zip(METADATA_ARCHIVES, (b"listings tar", b"small tar"), strict=True):
            (raw / key).parent.mkdir(parents=True, exist_ok=True)
            (raw / key).write_bytes(content)
        (raw / MVR_KEY).parent.mkdir(parents=True, exist_ok=True)
        lines = ["split_set,class_id,group_id,image_id,image_type,path,meta"]
        for image_id, (group, split) in sorted(self.image_groups.items()):
            lines.append(f"{split},0,{group},{image_id},image,{small_path(image_id)},X:main")
        for group, split, model, env, view in self.render_rows:
            path = f"train/{model}/render/{env}/render_{view}.jpg"
            lines.append(f"{split},1,{group},{model}:env{env}-view{view},render,{path},azimuth:1+elevation:0")
        (raw / MVR_KEY).write_bytes(lzma.compress(("\n".join(lines) + "\n").encode()))
        index = ["image_id,height,width,path"] + [f"{i},48,64,{small_path(i, ext)}" for i, (ext, _) in sorted(self.small.items())]
        (raw / IMAGES_METADATA_KEY).parent.mkdir(parents=True, exist_ok=True)
        (raw / IMAGES_METADATA_KEY).write_bytes(gzip.compress(("\n".join(index) + "\n").encode(), mtime=0))
        for image_id, (ext, data) in self.small.items():
            path = raw / SMALL_IMAGE_ROOT / small_path(image_id, ext)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        manifest: dict[str, dict[str, str]] = {}
        for image_id, (ext, _) in self.small.items():
            if image_id in self.manifest_skip:
                continue
            key = original_key(small_path(image_id, ext))
            if image_id in self.originals:
                path = raw / key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(self.originals[image_id])
                status, size = STATUS_OK, str(len(self.originals[image_id]))
            elif self.manifest_absent_rest:
                status, size = STATUS_ABSENT, ""
            else:
                continue
            manifest[key] = dict.fromkeys(MANIFEST_COLUMNS, "") | {
                "kind": KIND_ORIGINAL, "key": key, "image_id": image_id, "listed_size": size, "status": status,
            }  # fmt: skip
        for (model, env, view), data in self.renders.items():
            rel = render_rel_path(model, env, view)
            key = render_member_name(rel)
            if data is not None:
                path = raw / render_dest(rel)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            manifest[key] = dict.fromkeys(MANIFEST_COLUMNS, "") | {
                "kind": KIND_RENDER, "key": key, "env_map": str(env), "view_id": str(view),
                "listed_size": "" if data is None else str(len(data)), "status": STATUS_ABSENT if data is None else STATUS_OK,
            }  # fmt: skip
        if self.spin_frames:
            self._write_spins(manifest)
        write_manifest(raw / MANIFEST_NAME, manifest)

    def _write_spins(self, manifest: dict[str, dict[str, str]]) -> None:
        lines = ["spin_id,azimuth,image_id,height,width,path"]
        for spin_id, frames in sorted(self.spin_frames.items()):
            for azimuth, data in sorted(frames.items()):
                path = spin_frame_path(spin_id, azimuth)
                lines.append(f"{spin_id},{azimuth},{spin_id}_{azimuth},48,64,{path}")
                low, high = self.yaw_window
                if spin_id in self.spin_unfetched or not low <= 5 * azimuth <= high:
                    continue
                key = spin_frame_key(path)
                if data is not None:
                    (self.root / key).parent.mkdir(parents=True, exist_ok=True)
                    (self.root / key).write_bytes(data)
                manifest[key] = dict.fromkeys(MANIFEST_COLUMNS, "") | {
                    "kind": KIND_SPIN_FRAME, "key": key, "frame_index": str(azimuth),
                    "listed_size": "" if data is None else str(len(data)), "status": STATUS_ABSENT if data is None else STATUS_OK,
                }  # fmt: skip
        (self.root / SPINS_METADATA_KEY).parent.mkdir(parents=True, exist_ok=True)
        text = ("\n".join(lines) + "\n").encode()
        (self.root / SPINS_METADATA_KEY).write_bytes(gzip.compress(text, mtime=0))
