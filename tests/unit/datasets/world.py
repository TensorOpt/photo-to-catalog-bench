"""A tiny synthetic ABO world for the fetch tests: metadata files, small images, archives, a stub bucket.

Nothing here touches the network. ``World.files`` maps bucket keys to bytes (what the bucket would
hold); ``World.write_raw`` writes the layout fetch leaves under ``data/raw/`` (archives extracted).

Layout of the world (``min_image_side`` 32):

- G1 (train): L1 (A1, English, images a1 a2, model M1), L2 (A2, German only: not a candidate), L18 (A18, spin
  ``sx``, shared with L19 of G3, so ineligible as a spin product).
- G2 (validation): L3 (A3, model M3, spin sb), L4 (A4, spin sc).
- G3 (test): L5 (A5, model M5, spin sd, image c1 too small, c2 fine), L19 (A19, spin sx).
- L6: images in G1 and G3 (``two_mvr_groups``), model M1, spin se.
- Outside MVR groups: L7 and L8 share spin sf (``turntable-sf``); L9 to L14 have their own spin; L15 has an
  undecodable image (not a candidate); L16 (model M16 whose render is missing from the archive).
- G4 (train): L16 only.
"""

from __future__ import annotations

import io
import json
import lzma
import tarfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from benchmark.datasets.layout import (
    IMAGES_METADATA_KEY,
    LISTINGS_ARCHIVE_KEY,
    LISTINGS_DIR,
    MVR_KEY,
    RENDER_ARCHIVE_KEY,
    RENDER_MEMBER_ROOT,
    SMALL_IMAGE_ROOT,
    SMALL_IMAGES_ARCHIVE_KEY,
    SPINS_METADATA_KEY,
    original_key,
    spin_frame_key,
)

SPIN_FRAMES = 72

#: ``render_rel(model, env, view)``: how ``abo-mvr.csv`` spells the path of a render below its ``train/`` or ``test/`` root.
RenderRel = Callable[[str, int, int], str]


def render_rel_path(model: str, env: int, view: int) -> str:
    return f"{model}/render/{env}/render_{view}.jpg"


def zero_padded_rel_path(model: str, env: int, view: int) -> str:
    """The same render with zero-padded numbers, as the real file may write them."""
    return f"{model}/render/{env:02d}/render_{view:02d}.jpg"


def jpeg_bytes(width: int = 64, height: int = 48, shade: int = 128) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (shade, shade, shade)).save(buffer, format="JPEG")
    return buffer.getvalue()


def make_tar(members: list[tuple[str, bytes | None]], *, fmt: int = tarfile.USTAR_FORMAT) -> bytes:
    """A tar archive of ``(name, data)`` members; ``data`` ``None`` makes a directory entry."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=fmt) as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            if data is None:
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                tar.addfile(info)
            else:
                info.size = len(data)
                info.mode = 0o644
                tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def spin_id(tag: str) -> str:
    return f"5{tag}000000"[:8]


def image_path(image_id: str) -> str:
    return f"{image_id[2:4]}/{image_id}.jpg"


def spin_path(sid: str, azimuth: int) -> str:
    return f"{sid[:2]}/{sid}/{sid}_{azimuth:02d}.jpg"


@dataclass(frozen=True)
class WorldListing:
    item_id: str
    names: tuple[tuple[str, str], ...]  # (language tag, name)
    images: tuple[str, ...]  # main first
    domain: str = "amazon.com"
    model: str | None = None
    spin: str | None = None

    @property
    def product_id(self) -> str:
        return f"{self.item_id}@{self.domain}"

    def as_json(self) -> dict[str, object]:
        row: dict[str, object] = {
            "item_id": self.item_id,
            "domain_name": self.domain,
            "item_name": [{"language_tag": tag, "value": value} for tag, value in self.names],
            "product_type": [{"value": "CHAIR"}],
            "main_image_id": self.images[0],
        }
        if len(self.images) > 1:
            row["other_image_id"] = list(self.images[1:])
        if self.model:
            row["3dmodel_id"] = self.model
        if self.spin:
            row["spin_id"] = self.spin
        return row


def _en(item: str) -> tuple[tuple[str, str], ...]:
    return (("en_US", f"Chair {item}"),)


LISTINGS = (
    WorldListing("A1", (("en_CA", "Chair A1 CA"), ("en_US", "Chair A1")), ("i_a1", "i_a2"), model="M1"),
    WorldListing("A2", (("de_DE", "Stuhl A2"),), ("i_a3",)),
    WorldListing("A3", _en("A3"), ("i_b1",), model="M3", spin=spin_id("b")),
    WorldListing("A4", _en("A4"), ("i_b2",), spin=spin_id("c")),
    WorldListing("A5", _en("A5"), ("i_c1", "i_c2"), model="M5", spin=spin_id("d")),
    WorldListing("A6", _en("A6"), ("i_d1", "i_d2"), model="M1", spin=spin_id("e")),
    WorldListing("A7", _en("A7"), ("i_e1",), spin=spin_id("f")),
    WorldListing("A8", _en("A8"), ("i_e2",), spin=spin_id("f")),
    *(
        WorldListing(f"A{n}", _en(f"A{n}"), (f"i_f{n:02d}",), spin=spin_id(f"s{n:02d}"))
        for n in range(9, 15)
    ),
    WorldListing("A15", _en("A15"), ("i_g1",), spin=spin_id("g")),
    WorldListing("A16", _en("A16"), ("i_h1",), model="M16"),
    WorldListing("A18", _en("A18"), ("i_x1",), spin=spin_id("x")),
    WorldListing("A19", _en("A19"), ("i_x2",), spin=spin_id("x")),
)

# image id -> (MVR group, split_set of its row)
IMAGE_GROUPS = {
    "i_a1": ("G1", "train"), "i_a2": ("G1", "train"), "i_a3": ("G1", "train"), "i_d1": ("G1", "train"),
    "i_x1": ("G1", "train"),
    "i_b1": ("G2", "val-target"), "i_b2": ("G2", "val-target"),
    "i_c1": ("G3", "test-target"), "i_c2": ("G3", "test-target"), "i_d2": ("G3", "test-target"),
    "i_x2": ("G3", "test-target"),
    "i_h1": ("G4", "train"),
}  # fmt: skip

# (group, split_set, model, env, view)
RENDER_ROWS = (
    ("G1", "train", "M1", 0, 1), ("G1", "train", "M1", 0, 2), ("G1", "train", "M1", 1, 3),
    ("G2", "val-query", "M3", 0, 5), ("G2", "val-query", "M3", 1, 6),
    ("G3", "test-query", "M5", 2, 7), ("G3", "test-query", "M5", 0, 8),
    ("G4", "train", "M16", 0, 9),
)  # fmt: skip

SMALL_IMAGE_IDS = tuple(sorted({i for listing in LISTINGS for i in listing.images}))
INVALID_SMALL = {"i_c1": jpeg_bytes(16, 16), "i_g1": b"not a jpeg"}


def mvr_csv(render_rel: RenderRel = render_rel_path) -> bytes:
    lines = ["split_set,class_id,group_id,image_id,image_type,path,meta"]
    for image_id, (group, split) in sorted(IMAGE_GROUPS.items()):
        lines.append(f"{split},0,{group},{image_id},image,{image_path(image_id)},X:main")
    for group, split, model, env, view in RENDER_ROWS:
        root = "test" if env == 2 else "train"  # the root does not follow the split label
        path = f"{root}/{render_rel(model, env, view)}"
        lines.append(f"{split},1,{group},{model}:env{env}-view{view},render,{path},azimuth:1+elevation:0")
    return lzma.compress(("\n".join(lines) + "\n").encode())


def stable_gzip(data: bytes) -> bytes:
    """``gzip.compress(data, mtime=0)`` as Python 3.12 and later write it, on every Python version.

    Python 3.11 writes OS byte 3 (Unix) into the gzip header and 3.12+ writes 255 (unknown); the compressed stream is
    the same. The golden digests pin these fixture bytes (through ``source_checksums``), so they must not depend on
    the interpreter (probe of 2026-12-14, Python 3.11.18 and 3.13.18, zlib 1.3).
    """
    compressor = zlib.compressobj(9, zlib.DEFLATED, -zlib.MAX_WBITS)
    body = compressor.compress(data) + compressor.flush()
    header = b"\x1f\x8b\x08\x00" + (0).to_bytes(4, "little") + b"\x02\xff"
    trailer = zlib.crc32(data).to_bytes(4, "little") + (len(data) & 0xFFFFFFFF).to_bytes(4, "little")
    return header + body + trailer


def images_csv() -> bytes:
    lines = ["image_id,height,width,path"] + [f"{i},48,64,{image_path(i)}" for i in SMALL_IMAGE_IDS]
    return stable_gzip(("\n".join(lines) + "\n").encode())


def spins_csv() -> bytes:
    lines = ["spin_id,azimuth,image_id,height,width,path"]
    for sid in sorted({listing.spin for listing in LISTINGS if listing.spin}):
        lines += [f"{sid},{az},{sid}_{az},48,64,{spin_path(sid, az)}" for az in range(SPIN_FRAMES)]
    return stable_gzip(("\n".join(lines) + "\n").encode())


def listings_gz(listings: tuple[WorldListing, ...] = LISTINGS, n_files: int = 2) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for index in range(n_files):
        part = listings[index::n_files]
        text = "".join(json.dumps(item.as_json()) + "\n" for item in part)
        files[f"{LISTINGS_DIR}/listings_{index}.json.gz"] = stable_gzip(text.encode())
    return files


def render_members(render_rel: RenderRel = render_rel_path) -> list[tuple[str, bytes | None]]:
    """The render archive: license, junk kinds around the renders; M16's render is not in it."""
    members: list[tuple[str, bytes | None]] = [
        ("LICENSE-CC-BY-4.0.txt", b"license text"),
        (f"{RENDER_MEMBER_ROOT}/", None),
    ]
    for model in ("M1", "M3", "M5", "M2"):
        members += [
            (f"{RENDER_MEMBER_ROOT}/{model}/", None),
            (f"{RENDER_MEMBER_ROOT}/{model}/base_color/base_color_0.jpg", b"b" * 700),
            (f"{RENDER_MEMBER_ROOT}/{model}/metadata.json", b"{}"),
            (f"{RENDER_MEMBER_ROOT}/{model}/render/", None),
        ]
        for group, _split, row_model, env, view in RENDER_ROWS:
            if row_model == model:
                members.append((f"{RENDER_MEMBER_ROOT}/{render_rel(model, env, view)}", render_bytes(model, env, view)))
        members.append((f"{RENDER_MEMBER_ROOT}/{model}/normal/normal_0.png", b"n" * 1300))
    return members


def render_bytes(model: str, env: int, view: int) -> bytes:
    return jpeg_bytes(48, 48, shade=(hash_free(model) + env * 7 + view) % 200 + 20)


def hash_free(text: str) -> int:
    return sum(text.encode())


@dataclass
class World:
    files: dict[str, bytes] = field(default_factory=dict)  # the bucket
    extracted: dict[str, bytes] = field(default_factory=dict)  # what the two metadata archives hold

    @staticmethod
    def build(render_rel: RenderRel = render_rel_path) -> World:
        world = World()
        files = world.files
        listing_files = listings_gz()
        small = {f"{SMALL_IMAGE_ROOT}/{image_path(i)}": INVALID_SMALL.get(i, jpeg_bytes()) for i in SMALL_IMAGE_IDS}
        files[LISTINGS_ARCHIVE_KEY] = make_tar([(k, v) for k, v in sorted(listing_files.items())])
        files[SMALL_IMAGES_ARCHIVE_KEY] = make_tar([(k, v) for k, v in sorted(small.items())])
        files[RENDER_ARCHIVE_KEY] = make_tar(render_members(render_rel))
        files[MVR_KEY] = mvr_csv(render_rel)
        files[IMAGES_METADATA_KEY] = images_csv()
        files[SPINS_METADATA_KEY] = spins_csv()
        for i in SMALL_IMAGE_IDS:
            files[original_key(image_path(i))] = jpeg_bytes(300, 200, shade=90)
        for listing in LISTINGS:
            if listing.spin:
                for az in range(SPIN_FRAMES):
                    files[spin_frame_key(spin_path(listing.spin, az))] = jpeg_bytes(96, 64, shade=az)
        world.extracted = {**listing_files, **small}
        return world

    def write_raw(self, raw_dir: Path, *, keys: tuple[str, ...] | None = None) -> None:
        """Write the metadata, listings and small images as fetch leaves them under ``raw_dir``."""
        everything = {**self.files, **self.extracted}
        wanted = keys or (
            MVR_KEY,
            IMAGES_METADATA_KEY,
            SPINS_METADATA_KEY,
            *self.extracted,
        )
        for key in wanted:
            path = raw_dir / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(everything[key])
