"""A tiny prepared-data and review-match world for the customer photo tests (DESIGN.md §3.8); no network.

Gallery (``product_id`` = ``<asin>@<domain>``):

- G1: A1@amazon.com and A1@amazon.co.uk (one asin, two listings), A2@amazon.com
- G2: A3@amazon.com
- G3: A4@amazon.com
- G4: A5@amazon.com; G5: A6@amazon.com and A7@amazon.com; G6: A7@amazon.co.uk (so asin A7 lies in two groups)
- GR: AR@amazon.com, a reserved (warm-up) group
- G8: A8@amazon.com (never reviewed with a photo)
"""

from __future__ import annotations

import dataclasses
import io
import json
import threading
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
from PIL import Image

from benchmark.common.models import CatalogImage, Product
from benchmark.config import Config, load_config
from benchmark.datasets.layout import (
    CUSTOMER_MATCHES_DIR,
    CUSTOMER_RAW_DIR,
    prepared_path,
    raw_path,
)
from benchmark.io_csv import (
    ROLE_MEASURED,
    ROLE_WARMUP,
    write_catalog_images_csv,
    write_prepare_meta,
    write_products_jsonl,
    write_queries_csv,
)
from benchmark.providers.inference import HttpClient, ProviderError
from tests.fixture_files import FIXTURE_CONFIG

HOST = "https://images-na.ssl-images-amazon.com/images/I"

LISTINGS: dict[str, str] = {
    "A1@amazon.com": "G1", "A1@amazon.co.uk": "G1", "A2@amazon.com": "G1",
    "A3@amazon.com": "G2", "A4@amazon.com": "G3", "A5@amazon.com": "G4",
    "A6@amazon.com": "G5", "A7@amazon.com": "G5", "A7@amazon.co.uk": "G6",
    "AR@amazon.com": "GR", "A8@amazon.com": "G8",
}  # fmt: skip
RESERVED = ("GR",)


def link(name: str) -> str:
    return f"{HOST}/{name}.jpg"


def noise_jpeg(seed: int, size: tuple[int, int] = (64, 64)) -> bytes:
    """A deterministic noise picture: two different seeds give perceptual hashes far apart."""
    pixels = np.random.default_rng(seed).integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def halves_jpeg(width: int = 64, height: int = 32) -> bytes:
    """Left half red, right half blue."""
    image = Image.new("RGB", (width, height), (0, 0, 255))
    image.paste((255, 0, 0), (0, 0, width // 2, height))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


class FakeClient(HttpClient):
    """Answers ``get_bytes`` from a table of ``url -> bytes | HTTP status``; never touches the network."""

    def __init__(self, table: Mapping[str, bytes | int], log: list[str], lock: threading.Lock) -> None:
        self._table, self._log, self._lock = table, log, lock
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def get_bytes(self, url: str, *, timeout_s: float, headers=None, byte_range=None, provider: str = "download") -> bytes:  # type: ignore[no-untyped-def,override]
        with self._lock:
            self._log.append(url)
        answer = self._table[url]
        if isinstance(answer, int):
            raise ProviderError(provider, answer, url, "refused", error_code=f"http_{answer}")
        return answer


class CustomerWorld:
    """``data/`` below ``root`` with the prepared files a customer build reads and the matches it fetches from."""

    def __init__(self, root: Path) -> None:
        base = load_config(FIXTURE_CONFIG)
        self.config: Config = dataclasses.replace(base, paths=dataclasses.replace(base.paths, data_dir=root / "data"))
        self.raw = raw_path(self.config.paths.data_dir)
        self.prepared = prepared_path(self.config.paths.data_dir)
        self.customer_raw = self.raw / CUSTOMER_RAW_DIR
        self.requests: list[str] = []
        self._lock = threading.Lock()
        self.table: dict[str, bytes | int] = {}
        self.catalog: dict[str, bytes] = {}  # image_id -> bytes, one image per product
        self._write_prepared()

    # --- prepared files ---------------------------------------------------------------------

    def _write_prepared(self) -> None:
        products = []
        images = []
        for number, (product_id, group_id) in enumerate(sorted(LISTINGS.items())):
            image_id = f"img{number}"
            data = noise_jpeg(1000 + number)
            self.catalog[product_id] = data
            relative = f"catalog_small/{image_id}.jpg"
            (self.prepared / "catalog_small").mkdir(parents=True, exist_ok=True)
            (self.prepared / relative).write_bytes(data)
            products.append(
                Product(product_id, group_id, (), f"name {product_id}", None, "doc", False, {}, (image_id,))
            )
            images.append(CatalogImage(image_id, product_id, "small", relative, 64, 64, len(data), "0" * 128))
        write_products_jsonl(products, self.prepared)
        write_prepare_meta({"seed": self.config.seed}, self.prepared)
        write_catalog_images_csv((vars(image) for image in images), self.prepared)
        query = {
            "query_id": "mvr-0", "group_id": "GR", "product_id": "AR@amazon.com", "role": ROLE_WARMUP, "source_path": "x",
            "view_id": 1, "env_map": 1, "frame_index": None, "yaw_deg": None, "query_path": "queries/mvr/mvr-0.jpg",
            "width": 1, "height": 1, "bytes": 1, "sha512": "0" * 128,
        }  # fmt: skip
        write_queries_csv([query, {**query, "query_id": "mvr-1", "group_id": "G2", "role": ROLE_MEASURED}], "mvr", self.prepared)

    def prepared_snapshot(self) -> dict[str, bytes]:
        """Every file below ``data/prepared/`` by relative path, for the "no file of prepare changes" checks."""
        return {p.relative_to(self.prepared).as_posix(): p.read_bytes() for p in sorted(self.prepared.rglob("*")) if p.is_file()}

    # --- raw files --------------------------------------------------------------------------

    def write_matches(self, rows: list[dict[str, object]], name: str = "Office_Products.jsonl") -> None:
        directory = self.customer_raw / CUSTOMER_MATCHES_DIR
        directory.mkdir(parents=True, exist_ok=True)
        text = "".join(json.dumps({"category": name, "asin_match": True, "parent_match": False, **row}) + "\n" for row in rows)
        (directory / name).write_text(text, encoding="utf-8")

    def factory(self) -> Callable[[int], HttpClient]:
        def make(_number: int) -> HttpClient:
            return FakeClient(self.table, self.requests, self._lock)

        return make

    def serve(self, rows: list[dict[str, object]], default: bytes | int | None = None) -> None:
        """Write the matches and answer every link of them (with ``default``, or a distinct noise picture per link)."""
        self.write_matches(rows)
        for row in rows:
            for number, url in enumerate(row["urls"]):  # type: ignore[arg-type]
                self.table.setdefault(url, default if default is not None else noise_jpeg(5000 + len(self.table) + number))

    def candidates_text(self) -> str:
        return (self.customer_raw / "candidates.csv").read_text(encoding="utf-8")


def standard_rows() -> list[dict[str, object]]:
    """Reviews of the world: G1, G2, G3 have clean candidates; G4, G5, G6 hold the ambiguous cases; GR is reserved."""
    return [
        {"asin": "A1", "urls": [link("g1a"), link("g1b")]},
        {"asin": "A2", "urls": [link("g1b"), link("g1c")]},  # g1b: two asins, one group
        {"asin": "A3", "urls": [link("g2a")]},
        {"asin": "A4", "urls": [link("g3a"), link("shared34")]},
        {"asin": "A3", "urls": [link("shared34")]},  # shared34 belongs to G2 and G3: left out of both
        {"asin": "A5", "urls": [link("g4a")]},
        {"asin": "A7", "urls": [link("a7a")]},  # A7 lies in G5 and G6: its photos are ambiguous
        {"asin": "A6", "urls": [link("g5a")]},
        {"asin": "AR", "urls": [link("gra")]},  # reserved group
        {"asin": "UNKNOWN", "urls": [link("nobody")]},  # not a listing of the gallery
        {"asin": "A8", "urls": [link("g8a")], "asin_match": False},  # parent match only: does not count
    ]
