"""A tiny prepared tree and fake Cohere servers for the verify command tests (no network, DESIGN.md §9.4)."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.common.models import Product, sha512_hex
from benchmark.io_csv import write_prepare_meta, write_products_jsonl, write_queries_csv
from tests.fixture_files import FIXTURE_CONFIG
from tests.unit.test_cohere_connectors import FakeHttp

DIM = 8
DOC_CAP_CHARS = 2000
DOC_CAP_BYTES = 4096
N_GROUPS = 30
IMAGE_PREFIX = b"IMG:"
DATA_URL_PREFIX = "data:image/jpeg;base64,"


def product_id(index: int) -> str:
    return f"P{index:03d}@amazon.com"


def doc_text(pid: str) -> str:
    return f"document of {pid}"


def build_prepared(
    root: Path,
    *,
    n_products: int = 60,
    n_measured: int = 25,
    max_doc_text_bytes: int = 400,
    doc_char_cap: int = DOC_CAP_CHARS,
    doc_byte_cap: int = DOC_CAP_BYTES,
    corrupt_image_of: str | None = None,
    with_meta: bool = True,
) -> Path:
    """``root/prepared`` with products (two per group), measured and smoke queries and their images."""
    prepared = root / "prepared"
    prepared.mkdir(parents=True)
    products = [
        Product(
            product_id=product_id(i),
            group_id=f"G{i // 2:03d}",
            small_galleries=(),
            item_name=f"item name {i}",
            product_type=None,
            doc_text=doc_text(product_id(i)),
            doc_capped=False,
            lang_tags={},
            image_ids=(f"img{i}",),
        )
        for i in range(n_products)
    ]
    write_products_jsonl(products, prepared)
    rows = []
    for i in range(n_measured + 2):
        pid = product_id(2 * i)  # one query per group, from the first listing of the group
        query_id = f"mvr-{i:016x}"
        relative = f"queries/mvr/{query_id}.jpg"
        data = IMAGE_PREFIX + pid.encode()
        (prepared / relative).parent.mkdir(parents=True, exist_ok=True)
        (prepared / relative).write_bytes(b"corrupt" if pid == corrupt_image_of else data)
        rows.append(
            {
                "query_id": query_id, "group_id": f"G{i:03d}", "product_id": pid,
                "role": "measured" if i < n_measured else "smoke", "source_path": "x", "view_id": "v",
                "env_map": "e", "frame_index": None, "yaw_deg": None, "query_path": relative,
                "width": 1, "height": 1, "bytes": len(data), "sha512": sha512_hex(data),
            }
        )  # fmt: skip
    write_queries_csv(rows, "mvr", prepared)
    if with_meta:
        write_prepare_meta(
            {
                "seed": 1,
                "settings": {"doc_char_cap": doc_char_cap, "doc_byte_cap": doc_byte_cap},
                "max_doc_text_bytes": max_doc_text_bytes,
            },
            prepared,
        )
    return prepared


def _vec(key: str) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
    return np.random.default_rng(seed).normal(size=DIM)


def fake_embed_server(*, aligned: bool = True, dimension_key: str | None = None) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    """Texts embed to a random vector of their own; an image ``IMG:<pid>`` embeds like ``pid``'s document when
    ``aligned`` and like an unrelated text otherwise."""

    def responder(payload: Mapping[str, Any]) -> dict[str, Any]:
        if "images" in payload:
            vectors = []
            for url in payload["images"]:
                pid = base64.b64decode(url.removeprefix(DATA_URL_PREFIX)).removeprefix(IMAGE_PREFIX).decode()
                vectors.append(_vec(doc_text(pid)) if aligned else _vec("unrelated " + pid))
            billed = {"image_tokens": 100 * len(vectors)}
        else:
            vectors = [_vec(text) for text in payload["texts"]]
            billed = {"input_tokens": 10 * len(vectors)}
        return {"embeddings": {"float": [v.tolist() for v in vectors]}, "meta": {"billed_units": billed}}

    return responder


def fake_rerank_server(
    *, noise: float = 0.0, dependence: float = 0.0, position: float = 0.0, seed: int = 0
) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    """Scores are a fixed function of (query, document). ``noise`` adds a fresh random error to every score of a
    request; ``dependence`` shifts every score by ``dependence`` times the request's document count; ``position`` shifts the score of the i-th document of a request by ``position * i``."""
    rng = np.random.default_rng(seed)

    def responder(payload: Mapping[str, Any]) -> dict[str, Any]:
        docs = payload["documents"]
        results = []
        for index, doc in enumerate(docs):
            base = float(_vec(payload["query"] + "|" + doc)[0]) / 10
            score = base + float(rng.normal(scale=noise)) + dependence * len(docs) + position * index
            results.append({"index": index, "relevance_score": score})
        results.sort(key=lambda item: -item["relevance_score"])  # the API returns them best first
        return {"results": results, "meta": {"billed_units": {"search_units": 1, "input_tokens": 50 * len(docs)}}}

    return responder


def make_fake_http(responder: Callable[[Mapping[str, Any]], dict[str, Any]]) -> FakeHttp:
    return FakeHttp(responder)


def write_config(root: Path) -> Path:
    """The repository ``config.yaml`` with ``data_dir`` set to ``root`` (so ``root/prepared`` is read) and every
    other directory below ``root``."""
    text = FIXTURE_CONFIG.read_text()
    values = {
        "data_dir": str(root),
        "index_dir": str(root / "indexes"),
        "runs_dir": str(root / "runs"),
        "cache_file": str(root / "cache" / "cache.sqlite"),
        "logs_dir": str(root / "logs"),
        "verify_dir": str(root / "verify"),
    }
    for key, value in values.items():
        text, count = re.subn(rf"^(  {key}: )\S+", lambda m, v=value: m.group(1) + v, text, count=1, flags=re.MULTILINE)
        assert count == 1, key
    path = root / "config.yaml"
    path.write_text(text)
    return path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())
