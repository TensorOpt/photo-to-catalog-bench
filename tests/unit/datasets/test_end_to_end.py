"""``bench data fetch`` then ``bench data prepare`` on the stub bucket, with no hand-written manifest (DESIGN.md §3.1, §3.7, §9.4).

Fetch writes ``data/raw/`` from a loopback stand-in for the bucket (``bucket.py``); prepare reads only that. The
tests check that what prepare makes of fetch's own output is what the synthetic world (``world.py``) says it
should be, and that prepare's output does not depend on ``PYTHONHASHSEED``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from benchmark.config import Config
from benchmark.datasets.abo import select_candidates_for_fetch
from benchmark.datasets.fetch import read_manifest, run_fetch
from benchmark.datasets.layout import MANIFEST_NAME, prepared_path, raw_path
from benchmark.datasets.prepare import run_prepare
from tests.unit.datasets.bucket import bucket_handler
from tests.unit.datasets.prepare_raw import (
    REPO_ROOT,
    make_config,
    prepared_dir,
    read_csv,
    read_products,
)
from tests.unit.datasets.world import (
    RenderRel,
    World,
    render_rel_path,
    zero_padded_rel_path,
)
from tests.unit.test_http_client import Harness

#: The spin set is on with the leak check off (the synthetic frames are all alike, so every one would be a leak).
SCENARIO = {"spin": {"max_queries": 4, "fetch_oversample": 2.0, "phash_max_distance": -1}}
SPELLINGS = {"canonical": render_rel_path, "zero-padded": zero_padded_rel_path}


@pytest.fixture
def harness(request: pytest.FixtureRequest) -> Iterator[Harness]:
    h = Harness("http", lambda: request.getfixturevalue("tls"))
    yield h
    h.close()


def fetched_and_prepared(harness: Harness, tmp_path: Path, render_rel: RenderRel) -> tuple[Config, dict[str, object]]:
    """``run_fetch`` against the stub bucket, then ``run_prepare`` on what it left in ``data/raw/``."""
    server = harness.server(bucket_handler(World.build(render_rel).files))
    config = make_config(tmp_path, **SCENARIO)
    config = dataclasses.replace(
        config,
        dataset=dataclasses.replace(config.dataset, s3_base_url=server.url("")),
        http=dataclasses.replace(config.http, fetch_workers=3),
    )
    run_fetch(config, allow_large_fetch=False, client_factory=lambda _n: harness.client())
    return config, dict(run_prepare(config))


@pytest.mark.parametrize("spelling", sorted(SPELLINGS))
def test_prepare_turns_what_fetch_left_into_the_expected_products_queries_and_groups(
    harness: Harness, tmp_path: Path, spelling: str
) -> None:
    config, meta = fetched_and_prepared(harness, tmp_path, SPELLINGS[spelling])
    raw, out = raw_path(config.paths.data_dir), prepared_dir(config)

    # products: every listing with an English name and a valid small image, none that spans two MVR groups (world.py)
    expected_products = {f"A{n}@amazon.com" for n in (1, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 19)}
    assert {p["product_id"] for p in read_products(config)} == expected_products
    exclusions = {(r["entity"], r["id"]): r["reason"] for r in read_csv(out / "exclusions.csv")}
    assert exclusions == {
        ("product", "A2@amazon.com"): "no_english_item_name",
        ("product", "A6@amazon.com"): "two_mvr_groups",
        ("product", "A15@amazon.com"): "no_valid_image",
        ("image", "i_c1"): "invalid",
        ("image", "i_g1"): "invalid",
        ("group", "G4"): "no_query_listing",  # its only listing's render is not in the archive
        ("render", "A16@amazon.com"): "absent",
    }

    # relevance groups: the MVR groups, the one shared turntable, one singleton group per other product
    groups: dict[str, set[str]] = {}
    for row in read_csv(out / "groups.csv"):
        groups.setdefault(row["group_id"], set()).add(row["product_id"])
    assert {g: ps for g, ps in groups.items() if not g.startswith("single-")} == {
        "G1": {"A1@amazon.com", "A18@amazon.com"},
        "G2": {"A3@amazon.com", "A4@amazon.com"},
        "G3": {"A5@amazon.com", "A19@amazon.com"},
        "G4": {"A16@amazon.com"},
        "turntable-5f000000": {"A7@amazon.com", "A8@amazon.com"},
    }
    assert {g: next(iter(ps)) for g, ps in groups.items() if g.startswith("single-")} == {
        f"single-A{n}@amazon.com": f"A{n}@amazon.com" for n in (9, 10, 11, 12, 13, 14)
    }

    # MVR queries: one per usable group, the render fetch chose for the group's query listing, as the file fetch wrote it
    selection = select_candidates_for_fetch(raw, config)
    chosen = {obj.product_id: obj for obj in selection.renders}
    queries = {q["group_id"]: q for q in read_csv(out / "queries_mvr.csv")}
    assert {g: q["product_id"] for g, q in queries.items()} == {"G1": "A1@amazon.com", "G2": "A3@amazon.com", "G3": "A5@amazon.com"}
    for query in queries.values():
        render = chosen[query["product_id"]]
        assert (query["source_path"], int(query["view_id"]), int(query["env_map"])) == (render.dest, render.view_id, render.env_map)
        assert (raw / render.dest).is_file() and query["role"] == "measured"
        data = (out / query["query_path"]).read_bytes()
        assert hashlib.sha512(data).hexdigest() == query["sha512"] and len(data) == int(query["bytes"])
    if spelling == "zero-padded":
        assert all("/00/render_0" in q["source_path"] for q in queries.values())

    # spin queries: frames fetch downloaded, recorded ok in its manifest
    manifest = read_manifest(raw / MANIFEST_NAME)
    spin_queries = read_csv(out / "queries_spin.csv")
    assert len(spin_queries) == 4
    for query in spin_queries:
        row = manifest[query["source_path"]]
        assert row["kind"] == "spin_frame" and row["status"] == "ok" and row["frame_index"] == query["frame_index"]
        assert {p for g, ps in groups.items() if g == query["group_id"] for p in ps} >= {query["product_id"]}

    assert meta["mvr_groups"] == {"with_renders_by_split": {"test": 1, "train": 2, "val": 1}, "usable": 3, "reserved": 0, "measured": 3}
    assert meta["counts"]["gallery_products"] == len(expected_products)  # type: ignore[index]


def tree_digests(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}


_PREPARE_SCRIPT = """
import json, sys
from pathlib import Path
from benchmark.datasets.prepare import run_prepare
from tests.unit.datasets.prepare_raw import make_config
run_prepare(make_config(Path(sys.argv[1]), **json.loads(sys.argv[2])))
"""


def prepare_in_a_fresh_process(tmp_path: Path, hash_seed: str) -> dict[str, str]:
    """Run ``run_prepare`` in its own interpreter on a copy of the fetched raw tree; digests of everything it wrote."""
    env = {**os.environ, "PYTHONHASHSEED": hash_seed}
    proc = subprocess.run(
        [sys.executable, "-c", _PREPARE_SCRIPT, str(tmp_path), json.dumps(SCENARIO)],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    return tree_digests(prepared_path(tmp_path / "data"))


def test_prepare_in_two_processes_with_different_hash_seeds_writes_a_byte_identical_tree(
    harness: Harness, tmp_path: Path
) -> None:
    config, _meta = fetched_and_prepared(harness, tmp_path / "fetched", render_rel_path)
    in_process = tree_digests(prepared_dir(config))
    assert len(in_process) > 20  # products, queries, catalog images, meta
    trees: list[dict[str, str]] = []
    for hash_seed in ("1", "98765"):
        copy = tmp_path / f"run-{hash_seed}"
        shutil.copytree(raw_path(config.paths.data_dir), raw_path(copy / "data"))
        trees.append(prepare_in_a_fresh_process(copy, hash_seed))
    assert trees[0] == trees[1] == in_process
