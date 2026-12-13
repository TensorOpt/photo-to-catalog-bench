"""The one checked index loader (DESIGN.md §4.8, §9.4 `index`)."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from benchmark.common.cache import DiskCache
from benchmark.index import (
    BuildPlan,
    IndexIntegrityError,
    IndexSettings,
    build_index,
    expected_settings,
    file_sha256,
    load_index,
    plan_build,
)
from benchmark.io_csv import INDEX_FILE_NAME, INDEX_MAP_NAME, INDEX_META_NAME
from benchmark.search import ExactSearcher
from tests.unit.index_world import (
    FakeClock,
    build_prepared,
    image_embedder,
    load_world_config,
    load_world_prices,
    product_id,
    text_embedder,
)

N = 8


@pytest.fixture
def cache(tmp_path: Path) -> Iterator[DiskCache]:
    store = DiskCache(tmp_path / "cache" / "cache.sqlite")
    yield store
    store.close()


@pytest.fixture
def built(tmp_path: Path, cache: DiskCache) -> BuildPlan:
    build_prepared(tmp_path, n_products=N)
    plan = plan_build(load_world_config(tmp_path), load_world_prices(tmp_path), index="text", gallery="full")
    embedder, _ = text_embedder(cache)
    build_index(plan, embedder, confirm_cost=True, clock=FakeClock())
    return plan


def edit_meta(plan: BuildPlan, change: Callable[[dict[str, Any]], None]) -> None:
    path = plan.directory / INDEX_META_NAME
    meta = json.loads(path.read_text())
    change(meta)
    path.write_text(json.dumps(meta))


def test_a_matching_index_loads_with_its_map_aligned_to_the_rows(built: BuildPlan) -> None:
    loaded = load_index(built.directory, built.settings)
    assert loaded.index.ntotal == N == loaded.meta["n_rows"] and loaded.index.d == built.settings.dimension
    assert loaded.entry_ids == [product_id(i) for i in range(N)] == loaded.product_ids
    assert loaded.meta["index_id"] == built.settings.index_id


def test_a_loaded_index_searches_exactly(built: BuildPlan) -> None:
    loaded = load_index(built.directory, built.settings)
    vector = loaded.index.reconstruct(3)
    top = ExactSearcher(loaded.index, loaded.entry_ids, overfetch=4).search(np.asarray(vector), top_k=3)
    assert top[0].doc_id == product_id(3)


def test_the_stored_hashes_are_those_of_the_files(built: BuildPlan) -> None:
    meta = json.loads((built.directory / INDEX_META_NAME).read_text())
    assert meta["index_sha256"] == file_sha256(built.directory / INDEX_FILE_NAME)
    assert meta["map_sha256"] == file_sha256(built.directory / INDEX_MAP_NAME)


def test_a_missing_directory_or_metadata_is_refused(built: BuildPlan, tmp_path: Path) -> None:
    with pytest.raises(IndexIntegrityError, match="index_meta.json"):
        load_index(tmp_path / "nowhere", built.settings)
    (built.directory / INDEX_META_NAME).unlink()
    with pytest.raises(IndexIntegrityError, match="index_meta.json"):
        load_index(built.directory, built.settings)


def test_unreadable_metadata_is_refused(built: BuildPlan) -> None:
    (built.directory / INDEX_META_NAME).write_text("{not json")
    with pytest.raises(IndexIntegrityError, match="index_meta.json"):
        load_index(built.directory, built.settings)


@pytest.mark.parametrize("name", [INDEX_FILE_NAME, INDEX_MAP_NAME])
def test_a_missing_file_is_refused(built: BuildPlan, name: str) -> None:
    (built.directory / name).unlink()
    with pytest.raises(IndexIntegrityError, match=name.replace(".", r"\.")):
        load_index(built.directory, built.settings)


def test_a_changed_map_is_refused(built: BuildPlan) -> None:
    path = built.directory / INDEX_MAP_NAME
    path.write_text(path.read_text().replace(product_id(2), product_id(7), 1))
    with pytest.raises(IndexIntegrityError, match=INDEX_MAP_NAME):
        load_index(built.directory, built.settings)


def test_a_changed_index_file_is_refused(built: BuildPlan) -> None:
    with (built.directory / INDEX_FILE_NAME).open("r+b") as handle:
        handle.seek(-4, 2)
        handle.write(b"\x01\x02\x03\x04")
    with pytest.raises(IndexIntegrityError, match=INDEX_FILE_NAME):
        load_index(built.directory, built.settings)


def test_a_row_count_that_disagrees_with_the_metadata_is_refused(built: BuildPlan) -> None:
    edit_meta(built, lambda meta: meta.update(n_rows=N + 1))
    with pytest.raises(IndexIntegrityError, match="n_rows|row count"):
        load_index(built.directory, built.settings)


def test_a_map_with_another_row_count_than_the_index_is_refused_even_with_a_matching_hash(built: BuildPlan) -> None:
    path = built.directory / INDEX_MAP_NAME
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n")
    edit_meta(built, lambda meta: meta.update(map_sha256=file_sha256(path)))
    with pytest.raises(IndexIntegrityError, match="row count|rows"):
        load_index(built.directory, built.settings)


def test_a_map_with_a_wrong_header_or_row_order_is_refused(built: BuildPlan) -> None:
    path = built.directory / INDEX_MAP_NAME
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], lines[2], lines[1], *lines[3:]]) + "\n")
    edit_meta(built, lambda meta: meta.update(map_sha256=file_sha256(path)))
    with pytest.raises(IndexIntegrityError, match="row_idx"):
        load_index(built.directory, built.settings)
    path.write_text("\n".join(["a,b,c", *lines[1:]]) + "\n")
    edit_meta(built, lambda meta: meta.update(map_sha256=file_sha256(path)))
    with pytest.raises(IndexIntegrityError, match="header"):
        load_index(built.directory, built.settings)


@pytest.mark.parametrize(
    ("change", "name"),
    [
        ({"model_id": "embed-v6"}, "model_id"),
        ({"model_revision": "abc"}, "model_revision"),
        ({"dimension": 1536}, "dimension"),
        ({"input_type": "search_query"}, "input_type"),
        ({"preprocess": {"mode": "pad", "size": 224, "pad_rgb": [255, 255, 255], "resample": 3}}, "preprocess"),
        ({"gallery": "small-mvr"}, "gallery"),
        ({"doc_char_cap": 1000}, "doc_char_cap"),
        ({"doc_template_sha256": "00" * 32}, "doc_template_sha256"),
        ({"gallery_data_sha256": "11" * 32}, "gallery_data_sha256"),
    ],
)
def test_expected_settings_that_differ_are_refused_by_name(built: BuildPlan, change: dict[str, Any], name: str) -> None:
    other = replace(built.settings, **change)
    with pytest.raises(IndexIntegrityError, match=name):
        load_index(built.directory, other)


def test_the_metadata_of_another_index_kind_is_refused(built: BuildPlan, tmp_path: Path, cache: DiskCache) -> None:
    image_plan = plan_build(load_world_config(tmp_path), load_world_prices(tmp_path), index="image", gallery="full")
    with pytest.raises(IndexIntegrityError, match="index"):
        load_index(built.directory, image_plan.settings)


def test_a_stale_index_after_prepare_with_another_seed_is_refused(built: BuildPlan, tmp_path: Path) -> None:
    """Prepare again with another seed (other documents): the expected settings, and so the directory, change."""
    config = load_world_config(tmp_path)
    new_prepared = build_prepared(tmp_path / "reprepared", n_products=N, salt="-seed2")
    expected: IndexSettings = expected_settings(config, new_prepared, index="text", gallery="full")
    assert expected.cfg8 != built.settings.cfg8
    assert not (config.paths.index_dir / expected.index_id).exists()  # run finds no index for the new data
    with pytest.raises(IndexIntegrityError, match="gallery_data_sha256"):
        load_index(built.directory, expected)  # and the old one is refused even when pointed at


def test_an_image_index_loads_with_its_image_ids(tmp_path: Path, cache: DiskCache) -> None:
    build_prepared(tmp_path, n_products=3)
    plan = plan_build(load_world_config(tmp_path), load_world_prices(tmp_path), index="image", gallery="full")
    embedder, _ = image_embedder(cache)
    build_index(plan, embedder, confirm_cost=True, clock=FakeClock())
    loaded = load_index(plan.directory, plan.settings)
    assert loaded.entry_ids == ["img0a", "img0b", "img1a", "img1b", "img2a", "img2b"]
    assert loaded.product_ids == [product_id(0)] * 2 + [product_id(1)] * 2 + [product_id(2)] * 2


def replace_index_file(plan: BuildPlan, n_rows: int, dimension: int) -> None:
    """Swap in a FAISS index of another shape and record its SHA-256, as a consistent but wrong rebuild would."""
    import faiss

    index = faiss.IndexFlatIP(dimension)
    index.add(np.ones((n_rows, dimension), dtype=np.float32))
    path = plan.directory / INDEX_FILE_NAME
    faiss.write_index(index, str(path))
    edit_meta(plan, lambda meta: meta.update(index_sha256=file_sha256(path)))


def test_an_index_file_with_fewer_rows_than_the_map_is_refused_though_its_hash_matches(built: BuildPlan) -> None:
    replace_index_file(built, n_rows=N - 3, dimension=built.settings.dimension)
    with pytest.raises(IndexIntegrityError, match="row count"):
        load_index(built.directory, built.settings)


def test_an_index_file_of_another_dimension_is_refused_though_its_hash_matches(built: BuildPlan) -> None:
    replace_index_file(built, n_rows=N, dimension=built.settings.dimension + 1)
    with pytest.raises(IndexIntegrityError, match="dimension"):
        load_index(built.directory, built.settings)
