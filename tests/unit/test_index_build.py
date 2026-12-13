"""``index build``: probe, build, logs, metadata and costs with stubbed embedders (DESIGN.md §4.8, §5.5, §9.4 `index`)."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from benchmark.common.cache import CacheMode, CachingEmbedder, DiskCache
from benchmark.common.determinism import derive_rng
from benchmark.common.models import sha512_hex
from benchmark.datasets.prepared import PreparedDataError
from benchmark.index import (
    PROBE_SAMPLE_PURPOSE,
    PROBE_SAMPLE_SIZE,
    BuildPlan,
    IndexBuildError,
    IndexIntegrityError,
    bind_embedder,
    build_index,
    expected_settings,
    load_index,
    plan_build,
)
from benchmark.io_csv import (
    BUILD_LOG_NAME,
    INDEX_FILE_NAME,
    INDEX_MAP_NAME,
    INDEX_META_NAME,
    PROBE_LOG_NAME,
)
from tests.unit.index_world import (
    DIM,
    FakeClock,
    TextStub,
    build_prepared,
    image_bytes,
    image_embedder,
    load_world_config,
    load_world_prices,
    product_id,
    text_embedder,
)
from tests.unit.test_cache import call_meta, embed_scope

ABS_TOL = 1e-6
TOKENS_PER_TEXT = 10  # StubEmbedder
TOKENS_PER_IMAGE = 100  # StubImageEmbedder
PRICE_TEXT = 2.0
PRICE_IMAGE = 4.0
FINAL_FILES = {INDEX_FILE_NAME, INDEX_MAP_NAME, INDEX_META_NAME}
LOG_KEYS = {
    "session", "started_at", "finished_at", "batch_index", "attempt", "namespace", "n_items", "item_keys", "status",
    "error_code", "ms", "usage",
}  # fmt: skip


@pytest.fixture
def cache(tmp_path: Path) -> Iterator[DiskCache]:
    store = DiskCache(tmp_path / "cache" / "cache.sqlite")
    yield store
    store.close()


def make_plan(root: Path, *, index: str = "text", gallery: str = "full", **prepared: Any) -> BuildPlan:
    build_prepared(root, **prepared)
    return plan_build(load_world_config(root), load_world_prices(root), index=index, gallery=gallery)


def read_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def meta_of(plan: BuildPlan) -> dict[str, Any]:
    return json.loads((plan.directory / INDEX_META_NAME).read_text())  # type: ignore[no-any-return]


def final_files(plan: BuildPlan) -> set[str]:
    return {path.name for path in plan.directory.iterdir()} & FINAL_FILES if plan.directory.exists() else set()


def test_probe_size_and_purpose_are_the_documented_ones() -> None:
    assert PROBE_SAMPLE_SIZE == 100
    assert PROBE_SAMPLE_PURPOSE == "index_probe_sample"


# --- the cost probe ------------------------------------------------------------------------------------------------------


def probe_plan(tmp_path: Path, n_products: int = 130) -> BuildPlan:
    return make_plan(tmp_path, n_products=n_products, n_small_mvr=n_products)


def test_a_probe_embeds_100_seeded_items_logs_them_and_writes_only_the_probe_log(tmp_path: Path, cache: DiskCache) -> None:
    plan = probe_plan(tmp_path)
    embedder, inner = text_embedder(cache, batch_limit=50)
    result = build_index(plan, embedder, confirm_cost=False, clock=FakeClock())
    assert result.status == "probed" and result.meta is None
    assert {name for path in plan.directory.iterdir() for name in [path.name]} == {PROBE_LOG_NAME}
    sent = [text for batch in inner.sent for text in batch]
    assert len(sent) == len(set(sent)) == PROBE_SAMPLE_SIZE
    # the sample is the one derive_rng draws over the gallery's unique rows in row order
    picks = sorted(derive_rng(plan.seed, PROBE_SAMPLE_PURPOSE, plan.settings.index_id).choice(130, size=100, replace=False).tolist())
    assert sorted(sent) == sorted(f"document {i}" for i in picks)
    lines = read_lines(plan.directory / PROBE_LOG_NAME)
    assert [line["n_items"] for line in lines] == [50, 50] and {line["session"] for line in lines} == {0}
    assert all(line["status"] == "ok" for line in lines)


def test_the_estimate_is_the_probe_average_times_the_unique_items_and_the_price(tmp_path: Path, cache: DiskCache) -> None:
    plan = probe_plan(tmp_path)
    embedder, _ = text_embedder(cache, batch_limit=50)
    estimate = build_index(plan, embedder, confirm_cost=False, clock=FakeClock()).estimate
    assert estimate is not None
    assert estimate.n_probe_items == 100 and estimate.n_unique_keys == 130
    assert math.isclose(estimate.probe_tokens, 100 * TOKENS_PER_TEXT, abs_tol=ABS_TOL)
    assert math.isclose(estimate.estimated_tokens, 130 * TOKENS_PER_TEXT, abs_tol=ABS_TOL)
    assert math.isclose(estimate.estimated_cost, 130 * TOKENS_PER_TEXT / 1e6 * PRICE_TEXT, abs_tol=1e-9)


def test_a_probe_of_a_small_gallery_samples_every_item(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=8)
    embedder, inner = text_embedder(cache)
    estimate = build_index(plan, embedder, confirm_cost=False, clock=FakeClock()).estimate
    assert estimate is not None and estimate.n_probe_items == 8 == estimate.n_unique_keys
    assert sum(len(batch) for batch in inner.sent) == 8


def test_a_second_probe_makes_no_call_and_gives_the_same_estimate(tmp_path: Path, cache: DiskCache) -> None:
    plan = probe_plan(tmp_path)
    embedder, inner = text_embedder(cache, batch_limit=50)
    first = build_index(plan, embedder, confirm_cost=False, clock=FakeClock()).estimate
    calls_before = len(inner.sent)
    log_before = (plan.directory / PROBE_LOG_NAME).read_text()
    second = build_index(plan, embedder, confirm_cost=False, clock=FakeClock()).estimate
    assert len(inner.sent) == calls_before
    assert second == first
    assert (plan.directory / PROBE_LOG_NAME).read_text() == log_before


def test_a_probe_with_a_prefilled_cache_estimates_from_the_stored_usage_without_a_log(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=8)
    prefill, _ = text_embedder(cache, batch_limit=4)
    prefill.embed([f"document {i}" for i in range(8)])
    embedder, inner = text_embedder(cache)
    estimate = build_index(plan, embedder, confirm_cost=False, clock=FakeClock()).estimate
    assert inner.sent == [] and not plan.directory.exists()  # nothing was called, so nothing is logged
    assert estimate is not None and math.isclose(estimate.probe_tokens, 8 * TOKENS_PER_TEXT, abs_tol=ABS_TOL)


def test_the_probe_sample_follows_the_seed(tmp_path: Path, cache: DiskCache) -> None:
    plan = probe_plan(tmp_path)
    embedder, inner = text_embedder(cache, batch_limit=100)
    build_index(plan, embedder, confirm_cost=False, clock=FakeClock())
    other = replace(plan, seed=plan.seed + 1)
    with closing(DiskCache(tmp_path / "other.sqlite")) as as_other:
        embedder2, inner2 = text_embedder(as_other, batch_limit=100)
        build_index(replace(other, directory=tmp_path / "elsewhere"), embedder2, confirm_cost=False, clock=FakeClock())
    assert sorted(inner.sent[0]) != sorted(inner2.sent[0])


def test_a_build_after_a_probe_finds_the_probe_items_in_the_cache_and_does_not_count_them_twice(
    tmp_path: Path, cache: DiskCache
) -> None:
    plan = probe_plan(tmp_path)
    embedder, inner = text_embedder(cache, batch_limit=50)
    build_index(plan, embedder, confirm_cost=False, clock=FakeClock())
    sent_by_probe = sum(len(batch) for batch in inner.sent)
    meta = build_index(plan, embedder, confirm_cost=True, clock=FakeClock()).meta
    assert meta is not None
    assert sum(len(batch) for batch in inner.sent) == 130  # only the 30 missing items were sent by the build
    assert sent_by_probe == 100
    build_lines = read_lines(plan.directory / BUILD_LOG_NAME)
    n_probe_calls = len(read_lines(plan.directory / PROBE_LOG_NAME))
    assert n_probe_calls == 2 and sum(line["n_items"] for line in build_lines) == 30
    assert meta["paid_usage"]["n_calls"] == n_probe_calls + len(build_lines)
    assert math.isclose(meta["paid_usage"]["tokens"], 130 * TOKENS_PER_TEXT, abs_tol=ABS_TOL)
    assert meta["from_scratch_usage"]["n_items_by_batch_share"] == 0  # probe items are in the logs: not counted again
    assert math.isclose(meta["from_scratch_usage"]["tokens"], 130 * TOKENS_PER_TEXT, abs_tol=ABS_TOL)
    assert {line["session"] for line in build_lines} == {1}  # probe and build share the counter


# --- a full build ---------------------------------------------------------------------------------------------------------


def test_a_build_writes_the_index_the_map_and_the_metadata_last(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=8)
    embedder, inner = text_embedder(cache)
    clock = FakeClock()
    result = build_index(plan, embedder, confirm_cost=True, clock=clock)
    assert result.status == "built" and result.directory == plan.directory
    assert {path.name for path in plan.directory.iterdir()} == FINAL_FILES | {BUILD_LOG_NAME}
    meta = meta_of(plan)
    assert result.meta == meta
    wall = meta.pop("wall_s_total")
    from_scratch = meta.pop("from_scratch_usage")
    assert math.isclose(wall, 0.0, abs_tol=ABS_TOL)
    assert math.isclose(from_scratch.pop("tokens"), 80.0, abs_tol=ABS_TOL)
    assert from_scratch == {"gpu_seconds": None, "n_items_by_batch_share": 0}
    assert meta == {
        **plan.settings.as_meta_fields(),
        "index_id": plan.settings.index_id,
        "n_rows": 8, "n_unique_keys": 8, "n_duplicate_rows": 0,
        "index_sha256": meta["index_sha256"], "map_sha256": meta["map_sha256"], "built_at": "2026-12-14T10:22:29Z",
        "paid_usage": {"tokens": 80, "gpu_seconds": None, "n_calls": 3}, "has_cache_hits": False,
    }  # fmt: skip
    assert [len(batch) for batch in inner.sent] == [3, 3, 2]
    loaded = load_index(plan.directory, plan.settings)
    assert loaded.entry_ids == [product_id(i) for i in range(8)] == loaded.product_ids
    assert (plan.directory / INDEX_MAP_NAME).read_text().splitlines()[:2] == ["row_idx,entry_id,product_id", f"0,{product_id(0)},{product_id(0)}"]


def test_vectors_are_l2_normalised_before_indexing_and_row_aligned(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=5)
    embedder, _ = text_embedder(cache)
    build_index(plan, embedder, confirm_cost=True, clock=FakeClock())
    loaded = load_index(plan.directory, plan.settings)
    stored = loaded.index.reconstruct_n(0, 5)
    assert np.allclose(np.linalg.norm(stored, axis=1), 1.0, rtol=0.0, atol=1e-6)
    raw = np.asarray(TextStub().embed_documents([f"document {i}" for i in range(5)]), dtype=np.float32)
    assert np.allclose(stored, raw / np.linalg.norm(raw, axis=1, keepdims=True), rtol=0.0, atol=1e-6)


def test_the_log_lines_have_the_documented_schema(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=7)
    embedder, _ = text_embedder(cache, clock=(clock := FakeClock()), seconds=2.2)
    build_index(plan, embedder, confirm_cost=True, clock=clock)
    lines = read_lines(plan.directory / BUILD_LOG_NAME)
    assert [line["batch_index"] for line in lines] == [0, 1, 2]
    for line in lines:
        assert set(line) == LOG_KEYS
        assert (line["session"], line["attempt"], line["status"], line["error_code"]) == (0, 1, "ok", None)
        assert line["namespace"] == "embed_text/embed-v5.0-pro" and len(line["item_keys"]) == line["n_items"]
        assert math.isclose(line["ms"], 12.5, abs_tol=ABS_TOL)
        assert line["usage"] == {"input_tokens": TOKENS_PER_TEXT * line["n_items"]}
        assert line["started_at"].endswith("Z") and "." in line["started_at"]
    assert lines[0]["started_at"] == "2026-12-14T10:22:29.112Z" and lines[0]["finished_at"] == "2026-12-14T10:22:31.312Z"
    assert lines[1]["started_at"] == lines[0]["finished_at"]
    assert lines[0]["item_keys"] == sorted(set(lines[0]["item_keys"]), key=lines[0]["item_keys"].index)  # unique, in order


def test_a_call_that_needed_a_retry_logs_its_failed_attempt_and_pays_once(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=3)
    embedder, _ = text_embedder(cache, retried=True)
    meta = build_index(plan, embedder, confirm_cost=True, clock=FakeClock()).meta
    lines = read_lines(plan.directory / BUILD_LOG_NAME)
    assert [(line["attempt"], line["status"], line["error_code"]) for line in lines] == [
        (1, "error", "http_503"),
        (2, "ok", None),
    ]
    assert math.isclose(lines[0]["ms"], 5.0, abs_tol=ABS_TOL) and math.isclose(lines[1]["ms"], 12.5, abs_tol=ABS_TOL)
    assert lines[0]["usage"] is None and lines[0]["item_keys"] == lines[1]["item_keys"]
    assert meta is not None and meta["paid_usage"] == {"tokens": 30, "gpu_seconds": None, "n_calls": 1}


def test_duplicate_documents_are_embedded_and_counted_once(tmp_path: Path, cache: DiskCache) -> None:
    same = {product_id(i): "shared text" for i in (1, 3, 5)}
    plan = make_plan(tmp_path, n_products=6, texts=same)
    embedder, inner = text_embedder(cache)
    meta = build_index(plan, embedder, confirm_cost=True, clock=FakeClock()).meta
    assert meta is not None
    assert (meta["n_rows"], meta["n_unique_keys"], meta["n_duplicate_rows"]) == (6, 4, 2)
    assert sorted(text for batch in inner.sent for text in batch) == sorted(["document 0", "document 2", "document 4", "shared text"])
    assert meta["paid_usage"]["tokens"] == 4 * TOKENS_PER_TEXT
    loaded = load_index(plan.directory, plan.settings)
    vectors = loaded.index.reconstruct_n(0, 6)
    assert np.allclose(vectors[1], vectors[3], rtol=0.0, atol=ABS_TOL) and np.allclose(vectors[3], vectors[5], rtol=0.0, atol=ABS_TOL)
    assert loaded.entry_ids == [product_id(i) for i in range(6)]  # every product keeps its own row


def test_a_fresh_build_and_a_fully_cached_rebuild_report_the_same_from_scratch_figure(tmp_path: Path, cache: DiskCache) -> None:
    same = {product_id(i): "shared text" for i in (1, 3, 5)}
    plan = make_plan(tmp_path, n_products=6, texts=same)
    embedder, _ = text_embedder(cache)
    fresh = build_index(plan, embedder, confirm_cost=True, clock=FakeClock()).meta
    rebuilt_plan = replace(plan, directory=tmp_path / "rebuilt")
    rebuilt_embedder, rebuilt_inner = text_embedder(cache)
    rebuilt = build_index(rebuilt_plan, rebuilt_embedder, confirm_cost=True, clock=FakeClock()).meta
    assert fresh is not None and rebuilt is not None
    assert rebuilt_inner.sent == []
    assert math.isclose(rebuilt["from_scratch_usage"]["tokens"], fresh["from_scratch_usage"]["tokens"], abs_tol=ABS_TOL)
    assert rebuilt["n_unique_keys"] == fresh["n_unique_keys"] == 4 and rebuilt["n_duplicate_rows"] == 2


# --- costs: paid and from scratch -------------------------------------------------------------------------------------


def test_a_fully_cached_build_prices_from_scratch_by_batch_shares_with_no_call(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=8)
    prefill, _ = text_embedder(cache, batch_limit=4)  # batches of 4 items with 40 tokens: 10 per item
    prefill.embed([f"document {i}" for i in range(8)])
    embedder, inner = text_embedder(cache)
    meta = build_index(plan, embedder, confirm_cost=True, clock=FakeClock()).meta
    assert meta is not None and inner.sent == []
    assert meta["paid_usage"] == {"tokens": 0, "gpu_seconds": None, "n_calls": 0}
    assert math.isclose(meta["from_scratch_usage"]["tokens"], 80.0, abs_tol=ABS_TOL)
    assert meta["from_scratch_usage"]["n_items_by_batch_share"] == 8
    assert meta["has_cache_hits"] is True and math.isclose(meta["wall_s_total"], 0.0, abs_tol=ABS_TOL)
    assert not (plan.directory / BUILD_LOG_NAME).exists()  # no call, no log line


def test_the_batch_share_divides_by_the_items_actually_sent(tmp_path: Path, cache: DiskCache) -> None:
    """A 96-item chunk with 26 hits stores a batch of 70 items; the share is the usage over 70, not over 96 (DESIGN.md §5.5)."""
    plan = make_plan(tmp_path, n_products=6)
    first, _ = text_embedder(cache)
    first.embed(["document 0", "document 1"])  # 2 items, 20 tokens
    second, _ = text_embedder(cache)
    second.embed(["document 0", "document 2", "document 3"])  # hit, then a batch of the 2 items sent: 20 tokens
    embedder, inner = text_embedder(cache)
    meta = build_index(plan, embedder, confirm_cost=True, clock=FakeClock()).meta
    assert meta is not None
    assert sorted(text for batch in inner.sent for text in batch) == ["document 4", "document 5"]
    assert math.isclose(meta["from_scratch_usage"]["tokens"], 60.0, abs_tol=ABS_TOL)  # 4 shares of 10 + 2 paid items of 10
    assert meta["from_scratch_usage"]["n_items_by_batch_share"] == 4 and meta["paid_usage"]["tokens"] == 20


def test_items_prefilled_from_outside_count_from_scratch_and_not_paid(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=6)
    outside, _ = text_embedder(cache)
    outside.embed([f"document {i}" for i in range(3)])  # cached by an earlier gallery, not in this index's logs
    embedder, inner = text_embedder(cache)
    meta = build_index(plan, embedder, confirm_cost=True, clock=FakeClock()).meta
    assert meta is not None
    assert [len(batch) for batch in inner.sent] == [3]
    assert meta["paid_usage"] == {"tokens": 30, "gpu_seconds": None, "n_calls": 1}
    assert math.isclose(meta["from_scratch_usage"]["tokens"], 60.0, abs_tol=ABS_TOL)
    assert meta["from_scratch_usage"]["n_items_by_batch_share"] == 3 and meta["has_cache_hits"] is True


def test_a_single_2_2_second_call_adds_2_2_seconds_to_wall_s_total(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=3)
    clock = FakeClock()
    embedder, _ = text_embedder(cache, clock=clock, seconds=2.2)
    meta = build_index(plan, embedder, confirm_cost=True, clock=clock).meta
    assert meta is not None and len(read_lines(plan.directory / BUILD_LOG_NAME)) == 1
    assert math.isclose(meta["wall_s_total"], 2.2, abs_tol=1e-3)


def test_wall_s_total_sums_the_sessions_of_the_probe_and_the_build(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=9)
    clock = FakeClock()
    embedder, _ = text_embedder(cache, clock=clock, seconds=2.0)
    build_index(replace(plan), embedder, confirm_cost=False, clock=clock)  # probe: 3 calls of 2.0 s in one session
    clock.advance(1000.0)  # idle time between the sessions is not wall time of the build
    meta = build_index(plan, embedder, confirm_cost=True, clock=clock).meta
    assert meta is not None and math.isclose(meta["wall_s_total"], 6.0, abs_tol=1e-3)  # nothing left to embed after the probe


def test_the_wall_time_of_a_session_runs_from_its_first_start_to_its_last_finish(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=7)
    clock = FakeClock()
    embedder, _ = text_embedder(cache, clock=clock, seconds=2.0)
    meta = build_index(plan, embedder, confirm_cost=True, clock=clock).meta
    assert meta is not None and math.isclose(meta["wall_s_total"], 6.0, abs_tol=1e-3)  # three sequential calls


def test_a_gap_between_the_calls_of_a_session_counts_in_its_wall_time(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=6)  # two batches
    clock = FakeClock()
    embedder, _ = text_embedder(cache, clock=clock, seconds=1.0)
    load_inputs = plan.gallery.load_inputs
    n_loads: list[int] = []

    def slow_second_load(rows: Any) -> list[Any]:
        n_loads.append(1)
        if len(n_loads) == 2:
            clock.advance(4.0)  # call 1 runs 0 to 1 s, call 2 runs 5 to 6 s
        return load_inputs(rows)

    plan = replace(plan, gallery=replace(plan.gallery, load_inputs=slow_second_load))
    meta = build_index(plan, embedder, confirm_cost=True, clock=clock).meta
    assert meta is not None and math.isclose(meta["wall_s_total"], 6.0, abs_tol=1e-3)  # not 2


def test_a_session_served_wholly_from_the_cache_does_not_use_up_a_session_number(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=6)
    prefill, _ = text_embedder(cache)
    prefill.embed([f"document {i}" for i in range(6)])
    embedder, inner = text_embedder(cache)
    build_index(plan, embedder, confirm_cost=False, clock=FakeClock())  # a probe that makes no call: no line, no number
    assert inner.sent == [] and not plan.directory.exists()
    cache.delete_namespace("embed_text/embed-v5.0-pro")
    build_index(plan, embedder, confirm_cost=True, clock=FakeClock())
    assert {line["session"] for line in read_lines(plan.directory / BUILD_LOG_NAME)} == {0}


def test_the_probe_sample_is_drawn_over_the_unique_items_in_row_order(tmp_path: Path, cache: DiskCache) -> None:
    same = {product_id(i): "shared text" for i in range(0, 40, 2)}  # 20 products share one document
    plan = make_plan(tmp_path, n_products=130, texts=same)
    embedder, inner = text_embedder(cache, batch_limit=100)
    build_index(plan, embedder, confirm_cost=False, clock=FakeClock())
    unique: list[str] = []
    for i in range(130):
        text = same.get(product_id(i), f"document {i}")
        if text not in unique:
            unique.append(text)  # first row of each content, in row order
    picks = sorted(derive_rng(plan.seed, "index_probe_sample", plan.settings.index_id).choice(len(unique), size=100, replace=False).tolist())
    assert sorted(inner.sent[0]) == sorted(unique[i] for i in picks)


# --- failure and resume ---------------------------------------------------------------------------------------------------


def test_a_failing_batch_aborts_without_final_files_and_keeps_the_stored_entries(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=8)
    embedder, inner = text_embedder(cache, fail_on_call=2)
    with pytest.raises(IndexBuildError, match="batch 1"):
        build_index(plan, embedder, confirm_cost=True, clock=FakeClock())
    assert final_files(plan) == set()
    assert [(entry.namespace, entry.entries) for entry in cache.stats()] == [("embed_text/embed-v5.0-pro", 3)]
    lines = read_lines(plan.directory / BUILD_LOG_NAME)
    assert [(line["batch_index"], line["status"], line["error_code"]) for line in lines] == [
        (0, "ok", None),
        (1, "error", "http_400"),
    ]
    assert lines[1]["usage"] is None and lines[1]["n_items"] == 3 and len(lines[1]["item_keys"]) == 3
    assert len(inner.sent) == 2  # the build stopped at the failure


def test_a_resumed_build_appends_with_session_1_and_pays_for_both_halves(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=8)
    failing, _ = text_embedder(cache, fail_on_call=2)
    with pytest.raises(IndexBuildError):
        build_index(plan, failing, confirm_cost=True, clock=FakeClock())
    embedder, inner = text_embedder(cache)
    meta = build_index(plan, embedder, confirm_cost=True, clock=FakeClock()).meta
    assert meta is not None
    assert [len(batch) for batch in inner.sent] == [3, 2]  # the first batch was already stored
    lines = read_lines(plan.directory / BUILD_LOG_NAME)
    assert [(line["session"], line["status"]) for line in lines] == [(0, "ok"), (0, "error"), (1, "ok"), (1, "ok")]
    assert meta["paid_usage"] == {"tokens": 80, "gpu_seconds": None, "n_calls": 3}  # the failed attempt is not paid
    assert math.isclose(meta["from_scratch_usage"]["tokens"], 80.0, abs_tol=ABS_TOL)
    assert meta["from_scratch_usage"]["n_items_by_batch_share"] == 0 and meta["has_cache_hits"] is False


def test_a_failing_probe_leaves_no_final_file_either(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=6)
    embedder, _ = text_embedder(cache, fail_on_call=1)
    with pytest.raises(IndexBuildError):
        build_index(plan, embedder, confirm_cost=False, clock=FakeClock())
    assert final_files(plan) == set()
    assert [line["status"] for line in read_lines(plan.directory / PROBE_LOG_NAME)] == ["error"]


def test_a_wrong_vector_length_aborts_the_build(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=4)
    inner = TextStub()
    inner._dim = DIM + 1  # the stub then returns 5 numbers per vector
    caching = CachingEmbedder(inner, cache, mode=CacheMode.READ_WRITE, scope=embed_scope(), read_call=lambda: call_meta(inner.last_usage))
    with pytest.raises(IndexBuildError, match="length"):
        build_index(plan, bind_embedder("text", caching), confirm_cost=True, clock=FakeClock())
    assert final_files(plan) == set()


def test_a_zero_vector_aborts_the_build(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=4)

    class Zero(TextStub):
        def _embed(self, texts: Any, kind: str) -> list[list[float]]:
            super()._embed(texts, kind)
            return [[0.0] * DIM for _ in texts]

    inner = Zero()
    caching = CachingEmbedder(inner, cache, mode=CacheMode.READ_WRITE, scope=embed_scope(), read_call=lambda: call_meta(inner.last_usage))
    with pytest.raises(IndexBuildError, match="normalised"):
        build_index(plan, bind_embedder("text", caching), confirm_cost=True, clock=FakeClock())
    assert final_files(plan) == set()


# --- a complete index and existing metadata -----------------------------------------------------------------------------


def snapshot(directory: Path) -> dict[str, tuple[bytes, int]]:
    return {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in sorted(directory.iterdir())}


@pytest.mark.parametrize("confirm_cost", [False, True])
def test_a_complete_matching_index_is_left_untouched(tmp_path: Path, cache: DiskCache, confirm_cost: bool) -> None:
    plan = make_plan(tmp_path, n_products=8)
    embedder, inner = text_embedder(cache, clock=(clock := FakeClock()), seconds=2.2)
    build_index(plan, embedder, confirm_cost=True, clock=clock)
    before = snapshot(plan.directory)
    calls = len(inner.sent)
    clock.advance(500.0)
    result = build_index(plan, embedder, confirm_cost=confirm_cost, clock=clock)
    assert result.status == "complete" and result.meta == meta_of(plan) and result.estimate is None
    assert len(inner.sent) == calls
    assert snapshot(plan.directory) == before  # index_meta.json byte-identical, with built_at and wall_s_total as they were


def test_existing_metadata_with_other_settings_aborts_without_a_call(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=8)
    embedder, inner = text_embedder(cache)
    build_index(plan, embedder, confirm_cost=True, clock=FakeClock())
    meta = meta_of(plan)
    meta["doc_char_cap"] = 1000
    (plan.directory / INDEX_META_NAME).write_text(json.dumps(meta))
    calls = len(inner.sent)
    with pytest.raises(IndexIntegrityError, match="doc_char_cap"):
        build_index(plan, embedder, confirm_cost=True, clock=FakeClock())
    with pytest.raises(IndexIntegrityError, match="doc_char_cap"):
        build_index(plan, embedder, confirm_cost=False, clock=FakeClock())
    assert len(inner.sent) == calls


def test_a_complete_index_whose_file_changed_is_an_error_not_a_rebuild(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=8)
    embedder, inner = text_embedder(cache)
    build_index(plan, embedder, confirm_cost=True, clock=FakeClock())
    with (plan.directory / INDEX_FILE_NAME).open("r+b") as handle:
        handle.seek(-4, 2)
        handle.write(b"\x00\x00\x00\x00")
    calls = len(inner.sent)
    with pytest.raises(IndexIntegrityError, match=INDEX_FILE_NAME):
        build_index(plan, embedder, confirm_cost=True, clock=FakeClock())
    assert len(inner.sent) == calls


def test_a_rebuild_from_the_same_inputs_gives_an_identical_map(tmp_path: Path) -> None:
    same = {product_id(i): "shared text" for i in (1, 3)}
    plan = make_plan(tmp_path, n_products=6, texts=same)
    with closing(DiskCache(tmp_path / "first.sqlite")) as as_first:
        embedder, _ = text_embedder(as_first)
        build_index(plan, embedder, confirm_cost=True, clock=FakeClock())
    first_map = (plan.directory / INDEX_MAP_NAME).read_bytes()
    first_meta = meta_of(plan)
    for path in plan.directory.iterdir():
        path.unlink()
    with closing(DiskCache(tmp_path / "second.sqlite")) as as_second:
        prefilled, _ = text_embedder(as_second)
        prefilled.embed(["document 0", "document 2"])  # a different cache state
        embedder, _ = text_embedder(as_second)
        build_index(plan, embedder, confirm_cost=True, clock=FakeClock())
    assert (plan.directory / INDEX_MAP_NAME).read_bytes() == first_map
    assert meta_of(plan)["map_sha256"] == first_meta["map_sha256"] and meta_of(plan)["index_sha256"] == first_meta["index_sha256"]


# --- the image index ------------------------------------------------------------------------------------------------------


def test_an_image_index_embeds_the_catalog_files_once_per_content_and_prices_image_tokens(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, index="image", n_products=3, shared_image=True)
    embedder, inner = image_embedder(cache)
    meta = build_index(plan, embedder, confirm_cost=True, clock=FakeClock()).meta
    assert meta is not None
    assert (meta["n_rows"], meta["n_unique_keys"], meta["n_duplicate_rows"]) == (7, 6, 1)
    sent = [image for _, batch in inner.sent for image in batch]
    assert sorted(sent) == sorted(image_bytes(name) for name in ("img0a", "img0b", "img1a", "img1b", "img2a", "img2b"))
    assert {kind for kind, _ in inner.sent} == {"document"}
    assert meta["paid_usage"]["tokens"] == 6 * TOKENS_PER_IMAGE
    assert meta["preprocess"] == {"mode": "none"} and meta["resolution"] == "small" and meta["doc_char_cap"] is None
    assert plan.settings.index_id.startswith("image-full-small-embed-v5.0-pro-")
    loaded = load_index(plan.directory, plan.settings)
    # rows sort by (image_id, product_id), B's tie-break order: the shared image's two rows are adjacent
    assert loaded.entry_ids == ["img0a", "img0a", "img0b", "img1a", "img1b", "img2a", "img2b"]
    assert loaded.product_ids == [product_id(0), product_id(1), product_id(0), product_id(1), product_id(1), product_id(2), product_id(2)]
    assert {line["namespace"] for line in read_lines(plan.directory / BUILD_LOG_NAME)} == {"embed_image/embed-v5.0-pro"}
    vectors = loaded.index.reconstruct_n(0, 7)
    assert np.allclose(vectors[0], vectors[1], rtol=0.0, atol=ABS_TOL)  # img0a under product 0 and product 1


def test_a_rebuild_with_a_shared_image_gives_an_identical_map(tmp_path: Path) -> None:
    plan = make_plan(tmp_path, index="image", n_products=3, shared_image=True)
    maps = []
    for name in ("first", "second"):
        with closing(DiskCache(tmp_path / f"{name}.sqlite")) as store:
            embedder, _ = image_embedder(store)
            build_index(plan, embedder, confirm_cost=True, clock=FakeClock())
        maps.append((plan.directory / INDEX_MAP_NAME).read_bytes())
        for path in plan.directory.iterdir():
            path.unlink()
    assert maps[0] == maps[1] and b"img0a,P000@amazon.com" in maps[0] and b"img0a,P001@amazon.com" in maps[0]


def test_the_probe_estimate_of_an_image_index_uses_the_image_price(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, index="image", n_products=3)
    embedder, _ = image_embedder(cache)
    estimate = build_index(plan, embedder, confirm_cost=False, clock=FakeClock()).estimate
    assert estimate is not None and estimate.n_unique_keys == 6
    assert math.isclose(estimate.estimated_cost, 6 * TOKENS_PER_IMAGE / 1e6 * PRICE_IMAGE, abs_tol=1e-9)


def test_an_image_whose_file_changed_since_prepare_aborts_before_any_call(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, index="image", n_products=3)
    (tmp_path / "prepared" / "catalog_small" / "img1a.jpg").write_bytes(b"changed")
    embedder, _ = image_embedder(cache, batch_limit=100)
    with pytest.raises(PreparedDataError, match="img1a"):
        build_index(plan, embedder, confirm_cost=True, clock=FakeClock())
    assert final_files(plan) == set()
    assert sha512_hex(b"changed") != sha512_hex(image_bytes("img1a"))


def test_the_plan_settings_match_the_expected_settings_a_run_would_build(tmp_path: Path, cache: DiskCache) -> None:
    plan = make_plan(tmp_path, n_products=6)
    embedder, _ = text_embedder(cache)
    build_index(plan, embedder, confirm_cost=True, clock=FakeClock())
    expected = expected_settings(load_world_config(tmp_path), tmp_path / "prepared", index="text", gallery="full")
    assert expected == plan.settings
    load_index(plan.directory, expected)

