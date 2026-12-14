"""Caption and image pipelines, with stubbed clients and real caching decorators (DESIGN.md §9.4 ``pipelines``).

Nothing here touches the network: every client is a stub behind the real ``Caching*`` decorator and a
temporary SQLite cache, so cache modes, reports and refusals behave as in a run.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from benchmark.common.cache import CacheMode, DiskCache
from benchmark.common.determinism import derive_rng
from benchmark.common.models import Caption, ImageQuery, ScoredDoc
from benchmark.io_csv import per_query_header
from benchmark.pipelines import (
    CaptionPipeline,
    ImagePipeline,
    PipelineOutcome,
    QueryPipelines,
    pipeline_order,
    repeat_system_id,
    rerank_billed,
)
from tests.unit.pipelines_world import (
    CAPTION_TEXT,
    EMBED_INCL,
    EMBED_MS,
    IMAGE_BYTES,
    RERANK_INCL,
    RERANK_MS,
    SEARCH_TICK_MS,
    SEED,
    TOP_K,
    VLM_INCL,
    VLM_MS,
    make_caption_world,
    make_image_world,
    provider_error,
    stored_namespaces,
)
from tests.unit.variant_world import EMBED_MS as GPU_EMBED_MS
from tests.unit.variant_world import GPU_SECONDS_PER_IMAGE, PREPROCESS_MS

ABS_TOL = 1e-6


@pytest.fixture
def cache(tmp_path: Path) -> Iterator[DiskCache]:
    store = DiskCache(tmp_path / "cache.sqlite")
    yield store
    store.close()


def ids(ranking: Any) -> list[str]:
    return [doc.doc_id for doc in ranking]


def expected_order(purpose: str, query_id: str, items: list[str]) -> list[str]:
    assert purpose in ("pipeline_order", "search_order", "rerank_order")  # the labels of DESIGN.md §5.1, as literals
    rng = derive_rng(SEED, purpose, query_id)
    return [items[i] for i in rng.permutation(len(items))]


def assert_close(actual: float | None, expected: float) -> None:
    assert actual is not None and math.isclose(actual, expected, abs_tol=ABS_TOL), (actual, expected)


def run_caption(world: Any) -> PipelineOutcome:
    return world.pipeline.run(world.query)


# --- caption pipeline: the successful path -----------------------------------------------------


def test_a_successful_query_fills_every_a_and_r_field(cache: DiskCache) -> None:
    world = make_caption_world(cache)
    out = run_caption(world)
    f = out.fields
    assert f["a_caption"] == CAPTION_TEXT and f["a_caption_truncated"] is False and f["a_refused"] is False
    assert (f["a_vlm_input_tokens"], f["a_vlm_output_tokens"], f["a_vlm_image_tokens"]) == (1200, 40, 1100)
    assert_close(f["a_embed_tokens"], 11)
    assert (f["a_vlm_attempts"], f["a_embed_attempts"], f["r_attempts"]) == (1, 1, 1)
    assert f["a_error"] is None and f["r_error"] is None
    assert_close(f["a_ms_caption"], VLM_MS)
    assert_close(f["a_ms_embed"], EMBED_MS)
    assert_close(f["a_ms_search"], SEARCH_TICK_MS)
    assert_close(f["a_ms_total"], VLM_MS + EMBED_MS + SEARCH_TICK_MS)
    assert_close(f["a_ms_total_incl_retries"], VLM_INCL + EMBED_INCL + SEARCH_TICK_MS)
    assert_close(f["r_ms_rerank"], RERANK_MS)
    assert_close(f["r_ms_total"], f["a_ms_total"] + RERANK_MS)
    assert_close(f["r_ms_total_incl_retries"], f["a_ms_total_incl_retries"] + RERANK_INCL)
    assert_close(f["r_billed"], 1000.0)
    assert_close(f["r_billed_live"], 1000.0)
    assert f["rerank_order"] == ""
    assert world.events == ["vlm", "embed_text", "search_A", "rerank_pro"]


def test_every_field_is_a_per_query_column(cache: DiskCache) -> None:
    header = set(per_query_header(["a-large", "a+r-fast"]))
    main = run_caption(make_caption_world(cache, with_fast=True))
    assert set(main.fields) <= header
    assert {"a_caption", "r_billed", "v_a_r_fast_billed_live", "rerank_order"} <= set(main.fields)
    large = run_caption(make_caption_world(cache, pipeline="a-large"))
    assert set(large.fields) <= header
    assert {"v_a_large_caption", "v_a_large_ms_total_incl_retries", "v_a_large_refused", "v_a_large_error"} <= set(large.fields)


def test_the_a_large_pipeline_is_its_own_caption_pipeline_without_rerank(cache: DiskCache) -> None:
    world = make_caption_world(cache, pipeline="a-large")
    out = run_caption(world)
    assert out.pipeline == "a-large"
    assert list(out.rankings) == ["a-large"] and len(out.rankings["a-large"]) == TOP_K
    assert list(out.vectors) == ["caption__a-large"] and out.vectors["caption__a-large"] is not None
    assert world.events == ["vlm", "embed_text", "search_A"]
    assert not any(key.startswith(("r_", "v_a_r_fast_")) for key in out.fields)
    assert [call.system for call in out.calls] == ["a-large", "a-large"]
    assert out.fields["v_a_large_caption"] == CAPTION_TEXT


def test_a_repeat_pipeline_is_a_caption_pipeline_ranked_as_its_repeat_without_rerank(cache: DiskCache) -> None:
    world = make_caption_world(cache, pipeline="repeat")
    out = run_caption(world)
    assert out.pipeline == "caption" and list(out.rankings) == ["A-rep2"] and len(out.rankings["A-rep2"]) == TOP_K
    assert list(out.vectors) == ["caption"] and out.vectors["caption"] is not None
    assert world.events == ["vlm", "embed_text", "search_A"]
    assert [(call.pipeline, call.system, call.call) for call in out.calls] == [
        ("caption", "A-rep2", "vlm"),
        ("caption", "A-rep2", "embed_text"),
    ]
    assert out.fields["a_caption"] == CAPTION_TEXT and not any(key.startswith(("r_", "v_a_")) for key in out.fields)


def test_repeat_system_ids_count_from_zero_and_reject_a_negative_repeat() -> None:
    assert [repeat_system_id(i) for i in range(3)] == ["A-rep0", "A-rep1", "A-rep2"]
    with pytest.raises(ValueError, match="repeat"):
        repeat_system_id(-1)


def test_the_caption_pipeline_returns_one_ranking_per_system_and_the_caption_vector(cache: DiskCache) -> None:
    out = run_caption(make_caption_world(cache, with_fast=True))
    assert list(out.rankings) == ["A", "A+R", "a+r-fast"]
    assert out.pipeline == "caption" and list(out.vectors) == ["caption"]
    assert [call.call for call in out.calls] == ["vlm", "embed_text", "rerank", "rerank"]
    vlm_call = out.calls[0]
    assert vlm_call.caption is not None and vlm_call.caption.text == CAPTION_TEXT
    assert {call.pipeline for call in out.calls} == {"caption"}
    assert [call.system for call in out.calls[:2]] == ["A", "A"]
    assert sorted(call.system for call in out.calls[2:]) == ["A+R", "a+r-fast"]  # in rerank_order


def test_a_r_reorders_only_as_top_100_and_never_adds_a_product(cache: DiskCache) -> None:
    world = make_caption_world(cache)
    out = run_caption(world)
    a, ar = ids(out.rankings["A"]), ids(out.rankings["A+R"])
    assert len(a) == TOP_K and a[0] == "P000" and a[-1] == "P099"  # 120 products in the index, 100 returned
    assert set(ar) == set(a) and len(ar) == len(set(ar)) == TOP_K
    assert ar != a and ar[0] == "P099"  # the stub scorer reverses the order
    (query, documents), = world.pro.sent
    assert query == CAPTION_TEXT and documents == [f"doc {pid}" for pid in a]  # A's order, A's top 100 only


def test_rerank_ties_keep_the_house_tie_break(cache: DiskCache) -> None:
    world = make_caption_world(cache, shared=(5, 6))  # P006 gets P005's text, so the two score alike
    ar = run_caption(world).rankings["A+R"]
    scores = {doc.doc_id: doc.score for doc in ar}
    assert scores["P005"] == scores["P006"]  # exact equality is the point: identical texts score identically
    assert ids(ar).index("P005") < ids(ar).index("P006")


# --- rerank documents and billing --------------------------------------------------------------


def test_a_measured_run_sends_all_100_documents_even_with_a_duplicate_text(cache: DiskCache) -> None:
    world = make_caption_world(cache, shared=(5, 6))
    out = run_caption(world)
    (_, documents), = world.pro.sent
    assert len(documents) == TOP_K and documents.count("doc P005") == 2
    rerank_report = out.calls[-1].report
    assert (rerank_report.n_items_total, rerank_report.n_items_sent, rerank_report.n_items_cached) == (100, 100, 0)
    assert_close(out.fields["r_billed"], 1000.0)
    assert_close(out.fields["r_billed"], out.fields["r_billed_live"])


def test_a_first_smoke_rerank_with_a_duplicate_sends_99_and_bills_100_over_99(cache: DiskCache) -> None:
    world = make_caption_world(cache, mode=CacheMode.READ_WRITE, shared=(5, 6))
    out = run_caption(world)
    (_, documents), = world.pro.sent
    assert len(documents) == 99
    assert_close(out.fields["r_billed_live"], 990.0)  # 10 tokens per sent document
    assert_close(out.fields["r_billed"], 990.0 * 100 / 99)


def test_a_partial_rerank_hit_bills_the_full_call_and_counts_live_usage_only(cache: DiskCache) -> None:
    world = make_caption_world(cache, mode=CacheMode.READ_WRITE)
    first_documents = [f"doc P{i:03d}" for i in range(30)]
    world.caching_pro.rerank_scores(CAPTION_TEXT, first_documents)  # 30 of the 100 pairs are now cached
    world.pro.sent.clear()
    out = run_caption(world)
    (_, documents), = world.pro.sent
    assert len(documents) == 70
    report = out.calls[-1].report
    assert (report.n_items_total, report.n_items_cached, report.n_items_sent) == (100, 30, 70)
    assert_close(out.fields["r_billed"], 1000.0)
    assert_close(out.fields["r_billed_live"], 700.0)
    assert out.fields["r_attempts"] == 1
    assert out.fields["r_ms_rerank"] is None and out.fields["r_ms_total"] is None  # not a full live call: no latency
    assert out.fields["r_ms_total_incl_retries"] is None


def test_search_unit_billing_is_the_live_usage_when_nothing_was_cached(cache: DiskCache) -> None:
    out = run_caption(make_caption_world(cache, unit="search_units"))
    assert_close(out.fields["r_billed"], 1.0)
    assert_close(out.fields["r_billed_live"], 1.0)


def test_search_unit_billing_on_a_partial_hit_is_one_unit_and_live_usage_only(cache: DiskCache) -> None:
    world = make_caption_world(cache, mode=CacheMode.READ_WRITE, unit="search_units")
    world.caching_pro.rerank_scores(CAPTION_TEXT, [f"doc P{i:03d}" for i in range(30)])
    out = run_caption(world)
    f = out.fields
    assert_close(f["r_billed"], 1.0)
    assert_close(f["r_billed_live"], 1.0)  # the 70-document call's own usage
    assert f["r_attempts"] == 1
    assert f["r_ms_rerank"] is None and f["r_ms_total"] is None and f["r_ms_total_incl_retries"] is None


def test_search_unit_billing_on_a_full_hit_is_one_unit_and_no_live_usage(cache: DiskCache) -> None:
    world = make_caption_world(cache, mode=CacheMode.READ_WRITE, unit="search_units")
    run_caption(world)
    f = run_caption(world).fields
    assert_close(f["r_billed"], 1.0)
    assert_close(f["r_billed_live"], 0.0)
    assert f["r_attempts"] is None and f["r_ms_rerank"] is None


def test_search_unit_billing_with_a_removed_duplicate_is_still_one_unit(cache: DiskCache) -> None:
    world = make_caption_world(cache, mode=CacheMode.READ_WRITE, unit="search_units", shared=(5, 6))
    out = run_caption(world)
    assert out.calls[-1].report.n_items_sent == 99
    assert_close(out.fields["r_billed"], 1.0)


def test_search_unit_billing_counts_started_blocks_of_100_documents(cache: DiskCache) -> None:
    world = make_caption_world(cache, mode=CacheMode.READ_WRITE, unit="search_units")
    report = run_caption(world).calls[-1].report
    assert_close(rerank_billed(replace(report, n_items_total=101, n_items_cached=1), "search_units"), 2.0)
    assert_close(rerank_billed(replace(report, n_items_total=100, n_items_cached=1), "search_units"), 1.0)


def test_an_unknown_billing_unit_is_rejected(cache: DiskCache) -> None:
    world = make_caption_world(cache)
    report = run_caption(world).calls[-1].report
    with pytest.raises(ValueError, match="billing unit"):
        rerank_billed(report, "pages")


# --- rerank order and independence of the two rerank calls -------------------------------------


def test_rerank_order_follows_the_seeded_shuffle_and_both_orders_occur(cache: DiskCache) -> None:
    seen = set()
    for n in range(24):
        query_id = f"mvr-{n:04d}"
        world = make_caption_world(cache, with_fast=True, query_id=query_id)
        out = run_caption(world)
        expected = expected_order("rerank_order", query_id, ["pro", "fast"])
        assert out.fields["rerank_order"] == ">".join(expected)
        assert [e for e in world.events if e.startswith("rerank_")] == [f"rerank_{name}" for name in expected]
        seen.add(out.fields["rerank_order"])
    assert seen == {"pro>fast", "fast>pro"}


def test_a_r_fast_always_runs_after_a_search_inside_the_caption_pipeline(cache: DiskCache) -> None:
    for n in range(8):
        world = make_caption_world(cache, with_fast=True, query_id=f"mvr-{n:04d}")
        run_caption(world)
        assert world.events[:3] == ["vlm", "embed_text", "search_A"]
        assert sorted(world.events[3:]) == ["rerank_fast", "rerank_pro"]


def query_id_with_order(order: str) -> str:
    for n in range(100):
        query_id = f"mvr-{n:04d}"
        if ">".join(expected_order("rerank_order", query_id, ["pro", "fast"])) == order:
            return query_id
    raise AssertionError(f"no query id found for {order}")


@pytest.mark.parametrize("order", ["pro>fast", "fast>pro"])
@pytest.mark.parametrize("failing", ["pro", "fast"])
def test_one_failing_rerank_never_blocks_the_other(cache: DiskCache, order: str, failing: str) -> None:
    world = make_caption_world(cache, with_fast=True, query_id=query_id_with_order(order))
    client = world.pro if failing == "pro" else world.fast
    assert client is not None
    client.script.failures.append(provider_error("http_503"))
    out = run_caption(world)
    f = out.fields
    failed_prefix, ok_prefix = ("r_", "v_a_r_fast_") if failing == "pro" else ("v_a_r_fast_", "r_")
    failed_system, ok_system = ("A+R", "a+r-fast") if failing == "pro" else ("a+r-fast", "A+R")
    assert f[failed_prefix + "error"] == "http_503" and f[failed_prefix + "attempts"] == 4
    assert out.rankings[failed_system] == []
    assert f[ok_prefix + "error"] is None and f[ok_prefix + "attempts"] == 1
    assert len(out.rankings[ok_system]) == TOP_K
    for suffix in ("ms_rerank", "ms_total", "billed", "billed_live", "ms_total_incl_retries"):
        assert f[failed_prefix + suffix] is None, suffix
    assert f[ok_prefix + "ms_rerank"] is not None and f["a_error"] is None
    assert len(out.rankings["A"]) == TOP_K and f["a_ms_total"] is not None  # A is untouched


def test_a_failing_rerank_without_fast_leaves_a_intact(cache: DiskCache) -> None:
    world = make_caption_world(cache)
    world.pro.script.failures.append(provider_error("timeout", attempts=4))
    out = run_caption(world)
    assert out.fields["r_error"] == "timeout" and out.fields["r_attempts"] == 4
    assert out.rankings["A+R"] == [] and len(out.rankings["A"]) == TOP_K
    assert out.fields["a_error"] is None and out.fields["a_ms_total"] is not None


# --- upstream failures, refusals and empty captions --------------------------------------------


def test_a_refused_caption_makes_no_further_call_and_writes_nothing_to_the_cache(cache: DiskCache) -> None:
    refused = Caption("", False, True, "content_filter", input_tokens=1200, output_tokens=0, image_tokens=1100)
    world = make_caption_world(cache, mode=CacheMode.READ_WRITE, with_fast=True, caption=refused)
    out = run_caption(world)
    f = out.fields
    assert f["a_refused"] is True and f["a_error"] is None
    assert (f["a_vlm_attempts"], f["a_embed_attempts"], f["r_attempts"], f["v_a_r_fast_attempts"]) == (1, 0, 0, 0)
    assert f["r_error"] is None and f["v_a_r_fast_error"] is None
    assert world.events == ["vlm"] and world.embedder.sent == []
    assert stored_namespaces(cache) == []  # the refused caption was not cached
    assert all(out.rankings[system] == [] for system in out.rankings)
    assert out.vectors["caption"] is None
    assert (f["a_vlm_input_tokens"], f["a_vlm_output_tokens"]) == (1200, 0)  # the refused call was paid for
    for cell in ("a_ms_caption", "a_ms_embed", "a_ms_search", "a_ms_total", "a_ms_total_incl_retries",
                 "r_ms_rerank", "r_ms_total", "r_ms_total_incl_retries", "r_billed", "r_billed_live", "a_embed_tokens"):
        assert f[cell] is None, cell


def test_a_blank_caption_not_flagged_refused_is_a_connector_bug_and_is_never_embedded(cache: DiskCache) -> None:
    blank = Caption("  \n", False, False, "stop", input_tokens=10, output_tokens=0)
    world = make_caption_world(cache, caption=blank)
    with pytest.raises(ValueError, match="blank caption not flagged refused"):
        run_caption(world)
    assert world.embedder.sent == []


def test_an_empty_output_error_is_not_a_refusal_and_is_never_embedded(cache: DiskCache) -> None:
    world = make_caption_world(cache)
    world.captioner.script.failures.append(provider_error("empty_output", attempts=1))
    out = run_caption(world)
    f = out.fields
    assert f["a_error"] == "empty_output" and f["a_refused"] is False and f["a_vlm_attempts"] == 1
    assert (f["a_embed_attempts"], f["r_attempts"]) == (0, 0) and world.embedder.sent == []
    assert f["a_caption"] is None and f["a_vlm_input_tokens"] is None
    assert f["a_ms_caption"] is None and f["a_ms_total"] is None


def test_a_failed_vlm_call_skips_every_later_call_with_zero_attempts(cache: DiskCache) -> None:
    world = make_caption_world(cache, with_fast=True)
    world.captioner.script.failures.append(provider_error("http_503"))
    out = run_caption(world)
    f = out.fields
    assert (f["a_vlm_attempts"], f["a_error"]) == (4, "http_503")
    assert (f["a_embed_attempts"], f["r_attempts"], f["v_a_r_fast_attempts"]) == (0, 0, 0)
    assert f["r_error"] is None and f["v_a_r_fast_error"] is None  # they did not fail themselves
    assert world.events == ["vlm"] and stored_namespaces(cache) == []
    assert out.rankings == {"A": [], "A+R": [], "a+r-fast": []} and out.vectors["caption"] is None


def test_a_failed_caption_embedding_skips_search_and_rerank(cache: DiskCache) -> None:
    world = make_caption_world(cache)
    world.embedder.script.failures.append(provider_error("http_500"))
    out = run_caption(world)
    f = out.fields
    assert (f["a_vlm_attempts"], f["a_embed_attempts"], f["r_attempts"]) == (1, 4, 0)
    assert f["a_error"] == "http_500" and f["r_error"] is None
    assert world.events == ["vlm", "embed_text"]  # no search, no rerank
    assert f["a_caption"] == CAPTION_TEXT and f["a_vlm_input_tokens"] == 1200
    assert_close(f["a_ms_caption"], VLM_MS)  # the caption call itself succeeded
    for cell in ("a_ms_embed", "a_ms_search", "a_ms_total", "a_ms_total_incl_retries", "r_ms_total", "a_embed_tokens"):
        assert f[cell] is None, cell
    assert out.rankings["A"] == [] and out.vectors["caption"] is None


def test_retries_show_in_attempts_and_the_incl_retries_forms_only(cache: DiskCache) -> None:
    world = make_caption_world(cache)
    world.captioner.attempts = 3
    out = run_caption(world)
    assert out.fields["a_vlm_attempts"] == 3
    assert_close(out.fields["a_ms_caption"], VLM_MS)  # the successful attempt only


def test_retry_totals_use_the_incl_retries_of_each_call(cache: DiskCache) -> None:
    from tests.unit import pipelines_world as world_module

    original = world_module.meta

    def retried(usage: Any, *, ms: float, incl: float | None = None, attempts: int = 1) -> Any:
        return original(usage, ms=ms, incl=ms + 5000.0 if ms == VLM_MS else incl, attempts=attempts)

    world_module.meta = retried  # type: ignore[assignment]
    try:
        out = run_caption(make_caption_world(cache))
    finally:
        world_module.meta = original  # type: ignore[assignment]
    assert_close(out.fields["a_ms_total"], VLM_MS + EMBED_MS + SEARCH_TICK_MS)
    assert_close(out.fields["a_ms_total_incl_retries"], VLM_MS + 5000.0 + EMBED_INCL + SEARCH_TICK_MS)


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_with_the_real_connectors_a_blank_caption_is_a_refusal_and_a_token_limit_stop_is_empty_output(
    provider: str, cache: DiskCache, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmark.common.cache import CachingCaptioner
    from tests.unit.test_cohere_connectors import NO_PROXY
    from tests.unit.test_vlm_connectors import LENGTH_STOP, PROMPT, make, reply

    monkeypatch.setenv("TEST_VLM_KEY", "not-a-real-key")  # the fake HTTP client never sends it anywhere
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(PROMPT, encoding="utf-8")

    def pipeline_run(stop: str | None) -> tuple[PipelineOutcome, Any]:
        inner, _ = make(provider, prompt_file, reply(provider, "  ", stop=stop))
        client = CachingCaptioner(
            inner, cache, mode=CacheMode.WRITE_ONLY, scope=inner.cache_scope(NO_PROXY), read_call=inner.read_call
        )
        world = make_caption_world(cache, caption_client=client)
        return run_caption(world), world

    refused, world = pipeline_run(None)
    assert refused.fields["a_refused"] is True and refused.fields["a_error"] is None
    assert (refused.fields["a_embed_attempts"], refused.fields["r_attempts"]) == (0, 0) and world.embedder.sent == []
    empty, world = pipeline_run(LENGTH_STOP[provider])
    assert empty.fields["a_error"] == "empty_output" and empty.fields["a_refused"] is False
    assert (empty.fields["a_embed_attempts"], empty.fields["r_attempts"]) == (0, 0) and world.embedder.sent == []
    assert stored_namespaces(cache) == []  # neither result was cached


# --- local cache hits (smoke runs) -------------------------------------------------------------


def test_a_fully_cached_query_has_empty_timings_and_attempts_but_filled_usage(cache: DiskCache) -> None:
    world = make_caption_world(cache, mode=CacheMode.READ_WRITE)
    first = run_caption(world)
    world.events.clear()
    again = run_caption(world)
    assert world.events == ["search_A"]  # no model call at all
    f = again.fields
    for cell in ("a_vlm_attempts", "a_embed_attempts", "r_attempts"):
        assert f[cell] is None, cell
    for cell in ("a_ms_caption", "a_ms_embed", "a_ms_total", "a_ms_total_incl_retries", "r_ms_rerank", "r_ms_total"):
        assert f[cell] is None, cell
    assert_close(f["a_ms_search"], SEARCH_TICK_MS)  # local search is still timed
    assert (f["a_vlm_input_tokens"], f["a_vlm_output_tokens"], f["a_vlm_image_tokens"]) == (1200, 40, 1100)
    assert_close(f["a_embed_tokens"], 11)
    assert_close(f["r_billed"], 1000.0)
    assert_close(f["r_billed_live"], 0.0)
    assert ids(again.rankings["A+R"]) == ids(first.rankings["A+R"])
    assert f["a_error"] is None and f["r_error"] is None and f["a_refused"] is False


# --- query vector -------------------------------------------------------------------------------


def test_the_caption_vector_is_normalised_client_side(cache: DiskCache) -> None:
    unit = run_caption(make_caption_world(cache, scale=1.0))
    big = run_caption(make_caption_world(cache, scale=3.0))
    vector = big.vectors["caption"]
    assert vector is not None and vector.dtype == np.float32 and vector.shape == (4,)
    assert math.isclose(float(np.linalg.norm(vector)), 1.0, abs_tol=ABS_TOL)
    assert ids(big.rankings["A"]) == ids(unit.rankings["A"])
    assert np.allclose(vector, unit.vectors["caption"], rtol=0.0, atol=ABS_TOL)


# --- image pipeline ----------------------------------------------------------------------------


def test_b_and_c_share_one_vector_object_and_one_embedding_call(cache: DiskCache) -> None:
    world = make_image_world(cache)
    out = world.pipeline.run(world.query)
    assert world.embedder.sent == [[IMAGE_BYTES]]  # one embedding call serves both
    assert world.c is not None and len(world.b.vectors) == 1 and len(world.c.vectors) == 1
    assert world.b.vectors[0] is world.c.vectors[0]
    assert out.vectors["image"] is world.b.vectors[0]
    assert [call.call for call in out.calls] == ["embed_image"] and out.calls[0].system == "B+C"
    assert out.calls[0].pipeline == "image"


def test_the_image_pipeline_fills_the_q_b_and_c_fields(cache: DiskCache) -> None:
    world = make_image_world(cache)
    out = world.pipeline.run(world.query)
    f = out.fields
    assert set(f) <= set(per_query_header([]))
    assert_close(f["q_ms_embed"], EMBED_MS)
    assert_close(f["q_ms_embed_incl_retries"], EMBED_INCL)
    assert_close(f["q_embed_tokens"], 1030)
    assert (f["q_attempts"], f["q_error"]) == (1, None)
    for system in "bc":
        assert_close(f[f"{system}_ms_search"], SEARCH_TICK_MS)
        assert_close(f[f"{system}_ms_total"], EMBED_MS + SEARCH_TICK_MS)
        assert_close(f[f"{system}_ms_total_incl_retries"], EMBED_INCL + SEARCH_TICK_MS)
    stats = world.b._inner.search_with_stats(out.vectors["image"], top_k=TOP_K)
    assert (f["b_k_final"], f["b_n_images_kept"]) == (stats.k_final, stats.n_images_kept)
    assert ids(out.rankings["B"]) == ids(stats.docs) and len(out.rankings["B"]) == TOP_K
    assert ids(out.rankings["C"])[:3] == ["P000", "P001", "P002"] and list(out.rankings) == ["B", "C"]


def test_search_order_follows_the_seeded_shuffle_and_both_orders_occur(cache: DiskCache) -> None:
    seen = set()
    for n in range(24):
        query_id = f"mvr-{n:04d}"
        world = make_image_world(cache, query_id=query_id)
        out = world.pipeline.run(world.query)
        expected = expected_order("search_order", query_id, ["B", "C"])
        assert out.fields["search_order"] == ">".join(expected)
        assert [e for e in world.events if e.startswith("search_")] == [f"search_{name}" for name in expected]
        seen.add(out.fields["search_order"])
    assert seen == {"B>C", "C>B"}


def test_a_failed_query_embedding_skips_b_and_c(cache: DiskCache) -> None:
    world = make_image_world(cache)
    world.embedder.script.failures.append(provider_error("http_429"))
    out = world.pipeline.run(world.query)
    f = out.fields
    assert (f["q_attempts"], f["q_error"]) == (4, "http_429")
    assert world.events == ["embed_image"] and world.b.vectors == []
    for cell in ("q_ms_embed", "q_ms_embed_incl_retries", "q_embed_tokens", "b_ms_search", "b_ms_total",
                 "b_ms_total_incl_retries", "b_k_final", "b_n_images_kept", "c_ms_search", "c_ms_total",
                 "c_ms_total_incl_retries"):
        assert f[cell] is None, cell
    assert out.rankings == {"B": [], "C": []} and out.vectors["image"] is None


def test_a_cached_query_embedding_leaves_embedding_and_composite_timings_empty(cache: DiskCache) -> None:
    world = make_image_world(cache, mode=CacheMode.READ_WRITE)
    world.pipeline.run(world.query)
    out = world.pipeline.run(world.query)
    f = out.fields
    assert f["q_attempts"] is None and f["q_ms_embed"] is None and f["q_ms_embed_incl_retries"] is None
    assert_close(f["q_embed_tokens"], 1030)  # usage stays filled on a hit
    assert f["b_ms_total"] is None and f["c_ms_total"] is None and f["b_ms_total_incl_retries"] is None
    assert_close(f["b_ms_search"], SEARCH_TICK_MS)


def test_the_query_image_vector_is_normalised_client_side(cache: DiskCache) -> None:
    unit = make_image_world(cache, scale=1.0)
    big = make_image_world(cache, scale=3.0)
    unit_out, big_out = unit.pipeline.run(unit.query), big.pipeline.run(big.query)
    assert ids(big_out.rankings["B"]) == ids(unit_out.rankings["B"])
    assert ids(big_out.rankings["C"]) == ids(unit_out.rankings["C"])
    vector = big_out.vectors["image"]
    assert vector is not None and math.isclose(float(np.linalg.norm(vector)), 1.0, abs_tol=ABS_TOL)


def test_an_image_variant_pipeline_takes_any_image_embedder_and_has_no_c(cache: DiskCache) -> None:
    world = make_image_world(cache, with_c=False, pipeline_id="b-dinov2")
    out = world.pipeline.run(world.query)
    assert out.pipeline == "b-dinov2" and list(out.rankings) == ["b-dinov2"] and list(out.vectors) == ["image__b-dinov2"]
    assert "search_order" not in out.fields and "c_ms_search" not in out.fields
    assert world.events == ["embed_image", "search_B"]
    assert len(out.rankings["b-dinov2"]) == TOP_K
    assert out.calls[0].system == "b-dinov2"


def test_an_open_weight_variant_fills_its_preprocess_embed_total_and_gpu_columns(cache: DiskCache) -> None:
    world = make_image_world(cache, with_c=False, pipeline_id="b-dinov2", gpu=True)
    f = world.pipeline.run(world.query).fields
    assert_close(f["v_b_dinov2_ms_preprocess"], PREPROCESS_MS)
    assert_close(f["v_b_dinov2_ms_embed"], GPU_EMBED_MS)
    assert_close(f["v_b_dinov2_ms_search"], SEARCH_TICK_MS)
    assert_close(f["v_b_dinov2_ms_total"], PREPROCESS_MS + GPU_EMBED_MS + SEARCH_TICK_MS)
    assert_close(f["v_b_dinov2_gpu_seconds"], GPU_SECONDS_PER_IMAGE)  # the usage of the one image of the call
    assert f["v_b_dinov2_error"] is None and f["v_b_dinov2_k_final"] is not None


def test_a_cached_variant_embedding_keeps_the_gpu_seconds_and_empties_the_timings(cache: DiskCache) -> None:
    world = make_image_world(cache, mode=CacheMode.READ_WRITE, with_c=False, pipeline_id="b-dinov2", gpu=True)
    world.pipeline.run(world.query)
    f = world.pipeline.run(world.query).fields
    assert f["v_b_dinov2_ms_preprocess"] is None and f["v_b_dinov2_ms_embed"] is None and f["v_b_dinov2_ms_total"] is None
    assert_close(f["v_b_dinov2_gpu_seconds"], GPU_SECONDS_PER_IMAGE)  # the stored usage, so a cached smoke run still prices
    assert_close(f["v_b_dinov2_ms_search"], SEARCH_TICK_MS)


def test_a_variant_call_is_a_local_embed_stage_of_its_own_pipeline(cache: DiskCache) -> None:
    world = make_image_world(cache, with_c=False, pipeline_id="b-siglip2", gpu=True)
    out = world.pipeline.run(world.query)
    (call,) = out.calls
    assert (call.pipeline, call.system, call.call) == ("b-siglip2", "b-siglip2", "local_embed")
    assert call.report.namespace.startswith("local_embed/")


# --- pipeline order -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "variants",
    [[], ["a-large"], ["a+r-fast"], ["b-siglip2", "a-large", "b-dinov2"], ["a-large", "a+r-fast", "b-dinov2", "b-siglip2"]],
)
def test_the_pipeline_order_is_the_seeded_shuffle_of_the_canonical_list(variants: list[str]) -> None:
    canonical = ["caption", "image", *sorted(v for v in variants if v != "a+r-fast")]
    for n in range(12):
        query_id = f"mvr-{n:04d}"
        order = pipeline_order(SEED, query_id, variants)
        assert order == expected_order("pipeline_order", query_id, canonical)
        assert sorted(order) == sorted(canonical)


def test_the_pipeline_order_does_not_depend_on_the_variant_flag_order() -> None:
    flags = ["b-siglip2", "a-large", "a+r-fast", "b-dinov2"]
    for n in range(20):
        query_id = f"mvr-{n:04d}"
        reference = pipeline_order(SEED, query_id, flags)
        for permuted in (list(reversed(flags)), sorted(flags), [flags[2], flags[0], flags[3], flags[1]]):
            assert pipeline_order(SEED, query_id, permuted) == reference


def test_the_pipeline_order_varies_by_query_and_is_stable_for_one_query() -> None:
    orders = {tuple(pipeline_order(SEED, f"mvr-{n:04d}", ["a-large"])) for n in range(40)}
    assert len(orders) > 1
    assert pipeline_order(SEED, "mvr-0001", ["a-large"]) == pipeline_order(SEED, "mvr-0001", ["a-large"])


def test_an_unknown_variant_is_an_error() -> None:
    with pytest.raises(ValueError, match="unknown variant"):
        pipeline_order(SEED, "mvr-0001", ["a-huge"])
    with pytest.raises(ValueError, match="duplicate"):
        pipeline_order(SEED, "mvr-0001", ["a-large", "a-large"])


# --- the per-query combination ------------------------------------------------------------------


def make_query_pipelines(cache: DiskCache, variants: list[str], query_id: str) -> tuple[QueryPipelines, list[str]]:
    caption = make_caption_world(cache, with_fast="a+r-fast" in variants, query_id=query_id)
    image = make_image_world(cache, query_id=query_id)
    events: list[str] = []
    pipelines: dict[str, Any] = {"caption": caption.pipeline, "image": image.pipeline}
    if "a-large" in variants:
        large = make_caption_world(cache, pipeline="a-large", query_id=query_id)
        pipelines["a-large"] = large.pipeline
    return QueryPipelines(seed=SEED, variants=variants, pipelines=pipelines), events


def test_a_query_runs_every_pipeline_in_the_shuffled_order_and_merges_the_outcomes(cache: DiskCache) -> None:
    variants = ["a+r-fast", "a-large"]
    for n in range(10):
        query_id = f"mvr-{n:04d}"
        query_pipelines, _ = make_query_pipelines(cache, variants, query_id)
        outcome = query_pipelines.run(ImageQuery.from_bytes(query_id, IMAGE_BYTES))
        expected = pipeline_order(SEED, query_id, variants)
        assert outcome.record["pipeline_order"] == ">".join(expected)
        assert [call.pipeline for call in outcome.calls] == [
            pid for pid in expected for _ in range(sum(1 for c in outcome.calls if c.pipeline == pid))
        ]  # calls come grouped in execution order
        assert set(outcome.record) <= set(per_query_header(variants))
        assert set(outcome.rankings) == {"A", "A+R", "a+r-fast", "a-large", "B", "C"}
        assert set(outcome.vectors) == {"caption", "image", "caption__a-large"}
        assert outcome.record["search_order"] in ("B>C", "C>B")
        assert outcome.record["rerank_order"] in ("pro>fast", "fast>pro")


def test_without_variants_the_record_has_an_empty_rerank_order_and_two_pipelines(cache: DiskCache) -> None:
    query_pipelines, _ = make_query_pipelines(cache, [], "mvr-0003")
    outcome = query_pipelines.run(ImageQuery.from_bytes("mvr-0003", IMAGE_BYTES))
    assert outcome.record["rerank_order"] == ""
    assert outcome.record["pipeline_order"] in ("caption>image", "image>caption")
    assert set(outcome.record) <= set(per_query_header([]))


def test_the_pipelines_must_match_the_active_variants(cache: DiskCache) -> None:
    caption = make_caption_world(cache)
    image = make_image_world(cache)
    with pytest.raises(ValueError, match="pipelines"):
        QueryPipelines(seed=SEED, variants=["a-large"], pipelines={"caption": caption.pipeline, "image": image.pipeline})
    with pytest.raises(ValueError, match="pipelines"):
        QueryPipelines(seed=SEED, variants=[], pipelines={"caption": caption.pipeline})


# --- fairness by type and construction ---------------------------------------------------------


def test_pipelines_take_an_image_query_and_nothing_else() -> None:
    for run in (CaptionPipeline.run, ImagePipeline.run, QueryPipelines.run):
        parameters = [p for p in inspect.signature(run).parameters if p != "self"]
        assert parameters == ["query"]
    assert [field for field in ImageQuery.__dataclass_fields__] == ["query_id", "image_bytes", "sha512"]


def test_the_identical_query_bytes_reach_every_client(cache: DiskCache) -> None:
    caption = make_caption_world(cache)
    image = make_image_world(cache)
    run_caption(caption)
    image.pipeline.run(image.query)
    assert caption.captioner.sent == [IMAGE_BYTES] and image.embedder.sent == [[IMAGE_BYTES]]


def test_rerank_stages_need_documents_a_known_unit_and_pro_first(cache: DiskCache) -> None:
    from benchmark.pipelines import pro_stage

    world = make_caption_world(cache)
    stage = pro_stage(world.caching_pro)
    kwargs: dict[str, Any] = {
        "captioner": world.pipeline._captioner,
        "embedder": world.pipeline._embedder,
        "searcher": world.search,
        "seed": SEED,
        "top_k": TOP_K,
    }
    with pytest.raises(ValueError, match="billing unit"):
        CaptionPipeline.main(**kwargs, rerank_stages=[stage], doc_texts={}, billing_unit="pages")
    with pytest.raises(ValueError, match="duplicate"):
        CaptionPipeline.main(**kwargs, rerank_stages=[stage, stage], doc_texts={}, billing_unit="tokens")
    with pytest.raises(ValueError, match="pro"):
        CaptionPipeline.main(**kwargs, rerank_stages=[], doc_texts={}, billing_unit="tokens")


def test_a_missing_document_text_fails_loudly(cache: DiskCache) -> None:
    world = make_caption_world(cache)
    world.pipeline._doc_texts.pop("P010")  # type: ignore[union-attr]
    with pytest.raises(KeyError):
        run_caption(world)


def test_a_reranker_returning_the_wrong_number_of_scores_is_an_error(cache: DiskCache) -> None:
    world = make_caption_world(cache)
    world.pro.short = True
    with pytest.raises(ValueError, match="responses"):
        run_caption(world)


def test_scored_docs_are_plain_scored_docs(cache: DiskCache) -> None:
    out = run_caption(make_caption_world(cache))
    assert all(isinstance(doc, ScoredDoc) for doc in out.rankings["A"])


def test_the_query_record_has_exactly_the_pipeline_columns(cache: DiskCache) -> None:
    runner_owned = {
        "query_id", "group_id", "product_id", "view_id", "frame_index", "query_bytes", "query_width",
        "query_height", "session",
    }  # fmt: skip
    for variants in ([], ["a-large", "a+r-fast"]):
        query_pipelines, _ = make_query_pipelines(cache, variants, "mvr-0007")
        outcome = query_pipelines.run(ImageQuery.from_bytes("mvr-0007", IMAGE_BYTES))
        assert set(outcome.record) == set(per_query_header(variants)) - runner_owned


def test_rerank_order_and_search_order_are_recorded_even_when_the_calls_never_run(cache: DiskCache) -> None:
    refused = Caption("", False, True, "content_filter", input_tokens=1, output_tokens=0)
    caption = make_caption_world(cache, with_fast=True, caption=refused, query_id="mvr-0011")
    out = run_caption(caption)
    assert out.fields["rerank_order"] == ">".join(expected_order("rerank_order", "mvr-0011", ["pro", "fast"]))
    failed = make_caption_world(cache, with_fast=True, query_id="mvr-0012")
    failed.captioner.script.failures.append(provider_error("http_503"))
    assert run_caption(failed).fields["rerank_order"] == ">".join(expected_order("rerank_order", "mvr-0012", ["pro", "fast"]))
    image = make_image_world(cache, query_id="mvr-0013")
    image.embedder.script.failures.append(provider_error("http_429"))
    out = image.pipeline.run(image.query)
    assert out.fields["search_order"] == ">".join(expected_order("search_order", "mvr-0013", ["B", "C"]))
    assert image.events == ["embed_image"]


def test_the_three_recorded_orders_match_the_seeded_shuffles_over_many_queries(cache: DiskCache) -> None:
    variants = ["a+r-fast", "a-large"]
    seen: dict[str, set[str]] = {"pipeline_order": set(), "search_order": set(), "rerank_order": set()}
    for n in range(16):
        query_id = f"mvr-{n:04d}"
        query_pipelines, _ = make_query_pipelines(cache, variants, query_id)
        record = query_pipelines.run(ImageQuery.from_bytes(query_id, IMAGE_BYTES)).record
        expected = {
            "pipeline_order": expected_order("pipeline_order", query_id, ["caption", "image", "a-large"]),
            "search_order": expected_order("search_order", query_id, ["B", "C"]),
            "rerank_order": expected_order("rerank_order", query_id, ["pro", "fast"]),
        }
        for column, order in expected.items():
            assert record[column] == ">".join(order), (query_id, column)
            seen[column].add(record[column])
    assert seen["search_order"] == {"B>C", "C>B"} and seen["rerank_order"] == {"pro>fast", "fast>pro"}
    assert len(seen["pipeline_order"]) > 1
