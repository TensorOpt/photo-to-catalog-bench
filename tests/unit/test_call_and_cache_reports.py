"""Call and cache reports, protocol batch limits and one builder per connector (DESIGN.md §10.3)."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from benchmark.common.cache import (
    CacheMissError,
    CacheMode,
    CachingEmbedder,
    CachingImageEmbedder,
    CachingRerankClient,
    CallFailure,
    DiskCache,
    cache_key,
)
from benchmark.common.models import CALL_TYPES, CallRecord, FailedAttempt, sha512_hex
from benchmark.config import RERANK_BILLED_FIELD, ConfigError, output_dimension_of
from benchmark.providers.inference import CohereEmbedder, CohereReranker, ProviderError
from tests.unit.test_cache import (
    IMAGES,
    StubEmbedder,
    StubReranker,
    call_meta,
    embed_scope,
    image_scope,
    make_embedder,
    make_image_embedder,
    make_reranker,
    rerank_scope,
    stored_entries,
)
from tests.unit.test_cohere_connectors import (
    IMAGE_A,
    IMAGE_B,
    KEY_VAR,
    NO_PROXY,
    TIMEOUT_S,
    FakeHttp,
    embed_body,
    embed_config,
    rerank_body,
    rerank_config,
)
from tests.unit.test_cohere_connectors import make_embedder as make_cohere_embedder
from tests.unit.test_cohere_connectors import make_reranker as make_cohere_reranker
from tests.unit.test_vlm_connectors import (
    IMAGE,
    PROMPT,
    make,
    make_cached,
    openai_reply,
)

MODEL = "returned-model"


@pytest.fixture
def cache(tmp_path: Path) -> Iterator[DiskCache]:
    store = DiskCache(tmp_path / "cache.sqlite")
    yield store
    store.close()


@pytest.fixture(autouse=True)
def api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KEY_VAR, "k")
    monkeypatch.setenv("TEST_VLM_KEY", "k")


@pytest.fixture
def prompt_file(tmp_path: Path) -> Path:
    path = tmp_path / "prompt.txt"
    path.write_text(PROMPT, encoding="utf-8")
    return path


def text_keys(texts: Sequence[str], kind: str = "document") -> list[str]:
    return [cache_key(embed_scope().request({"text": t}, {"input_type": kind})) for t in texts]


# --- last_report before and after a call -------------------------------------------------------


def test_last_report_raises_before_any_call(cache: DiskCache) -> None:
    wrapped, _ = make_embedder(cache, CacheMode.READ_WRITE)
    with pytest.raises(RuntimeError, match="no report"):
        wrapped.last_report()
    wrapped.embed_documents(["a"])
    assert wrapped.last_report().failure is None


def failing_third_call(inner: StubEmbedder, error: Exception) -> None:
    original = inner._embed

    def failing(batch: Sequence[str], kind: str) -> list[list[float]]:
        if len(inner.sent) == 2:
            inner.sent.append(list(batch))
            raise error
        return original(batch, kind)

    inner._embed = failing  # type: ignore[method-assign]


def failed_record() -> CallRecord:
    return CallRecord(
        attempts=4,
        failed_attempts=(FailedAttempt(1, "http_500", 500, 3.0),),
        ms=None,
        ms_incl_retries=40.0,
        usage=None,
        connection_reused=None,
        stale_reconnects=0,
        error_code="http_500",
        cache_status=None,
    )


def test_a_call_failing_on_chunk_3_reports_the_completed_chunks_and_the_failure(cache: DiskCache) -> None:
    wrapped, inner = make_embedder(cache, CacheMode.READ_WRITE, batch_limit=2)
    record = failed_record()
    failing_third_call(inner, ProviderError("cohere", 500, "https://x", "boom", error_code="http_500", record=record))
    texts = [f"t{i}" for i in range(5)]
    with pytest.raises(ProviderError):
        wrapped.embed_documents(texts)
    report = wrapped.last_report()
    assert len(report.calls) == 2 and [c.usage for c in report.calls] == [{"input_tokens": 20}] * 2
    assert report.failure == CallFailure("ProviderError", "http_500", record)
    assert report.failure is not None and report.failure.record is record
    assert (report.n_items_total, report.n_items_cached, report.n_items_sent) == (5, 0, 5)
    assert report.keys == tuple(text_keys(texts))
    assert len(stored_entries(cache)) == 4  # chunks 1 and 2 stay stored


def test_a_failure_without_a_provider_record_has_no_code_or_record(cache: DiskCache) -> None:
    wrapped, inner = make_embedder(cache, CacheMode.READ_WRITE, batch_limit=2)
    failing_third_call(inner, RuntimeError("provider error"))
    with pytest.raises(RuntimeError, match="provider error"):
        wrapped.embed_documents([f"t{i}" for i in range(5)])
    report = wrapped.last_report()
    assert len(report.calls) == 2
    assert report.failure == CallFailure("RuntimeError", None, None)


def test_a_failed_call_replaces_the_previous_report_and_the_next_success_clears_the_failure(
    cache: DiskCache,
) -> None:
    wrapped, inner = make_embedder(cache, CacheMode.READ_WRITE)
    wrapped.embed_documents(["a"])
    inner.fail = True
    with pytest.raises(RuntimeError):
        wrapped.embed_documents(["b"])
    failed = wrapped.last_report()
    assert failed.keys == tuple(text_keys(["b"])) and failed.calls == () and failed.failure is not None
    inner.fail = False
    wrapped.embed_documents(["b"])
    assert wrapped.last_report().failure is None


def test_a_read_only_miss_reports_the_hits_no_call_and_a_failure_without_record(cache: DiskCache) -> None:
    make_embedder(cache, CacheMode.READ_WRITE)[0].embed_documents(["a"])
    wrapped, inner = make_embedder(cache, CacheMode.READ_ONLY)
    with pytest.raises(CacheMissError):
        wrapped.embed_documents(["a", "b"])
    report = wrapped.last_report()
    assert (report.n_items_total, report.n_items_cached, report.n_items_sent, report.calls) == (2, 1, 0, ())
    assert report.failure == CallFailure("CacheMissError", None, None)
    assert inner.sent == []


def test_a_failed_rerank_reports_its_failure(cache: DiskCache) -> None:
    wrapped, inner = make_reranker(cache, CacheMode.READ_WRITE)
    inner.fail = True
    with pytest.raises(RuntimeError):
        wrapped.rerank_scores("q", ["a", "b"])
    report = wrapped.last_report()
    assert (report.n_items_total, report.n_items_sent, report.calls) == (2, 2, ())
    assert report.failure == CallFailure("RuntimeError", None, None)


@pytest.mark.parametrize("make_decorator", [make_embedder, make_image_embedder])
def test_every_decorator_has_no_report_before_a_call(cache: DiskCache, make_decorator: Any) -> None:
    wrapped, _ = make_decorator(cache, CacheMode.OFF)
    with pytest.raises(RuntimeError, match="no report"):
        wrapped.last_report()
    reranker, _ = make_reranker(cache, CacheMode.OFF)
    with pytest.raises(RuntimeError, match="no report"):
        reranker.last_report()


# --- embedder ----------------------------------------------------------------------------------


def test_10_texts_with_4_cached_report_4_cached_6_sent_and_one_call_meta_per_chunk(cache: DiskCache) -> None:
    wrapped, inner = make_embedder(cache, CacheMode.READ_WRITE, batch_limit=4)
    texts = [f"t{i}" for i in range(10)]
    wrapped.embed_documents([texts[i] for i in (1, 3, 5, 7)])
    inner.sent.clear()
    wrapped.embed_documents(texts)
    report = wrapped.last_report()
    assert report.namespace == embed_scope().namespace
    assert report.keys == tuple(text_keys(texts))
    assert (report.n_items_total, report.n_items_cached, report.n_items_sent) == (10, 4, 6)
    assert [len(batch) for batch in inner.sent] == [4, 2]
    assert len(report.calls) == 2
    assert [call.usage for call in report.calls] == [{"input_tokens": 40}, {"input_tokens": 20}]
    assert all(call.record.ms is not None and call.record.attempts == 1 for call in report.calls)
    assert set(report.hits) == {text_keys(texts)[i] for i in (1, 3, 5, 7)}


def test_a_full_hit_reports_the_stored_usage_and_model_id_and_no_call_meta(cache: DiskCache) -> None:
    wrapped, inner = make_embedder(cache, CacheMode.READ_WRITE, batch_limit=2)
    wrapped.embed_documents(["a", "b", "c"])
    inner.sent.clear()
    wrapped.embed_documents(["a", "b", "c"])
    report = wrapped.last_report()
    assert (report.n_items_total, report.n_items_cached, report.n_items_sent) == (3, 3, 0)
    assert report.calls == ()
    assert inner.sent == []
    by_key = dict(zip(text_keys(["a", "b", "c"]), ("a", "b", "c"), strict=True))
    assert set(report.hits) == set(by_key)
    sizes = sorted((hit.batch_size, hit.usage["input_tokens"]) for hit in report.hits.values())
    assert sizes == [(1, 10), (2, 20), (2, 20)]
    assert {hit.model_id_returned for hit in report.hits.values()} == {MODEL}


def test_write_only_reports_nothing_cached_even_when_entries_exist(cache: DiskCache) -> None:
    make_embedder(cache, CacheMode.READ_WRITE)[0].embed_documents(["a", "b"])
    wrapped, _ = make_embedder(cache, CacheMode.WRITE_ONLY)
    wrapped.embed_documents(["a", "b"])
    report = wrapped.last_report()
    assert (report.n_items_total, report.n_items_cached, report.n_items_sent) == (2, 0, 2)
    assert len(report.calls) == 1 and report.hits == {}


def test_off_reports_nothing_cached_and_read_only_everything(cache: DiskCache) -> None:
    make_embedder(cache, CacheMode.READ_WRITE)[0].embed_documents(["a", "b"])
    off, _ = make_embedder(cache, CacheMode.OFF)
    off.embed_documents(["a", "b"])
    assert (off.last_report().n_items_cached, off.last_report().n_items_sent) == (0, 2)
    read_only, inner = make_embedder(cache, CacheMode.READ_ONLY)
    read_only.embed_documents(["a", "b"])
    report = read_only.last_report()
    assert (report.n_items_cached, report.n_items_sent, report.calls) == (2, 0, ())
    assert inner.sent == []
    with pytest.raises(CacheMissError):
        read_only.embed_documents(["c"])


def test_duplicates_count_as_slots_but_a_miss_is_sent_once(cache: DiskCache) -> None:
    wrapped, _ = make_embedder(cache, CacheMode.READ_WRITE)
    wrapped.embed_documents(["a"])
    wrapped.embed_documents(["a", "a", "b", "b"])
    report = wrapped.last_report()
    assert len(report.keys) == 4 and report.keys[0] == report.keys[1]
    assert (report.n_items_total, report.n_items_cached, report.n_items_sent) == (4, 2, 1)


def test_an_empty_call_reports_zero_items(cache: DiskCache) -> None:
    wrapped, _ = make_embedder(cache, CacheMode.READ_WRITE)
    wrapped.embed_queries([])
    report = wrapped.last_report()
    assert (report.keys, report.n_items_total, report.n_items_cached, report.n_items_sent, report.calls) == (
        (),
        0,
        0,
        0,
        (),
    )


def test_without_a_reader_the_report_has_no_call_meta_and_null_hit_fields(cache: DiskCache) -> None:
    wrapped = CachingEmbedder(StubEmbedder(), cache, mode=CacheMode.READ_WRITE, scope=embed_scope())
    wrapped.embed_documents(["a"])
    assert wrapped.last_report().calls == ()
    wrapped.embed_documents(["a"])
    (hit,) = wrapped.last_report().hits.values()
    assert (hit.model_id_returned, hit.usage) == (None, None)


# --- image embedder ----------------------------------------------------------------------------


def test_image_embedder_report(cache: DiskCache) -> None:
    wrapped, inner = make_image_embedder(cache, CacheMode.READ_WRITE, batch_limit=2)
    wrapped.embed_image_queries(IMAGES[:1])
    wrapped.embed_image_queries(IMAGES[:4])
    report = wrapped.last_report()
    expected_keys = tuple(
        cache_key(image_scope().request({"image_sha512": sha512_hex(image)}, {"input_type": "query"}))
        for image in IMAGES[:4]
    )
    assert report.keys == expected_keys
    assert (report.n_items_total, report.n_items_cached, report.n_items_sent) == (4, 1, 3)
    assert len(report.calls) == 2 and len(inner.sent) == 3
    assert report.calls[0].usage == {"image_tokens": 200}


# --- rerank ------------------------------------------------------------------------------------


def test_rerank_of_100_documents_with_30_cached_reports_30_cached(cache: DiskCache) -> None:
    wrapped, inner = make_reranker(cache, CacheMode.READ_WRITE)
    documents = [f"d{i}" for i in range(100)]
    wrapped.rerank_scores("q", documents[:30])
    inner.sent.clear()
    wrapped.rerank_scores("q", documents)
    report = wrapped.last_report()
    assert (report.n_items_total, report.n_items_cached, report.n_items_sent) == (100, 30, 70)
    assert len(report.calls) == 1 and report.calls[0].usage == {"input_tokens": 490}
    assert len(report.hits) == 30 and len(report.keys) == 100
    assert all(hit.batch_size == 30 and hit.model_id_returned == MODEL for hit in report.hits.values())


def test_whole_request_rerank_reports_documents_as_items(cache: DiskCache) -> None:
    inner = StubReranker()
    wrapped = CachingRerankClient(
        inner,
        cache,
        mode=CacheMode.READ_WRITE,
        scope=rerank_scope(),
        pointwise=False,
        read_call=lambda: call_meta(inner.last_usage),
    )
    documents = ["a", "b", "c"]
    wrapped.rerank_scores("q", documents)
    first = wrapped.last_report()
    assert (first.n_items_total, first.n_items_cached, first.n_items_sent) == (3, 0, 3)
    assert len(first.calls) == 1 and len(first.keys) == 1
    wrapped.rerank_scores("q", documents)
    again = wrapped.last_report()
    assert (again.n_items_total, again.n_items_cached, again.n_items_sent, again.calls) == (3, 3, 0, ())
    (hit,) = again.hits.values()
    assert hit.batch_size == 3 and hit.usage == {"input_tokens": 21}
    wrapped.rerank_scores("q", [])
    assert wrapped.last_report().n_items_total == 0


# --- connector records through the report -----------------------------------------------------


def assert_record(record: CallRecord) -> None:
    assert (record.attempts, record.ms, record.connection_reused) == (1, 1.0, True)


def test_the_cohere_embedders_expose_the_call_record_through_the_report(cache: DiskCache) -> None:
    embedder, _ = make_cohere_embedder()
    text = CachingEmbedder(
        embedder,
        cache,
        mode=CacheMode.READ_WRITE,
        scope=embedder.cache_scope("embed_text", NO_PROXY),
        read_call=embedder.read_call,
    )
    text.embed_documents(["a", "b", "c"])
    report = text.last_report()
    assert len(report.calls) == 2  # batch_size_text is 2
    assert_record(report.calls[0].record)
    image = CachingImageEmbedder(
        embedder,
        cache,
        mode=CacheMode.READ_WRITE,
        scope=embedder.cache_scope("embed_image", NO_PROXY),
        read_call=embedder.read_call,
    )
    image.embed_image_queries([IMAGE_A, IMAGE_B])
    assert_record(image.last_report().calls[0].record)
    assert embedder.read_call() == image.last_report().calls[-1]


def test_the_cohere_reranker_exposes_the_call_record_through_the_report(cache: DiskCache) -> None:
    reranker, _ = make_cohere_reranker()
    wrapped = CachingRerankClient(
        reranker,
        cache,
        mode=CacheMode.READ_WRITE,
        scope=reranker.cache_scope(NO_PROXY),
        pointwise=True,
        read_call=reranker.read_call,
    )
    wrapped.rerank_scores("q", ["a", "b"])
    (call,) = wrapped.last_report().calls
    assert_record(call.record)
    assert call.usage == {"search_units": 1}


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_the_captioners_expose_the_call_record_through_the_report(
    provider: str, prompt_file: Path, cache: DiskCache
) -> None:
    cached, inner, _ = make_cached(provider, prompt_file, cache)
    caption = cached.caption(IMAGE)
    report = cached.last_report()
    assert (report.n_items_total, report.n_items_cached, report.n_items_sent) == (1, 0, 1)
    (call,) = report.calls
    assert_record(call.record)
    assert call.record is caption.record
    cached.caption(IMAGE)
    again = cached.last_report()
    assert (again.n_items_cached, again.n_items_sent, again.calls) == (1, 0, ())
    (hit,) = again.hits.values()
    assert hit.usage == call.usage and hit.model_id_returned == call.model_id_returned and hit.batch_size == 1
    assert inner.read_call() == call


def test_a_refused_caption_is_reported_though_never_stored(prompt_file: Path, cache: DiskCache) -> None:
    body = openai_reply(None, finish="content_filter")
    cached, _, http = make_cached("openai", prompt_file, cache, body=body)
    assert cached.caption(IMAGE).refused
    report = cached.last_report()
    assert (report.n_items_total, report.n_items_cached, report.n_items_sent) == (1, 0, 1)
    assert len(report.calls) == 1 and cache.all_keys() == []
    assert report.failure is None  # a refusal is a result, not a failure
    assert len(http.sent) == 1


def test_caption_report_in_write_only_mode_ignores_stored_entries(prompt_file: Path, cache: DiskCache) -> None:
    make_cached("openai", prompt_file, cache)[0].caption(IMAGE)
    cached, _, _ = make_cached("openai", prompt_file, cache, mode=CacheMode.WRITE_ONLY)
    cached.caption(IMAGE)
    report = cached.last_report()
    assert (report.n_items_cached, report.n_items_sent) == (0, 1)


# --- one builder per connector -----------------------------------------------------------------


def test_a_parameter_added_to_the_embed_request_reaches_the_body_and_the_key() -> None:
    class Extended(CohereEmbedder):
        def _request_params(self) -> dict[str, Any]:
            return {**super()._request_params(), "priority": 7}

    http = FakeHttp(embed_body)
    plain = CohereEmbedder(embed_config(), http, timeout_s=TIMEOUT_S)
    extended = Extended(embed_config(), http, timeout_s=TIMEOUT_S)
    extended.embed_queries(["x"])
    assert http.sent[0].payload["priority"] == 7
    for call_type in ("embed_text", "embed_image"):
        before = plain.cache_scope(call_type, NO_PROXY).request({"text": "x"})
        after = extended.cache_scope(call_type, NO_PROXY).request({"text": "x"})
        assert cache_key(before) != cache_key(after)
        assert after["params"]["priority"] == 7


def test_a_parameter_added_to_the_rerank_request_reaches_the_body_and_the_key() -> None:
    class Extended(CohereReranker):
        def _request_params(self) -> dict[str, Any]:
            return {**super()._request_params(), "priority": 7}

    http = FakeHttp(rerank_body)
    plain = CohereReranker(rerank_config(), http, timeout_s=TIMEOUT_S)
    extended = Extended(rerank_config(), http, timeout_s=TIMEOUT_S)
    extended.rerank_scores("q", ["a"])
    assert http.sent[0].payload["priority"] == 7
    request = {"query": "q", "document": "a"}
    assert cache_key(plain.cache_scope(NO_PROXY).request(request)) != cache_key(
        extended.cache_scope(NO_PROXY).request(request)
    )


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_every_vlm_request_parameter_reaches_the_body_and_the_key(provider: str, prompt_file: Path) -> None:
    captioner, http = make(provider, prompt_file)
    captioner.caption(IMAGE)
    (sent,) = http.sent
    body = json.dumps(sent.payload)
    params = captioner._request_params()
    assert json.dumps(params["prompt"])[1:-1] in body and "150" in body
    assert dict(captioner.cache_scope(NO_PROXY).params) == {
        key: (dict(value) if isinstance(value, Mapping) else value) for key, value in params.items()
    }
    changed, _ = make(provider, prompt_file, temperature=0.5, max_tokens=151)
    assert changed._request_params()["temperature"] == 0.5
    request = {"image_sha512": sha512_hex(IMAGE)}
    assert cache_key(changed.cache_scope(NO_PROXY).request(request)) != cache_key(
        captioner.cache_scope(NO_PROXY).request(request)
    )


def test_a_null_embed_parameter_is_in_the_key_but_not_in_the_body() -> None:
    embedder, http = make_cohere_embedder(output_dimension=None)
    embedder.embed_queries(["x"])
    assert "output_dimension" not in http.sent[0].payload
    assert embedder.cache_scope("embed_text", NO_PROXY).params["output_dimension"] is None


# --- one home each -----------------------------------------------------------------------------


def test_sha512_hex_is_the_lowercase_hex_digest() -> None:
    assert sha512_hex(b"") == (
        "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce"
        "47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e"
    )


def test_call_types_live_in_models() -> None:
    assert "embed_text" in CALL_TYPES and "local_embed" in CALL_TYPES


def test_the_output_dimension_refusal_has_one_message() -> None:
    embedder, _ = make_cohere_embedder(output_dimension=None)
    with pytest.raises(ConfigError, match="models.embed.output_dimension is null"):
        embedder.dim  # noqa: B018
    with pytest.raises(ConfigError, match="models.embed.output_dimension is null"):
        output_dimension_of(embed_config(output_dimension=None))
    assert output_dimension_of(embed_config()) == embed_config().output_dimension


def test_the_rerank_billing_units_have_one_home() -> None:
    assert set(RERANK_BILLED_FIELD) == {"tokens", "search_units"}


@pytest.mark.parametrize("unit", sorted(RERANK_BILLED_FIELD))
def test_each_billing_unit_requires_its_billed_field(unit: str) -> None:
    reranker, _ = make_cohere_reranker(lambda payload: rerank_body(payload, billed={"other": 1}), billing_unit=unit)
    with pytest.raises(ProviderError) as info:
        reranker.rerank_scores("q", ["a"])
    assert info.value.error_code == "invalid_response"
    assert RERANK_BILLED_FIELD[unit] in str(info.value)


# --- a request that completed is reported even when its response is unusable -------------------


def test_a_wrong_vector_count_still_reports_the_completed_requests_call_meta(cache: DiskCache) -> None:
    class ShortEmbedder(StubEmbedder):
        def _embed(self, texts: Sequence[str], kind: str) -> list[list[float]]:
            return super()._embed(texts, kind)[:-1]

    inner = ShortEmbedder()
    wrapped = CachingEmbedder(
        inner, cache, mode=CacheMode.READ_WRITE, scope=embed_scope(), read_call=lambda: call_meta(inner.last_usage)
    )
    with pytest.raises(ValueError, match="responses for 2 items"):
        wrapped.embed_documents(["a", "b"])
    report = wrapped.last_report()
    assert [call.usage for call in report.calls] == [{"input_tokens": 20}]
    assert report.failure == CallFailure("ValueError", None, None)
    assert stored_entries(cache) == []


def test_a_wrong_score_count_in_whole_request_mode_still_reports_the_call_meta(cache: DiskCache) -> None:
    inner = StubReranker()
    inner.truncate = True
    wrapped = CachingRerankClient(
        inner,
        cache,
        mode=CacheMode.READ_WRITE,
        scope=rerank_scope(),
        pointwise=False,
        read_call=lambda: call_meta(inner.last_usage),
    )
    with pytest.raises(ValueError, match="scores for 3 documents"):
        wrapped.rerank_scores("q", ["a", "b", "c"])
    report = wrapped.last_report()
    assert [call.usage for call in report.calls] == [{"input_tokens": 21}]
    assert (report.n_items_total, report.n_items_sent) == (3, 3)
    assert report.failure == CallFailure("ScoreCountError", None, None)
    assert stored_entries(cache) == []


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_the_connector_body_is_a_function_of_model_image_media_type_and_params(
    provider: str, prompt_file: Path
) -> None:
    captioner, _ = make(provider, prompt_file)
    cls = type(captioner)
    body = cls._connector_body("model-x", "QUJD", "image/png", captioner._request_params())
    text = json.dumps(body)
    assert "model-x" in text or provider == "gemini"  # Gemini carries the model in the URL path
    assert "QUJD" in text and "image/png" in text and "image/jpeg" not in text
