"""Cohere connector tests with fake HTTP responses, no network (DESIGN.md §4.1, §4.3, §5.6, §9.4)."""

from __future__ import annotations

import base64
import logging
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from benchmark.common.cache import (
    CacheMode,
    CachingEmbedder,
    CachingImageEmbedder,
    CachingRerankClient,
    DiskCache,
)
from benchmark.common.determinism import derive_rng
from benchmark.common.models import CallRecord
from benchmark.common.protocols import Embedder, ImageEmbedder, RerankClient
from benchmark.config import (
    ConfigError,
    EmbedConfig,
    HttpConfig,
    HttpTimeouts,
    IndexRateLimits,
    ProxyConfig,
    RerankConfig,
    Secret,
)
from benchmark.providers.inference import (
    CohereEmbedder,
    CohereReranker,
    HttpClient,
    JsonResponse,
    ProviderError,
    RateLimiter,
    _walk,
)

KEY_VAR = "TEST_COHERE_KEY"
KEY_VALUE = "sk-test-secret-value"
DIM = 4
ABS_TOL = 1e-6
TIMEOUT_S = 30.0
NO_PROXY = ProxyConfig(layer=None, epoch=None)
HTTP_CONFIG = HttpConfig(
    timeout_s=HttpTimeouts(vlm=60.0, embed=30.0, rerank=30.0),
    fetch_workers=1,
    max_retries=3,
    backoff_base_s=1.0,
    backoff_cap_s=4.0,
    index_rate_limit_per_min=IndexRateLimits(text=None, image=None),
)
IMAGE_A = b"\xff\xd8 image a"
IMAGE_B = b"\xff\xd8 image b"


def embed_config(**overrides: Any) -> EmbedConfig:
    fields: dict[str, Any] = {
        "provider": "cohere",
        "model_id": "embed-v5.0-pro",
        "base_url": "https://api.cohere.com",
        "api_key": Secret(KEY_VAR),
        "output_dimension": DIM,
        "embedding_type": "float",
        "truncate": "NONE",
        "batch_size_text": 2,
        "batch_size_image": 2,
    }
    return EmbedConfig(**{**fields, **overrides})


def rerank_config(**overrides: Any) -> RerankConfig:
    fields: dict[str, Any] = {
        "provider": "cohere",
        "model_id": "rerank-v5.0-pro",
        "base_url": "https://api.cohere.com",
        "api_key": Secret(KEY_VAR),
        "max_tokens_per_doc": 4096,
        "query_budget_tokens": 0,
        "billing_unit": "search_units",
        "pointwise_tolerance": 1e-3,
        "pointwise_cache": True,
    }
    return RerankConfig(**{**fields, **overrides})


@dataclass
class Sent:
    url: str
    payload: dict[str, Any]
    headers: dict[str, str]
    provider: str
    timeout_s: float
    via_proxy: bool
    usage_path: tuple[str, ...]
    rate_limiter: RateLimiter | None


class FakeHttp(HttpClient):
    """An ``HttpClient`` whose ``post_json`` answers from ``responder`` and records what it got."""

    def __init__(self, responder: Callable[[Mapping[str, Any]], dict[str, Any]]) -> None:
        super().__init__(HTTP_CONFIG, rng=derive_rng(1, "fake-http"))
        self.responder = responder
        self.sent: list[Sent] = []
        #: ``X-Cache`` value of the n-th request (1-based) given its payload; ``None``: no header.
        self.cache_status: Callable[[Mapping[str, Any], int], str | None] = lambda _payload, _n: None

    def post_json(
        self,
        url: str,
        payload: Mapping[str, Any],
        *,
        headers: Mapping[str, str],
        provider: str,
        timeout_s: float,
        via_proxy: bool = False,
        usage_path: Sequence[str] = ("usage",),
        rate_limiter: RateLimiter | None = None,
    ) -> JsonResponse:
        self.sent.append(
            Sent(url, dict(payload), dict(headers), provider, timeout_s, via_proxy, tuple(usage_path), rate_limiter)
        )
        body = self.responder(payload)
        record = CallRecord(
            attempts=1,
            failed_attempts=(),
            ms=1.0,
            ms_incl_retries=1.0,
            usage=_walk(body, usage_path),
            connection_reused=True,
            stale_reconnects=0,
            error_code=None,
            cache_status=self.cache_status(payload, len(self.sent)),
        )
        return JsonResponse(body, record)


def vector_bytes(vec: Sequence[float]) -> bytes:
    return np.asarray(vec, dtype="<f4").tobytes()


def vector(seed: int, *, norm: float = 3.0, dim: int = DIM) -> list[float]:
    raw = np.arange(1, dim + 1, dtype=np.float64) * (seed + 1)
    return (raw / np.linalg.norm(raw) * norm).tolist()


def embed_body(payload: Mapping[str, Any], *, norm: float = 3.0, dim: int = DIM, **meta: Any) -> dict[str, Any]:
    inputs = payload.get("texts") or payload.get("images") or []
    billed = {"input_tokens": 10 * len(inputs), "image_tokens": 100 * len(inputs), **meta}
    return {
        "id": "x",
        "embeddings": {"float": [vector(i, norm=norm, dim=dim) for i in range(len(inputs))]},
        "meta": {"api_version": {"version": "2"}, "billed_units": billed},
    }


@pytest.fixture
def cache(tmp_path: Path) -> Iterator[DiskCache]:
    store = DiskCache(tmp_path / "cache.sqlite")
    yield store
    store.close()


@pytest.fixture(autouse=True)
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KEY_VAR, KEY_VALUE)


def make_embedder(
    responder: Callable[[Mapping[str, Any]], dict[str, Any]] = embed_body, **config: Any
) -> tuple[CohereEmbedder, FakeHttp]:
    http = FakeHttp(responder)
    return CohereEmbedder(embed_config(**config), http, timeout_s=TIMEOUT_S), http


# --- embedder: requests ------------------------------------------------------------------------


def test_text_request_body_url_headers_and_timeout() -> None:
    embedder, http = make_embedder()
    embedder.embed_documents(["red chair", "blue table"])
    (sent,) = http.sent
    assert sent.url == "https://api.cohere.com/v2/embed"
    assert sent.payload == {
        "model": "embed-v5.0-pro",
        "texts": ["red chair", "blue table"],
        "input_type": "search_document",
        "embedding_types": ["float"],
        "truncate": "NONE",
        "output_dimension": DIM,
    }
    assert sent.headers == {"Authorization": f"Bearer {KEY_VALUE}"}
    assert sent.provider == "cohere"
    assert sent.timeout_s == TIMEOUT_S
    assert sent.usage_path == ("meta", "billed_units")
    assert sent.via_proxy is False


def test_queries_use_search_query() -> None:
    embedder, http = make_embedder()
    embedder.embed_queries(["a photo caption"])
    assert http.sent[0].payload["input_type"] == "search_query"


def test_base_url_trailing_slash_does_not_double() -> None:
    embedder, http = make_embedder(base_url="https://proxy.example/cohere/")
    embedder.embed_queries(["x"])
    assert http.sent[0].url == "https://proxy.example/cohere/v2/embed"


def test_null_output_dimension_sends_no_dimension() -> None:
    embedder, http = make_embedder(output_dimension=None)
    vectors = embedder.embed_queries(["x"])
    assert "output_dimension" not in http.sent[0].payload
    assert len(vectors[0]) == DIM


def test_image_request_body_is_the_placeholder_shape() -> None:
    # The image request JSON is unconfirmed until DESIGN.md §2 item 7; this pins the placeholder.
    embedder, http = make_embedder()
    embedder.embed_image_queries([IMAGE_A, IMAGE_B])
    (sent,) = http.sent
    expected = [f"data:image/jpeg;base64,{base64.b64encode(data).decode()}" for data in (IMAGE_A, IMAGE_B)]
    assert sent.payload == {
        "model": "embed-v5.0-pro",
        "images": expected,
        "input_type": "search_query",
        "embedding_types": ["float"],
        "truncate": "NONE",
        "output_dimension": DIM,
    }


def test_image_documents_use_search_document() -> None:
    embedder, http = make_embedder()
    embedder.embed_image_documents([IMAGE_A])
    assert http.sent[0].payload["input_type"] == "search_document"


def test_via_proxy_and_rate_limiter_reach_the_client() -> None:
    http = FakeHttp(embed_body)
    limiter = RateLimiter(None)
    embedder = CohereEmbedder(embed_config(), http, timeout_s=TIMEOUT_S, via_proxy=True, rate_limiter=limiter)
    embedder.embed_queries(["x"])
    assert http.sent[0].via_proxy is True
    assert http.sent[0].rate_limiter is limiter


def test_text_batches_follow_batch_size_and_keep_order() -> None:
    def responder(payload: Mapping[str, Any]) -> dict[str, Any]:
        # Vector i of a call encodes the text, so a swapped batch would show.
        vectors = [[float(len(text)), 0.0, 0.0, 0.0] for text in payload["texts"]]
        return {"embeddings": {"float": vectors}, "meta": {"billed_units": {"input_tokens": 1}}}

    embedder, http = make_embedder(responder, batch_size_text=2)
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    vectors = embedder.embed_documents(texts)
    assert [call.payload["texts"] for call in http.sent] == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]
    assert len(vectors) == 5
    assert all(math.isclose(v[0], 1.0, abs_tol=ABS_TOL) for v in vectors)  # normalised
    assert embedder.counters() == {"n_calls": 3, "n_docs": 5, "n_tokens": 3}


def test_image_batches_follow_batch_size_image() -> None:
    embedder, http = make_embedder(batch_size_image=1)
    embedder.embed_image_documents([IMAGE_A, IMAGE_B])
    assert [len(call.payload["images"]) for call in http.sent] == [1, 1]


def test_image_batch_size_null_means_one_image_per_call() -> None:
    # Verify commands and `run` embed query images one per call (DESIGN.md §9.6).
    embedder, http = make_embedder(batch_size_image=None)
    assert embedder.image_batch_limit == 1
    assert len(embedder.embed_image_queries([IMAGE_A])) == 1
    embedder.embed_image_queries([IMAGE_A, IMAGE_B])
    assert [len(call.payload["images"]) for call in http.sent] == [1, 1, 1]


def test_the_connector_exposes_its_batch_limits() -> None:
    embedder, _ = make_embedder(batch_size_text=7, batch_size_image=3)
    assert (embedder.text_batch_limit, embedder.image_batch_limit) == (7, 3)


def test_empty_input_makes_no_call() -> None:
    embedder, http = make_embedder()
    assert embedder.embed_documents([]) == []
    assert embedder.embed_image_queries([]) == []
    assert http.sent == []
    assert embedder.read_call() is None


def test_unsupported_embedding_type_is_a_config_error() -> None:
    with pytest.raises(ConfigError, match="embedding_type"):
        make_embedder(embedding_type="int8")


# --- embedder: normalisation, length checks, usage ---------------------------------------------


def test_vectors_are_l2_normalised_client_side() -> None:
    embedder, _ = make_embedder()
    for vec in embedder.embed_queries(["a", "b"]) + embedder.embed_image_documents([IMAGE_A]):
        assert math.isclose(float(np.linalg.norm(vec)), 1.0, abs_tol=ABS_TOL)


def test_vector_of_norm_3_ranks_like_its_unit_norm_version() -> None:
    docs = np.array([[1.0, 0.0, 0.0, 0.0], [0.6, 0.8, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.1, 0.2, 0.9, 0.3]])
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    direction = np.array([0.5, 0.5, 0.5, 0.5])
    unit = (direction / np.linalg.norm(direction)).tolist()

    def respond(norm: float) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
        return lambda payload: {
            "embeddings": {"float": [[x * norm for x in unit]]},
            "meta": {"billed_units": {"input_tokens": 1}},
        }

    scaled, _ = make_embedder(respond(3.0))
    reference, _ = make_embedder(respond(1.0))
    (scaled_vec,) = scaled.embed_queries(["q"])
    (unit_vec,) = reference.embed_queries(["q"])
    scaled_rank = np.argsort(-(docs @ np.asarray(scaled_vec)), kind="stable")
    unit_rank = np.argsort(-(docs @ np.asarray(unit_vec)), kind="stable")
    assert scaled_rank.tolist() == unit_rank.tolist()
    assert np.allclose(scaled_vec, unit_vec, rtol=0.0, atol=ABS_TOL)


def test_wrong_vector_length_is_invalid_response() -> None:
    embedder, _ = make_embedder(lambda payload: embed_body(payload, dim=DIM + 1))
    with pytest.raises(ProviderError) as info:
        embedder.embed_queries(["x"])
    assert info.value.error_code == "invalid_response"
    assert info.value.record is not None and info.value.record.attempts == 1
    assert str(DIM) in str(info.value) and str(DIM + 1) in str(info.value)


def test_unconfigured_dimension_still_requires_consistent_lengths() -> None:
    def responder(payload: Mapping[str, Any]) -> dict[str, Any]:
        return {"embeddings": {"float": [[1.0, 0.0], [1.0, 0.0, 0.0]]}, "meta": {"billed_units": {"input_tokens": 1}}}

    embedder, _ = make_embedder(responder, output_dimension=None)
    with pytest.raises(ProviderError) as info:
        embedder.embed_queries(["a", "b"])
    assert info.value.error_code == "invalid_response"


def test_wrong_vector_count_is_invalid_response() -> None:
    def responder(payload: Mapping[str, Any]) -> dict[str, Any]:
        return {"embeddings": {"float": [vector(0)]}, "meta": {"billed_units": {"input_tokens": 1}}}

    embedder, _ = make_embedder(responder)
    with pytest.raises(ProviderError) as info:
        embedder.embed_documents(["a", "b"])
    assert info.value.error_code == "invalid_response"


@pytest.mark.parametrize(
    "body",
    [
        {"meta": {"billed_units": {"input_tokens": 1}}},
        {"embeddings": {"int8": [[1.0, 0.0, 0.0, 0.0]]}, "meta": {"billed_units": {"input_tokens": 1}}},
        {"embeddings": {"float": "nope"}, "meta": {"billed_units": {"input_tokens": 1}}},
        {"embeddings": {"float": [[0.0, 0.0, 0.0, 0.0]]}, "meta": {"billed_units": {"input_tokens": 1}}},
        {"embeddings": {"float": [[1.0, "x", 0.0, 0.0]]}, "meta": {"billed_units": {"input_tokens": 1}}},
        {"embeddings": {"float": [[1.0, float("nan"), 0.0, 0.0]]}, "meta": {"billed_units": {"input_tokens": 1}}},
        {"embeddings": {"float": [vector(0)]}},
        {"embeddings": {"float": [vector(0)]}, "meta": {"billed_units": {"input_tokens": "ten"}}},
    ],
    ids=[
        "no_embeddings",
        "no_float_key",
        "not_a_list",
        "zero_norm",
        "non_numeric",
        "nan",
        "no_usage",
        "non_numeric_tokens",
    ],
)
def test_malformed_responses_are_invalid_response(body: dict[str, Any]) -> None:
    embedder, _ = make_embedder(lambda payload: body)
    with pytest.raises(ProviderError) as info:
        embedder.embed_queries(["x"])
    assert info.value.error_code == "invalid_response"


def test_text_usage_counters_and_read_call() -> None:
    embedder, _ = make_embedder(lambda payload: embed_body(payload, model="embed-v5.0-pro"))
    assert embedder.read_call() is None
    embedder.embed_queries(["a", "b"])
    meta = embedder.read_call()
    assert meta is not None
    assert meta.usage == {"input_tokens": 20, "image_tokens": 200, "model": "embed-v5.0-pro"}
    assert meta.model_id_returned is None  # the embed response does not carry a model ID (unconfirmed)
    assert embedder.counters() == {"n_calls": 1, "n_docs": 2, "n_tokens": 20}


def test_image_usage_reads_the_image_token_field() -> None:
    # The image token field is unconfirmed until DESIGN.md §2 item 7.
    embedder, _ = make_embedder()
    embedder.embed_image_queries([IMAGE_A, IMAGE_B])
    assert embedder.counters() == {"n_calls": 1, "n_docs": 2, "n_tokens": 200}


def test_image_response_without_the_image_token_field_is_invalid() -> None:
    def responder(payload: Mapping[str, Any]) -> dict[str, Any]:
        return {"embeddings": {"float": [vector(0)]}, "meta": {"billed_units": {"input_tokens": 5}}}

    embedder, _ = make_embedder(responder)
    with pytest.raises(ProviderError) as info:
        embedder.embed_image_queries([IMAGE_A])
    assert info.value.error_code == "invalid_response"


def test_read_call_describes_only_the_most_recent_call() -> None:
    embedder, _ = make_embedder(lambda payload: embed_body(payload))
    embedder.embed_queries(["a"])
    embedder.embed_queries(["a", "b"])
    meta = embedder.read_call()
    assert meta is not None and meta.usage is not None and meta.usage["input_tokens"] == 20


def test_provider_errors_propagate_and_count_nothing() -> None:
    def responder(payload: Mapping[str, Any]) -> dict[str, Any]:
        raise ProviderError("cohere", 503, "https://api.cohere.com/v2/embed", "busy", error_code="http_503")

    embedder, _ = make_embedder(responder)
    with pytest.raises(ProviderError) as info:
        embedder.embed_queries(["a"])
    assert info.value.error_code == "http_503"
    assert embedder.counters() == {"n_calls": 0, "n_docs": 0, "n_tokens": 0}
    assert embedder.read_call() is None


def test_dim_is_the_configured_dimension_and_null_raises() -> None:
    embedder, _ = make_embedder()
    assert embedder.dim == DIM
    unset, _ = make_embedder(output_dimension=None)
    with pytest.raises(ConfigError, match="output_dimension"):
        _ = unset.dim


def test_id_is_the_model_id_and_protocols_are_declared() -> None:
    embedder, _ = make_embedder()
    assert embedder.id == "embed-v5.0-pro"
    # Declared, not merely structural (CLAUDE.md, Conventions): the protocols are real bases.
    assert Embedder in CohereEmbedder.__mro__ and ImageEmbedder in CohereEmbedder.__mro__
    assert RerankClient in CohereReranker.__mro__
    assert isinstance(embedder, Embedder) and isinstance(embedder, ImageEmbedder)


# --- secrets -----------------------------------------------------------------------------------


def test_secret_is_read_on_first_use_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(KEY_VAR)
    embedder, http = make_embedder()  # constructing never reads the environment
    with pytest.raises(ConfigError, match=KEY_VAR):
        embedder.embed_queries(["a"])
    assert http.sent == []
    monkeypatch.setenv(KEY_VAR, KEY_VALUE)
    embedder.embed_queries(["a"])
    monkeypatch.setenv(KEY_VAR, "rotated")
    embedder.embed_queries(["b"])
    assert [call.headers["Authorization"] for call in http.sent] == [f"Bearer {KEY_VALUE}"] * 2


def test_secret_never_reaches_logs_or_errors(caplog: pytest.LogCaptureFixture) -> None:
    embedder, _ = make_embedder(lambda payload: embed_body(payload, dim=DIM + 1))
    with caplog.at_level(logging.DEBUG), pytest.raises(ProviderError) as info:
        embedder.embed_queries(["a"])
    assert KEY_VALUE not in str(info.value) and KEY_VALUE not in info.value.body
    assert KEY_VALUE not in caplog.text


# --- cache scopes ------------------------------------------------------------------------------


def test_embedder_cache_scopes() -> None:
    embedder, _ = make_embedder()
    text = embedder.cache_scope("embed_text", NO_PROXY)
    image = embedder.cache_scope("embed_image", ProxyConfig(layer="L1", epoch=3))
    assert text.namespace == "embed_text/embed-v5.0-pro"
    assert image.namespace == "embed_image/embed-v5.0-pro/L1@3"
    assert (text.provider, text.api_path, text.base_url) == ("cohere", "/v2/embed", "https://api.cohere.com")
    assert dict(text.params) == {"output_dimension": DIM, "embedding_types": ("float",), "truncate": "NONE"}
    with pytest.raises(ValueError, match="embed_text"):
        embedder.cache_scope("rerank", NO_PROXY)


def test_a_chunked_decorator_stores_one_api_request_per_batch_record(cache: DiskCache) -> None:
    embedder, http = make_embedder(batch_size_text=2)
    cached = CachingEmbedder(
        embedder,
        cache,
        mode=CacheMode.READ_WRITE,
        scope=embedder.cache_scope("embed_text", NO_PROXY),
        read_call=embedder.read_call,
    )
    cached.embed_documents(["a", "b", "c", "d", "e"])
    assert [len(call.payload["texts"]) for call in http.sent] == [2, 2, 1]
    entries = cache.get_many(
        "embed_text/embed-v5.0-pro",
        [key for _, key in cache.all_keys()],
    )
    usage = sorted((e["batch"]["batch_size"], e["batch"]["usage"]["input_tokens"]) for e in entries.values())
    assert usage == [(1, 10), (2, 20), (2, 20), (2, 20), (2, 20)]


def test_embedder_scope_changes_with_the_output_dimension() -> None:
    small, _ = make_embedder(output_dimension=256)
    large, _ = make_embedder(output_dimension=1024)
    assert small.cache_scope("embed_text", NO_PROXY).params != large.cache_scope("embed_text", NO_PROXY).params


def test_cached_image_embedder_over_the_connector(cache: DiskCache) -> None:
    embedder, http = make_embedder()
    cached = CachingImageEmbedder(
        embedder,
        cache,
        mode=CacheMode.READ_WRITE,
        scope=embedder.cache_scope("embed_image", NO_PROXY),
        read_call=embedder.read_call,
    )
    first = cached.embed_image_queries([IMAGE_A, IMAGE_B])
    again = cached.embed_image_queries([IMAGE_A, IMAGE_B])
    as_document = cached.embed_image_documents([IMAGE_A])
    assert [vector_bytes(v) for v in again] == [vector_bytes(v) for v in first]
    assert len(as_document) == 1
    assert [call.payload["input_type"] for call in http.sent] == ["search_query", "search_document"]


# --- reranker ----------------------------------------------------------------------------------


def rerank_body(
    payload: Mapping[str, Any], *, order: Sequence[int] | None = None, billed: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    n_docs = len(payload["documents"])
    indexes = list(order) if order is not None else list(reversed(range(n_docs)))  # relevance order, not input order
    return {
        "id": "r",
        "results": [{"index": i, "relevance_score": 0.1 * (i + 1)} for i in indexes],
        "meta": {"billed_units": {"search_units": 1} if billed is None else dict(billed)},
    }


def make_reranker(
    responder: Callable[[Mapping[str, Any]], dict[str, Any]] = rerank_body, **config: Any
) -> tuple[CohereReranker, FakeHttp]:
    http = FakeHttp(responder)
    return CohereReranker(rerank_config(**config), http, timeout_s=TIMEOUT_S), http


def test_rerank_request_body() -> None:
    reranker, http = make_reranker()
    reranker.rerank_scores("red chair", ["d0", "d1", "d2"])
    (sent,) = http.sent
    assert sent.url == "https://api.cohere.com/v2/rerank"
    assert sent.payload == {
        "model": "rerank-v5.0-pro",
        "query": "red chair",
        "documents": ["d0", "d1", "d2"],
        "top_n": 3,
        "max_tokens_per_doc": 4096,
    }
    assert sent.headers == {"Authorization": f"Bearer {KEY_VALUE}"}
    assert sent.timeout_s == TIMEOUT_S
    assert sent.usage_path == ("meta", "billed_units")


def test_top_n_follows_the_document_count() -> None:
    reranker, http = make_reranker()
    reranker.rerank_scores("q", ["a", "b"])
    assert http.sent[0].payload["top_n"] == 2


def test_scores_are_realigned_to_input_order() -> None:
    reranker, _ = make_reranker(lambda payload: rerank_body(payload, order=[2, 0, 3, 1]))
    scores = reranker.rerank_scores("q", ["d0", "d1", "d2", "d3"])
    assert len(scores) == 4
    for index, score in enumerate(scores):
        assert math.isclose(score, 0.1 * (index + 1), abs_tol=ABS_TOL)


def test_a_missing_index_raises() -> None:
    reranker, _ = make_reranker(lambda payload: rerank_body(payload, order=[0, 2]))
    with pytest.raises(ProviderError) as info:
        reranker.rerank_scores("q", ["d0", "d1", "d2"])
    assert info.value.error_code == "invalid_response"
    assert "1" in str(info.value)


@pytest.mark.parametrize(
    "results",
    [
        [{"index": 0, "relevance_score": 0.5}, {"index": 0, "relevance_score": 0.4}],
        [{"index": 0, "relevance_score": 0.5}, {"index": 7, "relevance_score": 0.4}],
        [{"index": 0, "relevance_score": 0.5}, {"index": -1, "relevance_score": 0.4}],
        [{"index": 0, "relevance_score": 0.5}, {"index": 1, "relevance_score": "high"}],
        [{"index": 0, "relevance_score": 0.5}, {"relevance_score": 0.4}],
        [{"index": 0, "relevance_score": 0.5}, {"index": 1, "relevance_score": float("nan")}],
    ],
    ids=["duplicate_index", "index_out_of_range", "negative_index", "non_numeric_score", "no_index", "nan_score"],
)
def test_malformed_rerank_results_are_invalid_response(results: list[dict[str, Any]]) -> None:
    body = {"results": results, "meta": {"billed_units": {"search_units": 1}}}
    reranker, _ = make_reranker(lambda payload: body)
    with pytest.raises(ProviderError) as info:
        reranker.rerank_scores("q", ["d0", "d1"])
    assert info.value.error_code == "invalid_response"


def test_response_without_results_is_invalid_response() -> None:
    reranker, _ = make_reranker(lambda payload: {"meta": {"billed_units": {"search_units": 1}}})
    with pytest.raises(ProviderError) as info:
        reranker.rerank_scores("q", ["d0"])
    assert info.value.error_code == "invalid_response"


def test_wrong_billed_unit_is_invalid_response() -> None:
    # The unit names are unconfirmed until DESIGN.md §2 item 8; the check is on the configured unit.
    reranker, _ = make_reranker(
        lambda payload: rerank_body(payload, billed={"input_tokens": 120}), billing_unit="search_units"
    )
    with pytest.raises(ProviderError) as info:
        reranker.rerank_scores("q", ["d0", "d1"])
    assert info.value.error_code == "invalid_response"
    assert "search_units" in str(info.value)


def test_missing_billed_units_is_invalid_response() -> None:
    reranker, _ = make_reranker(lambda payload: {**rerank_body(payload), "meta": {}})
    with pytest.raises(ProviderError) as info:
        reranker.rerank_scores("q", ["d0"])
    assert info.value.error_code == "invalid_response"


def test_token_billing_unit_is_checked_on_every_response() -> None:
    calls = {"n": 0}

    def responder(payload: Mapping[str, Any]) -> dict[str, Any]:
        calls["n"] += 1
        billed = {"input_tokens": 50} if calls["n"] == 1 else {"search_units": 1}
        return rerank_body(payload, billed=billed)

    reranker, _ = make_reranker(responder, billing_unit="tokens")
    reranker.rerank_scores("q", ["d0"])
    with pytest.raises(ProviderError) as info:
        reranker.rerank_scores("q", ["d0"])
    assert info.value.error_code == "invalid_response"


def test_null_billing_unit_skips_the_unit_check() -> None:
    # The verify commands run before section 2 item 8 sets billing_unit (DESIGN.md §9.6).
    reranker, _ = make_reranker(lambda payload: {**rerank_body(payload), "meta": {}}, billing_unit=None)
    assert len(reranker.rerank_scores("q", ["d0", "d1"])) == 2


def test_rerank_usage_read_call_and_counters() -> None:
    reranker, _ = make_reranker()
    assert reranker.read_call() is None
    reranker.rerank_scores("q", ["d0", "d1", "d2"])
    meta = reranker.read_call()
    assert meta is not None and meta.usage == {"search_units": 1}
    assert reranker.counters() == {"n_calls": 1, "n_docs": 3, "n_tokens": 0}


def test_rerank_empty_documents_makes_no_call() -> None:
    reranker, http = make_reranker()
    assert reranker.rerank_scores("q", []) == []
    assert http.sent == []


def test_rerank_scope_matches_the_caching_client_expectations(cache: DiskCache) -> None:
    reranker, http = make_reranker()
    scope = reranker.cache_scope(NO_PROXY)
    assert scope.namespace == "rerank/rerank-v5.0-pro"
    assert (scope.api_path, scope.base_url) == ("/v2/rerank", "https://api.cohere.com")
    assert dict(scope.params) == {"max_tokens_per_doc": 4096}  # no top_n: a partial hit sends fewer documents
    cached = CachingRerankClient(
        reranker, cache, mode=CacheMode.READ_WRITE, scope=scope, pointwise=True, read_call=reranker.read_call
    )
    first = cached.rerank_scores("q", ["d0", "d1"])
    second = cached.rerank_scores("q", ["d1", "d2"])  # d1 cached: only d2 is sent
    assert [call.payload["documents"] for call in http.sent] == [["d0", "d1"], ["d2"]]
    assert math.isclose(second[0], first[1], abs_tol=ABS_TOL)


def test_rerank_secret_is_read_on_first_use(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(KEY_VAR)
    reranker, http = make_reranker()
    with pytest.raises(ConfigError, match=KEY_VAR):
        reranker.rerank_scores("q", ["d0"])
    assert http.sent == []


def test_a_response_model_id_is_recorded_as_model_id_returned() -> None:
    # Pins _MODEL_ID_FIELD, unconfirmed until DESIGN.md §2 items 7 and 8.
    embedder, _ = make_embedder(lambda payload: {**embed_body(payload), "model": "embed-v5.0-pro"})
    embedder.embed_queries(["a"])
    meta = embedder.read_call()
    assert meta is not None and meta.model_id_returned == "embed-v5.0-pro"
    reranker, _ = make_reranker(lambda payload: {**rerank_body(payload), "model": "rerank-v5.0-pro"})
    reranker.rerank_scores("q", ["d"])
    meta = reranker.read_call()
    assert meta is not None and meta.model_id_returned == "rerank-v5.0-pro"
