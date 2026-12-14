"""Local SQLite cache and the ``bench cache`` commands (DESIGN.md §5.9, §9.4 ``cache``)."""

from __future__ import annotations

import dataclasses
import hashlib
import sqlite3
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from benchmark.common.cache import (
    BUSY_TIMEOUT_MS,
    CACHE_FORMAT,
    CacheCorruptionError,
    CacheMissError,
    CacheMode,
    CacheScope,
    CachingEmbedder,
    CachingImageEmbedder,
    CachingRerankClient,
    CallMeta,
    Computed,
    DiskCache,
    _serve_cached,
    _Tally,
    cache_key,
    decode_vector,
    encode_vector,
    verify_cache,
)
from benchmark.common.models import CallRecord
from benchmark.common.protocols import Embedder, ImageEmbedder, RerankClient
from benchmark.config import load_config
from scripts import cache_purge, cache_stats, cache_verify
from tests.fixture_files import FIXTURE_CONFIG

REPO_ROOT = Path(__file__).resolve().parents[2]
ABS_TOL = 1e-6
LARGE_LIMIT = 1000  # a limit no test batch reaches, where chunking is not exercised


def call_meta(usage: Mapping[str, Any] | None, model_id: str | None = "returned-model") -> CallMeta:
    """A :class:`CallMeta` whose record carries ``usage``; the timing fields are fixed test values."""
    record = CallRecord(
        attempts=1,
        failed_attempts=(),
        ms=12.5,
        ms_incl_retries=12.5,
        usage=usage,
        connection_reused=True,
        stale_reconnects=0,
        error_code=None,
        cache_status=None,
    )
    return CallMeta(record, model_id)


# --- stubs: outputs derived from the inputs, so a dropped key field changes a number ------------


class StubEmbedder(Embedder):
    def __init__(self, *, dim: int = 4, tokens_per_item: int = 10, batch_limit: int = LARGE_LIMIT) -> None:
        self.id = "stub"
        self._batch_limit = batch_limit
        self._dim = dim
        self._tokens_per_item = tokens_per_item
        self.sent: list[list[str]] = []
        self.fail = False
        self.last_usage: Mapping[str, Any] | None = None

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def text_batch_limit(self) -> int:
        return self._batch_limit

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, "document")

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, "query")

    def _embed(self, texts: Sequence[str], kind: str) -> list[list[float]]:
        self.sent.append(list(texts))
        if self.fail:
            raise RuntimeError("provider error")
        self.last_usage = {"input_tokens": self._tokens_per_item * len(texts)}
        return [
            [b / 255.0 / 3.0 for b in hashlib.sha256(f"{kind}|{t}".encode()).digest()[: self._dim]]
            for t in texts
        ]

    def counters(self) -> dict[str, int]:
        return {"n_calls": len(self.sent)}


class StubImageEmbedder(ImageEmbedder):
    def __init__(self, *, dim: int = 4, tokens_per_item: int = 100, batch_limit: int = LARGE_LIMIT) -> None:
        self.id = "stub-image"
        self._batch_limit = batch_limit
        self._dim = dim
        self._tokens_per_item = tokens_per_item
        self.sent: list[tuple[str, list[bytes]]] = []
        self.fail = False
        self.last_usage: Mapping[str, Any] | None = None

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def image_batch_limit(self) -> int:
        return self._batch_limit

    def embed_image_documents(self, images: Sequence[bytes]) -> list[list[float]]:
        return self._embed(images, "document")

    def embed_image_queries(self, images: Sequence[bytes]) -> list[list[float]]:
        return self._embed(images, "query")

    def _embed(self, images: Sequence[bytes], kind: str) -> list[list[float]]:
        self.sent.append((kind, list(images)))
        if self.fail:
            raise RuntimeError("provider error")
        self.last_usage = {"image_tokens": self._tokens_per_item * len(images)}
        return [
            [b / 255.0 / 3.0 for b in hashlib.sha256(kind.encode() + b"|" + image).digest()[: self._dim]]
            for image in images
        ]

    def counters(self) -> dict[str, int]:
        return {"n_calls": len(self.sent)}


class StubReranker(RerankClient):
    def __init__(self) -> None:
        self.sent: list[tuple[str, list[str]]] = []
        self.fail = False
        self.truncate = False
        self.last_usage: Mapping[str, Any] | None = None

    def rerank_scores(self, query: str, documents: Sequence[str]) -> list[float]:
        self.sent.append((query, list(documents)))
        if self.fail:
            raise RuntimeError("provider error")
        self.last_usage = {"input_tokens": 7 * len(documents)}
        scores = [self.score(query, d) for d in documents]
        return scores[:-1] if self.truncate else scores

    @staticmethod
    def score(query: str, document: str) -> float:
        return int.from_bytes(hashlib.sha256(f"{query}|{document}".encode()).digest()[:4], "big") / 2**32


def vector_bytes(vector: Sequence[float]) -> bytes:
    return np.asarray(vector, dtype="<f4").tobytes()


def embed_scope(**overrides: Any) -> CacheScope:
    fields: dict[str, Any] = {
        "call_type": "embed_text",
        "provider": "cohere",
        "api_path": "/v2/embed",
        "base_url": "https://api.cohere.com",
        "model_id": "embed-v5.0-pro",
        "params": {"dimensions": 1024, "embedding_types": ["float"], "truncate": "NONE"},
    }
    return CacheScope(**{**fields, **overrides})


def image_scope(**overrides: Any) -> CacheScope:
    return embed_scope(call_type="embed_image", **overrides)


def rerank_scope(**overrides: Any) -> CacheScope:
    fields: dict[str, Any] = {
        "call_type": "rerank",
        "provider": "cohere",
        "api_path": "/v2/rerank",
        "base_url": "https://api.cohere.com",
        "model_id": "rerank-v5.0-pro",
        "params": {"max_tokens_per_doc": 4096},
    }
    return CacheScope(**{**fields, **overrides})


@pytest.fixture
def cache(tmp_path: Path) -> DiskCache:
    store = DiskCache(tmp_path / "cache" / "cache.sqlite")
    yield store
    store.close()


def make_embedder(
    cache: DiskCache, mode: CacheMode, scope: CacheScope | None = None, *, batch_limit: int = LARGE_LIMIT
) -> tuple[CachingEmbedder, StubEmbedder]:
    inner = StubEmbedder(batch_limit=batch_limit)
    return (
        CachingEmbedder(
            inner,
            cache,
            mode=mode,
            scope=scope or embed_scope(),
            read_call=lambda: call_meta(inner.last_usage),
        ),
        inner,
    )


def make_reranker(
    cache: DiskCache, mode: CacheMode, *, pointwise: bool = True, ) -> tuple[CachingRerankClient, StubReranker]:
    inner = StubReranker()
    return (
        CachingRerankClient(
            inner,
            cache,
            mode=mode,
            scope=rerank_scope(),
            pointwise=pointwise,
            read_call=lambda: call_meta(inner.last_usage),
        ),
        inner,
    )


def make_image_embedder(
    cache: DiskCache, mode: CacheMode, scope: CacheScope | None = None, *, batch_limit: int = LARGE_LIMIT
) -> tuple[CachingImageEmbedder, StubImageEmbedder]:
    inner = StubImageEmbedder(batch_limit=batch_limit)
    return (
        CachingImageEmbedder(
            inner,
            cache,
            mode=mode,
            scope=scope or image_scope(),
            read_call=lambda: call_meta(inner.last_usage),
        ),
        inner,
    )


def raw_rows(cache: DiskCache) -> list[tuple[str, str, bytes]]:
    return list(cache._conn.execute("SELECT namespace, key, value FROM cache ORDER BY key"))


def stored_entries(cache: DiskCache) -> list[dict[str, Any]]:
    return [
        cache.get_many(ns, [key])[key] for ns, key, _ in raw_rows(cache)
    ]


# --- keys --------------------------------------------------------------------------------------


def test_key_is_sha512_hex_and_ignores_dict_order() -> None:
    a = {"cache_format": 1, "params": {"x": 1, "y": 2}, "inputs": {"text": "t"}}
    b = {"inputs": {"text": "t"}, "params": {"y": 2, "x": 1}, "cache_format": 1}
    assert cache_key(a) == cache_key(b)
    assert len(cache_key(a)) == 128 and cache_key(a) == cache_key(a).lower()
    assert int(cache_key(a), 16) >= 0


def test_scope_request_dict_order_gives_same_key() -> None:
    first = embed_scope(params={"dimensions": 1024, "truncate": "NONE"})
    second = embed_scope(params={"truncate": "NONE", "dimensions": 1024})
    assert cache_key(first.request({"text": "a"})) == cache_key(second.request({"text": "a"}))


@pytest.mark.parametrize(
    "change",
    [
        {"model_id": "embed-v5.1"},
        {"provider": "other"},
        {"api_path": "/v3/embed"},
        {"base_url": "https://proxy.example"},
        {"params": {"dimensions": 512, "embedding_types": ["float"], "truncate": "NONE"}},
        {"params": {"dimensions": 1024, "embedding_types": ["float"], "truncate": "END"}},
    ],
)
def test_key_changes_with_every_scope_field(change: dict[str, Any]) -> None:
    base = cache_key(embed_scope().request({"text": "a"}))
    assert cache_key(embed_scope(**change).request({"text": "a"})) != base


def test_key_changes_with_inputs_prompt_and_image_bytes() -> None:
    vlm = CacheScope("vlm", "p", "/chat", "https://x", "m", {"temperature": 0.0, "max_tokens": 64})
    image = hashlib.sha512(b"image-bytes").hexdigest()
    keys = {
        cache_key(vlm.request({"prompt": "Describe the item.", "image_sha512": image})),
        cache_key(vlm.request({"prompt": "Describe the item!", "image_sha512": image})),
        cache_key(
            vlm.request({"prompt": "Describe the item.", "image_sha512": hashlib.sha512(b"image-bytez").hexdigest()})
        ),
        cache_key(vlm.request({"prompt": "Describe the item.", "image_sha512": image}, {"temperature": 0.5})),
    }
    assert len(keys) == 4


def test_repeat_index_changes_key() -> None:
    vlm = CacheScope("vlm", "p", "/chat", "https://x", "m", {"max_tokens": 64})
    inputs = {"prompt": "p", "image_sha512": "00"}
    keys = {cache_key(vlm.request(inputs, {"repeat_index": i})) for i in range(3)}
    assert len(keys) == 3
    assert cache_key(vlm.request(inputs)) not in keys


def test_request_carries_cache_format() -> None:
    assert embed_scope().request({"text": "a"})["cache_format"] == CACHE_FORMAT


def test_scope_params_are_copied_and_read_only() -> None:
    params: dict[str, Any] = {"embedding_types": ["float"]}
    scope = embed_scope(params=params)
    params["embedding_types"].append("int8")
    assert scope.params["embedding_types"] == ("float",)
    with pytest.raises(TypeError):
        scope.params["x"] = 1  # type: ignore[index]


def test_scope_nested_params_are_read_only() -> None:
    scope = embed_scope(params={"extra_params": {"a": {"b": [1, 2]}}})
    with pytest.raises(TypeError):
        scope.params["extra_params"]["a"]["b"] = 1  # type: ignore[index]
    with pytest.raises(AttributeError):
        scope.params["extra_params"]["a"]["b"].append(3)  # type: ignore[attr-defined]
    request = scope.request({"text": "a"}, {"extra": {"k": [1]}})
    assert type(request["params"]["extra_params"]["a"]) is dict  # plain data, as sent
    assert request["params"]["extra_params"]["a"]["b"] == [1, 2]


def test_dataclasses_replace_gives_a_valid_scope_with_the_same_key() -> None:
    extra = {"reasoning": {"effort": "low", "stops": ["a", "b"]}, "seed": 7}
    scope = CacheScope(
        "vlm", "p", "/chat", "https://x", "m", {"temperature": 0.0, "max_tokens": 64, "extra_params": extra}
    )
    request = {"image_sha512": "ab"}
    pinned = (
        "52d40c0fa4771291b097b84c3d910e4575bd0cd0b96c8592e3d8aff979987ad0"
        "24afcfff9e1b613713171dc47bcb4785000becafb28ef4483cdd346377c0a3b8"
    )
    assert cache_key(scope.request(request)) == pinned
    same = dataclasses.replace(scope)
    assert cache_key(same.request(request)) == pinned
    other = dataclasses.replace(scope, model_id="m2")
    assert other.model_id == "m2"
    assert cache_key(other.request(request)) != pinned


# --- namespaces --------------------------------------------------------------------------------


def test_namespace_plain_and_proxied() -> None:
    assert embed_scope().namespace == "embed_text/embed-v5.0-pro"
    assert embed_scope(proxy_layer="L1", proxy_epoch=3).namespace == "embed_text/embed-v5.0-pro/L1@3"


def test_namespace_proxy_never_applies_to_local_embed() -> None:
    scope = CacheScope(
        "local_embed", "local", None, None, "facebook/dinov2-large@abc", {}, proxy_layer="L1", proxy_epoch=3
    )
    assert scope.namespace == "local_embed/facebook/dinov2-large@abc"


def test_namespace_rejects_half_proxy_and_unknown_call_type() -> None:
    with pytest.raises(ValueError, match="together"):
        embed_scope(proxy_layer="L1")
    with pytest.raises(ValueError, match="unknown call type"):
        embed_scope(call_type="search")


# --- value encoding ----------------------------------------------------------------------------


def test_float32_vectors_round_trip_bit_exactly() -> None:
    rng = np.random.default_rng(7)
    vector = rng.standard_normal(1536).astype(np.float32)
    decoded = np.asarray(decode_vector(encode_vector(vector.tolist())), dtype=np.float32)
    assert decoded.tobytes() == vector.tobytes()
    assert encode_vector(decoded.tolist()) == encode_vector(vector.tolist())


def test_vector_encoding_is_little_endian_float32() -> None:
    import base64

    assert base64.b64decode(encode_vector([1.0])) == bytes.fromhex("0000803f")


# --- store -------------------------------------------------------------------------------------


def test_pragmas_and_schema(cache: DiskCache) -> None:
    conn = cache._conn
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1  # NORMAL
    assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == BUSY_TIMEOUT_MS == 30000
    columns = [row[1] for row in conn.execute("PRAGMA table_info(cache)")]
    assert columns == ["namespace", "key", "value"]
    assert conn.execute("SELECT 1 FROM pragma_index_list('cache') WHERE origin = 'pk'").fetchone()


def test_value_is_zlib_compressed_json_with_the_documented_fields(cache: DiskCache) -> None:
    wrapped, _ = make_embedder(cache, CacheMode.READ_WRITE)
    wrapped.embed_queries(["a"])
    ((namespace, key, value),) = raw_rows(cache)
    assert namespace == "embed_text/embed-v5.0-pro" and len(key) == 128
    import json

    entry = json.loads(zlib.decompress(value).decode("utf-8"))
    assert set(entry) == {
        "cache_format", "created_at", "request", "response", "model_id_returned", "usage", "batch", "proxy_expires",
    }
    assert entry["created_at"].endswith("Z")
    assert entry["batch"]["batch_size"] == 1 and entry["batch"]["usage"] == {"input_tokens": 10}
    assert cache_key(entry["request"]) == key


def test_get_many_empty_and_over_the_chunk_size(cache: DiskCache) -> None:
    assert cache.get_many("ns", []) == {}
    entries = {f"{i:04d}": {"request": {}, "response": i} for i in range(1200)}
    cache.set_many("ns", entries)
    found = cache.get_many("ns", list(entries))
    assert len(found) == 1200 and found["1100"]["response"] == 1100


def test_namespaces_do_not_share_keys(cache: DiskCache) -> None:
    cache.set_many("a", {"k": {"request": {}, "response": 1}})
    assert cache.get_many("b", ["k"]) == {}


def test_entries_persist_across_instances(tmp_path: Path) -> None:
    path = tmp_path / "c.sqlite"
    first = DiskCache(path)
    wrapped, _ = make_embedder(first, CacheMode.READ_WRITE)
    vector = wrapped.embed_queries(["persist"])[0]
    first.close()
    second = DiskCache(path)
    again, inner = make_embedder(second, CacheMode.READ_ONLY)
    assert vector_bytes(again.embed_queries(["persist"])[0]) == vector_bytes(vector)
    assert inner.sent == []
    second.close()


def test_corrupt_stored_value_fails_fast(cache: DiskCache) -> None:
    cache._conn.execute("INSERT INTO cache VALUES ('ns', 'k1', ?)", (b"not zlib",))
    cache._conn.execute("INSERT INTO cache VALUES ('ns', 'k2', ?)", (zlib.compress(b"not json{"),))
    cache._conn.execute("INSERT INTO cache VALUES ('ns', 'k3', ?)", (zlib.compress(b'{"no":"response"}'),))
    cache._conn.commit()
    for key in ("k1", "k2", "k3"):
        with pytest.raises(CacheCorruptionError):
            cache.get_many("ns", [key])


def test_corrupt_value_is_never_a_miss_through_a_wrapper(cache: DiskCache) -> None:
    wrapped, inner = make_embedder(cache, CacheMode.READ_WRITE)
    key = cache_key(embed_scope().request({"text": "a"}, {"input_type": "query"}))
    cache._conn.execute("INSERT INTO cache VALUES (?, ?, ?)", ("embed_text/embed-v5.0-pro", key, b"junk"))
    cache._conn.commit()
    with pytest.raises(CacheCorruptionError):
        wrapped.embed_queries(["a"])
    assert inner.sent == []


def test_non_sqlite_file_fails_fast(tmp_path: Path) -> None:
    path = tmp_path / "bad.sqlite"
    path.write_bytes(b"this is not a sqlite database file at all" * 10)
    with pytest.raises(CacheCorruptionError, match="unusable"):
        DiskCache(path)


# --- modes: embedder ---------------------------------------------------------------------------


def test_batch_of_10_with_4_cached_sends_exactly_the_6_misses_in_order(cache: DiskCache) -> None:
    texts = [f"t{i}" for i in range(10)]
    wrapped, inner = make_embedder(cache, CacheMode.READ_WRITE)
    cached = wrapped.embed_documents([texts[i] for i in (1, 3, 6, 8)])
    inner.sent.clear()
    result = wrapped.embed_documents(texts)
    assert inner.sent == [[texts[i] for i in (0, 2, 4, 5, 7, 9)]]
    assert len(result) == 10
    for position, source in zip((1, 3, 6, 8), cached, strict=True):
        assert np.allclose(result[position], source, rtol=0.0, atol=ABS_TOL)
    fresh = StubEmbedder().embed_documents(texts)
    for position in (0, 2, 4, 5, 7, 9):
        assert np.allclose(result[position], fresh[position], rtol=0.0, atol=ABS_TOL)


def test_miss_and_hit_return_identical_vectors(cache: DiskCache) -> None:
    wrapped, _ = make_embedder(cache, CacheMode.READ_WRITE)
    first = wrapped.embed_queries(["same"])
    second = wrapped.embed_queries(["same"])
    assert vector_bytes(first[0]) == vector_bytes(second[0])


def test_query_and_document_do_not_share_entries(cache: DiskCache) -> None:
    wrapped, inner = make_embedder(cache, CacheMode.READ_WRITE)
    wrapped.embed_queries(["a"])
    wrapped.embed_documents(["a"])
    assert len(inner.sent) == 2
    assert len(raw_rows(cache)) == 2


def test_read_write_deduplicates_within_a_request(cache: DiskCache) -> None:
    wrapped, inner = make_embedder(cache, CacheMode.READ_WRITE)
    result = wrapped.embed_documents(["a", "a", "b"])
    assert inner.sent == [["a", "b"]]
    assert vector_bytes(result[0]) == vector_bytes(result[1])
    assert vector_bytes(result[0]) != vector_bytes(result[2])
    assert {e["batch"]["batch_size"] for e in stored_entries(cache)} == {2}


def test_write_only_never_reads_and_replaces_the_entry(cache: DiskCache) -> None:
    read_write, _ = make_embedder(cache, CacheMode.READ_WRITE)
    read_write.embed_queries(["a"])
    key = raw_rows(cache)[0][1]
    # Pre-fill the entry with a different response; write_only must still call the client.
    entry = cache.get_many("embed_text/embed-v5.0-pro", [key])[key]
    entry["response"] = encode_vector([9.0, 9.0, 9.0, 9.0])
    cache.set_many("embed_text/embed-v5.0-pro", {key: entry})

    write_only, inner = make_embedder(cache, CacheMode.WRITE_ONLY)
    vector = write_only.embed_queries(["a"])[0]
    assert inner.sent == [["a"]]
    assert not np.allclose(vector, [9.0] * 4, rtol=0.0, atol=ABS_TOL)
    stored = cache.get_many("embed_text/embed-v5.0-pro", [key])[key]
    assert vector_bytes(decode_vector(stored["response"])) == vector_bytes(vector)


def test_write_only_sends_duplicates_and_stores_one_entry_per_key(cache: DiskCache) -> None:
    wrapped, inner = make_embedder(cache, CacheMode.WRITE_ONLY)
    result = wrapped.embed_documents(["a", "a", "b"])
    assert inner.sent == [["a", "a", "b"]]
    assert len(result) == 3
    assert len(raw_rows(cache)) == 2
    assert {e["batch"]["batch_size"] for e in stored_entries(cache)} == {3}


def test_read_only_raises_on_a_miss_and_never_calls_the_client(cache: DiskCache) -> None:
    wrapped, inner = make_embedder(cache, CacheMode.READ_ONLY)
    with pytest.raises(CacheMissError) as caught:
        wrapped.embed_queries(["missing"])
    assert inner.sent == []
    expected = cache_key(embed_scope().request({"text": "missing"}, {"input_type": "query"}))
    assert caught.value.keys == (expected,)
    assert expected in str(caught.value)
    assert raw_rows(cache) == []


def test_read_only_serves_hits_and_writes_nothing(cache: DiskCache) -> None:
    make_embedder(cache, CacheMode.READ_WRITE)[0].embed_queries(["a"])
    rows_before = raw_rows(cache)
    wrapped, inner = make_embedder(cache, CacheMode.READ_ONLY)
    assert len(wrapped.embed_queries(["a"])) == 1
    assert inner.sent == []
    assert raw_rows(cache) == rows_before


def test_off_neither_reads_nor_writes(cache: DiskCache) -> None:
    make_embedder(cache, CacheMode.READ_WRITE)[0].embed_queries(["a"])
    rows_before = raw_rows(cache)
    wrapped, inner = make_embedder(cache, CacheMode.OFF)
    wrapped.embed_queries(["a", "b"])
    assert inner.sent == [["a", "b"]]
    assert raw_rows(cache) == rows_before


@pytest.mark.parametrize("mode", [CacheMode.READ_WRITE, CacheMode.WRITE_ONLY])
def test_a_failed_call_stores_nothing(cache: DiskCache, mode: CacheMode) -> None:
    wrapped, inner = make_embedder(cache, mode)
    inner.fail = True
    with pytest.raises(RuntimeError, match="provider error"):
        wrapped.embed_documents(["a", "b"])
    assert raw_rows(cache) == []


def test_a_short_response_is_rejected_and_stores_nothing(cache: DiskCache) -> None:
    wrapped, inner = make_embedder(cache, CacheMode.READ_WRITE)
    original = inner.embed_documents
    inner.embed_documents = lambda texts: original(texts)[:-1]  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="responses for 2 items"):
        wrapped.embed_documents(["a", "b"])
    assert raw_rows(cache) == []


def test_empty_input_returns_empty_without_a_call(cache: DiskCache) -> None:
    for mode in CacheMode:
        wrapped, inner = make_embedder(cache, mode)
        assert wrapped.embed_documents([]) == []
        assert inner.sent == []


def test_embedder_delegates_id_dim_and_counters(cache: DiskCache) -> None:
    wrapped, _ = make_embedder(cache, CacheMode.READ_WRITE)
    wrapped.embed_queries(["a"])
    assert wrapped.id == "stub" and wrapped.dim == 4
    assert wrapped.counters() == {"n_calls": 1}


def test_embedder_scope_must_be_embed_text(cache: DiskCache) -> None:
    with pytest.raises(ValueError, match="embed_text"):
        CachingEmbedder(StubEmbedder(), cache, mode=CacheMode.OFF, scope=rerank_scope())


def test_unknown_mode_raises_before_the_client_is_called(cache: DiskCache) -> None:
    inner = StubEmbedder()
    with pytest.raises(ValueError):
        CachingEmbedder(inner, cache, mode="bogus", scope=embed_scope())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CachingRerankClient(StubReranker(), cache, mode="bogus", scope=rerank_scope(), pointwise=True)  # type: ignore[arg-type]
    assert inner.sent == []


def test_plain_string_mode_is_coerced(cache: DiskCache) -> None:
    inner = StubEmbedder()
    wrapped = CachingEmbedder(inner, cache, mode="read_only", scope=embed_scope())  # type: ignore[arg-type]
    with pytest.raises(CacheMissError):
        wrapped.embed_queries(["a"])
    assert inner.sent == [] and raw_rows(cache) == []


def test_serve_cached_rejects_an_unknown_mode(cache: DiskCache) -> None:
    from benchmark.common.cache import _serve_cached, _Tally

    def compute(indexes: list[int]) -> Computed:
        raise AssertionError("must not be called")

    with pytest.raises(ValueError, match="unknown cache mode"):
        _serve_cached(cache, "bogus", "ns", [{"a": 1}], compute, tally=_Tally())  # type: ignore[arg-type]


def test_lookups_are_chunked_at_500_keys_and_a_batch_write_is_one_transaction(cache: DiskCache) -> None:
    statements: list[str] = []
    cache._conn.set_trace_callback(statements.append)
    entries = {f"{i:05d}": {"request": {}, "response": i} for i in range(1200)}
    cache.set_many("ns", entries)
    assert sum(1 for q in statements if q.upper().startswith("COMMIT")) == 1
    assert sum(1 for q in statements if q.upper().startswith("BEGIN")) == 1
    statements.clear()
    assert len(cache.get_many("ns", list(entries))) == 1200
    assert sum(1 for q in statements if q.upper().startswith("SELECT")) == 3  # 500 + 500 + 200


# --- batch records -----------------------------------------------------------------------------


def test_batch_size_is_the_unique_items_sent_and_shares_sum_to_the_batch_usage(cache: DiskCache) -> None:
    texts = [f"item-{i}" for i in range(96)]
    wrapped, inner = make_embedder(cache, CacheMode.READ_WRITE)
    wrapped.embed_documents(texts[:26])  # 26 hits for the chunk below
    first_batch = {e["batch"]["batch_id"] for e in stored_entries(cache)}
    inner.sent.clear()

    wrapped.embed_documents(texts)  # one 96-item chunk
    assert [len(call) for call in inner.sent] == [70]
    new_entries = [e for e in stored_entries(cache) if e["batch"]["batch_id"] not in first_batch]
    assert len(new_entries) == 70
    assert {e["batch"]["batch_size"] for e in new_entries} == {70}
    batch_tokens = new_entries[0]["batch"]["usage"]["input_tokens"]
    assert batch_tokens == 700
    assert len({e["batch"]["batch_id"] for e in new_entries}) == 1
    shares = [e["batch"]["usage"]["input_tokens"] / e["batch"]["batch_size"] for e in new_entries]
    assert np.isclose(sum(shares), batch_tokens, rtol=0.0, atol=ABS_TOL)


def test_usage_and_model_id_are_null_without_a_reader(cache: DiskCache) -> None:
    wrapped = CachingEmbedder(
        StubEmbedder(), cache, mode=CacheMode.READ_WRITE, scope=embed_scope()
    )
    wrapped.embed_queries(["a"])
    (entry,) = stored_entries(cache)
    assert entry["usage"] is None and entry["batch"]["usage"] is None
    assert entry["model_id_returned"] is None


def test_reader_usage_and_model_id_land_in_the_stored_value(cache: DiskCache) -> None:
    wrapped, _ = make_embedder(cache, CacheMode.READ_WRITE)
    wrapped.embed_documents(["a", "b"])
    for entry in stored_entries(cache):
        assert entry["model_id_returned"] == "returned-model"
        assert entry["batch"]["usage"] == {"input_tokens": 20}
        assert entry["batch"]["batch_size"] == 2
        assert entry["usage"] is None
    reranker, _ = make_reranker(cache, CacheMode.READ_WRITE)
    reranker.rerank_scores("q", ["x"])
    rerank_entry = cache.get_many("rerank/rerank-v5.0-pro", [raw_rows(cache)[-1][1]])
    assert all(e["model_id_returned"] == "returned-model" for e in rerank_entry.values())



# --- image embedder ----------------------------------------------------------------------------

IMAGES = [b"\xff\xd8 image %d" % i for i in range(6)]


def test_image_key_is_the_sha512_of_the_bytes_and_the_input_type(cache: DiskCache) -> None:
    wrapped, _ = make_image_embedder(cache, CacheMode.READ_WRITE)
    wrapped.embed_image_queries([IMAGES[0]])
    wrapped.embed_image_documents([IMAGES[0]])
    entries = stored_entries(cache)
    assert {e["request"]["params"]["input_type"] for e in entries} == {"query", "document"}
    for entry in entries:
        assert entry["request"]["inputs"] == {"image_sha512": hashlib.sha512(IMAGES[0]).hexdigest()}
        assert IMAGES[0].decode("latin-1") not in str(entry["request"])  # never the bytes, never a path
    expected = {
        cache_key(image_scope().request({"image_sha512": hashlib.sha512(IMAGES[0]).hexdigest()}, {"input_type": kind}))
        for kind in ("query", "document")
    }
    assert {key for _, key, _ in raw_rows(cache)} == expected


def test_query_and_document_images_do_not_share_entries(cache: DiskCache) -> None:
    wrapped, inner = make_image_embedder(cache, CacheMode.READ_WRITE)
    as_query = wrapped.embed_image_queries([IMAGES[0]])
    as_document = wrapped.embed_image_documents([IMAGES[0]])
    assert [kind for kind, _ in inner.sent] == ["query", "document"]
    assert len(raw_rows(cache)) == 2
    assert vector_bytes(as_query[0]) != vector_bytes(as_document[0])


def test_cached_image_hit_is_served_without_a_call(cache: DiskCache) -> None:
    wrapped, inner = make_image_embedder(cache, CacheMode.READ_WRITE)
    first = wrapped.embed_image_queries(IMAGES[:3])
    inner.sent.clear()
    second = wrapped.embed_image_queries(IMAGES[:3])
    assert inner.sent == []
    assert [vector_bytes(v) for v in first] == [vector_bytes(v) for v in second]


def test_image_partial_hit_sends_only_the_misses_in_order(cache: DiskCache) -> None:
    wrapped, inner = make_image_embedder(cache, CacheMode.READ_WRITE)
    wrapped.embed_image_documents([IMAGES[1], IMAGES[3]])
    inner.sent.clear()
    result = wrapped.embed_image_documents(IMAGES)
    assert inner.sent == [("document", [IMAGES[0], IMAGES[2], IMAGES[4], IMAGES[5]])]
    assert len(result) == 6


def test_identical_bytes_share_one_entry(cache: DiskCache) -> None:
    wrapped, inner = make_image_embedder(cache, CacheMode.READ_WRITE)
    wrapped.embed_image_queries([IMAGES[0], IMAGES[0], IMAGES[1]])
    assert inner.sent == [("query", [IMAGES[0], IMAGES[1]])]
    assert len(raw_rows(cache)) == 2


def test_image_read_only_miss_raises_and_never_calls(cache: DiskCache) -> None:
    wrapped, inner = make_image_embedder(cache, CacheMode.READ_ONLY)
    with pytest.raises(CacheMissError):
        wrapped.embed_image_queries([IMAGES[0]])
    assert inner.sent == []


def test_image_write_only_sends_everything_and_stores(cache: DiskCache) -> None:
    read_write, _ = make_image_embedder(cache, CacheMode.READ_WRITE)
    read_write.embed_image_queries([IMAGES[0]])
    write_only, inner_w = make_image_embedder(cache, CacheMode.WRITE_ONLY)
    write_only.embed_image_queries([IMAGES[0], IMAGES[0]])
    assert inner_w.sent == [("query", [IMAGES[0], IMAGES[0]])]
    assert len(raw_rows(cache)) == 1


def test_a_failed_image_call_stores_nothing(cache: DiskCache) -> None:
    wrapped, inner = make_image_embedder(cache, CacheMode.READ_WRITE)
    inner.fail = True
    with pytest.raises(RuntimeError):
        wrapped.embed_image_queries([IMAGES[0]])
    assert raw_rows(cache) == []


def test_image_entry_stores_reader_usage_and_model_id(cache: DiskCache) -> None:
    wrapped, _ = make_image_embedder(cache, CacheMode.READ_WRITE)
    wrapped.embed_image_documents(IMAGES[:2])
    for entry in stored_entries(cache):
        assert entry["model_id_returned"] == "returned-model"
        assert entry["batch"] == {"batch_id": entry["batch"]["batch_id"], "batch_size": 2, "usage": {"image_tokens": 200}}


def test_image_embedder_delegates_id_dim_and_counters(cache: DiskCache) -> None:
    wrapped, _ = make_image_embedder(cache, CacheMode.READ_WRITE)
    wrapped.embed_image_queries([IMAGES[0]])
    assert wrapped.id == "stub-image" and wrapped.dim == 4
    assert wrapped.counters() == {"n_calls": 1}
    assert isinstance(wrapped, ImageEmbedder)


def test_image_embedder_scope_must_be_embed_image(cache: DiskCache) -> None:
    with pytest.raises(ValueError, match="embed_image"):
        CachingImageEmbedder(
            StubImageEmbedder(), cache, mode=CacheMode.OFF, scope=embed_scope()
        )


def test_image_empty_input_returns_empty_without_a_call(cache: DiskCache) -> None:
    wrapped, inner = make_image_embedder(cache, CacheMode.READ_WRITE)
    assert wrapped.embed_image_queries([]) == []
    assert inner.sent == []


# --- chunking at the connector's batch limit (DESIGN.md §10.3) ---------------------------------


def chunk_batches(cache: DiskCache, namespace: str, requests: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    entries = cache.get_many(namespace, [cache_key(r) for r in requests])
    return [entries[cache_key(r)] for r in requests]


def test_five_misses_with_limit_2_are_three_calls_with_their_own_batch_records(cache: DiskCache) -> None:
    wrapped, inner = make_embedder(cache, CacheMode.READ_WRITE, batch_limit=2)
    texts = [f"t{i}" for i in range(5)]
    wrapped.embed_documents(texts)
    assert inner.sent == [texts[0:2], texts[2:4], texts[4:5]]
    requests = [embed_scope().request({"text": t}, {"input_type": "document"}) for t in texts]
    entries = chunk_batches(cache, embed_scope().namespace, requests)
    assert [e["batch"]["batch_size"] for e in entries] == [2, 2, 2, 2, 1]
    ids = [e["batch"]["batch_id"] for e in entries]
    assert ids[0] == ids[1] and ids[2] == ids[3] and len({ids[0], ids[2], ids[4]}) == 3
    assert [e["batch"]["usage"]["input_tokens"] for e in entries] == [20, 20, 20, 20, 10]
    total = sum(e["batch"]["usage"]["input_tokens"] / e["batch"]["batch_size"] for e in entries)
    assert np.isclose(total, 10 * len(texts), rtol=0.0, atol=ABS_TOL)


def test_chunked_results_match_unchunked_results(cache: DiskCache) -> None:
    texts = [f"t{i}" for i in range(5)]
    chunked, _ = make_embedder(cache, CacheMode.OFF, batch_limit=2)
    whole, _ = make_embedder(cache, CacheMode.OFF, batch_limit=5)
    assert [vector_bytes(v) for v in chunked.embed_queries(texts)] == [vector_bytes(v) for v in whole.embed_queries(texts)]


def test_write_only_duplicates_count_in_the_chunk_batch_size(cache: DiskCache) -> None:
    wrapped, inner = make_embedder(cache, CacheMode.WRITE_ONLY, batch_limit=2)
    wrapped.embed_documents(["a", "a", "b"])
    assert inner.sent == [["a", "a"], ["b"]]
    sizes = {e["request"]["inputs"]["text"]: e["batch"]["batch_size"] for e in stored_entries(cache)}
    assert sizes == {"a": 2, "b": 1}


def test_a_failure_on_chunk_3_leaves_chunks_1_and_2_stored(cache: DiskCache) -> None:
    wrapped, inner = make_embedder(cache, CacheMode.READ_WRITE, batch_limit=2)
    texts = [f"t{i}" for i in range(5)]
    original = inner._embed

    def failing(batch: Sequence[str], kind: str) -> list[list[float]]:
        if len(inner.sent) == 2:
            inner.sent.append(list(batch))
            raise RuntimeError("provider error")
        return original(batch, kind)

    inner._embed = failing  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        wrapped.embed_documents(texts)
    assert len(stored_entries(cache)) == 4
    inner._embed = original  # type: ignore[method-assign]
    inner.sent.clear()
    wrapped.embed_documents(texts)
    assert inner.sent == [texts[4:5]]


def test_image_misses_are_chunked_too(cache: DiskCache) -> None:
    wrapped, inner = make_image_embedder(cache, CacheMode.READ_WRITE, batch_limit=2)
    wrapped.embed_image_queries(IMAGES[:5])
    assert [len(batch) for _, batch in inner.sent] == [2, 2, 1]
    assert sorted(e["batch"]["batch_size"] for e in stored_entries(cache)) == [1, 2, 2, 2, 2]


def test_serve_cached_rejects_a_chunk_size_below_1(cache: DiskCache) -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        _serve_cached(cache, CacheMode.OFF, "ns", [{"a": 1}], lambda idx: Computed([0], None), chunk_size=0, tally=_Tally())

# --- rerank ------------------------------------------------------------------------------------


def test_rerank_with_30_of_100_pairs_cached_sends_the_70_unscored_documents(cache: DiskCache) -> None:
    documents = [f"doc-{i}" for i in range(100)]
    wrapped, inner = make_reranker(cache, CacheMode.READ_WRITE)
    wrapped.rerank_scores("sofa", documents[:30])
    inner.sent.clear()

    scores = wrapped.rerank_scores("sofa", documents)
    assert inner.sent == [("sofa", documents[30:])]
    assert len(scores) == 100
    for document, score in zip(documents, scores, strict=True):
        assert np.isclose(score, StubReranker.score("sofa", document), rtol=0.0, atol=ABS_TOL)


def test_write_only_rerank_of_100_documents_with_a_duplicate_stores_99_with_batch_size_100(
    cache: DiskCache,
) -> None:
    documents = [f"doc-{i}" for i in range(99)] + ["doc-0"]
    wrapped, inner = make_reranker(cache, CacheMode.WRITE_ONLY)
    scores = wrapped.rerank_scores("sofa", documents)
    assert [len(docs) for _, docs in inner.sent] == [100]
    assert len(scores) == 100
    entries = stored_entries(cache)
    assert len(entries) == 99
    assert {e["batch"]["batch_size"] for e in entries} == {100}


def test_read_write_rerank_deduplicates_documents(cache: DiskCache) -> None:
    documents = [f"doc-{i}" for i in range(99)] + ["doc-0"]
    wrapped, inner = make_reranker(cache, CacheMode.READ_WRITE)
    scores = wrapped.rerank_scores("sofa", documents)
    assert [len(docs) for _, docs in inner.sent] == [99]
    assert np.isclose(scores[0], scores[99], rtol=0.0, atol=ABS_TOL)
    assert {e["batch"]["batch_size"] for e in stored_entries(cache)} == {99}


def test_pointwise_key_has_query_document_and_max_tokens_but_not_top_n(cache: DiskCache) -> None:
    scope = rerank_scope()
    request = scope.request({"query": "q", "document": "d"})
    assert "top_n" not in request["params"] and request["params"]["max_tokens_per_doc"] == 4096
    other_query = scope.request({"query": "q2", "document": "d"})
    other_doc = scope.request({"query": "q", "document": "d2"})
    other_cap = rerank_scope(params={"max_tokens_per_doc": 512}).request({"query": "q", "document": "d"})
    assert len({cache_key(r) for r in (request, other_query, other_doc, other_cap)}) == 4


def test_whole_request_fallback_is_one_entry_and_never_split(cache: DiskCache) -> None:
    wrapped, inner = make_reranker(cache, CacheMode.READ_WRITE, pointwise=False)
    wrapped.rerank_scores("sofa", ["a", "b", "c"])
    assert len(raw_rows(cache)) == 1
    inner.sent.clear()
    wrapped.rerank_scores("sofa", ["a", "b", "c"])  # same request: hit
    assert inner.sent == []
    scores = wrapped.rerank_scores("sofa", ["a", "b", "c", "d"])  # overlap does not help
    assert inner.sent == [("sofa", ["a", "b", "c", "d"])]
    assert len(scores) == 4
    assert len(raw_rows(cache)) == 2
    (first, second) = sorted(stored_entries(cache), key=lambda e: len(e["response"]))
    assert first["batch"]["batch_size"] == 3 and second["batch"]["batch_size"] == 4
    assert first["usage"] == first["batch"]["usage"] == {"input_tokens": 21}
    assert first["model_id_returned"] == "returned-model"
    assert first["request"]["params"]["top_n"] == 3
    assert first["request"]["inputs"]["documents"] == ["a", "b", "c"]


def test_whole_request_key_depends_on_document_list_and_order(cache: DiskCache) -> None:
    wrapped, inner = make_reranker(cache, CacheMode.READ_WRITE, pointwise=False)
    wrapped.rerank_scores("q", ["a", "b"])
    wrapped.rerank_scores("q", ["b", "a"])
    wrapped.rerank_scores("q", ["a", "b", "c"])
    assert len(inner.sent) == 3 and len(raw_rows(cache)) == 3
    tops = sorted(e["request"]["params"]["top_n"] for e in stored_entries(cache))
    assert tops == [2, 2, 3]  # top_n is the document count the connector sends


def test_whole_request_read_only_miss_raises(cache: DiskCache) -> None:
    wrapped, inner = make_reranker(cache, CacheMode.READ_ONLY, pointwise=False)
    with pytest.raises(CacheMissError):
        wrapped.rerank_scores("q", ["a"])
    assert inner.sent == []


def test_rerank_read_only_miss_lists_the_missing_pairs(cache: DiskCache) -> None:
    make_reranker(cache, CacheMode.READ_WRITE)[0].rerank_scores("q", ["a"])
    wrapped, inner = make_reranker(cache, CacheMode.READ_ONLY)
    with pytest.raises(CacheMissError) as caught:
        wrapped.rerank_scores("q", ["a", "b", "c"])
    assert len(caught.value.keys) == 2
    assert inner.sent == []


@pytest.mark.parametrize("pointwise", [True, False])
def test_failed_or_misaligned_rerank_stores_nothing(cache: DiskCache, pointwise: bool) -> None:
    wrapped, inner = make_reranker(cache, CacheMode.WRITE_ONLY, pointwise=pointwise)
    inner.fail = True
    with pytest.raises(RuntimeError):
        wrapped.rerank_scores("q", ["a", "b"])
    inner.fail = False
    inner.truncate = True
    with pytest.raises(ValueError, match="responses|scores"):
        wrapped.rerank_scores("q", ["a", "b"])
    assert raw_rows(cache) == []


def test_rerank_empty_documents_and_counters(cache: DiskCache) -> None:
    class Counted(StubReranker):
        def counters(self) -> dict[str, int]:
            return {"n_docs": 3}

    inner = Counted()
    wrapped = CachingRerankClient(inner, cache, mode=CacheMode.READ_WRITE, scope=rerank_scope(), pointwise=True)
    assert wrapped.rerank_scores("q", []) == []
    assert inner.sent == []
    assert wrapped.counters() == {"n_docs": 3}


def test_rerank_scope_must_be_rerank(cache: DiskCache) -> None:
    with pytest.raises(ValueError, match="rerank"):
        CachingRerankClient(StubReranker(), cache, mode=CacheMode.OFF, scope=embed_scope(), pointwise=True)


# --- verify ------------------------------------------------------------------------------------


def populate(cache: DiskCache, n: int = 6) -> None:
    make_embedder(cache, CacheMode.READ_WRITE)[0].embed_documents([f"t{i}" for i in range(n)])


def test_verify_passes_a_clean_cache(cache: DiskCache) -> None:
    populate(cache)
    report = verify_cache(cache, sample=None, seed=1)
    assert report.ok and report.checked == 6


def test_verify_detects_an_entry_whose_request_no_longer_matches_its_key(cache: DiskCache) -> None:
    populate(cache)
    namespace, key, _ = raw_rows(cache)[2]
    entry = cache.get_many(namespace, [key])[key]
    entry["request"]["params"]["dimensions"] = 7
    cache.set_many(namespace, {key: entry})
    report = verify_cache(cache, sample=None, seed=1)
    assert report.mismatched == ((namespace, key),) and not report.ok


def test_verify_reports_a_corrupt_value_and_keeps_going(cache: DiskCache) -> None:
    populate(cache)
    namespace, key, _ = raw_rows(cache)[0]
    cache._conn.execute("UPDATE cache SET value = ? WHERE key = ?", (b"junk", key))
    cache._conn.commit()
    report = verify_cache(cache, sample=None, seed=1)
    assert report.corrupt == ((namespace, key),) and report.checked == 6 and not report.mismatched


def test_verify_sample_is_deterministic_and_bounded(cache: DiskCache) -> None:
    populate(cache, 20)
    first = verify_cache(cache, sample=5, seed=3)
    assert first.checked == 5
    assert verify_cache(cache, sample=5, seed=3) == first
    assert verify_cache(cache, sample=100, seed=3).checked == 20
    assert verify_cache(cache, sample=0, seed=3).checked == 0
    with pytest.raises(ValueError):
        verify_cache(cache, sample=-1, seed=3)


def test_verify_sample_is_the_derive_rng_draw_over_the_sorted_pairs(cache: DiskCache) -> None:
    from benchmark.common.determinism import derive_rng

    populate(cache, 20)
    pairs = sorted((ns, key) for ns, key, _ in raw_rows(cache))
    drawn = derive_rng(11, "cache_verify_sample").choice(len(pairs), size=5, replace=False)
    expected = tuple(pairs[i] for i in sorted(drawn.tolist()))
    assert verify_cache(cache, sample=5, seed=11).checked_keys == expected


def test_verify_sample_can_find_a_single_bad_entry_when_sampling_everything(cache: DiskCache) -> None:
    populate(cache, 8)
    namespace, key, _ = raw_rows(cache)[5]
    entry = cache.get_many(namespace, [key])[key]
    entry["request"]["inputs"]["text"] = "tampered"
    cache.set_many(namespace, {key: entry})
    assert verify_cache(cache, sample=8, seed=0).mismatched == ((namespace, key),)


# --- stats and purge ---------------------------------------------------------------------------


def test_stats_and_delete_namespace(cache: DiskCache) -> None:
    populate(cache, 4)
    make_reranker(cache, CacheMode.READ_WRITE)[0].rerank_scores("q", ["a", "b"])
    stats = {s.namespace: s for s in cache.stats()}
    assert stats["embed_text/embed-v5.0-pro"].entries == 4
    assert stats["rerank/rerank-v5.0-pro"].entries == 2
    assert all(s.stored_bytes > 0 for s in stats.values())
    assert cache.delete_namespace("rerank/rerank-v5.0-pro") == 2
    assert [s.namespace for s in cache.stats()] == ["embed_text/embed-v5.0-pro"]
    assert cache.delete_namespace("rerank/rerank-v5.0-pro") == 0
    assert cache.delete_namespace("embed_text") == 0  # exact match, not a prefix
    assert cache.stats()[0].entries == 4


# --- commands ----------------------------------------------------------------------------------


@pytest.fixture
def config_with_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A config whose cache file is a temporary path; returns (config path, cache path)."""
    monkeypatch.setenv("LOG_TO_FILE", "0")
    raw = yaml.safe_load(FIXTURE_CONFIG.read_text(encoding="utf-8"))
    cache_path = tmp_path / "work" / "cache.sqlite"
    raw["paths"]["cache_file"] = str(cache_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert load_config(config_path).paths.cache_file == cache_path
    return config_path, cache_path


def test_commands_refuse_a_missing_cache_and_do_not_create_it(
    config_with_cache: tuple[Path, Path],
) -> None:
    config_path, cache_path = config_with_cache
    assert cache_stats.main(["--config", str(config_path)]) == 2
    assert cache_verify.main(["--config", str(config_path)]) == 2
    assert cache_purge.main(["--config", str(config_path), "--namespace", "x"]) == 2
    assert not cache_path.exists() and not cache_path.parent.exists()


def test_stats_command_prints_a_table(
    config_with_cache: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    config_path, cache_path = config_with_cache
    store = DiskCache(cache_path)
    populate(store, 3)
    store.close()
    assert cache_stats.main(["--config", str(config_path)]) == 0
    out = capsys.readouterr().out
    assert "| embed_text/embed-v5.0-pro | 3 |" in out and "| total | 3 |" in out


def test_purge_command_deletes_one_namespace_and_flags_a_typo(config_with_cache: tuple[Path, Path]) -> None:
    config_path, cache_path = config_with_cache
    store = DiskCache(cache_path)
    populate(store, 3)
    make_reranker(store, CacheMode.READ_WRITE)[0].rerank_scores("q", ["a"])
    store.close()
    args = ["--config", str(config_path), "--namespace"]
    assert cache_purge.main([*args, "embed_text/embed-v5.0-pro"]) == 0
    assert cache_purge.main([*args, "embed_text/embed-v5.0-pro"]) == 1
    with pytest.raises(SystemExit):
        cache_purge.main(["--config", str(config_path)])  # --namespace is required
    store = DiskCache(cache_path)
    assert [s.namespace for s in store.stats()] == ["rerank/rerank-v5.0-pro"]
    store.close()


def test_verify_command_exit_codes(
    config_with_cache: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    config_path, cache_path = config_with_cache
    store = DiskCache(cache_path)
    populate(store, 4)
    store.close()
    assert cache_verify.main(["--config", str(config_path)]) == 0
    assert cache_verify.main(["--config", str(config_path), "--sample", "2"]) == 0
    assert "Checked 2 entries" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cache_verify.main(["--config", str(config_path), "--sample", "-1"])

    conn = sqlite3.connect(cache_path)
    (namespace, key, value) = conn.execute("SELECT namespace, key, value FROM cache LIMIT 1").fetchone()
    import json

    entry = json.loads(zlib.decompress(value))
    entry["request"]["inputs"]["text"] = "tampered"
    conn.execute(
        "UPDATE cache SET value = ? WHERE namespace = ? AND key = ?",
        (zlib.compress(json.dumps(entry).encode()), namespace, key),
    )
    conn.commit()
    conn.close()
    assert cache_verify.main(["--config", str(config_path)]) == 1
    assert key in capsys.readouterr().out


def test_the_embedding_decorators_take_no_batch_limit_argument(cache: DiskCache) -> None:
    # The limit is a protocol property of the inner connector (DESIGN.md §10.3).
    with pytest.raises(TypeError, match="batch_limit"):
        CachingEmbedder(StubEmbedder(), cache, mode=CacheMode.OFF, scope=embed_scope(), batch_limit=2)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="batch_limit"):
        CachingImageEmbedder(StubImageEmbedder(), cache, mode=CacheMode.OFF, scope=image_scope(), batch_limit=2)  # type: ignore[call-arg]


def test_the_decorators_expose_the_inner_batch_limits(cache: DiskCache) -> None:
    text, _ = make_embedder(cache, CacheMode.OFF, batch_limit=7)
    image, _ = make_image_embedder(cache, CacheMode.OFF, batch_limit=3)
    assert (text.text_batch_limit, image.image_batch_limit) == (7, 3)


@pytest.mark.parametrize("limit", [0, -1])
def test_an_inner_batch_limit_below_1_is_rejected_at_construction(cache: DiskCache, limit: int) -> None:
    with pytest.raises(ValueError, match="batch limit"):
        CachingEmbedder(StubEmbedder(batch_limit=limit), cache, mode=CacheMode.OFF, scope=embed_scope())
    with pytest.raises(ValueError, match="batch limit"):
        CachingImageEmbedder(StubImageEmbedder(batch_limit=limit), cache, mode=CacheMode.OFF, scope=image_scope())
