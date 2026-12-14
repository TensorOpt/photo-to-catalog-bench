"""Local SQLite cache for every model call (DESIGN.md §5.9, §10.3).

One file, one table ``cache(namespace, key, value)``, one entry per item. The pieces:

- :func:`cache_key` hashes the canonical request built by :meth:`CacheScope.request`, the one
  place that builds keys; nothing else computes them.
- :class:`DiskCache` is the store: WAL, ``synchronous = NORMAL``, 30 s ``busy_timeout``, values
  are zlib-compressed canonical JSON. A corrupt stored value or database fails fast.
- :func:`_serve_cached` implements the four :class:`CacheMode` values and the per-item
  granularity: only the misses reach the client, results come back aligned to the input.
- :class:`CachingEmbedder`, :class:`CachingImageEmbedder`, :class:`CachingRerankClient` and
  :class:`CachingCaptioner` decorate the ``Embedder``, ``ImageEmbedder``, ``RerankClient`` and
  ``Captioner`` protocols. Failed or refused results are never stored: a client that raises
  stores nothing (DESIGN.md §5.9).

The mode is a constructor argument chosen by the command; no flag or config key sets it
(DESIGN.md §5.9). Latency is never cached; timings live in the client (DESIGN.md §5.3).

Adapted from ``DiskCache``, ``_serve_cached``, ``CachingEmbedder`` and ``CachingRerankClient`` of
the house repository (``TensorOpt/search-rag-evaluation`` at ``af05a46``; DESIGN.md §10.3).
Imports only the standard library, numpy and ``benchmark.common``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
import uuid
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, cast, runtime_checkable

import numpy as np

from benchmark.common.determinism import canonical_json, derive_rng, freeze, thaw
from benchmark.common.logging_setup import get_logger
from benchmark.common.models import (
    CALL_TYPES,
    CallError,
    CallRecord,
    Caption,
    sha512_hex,
)
from benchmark.common.protocols import Captioner, Embedder, ImageEmbedder, RerankClient

logger = get_logger(__name__)

#: Bump to invalidate every entry (DESIGN.md §5.9).
CACHE_FORMAT = 1

#: Per-connection busy timeout in milliseconds (DESIGN.md §5.9).
BUSY_TIMEOUT_MS = 30000

#: SQLite allows 999 parameters per statement; 500 keys leave headroom (house value).
_CHUNK_SIZE = 500

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cache (
  namespace TEXT NOT NULL,
  key       TEXT NOT NULL,
  value     BLOB NOT NULL,
  PRIMARY KEY (namespace, key)
) WITHOUT ROWID
"""


class CacheMode(StrEnum):
    """What a command may do with the cache (DESIGN.md §5.9)."""

    READ_WRITE = "read_write"
    WRITE_ONLY = "write_only"
    READ_ONLY = "read_only"
    OFF = "off"


class CacheCorruptionError(RuntimeError):
    """The database or one stored value cannot be read: an integrity failure, never a miss."""


class CacheMissError(RuntimeError):
    """A ``read_only`` lookup missed. ``keys`` lists the missing keys of ``namespace``."""

    def __init__(self, namespace: str, keys: Sequence[str]) -> None:
        super().__init__(
            f"cache is read_only and {len(keys)} entr{'y' if len(keys) == 1 else 'ies'} of "
            f"namespace {namespace!r} are missing: {', '.join(keys[:10])}"
            + (" ..." if len(keys) > 10 else "")
        )
        self.namespace = namespace
        self.keys = tuple(keys)


@runtime_checkable
class _Countable(Protocol):
    """The cost-counter surface a connector exposes; the decorators delegate it to the inner one."""

    def counters(self) -> Mapping[str, int]: ...


# --- namespace and key (DESIGN.md §5.9) ------------------------------------------------------


@dataclass(frozen=True)
class CacheScope:
    """Everything a client contributes to the key and namespace except the per-item inputs.

    ``params`` holds every parameter that can change the output (``input_type``, ``dimensions``,
    ``temperature``, ``max_tokens``, ``extra_params``, ``max_tokens_per_doc``, ...) as JSON-native
    values; it is deep-copied and read-only all the way down (nested mappings are
    ``MappingProxyType``, lists are tuples; ``request`` returns plain data). ``api_path`` and ``base_url`` are ``None`` for local
    models. ``proxy_layer`` and ``proxy_epoch`` come from ``proxy`` in ``config.yaml`` and are both
    ``None`` without a proxy.
    """

    call_type: str
    provider: str
    api_path: str | None
    base_url: str | None
    model_id: str
    params: Mapping[str, Any]
    proxy_layer: str | int | None = None
    proxy_epoch: str | int | None = None

    def __post_init__(self) -> None:
        if self.call_type not in CALL_TYPES:
            raise ValueError(f"unknown call type {self.call_type!r}; expected one of {CALL_TYPES}")
        if (self.proxy_layer is None) != (self.proxy_epoch is None):
            raise ValueError("proxy_layer and proxy_epoch must be set together")
        # A JSON round trip copies nested containers and rejects what a request cannot hold.
        object.__setattr__(self, "params", freeze(json.loads(canonical_json(thaw(self.params)))))

    @property
    def namespace(self) -> str:
        """``<call type>/<model ID>``, plus ``/<layer>@<epoch>`` for proxied HTTP calls."""
        base = f"{self.call_type}/{self.model_id}"
        if self.call_type == "local_embed" or self.proxy_layer is None:
            return base
        return f"{base}/{self.proxy_layer}@{self.proxy_epoch}"

    def request(
        self, inputs: Mapping[str, Any], extra_params: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """The canonical request of one item: this scope, ``extra_params`` and the item's inputs.

        Text goes in exactly as sent over the wire; an image goes in as the SHA-512 of the exact
        bytes sent, never as a path (DESIGN.md §5.9).
        """
        return {
            "cache_format": CACHE_FORMAT,
            "call_type": self.call_type,
            "provider": self.provider,
            "api_path": self.api_path,
            "base_url": self.base_url,
            "model_id": self.model_id,
            "params": thaw({**self.params, **(extra_params or {})}),
            "inputs": dict(inputs),
        }


def cache_key(request: Mapping[str, Any]) -> str:
    """Lowercase hex SHA-512 (128 characters) of the canonical JSON of ``request`` (DESIGN.md §5.9)."""
    return hashlib.sha512(canonical_json(request).encode("utf-8")).hexdigest()


def encode_vector(vector: Sequence[float]) -> str:
    """Base64 of the little-endian float32 array (DESIGN.md §5.9)."""
    return base64.b64encode(np.asarray(vector, dtype="<f4").tobytes()).decode("ascii")


def decode_vector(encoded: str) -> list[float]:
    """Inverse of :func:`encode_vector`; the floats are the float32 values widened exactly."""
    return cast(list[float], np.frombuffer(base64.b64decode(encoded), dtype="<f4").tolist())


# --- store (DESIGN.md §5.9) -------------------------------------------------------------------


@dataclass(frozen=True)
class NamespaceStats:
    """Entry count and stored (compressed) bytes of one namespace."""

    namespace: str
    entries: int
    stored_bytes: int


def _chunks(seq: Sequence[str], n: int) -> Iterator[Sequence[str]]:
    for start in range(0, len(seq), n):
        yield seq[start : start + n]


def _encode_value(entry: Mapping[str, Any]) -> bytes:
    return zlib.compress(canonical_json(entry).encode("utf-8"))


class DiskCache:
    """The one SQLite file ``cache(namespace, key, value)``; one writer process at a time."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if not self._path.exists():
            logger.info("cache: created %s", self._path)
        conn = sqlite3.connect(self._path)
        try:
            conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute(_SCHEMA)
        except sqlite3.DatabaseError as exc:
            conn.close()
            raise CacheCorruptionError(f"cache database {self._path} is unusable: {exc}") from exc
        self._conn = conn

    def get_many(self, namespace: str, keys: Sequence[str]) -> dict[str, dict[str, Any]]:
        """Return ``{key: entry}`` for the keys present; absent keys are misses.

        A stored value that does not decompress, parse or hold a ``response`` raises
        :class:`CacheCorruptionError`: it is never treated as a miss and recomputed.
        """
        found: dict[str, dict[str, Any]] = {}
        for chunk in _chunks(keys, _CHUNK_SIZE):
            marks = ",".join("?" * len(chunk))
            rows = self._conn.execute(
                f"SELECT key, value FROM cache WHERE namespace = ? AND key IN ({marks})",
                (namespace, *chunk),
            )
            for key, value in rows:
                found[key] = self._decode(namespace, key, value)
        return found

    def set_many(self, namespace: str, entries: Mapping[str, Mapping[str, Any]]) -> None:
        """Store ``entries`` in one transaction; the latest response for a key wins."""
        with self._conn:
            self._conn.executemany(
                "INSERT OR REPLACE INTO cache (namespace, key, value) VALUES (?, ?, ?)",
                [(namespace, key, _encode_value(entry)) for key, entry in entries.items()],
            )

    def stats(self) -> list[NamespaceStats]:
        """Entries and stored bytes per namespace, ordered by namespace."""
        rows = self._conn.execute(
            "SELECT namespace, COUNT(*), COALESCE(SUM(LENGTH(value)), 0) FROM cache "
            "GROUP BY namespace ORDER BY namespace"
        )
        return [NamespaceStats(ns, count, size) for ns, count, size in rows]

    def delete_namespace(self, namespace: str) -> int:
        """Delete every entry of ``namespace`` in one statement; return how many went."""
        with self._conn:
            return self._conn.execute("DELETE FROM cache WHERE namespace = ?", (namespace,)).rowcount

    def all_keys(self) -> list[tuple[str, str]]:
        """Every ``(namespace, key)`` pair in primary-key order."""
        rows = self._conn.execute("SELECT namespace, key FROM cache ORDER BY namespace, key")
        return [(ns, key) for ns, key in rows]

    def close(self) -> None:
        self._conn.close()

    def _decode(self, namespace: str, key: str, value: bytes) -> dict[str, Any]:
        try:
            entry = json.loads(zlib.decompress(value).decode("utf-8"))
        except (zlib.error, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CacheCorruptionError(
                f"cache {self._path} has a corrupt value for {namespace!r} key {key}; "
                "the store is compromised"
            ) from exc
        if not isinstance(entry, dict) or "response" not in entry or "request" not in entry:
            raise CacheCorruptionError(
                f"cache {self._path} has a malformed entry for {namespace!r} key {key}"
            )
        return entry


# --- serving (DESIGN.md §5.9, §10.3) ----------------------------------------------------------


@dataclass(frozen=True)
class CallMeta:
    """What a connector knows about its most recent API request (DESIGN.md §10.3).

    ``record`` is the request's :class:`CallRecord` (attempts, ``ms``, connection reuse, raw usage);
    ``usage`` is read from it, so the raw usage has one home.
    """

    record: CallRecord
    model_id_returned: str | None

    @property
    def usage(self) -> Mapping[str, Any] | None:
        return self.record.usage


@dataclass(frozen=True)
class HitRecord:
    """What the store holds about one cache hit: the stored ``model_id_returned`` and ``batch`` record."""

    model_id_returned: str | None
    batch_size: int
    usage: Mapping[str, Any] | None


@dataclass(frozen=True)
class CallFailure:
    """How a call failed (DESIGN.md §10.3).

    ``error_type`` is the exception class name. ``error_code`` and ``record`` come from a
    :class:`CallError` (the failed request's code and :class:`CallRecord`) and are ``None`` for any
    other exception, a ``read_only`` miss included: no request was made.
    """

    error_type: str
    error_code: str | None
    record: CallRecord | None


@dataclass(frozen=True)
class CacheReport:
    """What one public decorator call did (DESIGN.md §10.3).

    ``keys`` are the cache keys in input order. ``n_items_total`` counts the input items,
    ``n_items_cached`` those served from the store and ``n_items_sent`` those that went to the API
    (the unique misses in ``read_write``, all of them in ``write_only`` and ``off``). Identical
    inputs inside one call share a key: a duplicate of a hit counts as cached, a duplicate of a
    miss is sent once, so ``n_items_cached + n_items_sent`` can be below ``n_items_total``.
    ``calls`` holds the :class:`CallMeta` of every API request the call made, in order (empty on a
    full hit); ``hits`` maps each hit key to its stored :class:`HitRecord`.
    """

    namespace: str
    keys: tuple[str, ...]
    n_items_total: int
    n_items_cached: int
    n_items_sent: int
    calls: tuple[CallMeta, ...]
    hits: Mapping[str, HitRecord]
    failure: CallFailure | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "keys", tuple(self.keys))
        object.__setattr__(self, "calls", tuple(self.calls))
        object.__setattr__(self, "hits", MappingProxyType(dict(self.hits)))


class _ReportHolder:
    """Keeps the :class:`CacheReport` of a decorator's most recent public call."""

    _report: CacheReport | None = None

    def last_report(self) -> CacheReport:
        """The report of the most recent public call, a failed one included.

        A call that raised leaves a report with the :class:`CallMeta` of the requests completed
        before the failure and the :class:`CallFailure`, so the spend of completed chunks is not
        lost; a ``read_only`` miss leaves one with no call and a failure without code or record.
        Raises ``RuntimeError`` before the first call.
        """
        if self._report is None:
            raise RuntimeError("no report: no call has been made yet")
        return self._report

    def _run(
        self,
        cache: DiskCache,
        mode: CacheMode,
        namespace: str,
        requests: Sequence[Mapping[str, Any]],
        compute: Callable[[list[int]], Computed],
        *,
        chunk_size: int | None = None,
        items_per_request: int = 1,
    ) -> list[Any]:
        """:func:`_serve_cached` with the report set whether or not it raises (the exception propagates)."""
        tally = _Tally()
        try:
            responses = _serve_cached(
                cache, mode, namespace, requests, compute,
                chunk_size=chunk_size, items_per_request=items_per_request, tally=tally,
            )
        except _NotStored as refused:
            # A refusal is a result, not a failure: its request completed and is in the report.
            if refused.meta is not None:
                tally.calls.append(refused.meta)
            self._set_report(namespace, tally, None)
            raise
        except Exception as exc:
            if isinstance(exc, ScoreCountError) and exc.meta is not None:
                tally.calls.append(exc.meta)  # the request completed and was paid for
            code, record = (exc.error_code, exc.record) if isinstance(exc, CallError) else (None, None)
            self._set_report(namespace, tally, CallFailure(type(exc).__name__, code, record))
            raise
        self._set_report(namespace, tally, None)
        return responses

    def _set_report(self, namespace: str, tally: _Tally, failure: CallFailure | None) -> None:
        self._report = CacheReport(
            namespace=namespace,
            keys=tuple(tally.keys),
            n_items_total=tally.n_total,
            n_items_cached=tally.n_cached,
            n_items_sent=tally.n_sent,
            calls=tuple(tally.calls),
            hits=tally.hits,
            failure=failure,
        )


@dataclass(frozen=True)
class Computed:
    """What the client returned for the items actually sent.

    ``responses`` are JSON-native and aligned to the items sent; ``meta`` describes the call, or
    is ``None`` when there is no reader. ``batch_size`` is the number of items sent when that is
    not the number of entries (a whole-request rerank sends all its documents as one entry).
    ``item_usage`` stores the call's usage in the entry's own ``usage`` too, for a call that
    holds exactly one entry.
    """

    responses: Sequence[Any]
    meta: CallMeta | None
    batch_size: int | None = None
    item_usage: bool = False


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _entry(
    request: Mapping[str, Any],
    response: Any,
    *,
    batch_id: str,
    batch_size: int,
    meta: CallMeta | None,
    item_usage: bool,
) -> dict[str, Any]:
    usage = meta.usage if meta else None
    return {
        "cache_format": CACHE_FORMAT,
        "created_at": _now(),
        "request": request,
        "response": response,
        "model_id_returned": meta.model_id_returned if meta else None,
        "usage": usage if item_usage else None,  # batched items carry batch-level usage only
        "batch": {"batch_id": batch_id, "batch_size": batch_size, "usage": usage},
        "proxy_expires": None,
    }


@dataclass
class _Tally:
    """What :func:`_serve_cached` has done so far; the report is built from it even when the call fails.

    ``n_sent`` counts the items of every request attempted, the failed one included.
    """

    keys: list[str] = field(default_factory=list)
    n_total: int = 0
    n_cached: int = 0
    n_sent: int = 0
    calls: list[CallMeta] = field(default_factory=list)
    hits: dict[str, HitRecord] = field(default_factory=dict)


def _hit_record(entry: Mapping[str, Any]) -> HitRecord:
    batch = entry["batch"]
    return HitRecord(entry["model_id_returned"], batch["batch_size"], batch["usage"])


def _serve_cached(
    cache: DiskCache,
    mode: CacheMode,
    namespace: str,
    requests: Sequence[Mapping[str, Any]],
    compute: Callable[[list[int]], Computed],
    *,
    chunk_size: int | None = None,
    items_per_request: int = 1,
    tally: _Tally,
) -> list[Any]:
    """Return one response per request, aligned to ``requests``, with a record of what was done (DESIGN.md §5.9).

    ``compute`` receives the indexes of the requests to send and returns their responses.

    - ``read_write``: hits are read, identical misses are sent once, results are stored.
    - ``write_only``: nothing is read, every request is sent as given (duplicates included) and
      one entry is stored per key.
    - ``read_only``: hits are read; a miss raises :class:`CacheMissError` and ``compute`` is never
      called.
    - ``off``: every request is sent, nothing is read or stored.

    ``compute`` is called once per chunk of at most ``chunk_size`` requests to send (all of them in
    one call when ``None``), so each call is one API request and each chunk is stored with its own
    batch record (DESIGN.md §10.3). If ``compute`` raises, or returns the wrong number of
    responses, that chunk stores nothing and earlier chunks stay stored.

    ``items_per_request`` is how many items one request stands for (a whole-request rerank entry
    stands for all its documents); it scales the item counts. ``tally`` is filled as the call
    proceeds, so the caller has it after a failure too.
    """
    if chunk_size is not None and chunk_size < 1:
        raise ValueError(f"chunk_size must be at least 1, got {chunk_size}")
    keys = [cache_key(request) for request in requests]
    tally.keys, tally.n_total = keys, len(requests) * items_per_request

    hits: dict[str, dict[str, Any]] = {}
    match mode:
        case CacheMode.READ_ONLY:
            hits = cache.get_many(namespace, keys) if requests else {}
            tally.hits = {key: _hit_record(entry) for key, entry in hits.items()}
            tally.n_cached = sum(1 for key in keys if key in hits) * items_per_request
            missing = list(dict.fromkeys(key for key in keys if key not in hits))
            if missing:
                raise CacheMissError(namespace, missing)
            return [hits[key]["response"] for key in keys]
        case CacheMode.READ_WRITE:
            hits = cache.get_many(namespace, keys) if requests else {}
            first_miss: dict[str, int] = {}
            for index, key in enumerate(keys):
                if key not in hits:
                    first_miss.setdefault(key, index)
            to_send = list(first_miss.values())
        case CacheMode.WRITE_ONLY | CacheMode.OFF:
            # Every request is sent exactly as given, duplicates included.
            to_send = list(range(len(requests)))
        case _:
            raise ValueError(f"unknown cache mode {mode!r}")

    tally.n_cached = sum(1 for key in keys if key in hits) * items_per_request
    tally.hits = {key: _hit_record(entry) for key, entry in hits.items()}
    sent_response: dict[int, Any] = {}
    step = chunk_size or len(to_send) or 1
    for start in range(0, len(to_send), step):
        chunk = to_send[start : start + step]
        tally.n_sent += len(chunk) * items_per_request
        computed = compute(chunk)
        if computed.meta is not None:
            tally.calls.append(computed.meta)  # the request completed, whatever the response count
        if len(computed.responses) != len(chunk):
            raise ValueError(f"client returned {len(computed.responses)} responses for {len(chunk)} items sent")
        sent_response.update(zip(chunk, computed.responses, strict=True))
        if mode is CacheMode.READ_WRITE or mode is CacheMode.WRITE_ONLY:
            batch_id = uuid.uuid4().hex
            cache.set_many(
                namespace,
                {
                    keys[index]: _entry(
                        requests[index],
                        response,
                        batch_id=batch_id,
                        batch_size=computed.batch_size or len(chunk),
                        meta=computed.meta,
                        item_usage=computed.item_usage,
                    )
                    for index, response in zip(chunk, computed.responses, strict=True)
                },
            )

    if mode is CacheMode.READ_WRITE:
        by_key = {key: entry["response"] for key, entry in hits.items()}
        by_key.update({keys[index]: response for index, response in sent_response.items()})
        return [by_key[key] for key in keys]
    return [sent_response[index] for index in range(len(requests))]


# --- decorators (DESIGN.md §5.9, §10.3) -------------------------------------------------------

#: Reads the metadata of the inner connector's most recent API call (DESIGN.md §10.3). The
#: connector, not the protocol, owns it; the caller wires this to the connector.
CallReader = Callable[[], CallMeta | None]


def _checked_limit(limit: int, what: str) -> int:
    if limit < 1:
        raise ValueError(f"the inner connector's {what} batch limit must be at least 1, got {limit}")
    return limit


class CachingEmbedder(_ReportHolder, Embedder):
    """Serve cached vectors, send only the misses to the inner embedder (DESIGN.md §5.9).

    The misses go out in chunks of at most the inner embedder's ``text_batch_limit``, one inner
    call per chunk, each chunk stored with its own ``CallMeta``: one batch record never covers
    several API requests (DESIGN.md §10.3). :meth:`last_report` describes the latest call.
    """

    def __init__(
        self,
        inner: Embedder,
        cache: DiskCache,
        *,
        mode: CacheMode,
        scope: CacheScope,
        read_call: CallReader | None = None,
    ) -> None:
        if scope.call_type != "embed_text":
            raise ValueError(f"CachingEmbedder needs an embed_text scope, got {scope.call_type!r}")
        self._inner, self._cache, self._mode, self._scope = inner, cache, CacheMode(mode), scope
        self._batch_limit = _checked_limit(inner.text_batch_limit, "text")
        self._read_call = read_call
        self.id = inner.id

    @property
    def dim(self) -> int:
        return self._inner.dim

    @property
    def text_batch_limit(self) -> int:
        return self._batch_limit

    def counters(self) -> dict[str, int]:
        """Delegate the cost counters; cache hits cost the provider nothing and are not counted."""
        return dict(cast(_Countable, self._inner).counters())

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, "document", self._inner.embed_documents)

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, "query", self._inner.embed_queries)

    def _embed(
        self,
        texts: Sequence[str],
        input_type: str,
        embed: Callable[[Sequence[str]], list[list[float]]],
    ) -> list[list[float]]:
        requests = [self._scope.request({"text": text}, {"input_type": input_type}) for text in texts]

        def compute(indexes: list[int]) -> Computed:
            vectors = embed([texts[index] for index in indexes])
            return Computed(
                [encode_vector(vector) for vector in vectors],
                self._read_call() if self._read_call else None,
            )

        encoded = self._run(
            self._cache, self._mode, self._scope.namespace, requests, compute, chunk_size=self._batch_limit
        )
        # A fresh vector is served from its stored form too, so a miss and a hit are bit-identical.
        return [decode_vector(item) for item in encoded]


#: The call types of an image embedder: the Cohere API, or an open-weight model on the local GPU (DESIGN.md §5.9).
IMAGE_CALL_TYPES = ("embed_image", "local_embed")


class CachingImageEmbedder(_ReportHolder, ImageEmbedder):
    """Serve cached image vectors, send only the misses to the inner embedder (DESIGN.md §5.9).

    One entry per image, keyed by the SHA-512 of the exact bytes sent and by ``input_type``
    (``query`` or ``document``), never by a path. The ``embed_image`` scope holds the rest. The
    misses go out in chunks of at most the inner embedder's ``image_batch_limit``.
    """

    def __init__(
        self,
        inner: ImageEmbedder,
        cache: DiskCache,
        *,
        mode: CacheMode,
        scope: CacheScope,
        read_call: CallReader | None = None,
    ) -> None:
        if scope.call_type not in IMAGE_CALL_TYPES:
            raise ValueError(f"CachingImageEmbedder needs an embed_image or local_embed scope, got {scope.call_type!r}")
        self._inner, self._cache, self._mode, self._scope = inner, cache, CacheMode(mode), scope
        self._batch_limit = _checked_limit(inner.image_batch_limit, "image")
        self._read_call = read_call
        self.id = inner.id

    @property
    def dim(self) -> int:
        return self._inner.dim

    @property
    def image_batch_limit(self) -> int:
        return self._batch_limit

    def counters(self) -> dict[str, int]:
        """Delegate the cost counters; cache hits cost the provider nothing and are not counted."""
        return dict(cast(_Countable, self._inner).counters())

    def embed_image_documents(self, images: Sequence[bytes]) -> list[list[float]]:
        return self._embed(images, "document", self._inner.embed_image_documents)

    def embed_image_queries(self, images: Sequence[bytes]) -> list[list[float]]:
        return self._embed(images, "query", self._inner.embed_image_queries)

    def _embed(
        self,
        images: Sequence[bytes],
        input_type: str,
        embed: Callable[[Sequence[bytes]], list[list[float]]],
    ) -> list[list[float]]:
        requests = [
            self._scope.request({"image_sha512": sha512_hex(image)}, {"input_type": input_type}) for image in images
        ]

        def compute(indexes: list[int]) -> Computed:
            vectors = embed([images[index] for index in indexes])
            return Computed(
                [encode_vector(vector) for vector in vectors],
                self._read_call() if self._read_call else None,
            )

        encoded = self._run(
            self._cache, self._mode, self._scope.namespace, requests, compute, chunk_size=self._batch_limit
        )
        # As for text, a fresh vector is served from its stored form, so a miss and a hit are bit-identical.
        return [decode_vector(item) for item in encoded]


class CachingRerankClient(_ReportHolder, RerankClient):
    """Cache one score per (query, document) pair and send only the unscored documents.

    With ``pointwise=False`` (``pointwise_cache: false``, DESIGN.md §9.7) the whole request is one
    entry, keyed with ``top_n`` (the document count, as the connector sends it) and the ordered document list, and is never split.
    The report counts documents, not entries, in both modes.
    """

    def __init__(
        self,
        inner: RerankClient,
        cache: DiskCache,
        *,
        mode: CacheMode,
        scope: CacheScope,
        pointwise: bool,
        read_call: CallReader | None = None,
    ) -> None:
        if scope.call_type != "rerank":
            raise ValueError(f"CachingRerankClient needs a rerank scope, got {scope.call_type!r}")
        self._inner, self._cache, self._mode, self._scope = inner, cache, CacheMode(mode), scope
        self._pointwise, self._read_call = pointwise, read_call

    def counters(self) -> dict[str, int]:
        """Delegate the cost counters; cache hits are free."""
        return dict(cast(_Countable, self._inner).counters())

    def rerank_scores(self, query: str, documents: Sequence[str]) -> list[float]:
        namespace = self._scope.namespace
        if not documents:
            self._run(self._cache, self._mode, namespace, [], lambda indexes: Computed([], None))
            return []

        if self._pointwise:
            requests = [
                self._scope.request({"query": query, "document": document}) for document in documents
            ]

            def compute(indexes: list[int]) -> Computed:
                scores = self._inner.rerank_scores(query, [documents[index] for index in indexes])
                return Computed(scores, self._read_call() if self._read_call else None)

            return cast(list[float], self._run(self._cache, self._mode, namespace, requests, compute))

        whole = [
            self._scope.request(
                {"query": query, "documents": list(documents)}, {"top_n": len(documents)}
            )
        ]

        def compute_whole(indexes: list[int]) -> Computed:
            scores = self._inner.rerank_scores(query, documents)
            meta = self._read_call() if self._read_call else None
            if len(scores) != len(documents):
                raise ScoreCountError(len(scores), len(documents), meta)
            return Computed([list(scores)], meta, batch_size=len(documents), item_usage=True)

        (result,) = self._run(
            self._cache, self._mode, namespace, whole, compute_whole, items_per_request=len(documents)
        )
        return cast(list[float], result)


class ScoreCountError(ValueError):
    """A whole-request rerank returned the wrong number of scores; ``meta`` is the completed request's."""

    def __init__(self, n_scores: int, n_documents: int, meta: CallMeta | None) -> None:
        super().__init__(f"client returned {n_scores} scores for {n_documents} documents")
        self.meta = meta


class _NotStored(Exception):
    """Raised inside ``compute`` to hand a refused caption back without storing it (DESIGN.md §5.9).

    ``meta`` is the refused request's :class:`CallMeta`, which still belongs in the report.
    """

    def __init__(self, meta: CallMeta | None) -> None:
        super().__init__()
        self.meta = meta


class CachingCaptioner(_ReportHolder, Captioner):
    """Serve cached captions; a miss makes one inner call (DESIGN.md §5.9).

    One entry per image, keyed by the SHA-512 of the exact bytes sent; the ``vlm`` scope holds the
    full prompt and every setting. ``repeat_index`` is part of the key only for the caption
    variability calls (DESIGN.md §5.8): there one decorator per repeat, in ``write_only`` mode, so
    every repeat keeps its own entry; without it the key has no ``repeat_index`` at all.

    Only a successful caption is stored (a truncated one is valid). A refused caption is returned
    and never stored, but its API request is in the report; a failure raises out of the inner call
    and stores nothing. The entry holds the text, ``truncated``, the raw stop reason and the three
    token counts, and a hit returns them; it has no ``record`` (no call was made).
    """

    def __init__(
        self,
        inner: Captioner,
        cache: DiskCache,
        *,
        mode: CacheMode,
        scope: CacheScope,
        repeat_index: int | None = None,
        read_call: CallReader | None = None,
    ) -> None:
        if scope.call_type != "vlm":
            raise ValueError(f"CachingCaptioner needs a vlm scope, got {scope.call_type!r}")
        if repeat_index is not None and repeat_index < 0:
            raise ValueError(f"repeat_index must be >= 0, got {repeat_index}")
        self._inner, self._cache, self._mode, self._scope = inner, cache, CacheMode(mode), scope
        self._repeat_index, self._read_call = repeat_index, read_call
        self.id = inner.id

    def caption(self, image_bytes: bytes) -> Caption:
        inputs: dict[str, Any] = {"image_sha512": sha512_hex(image_bytes)}
        if self._repeat_index is not None:
            inputs["repeat_index"] = self._repeat_index
        request = self._scope.request(inputs)
        namespace = self._scope.namespace
        live: list[Caption] = []

        def compute(indexes: list[int]) -> Computed:
            caption = self._inner.caption(image_bytes)
            live.append(caption)
            meta = self._read_call() if self._read_call else None
            if caption.refused:
                raise _NotStored(meta)
            return Computed(
                [
                    {
                        "text": caption.text,
                        "truncated": caption.truncated,
                        "stop_reason": caption.stop_reason,
                        "input_tokens": caption.input_tokens,
                        "output_tokens": caption.output_tokens,
                        "image_tokens": caption.image_tokens,
                    }
                ],
                meta,
                item_usage=True,
            )

        try:
            (stored,) = self._run(self._cache, self._mode, namespace, [request], compute)
        except _NotStored:
            return live[0]
        if live:  # a miss: return the live caption with its record and tokens
            return live[0]
        return Caption(
            text=stored["text"],
            truncated=stored["truncated"],
            refused=False,
            stop_reason=stored["stop_reason"],
            input_tokens=stored["input_tokens"],
            output_tokens=stored["output_tokens"],
            image_tokens=stored["image_tokens"],
        )


# --- verify (DESIGN.md §5.9) ------------------------------------------------------------------


@dataclass(frozen=True)
class VerifyReport:
    """Outcome of :func:`verify_cache`: the ``(namespace, key)`` pairs checked and those that failed."""

    checked_keys: tuple[tuple[str, str], ...]
    mismatched: tuple[tuple[str, str], ...]
    corrupt: tuple[tuple[str, str], ...]

    @property
    def checked(self) -> int:
        return len(self.checked_keys)

    @property
    def ok(self) -> bool:
        return not self.mismatched and not self.corrupt


def verify_cache(cache: DiskCache, *, sample: int | None, seed: int) -> VerifyReport:
    """Re-hash the stored canonical request of every entry (or of ``sample`` of them) against its key.

    The sample is drawn with ``derive_rng`` from the sorted ``(namespace, key)`` pairs, so the same
    ``seed`` checks the same entries. A value that cannot be read is reported as corrupt.
    """
    if sample is not None and sample < 0:
        raise ValueError(f"sample must be >= 0, got {sample}")
    pairs = cache.all_keys()
    if sample is not None and sample < len(pairs):
        chosen = derive_rng(seed, "cache_verify_sample").choice(len(pairs), size=sample, replace=False)
        pairs = [pairs[index] for index in sorted(chosen.tolist())]
    mismatched: list[tuple[str, str]] = []
    corrupt: list[tuple[str, str]] = []
    for namespace, key in pairs:
        try:
            entry = cache.get_many(namespace, [key])[key]
        except CacheCorruptionError as exc:
            logger.warning("cache verify: %s", exc)
            corrupt.append((namespace, key))
            continue
        if cache_key(entry["request"]) != key:
            mismatched.append((namespace, key))
    return VerifyReport(tuple(pairs), tuple(mismatched), tuple(corrupt))
