"""Frozen data models (DESIGN.md §3.7, §4.7, §10.1, §10.3).

Plain dataclasses; the only logic is input validation and the ``ImageQuery.from_bytes`` constructor.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

#: Call types of the cache namespaces and of the call records (DESIGN.md §5.9, §10.4); the one
#: home. ``local_embed`` is never proxied.
CALL_TYPES: tuple[str, ...] = ("vlm", "embed_text", "embed_image", "rerank", "local_embed")


def sha512_hex(data: bytes) -> str:
    """Lowercase hex SHA-512 of ``data``: the one image hash of the query, the cache key and the index."""
    return hashlib.sha512(data).hexdigest()


@dataclass(frozen=True)
class ScoredDoc:
    """One scored doc.

    There is intentionally no ``position`` field: position is derived as the 1-based index
    into ``RankedResult.docs`` at write time so it cannot drift.
    """

    doc_id: str
    score: float


@dataclass(frozen=True)
class RankedResult:
    """One query's ranked list, ordered by position; ``docs[0]`` is rank 1."""

    query_id: str
    docs: Sequence[ScoredDoc]


@dataclass(frozen=True)
class ImageQuery:
    """What a pipeline receives for one query (DESIGN.md §4.7): ID, image bytes, SHA-512, nothing else."""

    query_id: str
    image_bytes: bytes
    sha512: str

    @classmethod
    def from_bytes(cls, query_id: str, image_bytes: bytes) -> ImageQuery:
        """Build a query, computing the lowercase hex SHA-512 of ``image_bytes``."""
        return cls(query_id, image_bytes, sha512_hex(image_bytes))


@dataclass(frozen=True)
class Product:
    """One row of ``products.jsonl`` (DESIGN.md §3.7), with immutable containers."""

    product_id: str
    group_id: str
    small_galleries: tuple[str, ...]
    item_name: str
    product_type: str | None
    doc_text: str
    doc_capped: bool
    lang_tags: Mapping[str, str]
    image_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        # Copy the containers so the row is immutable even when built from lists and dicts.
        object.__setattr__(self, "small_galleries", tuple(self.small_galleries))
        object.__setattr__(self, "image_ids", tuple(self.image_ids))
        object.__setattr__(self, "lang_tags", MappingProxyType(dict(self.lang_tags)))


@dataclass(frozen=True)
class CatalogImage:
    """One row of ``catalog_images.csv`` (DESIGN.md §3.7); ``path`` is relative to ``data/prepared/``."""

    image_id: str
    product_id: str
    resolution: str  # small | original
    path: str
    width: int
    height: int
    bytes: int
    sha512: str


@dataclass(frozen=True)
class FailedAttempt:
    """One failed attempt of an API call (``failed_attempts`` in DESIGN.md §10.4)."""

    attempt: int
    error_code: str
    status: int | None
    ms: float


@dataclass(frozen=True)
class CallRecord:
    """HTTP-level result of one API call (DESIGN.md §10.3).

    A ``local_embed`` call of an open-weight variant (DESIGN.md §4.6, §10.4) has no connection: ``connection_reused``,
    ``stale_reconnects`` and ``cache_status`` are ``None``, ``attempts`` is 1, and ``ms_preprocess`` holds the CPU time
    of decoding, padding and the processor (every other call leaves it ``None``).
    """

    attempts: int
    failed_attempts: tuple[FailedAttempt, ...]
    ms: float | None
    ms_incl_retries: float
    usage: Mapping[str, Any] | None
    connection_reused: bool | None
    stale_reconnects: int | None
    error_code: str | None
    cache_status: str | None
    ms_preprocess: float | None = None


class CallError(RuntimeError):
    """A model call that failed; the base of ``ProviderError`` (DESIGN.md §5.6, §10.3).

    ``error_code`` is one of the scalar codes of DESIGN.md §5.6 and ``record`` the failed request's
    :class:`CallRecord` (``None`` when there is none), so a caching decorator can report the failure
    without knowing a provider.
    """

    error_code: str
    record: CallRecord | None


@dataclass(frozen=True)
class Caption:
    """One VLM caption (DESIGN.md §4.2, §5.2, §5.6).

    ``refused`` is the connector's refusal verdict (an empty caption after stripping, or a
    provider refusal or safety signal); ``text`` then holds whatever text came back, possibly
    empty, and is never sent to embedding. ``truncated`` is a stop at the token limit with
    visible text (``a_caption_truncated``). ``stop_reason`` is the raw provider reason for
    ``calls_{ts}.jsonl`` (the provider's value only, never composed). ``refusal_source`` names where a
    refusal came from when it is not the stop reason itself (``message.refusal``,
    ``promptFeedback.blockReason``), else ``None``. The token fields come from the usage object and follow DESIGN.md §5.2
    (``None`` when the provider reports none). ``record`` is the HTTP-level result of the call,
    ``None`` when the caption was served from the cache.
    """

    text: str
    truncated: bool
    refused: bool
    stop_reason: str | None
    input_tokens: int | None = None
    output_tokens: int | None = None
    image_tokens: int | None = None
    record: CallRecord | None = None
    refusal_source: str | None = None
