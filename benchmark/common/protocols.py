"""Abstraction seams (DESIGN.md §10.1).

- **ABCs** for the behavioural retrieval seams ``Searcher`` and ``Reranker``.
- **Structural Protocols** for the provider connectors: ``Embedder`` and ``RerankClient`` (text,
  copied from the house), plus ``ImageEmbedder`` and ``Captioner`` for this benchmark.

Pipelines depend on these, never on a provider's wire format. The Protocols are ``@runtime_checkable`` so
tests can use ``isinstance`` (it checks method presence only; rely on mypy for the rest).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from benchmark.common.models import Caption, ScoredDoc


class Searcher(ABC):
    """Anything that turns a query vector into a ranked list of docs (DESIGN.md §4.1)."""

    @abstractmethod
    def search(self, query_vector: np.ndarray, *, top_k: int) -> list[ScoredDoc]:
        """Return up to ``top_k`` docs ranked best-first (score descending, then ``doc_id`` ascending).

        ``query_vector`` is an L2-normalised 1-D float32 array.
        """
        ...

    def bulk_search(
        self, query_vectors: Sequence[np.ndarray], *, top_k: int
    ) -> list[list[ScoredDoc]]:
        """Search several query vectors; results are ALIGNED to ``query_vectors`` by index.

        The default loops :meth:`search`; efficient backends may override it.
        """
        return [self.search(query_vector, top_k=top_k) for query_vector in query_vectors]


class Reranker(ABC):
    """Rescores and reorders a candidate list for a query text, client-side."""

    @abstractmethod
    def rerank(self, query: str, candidates: Sequence[ScoredDoc]) -> list[ScoredDoc]:
        """Return ``candidates`` reordered best-first by the model's relevance scores."""
        ...


@runtime_checkable
class Embedder(Protocol):
    """A text-embedding provider connector.

    ``id`` is the model ID; ``dim`` the output dimensionality; ``text_batch_limit`` the largest
    number of texts one API request takes (the caching decorator chunks its misses at it,
    DESIGN.md §10.3).
    """

    id: str

    @property
    def dim(self) -> int: ...
    @property
    def text_batch_limit(self) -> int: ...
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]: ...


@runtime_checkable
class ImageEmbedder(Protocol):
    """An image-embedding connector: one vector per image, aligned to the input.

    The caller states whether the images are queries or catalog documents (DESIGN.md §4.1), as the
    text ``Embedder`` does with ``embed_queries`` and ``embed_documents``: the provider's
    ``input_type`` differs, so the same image embeds differently. ``image_batch_limit`` is the
    largest number of images one API request takes (1 while ``batch_size_image`` is null,
    DESIGN.md §9.6).
    """

    id: str

    @property
    def dim(self) -> int: ...
    @property
    def image_batch_limit(self) -> int: ...
    def embed_image_documents(self, images: Sequence[bytes]) -> list[list[float]]: ...
    def embed_image_queries(self, images: Sequence[bytes]) -> list[list[float]]: ...


@runtime_checkable
class Captioner(Protocol):
    """A VLM captioning connector: one :class:`Caption` per image (DESIGN.md §5.6).

    A refusal is a result (``refused = True``), not an exception, so a caller can record it and the
    cache can decline to store it; a failed call (HTTP error, ``invalid_response``,
    ``empty_output``) raises ``ProviderError``.
    """

    id: str

    def caption(self, image_bytes: bytes) -> Caption: ...


@runtime_checkable
class RerankClient(Protocol):
    """A rerank provider connector.

    Returns one relevance score per document, ALIGNED 1:1 to ``documents`` (higher = more relevant).
    """

    def rerank_scores(self, query: str, documents: Sequence[str]) -> list[float]: ...
