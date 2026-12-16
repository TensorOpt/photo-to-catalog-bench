"""Exact FAISS search with a deterministic cut-off, and system B's image-to-product search (DESIGN.md §4.1, §4.4).

Operates on an in-memory ``faiss.IndexFlatIP`` of client-side L2-normalised vectors plus an id map
(row number to entry ID; for B an entry is an image row, and a shared image has one row per product). Building and loading indexes is not done here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import faiss
import numpy as np

from benchmark.common.models import ScoredDoc
from benchmark.common.protocols import Searcher
from benchmark.common.ranking import ranking_sort_key


class FaissThreadsError(RuntimeError):
    """FAISS runs another thread count than ``search.faiss_threads`` (DESIGN.md §5.3); the run stops."""


def apply_faiss_threads(faiss_threads: int) -> None:
    """Set the process-wide FAISS thread count (``search.faiss_threads``, DESIGN.md §5.3).

    Call it after any torch or Hugging Face model has been loaded: loading them can change the
    process-wide OpenMP setting.
    """
    if faiss_threads < 1:
        raise ValueError(f"faiss_threads must be at least 1, got {faiss_threads}.")
    faiss.omp_set_num_threads(faiss_threads)


def assert_faiss_threads(faiss_threads: int) -> None:
    """Raise ``FaissThreadsError`` unless ``faiss.omp_get_max_threads()`` equals ``faiss_threads``.

    Called immediately before every warm-up and measured query, outside every timer (DESIGN.md §5.3).
    """
    actual = faiss.omp_get_max_threads()
    if actual != faiss_threads:
        raise FaissThreadsError(
            f"faiss_threads is {faiss_threads} but FAISS runs {actual} threads; something reset the process-wide "
            "OpenMP count (a torch or Hugging Face model loaded or run after apply_faiss_threads)."
        )


def normalise_rows(matrix: np.ndarray) -> None:
    """L2-normalise every row of the 2-D float32 ``matrix`` in place (DESIGN.md §4.1).

    Catalog vectors are normalised client-side before indexing, whatever the API returns. A row with a zero
    or non-finite norm cannot be normalised and raises ``ValueError``.
    """
    if matrix.ndim != 2 or matrix.dtype != np.float32:
        raise ValueError(f"expected a 2-D float32 matrix, got {matrix.ndim}-D {matrix.dtype}")
    norms = np.linalg.norm(matrix, axis=1)
    bad = np.flatnonzero(~np.isfinite(norms) | (norms <= 0.0))
    if bad.size:
        raise ValueError(f"row {int(bad[0])} has norm {float(norms[bad[0]])} and cannot be normalised")
    matrix /= norms[:, None]


def _check_ids(name: str, ids: Sequence[str], index: faiss.IndexFlatIP) -> None:
    if len(ids) != index.ntotal:
        raise ValueError(f"{name} has {len(ids)} entries but the index holds {index.ntotal} rows.")


def fetch_ranked(
    index: faiss.IndexFlatIP,
    entry_ids: Sequence[str],
    query_vector: np.ndarray,
    k: int,
    overfetch: int,
    *,
    keep_tie_group: bool,
) -> list[ScoredDoc]:
    """Top ``min(k, ntotal)`` entries with a deterministic cut-off (DESIGN.md §4.1).

    Requests ``k + overfetch`` rows (clamped to ``ntotal``), sorts by score descending then entry
    ID ascending, and doubles the over-fetch while a tie spans the whole fetch. With
    ``keep_tie_group`` every entry scoring at least the k-th score is returned (B's image-level
    candidate set); otherwise exactly the first ``min(k, ntotal)`` entries.
    """
    if k < 1 or overfetch < 1:
        raise ValueError(f"k and overfetch must be at least 1, got k={k}, overfetch={overfetch}.")
    _check_ids("entry_ids", entry_ids, index)
    if query_vector.shape != (index.d,):
        raise ValueError(
            f"query_vector has shape {query_vector.shape}, expected ({index.d},) for this index."
        )
    ntotal = int(index.ntotal)
    if ntotal == 0:
        return []
    k = min(k, ntotal)
    query = query_vector.astype(np.float32, copy=False).reshape(1, -1)

    while True:
        n_requested = min(k + overfetch, ntotal)  # never beyond ntotal: no -1 padding rows
        scores, rows = index.search(query, n_requested)
        ranked = sorted(
            (ScoredDoc(entry_ids[row], float(score)) for score, row in zip(scores[0], rows[0], strict=True)),
            key=ranking_sort_key,
        )
        kth_score = ranked[k - 1].score
        # The one sanctioned exact float comparison (DESIGN.md §4.1): identical vectors give
        # bitwise-identical scores, so equality means "the tie at the cut-off spans the fetch".
        tie_spans_fetch = ranked[-1].score == kth_score
        if n_requested == ntotal or not tie_spans_fetch:
            break
        overfetch *= 2

    if keep_tie_group:
        # Same sanctioned exact comparison: keep every entry tied with or above the k-th score.
        return [doc for doc in ranked if doc.score >= kth_score]
    return ranked[:k]


class ExactSearcher(Searcher):
    """Exact text-index search for A, A+R and C: ``doc_id`` is the entry ID (DESIGN.md §4.1, §4.5)."""

    def __init__(
        self, index: faiss.IndexFlatIP, entry_ids: Sequence[str], *, overfetch: int
    ) -> None:
        _check_ids("entry_ids", entry_ids, index)
        if overfetch < 1:
            raise ValueError(f"overfetch must be at least 1, got {overfetch}.")
        self._index = index
        self._entry_ids = entry_ids
        self._overfetch = overfetch

    def search(self, query_vector: np.ndarray, *, top_k: int) -> list[ScoredDoc]:
        return fetch_ranked(
            self._index,
            self._entry_ids,
            query_vector,
            top_k,
            self._overfetch,
            keep_tie_group=False,
        )


@dataclass(frozen=True)
class ProductSearchResult:
    """B's ranked products with the adaptive-k diagnostics (``b_k_final``, ``b_n_images_kept``)."""

    docs: list[ScoredDoc]
    k_final: int
    n_images_kept: int


_ROW_ID_SEPARATOR = "\0"


def row_ranking_id(image_id: str, product_id: str) -> str:
    """B's ranking ID of one index row: ``image_id`` and ``product_id`` joined by NUL (DESIGN.md §4.4).

    Sorting these strings sorts rows by ``image_id``, then ``product_id``, because NUL sorts before every other
    character (``"a\\0p" < "ab\\0p"``). An ID containing NUL would break that, so it raises ``ValueError``.
    """
    if _ROW_ID_SEPARATOR in image_id or _ROW_ID_SEPARATOR in product_id:
        raise ValueError(f"image_id and product_id must not contain NUL: {image_id!r}, {product_id!r}")
    return image_id + _ROW_ID_SEPARATOR + product_id


class ImageProductSearcher(Searcher):
    """System B: exact image search aggregated to products by max score (DESIGN.md §4.4)."""

    def __init__(
        self,
        index: faiss.IndexFlatIP,
        image_ids: Sequence[str],
        product_ids: Sequence[str],
        *,
        initial_k: int,
        overfetch: int,
    ) -> None:
        """``image_ids[row]`` and ``product_ids[row]`` name the image and the product of index row ``row``.

        An image shared by several products has one row per product (DESIGN.md §4.4, §4.8), so ``image_id`` may
        repeat; the ``(image_id, product_id)`` pairs must be unique. ``k``, ``ntotal`` and ``n_images_kept`` count rows.
        """
        _check_ids("image_ids", image_ids, index)
        _check_ids("product_ids", product_ids, index)
        if initial_k < 1 or overfetch < 1:
            raise ValueError(
                f"initial_k and overfetch must be at least 1, got {initial_k}, {overfetch}."
            )
        # The row's ranking ID joins image and product, so the generic cut-off sorts rows by score, then image_id,
        # then product_id.
        row_keys = [row_ranking_id(image, product) for image, product in zip(image_ids, product_ids, strict=True)]
        if len(set(row_keys)) != len(row_keys):
            raise ValueError("image_ids and product_ids contain a duplicate (image_id, product_id) pair.")
        self._index = index
        self._row_keys = row_keys
        self._product_of_row_key = dict(zip(row_keys, product_ids, strict=True))
        self._initial_k = initial_k
        self._overfetch = overfetch

    def search(self, query_vector: np.ndarray, *, top_k: int) -> list[ScoredDoc]:
        return self.search_with_stats(query_vector, top_k=top_k).docs

    def search_with_stats(self, query_vector: np.ndarray, *, top_k: int) -> ProductSearchResult:
        """Top ``top_k`` products plus the final nominal k and the images kept."""
        if top_k < 1:
            raise ValueError(f"top_k must be at least 1, got {top_k}.")
        ntotal = int(self._index.ntotal)
        if ntotal == 0:
            return ProductSearchResult([], 0, 0)

        nominal_k = min(self._initial_k, ntotal)
        while True:
            images = fetch_ranked(
                self._index,
                self._row_keys,
                query_vector,
                nominal_k,
                self._overfetch,
                keep_tie_group=True,
            )
            # Images arrive best-first, so the first image seen for a product is its max score.
            best_per_product: dict[str, float] = {}
            for image in images:
                best_per_product.setdefault(self._product_of_row_key[image.doc_id], image.score)
            if len(best_per_product) >= top_k or len(images) == ntotal or nominal_k == ntotal:
                break
            nominal_k = min(nominal_k * 2, ntotal)

        products = sorted(
            (ScoredDoc(product_id, score) for product_id, score in best_per_product.items()),
            key=ranking_sort_key,
        )
        return ProductSearchResult(products[:top_k], nominal_k, len(images))
