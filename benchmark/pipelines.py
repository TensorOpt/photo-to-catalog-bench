"""Caption and image pipelines, one query at a time (DESIGN.md §4.2 to §4.5, §5.1, §5.2, §5.6).

A pipeline receives an :class:`~benchmark.common.models.ImageQuery` and nothing else (DESIGN.md §4.7): ground
truth never enters. It returns a :class:`PipelineOutcome`: the per-query record fields of DESIGN.md §5.2, the ranked
lists with scores, the L2-normalised query vector, and one :class:`StageCall` per model call holding the decorator's
:class:`~benchmark.common.cache.CacheReport` for the runner to log. The cache mode is the decorators' business (set
by the command, DESIGN.md §5.9); a pipeline never chooses it.

- :class:`CaptionPipeline`: caption, embed, text search (A), then rerank (A+R, and ``a+r-fast`` inside it). The
  ``a-large`` variant is the same pipeline without reranking (:meth:`CaptionPipeline.a_large`).
- :class:`ImagePipeline`: one query-image embedding shared by B and C, then B's and C's searches in ``search_order``.
  With no text searcher it is an image variant's pipeline (``b-dinov2``, ``b-siglip2``): any ``ImageEmbedder`` and
  any ``ImageProductSearcher`` fit, so a local embedder is wiring, not a change here.
- :class:`QueryPipelines`: the canonical pipeline list, shuffled once per query (``pipeline_order``), run in that
  order and merged into the query's record.

Timing (DESIGN.md §5.3): every API stage reads ``CallRecord.ms`` and ``ms_incl_retries`` from the report of the
inner connector, never a timer around a caching decorator; only the local FAISS searches are timed here, with an
injectable ``perf_counter_ns``. A timing cell is ``None`` (an empty CSV cell) when any call it includes failed,
was refused, was never made or was served in whole or in part from the local cache (DESIGN.md §5.2).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from benchmark.common.cache import CacheReport
from benchmark.common.determinism import derive_rng
from benchmark.common.models import CallError, Caption, ImageQuery, ScoredDoc
from benchmark.common.protocols import (
    Captioner,
    Embedder,
    ImageEmbedder,
    RerankClient,
    Searcher,
)
from benchmark.common.ranking import rerank_local
from benchmark.common.usage import GPU_SECONDS_FIELD
from benchmark.config import (
    A_LARGE,
    A_R_FAST,
    RERANK_BILLED_FIELD,
    SHARED_IMAGE_CALL_SYSTEM,
    VARIANT_IDS,
)
from benchmark.io_csv import (
    A_RERANK_FAST_SUFFIXES,
    OPEN_WEIGHT_SUFFIXES,
    PER_QUERY_CAPTION,
    PER_QUERY_IMAGE,
    repeat_system_id,
    variant_prefix,
)
from benchmark.providers.inference import IMAGE_TOKEN_FIELD, TEXT_TOKEN_FIELD
from benchmark.search import ImageProductSearcher, normalise_rows

#: ``derive_rng`` purpose labels (DESIGN.md §3, §5.1); the one home.
PURPOSE_PIPELINE_ORDER = "pipeline_order"
PURPOSE_SEARCH_ORDER = "search_order"
PURPOSE_RERANK_ORDER = "rerank_order"

CAPTION_PIPELINE = "caption"
IMAGE_PIPELINE = "image"
#: Variants that are their own pipeline (DESIGN.md §5.1); ``a+r-fast`` runs inside the caption pipeline.
STANDALONE_VARIANTS = tuple(variant for variant in VARIANT_IDS if variant != A_R_FAST)

#: One billing block of the search-unit rule: one unit per started block of 100 documents (DESIGN.md §5.2).
SEARCH_UNIT_BLOCK_DOCUMENTS = 100

#: Rerank stage names in canonical order, as written in the ``rerank_order`` field (DESIGN.md §5.2).
PRO, FAST = "pro", "fast"
#: The ranking ID and record-field prefix of the Pro rerank stage, A+R (DESIGN.md §5.2); the Fast stage is ``a+r-fast``.
PRO_SYSTEM, PRO_PREFIX = "A+R", "r_"
_RERANK_NAMES = (PRO, FAST)

Clock = Callable[[], int]


# --- clients: a connector decorated by the cache, which reports on its last call ----------------


class Reporting(Protocol):
    """A caching decorator: describes its most recent public call (DESIGN.md §10.3)."""

    def last_report(self) -> CacheReport: ...


class CaptionClient(Captioner, Reporting, Protocol): ...


class TextEmbedClient(Embedder, Reporting, Protocol): ...


class ImageEmbedClient(ImageEmbedder, Reporting, Protocol): ...


class RerankReportingClient(RerankClient, Reporting, Protocol): ...


# --- results -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StageCall:
    """One model call of a pipeline, for ``calls_{ts}.jsonl`` (DESIGN.md §10.4).

    ``call`` is the call type (``vlm``, ``embed_text``, ``embed_image``, ``rerank``, or ``local_embed`` for an open-weight variant) and ``system`` the system the
    call belongs to (``A``, ``A+R``, ``B+C``, or a variant ID; the Fast rerank is ``a+r-fast``). ``caption`` is the
    VLM result of a ``vlm`` call, for its refusal and truncation fields; ``None`` if the call failed.
    """

    pipeline: str
    system: str
    call: str
    report: CacheReport
    caption: Caption | None = None


@dataclass(frozen=True)
class PipelineOutcome:
    """What one pipeline produced for one query.

    ``fields`` are per-query record fields keyed by their ``per_query_{ts}.csv`` column; ``rankings`` map a system ID
    (``A``, ``A+R``, ``B``, ``C`` or a variant ID, as in ``result_{ts}.csv``) to its ranked list, empty when that
    system failed or was refused; ``vectors`` map the ``progress.jsonl`` vector key (``caption``, ``image``,
    ``caption__a-large``, ...) to the L2-normalised float32 query vector, ``None`` where none was produced.
    """

    pipeline: str
    fields: Mapping[str, Any]
    rankings: Mapping[str, list[ScoredDoc]]
    vectors: Mapping[str, np.ndarray | None]
    calls: tuple[StageCall, ...]


@dataclass(frozen=True)
class QueryOutcome:
    """The merge of every pipeline's outcome for one query; ``calls`` are in execution order."""

    record: Mapping[str, Any]
    rankings: Mapping[str, list[ScoredDoc]]
    vectors: Mapping[str, np.ndarray | None]
    calls: tuple[StageCall, ...]


class Pipeline(Protocol):
    """What :class:`QueryPipelines` runs."""

    def run(self, query: ImageQuery) -> PipelineOutcome: ...


# --- ordering ------------------------------------------------------------------------------------


def _shuffled(seed: int, purpose: str, query_id: str, items: Sequence[str]) -> list[str]:
    """``items`` in the order of ``derive_rng(seed, purpose, query_id).permutation`` (DESIGN.md §5.1)."""
    rng = derive_rng(seed, purpose, query_id)
    return [items[int(i)] for i in rng.permutation(len(items))]


def variant_vector_key(kind: str, variant: str) -> str:
    """The ``progress.jsonl`` vector key of a variant: ``caption__a-large``, ``image__b-dinov2`` (DESIGN.md §10.4)."""
    return f"{kind}__{variant}"


def pipeline_order(seed: int, query_id: str, variants: Sequence[str]) -> list[str]:
    """Pipeline IDs in execution order for one query (DESIGN.md §5.1).

    The canonical list is ``caption``, ``image``, then the active standalone variants sorted alphabetically
    (``a+r-fast`` is not a pipeline of its own); the shuffle is ``derive_rng(seed, "pipeline_order", query_id)``, so
    neither the order of the ``--variant`` flags nor the query's position matters.
    """
    if len(set(variants)) != len(variants):
        raise ValueError(f"duplicate variant in {list(variants)}")
    unknown = [v for v in variants if v not in VARIANT_IDS]
    if unknown:
        raise ValueError(f"unknown variant {unknown[0]!r}; expected one of {VARIANT_IDS}")
    canonical = [CAPTION_PIPELINE, IMAGE_PIPELINE, *sorted(v for v in variants if v in STANDALONE_VARIANTS)]
    return _shuffled(seed, PURPOSE_PIPELINE_ORDER, query_id, canonical)


# --- reading a CacheReport -----------------------------------------------------------------------


@dataclass(frozen=True)
class CallView:
    """One stage's call, read from its report.

    ``attempts``: the call's attempts; 0 if it was never made; ``None`` if the local cache served it. ``ms`` and
    ``ms_incl_retries`` are the connector's figures, ``None`` when there is no complete live call to time.
    """

    attempts: int | None
    ms: float | None
    ms_incl_retries: float | None


NOT_MADE = CallView(0, None, None)


def view_of(report: CacheReport) -> CallView:
    """Read a stage's single request from ``report`` (DESIGN.md §5.2, §5.6, §10.3).

    A failed call reports its attempts from the failed request's record and no timing. A report with no request
    and items was served from the local cache. A call that was only partly served from the cache is a smaller call
    than a live one, so it keeps its attempts but has no timing.
    """
    if report.failure is not None:
        record = report.failure.record
        return CallView(record.attempts if record is not None else None, None, None)
    if len(report.calls) > 1:
        raise ValueError(f"a stage makes at most one request, the report of {report.namespace} holds {len(report.calls)}")
    if not report.calls:
        return CallView(None, None, None) if report.n_items_total else NOT_MADE
    record = report.calls[0].record
    if report.n_items_cached:
        return CallView(record.attempts, None, None)
    return CallView(record.attempts, record.ms, record.ms_incl_retries)


def _sum(*values: float | None) -> float | None:
    """The sum, or ``None`` if any part is missing (a composite timing is empty then, DESIGN.md §5.2)."""
    if any(value is None for value in values):
        return None
    return float(sum(v for v in values if v is not None))


def _number(usage: Mapping[str, Any] | None, field_name: str) -> float | None:
    value = None if usage is None else usage.get(field_name)
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def live_usage(report: CacheReport, field_name: str) -> float | None:
    """The usage the API reported for this call's requests (0.0 when none was made)."""
    parts = [_number(call.usage, field_name) for call in report.calls]
    return None if any(part is None for part in parts) else float(sum(p for p in parts if p is not None))


def _item_usage(report: CacheReport, key: str, field_name: str) -> float | None:
    """One item's usage: the stored share of a hit, else its share of this call's live usage (DESIGN.md §5.2).

    Usage reconstructed from batch shares is fractional, so it is a float.
    """
    hit = report.hits.get(key)
    if hit is not None:
        usage = _number(hit.usage, field_name)
        return None if usage is None else usage / hit.batch_size
    live = live_usage(report, field_name)
    return None if live is None or not report.n_items_sent else live / report.n_items_sent


def billing_field(billing_unit: str) -> str:
    if billing_unit not in RERANK_BILLED_FIELD:
        raise ValueError(f"unknown billing unit {billing_unit!r}; expected one of {tuple(RERANK_BILLED_FIELD)}")
    return RERANK_BILLED_FIELD[billing_unit]


def rerank_billed(report: CacheReport, billing_unit: str) -> float | None:
    """The rerank usage as a full live call would bill it, even on a partial cache hit (``r_billed``, DESIGN.md §5.2).

    A call that sent every document slot live bills exactly the usage the API reported. Otherwise (smoke runs only):
    under token billing it is the sum over all ``n_items_total`` slots of each slot's share, its share of this call's
    live usage if its key was sent now, else the stored share of its key (a key that fills two slots counts twice; a
    whole-request entry is its stored usage); under search-unit billing it is ``ceil(n_items_total / 100)`` units,
    one per started block of 100 documents.
    """
    field_name = billing_field(billing_unit)
    if report.n_items_cached == 0 and report.n_items_sent == report.n_items_total:
        return live_usage(report, field_name)
    if billing_unit == "search_units":
        return float(math.ceil(report.n_items_total / SEARCH_UNIT_BLOCK_DOCUMENTS))
    if billing_unit != "tokens":
        raise ValueError(f"unknown billing unit {billing_unit!r}")
    if len(report.keys) != report.n_items_total:  # a whole-request entry: one key for all the documents
        (key,) = report.keys
        hit = report.hits.get(key)
        return _number(hit.usage, field_name) if hit is not None else _item_usage(report, key, field_name)
    shares = [_item_usage(report, key, field_name) for key in report.keys]
    return None if any(share is None for share in shares) else float(sum(s for s in shares if s is not None))


def reconstructed_usage(report: CacheReport, billing_unit: str | None = None) -> dict[str, float] | None:
    """The usage of a call that the local cache served in full: the stored shares of its slots (DESIGN.md §10.4).

    Each slot contributes its stored usage divided by the batch size it was stored with, field by field, so a cached
    stage is never free in the cost estimate. A rerank call passes its ``billing_unit`` and gets the one billed field
    as :func:`rerank_billed` rebuilds it (a plain sum of batch shares would count two search units for 100 pairs
    cached from two earlier calls). ``None`` when any slot has no stored usage.
    """
    if billing_unit is not None:
        billed = rerank_billed(report, billing_unit)
        return None if billed is None else {billing_field(billing_unit): billed}
    total: dict[str, float] = {}
    for key in report.keys:
        hit = report.hits[key]
        if hit.usage is None:
            return None
        for name, value in hit.usage.items():
            if isinstance(value, int | float) and not isinstance(value, bool):
                total[name] = total.get(name, 0.0) + value / hit.batch_size
    return total


def _query_vector(vectors: Sequence[Sequence[float]]) -> np.ndarray:
    """The one returned vector as a float32 array, L2-normalised client-side (DESIGN.md §4.1)."""
    if len(vectors) != 1:
        raise ValueError(f"expected one vector for one query, got {len(vectors)}")
    matrix = np.asarray([vectors[0]], dtype=np.float32)
    normalise_rows(matrix)
    return matrix[0]


def _empty_fields(columns: Iterable[str]) -> dict[str, Any]:
    """A record with every column unset: attempts 0 (never made), ``refused`` false, the rest ``None`` (empty cell)."""
    return {
        column: 0 if column.endswith("attempts") else False if column.endswith("refused") else None
        for column in columns
    }


def _timed_search(clock: Clock, search: Callable[[], Any]) -> tuple[Any, float]:
    """Run a local search and return its result and its wall time in ms (DESIGN.md §5.3)."""
    start = clock()
    result = search()
    return result, (clock() - start) / 1_000_000


# --- caption pipeline ----------------------------------------------------------------------------


@dataclass(frozen=True)
class RerankStage:
    """One rerank call inside the caption pipeline (DESIGN.md §4.3).

    ``name`` is the ``rerank_order`` token, ``system`` the ranking ID and ``field_prefix`` the prefix of its
    record fields (``r_`` for Pro, ``v_a_r_fast_`` for Fast).
    """

    name: str
    system: str
    field_prefix: str
    client: RerankReportingClient


def pro_stage(client: RerankReportingClient) -> RerankStage:
    """The A+R rerank (default Pro)."""
    return RerankStage(PRO, PRO_SYSTEM, PRO_PREFIX, client)


def fast_stage(client: RerankReportingClient) -> RerankStage:
    """The optional ``a+r-fast`` rerank."""
    return RerankStage(FAST, A_R_FAST, variant_prefix(A_R_FAST), client)


class CaptionPipeline:
    """Caption, embed, text search, then rerank (DESIGN.md §4.2, §4.3, §5.6).

    Use :meth:`main` (A, A+R and ``a+r-fast``) or :meth:`a_large`. An upstream failure or a refusal skips every
    later call: their attempts are 0 and their error fields stay empty (DESIGN.md §5.6). The reranks are independent
    of each other: a failure of one never skips the other. An empty caption is never embedded.
    """

    def __init__(
        self,
        *,
        pipeline_id: str,
        system: str,
        field_prefix: str,
        vector_key: str,
        captioner: CaptionClient,
        embedder: TextEmbedClient,
        searcher: Searcher,
        seed: int,
        top_k: int,
        rerank_stages: Sequence[RerankStage] = (),
        doc_texts: Mapping[str, str] | None = None,
        billing_unit: str | None = None,
        clock: Clock = time.perf_counter_ns,
    ) -> None:
        names = [stage.name for stage in rerank_stages]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate rerank stage in {names}")
        if unknown := [n for n in names if n not in _RERANK_NAMES]:
            raise ValueError(f"unknown rerank stage {unknown[0]!r}; expected one of {_RERANK_NAMES}")
        if rerank_stages:
            if PRO not in names:
                raise ValueError("the rerank stages must include 'pro': a+r-fast only runs next to A+R")
            if doc_texts is None or billing_unit is None:
                raise ValueError("rerank stages need doc_texts and a billing unit")
            billing_field(billing_unit)
        self._id, self._system, self._prefix, self._vector_key = pipeline_id, system, field_prefix, vector_key
        self._captioner, self._embedder, self._searcher = captioner, embedder, searcher
        self._seed, self._top_k, self._clock = seed, top_k, clock
        self._stages = sorted(rerank_stages, key=lambda stage: _RERANK_NAMES.index(stage.name))
        self._doc_texts = doc_texts
        self._billing_unit = billing_unit

    @classmethod
    def main(
        cls,
        *,
        captioner: CaptionClient,
        embedder: TextEmbedClient,
        searcher: Searcher,
        seed: int,
        top_k: int,
        rerank_stages: Sequence[RerankStage],
        doc_texts: Mapping[str, str],
        billing_unit: str,
        clock: Clock = time.perf_counter_ns,
    ) -> CaptionPipeline:
        """The main caption pipeline: A, A+R, and ``a+r-fast`` when a Fast stage is given."""
        if PRO not in [stage.name for stage in rerank_stages]:
            raise ValueError("the main caption pipeline always runs the 'pro' rerank (A+R)")
        return cls(
            pipeline_id=CAPTION_PIPELINE, system="A", field_prefix="a_", vector_key="caption",
            captioner=captioner, embedder=embedder, searcher=searcher, seed=seed, top_k=top_k,
            rerank_stages=rerank_stages, doc_texts=doc_texts, billing_unit=billing_unit, clock=clock,
        )  # fmt: skip

    @classmethod
    def a_large(
        cls,
        *,
        captioner: CaptionClient,
        embedder: TextEmbedClient,
        searcher: Searcher,
        seed: int,
        top_k: int,
        clock: Clock = time.perf_counter_ns,
    ) -> CaptionPipeline:
        """The ``a-large`` variant: its own VLM call, caption embedding and text search, no rerank (DESIGN.md §5.1)."""
        variant = A_LARGE
        return cls(
            pipeline_id=variant, system=variant, field_prefix=variant_prefix(variant), vector_key=variant_vector_key("caption", variant),
            captioner=captioner, embedder=embedder, searcher=searcher, seed=seed, top_k=top_k, clock=clock,
        )  # fmt: skip

    @classmethod
    def repeat(
        cls,
        repeat: int,
        *,
        captioner: CaptionClient,
        embedder: TextEmbedClient,
        searcher: Searcher,
        seed: int,
        top_k: int,
        clock: Clock = time.perf_counter_ns,
    ) -> CaptionPipeline:
        """Repeat ``repeat`` of the caption variability run: A's caption, caption embedding and text search, no rerank,
        ranked as ``A-rep<repeat>`` (DESIGN.md §5.8). ``captioner`` is keyed with this ``repeat_index`` (DESIGN.md §5.9)."""
        return cls(
            pipeline_id=CAPTION_PIPELINE, system=repeat_system_id(repeat), field_prefix="a_", vector_key="caption",
            captioner=captioner, embedder=embedder, searcher=searcher, seed=seed, top_k=top_k, clock=clock,
        )  # fmt: skip

    def run(self, query: ImageQuery) -> PipelineOutcome:
        p = self._prefix
        fields: dict[str, Any] = _empty_fields(f"{p}{column[len('a_'):]}" for column in PER_QUERY_CAPTION if column.startswith("a_"))
        if self._stages:  # the seeded order is recorded even when the calls it orders never run (DESIGN.md §5.2)
            fields["rerank_order"] = (
                ">".join(stage.name for stage in self._rerank_sequence(query.query_id)) if len(self._stages) > 1 else ""
            )
        rankings: dict[str, list[ScoredDoc]] = {self._system: []}
        calls: list[StageCall] = []
        for stage in self._stages:
            rankings[stage.system] = []
            fields.update(self._empty_rerank_fields(stage))
        vector = self._upstream(query, fields, rankings, calls)
        return PipelineOutcome(self._id, fields, rankings, {self._vector_key: vector}, tuple(calls))

    def _empty_rerank_fields(self, stage: RerankStage) -> dict[str, Any]:
        return _empty_fields(f"{stage.field_prefix}{suffix}" for suffix in A_RERANK_FAST_SUFFIXES)

    def _rerank_sequence(self, query_id: str) -> list[RerankStage]:
        """The stages in this query's ``rerank_order`` (a pure function of the seed and ``query_id``)."""
        if len(self._stages) < len(_RERANK_NAMES):
            return list(self._stages)
        order = _shuffled(self._seed, PURPOSE_RERANK_ORDER, query_id, [stage.name for stage in self._stages])
        return sorted(self._stages, key=lambda stage: order.index(stage.name))

    def _upstream(
        self, query: ImageQuery, fields: dict[str, Any], rankings: dict[str, list[ScoredDoc]], calls: list[StageCall]
    ) -> np.ndarray | None:
        """Caption, embed, search and rerank; return the caption vector, or ``None`` when an upstream call stopped it."""
        p = self._prefix
        # 1. Caption.
        caption: Caption | None
        try:
            caption = self._captioner.caption(query.image_bytes)
            error = None
        except CallError as exc:
            caption, error = None, exc.error_code
        report = self._captioner.last_report()
        calls.append(StageCall(self._id, self._system, "vlm", report, caption))
        caption_view = view_of(report)
        fields[f"{p}vlm_attempts"] = caption_view.attempts
        if caption is None:
            fields[f"{p}error"] = error
            return None
        fields[f"{p}caption"] = caption.text
        fields[f"{p}caption_truncated"] = caption.truncated
        fields[f"{p}vlm_input_tokens"] = caption.input_tokens
        fields[f"{p}vlm_output_tokens"] = caption.output_tokens
        fields[f"{p}vlm_image_tokens"] = caption.image_tokens
        if caption.refused:
            fields[f"{p}refused"] = True
            return None
        if not caption.text.strip():  # the connector classifies blanks (DESIGN.md §5.6); never embed one
            raise ValueError("connector returned a blank caption not flagged refused (DESIGN.md §5.6)")
        fields[f"{p}ms_caption"] = caption_view.ms

        # 2. Embed the caption as a text query.
        try:
            raw_vectors = self._embedder.embed_queries([caption.text])
            error = None
        except CallError as exc:
            raw_vectors, error = [], exc.error_code
        report = self._embedder.last_report()
        calls.append(StageCall(self._id, self._system, "embed_text", report))
        embed_view = view_of(report)
        fields[f"{p}embed_attempts"] = embed_view.attempts
        if error is not None:
            fields[f"{p}error"] = error
            return None
        fields[f"{p}ms_embed"] = embed_view.ms
        fields[f"{p}embed_tokens"] = _item_usage(report, report.keys[0], TEXT_TOKEN_FIELD)
        vector = _query_vector(raw_vectors)

        # 3. Search the text index (local: timed here).
        candidates, ms_search = _timed_search(self._clock, lambda: self._searcher.search(vector, top_k=self._top_k))
        rankings[self._system] = candidates
        fields[f"{p}ms_search"] = ms_search
        total = _sum(caption_view.ms, embed_view.ms, ms_search)
        total_incl = _sum(caption_view.ms_incl_retries, embed_view.ms_incl_retries, ms_search)
        fields[f"{p}ms_total"] = total
        fields[f"{p}ms_total_incl_retries"] = total_incl

        # 4. Rerank A's top candidates, each stage on the same caption and the same list.
        for stage in self._rerank_sequence(query.query_id):
            ranked, stage_fields = self._rerank(stage, caption.text, candidates, total, total_incl, calls)
            rankings[stage.system] = ranked
            fields.update(stage_fields)
        return vector

    def _rerank(
        self,
        stage: RerankStage,
        query_text: str,
        candidates: list[ScoredDoc],
        a_total: float | None,
        a_total_incl: float | None,
        calls: list[StageCall],
    ) -> tuple[list[ScoredDoc], dict[str, Any]]:
        assert self._doc_texts is not None and self._billing_unit is not None  # a stage implies both (constructor)
        q = stage.field_prefix
        try:
            ranked = rerank_local(
                query_text, candidates, rank_window_size=self._top_k,
                doc_text=self._doc_texts.__getitem__, score_fn=stage.client.rerank_scores,
            )  # fmt: skip
            error = None
        except CallError as exc:
            ranked, error = [], exc.error_code
        report = stage.client.last_report()
        calls.append(StageCall(self._id, stage.system, "rerank", report))
        view = view_of(report)
        fields = self._empty_rerank_fields(stage)
        fields[f"{q}attempts"] = view.attempts
        if error is not None:
            fields[f"{q}error"] = error
            return [], fields
        fields[f"{q}ms_rerank"] = view.ms
        fields[f"{q}ms_total"] = _sum(a_total, view.ms)
        fields[f"{q}ms_total_incl_retries"] = _sum(a_total_incl, view.ms_incl_retries)
        fields[f"{q}billed"] = rerank_billed(report, self._billing_unit)
        fields[f"{q}billed_live"] = live_usage(report, billing_field(self._billing_unit))
        return ranked, fields


# --- image pipeline ------------------------------------------------------------------------------


class ImagePipeline:
    """One query-image embedding, then B's and C's searches (DESIGN.md §4.4, §4.5, §5.1).

    B and C get the same vector object from one embedding call, and their searches run in ``search_order``. With
    ``text_searcher=None`` this is an image variant's pipeline (``pipeline_id`` the variant ID): there is no C,
    ``fields`` hold every column of the variant (DESIGN.md §5.2) and this class fills the ones it can read from
    its own report: ``v_<id>_ms_embed``, ``_ms_search``, ``_k_final``, ``_n_images_kept`` and ``_error``. The other
    columns (``_ms_preprocess``, ``_ms_total``, ``_gpu_seconds``) are the open-weight connector's own: its report carries
    the CPU preprocessing time of the call and its synchronised ``gpu_seconds`` usage (DESIGN.md §4.6, §5.4), and this class
    only reads them. ``_ms_preprocess``, ``_ms_embed`` and ``_ms_total`` are empty when the local cache served the call;
    ``_gpu_seconds`` is the usage, so it stays filled (the stored batch share).
    """

    def __init__(
        self,
        *,
        pipeline_id: str,
        embedder: ImageEmbedClient,
        image_searcher: ImageProductSearcher,
        text_searcher: Searcher | None,
        seed: int,
        top_k: int,
        clock: Clock = time.perf_counter_ns,
    ) -> None:
        if (text_searcher is None) == (pipeline_id == IMAGE_PIPELINE):
            raise ValueError(
                f"pipeline {pipeline_id!r}: the main image pipeline needs a text searcher for C, a variant has none"
            )
        self._id, self._embedder = pipeline_id, embedder
        self._image_searcher, self._text_searcher = image_searcher, text_searcher
        self._seed, self._top_k, self._clock = seed, top_k, clock

    def run(self, query: ImageQuery) -> PipelineOutcome:
        main = self._text_searcher is not None
        try:
            raw_vectors = self._embedder.embed_image_queries([query.image_bytes])
            error = None
        except CallError as exc:
            raw_vectors, error = [], exc.error_code
        report = self._embedder.last_report()
        calls = [StageCall(self._id, SHARED_IMAGE_CALL_SYSTEM if main else self._id, "embed_image" if main else "local_embed", report)]
        view = view_of(report)
        vector_key = "image" if main else variant_vector_key("image", self._id)
        systems = ("B", "C") if main else (self._id,)
        rankings: dict[str, list[ScoredDoc]] = {system: [] for system in systems}
        fields = self._empty_fields(main)
        if main:
            fields.update(q_attempts=view.attempts, q_error=error)
            order = _shuffled(self._seed, PURPOSE_SEARCH_ORDER, query.query_id, ["B", "C"])
            fields["search_order"] = ">".join(order)  # recorded even when the searches never run (DESIGN.md §5.2)
        else:
            order = ["B"]
            fields[f"{variant_prefix(self._id)}error"] = error
        if error is not None:
            return PipelineOutcome(self._id, fields, rankings, {vector_key: None}, tuple(calls))

        vector = _query_vector(raw_vectors)
        ms_preprocess: float | None = None
        if main:
            fields.update(
                q_ms_embed=view.ms, q_ms_embed_incl_retries=view.ms_incl_retries,
                q_embed_tokens=_item_usage(report, report.keys[0], IMAGE_TOKEN_FIELD),
            )  # fmt: skip
        else:
            prefix = variant_prefix(self._id)
            fields[f"{prefix}ms_embed"] = view.ms
            fields[f"{prefix}gpu_seconds"] = _item_usage(report, report.keys[0], GPU_SECONDS_FIELD)
            ms_preprocess = None if view.ms is None else report.calls[0].record.ms_preprocess
            fields[f"{prefix}ms_preprocess"] = ms_preprocess
        text_searcher = self._text_searcher
        for system in order:
            if system == "B":
                result, ms = _timed_search(
                    self._clock, lambda: self._image_searcher.search_with_stats(vector, top_k=self._top_k)
                )
                rankings[systems[0]] = result.docs
                self._fill_b(fields, main, ms, result.k_final, result.n_images_kept, view, ms_preprocess)
            else:
                assert text_searcher is not None  # "C" is only in the order of the main pipeline
                docs, ms = _timed_search(self._clock, lambda: text_searcher.search(vector, top_k=self._top_k))
                rankings["C"] = docs
                fields.update(
                    c_ms_search=ms, c_ms_total=_sum(view.ms, ms), c_ms_total_incl_retries=_sum(view.ms_incl_retries, ms)
                )
        return PipelineOutcome(self._id, fields, rankings, {vector_key: vector}, tuple(calls))

    def _empty_fields(self, main: bool) -> dict[str, Any]:
        if main:
            return _empty_fields(PER_QUERY_IMAGE)
        return _empty_fields(f"{variant_prefix(self._id)}{suffix}" for suffix in OPEN_WEIGHT_SUFFIXES)

    def _fill_b(
        self,
        fields: dict[str, Any],
        main: bool,
        ms: float,
        k_final: int,
        n_images_kept: int,
        view: CallView,
        ms_preprocess: float | None,
    ) -> None:
        if main:
            fields.update(
                b_ms_search=ms, b_ms_total=_sum(view.ms, ms), b_ms_total_incl_retries=_sum(view.ms_incl_retries, ms),
                b_k_final=k_final, b_n_images_kept=n_images_kept,
            )  # fmt: skip
        else:
            prefix = variant_prefix(self._id)
            fields.update(
                {
                    f"{prefix}ms_search": ms,
                    f"{prefix}ms_total": _sum(ms_preprocess, view.ms, ms),
                    f"{prefix}k_final": k_final,
                    f"{prefix}n_images_kept": n_images_kept,
                }
            )


# --- one query -----------------------------------------------------------------------------------


class QueryPipelines:
    """Every active pipeline of a run: runs one query through them in the seeded order (DESIGN.md §5.1).

    ``pipelines`` holds exactly the main ``caption`` and ``image`` pipelines plus one per active standalone
    variant, under their pipeline IDs; ``variants`` are the active variant IDs in any order.
    """

    def __init__(self, *, seed: int, variants: Sequence[str], pipelines: Mapping[str, Pipeline]) -> None:
        expected = set(pipeline_order(seed, "", variants))  # validates the variants
        if set(pipelines) != expected:
            raise ValueError(f"pipelines must be exactly {sorted(expected)}, got {sorted(pipelines)}")
        self._seed, self._variants, self._pipelines = seed, tuple(variants), dict(pipelines)

    def run(self, query: ImageQuery) -> QueryOutcome:
        order = pipeline_order(self._seed, query.query_id, self._variants)
        record: dict[str, Any] = {"pipeline_order": ">".join(order)}
        rankings: dict[str, list[ScoredDoc]] = {}
        vectors: dict[str, np.ndarray | None] = {}
        calls: list[StageCall] = []
        for pipeline_id in order:
            outcome = self._pipelines[pipeline_id].run(query)
            for merged_keys, part_keys in (
                (record.keys(), outcome.fields.keys()),
                (rankings.keys(), outcome.rankings.keys()),
                (vectors.keys(), outcome.vectors.keys()),
            ):
                if clash := merged_keys & part_keys:
                    raise ValueError(f"pipeline {pipeline_id!r} repeats {sorted(clash)}")
            record.update(outcome.fields)
            rankings.update(outcome.rankings)
            vectors.update(outcome.vectors)
            calls.extend(outcome.calls)
        record.setdefault("search_order", "")
        record.setdefault("rerank_order", "")
        return QueryOutcome(record, rankings, vectors, tuple(calls))
