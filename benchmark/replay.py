"""``bench replay``: new rankings for an existing run from its recorded inputs (DESIGN.md §5.7, §5.9, §9.3, §9.6, §10.4).

A replay recomputes the rankings of a materialised run after a change in search or aggregation code. Nothing is
measured again: the new run directory carries the source run's timings, usage, failures and calls unchanged.

- **Inputs come from the source run** (DESIGN.md §5.9): the recorded ``a_caption``, the recorded query vectors
  (``query_vectors_{ts}.npz``) and the recorded rerank scores (``result_{ts}.csv``), never from the cache, which a
  later live run may have overwritten. The indexes are the directories the source run recorded, loaded through the
  checked loader without recomputing ``<cfg8>`` (:func:`~benchmark.index.load_recorded_index`).
- **Config** must equal the source run's snapshot in ``models``, ``defaults``, ``dataset`` and ``seed``, in the
  ``variants.<id>`` blocks of the source run's active variants (an inactive variant may differ) and in the prompt hash; a difference is a ``ConfigError`` naming the sections, raised before any work. Every other section
  (``search`` and the operational ones) may differ (DESIGN.md §5.9), so the replay prices, seeds and classifies exactly as its source.
- **Search** is recomputed for A, B, C, ``a-large`` and the open-weight variants from the recorded vectors, as in the live
  pass (:func:`~benchmark.runner.make_searchers`, :func:`~benchmark.runner.make_variant_searchers`), with ``b_k_final``,
  ``b_n_images_kept`` and the variants' ``_k_final`` and ``_n_images_kept`` recomputed. No model is loaded and the GPU is
  not used: the variants' timings and ``gpu_seconds`` are copied like every other measurement.
- **Rerank**, per query and per rerank model: when A's top documents are the same set as in the source run, A+R (and
  ``a+r-fast``) keep their recorded rankings, scores and ``r_billed`` and the cache is not read. Otherwise the
  documents still in the set keep their recorded scores and only the documents new to it are scored, from the cache
  in ``read_only`` mode (a miss aborts the replay and lists the keys) or, with ``--fill-missing-rerank``, live in
  ``read_write`` mode (whole 100-document requests under ``pointwise_cache: false``).
- **Failures** (``a_error``, ``a_refused``, ``r_error``, ``q_error`` and the variant columns) keep their original
  outcome and are never looked up in the cache.
- **Output**: a new run directory with the artifact set of ``run`` (``run_mode = replay``, ``replay_of``), written
  to a temporary directory next to it and renamed only on success, so a failed replay leaves none. Its
  ``calls_{ts}.jsonl`` is the source's calls followed by the fill-in calls (``phase = replay_fill``).

:func:`plan_replay` is free: it reads the source run, searches every query and probes the cache without writing.
:func:`execute_replay` makes the only paid calls (the fill-in), and only for a plan that asked for them.
"""

from __future__ import annotations

import csv
import math
import re
import shutil
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.budget import FillDemand
from benchmark.common.cache import (
    CacheMissError,
    CacheMode,
    CacheReport,
    DiskCache,
    ScoreCountError,
)
from benchmark.common.exit_codes import EXIT_OK
from benchmark.common.logging_setup import get_logger
from benchmark.common.models import CallError, ScoredDoc
from benchmark.common.ranking import ranking_sort_key
from benchmark.common.timestamps import timestamp_of
from benchmark.config import (
    A_LARGE,
    A_R_FAST,
    OPEN_WEIGHT_VARIANTS,
    SYSTEM_IDS,
    Config,
    ConfigError,
    differing_variant_blocks,
    owning_variants,
)
from benchmark.datasets.layout import prepared_path
from benchmark.datasets.prepared import (
    check_rerank_guard,
    read_prepare_meta,
    read_products,
)
from benchmark.index import (
    INDEX_IMAGE,
    INDEX_TEXT,
    IndexIntegrityError,
    LoadedIndex,
    load_recorded_index,
)
from benchmark.io_csv import (
    PHASE_MEASURED,
    PHASE_REPLAY_FILL,
    PHASE_SMOKE,
    PHASE_WARMUP,
    RUN_MODE_MEASURED,
    RUN_MODE_REPLAY,
    RUN_MODE_SMOKE,
    RUN_MODE_VARIABILITY,
    artifact_name,
    find_run_config,
    per_query_header,
    read_calls_jsonl,
    read_per_query_csv,
    read_results_csv,
    variant_prefix,
    write_run_config,
)
from benchmark.pipelines import (
    CAPTION_PIPELINE,
    PRO_PREFIX,
    PRO_SYSTEM,
    SEARCH_UNIT_BLOCK_DOCUMENTS,
    RerankReportingClient,
    StageCall,
    billing_field,
    live_usage,
    rerank_billed,
    variant_vector_key,
)
from benchmark.runner import (
    PROGRESS_NAME,
    ClientFactory,
    Indexes,
    ModelClients,
    ProgressLog,
    RunDirectoryExistsError,
    array_name,
    call_model_id,
    call_row,
    describe_environment,
    differing_sections,
    make_searchers,
    make_variant_searchers,
    materialize,
    progress_line,
    prompt_sha256_of,
    require_free_run_dir,
    rerank_billing_unit,
    rerank_model_id,
    run_config_json,
    stamp,
    vector_keys,
)
from benchmark.search import (
    ExactSearcher,
    ImageProductSearcher,
    apply_faiss_threads,
    assert_faiss_threads,
)

logger = get_logger(__name__)

#: The cache mode of a replay (DESIGN.md §5.9) and of its live fill-in with ``--fill-missing-rerank``.
REPLAY_CACHE_MODE = CacheMode.READ_ONLY
FILL_CACHE_MODE = CacheMode.READ_WRITE
#: A replay is one session of its own; the copied calls keep their source session (DESIGN.md §5.7).
SESSION = 0
#: The name prefix of the temporary directory a replay writes into before it renames it to ``runs/<run_id>/``.
TEMP_PREFIX = ".replay-"
#: How many missing keys an error message spells out (the exception holds them all).
MISSING_KEYS_SHOWN = 50

#: The record-field prefix of the Fast rerank stage (DESIGN.md §5.2); it exists only when the source run had ``a+r-fast``.
_FAST_PREFIX = variant_prefix(A_R_FAST)

#: The config sections a replay must share with its source (DESIGN.md §5.9); the prompt hash is the eighth check.
REFUSED_DRIFT_SECTIONS = ("dataset", "defaults", "models", "seed", "variants")
PROMPT_DRIFT_NAME = "prompt"


class ReplayInputError(RuntimeError):
    """The source run's files disagree with each other: a replay cannot trust them."""


class MissingRerankScoresError(RuntimeError):
    """A changed A top set needs rerank scores the cache does not hold, and no live fill-in was asked for.

    ``missing`` maps each cache namespace to the keys of its missing pairs (DESIGN.md §5.9).
    """

    def __init__(self, missing: Mapping[str, Sequence[str]]) -> None:
        self.missing = {namespace: tuple(keys) for namespace, keys in missing.items()}
        total = sum(len(keys) for keys in self.missing.values())
        shown = [f"{namespace}: {key}" for namespace, keys in self.missing.items() for key in keys][:MISSING_KEYS_SHOWN]
        more = f" (first {MISSING_KEYS_SHOWN} of {total})" if total > MISSING_KEYS_SHOWN else ""
        super().__init__(
            f"{total} rerank score(s) needed by the changed top documents are not in the cache and the replay is "
            f"read_only; pass --fill-missing-rerank to score them live{more}:\n  " + "\n  ".join(shown)
        )


class ReplayFillError(RuntimeError):
    """A live fill-in call failed after all retries: the replay is aborted and leaves no run directory."""


# --- the source run ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    """A materialised run read for replay: its config, per-query records, rankings, calls and query vectors."""

    run_dir: Path
    run_id: str
    timestamp: str
    stored: dict[str, Any]
    variants: tuple[str, ...]
    records: list[dict[str, Any]]
    rankings: dict[str, dict[str, list[tuple[str, float]]]]
    calls: list[dict[str, Any]]
    vectors: dict[str, np.ndarray]
    row_of: dict[str, int]

    @property
    def is_smoke(self) -> bool:
        return bool(self.stored["is_smoke"])

    @property
    def phase(self) -> str:
        """The ``phase`` of the source run's per-query lines."""
        return PHASE_SMOKE if self.is_smoke else PHASE_MEASURED


def load_source(config: Config, run_id: str) -> Source:
    """Read run ``run_id`` for replay (DESIGN.md §5.9, §9.3).

    ``ConfigError`` for a run that cannot be replayed: a variability run or a run that is not materialised.
    ``ReplayInputError`` when its files disagree. A missing file is a ``FileNotFoundError``.
    """
    run_dir = config.paths.runs_dir / run_id
    if not run_dir.is_dir():
        raise ConfigError(f"there is no run {run_id!r} in {config.paths.runs_dir}")
    stored = run_config_json(run_dir)
    run_mode = stored["run_mode"]
    if run_mode == RUN_MODE_VARIABILITY:
        raise ConfigError(f"run {run_id} is a variability run: it has no per-query pass to replay")
    if run_mode not in (RUN_MODE_MEASURED, RUN_MODE_SMOKE, RUN_MODE_REPLAY):
        raise ConfigError(f"run {run_id} is a {run_mode} run; replay takes measured, smoke and replay runs")
    if stored.get("materialized") is not True:
        raise ConfigError(f"run {run_id} is not materialised (materialized is not true): run `bench run --materialize {run_id}` first")
    variants = tuple(stored["variants"])
    _, timestamp = find_run_config(run_dir)
    records = _read_per_query(run_dir / artifact_name("per_query", timestamp), variants)
    rankings = read_results_csv(run_dir / artifact_name("result", timestamp))
    calls = read_calls_jsonl(run_dir / artifact_name("calls", timestamp))
    vectors, row_of = _read_vectors(run_dir / artifact_name("query_vectors", timestamp), variants)
    ids = [record["query_id"] for record in records]
    if len(set(ids)) != len(ids):
        raise ReplayInputError(f"{run_dir}: {artifact_name('per_query', timestamp)} repeats a query ID")
    if absent := [query_id for query_id in ids if query_id not in row_of]:
        raise ReplayInputError(f"{run_dir}: {artifact_name('query_vectors', timestamp)} has no row for {absent[0]}")
    known = set(ids)
    if stray := next((call["query_id"] for call in calls if call["phase"] != PHASE_WARMUP and call["query_id"] not in known), None):
        raise ReplayInputError(f"{run_dir}: {artifact_name('calls', timestamp)} holds calls of {stray}, which has no per-query row")
    return Source(run_dir, run_id, timestamp, stored, variants, records, rankings, calls, vectors, row_of)


#: A per-query cell written as a bare integer (token counts are ints, billed usage is fractional).
_INTEGER_CELL = re.compile(r"-?\d+")


def _read_per_query(path: Path, variants: Sequence[str]) -> list[dict[str, Any]]:
    """The rows of ``per_query_{ts}.csv``, typed as the writer wrote them.

    The reader types every usage and timing column as a float; a cell that was an integer stays one, so a replay
    copies timings and usage as the same text it read (DESIGN.md §5.9).
    """
    rows = read_per_query_csv(path, variants)
    with path.open(newline="", encoding="utf-8") as handle:
        cells = list(csv.DictReader(handle))
    for row, raw in zip(rows, cells, strict=True):
        for column, value in row.items():
            if isinstance(value, float) and _INTEGER_CELL.fullmatch(raw[column]):
                row[column] = int(raw[column])
    return rows


def _read_vectors(path: Path, variants: Sequence[str]) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """The recorded query vectors by ``progress.jsonl`` key and the row of each query (DESIGN.md §10.4)."""
    with np.load(path, allow_pickle=False) as data:
        row_of = {str(query_id): row for row, query_id in enumerate(data["query_ids"])}
        try:
            return {key: np.asarray(data[array_name(key)], dtype=np.float32) for key in vector_keys(variants)}, row_of
        except KeyError as exc:
            raise ReplayInputError(f"{path} has no array {exc}") from exc


def _check_config(config: Config, source: Source) -> None:
    """Refuse a config that differs from the source run's in anything that decided what ran (DESIGN.md §5.9).

    A replay recomputes rankings from recorded inputs, so its ``run_config_{ts}.json`` must price, seed and classify
    exactly as its source: the ``models``, ``defaults``, ``dataset`` and ``seed`` sections, the ``variants.<id>`` blocks of
    the source run's active variants and the prompt hash must be equal. Every other section, and the block of a variant
    the source run did not use, may differ (such a block is read by nothing: ``analyze``, the cost and the manifest read
    only the active variants', so a replay of a replay behaves the same). A ``ConfigError`` names every refused section.
    """
    stored = source.stored
    refused = [
        section
        for section in differing_sections(config, stored["config"])
        if section in REFUSED_DRIFT_SECTIONS and section != "variants"
    ]
    refused += differing_variant_blocks(config, stored["config"], source.variants)
    if prompt_sha256_of(config) != stored["prompt"]["sha256"]:
        refused.append(PROMPT_DRIFT_NAME)
    if refused:
        raise ConfigError(
            f"the config differs from the one run {source.run_id} used in: {', '.join(refused)}; "
            f"{', '.join(REFUSED_DRIFT_SECTIONS)} (of it only the blocks of the source run's active variants) and the "
            "prompt must stay the same as in the source run"
        )


def _variant_of(source: Source, index: LoadedIndex) -> str:
    """The open-weight variant a recorded image index belongs to, by its model; ``IndexIntegrityError`` unless it is one."""
    stored = source.stored
    owners = owning_variants(stored["config"]["variants"], source.variants, index.meta["model_id"])
    if len(owners) != 1:
        raise IndexIntegrityError(
            f"run {source.run_id} recorded an image index of model {index.meta['model_id']} that belongs to {len(owners)} of its variants"
        )
    variant = owners[0]
    for key, wanted in (
        ("model_revision", stored["resolved_models"][variant]["revision"]),
        ("device", stored["resolved_models"][variant]["device"]),
        ("dimension", stored["resolved_models"][variant]["dimension"]),
        ("gallery", stored["gallery"]),
    ):
        if index.meta[key] != wanted:
            raise IndexIntegrityError(f"the {variant} index: {key} is {index.meta[key]!r}, run {source.run_id} used {wanted!r}")
    return variant


def _load_recorded_indexes(source: Source) -> Indexes:
    """Every index of the source run, from the directories it recorded, through the checked loader (DESIGN.md §4.8).

    The text and image index of the main systems, and the image index of each open-weight variant the run had. Nothing
    is resolved from the config: a replay never loads a model, so it never recomputes ``<cfg8>``.
    """
    stored = source.stored
    loaded = {}
    variant_indexes: dict[str, LoadedIndex] = {}
    embed_model = stored["config"]["models"]["embed"]["model_id"]
    for record in stored["indexes"]:
        index = load_recorded_index(Path(record["directory"]), record["index_meta_sha256"])
        kind = index.meta["index"]
        if kind == INDEX_IMAGE and index.meta["model_id"] != embed_model:  # an open-weight variant's index
            variant = _variant_of(source, index)
            if variant in variant_indexes:
                raise IndexIntegrityError(f"run {source.run_id} recorded two indexes for {variant}")
            variant_indexes[variant] = index
            continue
        if kind in loaded:
            raise IndexIntegrityError(f"run {source.run_id} recorded two {kind} indexes")
        for key, wanted in (
            ("gallery", stored["gallery"]),
            ("dimension", stored["embedding_dimension"]),
            ("model_id", stored["config"]["models"]["embed"]["model_id"]),
        ):
            if index.meta[key] != wanted:
                raise IndexIntegrityError(
                    f"{record['directory']}: {key} is {index.meta[key]!r}, run {source.run_id} used {wanted!r}"
                )
        loaded[kind] = index
    for kind in (INDEX_TEXT, INDEX_IMAGE):
        if kind not in loaded:
            raise IndexIntegrityError(f"run {source.run_id} recorded no {kind} index")
    for variant in source.variants:
        if variant in OPEN_WEIGHT_VARIANTS and variant not in variant_indexes:
            raise IndexIntegrityError(f"run {source.run_id} recorded no index for the variant {variant}")
    return Indexes(loaded[INDEX_TEXT], loaded[INDEX_IMAGE], [dict(record) for record in stored["indexes"]], variant_indexes)


# --- one query -----------------------------------------------------------------------------------


class _DocTexts:
    """The capped ``doc_text`` of each product (DESIGN.md §3.2), read from ``products.jsonl`` on first use."""

    def __init__(self, prepared: Path) -> None:
        self._prepared = prepared
        self._texts: dict[str, str] | None = None

    def __getitem__(self, product_id: str) -> str:
        if self._texts is None:
            self._texts = {product.product_id: product.doc_text for product in read_products(self._prepared)}
        try:
            return self._texts[product_id]
        except KeyError:
            raise ReplayInputError(f"product {product_id} has no document text in products.jsonl") from None


@dataclass
class _RerankJob:
    """The rerank scores one query needs from the cache or the API for one rerank model.

    ``kept`` are the documents of the new top set that keep their recorded score; ``send_ids`` are the ones to score
    now (all documents under the whole-request fallback). The outcome (``scores``, ``report``) is set once the scores
    are in hand; ``missing`` holds the missing cache keys of a ``read_only`` probe that missed.
    """

    system: str
    prefix: str
    query_id: str
    caption: str
    doc_ids: list[str]
    kept: dict[str, float]
    send_ids: list[str]
    source_share: float | None
    whole_request: bool
    namespace: str | None = None
    missing: tuple[str, ...] = ()
    scores: list[float] | None = None
    report: CacheReport | None = None

    def __post_init__(self) -> None:
        if not self.send_ids:  # every document keeps its recorded score: nothing to look up
            self.scores = []


@dataclass
class _Query:
    """One query of the replay: its recomputed record, rankings and vectors, and the rerank jobs still to resolve."""

    record: dict[str, Any]
    rankings: dict[str, list[ScoredDoc]]
    vectors: dict[str, np.ndarray | None]
    jobs: list[_RerankJob] = field(default_factory=list)


def _recorded(source: Source, system: str, query_id: str) -> list[tuple[str, float]]:
    return source.rankings.get(system, {}).get(query_id, [])


def _vector(source: Source, key: str, query_id: str) -> np.ndarray | None:
    """The recorded vector ``key`` of a query, ``None`` for the all-NaN row of a stage that produced none."""
    row = source.vectors[key][source.row_of[query_id]]
    nan = np.isnan(row)
    if nan.all():
        return None
    if nan.any():
        raise ReplayInputError(f"query {query_id}: the recorded {key} vector holds NaN next to values")
    return row


def _source_shares(source: Source) -> dict[tuple[str, str], float | None]:
    """Per (query, rerank system): the source call's ``r_billed ÷ n_items_total``, the share of one document slot
    (DESIGN.md §5.9). Only the calls of the run that made them count, not an earlier replay's fill-in."""
    n_total = {
        (call["query_id"], call["system"]): call["n_items_total"]
        for call in source.calls
        if call["call"] == "rerank" and call["phase"] in (PHASE_MEASURED, PHASE_SMOKE)
    }
    shares: dict[tuple[str, str], float | None] = {}
    for record in source.records:
        for system, prefix in _stages(source.variants):
            billed, total = record[f"{prefix}billed"], n_total.get((record["query_id"], system))
            shares[(record["query_id"], system)] = None if billed is None or not total else billed / total
    return shares


def _stages(variants: Sequence[str]) -> tuple[tuple[str, str], ...]:
    """The rerank stages (ranking ID, field prefix) the source run had: Pro always, Fast when active."""
    return ((PRO_SYSTEM, PRO_PREFIX), (A_R_FAST, _FAST_PREFIX)) if A_R_FAST in variants else ((PRO_SYSTEM, PRO_PREFIX),)


def _replay_query(
    config: Config,
    source: Source,
    record: Mapping[str, Any],
    searchers: tuple[ExactSearcher, ImageProductSearcher],
    variant_searchers: Mapping[str, ImageProductSearcher],
    shares: Mapping[tuple[str, str], float | None],
    doc_texts: _DocTexts,
) -> _Query:
    """Search one query again from its recorded vectors and decide what its rerank stages need (DESIGN.md §5.9)."""
    text_searcher, image_searcher = searchers
    query_id, top_k = record["query_id"], config.search.top_k
    row = dict(record)
    vectors = {key: _vector(source, key, query_id) for key in vector_keys(source.variants)}
    rankings: dict[str, list[ScoredDoc]] = {system: [] for system in SYSTEM_IDS}
    for system, _ in _stages(source.variants):
        rankings[system] = []
    query = _Query(row, rankings, vectors)

    if row["a_error"] is None and row["a_refused"] is not True:
        caption_vector = vectors["caption"]
        if caption_vector is None or not isinstance(row["a_caption"], str):
            raise ReplayInputError(f"query {query_id}: no recorded caption or caption vector, though the caption pipeline did not fail")
        rankings["A"] = text_searcher.search(caption_vector, top_k=top_k)
        for system, prefix in _stages(source.variants):
            if row[f"{prefix}error"] is not None:
                continue  # a failed rerank keeps its outcome and is never looked up (DESIGN.md §5.9)
            _replay_rerank(config, source, query, system, prefix, shares[(query_id, system)])

    if A_LARGE in source.variants:
        rankings[A_LARGE] = []
        large_vector = vectors[f"caption__{A_LARGE}"]
        if row["v_a_large_error"] is None and row["v_a_large_refused"] is not True:
            if large_vector is None:
                raise ReplayInputError(f"query {query_id}: no recorded {A_LARGE} vector, though that pipeline did not fail")
            rankings[A_LARGE] = text_searcher.search(large_vector, top_k=top_k)

    if row["q_error"] is None:
        image_vector = vectors["image"]
        if image_vector is None:
            raise ReplayInputError(f"query {query_id}: no recorded image vector, though the image pipeline did not fail")
        found = image_searcher.search_with_stats(image_vector, top_k=top_k)
        rankings["B"], row["b_k_final"], row["b_n_images_kept"] = found.docs, found.k_final, found.n_images_kept
        rankings["C"] = text_searcher.search(image_vector, top_k=top_k)

    for variant in source.variants:
        if variant not in OPEN_WEIGHT_VARIANTS:
            continue
        prefix = variant_prefix(variant)
        rankings[variant] = []
        if row[f"{prefix}error"] is None:
            variant_vector = vectors[variant_vector_key("image", variant)]
            if variant_vector is None:
                raise ReplayInputError(f"query {query_id}: no recorded {variant} vector, though that pipeline did not fail")
            found = variant_searchers[variant].search_with_stats(variant_vector, top_k=top_k)
            rankings[variant] = found.docs
            row[f"{prefix}k_final"], row[f"{prefix}n_images_kept"] = found.k_final, found.n_images_kept
    return query


def _replay_rerank(
    config: Config,
    source: Source,
    query: _Query,
    system: str,
    prefix: str,
    source_share: float | None,
) -> None:
    """Keep the recorded rerank of ``system`` when A's top set is unchanged, else queue a job for the new documents."""
    query_id = query.record["query_id"]
    new_ids = [doc.doc_id for doc in query.rankings["A"]]
    recorded = _recorded(source, system, query_id)
    if set(new_ids) == {doc_id for doc_id, _ in _recorded(source, "A", query_id)}:
        query.rankings[system] = [ScoredDoc(doc_id, score) for doc_id, score in recorded]
        query.record[f"{prefix}billed_live"] = 0.0
        return
    pointwise = config.models.rerank.pointwise_cache
    kept = {doc_id: score for doc_id, score in recorded if doc_id in set(new_ids)} if pointwise else {}
    query.jobs.append(
        _RerankJob(
            system=system, prefix=prefix, query_id=query_id, caption=query.record["a_caption"], doc_ids=new_ids, kept=kept,
            send_ids=[doc_id for doc_id in new_ids if doc_id not in kept], source_share=source_share,
            whole_request=not pointwise,
        )
    )  # fmt: skip


# --- rerank scores: the cache probe and the live fill-in -----------------------------------------


def _client_for(clients: ModelClients, system: str) -> RerankReportingClient:
    if system == PRO_SYSTEM:
        return clients.rerank_pro
    if system == A_R_FAST:
        if clients.rerank_fast is None:
            raise ValueError("the client factory made no Fast reranker for a+r-fast")
        return clients.rerank_fast
    raise ValueError(f"no rerank client for system {system!r}")


def _score(client: RerankReportingClient, job: _RerankJob, doc_texts: _DocTexts) -> None:
    """Score ``job``'s documents through the cache-decorated ``client`` and record the scores and the report.

    A ``read_only`` miss is recorded in ``job.missing`` and leaves the report of the lookup. Any other failure
    propagates.
    """
    texts = [doc_texts[doc_id] for doc_id in job.send_ids]
    try:
        job.scores = client.rerank_scores(job.caption, texts)
    except CacheMissError as miss:
        job.scores, job.namespace, job.missing = None, miss.namespace, miss.keys
    job.report = client.last_report()


def _probe(jobs: Sequence[_RerankJob], clients: ModelClients, doc_texts: _DocTexts) -> None:
    for job in jobs:
        _score(_client_for(clients, job.system), job, doc_texts)


def _jobs_missing(jobs: Sequence[_RerankJob]) -> dict[str, tuple[str, ...]]:
    missing: dict[str, list[str]] = defaultdict(list)
    for job in jobs:
        if job.missing and job.namespace is not None:
            missing[job.namespace].extend(key for key in job.missing if key not in missing[job.namespace])
    return {namespace: tuple(keys) for namespace, keys in missing.items()}


# --- planning ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplayPlan:
    """A checked replay that has not written anything: every query searched again, every rerank lookup done.

    ``missing`` maps each cache namespace to the keys of the rerank pairs a changed top set needs and the cache lacks;
    ``demands`` is what a live fill-in would score, for the cost estimate (DESIGN.md §9.6).
    """

    config: Config
    source: Source
    fill_missing_rerank: bool
    indexes: Indexes
    queries: tuple[_Query, ...]
    doc_texts: _DocTexts
    missing: Mapping[str, tuple[str, ...]]
    demands: tuple[FillDemand, ...]

    @property
    def n_missing_pairs(self) -> int:
        return sum(len(keys) for keys in self.missing.values())

    @property
    def jobs(self) -> list[_RerankJob]:
        """The rerank jobs that look scores up (a job with nothing to score keeps every recorded score)."""
        return [job for query in self.queries for job in query.jobs if job.send_ids]


def plan_replay(config: Config, run_id: str, *, fill_missing_rerank: bool, make_clients: ClientFactory) -> ReplayPlan:
    """Read run ``run_id``, search every query again and look up the rerank scores a changed top set needs.

    Free and write-free: the cache is opened only when some query needs scores (a replay that changes only B or C
    never touches it) and only in ``read_only`` mode. The rerank guard is checked here when a fill-in was asked for,
    so no paid call can follow a failed check. ``ConfigError``, ``IndexIntegrityError`` or ``ReplayInputError``
    when the source run, its indexes or its files are not usable.
    """
    source = load_source(config, run_id)
    _check_config(config, source)
    indexes = _load_recorded_indexes(source)
    searchers = make_searchers(config, indexes)
    variant_searchers = make_variant_searchers(config, indexes)
    apply_faiss_threads(config.search.faiss_threads)
    assert_faiss_threads(config.search.faiss_threads)
    prepared = prepared_path(config.paths.data_dir)
    doc_texts = _DocTexts(prepared)
    shares = _source_shares(source)
    queries = tuple(_replay_query(config, source, record, searchers, variant_searchers, shares, doc_texts) for record in source.records)
    jobs = [job for query in queries for job in query.jobs if job.send_ids]
    logger.info(
        "replay of %s: %d queries searched again, %d rerank request(s) need scores for a changed top set",
        run_id, len(queries), len(jobs),
    )  # fmt: skip
    if jobs:
        if fill_missing_rerank:
            check_rerank_guard(read_prepare_meta(prepared), config)
        cache = DiskCache(config.paths.cache_file)
        try:
            _probe(jobs, make_clients(cache, REPLAY_CACHE_MODE), doc_texts)
        finally:
            cache.close()
    demands = _demands(config, source, shares, jobs)
    return ReplayPlan(config, source, fill_missing_rerank, indexes, queries, doc_texts, _jobs_missing(jobs), demands)


def _demands(
    config: Config, source: Source, shares: Mapping[tuple[str, str], float | None], jobs: Sequence[_RerankJob]
) -> tuple[FillDemand, ...]:
    """What a live fill-in would score, per rerank model: the documents of each request with a missing pair."""
    demands = []
    for system, _ in _stages(source.variants):
        claimed: set[str] = set()  # the first query to need a pair scores it; later queries then find it in the cache
        sizes = []
        for job in jobs:
            fresh = [key for key in job.missing if key not in claimed] if job.system == system else []
            claimed.update(fresh)
            if fresh:
                sizes.append(len(job.send_ids) if job.whole_request else len(fresh))
        if not sizes:
            continue
        known = [share for (_, name), share in shares.items() if name == system and share is not None]
        demands.append(FillDemand(system, rerank_model_id(config, system), tuple(sizes), sum(known) / len(known) if known else None))
    return tuple(demands)


# --- the replay ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplayResult:
    """What a finished replay reports to the command: the new run, and how much was filled in live."""

    run_dir: Path
    run_id: str
    source_run_id: str
    n_queries: int
    n_fill_requests: int

    @property
    def exit_code(self) -> int:
        return EXIT_OK


def _fill(plan: ReplayPlan, make_clients: ClientFactory) -> None:
    """Score the jobs with missing pairs live, in ``read_write`` mode, with the recorded caption (DESIGN.md §5.9).

    Every request is one call of the rerank client: it serves the cached pairs and sends only the missing ones. A call
    that fails after all retries aborts the replay (``ReplayFillError``); the pairs scored before stay in the cache.
    """
    todo = [job for job in plan.jobs if job.missing]
    if not todo:
        return
    cache = DiskCache(plan.config.paths.cache_file)
    try:
        clients = make_clients(cache, FILL_CACHE_MODE)
        for number, job in enumerate(todo, start=1):
            try:
                _score(_client_for(clients, job.system), job, plan.doc_texts)
            except (CallError, ScoreCountError) as exc:
                raise ReplayFillError(
                    f"the fill-in rerank call of query {job.query_id} ({job.system}) failed after all retries "
                    f"({exc.error_code if isinstance(exc, CallError) else exc}); no run was written. The pairs scored so far are cached: run the replay again"
                ) from exc
            if job.scores is None:  # a read_write call never misses
                raise ReplayFillError(f"query {job.query_id} ({job.system}): the fill-in call returned no scores")
            logger.info("fill-in %d of %d requests done", number, len(todo))
    finally:
        cache.close()


def _resolve(plan: ReplayPlan, query: _Query, unit: str) -> list[dict[str, Any]]:
    """Turn the scored jobs of ``query`` into its rerank rankings and billing fields; return its fill-in call rows."""
    rows: list[dict[str, Any]] = []
    for job in query.jobs:
        if job.scores is None:
            raise ValueError(f"query {job.query_id} ({job.system}): the rerank job has no scores")
        scored = [ScoredDoc(doc_id, score) for doc_id, score in job.kept.items()]
        scored += [ScoredDoc(doc_id, float(score)) for doc_id, score in zip(job.send_ids, job.scores, strict=True)]
        query.rankings[job.system] = sorted(scored, key=ranking_sort_key)
        query.record[f"{job.prefix}billed"] = _billed(job, unit)
        query.record[f"{job.prefix}billed_live"] = 0.0 if job.report is None else live_usage(job.report, billing_field(unit))
        if job.report is not None and job.report.calls:  # a live request was made: a fill-in call (a cache hit is no call)
            stage_call = StageCall(CAPTION_PIPELINE, job.system, "rerank", job.report)
            rows.append(
                call_row(
                    stage_call, query_id=job.query_id, session=SESSION, phase=PHASE_REPLAY_FILL,
                    model_id=call_model_id(plan.config, stage_call), billing_unit=unit, reads_cache=True,
                )
            )  # fmt: skip
    return rows


def _billed(job: _RerankJob, unit: str) -> float | None:
    """``r_billed`` of a rerank rebuilt for a changed top set: as a full live call would bill it (DESIGN.md §5.2, §5.9).

    Token billing: each kept slot at the source call's share (``r_billed ÷ n_items_total``) plus the new slots at
    their stored or live share; search-unit billing: the billing rule over all documents. Without kept documents
    (every document scored now, or the whole-request fallback) it is the rule of a call over all of them.
    """
    n_total = len(job.doc_ids)
    new = 0.0 if job.report is None else rerank_billed(job.report, unit)  # no report: every slot is a kept one
    if not job.kept:
        return new
    match unit:
        case "search_units":
            return float(math.ceil(n_total / SEARCH_UNIT_BLOCK_DOCUMENTS))
        case "tokens":
            return None if job.source_share is None or new is None else len(job.kept) * job.source_share + new
        case _:
            raise ValueError(f"unknown billing unit {unit!r}")


def execute_replay(
    plan: ReplayPlan,
    *,
    make_clients: ClientFactory,
    now: Callable[[], datetime],
    environment: Callable[[], Mapping[str, Any]] = describe_environment,
) -> ReplayResult:
    """Write the replay: fill in the missing rerank scores if the plan asked for it, then the new run directory.

    ``MissingRerankScoresError`` (nothing written, nothing paid) when pairs are missing and the plan did not ask for the
    fill-in. The live fill-in is the only paid step; it comes before any file is written. The new run is written
    into a temporary directory and renamed to ``runs/<run_id>/`` on success only (DESIGN.md §5.9).
    """
    config, source = plan.config, plan.source
    if plan.missing and not plan.fill_missing_rerank:
        raise MissingRerankScoresError(plan.missing)
    started = now()
    run_id = timestamp_of(started)
    target = config.paths.runs_dir / run_id
    temporary = config.paths.runs_dir / f"{TEMP_PREFIX}{run_id}"
    require_free_run_dir(config, started)
    if temporary.exists():
        raise RunDirectoryExistsError(f"{temporary} already exists: another replay started in the same second is still writing")
    _fill(plan, make_clients)
    unit = rerank_billing_unit(config)
    fill_rows = {id(query): _resolve(plan, query, unit) for query in plan.queries}
    try:
        temporary.mkdir(parents=True)
    except FileExistsError:  # another replay won the race while the fill-in ran
        raise RunDirectoryExistsError(f"{temporary} already exists: another replay started in the same second is still writing") from None
    try:
        write_run_config(config, run_id, temporary, extra=_run_config_extra(plan, run_id, environment))
        completed_at = stamp(now())
        header = set(per_query_header(source.variants))
        # The lines hold only the replay's own calls: materialisation copies the source's calls file byte for byte ahead
        # of them (DESIGN.md §5.9), so the copied calls never pass through ``progress.jsonl``.
        with ProgressLog(temporary / PROGRESS_NAME) as log:
            for query in plan.queries:
                log.append(_measured_line(query, source, completed_at, fill_rows[id(query)], header))
        done = materialize(temporary)
        temporary.rename(target)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    n_fill = sum(len(rows) for rows in fill_rows.values())
    logger.info(
        "replay %s of run %s: %d queries, %d live fill-in request(s); run directory %s",
        run_id, source.run_id, done.n_queries, n_fill, target,
    )  # fmt: skip
    return ReplayResult(target, run_id, source.run_id, done.n_queries, n_fill)


def _measured_line(
    query: _Query, source: Source, completed_at: str, fill: list[dict[str, Any]], header: set[str]
) -> dict[str, Any]:
    """The ``progress.jsonl`` line of one replayed query: its record, rankings, vectors and fill-in calls."""
    if set(query.record) != header:
        raise ValueError("the replayed per-query record differs from the schema")
    return progress_line(
        query.record["query_id"], phase=source.phase, session=SESSION, completed_at=completed_at,
        calls=fill, record=query.record, rankings=query.rankings, vectors=query.vectors,
    )  # fmt: skip


def _run_config_extra(plan: ReplayPlan, run_id: str, environment: Callable[[], Mapping[str, Any]]) -> dict[str, Any]:
    """The start-of-run items of the replay's ``run_config_{ts}.json``: the source run's, with the replay's own mode."""
    config, source = plan.config, plan.source
    stored = source.stored
    return {
        "run_id": run_id,
        "run_mode": RUN_MODE_REPLAY,
        "is_smoke": source.is_smoke,
        "materialized": False,
        "query_set": stored["query_set"],
        "gallery": stored["gallery"],
        "variants": list(source.variants),
        "resolved_models": stored["resolved_models"],
        "prompt": stored["prompt"],
        "embedding_dimension": stored["embedding_dimension"],
        "rerank_billing_unit": stored["rerank_billing_unit"],
        "indexes": plan.indexes.records,
        "dataset_checksums": stored["dataset_checksums"],
        "query_set_sha256": stored["query_set_sha256"],
        "faiss_threads": config.search.faiss_threads,
        "cache": {
            "file": str(config.paths.cache_file),
            "mode": (FILL_CACHE_MODE if plan.fill_missing_rerank else REPLAY_CACHE_MODE).value,
        },
        "replay_of": source.run_id,
        "variability_of": None,
        "estimate_eligible": None,
        **environment(),
    }

