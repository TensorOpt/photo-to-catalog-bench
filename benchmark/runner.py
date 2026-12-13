"""The measured live pass of ``bench run`` and its materialisation (DESIGN.md §5.1, §5.3, §5.6, §5.7, §10.4).

One sequential pass over the query set produces every measurement. :func:`run_measured` checks everything it can
before the first paid call, creates ``runs/<run_id>/``, writes ``run_config_{ts}.json``, warms up every active
pipeline, runs the measured queries through :class:`~benchmark.pipelines.QueryPipelines` and appends one line per
finished query to ``progress.jsonl`` (flushed and fsynced), then calls :func:`materialize`. Until then no CSV
exists, so a crash never leaves a half-written one.

- The cache runs in ``write_only`` for the whole pass, warm-up included (DESIGN.md §5.9): the mode is the constant
  :data:`MEASURED_CACHE_MODE`, handed to the client factory by the runner; no parameter changes it.
- The runner owns the ground-truth columns of the per-query record (``query_id``, ``group_id``, ``product_id``,
  ``view_id``, ``frame_index``, ``query_bytes``, ``query_width``, ``query_height``) and ``session``; pipelines
  receive an :class:`~benchmark.common.models.ImageQuery` and nothing else (DESIGN.md §4.7).
- Timing lives in the connectors (``CallRecord.ms``); the runner times nothing.
- :func:`materialize` rebuilds every artifact from ``progress.jsonl`` and the run config, so it also serves a
  run that was killed mid-pass.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlsplit

import faiss
import numpy as np

from benchmark.common.cache import (
    CacheMode,
    CachingCaptioner,
    CachingEmbedder,
    CachingImageEmbedder,
    CachingRerankClient,
    DiskCache,
    decode_vector,
    encode_vector,
)
from benchmark.common.determinism import canonical_json, derive_rng
from benchmark.common.logging_setup import get_logger
from benchmark.common.models import ImageQuery, RankedResult, ScoredDoc
from benchmark.config import (
    QUERY_SETS,
    SYSTEM_IDS,
    VARIANT_IDS,
    Config,
    ConfigError,
    VlmConfig,
    output_dimension_of,
    require_output_dimension,
    require_vlm_pinned,
)
from benchmark.datasets.layout import prepared_path
from benchmark.datasets.prepared import (
    PreparedDataError,
    QueryRow,
    check_rerank_guard,
    load_query_image,
    read_prepare_meta,
    read_products,
    read_queries,
)
from benchmark.index import (
    INDEX_IMAGE,
    INDEX_TEXT,
    LoadedIndex,
    expected_settings,
    file_sha256,
    index_directory,
    load_index,
)
from benchmark.io_csv import (
    INDEX_META_NAME,
    PHASE_MEASURED,
    PHASE_WARMUP,
    ROLE_MEASURED,
    ROLE_WARMUP,
    per_query_header,
    queries_name,
    update_run_config,
    write_calls_jsonl,
    write_per_query_csv,
    write_query_vectors_npz,
    write_results_csv,
    write_run_config,
)
from benchmark.pipelines import (
    A_R_FAST,
    CAPTION_PIPELINE,
    IMAGE_PIPELINE,
    STANDALONE_VARIANTS,
    CaptionClient,
    CaptionPipeline,
    ImageEmbedClient,
    ImagePipeline,
    Pipeline,
    QueryPipelines,
    RerankReportingClient,
    StageCall,
    TextEmbedClient,
    fast_stage,
    pro_stage,
    variant_vector_key,
)
from benchmark.providers.inference import (
    CohereEmbedder,
    CohereReranker,
    HttpClient,
    is_proxy_cache_hit,
    make_captioner,
)
from benchmark.search import (
    ExactSearcher,
    ImageProductSearcher,
    apply_faiss_threads,
    assert_faiss_threads,
)

logger = get_logger(__name__)

#: The one cache mode of the measured pass and its warm-up (DESIGN.md §5.9).
MEASURED_CACHE_MODE = CacheMode.WRITE_ONLY
PROGRESS_NAME = "progress.jsonl"
RUN_MODE_MEASURED = "measured"
#: The first session of a run; a resume increments it (DESIGN.md §5.7).
FIRST_SESSION = 0
#: ``derive_rng`` purpose of the order of the measured queries (DESIGN.md §5.3).
PURPOSE_QUERY_ORDER = "query_order"

_A_LARGE = "a-large"
_OPEN_WEIGHT_VARIANTS = tuple(variant for variant in STANDALONE_VARIANTS if variant != _A_LARGE)
_REPO_ROOT = Path(__file__).resolve().parents[1]
_RUN_ID_FORMAT = "%Y%m%dT%H%M%SZ"
_STAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
_LOG_EVERY = 25


class ProxyCacheHitError(RuntimeError):
    """The model proxy answered a measured or warm-up request from its cache (DESIGN.md §5.3)."""


class ProgressLogError(RuntimeError):
    """``progress.jsonl`` holds an unparseable line before its last one: the log is damaged (DESIGN.md §5.7)."""


# --- the clients ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelClients:
    """The cache-decorated clients of a run; each reports on its last call (``last_report``)."""

    captioner: CaptionClient
    text_embedder: TextEmbedClient
    image_embedder: ImageEmbedClient
    rerank_pro: RerankReportingClient
    rerank_fast: RerankReportingClient | None = None
    captioner_large: CaptionClient | None = None


#: Builds the clients over ``cache`` in ``mode``. The runner calls it with :data:`MEASURED_CACHE_MODE`.
ClientFactory = Callable[[DiskCache, CacheMode], ModelClients]


def make_client_factory(config: Config, http: HttpClient) -> ClientFactory:
    """The real connectors of ``config`` behind the caching decorators (DESIGN.md §9.2, §10.3).

    Every connector shares ``http``, so each API host keeps one connection for the whole run (DESIGN.md §5.3). The
    Fast reranker is the rerank config with the model ID of ``variants.a+r-fast``; ``captioner_large`` exists once
    ``variants.a-large`` is configured. Building them makes no request and reads no API key.
    """
    via_proxy = config.proxy.layer is not None

    def build(cache: DiskCache, mode: CacheMode) -> ModelClients:
        embedder = CohereEmbedder(config.models.embed, http, timeout_s=config.http.timeout_s.embed, via_proxy=via_proxy)

        def reranker(rerank_model_id: str) -> CachingRerankClient:
            connector = CohereReranker(
                replace(config.models.rerank, model_id=rerank_model_id),
                http,
                timeout_s=config.http.timeout_s.rerank,
                via_proxy=via_proxy,
            )
            return CachingRerankClient(
                connector,
                cache,
                mode=mode,
                scope=connector.cache_scope(config.proxy),
                pointwise=config.models.rerank.pointwise_cache,
                read_call=connector.read_call,
            )

        def captioner(vlm: VlmConfig) -> CachingCaptioner:
            connector = make_captioner(vlm, http, timeout_s=config.http.timeout_s.vlm, via_proxy=via_proxy)
            return CachingCaptioner(
                connector, cache, mode=mode, scope=connector.cache_scope(config.proxy), read_call=connector.read_call
            )

        large = config.variants.a_large.vlm
        return ModelClients(
            captioner=captioner(config.models.vlm),
            text_embedder=CachingEmbedder(
                embedder, cache, mode=mode, scope=embedder.cache_scope("embed_text", config.proxy), read_call=embedder.read_call
            ),
            image_embedder=CachingImageEmbedder(
                embedder, cache, mode=mode, scope=embedder.cache_scope("embed_image", config.proxy), read_call=embedder.read_call
            ),
            rerank_pro=reranker(config.models.rerank.model_id),
            rerank_fast=reranker(config.variants.a_r_fast.rerank_model_id),
            captioner_large=None if large is None else captioner(large),
        )  # fmt: skip

    return build


# --- the result ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class RunResult:
    """What a finished pass reports to the command: the run directory and the failure limit of DESIGN.md §5.6.

    ``failure_rates`` are the shares of measured queries that failed or were refused, per main system;
    ``exceeded`` lists the main systems above ``run.max_failure_rate``.
    """

    run_dir: Path
    run_id: str
    n_queries: int
    failure_rates: Mapping[str, float]
    exceeded: tuple[str, ...]

    @property
    def exit_code(self) -> int:
        """1 when a main system is above ``max_failure_rate``, else 0."""
        return 1 if self.exceeded else 0


def describe_environment() -> dict[str, Any]:
    """``git_commit``, ``host``, ``gpu`` and ``library_versions`` of the run config (DESIGN.md §5.7).

    ``gpu`` is ``None`` while no open-weight variant runs. A checkout without git cannot say which code ran, so it is
    a ``RuntimeError``, not a null commit.
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("cannot read the git commit of the run: it needs a git checkout and the git command") from exc
    return {
        "git_commit": commit,
        "host": {"platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count()},
        "gpu": None,
        "library_versions": {"python": platform.python_version(), "numpy": np.__version__, "faiss": faiss.__version__},
    }


# --- call rows (DESIGN.md §10.4) -----------------------------------------------------------------


def call_row(stage_call: StageCall, *, query_id: str, session: int, phase: str, model_id: str) -> dict[str, Any]:
    """One ``calls_{ts}.jsonl`` object of a stage call (DESIGN.md §10.4).

    The measured pass never reads the cache, so a call served from it is a ``ValueError``. The request's figures come
    from the failed request's record when the call failed (an ``empty_output`` failure keeps its completed request's
    timing and usage), else from the one request the call made. Refused and failed calls store no cache key.
    """
    report = stage_call.report
    if report.n_items_cached:
        raise ValueError(
            f"the measured pass never reads the cache, but {report.namespace} served {report.n_items_cached} item(s) from it"
        )
    failure = report.failure
    if failure is not None:
        record, error_code = failure.record, failure.error_code
    else:
        if len(report.calls) != 1:
            raise ValueError(f"a call makes one request, the report of {report.namespace} holds {len(report.calls)}")
        record, error_code = report.calls[0].record, report.calls[0].record.error_code
    caption = stage_call.caption
    refused = caption is not None and caption.refused
    is_vlm = stage_call.call == "vlm"
    return {
        "query_id": query_id,
        "session": session,
        "phase": phase,
        "pipeline": stage_call.pipeline,
        "system": stage_call.system,
        "call": stage_call.call,
        "model_id": model_id,
        "model_id_returned": report.calls[0].model_id_returned if report.calls else None,
        "attempts": None if record is None else record.attempts,
        "connection_reused": None if record is None else record.connection_reused,
        "stale_reconnects": None if record is None else record.stale_reconnects,
        "n_items_total": report.n_items_total,
        "n_items_cached": report.n_items_cached,
        "n_items_sent": report.n_items_sent,
        "failed_attempts": [] if record is None else [asdict(attempt) for attempt in record.failed_attempts],
        "error_code": error_code,
        "refused": refused if is_vlm else None,
        "refusal_reason": (caption.refusal_source or caption.stop_reason) if is_vlm and refused and caption else None,
        "caption_truncated": (caption is not None and caption.truncated) if is_vlm else None,
        "ms": None if record is None else record.ms,
        "ms_incl_retries": None if record is None else record.ms_incl_retries,
        "usage": None if record is None or record.usage is None else dict(record.usage),
        "cache_keys": [] if failure is not None or refused else list(report.keys),
        "cache_namespace": report.namespace,
        "cache_status": None if record is None else record.cache_status,
        "local_cache_hit": False,
    }  # fmt: skip


def _model_id(config: Config, stage_call: StageCall) -> str:
    """The requested model of a stage call, for ``calls_{ts}.jsonl``."""
    match stage_call.call:
        case "vlm":
            if stage_call.system == _A_LARGE:
                large = config.variants.a_large.vlm
                if large is None:
                    raise ConfigError("variants.a-large.model_id is null but an a-large call was made")
                return large.model_id
            return config.models.vlm.model_id
        case "embed_text" | "embed_image":
            return config.models.embed.model_id
        case "rerank":
            return config.variants.a_r_fast.rerank_model_id if stage_call.system == A_R_FAST else config.models.rerank.model_id
        case _:
            raise ValueError(f"no model ID for call type {stage_call.call!r}")


def _proxy_hit(stage_call: StageCall) -> str | None:
    """The ``X-Cache`` value of a request of ``stage_call`` that the proxy answered from its cache, else ``None``."""
    report = stage_call.report
    records = [meta.record for meta in report.calls]
    if report.failure is not None and report.failure.record is not None:
        records.append(report.failure.record)
    for record in records:
        if is_proxy_cache_hit(record.cache_status):
            return record.cache_status
    return None


# --- progress.jsonl ------------------------------------------------------------------------------


class _ProgressLog:
    """Appends one JSON line per finished query and fsyncs it, so a crash loses at most the query in flight."""

    def __init__(self, path: Path) -> None:
        self._file = path.open("ab")

    def append(self, line: Mapping[str, Any]) -> None:
        self._file.write((canonical_json(line) + "\n").encode("utf-8"))
        self._file.flush()
        os.fsync(self._file.fileno())

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._file.close()


def read_progress(path: Path) -> list[dict[str, Any]]:
    """The lines of ``progress.jsonl``; an unparseable final line is dropped with a warning (DESIGN.md §5.7).

    A process that died mid-write leaves a partial last line; a query counts as done only once its line is complete.
    An unparseable earlier line is a :class:`ProgressLogError`.
    """
    raw_lines = path.read_bytes().splitlines()
    lines: list[dict[str, Any]] = []
    for number, raw in enumerate(raw_lines, start=1):
        try:
            line = json.loads(raw)
            if not isinstance(line, dict):
                raise TypeError("not a JSON object")
        except (ValueError, TypeError) as exc:  # JSONDecodeError and UnicodeDecodeError are ValueErrors
            if number == len(raw_lines):
                logger.warning("%s: dropping the unparseable final line %d (%s)", path, number, exc)
                break
            raise ProgressLogError(f"{path} line {number} is not a JSON object ({exc}): the log is damaged") from exc
        lines.append(line)
    return lines


def _progress_line(
    row: QueryRow,
    *,
    phase: str,
    session: int,
    completed_at: str,
    calls: list[dict[str, Any]],
    record: Mapping[str, Any] | None = None,
    rankings: Mapping[str, Sequence[ScoredDoc]] | None = None,
    vectors: Mapping[str, np.ndarray | None] | None = None,
) -> dict[str, Any]:
    """One ``progress.jsonl`` object (DESIGN.md §10.4); a warm-up line has no record, rankings or vectors."""
    return {
        "query_id": row.query_id,
        "phase": phase,
        "session": session,
        "completed_at": completed_at,
        "record": None if record is None else dict(record),
        "rankings": None
        if rankings is None
        else {system: [[doc.doc_id, float(doc.score)] for doc in docs] for system, docs in rankings.items()},
        "calls": calls,
        "vectors": None
        if vectors is None
        else {key: None if vector is None else encode_vector(vector) for key, vector in vectors.items()},
    }


# --- pre-flight ----------------------------------------------------------------------------------


def _check_variants(config: Config, variants: Sequence[str]) -> tuple[str, ...]:
    """The active variants in their fixed order; ``ConfigError`` for one this run cannot run."""
    if len(set(variants)) != len(variants):
        raise ConfigError(f"duplicate variant in {list(variants)}")
    for variant in variants:
        if variant not in VARIANT_IDS:
            raise ConfigError(f"unknown variant {variant!r}; expected one of {VARIANT_IDS}")
        if variant in _OPEN_WEIGHT_VARIANTS:
            raise ConfigError(f"variant {variant} is open-weight: the run has no local image pipeline for it")
        if variant == _A_LARGE and not config.variants.a_large.configured:
            raise ConfigError("variants.a-large.model_id is null: set it in config.yaml to run the a-large variant")
    return tuple(variant for variant in VARIANT_IDS if variant in variants)


def _preflight(config: Config, query_set: str, variants: Sequence[str], meta: Mapping[str, Any]) -> tuple[str, ...]:
    """Everything that can be checked before the first paid call (DESIGN.md §9.6, §3.2); returns the active variants."""
    if query_set not in QUERY_SETS:
        raise ConfigError(f"unknown query set {query_set!r}; expected one of {QUERY_SETS}")
    require_vlm_pinned(config)
    require_output_dimension(config)
    if config.models.rerank.billing_unit is None:
        raise ConfigError("models.rerank.billing_unit is null; set it from DESIGN.md §2 item 8 before a run")
    active = _check_variants(config, variants)
    check_rerank_guard(meta, config)
    return active


def _load_queries(
    config: Config, prepared: Path, query_set: str
) -> tuple[list[tuple[QueryRow, ImageQuery]], list[tuple[QueryRow, ImageQuery]]]:
    """The measured queries of ``query_set`` in their seeded order and the warm-up queries (always the MVR ones, in
    ``query_id`` order), image hashes checked (DESIGN.md §5.3).

    A run whose ``queries_mvr.csv`` does not hold exactly ``dataset.reserved_groups.warmup`` warm-up queries stops here:
    the warm-up is never skipped.
    """
    measured = read_queries(prepared, query_set, ROLE_MEASURED)
    if not measured:
        raise PreparedDataError(f"{queries_name(query_set)} holds no measured queries: run `bench data prepare`")
    warmup = read_queries(prepared, "mvr", ROLE_WARMUP)
    expected = config.dataset.reserved_groups.warmup
    if len(warmup) != expected:
        raise PreparedDataError(
            f"{queries_name('mvr')} holds {len(warmup)} warm-up queries, dataset.reserved_groups.warmup is {expected}: "
            "run `bench data prepare` again"
        )
    order = derive_rng(config.seed, PURPOSE_QUERY_ORDER, query_set).permutation(len(measured))
    return (
        [(measured[int(i)], load_query_image(prepared, measured[int(i)])) for i in order],
        [(row, load_query_image(prepared, row)) for row in warmup],
    )


@dataclass(frozen=True)
class _Indexes:
    text: LoadedIndex
    image: LoadedIndex
    records: list[dict[str, str]]


def _load_indexes(config: Config, prepared: Path, gallery: str) -> _Indexes:
    """Both indexes of ``gallery``, loaded only through the checked loader (DESIGN.md §4.8)."""
    loaded: dict[str, LoadedIndex] = {}
    records: list[dict[str, str]] = []
    for kind in (INDEX_TEXT, INDEX_IMAGE):
        settings = expected_settings(config, prepared, index=kind, gallery=gallery)
        directory = index_directory(config.paths.index_dir, settings)
        loaded[kind] = load_index(directory, settings)
        records.append(
            {
                "index_id": settings.index_id,
                "directory": str(directory),
                "index_meta_sha256": file_sha256(directory / INDEX_META_NAME),
            }
        )
    return _Indexes(loaded[INDEX_TEXT], loaded[INDEX_IMAGE], records)


def _billing_unit(config: Config) -> str:
    unit = config.models.rerank.billing_unit
    if unit is None:  # refused in pre-flight
        raise ConfigError("models.rerank.billing_unit is null")
    return unit


def _build_pipelines(
    config: Config, clients: ModelClients, variants: Sequence[str], indexes: _Indexes, doc_texts: Mapping[str, str]
) -> QueryPipelines:
    text_searcher = ExactSearcher(indexes.text.index, indexes.text.entry_ids, overfetch=config.search.overfetch)
    image_searcher = ImageProductSearcher(
        indexes.image.index,
        indexes.image.entry_ids,
        indexes.image.product_ids,
        initial_k=config.search.b_initial_k,
        overfetch=config.search.overfetch,
    )
    stages = [pro_stage(clients.rerank_pro)]
    if A_R_FAST in variants:
        if clients.rerank_fast is None:
            raise ValueError("the client factory made no Fast reranker for a+r-fast")
        stages.append(fast_stage(clients.rerank_fast))
    common: dict[str, Any] = {"seed": config.seed, "top_k": config.search.top_k}
    pipelines: dict[str, Pipeline] = {
        CAPTION_PIPELINE: CaptionPipeline.main(
            captioner=clients.captioner, embedder=clients.text_embedder, searcher=text_searcher,
            rerank_stages=stages, doc_texts=doc_texts, billing_unit=_billing_unit(config), **common,
        ),
        IMAGE_PIPELINE: ImagePipeline(
            pipeline_id=IMAGE_PIPELINE, embedder=clients.image_embedder, image_searcher=image_searcher,
            text_searcher=text_searcher, **common,
        ),
    }  # fmt: skip
    if _A_LARGE in variants:
        if clients.captioner_large is None:
            raise ValueError("the client factory made no a-large captioner")
        pipelines[_A_LARGE] = CaptionPipeline.a_large(
            captioner=clients.captioner_large, embedder=clients.text_embedder, searcher=text_searcher, **common
        )
    return QueryPipelines(seed=config.seed, variants=variants, pipelines=pipelines)


# --- the pass ------------------------------------------------------------------------------------


def _stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime(_STAMP_FORMAT)


def _ground_truth(row: QueryRow) -> dict[str, Any]:
    """The record columns only the runner knows (DESIGN.md §4.7, §5.2)."""
    return {
        "query_id": row.query_id,
        "group_id": row.group_id,
        "product_id": row.product_id,
        "view_id": row.view_id,
        "frame_index": row.frame_index,
        "query_bytes": row.bytes,
        "query_width": row.width,
        "query_height": row.height,
    }


class _Pass:
    """The state of one pass: runs one query through the pipelines and appends its line to the progress log."""

    def __init__(
        self,
        config: Config,
        pipelines: QueryPipelines,
        log: _ProgressLog,
        header: tuple[str, ...],
        now: Callable[[], datetime],
    ) -> None:
        self._config, self._pipelines, self._log, self._header, self._now = config, pipelines, log, header, now
        self._session = FIRST_SESSION

    def _calls(self, query_id: str, phase: str, stage_calls: Sequence[StageCall]) -> list[dict[str, Any]]:
        for stage_call in stage_calls:
            if (status := _proxy_hit(stage_call)) is not None:
                raise ProxyCacheHitError(
                    f"query {query_id}: the {stage_call.call} request ({stage_call.report.namespace}) was answered from the "
                    f"proxy cache (X-Cache: {status}); the proxy is not honouring Cache-Control: no-cache, so the "
                    "measurements are not live. The query is not logged; fix the proxy and run again"
                )
        return [
            call_row(
                stage_call, query_id=query_id, session=self._session, phase=phase, model_id=_model_id(self._config, stage_call)
            )
            for stage_call in stage_calls
        ]

    def warm_up(self, row: QueryRow, image: ImageQuery) -> None:
        """Run one warm-up query; only its calls are kept (DESIGN.md §5.3)."""
        outcome = self._pipelines.run(image)
        calls = self._calls(row.query_id, PHASE_WARMUP, outcome.calls)
        self._log.append(
            _progress_line(row, phase=PHASE_WARMUP, session=self._session, completed_at=_stamp(self._now()), calls=calls)
        )

    def measure(self, row: QueryRow, image: ImageQuery) -> None:
        """Run one measured query and append its full line (DESIGN.md §5.7)."""
        outcome = self._pipelines.run(image)
        calls = self._calls(row.query_id, PHASE_MEASURED, outcome.calls)
        record = {**_ground_truth(row), **outcome.record, "session": self._session}
        if set(record) != set(self._header):
            raise ValueError(
                f"the per-query record differs from the schema: missing {sorted(set(self._header) - set(record))}, "
                f"unknown {sorted(set(record) - set(self._header))}"
            )
        self._log.append(
            _progress_line(
                row, phase=PHASE_MEASURED, session=self._session, completed_at=_stamp(self._now()), calls=calls,
                record=record, rankings=outcome.rankings, vectors=outcome.vectors,
            )
        )  # fmt: skip


def run_measured(
    config: Config,
    *,
    query_set: str,
    gallery: str,
    variants: Sequence[str] = (),
    make_clients: ClientFactory,
    now: Callable[[], datetime],
    environment: Callable[[], Mapping[str, Any]] = describe_environment,
) -> RunResult:
    """Run the measured live pass over the measured queries of ``query_set`` against ``gallery``.

    ``variants`` are the active variant IDs in any order; ``gallery`` is ``full``, ``small-mvr`` or ``small-spin``
    (the command resolves ``small``). Everything that can be checked is checked before the run directory exists or
    any client is built: config, prepared data, query images and both indexes (``ConfigError``,
    ``PreparedDataError`` or ``IndexIntegrityError``). The cache runs in ``write_only`` whatever the caller does.

    Raises :class:`ProxyCacheHitError` when the proxy answers a request from its cache (``progress.jsonl`` and
    ``run_config_{ts}.json`` stay; nothing is materialised). A query above the failure limit does not stop the pass;
    the returned :class:`RunResult` says which main systems exceeded ``run.max_failure_rate`` (DESIGN.md §5.6).
    """
    prepared = prepared_path(config.paths.data_dir)
    meta = read_prepare_meta(prepared)
    active = _preflight(config, query_set, variants, meta)
    measured, warmup = _load_queries(config, prepared, query_set)
    indexes = _load_indexes(config, prepared, gallery)
    doc_texts = {product.product_id: product.doc_text for product in read_products(prepared)}
    source_checksums = meta.get("source_checksums")
    if not isinstance(source_checksums, dict):
        raise PreparedDataError("prepare_meta.json has no source_checksums: run `bench data prepare` again")
    prompt_file = config.models.vlm.prompt_file

    started = now()
    run_id = started.astimezone(UTC).strftime(_RUN_ID_FORMAT)
    cache = DiskCache(config.paths.cache_file)
    try:
        clients = make_clients(cache, MEASURED_CACHE_MODE)
        pipelines = _build_pipelines(config, clients, active, indexes, doc_texts)
        apply_faiss_threads(config.search.faiss_threads)  # after every model is loaded (DESIGN.md §5.3)
        run_dir = config.paths.runs_dir / run_id
        run_dir.mkdir(parents=True)
        write_run_config(
            config,
            run_id,
            run_dir,
            extra={
                "run_id": run_id,
                "run_mode": RUN_MODE_MEASURED,
                "is_smoke": False,
                "materialized": False,
                "query_set": query_set,
                "gallery": gallery,
                "variants": list(active),
                "resolved_models": {},
                "prompt": {"file": str(prompt_file), "sha256": hashlib.sha256(prompt_file.read_bytes()).hexdigest()},
                "embedding_dimension": output_dimension_of(config.models.embed),
                "rerank_billing_unit": _billing_unit(config),
                "indexes": indexes.records,
                "dataset_checksums": source_checksums,
                "query_set_sha256": file_sha256(prepared / queries_name(query_set)),
                "faiss_threads": config.search.faiss_threads,
                "cache": {"file": str(config.paths.cache_file), "mode": MEASURED_CACHE_MODE.value},
                "replay_of": None,
                "variability_of": None,
                "estimate_eligible": None,
                **environment(),
            },
        )
        assert_faiss_threads(config.search.faiss_threads)  # immediately before the warm-up (DESIGN.md §5.3)
        logger.info(
            "run %s: %d warm-up and %d measured queries, variants %s", run_id, len(warmup), len(measured), list(active)
        )
        with _ProgressLog(run_dir / PROGRESS_NAME) as log:
            current = _Pass(config, pipelines, log, per_query_header(active), now)
            for row, image in warmup:
                current.warm_up(row, image)
            for number, (row, image) in enumerate(measured, start=1):
                current.measure(row, image)
                if number % _LOG_EVERY == 0 or number == len(measured):
                    logger.info("run %s: %d of %d measured queries done", run_id, number, len(measured))
    finally:
        cache.close()
    return _finish(config, run_dir, run_id)


def _finish(config: Config, run_dir: Path, run_id: str) -> RunResult:
    """Materialise the run and apply the failure limit (DESIGN.md §5.6)."""
    done = materialize(run_dir)
    rates = {system: (done.failures[system] / done.n_queries if done.n_queries else 0.0) for system in SYSTEM_IDS}
    exceeded = tuple(system for system in SYSTEM_IDS if rates[system] > config.run.max_failure_rate)
    for system in SYSTEM_IDS:
        logger.info(
            "run %s: %s failed or refused for %d of %d queries (%.1f%%)",
            run_id, system, done.failures[system], done.n_queries, 100 * rates[system],
        )  # fmt: skip
    if exceeded:
        logger.error(
            "run %s: more than %.1f%% of the queries failed or were refused for %s; every artifact is materialised, "
            "but `bench analyze` refuses the run unless --allow-high-failure-rate is given",
            run_id, 100 * config.run.max_failure_rate, ", ".join(exceeded),
        )  # fmt: skip
    return RunResult(run_dir, run_id, done.n_queries, rates, exceeded)


# --- materialisation -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Materialization:
    """What :func:`materialize` found: the completed measured queries and the failures per main system."""

    n_queries: int
    failures: Mapping[str, int]


def _failed(record: Mapping[str, Any], system: str) -> bool:
    """Whether ``system`` has no result for the query: an error or refusal in its chain (DESIGN.md §5.6)."""
    caption_failed = record["a_error"] is not None or record["a_refused"] is True
    match system:
        case "A":
            return caption_failed
        case "A+R":
            return caption_failed or record["r_error"] is not None
        case "B" | "C":
            return record["q_error"] is not None
        case _:
            raise ValueError(f"unknown system {system!r}; expected one of {SYSTEM_IDS}")


def _vector_keys(variants: Sequence[str]) -> list[str]:
    """The ``progress.jsonl`` vector keys of a run, main systems first (DESIGN.md §10.4)."""
    keys = ["caption", "image"]
    for variant in variants:
        match variant:
            case "a-large":
                keys.append(variant_vector_key("caption", variant))
            case "a+r-fast":
                pass  # only reranks: no vector of its own
            case _:
                raise ValueError(f"variant {variant!r} has no vector array in this run")
    return keys


def _array_name(key: str) -> str:
    """``caption`` becomes ``caption_vectors``, ``caption__a-large`` ``caption_vectors__a-large`` (DESIGN.md §10.4)."""
    name, separator, variant = key.partition("__")
    return f"{name}_vectors{separator}{variant}"


def _vector_arrays(
    measured: Sequence[Mapping[str, Any]], keys: Sequence[str], dimension: int
) -> dict[str, np.ndarray]:
    """One 2D float32 array per vector key, a row per measured query, all NaN where no vector was produced."""
    arrays: dict[str, np.ndarray] = {}
    for key in keys:
        matrix = np.full((len(measured), dimension), np.nan, dtype=np.float32)
        for row, line in enumerate(measured):
            if key not in line["vectors"]:
                raise ProgressLogError(f"query {line['query_id']}: the progress line has no vector {key}")
            encoded = line["vectors"][key]
            if encoded is None:
                continue
            vector = np.array(decode_vector(encoded), dtype=np.float32)
            if vector.shape != (dimension,):
                raise ProgressLogError(f"query {line['query_id']}: vector {key} has {vector.size} values, expected {dimension}")
            matrix[row] = vector
        arrays[_array_name(key)] = matrix
    return arrays


def _host_of(call: Mapping[str, Any], config_json: Mapping[str, Any]) -> str:
    """The API host a call went to, from the base URL in the run config."""
    match call["call"]:
        case "vlm":
            config = config_json["config"]
            block = config["variants"][_A_LARGE]["vlm"] if call["system"] == _A_LARGE else config["models"]["vlm"]
        case "embed_text" | "embed_image":
            block = config_json["config"]["models"]["embed"]
        case "rerank":
            block = config_json["config"]["models"]["rerank"]
        case _:
            raise ValueError(f"no API host for call type {call['call']!r}")
    host = urlsplit(block["base_url"]).hostname
    if host is None:
        raise ValueError(f"base URL {block['base_url']!r} of a {call['call']} call has no host")
    return host


def _diagnostics(
    lines: Sequence[Mapping[str, Any]], measured: Sequence[Mapping[str, Any]], config_json: Mapping[str, Any]
) -> dict[str, Any]:
    """The run diagnostics of DESIGN.md §5.7.

    ``n_queries``, ``failures``, ``refusals`` and ``retries`` count completed measured queries (``retries`` the API
    calls of their lines); ``warmup_calls`` counts the warm-up calls. ``cache`` and ``connections`` cover every call
    of the run, warm-up included, so the first call to a host counts as its one fresh connection.
    """
    records = [line["record"] for line in measured]
    calls = [call for line in lines for call in line["calls"]]
    cache: dict[str, dict[str, int]] = {}
    connections: dict[str, dict[str, int]] = {}
    for call in calls:
        counts = cache.setdefault(call["cache_namespace"], {"hits": 0, "misses": 0})
        counts["hits"] += call["n_items_cached"]
        counts["misses"] += call["n_items_sent"]
        if call["connection_reused"] is not None:
            host = connections.setdefault(_host_of(call, config_json), {"fresh": 0, "reused": 0})
            host["reused" if call["connection_reused"] else "fresh"] += 1
    sessions = []
    for session in sorted({line["session"] for line in lines}):
        stamps = [line["completed_at"] for line in lines if line["session"] == session]
        sessions.append({"session": session, "started_at": min(stamps), "ended_at": max(stamps)})
    return {
        "n_queries": len(measured),
        "failures": sum(
            1 for r in records if r["a_error"] is not None or r["r_error"] is not None or r["q_error"] is not None
        ),
        "refusals": sum(1 for r in records if r["a_refused"] is True),
        "retries": sum(
            call["attempts"] - 1 for line in measured for call in line["calls"] if call["attempts"] is not None
        ),
        "cache": cache,
        "connections": connections,
        "sessions": sessions,
        "warmup_calls": sum(1 for call in calls if call["phase"] == PHASE_WARMUP),
    }


def _run_config_path(run_dir: Path) -> tuple[Path, str]:
    paths = sorted(run_dir.glob("run_config_*.json"))
    if len(paths) != 1:
        raise FileNotFoundError(f"{run_dir} must hold exactly one run_config_{{ts}}.json, found {len(paths)}")
    return paths[0], paths[0].stem.removeprefix("run_config_")


def materialize(run_dir: Path) -> Materialization:
    """Write the CSVs, calls and vectors of ``run_dir`` from its ``progress.jsonl`` and add the diagnostics.

    Writes ``per_query_{ts}.csv``, ``result_{ts}.csv``, ``calls_{ts}.jsonl`` and ``query_vectors_{ts}.npz`` (each to a
    temporary name, then renamed), then sets ``materialized`` and the diagnostics in ``run_config_{ts}.json``
    (DESIGN.md §5.7). Warm-up lines contribute only their calls. It needs nothing but the two files, so it also
    serves a run that was killed mid-pass, and running it again gives the same files. A partial final line of the
    log is dropped with a warning; an unparseable earlier one is a :class:`ProgressLogError`.
    """
    config_path, timestamp = _run_config_path(run_dir)
    progress_path = run_dir / PROGRESS_NAME
    if not progress_path.is_file():
        raise FileNotFoundError(f"{progress_path} does not exist: there is nothing to materialise")
    config_json = json.loads(config_path.read_text(encoding="utf-8"))
    lines = read_progress(progress_path)
    for line in lines:
        if line["phase"] not in (PHASE_WARMUP, PHASE_MEASURED):
            raise ProgressLogError(f"query {line['query_id']}: unknown phase {line['phase']!r}")
    measured = [line for line in lines if line["phase"] == PHASE_MEASURED]
    variants = tuple(config_json["variants"])

    write_per_query_csv([line["record"] for line in measured], timestamp, run_dir, variants=variants)
    systems = [system for system in (*SYSTEM_IDS, *VARIANT_IDS) if any(system in line["rankings"] for line in measured)]
    write_results_csv(
        {
            system: [
                RankedResult(line["query_id"], [ScoredDoc(doc_id, score) for doc_id, score in line["rankings"][system]])
                for line in measured
            ]
            for system in systems
        },
        timestamp,
        run_dir,
    )
    write_calls_jsonl([call for line in lines for call in line["calls"]], timestamp, run_dir)
    arrays = _vector_arrays(measured, _vector_keys(variants), config_json["embedding_dimension"])
    write_query_vectors_npz([line["query_id"] for line in measured], arrays, timestamp, run_dir)
    update_run_config(run_dir, timestamp, {"materialized": True, "diagnostics": _diagnostics(lines, measured, config_json)})

    failures = {system: sum(1 for line in measured if _failed(line["record"], system)) for system in SYSTEM_IDS}
    return Materialization(len(measured), failures)
