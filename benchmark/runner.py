"""The live pass of ``bench run`` (measured, smoke, resumed) and its materialisation (DESIGN.md §5.1, §5.3, §5.6, §5.7, §10.4).

One sequential pass over the query set produces every measurement. :func:`plan_run` (or :func:`plan_resume`) checks
everything it can before the first paid call and returns a :class:`RunPlan`, which the command can price before it
commits to anything; :func:`execute` creates ``runs/<run_id>/`` (or continues the one being resumed), writes
``run_config_{ts}.json``, warms up every active pipeline (measured runs only), runs the queries through
:class:`~benchmark.pipelines.QueryPipelines` and appends one line per finished query to ``progress.jsonl`` (flushed
and fsynced), then calls :func:`materialize`. Until then no CSV exists, so a crash never leaves a half-written one.

- The cache mode belongs to the run mode (DESIGN.md §5.9): ``write_only`` for the whole measured pass, warm-up
  included (:data:`MEASURED_CACHE_MODE`), ``read_write`` for a smoke run (:data:`SMOKE_CACHE_MODE`). The runner hands
  it to the client factory; no parameter changes it.
- The runner owns the ground-truth columns of the per-query record (``query_id``, ``group_id``, ``product_id``,
  ``view_id``, ``frame_index``, ``query_bytes``, ``query_width``, ``query_height``) and ``session``; pipelines
  receive an :class:`~benchmark.common.models.ImageQuery` and nothing else (DESIGN.md §4.7).
- Timing lives in the connectors (``CallRecord.ms``); the runner times nothing.
- :func:`materialize` rebuilds every artifact from ``progress.jsonl`` and the run config, so it also serves a
  run that was killed mid-pass.
- An open-weight variant (``b-dinov2``, ``b-siglip2``) is loaded when the run is planned, since its index settings need the
  resolved revision, resample and dimension; the plan holds the loaded models and :func:`execute` wraps their connectors
  in the caching decorators of the run's cache mode (:func:`make_variant_embedders`). A local error is not a stage
  failure: it propagates and aborts the run, and ``progress.jsonl`` keeps the finished queries (DESIGN.md §5.6).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlsplit

import faiss
import numpy as np

from benchmark.chains import is_miss_without_result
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
from benchmark.common.exit_codes import EXIT_FAILED, EXIT_OK
from benchmark.common.logging_setup import get_logger
from benchmark.common.models import ImageQuery, RankedResult, ScoredDoc
from benchmark.common.timestamps import timestamp_of
from benchmark.config import (
    A_LARGE,
    A_R_FAST,
    CUSTOMER_QUERY_SET,
    OPEN_WEIGHT_VARIANTS,
    QUERY_SETS,
    SYSTEM_IDS,
    VARIANT_IDS,
    Config,
    ConfigError,
    OpenWeightVariant,
    VlmConfig,
    open_weight_config,
    output_dimension_of,
    require_output_dimension,
    require_vlm_pinned,
)
from benchmark.datasets.layout import prepared_path
from benchmark.datasets.prepared import (
    GALLERY_FULL,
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
    PHASE_SMOKE,
    PHASE_WARMUP,
    ROLE_MEASURED,
    ROLE_SMOKE,
    ROLE_WARMUP,
    RUN_MODE_MEASURED,
    RUN_MODE_REPLAY,
    RUN_MODE_SMOKE,
    find_artifact,
    find_run_config,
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
    CAPTION_PIPELINE,
    IMAGE_PIPELINE,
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
    reconstructed_usage,
    variant_vector_key,
)
from benchmark.providers.inference import (
    CohereEmbedder,
    CohereReranker,
    HttpClient,
    is_proxy_cache_hit,
    make_captioner,
)
from benchmark.providers.local_image import LoadedVariant, VariantLoader, load_variant
from benchmark.search import (
    ExactSearcher,
    ImageProductSearcher,
    apply_faiss_threads,
    assert_faiss_threads,
)

logger = get_logger(__name__)

#: The one cache mode of the measured pass and its warm-up (DESIGN.md §5.9).
MEASURED_CACHE_MODE = CacheMode.WRITE_ONLY
#: The cache mode of a smoke run, which may read what an earlier one stored (DESIGN.md §5.9).
SMOKE_CACHE_MODE = CacheMode.READ_WRITE
PROGRESS_NAME = "progress.jsonl"
#: The first session of a run; a resume continues with the next number (DESIGN.md §5.7).
FIRST_SESSION = 0
#: The error code of a VLM that stopped at ``max_tokens`` without visible text (DESIGN.md §5.6).
ERROR_EMPTY_OUTPUT = "empty_output"
#: The prepared query set of a smoke run: always the MVR one (DESIGN.md §9.3).
SMOKE_QUERY_SET = "mvr"
#: ``derive_rng`` purpose of the order of the measured queries (DESIGN.md §5.3).
PURPOSE_QUERY_ORDER = "query_order"

_REPO_ROOT = Path(__file__).resolve().parents[1]
_STAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
#: A pass logs its progress every this many queries.
LOG_EVERY = 25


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
    #: ``repeat_captioner(i)`` is the main captioner keyed with ``repeat_index = i``, for the caption variability run only
    #: (DESIGN.md §5.8, §5.9); ``None`` where a factory makes none.
    repeat_captioner: Callable[[int], CaptionClient] | None = None
    #: The open-weight variants' query embedders by variant ID, behind the caching decorators. The API factory makes none:
    #: :func:`execute` adds them from the plan's loaded models (:func:`make_variant_embedders`), so a client factory may
    #: still supply its own (a test's stand-in).
    variant_embedders: Mapping[str, ImageEmbedClient] = field(default_factory=dict)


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

        def captioner(vlm: VlmConfig, repeat_index: int | None = None) -> CachingCaptioner:
            connector = make_captioner(vlm, http, timeout_s=config.http.timeout_s.vlm, via_proxy=via_proxy)
            return CachingCaptioner(
                connector, cache, mode=mode, scope=connector.cache_scope(config.proxy),
                repeat_index=repeat_index, read_call=connector.read_call,
            )  # fmt: skip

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
            repeat_captioner=lambda repeat: captioner(config.models.vlm, repeat),
        )  # fmt: skip

    return build


def make_variant_embedders(
    variant_models: Mapping[str, LoadedVariant], cache: DiskCache, mode: CacheMode
) -> dict[str, ImageEmbedClient]:
    """The query embedder of each loaded open-weight variant behind the image caching decorator (DESIGN.md §5.9).

    Queries embed one image per call (DESIGN.md §4.6); the decorator's scope is the ``local_embed`` namespace of the
    resolved revision, in the cache mode of the run.
    """
    embedders: dict[str, ImageEmbedClient] = {}
    for variant, loaded in variant_models.items():
        connector = loaded.embedder(batch_size=1)
        embedders[variant] = CachingImageEmbedder(
            connector, cache, mode=mode, scope=connector.cache_scope(), read_call=connector.read_call
        )
    return embedders


# --- the result ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class RunResult:
    """What a finished pass reports to the command: the run directory and the failure limit of DESIGN.md §5.6.

    ``failure_rates`` are the shares of measured queries that failed or were refused, per main system;
    ``exceeded`` lists the main systems above ``run.max_failure_rate`` (always empty for a smoke run, to which the limit
    does not apply). ``stopped_by`` is the error code that stopped a smoke run early (``empty_output``), else ``None``.
    """

    run_dir: Path
    run_id: str
    n_queries: int
    failure_rates: Mapping[str, float]
    exceeded: tuple[str, ...]
    stopped_by: str | None = None

    @property
    def exit_code(self) -> int:
        """1 when a main system is above ``max_failure_rate`` or a smoke run was stopped, else 0."""
        return EXIT_FAILED if self.exceeded or self.stopped_by is not None else EXIT_OK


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


def call_row(
    stage_call: StageCall,
    *,
    query_id: str,
    session: int,
    phase: str,
    model_id: str,
    billing_unit: str | None = None,
    reads_cache: bool = False,
) -> dict[str, Any]:
    """One ``calls_{ts}.jsonl`` object of a stage call (DESIGN.md §10.4).

    A pass that never reads the cache (``reads_cache`` false) gets a ``ValueError`` for a call served from it. A
    smoke run may be served in full (``local_cache_hit``: no request, so no attempts or timing, and the usage
    reconstructed from the stored entries, for rerank under ``billing_unit``) or in part (the live request of the
    items sent, and the keys it computed). The request's figures come from the failed request's record when the call
    failed (an ``empty_output`` failure keeps its completed request's timing and usage), else from the one request the
    call made. Refused and failed calls store no cache key.
    """
    report = stage_call.report
    if report.n_items_cached and not reads_cache:
        raise ValueError(
            f"the measured pass never reads the cache, but {report.namespace} served {report.n_items_cached} item(s) from it"
        )
    failure = report.failure
    full_hit = failure is None and not report.calls and report.n_items_total > 0
    if failure is not None:
        record, error_code = failure.record, failure.error_code
    elif full_hit:
        record, error_code = None, None
    else:
        if len(report.calls) != 1:
            raise ValueError(f"a call makes one request, the report of {report.namespace} holds {len(report.calls)}")
        record, error_code = report.calls[0].record, report.calls[0].record.error_code
    caption = stage_call.caption
    refused = caption is not None and caption.refused
    is_vlm = stage_call.call == "vlm"
    if full_hit:
        usage = reconstructed_usage(report, billing_unit if stage_call.call == "rerank" else None)
        returned = report.hits[report.keys[0]].model_id_returned
    else:
        usage = None if record is None or record.usage is None else dict(record.usage)
        returned = report.calls[0].model_id_returned if report.calls else None
    keys = [key for key in report.keys if key not in report.hits]
    if len(keys) > report.n_items_sent:  # identical inputs of a read_write request share one request item
        keys = list(dict.fromkeys(keys))
    return {
        "query_id": query_id,
        "session": session,
        "phase": phase,
        "pipeline": stage_call.pipeline,
        "system": stage_call.system,
        "call": stage_call.call,
        "model_id": model_id,
        "model_id_returned": returned,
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
        "usage": usage,
        "cache_keys": [] if failure is not None or refused else keys,
        "cache_namespace": report.namespace,
        "cache_status": None if record is None else record.cache_status,
        "local_cache_hit": full_hit,
    }  # fmt: skip


def rerank_model_id(config: Config, system: str) -> str:
    """The rerank model of a rerank system: Fast for ``a+r-fast``, else the configured one (DESIGN.md §4.3)."""
    return config.variants.a_r_fast.rerank_model_id if system == A_R_FAST else config.models.rerank.model_id


def call_model_id(config: Config, stage_call: StageCall) -> str:
    """The requested model of a stage call, for ``calls_{ts}.jsonl``."""
    match stage_call.call:
        case "vlm":
            if stage_call.system == A_LARGE:
                large = config.variants.a_large.vlm
                if large is None:
                    raise ConfigError("variants.a-large.model_id is null but an a-large call was made")
                return large.model_id
            return config.models.vlm.model_id
        case "embed_text" | "embed_image":
            return config.models.embed.model_id
        case "local_embed":
            return open_weight_config(config, stage_call.system).hf_model
        case "rerank":
            return rerank_model_id(config, stage_call.system)
        case _:
            raise ValueError(f"no model ID for call type {stage_call.call!r}")


def proxy_hit(stage_call: StageCall) -> str | None:
    """The ``X-Cache`` value of a request of ``stage_call`` that the proxy answered from its cache, else ``None``."""
    report = stage_call.report
    records = [meta.record for meta in report.calls]
    if report.failure is not None and report.failure.record is not None:
        records.append(report.failure.record)
    for record in records:
        if is_proxy_cache_hit(record.cache_status):
            return record.cache_status
    return None


def check_proxy_hits(query_id: str, stage_calls: Sequence[StageCall]) -> None:
    """:class:`ProxyCacheHitError` when the proxy answered a request of ``stage_calls`` from its cache (DESIGN.md §5.3).

    The query is not logged, so a resume runs it again after the proxy is fixed.
    """
    for stage_call in stage_calls:
        if (status := proxy_hit(stage_call)) is not None:
            raise ProxyCacheHitError(
                f"query {query_id}: the {stage_call.call} request ({stage_call.report.namespace}) was answered from "
                f"the proxy cache (X-Cache: {status}); the proxy is not honouring Cache-Control: no-cache, so the "
                "measurements are not live. The query is not logged; fix the proxy and run again"
            )


# --- progress.jsonl ------------------------------------------------------------------------------


class ProgressLog:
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


def read_progress_and_size(path: Path) -> tuple[list[dict[str, Any]], int]:
    """The complete lines of ``progress.jsonl`` and the byte length they occupy (the log without a partial last line)."""
    raw_lines = path.read_bytes().splitlines(keepends=True)
    lines: list[dict[str, Any]] = []
    size = 0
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
        size += len(raw)
    return lines, size


def read_progress(path: Path) -> list[dict[str, Any]]:
    """The lines of ``progress.jsonl``; an unparseable final line is dropped with a warning (DESIGN.md §5.7).

    A process that died mid-write leaves a partial last line; a query counts as done only once its line is complete.
    An unparseable earlier line is a :class:`ProgressLogError`.
    """
    return read_progress_and_size(path)[0]


def repair_progress(path: Path, size: int) -> None:
    """Cut ``progress.jsonl`` back to its ``size`` complete bytes and end it with a newline, so a resumed pass appends
    whole lines (DESIGN.md §5.7)."""
    with path.open("r+b") as handle:
        handle.truncate(size)
        if size:
            handle.seek(size - 1)
            if handle.read(1) != b"\n":
                handle.seek(0, os.SEEK_END)
                handle.write(b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def progress_line(
    query_id: str,
    *,
    phase: str,
    session: int,
    completed_at: str,
    calls: list[dict[str, Any]],
    record: Mapping[str, Any] | None = None,
    rankings: Mapping[str, Sequence[ScoredDoc]] | None = None,
    vectors: Mapping[str, np.ndarray | None] | None = None,
    repeat: int | None = None,
) -> dict[str, Any]:
    """One ``progress.jsonl`` object (DESIGN.md §10.4); a warm-up line has no record, rankings or vectors.

    A variability line (one per query and repeat) adds ``repeat``; every other line has no such key.
    """
    line = {
        "query_id": query_id,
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
    if repeat is not None:
        line["repeat"] = repeat
    return line


# --- pre-flight ----------------------------------------------------------------------------------


def check_variants(config: Config, variants: Sequence[str]) -> tuple[str, ...]:
    """The active variants in their fixed order; ``ConfigError`` for one this run cannot run."""
    if len(set(variants)) != len(variants):
        raise ConfigError(f"duplicate variant in {list(variants)}")
    for variant in variants:
        if variant not in VARIANT_IDS:
            raise ConfigError(f"unknown variant {variant!r}; expected one of {VARIANT_IDS}")
        if variant == A_LARGE and not config.variants.a_large.configured:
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
    active = check_variants(config, variants)
    check_rerank_guard(meta, config)
    return active


@dataclass(frozen=True)
class _Mode:
    """What a run mode fixes: its ``run_mode`` name, the ``phase`` of its lines and calls, the cache mode and whether
    it reads the cache (DESIGN.md §5.9). The measured pass warms up, checks the proxy and applies the failure limit;
    a smoke run does none of the three (DESIGN.md §5.3, §5.6)."""

    run_mode: str
    phase: str
    cache_mode: CacheMode
    reads_cache: bool

    @property
    def is_smoke(self) -> bool:
        return self.run_mode == RUN_MODE_SMOKE


MEASURED = _Mode(RUN_MODE_MEASURED, PHASE_MEASURED, MEASURED_CACHE_MODE, reads_cache=False)
SMOKE = _Mode(RUN_MODE_SMOKE, PHASE_SMOKE, SMOKE_CACHE_MODE, reads_cache=True)
_MODES = {mode.run_mode: mode for mode in (MEASURED, SMOKE)}


def _select_queries(config: Config, prepared: Path, query_set: str, mode: _Mode) -> tuple[list[QueryRow], list[QueryRow]]:
    """The queries of ``mode`` in their seeded order and the warm-up queries (always the MVR ones, in ``query_id``
    order; none for a smoke run), without their images (DESIGN.md §5.3).

    A smoke run likewise needs exactly ``dataset.reserved_groups.smoke`` smoke queries. A measured run whose ``queries_mvr.csv`` does not hold exactly ``dataset.reserved_groups.warmup`` warm-up queries
    stops here: the warm-up is never skipped.
    """
    role = ROLE_SMOKE if mode.is_smoke else ROLE_MEASURED
    rows = read_queries(prepared, query_set, role)
    if not rows:
        raise PreparedDataError(f"{queries_name(query_set)} holds no {role} queries: run `bench data prepare`")
    order = derive_rng(config.seed, PURPOSE_QUERY_ORDER, query_set).permutation(len(rows))
    ordered = [rows[int(i)] for i in order]
    if mode.is_smoke:
        expected = config.dataset.reserved_groups.smoke
        if len(rows) != expected:
            raise PreparedDataError(
                f"{queries_name(query_set)} holds {len(rows)} smoke queries, dataset.reserved_groups.smoke is {expected}: "
                "run `bench data prepare` again"
            )
        return ordered, []
    warmup = read_queries(prepared, "mvr", ROLE_WARMUP)
    expected = config.dataset.reserved_groups.warmup
    if len(warmup) != expected:
        raise PreparedDataError(
            f"{queries_name('mvr')} holds {len(warmup)} warm-up queries, dataset.reserved_groups.warmup is {expected}: "
            "run `bench data prepare` again"
        )
    return ordered, warmup


@dataclass(frozen=True)
class Indexes:
    """The loaded indexes of a run and their ``run_config_{ts}.json`` records (``indexes``, DESIGN.md §5.7).

    The text and image index of the main systems, then one image index per active open-weight variant (``variants``, by
    variant ID); ``records`` follow in that order.
    """

    text: LoadedIndex
    image: LoadedIndex
    records: list[dict[str, str]]
    variants: Mapping[str, LoadedIndex] = field(default_factory=dict)


def _load_one(config: Config, prepared: Path, gallery: str, kind: str, variant: LoadedVariant | None) -> tuple[LoadedIndex, dict[str, str]]:
    settings = expected_settings(
        config, prepared, index=kind, gallery=gallery, variant=None if variant is None else variant.resolved
    )
    directory = index_directory(config.paths.index_dir, settings)
    record = {
        "index_id": settings.index_id,
        "directory": str(directory),
        "index_meta_sha256": "",
    }
    loaded = load_index(directory, settings)
    record["index_meta_sha256"] = file_sha256(directory / INDEX_META_NAME)
    return loaded, record


def _load_indexes(config: Config, prepared: Path, gallery: str, variant_models: Mapping[str, LoadedVariant]) -> Indexes:
    """The indexes of ``gallery`` (and of each loaded variant), loaded only through the checked loader (DESIGN.md §4.8)."""
    loaded: dict[str, LoadedIndex] = {}
    records: list[dict[str, str]] = []
    for kind in (INDEX_TEXT, INDEX_IMAGE):
        loaded[kind], record = _load_one(config, prepared, gallery, kind, None)
        records.append(record)
    variants: dict[str, LoadedIndex] = {}
    for variant in VARIANT_IDS:
        if variant in variant_models:
            variants[variant], record = _load_one(config, prepared, gallery, INDEX_IMAGE, variant_models[variant])
            records.append(record)
    return Indexes(loaded[INDEX_TEXT], loaded[INDEX_IMAGE], records, variants)


def rerank_billing_unit(config: Config) -> str:
    unit = config.models.rerank.billing_unit
    if unit is None:  # refused in pre-flight
        raise ConfigError("models.rerank.billing_unit is null")
    return unit


def _image_searcher(config: Config, index: LoadedIndex) -> ImageProductSearcher:
    return ImageProductSearcher(
        index.index,
        index.entry_ids,
        index.product_ids,
        initial_k=config.search.b_initial_k,
        overfetch=config.search.overfetch,
    )


def make_searchers(config: Config, indexes: Indexes) -> tuple[ExactSearcher, ImageProductSearcher]:
    """The text searcher (A and C) and the image-to-product searcher (B) over ``indexes`` (DESIGN.md §4.1, §4.4).

    The one home of their wiring: the live pass and ``replay`` search through the same objects.
    """
    text_searcher = ExactSearcher(indexes.text.index, indexes.text.entry_ids, overfetch=config.search.overfetch)
    return text_searcher, _image_searcher(config, indexes.image)


def make_variant_searchers(config: Config, indexes: Indexes) -> dict[str, ImageProductSearcher]:
    """B's searcher over the image index of each open-weight variant, by variant ID (DESIGN.md §4.6)."""
    return {variant: _image_searcher(config, index) for variant, index in indexes.variants.items()}


def _build_pipelines(
    config: Config, clients: ModelClients, variants: Sequence[str], indexes: Indexes, doc_texts: Mapping[str, str]
) -> QueryPipelines:
    text_searcher, image_searcher = make_searchers(config, indexes)
    stages = [pro_stage(clients.rerank_pro)]
    if A_R_FAST in variants:
        if clients.rerank_fast is None:
            raise ValueError("the client factory made no Fast reranker for a+r-fast")
        stages.append(fast_stage(clients.rerank_fast))
    common: dict[str, Any] = {"seed": config.seed, "top_k": config.search.top_k}
    pipelines: dict[str, Pipeline] = {
        CAPTION_PIPELINE: CaptionPipeline.main(
            captioner=clients.captioner, embedder=clients.text_embedder, searcher=text_searcher,
            rerank_stages=stages, doc_texts=doc_texts, billing_unit=rerank_billing_unit(config), **common,
        ),
        IMAGE_PIPELINE: ImagePipeline(
            pipeline_id=IMAGE_PIPELINE, embedder=clients.image_embedder, image_searcher=image_searcher,
            text_searcher=text_searcher, **common,
        ),
    }  # fmt: skip
    if A_LARGE in variants:
        if clients.captioner_large is None:
            raise ValueError("the client factory made no a-large captioner")
        pipelines[A_LARGE] = CaptionPipeline.a_large(
            captioner=clients.captioner_large, embedder=clients.text_embedder, searcher=text_searcher, **common
        )
    variant_searchers = make_variant_searchers(config, indexes)
    for variant in variants:
        if variant in OPEN_WEIGHT_VARIANTS:
            if variant not in clients.variant_embedders:
                raise ValueError(f"no embedder for the open-weight variant {variant}")
            pipelines[variant] = ImagePipeline(
                pipeline_id=variant, embedder=clients.variant_embedders[variant], image_searcher=variant_searchers[variant],
                text_searcher=None, **common,
            )  # fmt: skip
    return QueryPipelines(seed=config.seed, variants=variants, pipelines=pipelines)


# --- the pass ------------------------------------------------------------------------------------


def stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime(_STAMP_FORMAT)


def ground_truth(row: QueryRow) -> dict[str, Any]:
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
        mode: _Mode,
        pipelines: QueryPipelines,
        log: ProgressLog,
        header: tuple[str, ...],
        now: Callable[[], datetime],
        session: int,
    ) -> None:
        self._config, self._mode, self._pipelines, self._log, self._header, self._now = (
            config, mode, pipelines, log, header, now,
        )  # fmt: skip
        self._session = session

    def _calls(self, query_id: str, phase: str, stage_calls: Sequence[StageCall]) -> list[dict[str, Any]]:
        if not self._mode.is_smoke:  # a smoke run reads the cache and judges no latency (DESIGN.md §5.3)
            check_proxy_hits(query_id, stage_calls)
        return [
            call_row(
                stage_call, query_id=query_id, session=self._session, phase=phase,
                model_id=call_model_id(self._config, stage_call), billing_unit=rerank_billing_unit(self._config),
                reads_cache=self._mode.reads_cache,
            )
            for stage_call in stage_calls
        ]  # fmt: skip

    def warm_up(self, row: QueryRow, image: ImageQuery) -> None:
        """Run one warm-up query; only its calls are kept (DESIGN.md §5.3)."""
        assert_faiss_threads(self._config.search.faiss_threads)  # outside every timer (DESIGN.md §5.3)
        outcome = self._pipelines.run(image)
        calls = self._calls(row.query_id, PHASE_WARMUP, outcome.calls)
        self._log.append(
            progress_line(row.query_id, phase=PHASE_WARMUP, session=self._session, completed_at=stamp(self._now()), calls=calls)
        )

    def measure(self, row: QueryRow, image: ImageQuery) -> list[dict[str, Any]]:
        """Run one query of the pass, append its full line (DESIGN.md §5.7) and return its call rows."""
        assert_faiss_threads(self._config.search.faiss_threads)  # outside every timer (DESIGN.md §5.3)
        outcome = self._pipelines.run(image)
        phase = self._mode.phase
        calls = self._calls(row.query_id, phase, outcome.calls)
        record = {**ground_truth(row), **outcome.record, "session": self._session}
        if set(record) != set(self._header):
            raise ValueError(
                f"the per-query record differs from the schema: missing {sorted(set(self._header) - set(record))}, "
                f"unknown {sorted(set(record) - set(self._header))}"
            )
        self._log.append(
            progress_line(
                row.query_id, phase=phase, session=self._session, completed_at=stamp(self._now()), calls=calls,
                record=record, rankings=outcome.rankings, vectors=outcome.vectors,
            )
        )  # fmt: skip
        return calls


# --- planning ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Resume:
    """What a resumed pass continues: the run directory, the session it opens and the complete bytes of its log."""

    run_dir: Path
    session: int
    progress_size: int


@dataclass(frozen=True)
class RunPlan:
    """A checked run that has not started: everything :func:`execute` needs, loaded and verified without a paid call.

    ``queries`` are the queries still to run in their seeded order (all of them, or the rest of a resumed run) and
    ``warmup`` the warm-up queries to run first (none for a smoke run, nor for a resume with nothing left to run).
    The command prices ``queries`` and ``warmup`` against the budget guard before it executes the plan.
    """

    config: Config
    mode: _Mode
    query_set: str
    gallery: str
    variants: tuple[str, ...]
    queries: tuple[tuple[QueryRow, ImageQuery], ...]
    warmup: tuple[tuple[QueryRow, ImageQuery], ...]
    indexes: Indexes
    doc_texts: Mapping[str, str]
    source_checksums: Mapping[str, Any]
    query_set_sha256: str
    prompt_sha256: str
    resume: Resume | None = None
    #: The loaded open-weight models of the active variants (DESIGN.md §4.8): their resolved revision, resample and
    #: dimension fix the variant index settings, so they are loaded while the run is planned. Empty without one.
    variant_models: Mapping[str, LoadedVariant] = field(default_factory=dict)

    @property
    def run_mode(self) -> str:
        return self.mode.run_mode


def _variant_config(config: Config, variant: str, resolved_models: Mapping[str, Any] | None) -> OpenWeightVariant:
    """The ``variants.<id>`` block to load; a resume pins it to the revision its run recorded, never re-resolving ``main``."""
    variant_config = open_weight_config(config, variant)
    if resolved_models is None or variant not in resolved_models:
        return variant_config  # a new run resolves; a missing record makes the resolved-models check below refuse
    return replace(variant_config, revision=resolved_models[variant]["revision"])


def _plan(
    config: Config,
    mode: _Mode,
    query_set: str,
    gallery: str,
    variants: Sequence[str],
    *,
    done: frozenset[str] = frozenset(),
    resume: Resume | None = None,
    load: VariantLoader = load_variant,
    resolved_models: Mapping[str, Any] | None = None,
) -> RunPlan:
    """Check everything that can be checked before the first paid call (DESIGN.md §9.6) and load the run.

    ``done`` are the queries already logged (a resume); they are left out of the plan, which keeps the seeded order.
    ``load`` loads an open-weight variant's model, last of the checks (it puts a model on the GPU); a resume passes the
    ``resolved_models`` its run recorded, which the loaded models must equal. ``ConfigError``,
    ``PreparedDataError`` or ``IndexIntegrityError`` when anything is wrong.
    """
    if query_set == CUSTOMER_QUERY_SET and gallery != GALLERY_FULL:
        raise ConfigError(f"the {CUSTOMER_QUERY_SET} query set runs on the {GALLERY_FULL} gallery only (DESIGN.md §3.8), not on {gallery!r}")
    prepared = prepared_path(config.paths.data_dir)
    meta = read_prepare_meta(prepared)
    active = _preflight(config, query_set, variants, meta)
    ordered, warmup = _select_queries(config, prepared, query_set, mode)
    remaining = [row for row in ordered if row.query_id not in done]
    variant_models = {
        variant: load(variant, _variant_config(config, variant, resolved_models), config.search.faiss_threads)
        for variant in active
        if variant in OPEN_WEIGHT_VARIANTS
    }
    if resolved_models is not None:
        resolved = {variant: loaded.resolved.record() for variant, loaded in variant_models.items()}
        if resolved != resolved_models:
            raise ConfigError(f"the open-weight models differ from the ones the run started with: resolved {resolved}, recorded {dict(resolved_models)}")
    indexes = _load_indexes(config, prepared, gallery, variant_models)
    source_checksums = meta.get("source_checksums")
    if not isinstance(source_checksums, dict):
        raise PreparedDataError("prepare_meta.json has no source_checksums: run `bench data prepare` again")
    return RunPlan(
        config=config,
        mode=mode,
        query_set=query_set,
        gallery=gallery,
        variants=active,
        queries=tuple((row, load_query_image(prepared, row)) for row in remaining),
        warmup=tuple((row, load_query_image(prepared, row)) for row in warmup) if remaining else (),
        indexes=indexes,
        doc_texts={product.product_id: product.doc_text for product in read_products(prepared)},
        source_checksums=source_checksums,
        query_set_sha256=file_sha256(prepared / queries_name(query_set)),
        prompt_sha256=prompt_sha256_of(config),
        resume=resume,
        variant_models=variant_models,
    )


def plan_run(
    config: Config,
    *,
    smoke: bool,
    query_set: str,
    gallery: str,
    variants: Sequence[str] = (),
    load: VariantLoader = load_variant,
) -> RunPlan:
    """Plan a new measured pass over the measured queries of ``query_set`` or a smoke run over the MVR smoke queries.

    ``variants`` are the active variant IDs in any order; ``gallery`` is ``full``, ``small-mvr`` or ``small-spin``
    (the command resolves ``small``). A smoke run's query set is always ``mvr`` (DESIGN.md §9.3). Everything that can
    be checked is checked before the run directory exists or any client is built: config, prepared data, query images
    and the indexes (``ConfigError``, ``PreparedDataError`` or ``IndexIntegrityError``). An open-weight variant's model
    is loaded through ``load`` (DESIGN.md §4.8) after the cheaper checks and before its index is found.
    """
    if smoke and query_set != SMOKE_QUERY_SET:
        raise ConfigError(f"a smoke run always uses the {SMOKE_QUERY_SET} smoke queries, not {query_set!r}")
    return _plan(config, SMOKE if smoke else MEASURED, query_set, gallery, variants, load=load)


def differing_sections(config: Config, stored: Mapping[str, Any]) -> list[str]:
    """The top-level sections of the resolved config that differ from the ``config`` of a ``run_config_{ts}.json``."""
    current = config.snapshot()
    return sorted(
        section
        for section in {*current, *stored}
        if canonical_json(current.get(section)) != canonical_json(stored.get(section))
    )


def prompt_sha256_of(config: Config) -> str:
    """The SHA-256 of the VLM prompt file, as every run records and checks it (DESIGN.md §5.7, §9.6)."""
    return hashlib.sha256(config.models.vlm.prompt_file.read_bytes()).hexdigest()


def stored_run_config(config: Config, run_id: str) -> dict[str, Any]:
    """The parsed ``run_config_{ts}.json`` of run ``run_id``; ``ConfigError`` when there is no such run."""
    run_dir = config.paths.runs_dir / run_id
    if not run_dir.is_dir():
        raise ConfigError(f"there is no run {run_id!r} in {config.paths.runs_dir}")
    return run_config_json(run_dir)


def plan_resume(config: Config, run_id: str, *, load: VariantLoader = load_variant) -> RunPlan:
    """Plan the continuation of run ``run_id`` (DESIGN.md §5.7).

    Aborts with a ``ConfigError`` unless the resolved config (and the prompt), the ``index_meta.json`` hashes and the
    query-set file hash equal those in the run's ``run_config_{ts}.json``; query set, gallery and variants come from
    that file, and, once the open-weight models are loaded, their resolved revisions and device equal ``resolved_models``. The plan skips the queries already in ``progress.jsonl`` (a partial final line is dropped with a warning
    and its query runs again), keeps the seeded order, opens the next session and warms up again (measured runs only).
    Nothing is written until :func:`execute`.
    """
    run_dir = config.paths.runs_dir / run_id
    stored = stored_run_config(config, run_id)
    if stored["run_mode"] not in _MODES:
        raise ConfigError(f"run {run_id} is a {stored['run_mode']} run; only measured and smoke runs can be resumed")
    mode = _MODES[stored["run_mode"]]
    if differing := differing_sections(config, stored["config"]):
        raise ConfigError(f"the config differs from the one run {run_id} started with in: {', '.join(differing)}")
    prompt_sha256 = prompt_sha256_of(config)
    if prompt_sha256 != stored["prompt"]["sha256"]:
        raise ConfigError(f"the prompt file {config.models.vlm.prompt_file} differs from the one run {run_id} started with")
    prepared = prepared_path(config.paths.data_dir)
    if file_sha256(prepared / queries_name(stored["query_set"])) != stored["query_set_sha256"]:
        raise ConfigError(f"{queries_name(stored['query_set'])} differs from the one run {run_id} started with")
    lines, size = read_progress_and_size(run_dir / PROGRESS_NAME)
    plan = _plan(
        config,
        mode,
        stored["query_set"],
        stored["gallery"],
        stored["variants"],
        done=frozenset(line["query_id"] for line in lines if line["phase"] != PHASE_WARMUP),
        resume=Resume(run_dir, 1 + max((line["session"] for line in lines), default=FIRST_SESSION), size),
        load=load,
        resolved_models=stored["resolved_models"],
    )
    if plan.indexes.records != stored["indexes"]:
        raise ConfigError(f"the indexes differ from the ones run {run_id} started with (index_meta.json hashes)")
    return plan


# --- the pass ------------------------------------------------------------------------------------


def _open_run(plan: RunPlan, started: datetime, environment: Callable[[], Mapping[str, Any]]) -> tuple[Path, str, int]:
    """Create the run directory and its ``run_config_{ts}.json``, or reopen the one being resumed (:func:`open_run`)."""
    config, mode = plan.config, plan.mode
    return open_run(
        config,
        run_mode=mode.run_mode,
        is_smoke=mode.is_smoke,
        cache_mode=mode.cache_mode,
        started=started,
        environment=lambda: {**environment(), **_gpu_of(plan)},
        resume=plan.resume,
        items={
            "query_set": plan.query_set,
            "gallery": plan.gallery,
            "variants": list(plan.variants),
            "prompt": {"file": str(config.models.vlm.prompt_file), "sha256": plan.prompt_sha256},
            "rerank_billing_unit": rerank_billing_unit(config),
            "indexes": plan.indexes.records,
            "resolved_models": {variant: loaded.resolved.record() for variant, loaded in plan.variant_models.items()},
            "dataset_checksums": plan.source_checksums,
            "query_set_sha256": plan.query_set_sha256,
            "variability_of": None,
        },
    )


def _gpu_of(plan: RunPlan) -> dict[str, Any]:
    """``{"gpu": ...}`` when an open-weight variant is active: its device, type, driver, CUDA, torch and dtype (DESIGN.md §4.6)."""
    for variant in VARIANT_IDS:
        if variant in plan.variant_models:
            return {"gpu": dict(plan.variant_models[variant].gpu)}
    return {}


class RunDirectoryExistsError(ConfigError):
    """A new run's ID (its start second) names a run directory that already exists (DESIGN.md §5.7)."""


def require_free_run_dir(config: Config, started: datetime) -> None:
    """``RunDirectoryExistsError`` naming the existing directory when a run started at ``started`` has an ID already taken.

    Run IDs have a resolution of one second, so a second run started in the same second would otherwise write into the
    first one's directory; the command checks this before it builds any client.
    """
    run_dir = config.paths.runs_dir / timestamp_of(started)
    if run_dir.exists():
        raise RunDirectoryExistsError(f"{run_dir} already exists: a run started in the same second has that ID; start this one again in a second")


def open_run(
    config: Config,
    *,
    run_mode: str,
    is_smoke: bool,
    cache_mode: CacheMode,
    started: datetime,
    environment: Callable[[], Mapping[str, Any]],
    resume: Resume | None,
    items: Mapping[str, Any],
) -> tuple[Path, str, int]:
    """Create ``runs/<run_id>/`` and its ``run_config_{ts}.json``, or reopen the run being resumed (DESIGN.md §5.7).

    ``items`` are the entries of the run config that depend on the run (query set, gallery, variants, prompt, rerank
    billing unit, indexes, dataset checksums, query-set hash, ``variability_of``); the rest is the same for every mode.
    Returns the run directory, the run ID and the session number.

    A resumed run is not materialised until its pass ends: ``materialized`` goes back to false, so nothing mistakes
    the CSVs of an earlier partial materialisation for the finished run.
    """
    if resume is not None:
        _, timestamp = find_run_config(resume.run_dir)
        repair_progress(resume.run_dir / PROGRESS_NAME, resume.progress_size)
        update_run_config(resume.run_dir, timestamp, {"materialized": False})
        return resume.run_dir, resume.run_dir.name, resume.session
    require_free_run_dir(config, started)
    run_id = timestamp_of(started)
    run_dir = config.paths.runs_dir / run_id
    run_dir.mkdir(parents=True)
    write_run_config(
        config,
        run_id,
        run_dir,
        extra={
            "run_id": run_id,
            "run_mode": run_mode,
            "is_smoke": is_smoke,
            "materialized": False,
            "resolved_models": {},
            "embedding_dimension": output_dimension_of(config.models.embed),
            "faiss_threads": config.search.faiss_threads,
            "cache": {"file": str(config.paths.cache_file), "mode": cache_mode.value},
            "replay_of": None,
            "estimate_eligible": None,
            **items,
            **environment(),
        },
    )  # fmt: skip
    return run_dir, run_id, FIRST_SESSION


def execute(
    plan: RunPlan,
    *,
    make_clients: ClientFactory,
    now: Callable[[], datetime],
    environment: Callable[[], Mapping[str, Any]] = describe_environment,
) -> RunResult:
    """Run ``plan``: the pass over its queries, then :func:`materialize` (DESIGN.md §5.3, §5.7).

    The client factory is called with the cache mode of the run mode (``write_only`` for the measured pass, whatever
    the caller does, ``read_write`` for a smoke run). A smoke run stops after the first query with an ``empty_output``
    failure; the :class:`RunResult` says so and exits non-zero. A measured pass keeps going above the failure limit;
    the result says which main systems exceeded ``run.max_failure_rate`` (DESIGN.md §5.6).

    Raises :class:`ProxyCacheHitError` when the proxy answers a measured request from its cache (``progress.jsonl``
    and ``run_config_{ts}.json`` stay; nothing is materialised).
    """
    config, mode = plan.config, plan.mode
    started = now()
    cache = DiskCache(config.paths.cache_file)
    stopped_by: str | None = None
    try:
        clients = make_clients(cache, mode.cache_mode)
        clients = replace(
            clients,
            variant_embedders={**make_variant_embedders(plan.variant_models, cache, mode.cache_mode), **clients.variant_embedders},
        )
        pipelines = _build_pipelines(config, clients, plan.variants, plan.indexes, plan.doc_texts)
        apply_faiss_threads(config.search.faiss_threads)  # after every model is loaded (DESIGN.md §5.3)
        run_dir, run_id, session = _open_run(plan, started, environment)
        logger.info(
            "%s run %s, session %d: %d warm-up and %d queries to run, variants %s",
            mode.run_mode, run_id, session, len(plan.warmup), len(plan.queries), list(plan.variants),
        )  # fmt: skip
        with ProgressLog(run_dir / PROGRESS_NAME) as log:
            current = _Pass(config, mode, pipelines, log, per_query_header(plan.variants), now, session)
            for row, image in plan.warmup:
                current.warm_up(row, image)
            for number, (row, image) in enumerate(plan.queries, start=1):
                calls = current.measure(row, image)
                if mode.is_smoke and any(call["error_code"] == ERROR_EMPTY_OUTPUT for call in calls):
                    stopped_by = ERROR_EMPTY_OUTPUT
                    logger.error(
                        "smoke run %s stopped after query %s: the VLM stopped at max_tokens without visible text "
                        "(empty_output). Fix the VLM settings (max_tokens, reasoning budget, DESIGN.md §2 item 9) and "
                        "run the smoke run again",
                        run_id, row.query_id,
                    )  # fmt: skip
                    break
                if number % LOG_EVERY == 0 or number == len(plan.queries):
                    logger.info("run %s: %d of %d queries done", run_id, number, len(plan.queries))
    finally:
        cache.close()
    return finish(config, run_dir, stopped_by)


def finish(config: Config, run_dir: Path, stopped_by: str | None = None) -> RunResult:
    """Materialise the run in ``run_dir`` and apply the failure limit, which a smoke run is exempt from (DESIGN.md §5.6).

    The end of a pass, and what ``bench run --materialize`` does for a run that was killed.
    """
    done = materialize(run_dir)
    run_id = run_dir.name
    mode = _MODES[run_config_json(run_dir)["run_mode"]]
    rates = {system: (done.failures[system] / done.n_queries if done.n_queries else 0.0) for system in SYSTEM_IDS}
    exceeded = (
        ()
        if mode.is_smoke
        else tuple(system for system in SYSTEM_IDS if rates[system] > config.run.max_failure_rate)
    )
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
    return RunResult(run_dir, run_id, done.n_queries, rates, exceeded, stopped_by)


# --- materialisation -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Materialization:
    """What :func:`materialize` found: the completed measured queries and the failures per main system."""

    n_queries: int
    failures: Mapping[str, int]


def vector_keys(variants: Sequence[str]) -> list[str]:
    """The ``progress.jsonl`` vector keys of a run, main systems first (DESIGN.md §10.4)."""
    keys = ["caption", "image"]
    for variant in variants:
        if variant == A_LARGE:
            keys.append(variant_vector_key("caption", variant))
        elif variant == A_R_FAST:
            pass  # only reranks: no vector of its own
        elif variant in OPEN_WEIGHT_VARIANTS:
            keys.append(variant_vector_key("image", variant))
        else:
            raise ValueError(f"variant {variant!r} has no vector array in this run")
    return keys


def array_name(key: str) -> str:
    """``caption`` becomes ``caption_vectors``, ``caption__a-large`` ``caption_vectors__a-large`` (DESIGN.md §10.4)."""
    name, separator, variant = key.partition("__")
    return f"{name}_vectors{separator}{variant}"


def vector_dimensions(config_json: Mapping[str, Any], keys: Sequence[str]) -> dict[str, int]:
    """The vector length of each key: the embedding dimension, or an open-weight variant's own from ``resolved_models``."""
    dimensions: dict[str, int] = {}
    for key in keys:
        _, _, variant = key.partition("__")
        dimensions[key] = (
            config_json["resolved_models"][variant]["dimension"]
            if variant in OPEN_WEIGHT_VARIANTS
            else config_json["embedding_dimension"]
        )
    return dimensions


def _vector_arrays(
    measured: Sequence[Mapping[str, Any]], keys: Sequence[str], dimensions: Mapping[str, int]
) -> dict[str, np.ndarray]:
    """One 2D float32 array per vector key, a row per measured query, all NaN where no vector was produced."""
    arrays: dict[str, np.ndarray] = {}
    for key in keys:
        dimension = dimensions[key]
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
        arrays[array_name(key)] = matrix
    return arrays


def _host_of(call: Mapping[str, Any], config_json: Mapping[str, Any]) -> str:
    """The API host a call went to, from the base URL in the run config."""
    match call["call"]:
        case "vlm":
            config = config_json["config"]
            block = config["variants"][A_LARGE]["vlm"] if call["system"] == A_LARGE else config["models"]["vlm"]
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
    return {
        "n_queries": len(measured),
        "failures": sum(
            1 for r in records if r["a_error"] is not None or r["r_error"] is not None or r["q_error"] is not None
        ),
        "refusals": sum(1 for r in records if r["a_refused"] is True),
        "retries": retries(measured),
        **call_diagnostics(lines, config_json),
    }


def retries(measured: Sequence[Mapping[str, Any]]) -> int:
    """``attempts - 1`` summed over the API calls of the ``measured`` lines (DESIGN.md §5.7)."""
    return sum(call["attempts"] - 1 for line in measured for call in line["calls"] if call["attempts"] is not None)


def call_diagnostics(lines: Sequence[Mapping[str, Any]], config_json: Mapping[str, Any]) -> dict[str, Any]:
    """The diagnostics that come from the calls of every line: ``cache``, ``connections``, ``sessions``, ``warmup_calls``."""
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
        "cache": cache,
        "connections": connections,
        "sessions": sessions,
        "warmup_calls": sum(1 for call in calls if call["phase"] == PHASE_WARMUP),
    }


def _copied_calls(run_dir: Path, config_json: Mapping[str, Any]) -> bytes:
    """The calls file of the run a replay replays, to be copied byte for byte ahead of the replay's own calls
    (DESIGN.md §5.9). The source run is the replay's sibling directory ``replay_of``."""
    source = run_dir.parent / config_json["replay_of"]
    path, _ = find_artifact(source, "calls")
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        raise ProgressLogError(f"{path} does not end with a newline: it is not a complete calls file")
    return data


def _estimate_eligible(
    lines: Sequence[Mapping[str, Any]], measured: Sequence[Mapping[str, Any]], n_smoke: int
) -> bool:
    """Whether a smoke run can feed the budget guard (DESIGN.md §9.6).

    Every one of the ``n_smoke`` smoke queries must have completed (a killed run materialised part-way is not
    eligible). Any call error (``empty_output`` included) makes it ineligible, and so does a run with nothing to average: no
    query, or every query refused. A refusal alone does not (refused queries are left out of the averages).
    """
    if len({line["query_id"] for line in measured}) != n_smoke:
        return False
    if any(call["error_code"] is not None for line in lines for call in line["calls"]):
        return False
    return any(line["record"]["a_refused"] is not True for line in measured)


def run_config_json(run_dir: Path) -> dict[str, Any]:
    """The parsed ``run_config_{ts}.json`` of ``run_dir``."""
    path, _ = find_run_config(run_dir)
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded



def materialize(run_dir: Path) -> Materialization:
    """Write the CSVs, calls and vectors of ``run_dir`` from its ``progress.jsonl`` and add the diagnostics.

    Writes ``per_query_{ts}.csv``, ``result_{ts}.csv``, ``calls_{ts}.jsonl`` and ``query_vectors_{ts}.npz`` (each to a
    temporary name, then renamed), then sets ``materialized`` and the diagnostics in ``run_config_{ts}.json``
    (DESIGN.md §5.7). Warm-up lines contribute only their calls. A replay run (``bench replay``) is materialised the same
    way, except for its calls: ``calls_{ts}.jsonl`` is the source run's calls file copied byte for byte, followed by the
    replay's own ``replay_fill`` calls from its ``progress.jsonl``, and ``diagnostics.n_copied_calls`` counts the copied
    lines; its diagnostics cover its own calls only (DESIGN.md §5.9, §10.4). It needs only ``progress.jsonl`` and
    ``run_config_{ts}.json``, plus, for a replay, the source run's ``calls_{ts}.jsonl``, so it also serves a run that was
    killed mid-pass, and running it again gives the same files. A partial final line of the
    log is dropped with a warning; an unparseable earlier one is a :class:`ProgressLogError`.
    """
    config_path, timestamp = find_run_config(run_dir)
    progress_path = run_dir / PROGRESS_NAME
    if not progress_path.is_file():
        raise FileNotFoundError(f"{progress_path} does not exist: there is nothing to materialise")
    config_json = json.loads(config_path.read_text(encoding="utf-8"))
    run_mode = config_json["run_mode"]
    is_replay = run_mode == RUN_MODE_REPLAY
    if run_mode not in _MODES and not is_replay:
        raise ValueError(f"cannot materialise a {run_mode} run; expected one of {(*_MODES, RUN_MODE_REPLAY)}")
    # A replay's lines keep the phase of the run it replays (DESIGN.md §5.9); its calls add ``replay_fill`` rows.
    is_smoke = config_json["is_smoke"] if is_replay else _MODES[run_mode].is_smoke
    phase = PHASE_SMOKE if is_smoke else PHASE_MEASURED
    lines = read_progress(progress_path)
    for line in lines:
        if line["phase"] not in (PHASE_WARMUP, phase):
            raise ProgressLogError(f"query {line['query_id']}: unknown phase {line['phase']!r} in a {run_mode} run")
    measured = [line for line in lines if line["phase"] == phase]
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
    copied = _copied_calls(run_dir, config_json) if is_replay else b""
    write_calls_jsonl([call for line in lines for call in line["calls"]], timestamp, run_dir, copied=copied)
    keys = vector_keys(variants)
    arrays = _vector_arrays(measured, keys, vector_dimensions(config_json, keys))
    write_query_vectors_npz([line["query_id"] for line in measured], arrays, timestamp, run_dir)
    diagnostics = _diagnostics(lines, measured, config_json)  # a replay's lines hold its own fill-in calls only
    if is_replay:
        diagnostics["n_copied_calls"] = copied.count(b"\n")
    updates: dict[str, Any] = {"materialized": True, "diagnostics": diagnostics}
    if run_mode == RUN_MODE_SMOKE:
        updates["estimate_eligible"] = _estimate_eligible(lines, measured, config_json["config"]["dataset"]["reserved_groups"]["smoke"])
    update_run_config(run_dir, timestamp, updates)

    failures = {system: sum(1 for line in measured if is_miss_without_result(line["record"], system)) for system in SYSTEM_IDS}
    return Materialization(len(measured), failures)
