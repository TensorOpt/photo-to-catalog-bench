"""``bench run --variability``: how stable A's captions and results are across repeated calls (DESIGN.md §5.7, §5.8, §5.9, §9.3, §9.6, §10.4).

A seeded subset of the measured queries of a finished run is captioned ``run.variability.repeats`` times with that run's
VLM settings and searched as in A (caption, caption embedding, text search, no rerank). The calls are live and paid and
the cache runs ``write_only`` (:data:`VARIABILITY_CACHE_MODE`); ``repeat_index`` is part of each caption's cache key
(DESIGN.md §5.9), so the repeats of one image keep one entry each. Each (query, repeat) pair is one line of
``progress.jsonl``; a resume skips the pairs already there. The run writes ``run_config_{ts}.json``, ``progress.jsonl``,
``variability_{ts}.csv``, ``result_{ts}.csv`` (systems ``A-rep0``, ``A-rep1`` ...) and ``calls_{ts}.jsonl``, and no
per-query file and no query vectors: it has no image pipeline and no single pass.

- :func:`plan_variability` and :func:`plan_variability_resume` check everything before the first paid call and
  return a :class:`VariabilityPlan`, which the command prices against the budget guard before it executes.
- :func:`execute_variability` runs the pairs and materialises; :func:`finish_variability` is also what
  ``bench run --materialize`` does for a killed variability run.
- The variability calls stay out of the source run's files: ``bench analyze`` reports their spend separately.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from benchmark.common.cache import CacheMode, DiskCache
from benchmark.common.determinism import canonical_json, derive_rng
from benchmark.common.logging_setup import get_logger
from benchmark.common.models import ImageQuery, RankedResult, ScoredDoc
from benchmark.config import (
    Config,
    ConfigError,
    require_output_dimension,
    require_vlm_pinned,
)
from benchmark.datasets.layout import prepared_path
from benchmark.datasets.prepared import (
    QueryRow,
    load_query_image,
    read_prepare_meta,
    read_queries,
)
from benchmark.index import INDEX_TEXT, LoadedIndex, file_sha256, load_recorded_index
from benchmark.io_csv import (
    INDEX_META_NAME,
    PHASE_VARIABILITY,
    ROLE_MEASURED,
    RUN_MODE_MEASURED,
    RUN_MODE_REPLAY,
    RUN_MODE_VARIABILITY,
    artifact_name,
    find_run_config,
    queries_name,
    read_per_query_csv,
    repeat_system_id,
    update_run_config,
    write_calls_jsonl,
    write_results_csv,
    write_variability_csv,
)
from benchmark.pipelines import CaptionPipeline
from benchmark.runner import (
    FIRST_SESSION,
    LOG_EVERY,
    PROGRESS_NAME,
    ClientFactory,
    ProgressLog,
    ProgressLogError,
    Resume,
    RunResult,
    call_diagnostics,
    call_model_id,
    call_row,
    check_proxy_hits,
    describe_environment,
    differing_sections,
    open_run,
    progress_line,
    prompt_sha256_of,
    read_progress,
    read_progress_and_size,
    retries,
    stamp,
    stored_run_config,
)
from benchmark.search import ExactSearcher, apply_faiss_threads, assert_faiss_threads

logger = get_logger(__name__)

#: ``derive_rng`` purpose of the seeded subset of queries, with the source run's ID (DESIGN.md §3, §5.8).
PURPOSE_VARIABILITY_SAMPLE = "variability_sample"
#: The one cache mode of a variability run: every repeat must be a live call (DESIGN.md §5.9).
VARIABILITY_CACHE_MODE = CacheMode.WRITE_ONLY


@dataclass(frozen=True)
class VariabilityPlan:
    """A checked variability run that has not started: everything :func:`execute_variability` needs, verified without a paid call.

    ``pairs`` are the (query image, repeat) pairs still to run, queries in their seeded order and each query's repeats
    in order (all of them, or the rest of a resumed run); ``n_queries`` is the size of the whole sample (clamped to the
    source run's number of queries). The command prices ``pairs`` against the source run's usage before it executes.
    """

    config: Config
    source_run_id: str
    source_dir: Path
    query_set: str
    gallery: str
    n_queries: int
    repeats: int
    pairs: tuple[tuple[ImageQuery, int], ...]
    index: LoadedIndex
    index_records: list[dict[str, str]]
    source_checksums: Mapping[str, Any]
    query_set_sha256: str
    prompt_sha256: str
    rerank_billing_unit: str | None
    resume: Resume | None = None


# --- planning ------------------------------------------------------------------------------------


def _source_run(config: Config, source_run_id: str) -> tuple[Path, dict[str, Any]]:
    """The directory and ``run_config_{ts}.json`` of the run to repeat: a materialised, non-smoke measured or replay run."""
    stored = stored_run_config(config, source_run_id)
    mode = stored["run_mode"]
    if mode == RUN_MODE_VARIABILITY:
        raise ConfigError(f"run {source_run_id} is a variability run: give the measured run it was made from")
    if stored["is_smoke"] or mode not in (RUN_MODE_MEASURED, RUN_MODE_REPLAY):
        raise ConfigError(f"run {source_run_id} is a {'smoke' if stored['is_smoke'] else mode} run: caption variability takes a measured run")
    if stored.get("materialized") is not True:
        raise ConfigError(f"run {source_run_id} is not materialised: run `bench run --materialize {source_run_id}` first")
    return config.paths.runs_dir / source_run_id, stored


def _check_settings(config: Config, stored: Mapping[str, Any], source_run_id: str) -> str:
    """``ConfigError`` unless the repeats use what the source run used: the VLM and embedding settings and the prompt.

    Returns the SHA-256 of the prompt file. The repeats measure the stability of that run's captions, and the budget
    guard prices them at its usage (DESIGN.md §5.8, §9.6).
    """
    require_vlm_pinned(config)
    require_output_dimension(config)
    snapshot = config.snapshot()["models"]
    for key in ("vlm", "embed"):
        if canonical_json(snapshot[key]) != canonical_json(stored["config"]["models"][key]):
            raise ConfigError(f"models.{key} differs from the one run {source_run_id} used: the repeats must use its settings")
    prompt_sha256 = prompt_sha256_of(config)
    if prompt_sha256 != stored["prompt"]["sha256"]:
        raise ConfigError(f"the prompt file {config.models.vlm.prompt_file} differs from the one run {source_run_id} used")
    return prompt_sha256


def _text_index(stored: Mapping[str, Any], source_run_id: str) -> tuple[LoadedIndex, dict[str, str]]:
    """The text index the source run searched, loaded from its recorded directory through the checked loader (DESIGN.md §4.8).

    The image index is never read: the run has no image pipeline.
    """
    for record in stored["indexes"]:
        directory = Path(record["directory"])
        if json.loads((directory / INDEX_META_NAME).read_text(encoding="utf-8"))["index"] == INDEX_TEXT:
            return load_recorded_index(directory, record["index_meta_sha256"]), dict(record)
    raise ConfigError(f"run {source_run_id} recorded no text index")


def _sample(config: Config, prepared: Path, source_dir: Path, stored: Mapping[str, Any], source_run_id: str) -> list[QueryRow]:
    """The sampled queries in run order (DESIGN.md §5.8): the first ``n`` of one seeded permutation of the source run's
    queries sorted by ``query_id``, ``n`` clamped to their number."""
    query_file = prepared / queries_name(stored["query_set"])
    if file_sha256(query_file) != stored["query_set_sha256"]:
        raise ConfigError(f"{query_file.name} differs from the one run {source_run_id} used")
    _, timestamp = find_run_config(source_dir)
    try:
        records = read_per_query_csv(source_dir / artifact_name("per_query", timestamp), stored["variants"])
    except FileNotFoundError as exc:
        raise ConfigError(f"run {source_run_id} lacks {exc.filename}: it is not a materialised run") from exc
    ids = sorted(record["query_id"] for record in records)
    rows = {row.query_id: row for row in read_queries(prepared, stored["query_set"], ROLE_MEASURED)}
    if unknown := [query_id for query_id in ids if query_id not in rows]:
        raise ConfigError(f"query {unknown[0]} of run {source_run_id} is not a measured query of {query_file.name}")
    size = min(config.run.variability.n_queries, len(ids))
    order = derive_rng(config.seed, PURPOSE_VARIABILITY_SAMPLE, source_run_id).permutation(len(ids))
    return [rows[ids[int(i)]] for i in order[:size]]


def _plan(
    config: Config,
    source_run_id: str,
    *,
    done: frozenset[tuple[str, int]] = frozenset(),
    resume: Resume | None = None,
) -> VariabilityPlan:
    """Check everything that can be checked before the first paid call (DESIGN.md §9.6) and load the run.

    ``done`` are the (query, repeat) pairs already logged (a resume); they are left out of the plan, which keeps the order.
    """
    source_dir, stored = _source_run(config, source_run_id)
    prompt_sha256 = _check_settings(config, stored, source_run_id)
    prepared = prepared_path(config.paths.data_dir)
    meta = read_prepare_meta(prepared)
    sampled = _sample(config, prepared, source_dir, stored, source_run_id)
    index, record = _text_index(stored, source_run_id)
    repeats = config.run.variability.repeats
    images = {row.query_id: load_query_image(prepared, row) for row in sampled}
    pairs = tuple(
        (images[row.query_id], repeat)
        for row in sampled
        for repeat in range(repeats)
        if (row.query_id, repeat) not in done
    )
    return VariabilityPlan(
        config=config,
        source_run_id=source_run_id,
        source_dir=source_dir,
        query_set=stored["query_set"],
        gallery=stored["gallery"],
        n_queries=len(sampled),
        repeats=repeats,
        pairs=pairs,
        index=index,
        index_records=[record],
        source_checksums=meta["source_checksums"],
        query_set_sha256=stored["query_set_sha256"],
        prompt_sha256=prompt_sha256,
        rerank_billing_unit=stored["rerank_billing_unit"],
        resume=resume,
    )


def plan_variability(config: Config, source_run_id: str) -> VariabilityPlan:
    """Plan a new variability run of run ``source_run_id`` (DESIGN.md §5.8).

    ``ConfigError`` for a source that is not a materialised measured run, settings that differ from the source's or an
    unpinned VLM; ``PreparedDataError`` or ``IndexIntegrityError`` for the data or index it needs. Nothing is written.
    """
    return _plan(config, source_run_id)


def plan_variability_resume(config: Config, run_id: str) -> VariabilityPlan:
    """Plan the continuation of variability run ``run_id`` at its next (query, repeat) pair (DESIGN.md §5.7).

    Aborts with a ``ConfigError`` unless the resolved config, the prompt, the query-set hash and the index hash equal those
    in the run's ``run_config_{ts}.json``. A partial final line of ``progress.jsonl`` is dropped with a warning and its
    pair runs again; the next session number is opened. Nothing is written until :func:`execute_variability`.
    """
    stored = stored_run_config(config, run_id)
    if stored["run_mode"] != RUN_MODE_VARIABILITY:
        raise ConfigError(f"run {run_id} is a {stored['run_mode']} run, not a variability run")
    if differing := differing_sections(config, stored["config"]):
        raise ConfigError(f"the config differs from the one run {run_id} started with in: {', '.join(differing)}")
    run_dir = config.paths.runs_dir / run_id
    lines, size = read_progress_and_size(run_dir / PROGRESS_NAME)
    if wrong := next((line for line in lines if line["phase"] != PHASE_VARIABILITY), None):
        raise ProgressLogError(f"query {wrong['query_id']}: phase {wrong['phase']!r} in a variability run")
    session = 1 + max((line["session"] for line in lines), default=FIRST_SESSION)
    plan = _plan(
        config,
        stored["variability_of"],
        done=frozenset((line["query_id"], line["repeat"]) for line in lines),
        resume=Resume(run_dir, session, size),
    )
    if plan.prompt_sha256 != stored["prompt"]["sha256"]:
        raise ConfigError(f"the prompt file differs from the one run {run_id} started with")
    if plan.query_set_sha256 != stored["query_set_sha256"] or plan.index_records != stored["indexes"]:
        raise ConfigError(f"the query set or the index differs from the one run {run_id} started with")
    return plan


# --- the pass ------------------------------------------------------------------------------------


def execute_variability(
    plan: VariabilityPlan,
    *,
    make_clients: ClientFactory,
    now: Callable[[], datetime],
    environment: Callable[[], Mapping[str, Any]] = describe_environment,
) -> RunResult:
    """Run ``plan``: every (query, repeat) pair, then :func:`finish_variability` (DESIGN.md §5.8).

    The client factory is called with ``write_only``, whatever the caller does. Failures and refusals are rows of
    ``variability_{ts}.csv`` and never stop the run. Raises :class:`~benchmark.runner.ProxyCacheHitError` when the proxy
    answers a request from its cache (identical repeats would then say nothing about the model; ``progress.jsonl`` and
    ``run_config_{ts}.json`` stay and nothing is materialised).
    """
    config = plan.config
    started = now()
    cache = DiskCache(config.paths.cache_file)
    try:
        clients = make_clients(cache, VARIABILITY_CACHE_MODE)
        if clients.repeat_captioner is None:
            raise ValueError("the client factory made no repeat captioner")
        searcher = ExactSearcher(plan.index.index, plan.index.entry_ids, overfetch=config.search.overfetch)
        pipelines = [
            CaptionPipeline.repeat(
                repeat,
                captioner=clients.repeat_captioner(repeat),
                embedder=clients.text_embedder,
                searcher=searcher,
                seed=config.seed,
                top_k=config.search.top_k,
            )
            for repeat in range(plan.repeats)
        ]
        apply_faiss_threads(config.search.faiss_threads)  # after every model is loaded (DESIGN.md §5.3)
        run_dir, run_id, session = open_run(
            config,
            run_mode=RUN_MODE_VARIABILITY,
            is_smoke=False,
            cache_mode=VARIABILITY_CACHE_MODE,
            started=started,
            environment=environment,
            resume=plan.resume,
            items={
                "query_set": plan.query_set,
                "gallery": plan.gallery,
                "variants": [],
                "prompt": {"file": str(config.models.vlm.prompt_file), "sha256": plan.prompt_sha256},
                "rerank_billing_unit": plan.rerank_billing_unit,
                "indexes": plan.index_records,
                "dataset_checksums": plan.source_checksums,
                "query_set_sha256": plan.query_set_sha256,
                "variability_of": plan.source_run_id,
            },
        )  # fmt: skip
        logger.info(
            "variability run %s of run %s, session %d: %d queries x %d repeats, %d pairs to run",
            run_id, plan.source_run_id, session, plan.n_queries, plan.repeats, len(plan.pairs),
        )  # fmt: skip
        with ProgressLog(run_dir / PROGRESS_NAME) as log:
            for number, (image, repeat) in enumerate(plan.pairs, start=1):
                assert_faiss_threads(config.search.faiss_threads)  # outside every timer (DESIGN.md §5.3)
                outcome = pipelines[repeat].run(image)
                check_proxy_hits(image.query_id, outcome.calls)
                calls = [
                    call_row(
                        stage_call, query_id=image.query_id, session=session, phase=PHASE_VARIABILITY,
                        model_id=call_model_id(config, stage_call),
                    )
                    for stage_call in outcome.calls
                ]  # fmt: skip
                fields = outcome.fields
                record = {
                    "query_id": image.query_id,
                    "repeat": repeat,
                    "caption": fields["a_caption"],
                    "caption_truncated": fields["a_caption_truncated"],
                    "refused": fields["a_refused"],
                    "error": fields["a_error"],
                }
                log.append(
                    progress_line(
                        image.query_id, phase=PHASE_VARIABILITY, session=session, completed_at=stamp(now()), calls=calls,
                        record=record, rankings=outcome.rankings, vectors=outcome.vectors, repeat=repeat,
                    )
                )  # fmt: skip
                if number % LOG_EVERY == 0 or number == len(plan.pairs):
                    logger.info("variability run %s: %d of %d pairs done", run_id, number, len(plan.pairs))
    finally:
        cache.close()
    return finish_variability(run_dir)


def finish_variability(run_dir: Path) -> RunResult:
    """Materialise the variability run in ``run_dir``; the end of a pass, and what ``bench run --materialize`` does for a
    killed one (DESIGN.md §5.7). No failure limit applies to a variability run (the result's exit code is 0)."""
    n_queries = materialize_variability(run_dir)
    logger.info("variability run %s: materialised, %d queries", run_dir.name, n_queries)
    return RunResult(run_dir, run_dir.name, n_queries, {}, ())


def materialize_variability(run_dir: Path) -> int:
    """Write ``variability_{ts}.csv``, ``result_{ts}.csv`` and ``calls_{ts}.jsonl`` from ``progress.jsonl`` and add the diagnostics.

    Each file goes to a temporary name and is renamed; ``run_config_{ts}.json`` then gets ``materialized`` and the diagnostics
    (``n_queries`` counts the sampled queries with at least one line; ``failures`` and ``refusals`` count (query, repeat)
    pairs). A partial final line is dropped with a warning; an unparseable earlier one is a
    :class:`~benchmark.runner.ProgressLogError`. Returns the number of queries.
    """
    config_path, timestamp = find_run_config(run_dir)
    progress_path = run_dir / PROGRESS_NAME
    if not progress_path.is_file():
        raise FileNotFoundError(f"{progress_path} does not exist: there is nothing to materialise")
    config_json = json.loads(config_path.read_text(encoding="utf-8"))
    if config_json["run_mode"] != RUN_MODE_VARIABILITY:
        raise ValueError(f"run {run_dir.name} is a {config_json['run_mode']} run, not a variability run")
    lines = read_progress(progress_path)
    for line in lines:
        if line["phase"] != PHASE_VARIABILITY:
            raise ProgressLogError(f"query {line['query_id']}: unknown phase {line['phase']!r} in a variability run")
    records = [line["record"] for line in lines]
    write_variability_csv(records, timestamp, run_dir)
    systems = [repeat_system_id(repeat) for repeat in sorted({line["repeat"] for line in lines})]
    write_results_csv(
        {
            system: [
                RankedResult(line["query_id"], [ScoredDoc(doc_id, score) for doc_id, score in line["rankings"][system]])
                for line in lines
                if system in line["rankings"]
            ]
            for system in systems
        },
        timestamp,
        run_dir,
    )
    write_calls_jsonl([call for line in lines for call in line["calls"]], timestamp, run_dir)
    diagnostics = {
        "n_queries": len({record["query_id"] for record in records}),
        "failures": sum(1 for record in records if record["error"] is not None),
        "refusals": sum(1 for record in records if record["refused"] is True),
        "retries": retries(lines),
        **call_diagnostics(lines, config_json),
    }
    update_run_config(run_dir, timestamp, {"materialized": True, "diagnostics": diagnostics})
    return int(diagnostics["n_queries"])
