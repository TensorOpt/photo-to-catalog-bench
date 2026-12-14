"""``bench analyze``: read a materialised run and write its analysis files (DESIGN.md §9.3, §10.4).

Reads the run directory, ``data/prepared/`` (``groups.csv``, ``products.jsonl``, the run's queries), the
``index_meta.json`` files named in ``run_config_{ts}.json`` and ``prices.yaml``; writes ``metrics_{ts}.csv``,
``comparison_{ts}.csv``, ``latency_comparison_{ts}.csv``, ``analysis_{ts}.json`` and ``summary.json`` into the run
directory and nothing else. It never modifies a file of the run and never calls a model; the computation is
:mod:`benchmark.evaluation.analysis`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from benchmark.common.logging_setup import get_logger
from benchmark.config import (
    OPEN_WEIGHT_VARIANTS,
    Config,
    ConfigError,
    Prices,
    owning_variants,
)
from benchmark.datasets.layout import prepared_path
from benchmark.datasets.prepared import (
    read_groups,
    read_prepare_meta,
    read_products,
    read_queries,
)
from benchmark.evaluation.analysis import (
    AnalysisError,
    AnalysisOutput,
    Flags,
    PreparedInputs,
    RunInputs,
    Settings,
    VariabilityInputs,
    analyze_run,
)
from benchmark.evaluation.variability import check_variability_run
from benchmark.io_csv import (
    CATALOG_SMALL_DIR,
    INDEX_META_NAME,
    ROLE_MEASURED,
    ROLE_SMOKE,
    RUN_MODE_VARIABILITY,
    artifact_name,
    find_run_config,
    read_calls_jsonl,
    read_per_query_csv,
    read_results_csv,
    read_variability_csv,
    write_analysis_json,
    write_comparison_csv,
    write_latency_comparison_csv,
    write_metrics_csv,
    write_summary_json,
)

logger = get_logger(__name__)


def _run_config(run_dir: Path) -> tuple[dict[str, Any], str]:
    """``(run_config_{ts}.json, ts)`` of a run directory; ``ConfigError`` when there is not exactly one."""
    try:
        path, timestamp = find_run_config(run_dir)
    except FileNotFoundError as exc:
        raise ConfigError(str(exc)) from exc
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded, timestamp


def _run_dir(config: Config, run_id: str) -> Path:
    run_dir = config.paths.runs_dir / run_id
    if not run_dir.is_dir():
        raise ConfigError(f"there is no run {run_id!r} in {config.paths.runs_dir}")
    return run_dir


def load_run(config: Config, run_id: str) -> RunInputs:
    """The materialised files of run ``run_id``; ``ConfigError`` for a variability run or one not materialised."""
    run_dir = _run_dir(config, run_id)
    run_config, timestamp = _run_config(run_dir)
    if run_config["run_mode"] == RUN_MODE_VARIABILITY:
        raise ConfigError(f"run {run_id} is a variability run: pass it as --variability-run, not --run")
    if run_config["materialized"] is not True:
        raise ConfigError(f"run {run_id} is not materialised: run `bench run --materialize {run_id}` first")
    try:
        return RunInputs(
            run_config=run_config,
            timestamp=timestamp,
            per_query=read_per_query_csv(run_dir / artifact_name("per_query", timestamp), run_config["variants"]),
            rankings=read_results_csv(run_dir / artifact_name("result", timestamp)),
            calls=read_calls_jsonl(run_dir / artifact_name("calls", timestamp)),
        )
    except FileNotFoundError as exc:
        raise ConfigError(f"run {run_id} lacks {exc.filename}: it is not a materialised run") from exc
    except ValueError as exc:
        raise AnalysisError(str(exc)) from exc


def load_prepared(config: Config, run: RunInputs) -> PreparedInputs:
    """``groups.csv``, ``products.jsonl`` and the run's query paths from ``data/prepared/``."""
    prepared = prepared_path(config.paths.data_dir)
    read_prepare_meta(prepared)  # a prepare that did not finish leaves none
    role = ROLE_SMOKE if run.run_config["is_smoke"] else ROLE_MEASURED
    queries = read_queries(prepared, run.run_config["query_set"], role)
    return PreparedInputs(
        groups=read_groups(prepared),
        products={p.product_id: p for p in read_products(prepared)},
        query_paths={q.query_id: str(prepared / q.query_path) for q in queries},
        catalog_image_dir=str(prepared / CATALOG_SMALL_DIR),
    )


def load_index_metas(run_config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The ``index_meta.json`` of every index the run used, keyed ``text``, ``image`` or ``image__<variant>``.

    The file's SHA-256 must equal the one recorded in the run config (DESIGN.md §5.7); ``ConfigError`` otherwise.
    """
    snapshot = run_config["config"]
    embed_model = snapshot["models"]["embed"]["model_id"]
    active = [v for v in run_config["variants"] if v in OPEN_WEIGHT_VARIANTS]
    metas: dict[str, dict[str, Any]] = {}
    for record in run_config["indexes"]:
        path = Path(record["directory"]) / INDEX_META_NAME
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            raise ConfigError(f"{path} does not exist: the run used index {record['index_id']}") from None
        if hashlib.sha256(data).hexdigest() != record["index_meta_sha256"]:
            raise ConfigError(f"{path} differs from the one run {run_config['run_id']} used (hash mismatch)")
        meta = json.loads(data)
        if meta["index"] == "text":
            key = "text"
        elif meta["model_id"] == embed_model:
            key = "image"
        else:
            owners = owning_variants(snapshot["variants"], active, meta["model_id"])
            if len(owners) != 1:
                raise AnalysisError(
                    f"index {record['index_id']} (model {meta['model_id']}) belongs to {len(owners)} active variants, expected exactly one"
                )
            key = f"image__{owners[0]}"
        if key in metas:
            raise AnalysisError(f"run {run_config['run_id']} lists two indexes for {key}")
        metas[key] = meta
    for variant in active:
        if f"image__{variant}" not in metas:
            raise AnalysisError(f"run {run_config['run_id']} uses {variant} but names no index of its model")
    return metas


def load_variability(config: Config, run: RunInputs, variability_run_id: str) -> VariabilityInputs:
    """A variability run made from ``run`` (DESIGN.md §5.8); ``ConfigError`` for any other run."""
    run_dir = _run_dir(config, variability_run_id)
    var_config, timestamp = _run_config(run_dir)
    check_variability_run(var_config, run.run_config["run_id"])
    if var_config.get("materialized") is not True:
        raise ConfigError(f"variability run {variability_run_id} is not materialised")
    try:
        return VariabilityInputs(
            run_config=var_config,
            rows=read_variability_csv(run_dir / artifact_name("variability", timestamp)),
            rankings=read_results_csv(run_dir / artifact_name("result", timestamp)),
            calls=read_calls_jsonl(run_dir / artifact_name("calls", timestamp)),
        )
    except FileNotFoundError as exc:
        raise ConfigError(f"variability run {variability_run_id} lacks {exc.filename}") from exc
    except ValueError as exc:
        raise AnalysisError(str(exc)) from exc


def write_outputs(output: AnalysisOutput, timestamp: str, run_dir: Path) -> list[Path]:
    """Write the five analysis files into ``run_dir``."""
    return [
        write_metrics_csv(output.metrics, timestamp, run_dir),
        write_comparison_csv(output.comparison, timestamp, run_dir),
        write_latency_comparison_csv(output.latency_comparison, timestamp, run_dir),
        write_analysis_json(output.analysis, timestamp, run_dir),
        write_summary_json(output.summary, run_dir),
    ]


def analyze(
    config: Config,
    prices: Prices,
    run_id: str,
    *,
    variability_run_id: str | None,
    flags: Flags,
) -> list[Path]:
    """Analyse run ``run_id`` and write its files; returns the paths written (DESIGN.md §9.3)."""
    run = load_run(config, run_id)
    prepared = load_prepared(config, run)
    metas = load_index_metas(run.run_config)
    variability = load_variability(config, run, variability_run_id) if variability_run_id else None
    settings = Settings(
        stats=config.stats,
        max_failure_rate=config.run.max_failure_rate,
        examples=config.report.examples,
        top_product_types=config.report.top_product_types,
    )
    output = analyze_run(run, prepared, metas, prices, settings, flags, variability=variability)
    paths = write_outputs(output, run.timestamp, _run_dir(config, run_id))
    logger.info("analysed run %s: %d queries, confirmatory=%s", run_id, len(run.per_query), output.analysis["confirmatory"])
    return paths
