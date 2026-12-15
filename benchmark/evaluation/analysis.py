"""``bench analyze`` core: a materialised run in, metrics, comparisons, costs and ``summary.json`` out (DESIGN.md §5.4, §5.6, §6, §7.1, §10.4).

Everything here is a pure function of in-memory inputs; reading the run, the prepared data, the index metadata and the
prices, and writing the files, is :mod:`benchmark.analyze`. Nothing calls a model.

The one home of the analysis rules: one metrics row per (system, measured query) with failures as misses; latency
eligibility per system chain (:mod:`benchmark.chains`); contrasts, the two Holm families (confirmatory runs
only) and the sensitivity rows; cost per 1,000 queries and actual spend (:mod:`benchmark.evaluation.cost`); power for
the run's own query count; example selection (:mod:`benchmark.evaluation.examples`); caption variability.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from benchmark.chains import (
    EXCLUSION_REASONS,
    VARIANT_BASE,
    chain_of,
    exclusion_reason,
    has_error,
    is_miss_without_result,
    is_refused,
    retry_ok,
)
from benchmark.common.models import Product
from benchmark.config import (
    A_LARGE,
    A_R_FAST,
    ACCURACY_METRICS,
    EXAMPLE_SYSTEMS,
    HIT_METRICS,
    METRIC_SEARCH,
    METRIC_TOTAL,
    METRIC_TOTAL_RETRIES,
    OPEN_WEIGHT_VARIANTS,
    SHARED_IMAGE_CALL_SYSTEM,
    SYSTEM_IDS,
    VARIANT_IDS,
    ConfigError,
    Families,
    Prices,
    ReportExamples,
    StatsConfig,
)
from benchmark.evaluation import cost as costs
from benchmark.evaluation.examples import ExampleError, select_examples
from benchmark.evaluation.metrics import metrics_row
from benchmark.evaluation.stats import (
    Comparator,
    ComparisonResult,
    Contrast,
    LatencyComparisonResult,
    apply_holm_families,
    comparison_row,
    latency_comparison_row,
    mde_by_discordance,
)
from benchmark.evaluation.variability import variability_shares
from benchmark.io_csv import (
    ANALYZED_RUN_MODES,
    PHASE_MEASURED,
    PHASE_SMOKE,
    RUN_MODE_MEASURED,
    RUN_MODE_REPLAY,
)

DESCRIPTIVE_METRICS = (*ACCURACY_METRICS, "hit@100")
COST_METRIC = "cost_per_1000_usd"
#: Calls of a system's own chain, by the ``system`` field of ``calls_{ts}.jsonl`` (DESIGN.md §10.4).
CHAIN_CALL_SYSTEMS: Mapping[str, tuple[str, ...]] = {
    "A": ("A",),
    "A+R": ("A", "A+R"),
    "B": (SHARED_IMAGE_CALL_SYSTEM,),
    "C": (SHARED_IMAGE_CALL_SYSTEM,),
    A_LARGE: (A_LARGE,),
    A_R_FAST: ("A", A_R_FAST),
}
Row = Mapping[str, Any]


class AnalysisError(ValueError):
    """The run files contradict each other or the prepared data; the run cannot be analysed."""


class HighFailureRateError(ConfigError):
    """A main system failed or was refused for more than ``run.max_failure_rate`` of the queries (DESIGN.md §5.6)."""


@dataclass(frozen=True)
class RunInputs:
    """A materialised run: ``run_config_{ts}.json`` (parsed), its timestamp, ``per_query``, rankings and calls."""

    run_config: Mapping[str, Any]
    timestamp: str
    per_query: Sequence[Row]
    rankings: Mapping[str, Mapping[str, Sequence[tuple[str, float]]]]
    calls: Sequence[Row]


@dataclass(frozen=True)
class PreparedInputs:
    """What ``analyze`` reads of ``data/prepared/``: the groups, the products, the query image paths.

    ``query_paths`` and ``catalog_image_dir`` are already joined to the paths ``summary.json`` carries.
    """

    groups: Mapping[str, frozenset[str]]
    products: Mapping[str, Product]
    query_paths: Mapping[str, str]
    catalog_image_dir: str


@dataclass(frozen=True)
class VariabilityInputs:
    """A variability run: its ``run_config_{ts}.json``, ``variability_{ts}.csv`` rows, rankings and calls."""

    run_config: Mapping[str, Any]
    rows: Sequence[Row]
    rankings: Mapping[str, Mapping[str, Sequence[tuple[str, float]]]]
    calls: Sequence[Row]


@dataclass(frozen=True)
class Settings:
    """The parts of ``config.yaml`` the analysis reads."""

    stats: StatsConfig
    max_failure_rate: float
    examples: ReportExamples
    top_product_types: int


@dataclass(frozen=True)
class Flags:
    allow_high_failure_rate: bool
    allow_degenerate: bool


@dataclass(frozen=True)
class AnalysisOutput:
    """The five files ``analyze`` writes, as rows and documents."""

    metrics: list[dict[str, Any]]
    comparison: list[dict[str, Any]]
    latency_comparison: list[dict[str, Any]]
    analysis: dict[str, Any]
    summary: dict[str, Any]


def _finite(value: float | None) -> float | None:
    """``value`` as a float, or ``None`` for a missing or NaN value (``summary.json`` never holds NaN)."""
    if value is None or math.isnan(value):
        return None
    return float(value)


def systems_of(variants: Sequence[str]) -> list[str]:
    """The main systems and the active variants, in the fixed order of DESIGN.md §5.2."""
    unknown = [v for v in variants if v not in VARIANT_IDS]
    if unknown:
        raise AnalysisError(f"unknown variant {unknown[0]!r} in the run config; expected one of {VARIANT_IDS}")
    return [*SYSTEM_IDS, *(v for v in VARIANT_IDS if v in variants)]


def is_confirmatory(run_config: Mapping[str, Any], confirmatory_run: str | None) -> bool:
    """The one pre-registered run (DESIGN.md §6.5).

    A measured MVR run, or a replay of one, on the ``full`` gallery at ``small`` resolution. When ``confirmatory_run``
    (``stats.confirmatory_run`` of the config analyze loads, not of the run's snapshot) is set, the run's own ID or its
    ``replay_of`` must also equal it, so a later run of the same setting is exploratory. ``replay_of`` names the
    immediate source, so a replay of a replay is not followed back and is exploratory.
    """
    resolution = run_config["config"]["defaults"]["catalog_images"]["full"]
    named = confirmatory_run is None or confirmatory_run in (run_config["run_id"], run_config.get("replay_of"))
    return (
        run_config["run_mode"] in (RUN_MODE_MEASURED, RUN_MODE_REPLAY)
        and not run_config["is_smoke"]
        and run_config["query_set"] == "mvr"
        and run_config["gallery"] == "full"
        and resolution == "small"
        and named
    )


# --- accuracy ----------------------------------------------------------------------------------------------


def build_metrics(
    run: RunInputs, prepared: PreparedInputs, systems: Sequence[str]
) -> tuple[list[dict[str, Any]], dict[str, dict[str, dict[str, float]]]]:
    """``metrics_{ts}.csv`` rows and ``system -> query_id -> metric -> value`` (DESIGN.md §6.1, §9.4).

    One row per (system, measured query), systems in the given order, queries by ``query_id``. A failed or refused
    query is scored on an empty ranking, a miss in every metric; the ranking of a system that did not fail must be
    the one in ``result_{ts}.csv``. ``AnalysisError`` for a query without a group or a result that contradicts a failure.
    """
    rows = sorted(run.per_query, key=lambda r: r["query_id"])
    metric_rows: list[dict[str, Any]] = []
    by_system: dict[str, dict[str, dict[str, float]]] = {}
    for system in systems:
        by_system[system] = {}
        for row in rows:
            query_id = row["query_id"]
            relevant = prepared.groups.get(row["group_id"])
            if relevant is None or row["product_id"] not in relevant:
                raise AnalysisError(f"query {query_id}: product {row['product_id']!r} is not in group {row['group_id']!r} of groups.csv")
            listed = run.rankings.get(system, {}).get(query_id, ())
            if is_miss_without_result(row, system):
                if listed:
                    raise AnalysisError(f"query {query_id}: {system} failed or was refused but result_{{ts}}.csv has a ranking for it")
                ranking: list[str] = []
            else:
                ranking = [product_id for product_id, _ in listed]
            try:
                metric_row = metrics_row(system, query_id, ranking, relevant)
            except (TypeError, ValueError) as exc:  # a ranking the metrics refuse: an upstream bug, never scored
                raise AnalysisError(str(exc)) from exc
            metric_rows.append(metric_row)
            by_system[system][query_id] = {m: float(metric_row[m]) for m in DESCRIPTIVE_METRICS}
    return metric_rows, by_system


def failure_rates(rows: Sequence[Row]) -> dict[str, float]:
    """Share of queries that failed or were refused, per main system (DESIGN.md §5.6)."""
    n = len(rows)
    return {s: sum(1 for r in rows if is_miss_without_result(r, s)) / n for s in SYSTEM_IDS}


# --- contrasts ---------------------------------------------------------------------------------------------


def contrast_plan(
    families: Families, exploratory: Sequence[tuple[str, str]], variants: Sequence[str]
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    """``(all contrasts, primary, secondary)`` as (alternative, reference) pairs, each pair once (DESIGN.md §6.5).

    The family contrasts first, then the configured exploratory ones, then for every active variant its contrast
    against the system it modifies and against A (skipped when that is the same contrast).
    """
    ordered: list[tuple[str, str]] = []

    def add(pair: tuple[str, str]) -> None:
        if pair not in ordered:
            ordered.append(pair)

    for pair in (*families.primary.contrasts, *families.secondary.contrasts, *exploratory):
        add(pair)
    for variant in VARIANT_IDS:
        if variant in variants:
            add((variant, VARIANT_BASE[variant]))
            add((variant, "A"))
    return ordered, list(families.primary.contrasts), list(families.secondary.contrasts)


def _is_search_pair(pair: tuple[str, str]) -> bool:
    return set(pair) == {"B", "C"}


def _latency_values(rows: Sequence[Row], system: str) -> dict[str, dict[str, float]]:
    """``query_id -> {metric: ms}`` of ``system``: each metric only for the queries it applies to (DESIGN.md §5.6, §6.3)."""
    chain = chain_of(system)
    values: dict[str, dict[str, float]] = {}
    for row in rows:
        per_query: dict[str, float] = {}
        if exclusion_reason(row, system) is None:
            per_query[METRIC_TOTAL] = float(row[chain.total])
        if retry_ok(row, system):
            per_query[METRIC_TOTAL_RETRIES] = float(row[chain.incl_retries])
        if system in ("B", "C") and row["q_error"] is None and row[chain.stages["search"]] is not None:
            per_query[METRIC_SEARCH] = float(row[chain.stages["search"]])
        values[row["query_id"]] = per_query
    return values


def _discordant(
    metrics: Mapping[str, Mapping[str, Mapping[str, float]]], pair: tuple[str, str], metric: str, qids: Sequence[str]
) -> tuple[int, int]:
    """``(n_10, n_01)``: queries where only the first / only the second system is right on a 0/1 ``metric``."""
    a, b = pair
    n_10 = sum(1 for q in qids if metrics[a][q][metric] > 0.5 and metrics[b][q][metric] < 0.5)
    n_01 = sum(1 for q in qids if metrics[b][q][metric] > 0.5 and metrics[a][q][metric] < 0.5)
    return n_10, n_01


def _accuracy_results(
    comparator: Comparator, metrics: Mapping[str, Mapping[str, Mapping[str, float]]], pairs: Sequence[tuple[str, str]]
) -> list[ComparisonResult]:
    results: list[ComparisonResult] = []
    for a, b in pairs:
        results.extend(comparator.compare({a: metrics[a], b: metrics[b]}, [Contrast(a, b)], ACCURACY_METRICS))
    return results


def _latency_results(
    comparator: Comparator, latency: Mapping[str, Mapping[str, Mapping[str, float]]], pairs: Sequence[tuple[str, str]]
) -> list[LatencyComparisonResult]:
    results: list[LatencyComparisonResult] = []
    for a, b in pairs:
        metrics = (METRIC_SEARCH,) if _is_search_pair((a, b)) else (METRIC_TOTAL, METRIC_TOTAL_RETRIES)
        for metric in metrics:
            results.extend(comparator.compare_latency({a: latency[a], b: latency[b]}, [Contrast(a, b)], metric))
    return results


def _accuracy_entry(
    result: ComparisonResult, metrics: Mapping[str, Mapping[str, Mapping[str, float]]], qids: Sequence[str]
) -> dict[str, Any]:
    entry = _clean(comparison_row(result))
    entry["statistic"] = _finite(result.statistic)
    n_10 = n_01 = None
    if result.metric in HIT_METRICS and result.n_common > 0:
        n_10, n_01 = _discordant(metrics, (result.system_a, result.system_b), result.metric, qids)
    entry["n_10"], entry["n_01"] = n_10, n_01
    return entry


def _latency_entry(result: LatencyComparisonResult) -> dict[str, Any]:
    entry = _clean(latency_comparison_row(result))
    entry["statistic"] = _finite(result.statistic)
    return entry


def _clean(row: Mapping[str, Any]) -> dict[str, Any]:
    """A table row with NaN as ``None`` (``summary.json`` and the analysis file are strict JSON)."""
    return {k: (_finite(v) if isinstance(v, float) else v) for k, v in row.items()}


# --- per-system blocks -------------------------------------------------------------------------------------


def _interval(comparator: Comparator, values: Sequence[float], quantile: float | None) -> dict[str, float | None]:
    """``{value, ci_lo, ci_high}`` of a mean (``quantile`` None) or quantile; all ``None`` for no values."""
    if not values:
        return {"value": None, "ci_lo": None, "ci_high": None}
    ci = comparator.mean_ci(values) if quantile is None else comparator.quantile_ci(values, quantile)
    return {"value": ci.estimate, "ci_lo": ci.ci_lo, "ci_high": ci.ci_high}


def _mean_block(comparator: Comparator, values: Sequence[float]) -> dict[str, float | None]:
    """``{mean, ci_lo, ci_high}`` of an accuracy metric (the keys of DESIGN.md §10.4)."""
    interval = _interval(comparator, values, None)
    return {"mean": interval["value"], "ci_lo": interval["ci_lo"], "ci_high": interval["ci_high"]}


def _p95(comparator: Comparator, values: Sequence[float]) -> dict[str, Any]:
    return {**_interval(comparator, values, 0.95), "approximate": True}


def _column(rows: Sequence[Row], column: str, what: str) -> list[float]:
    values = [r[column] for r in rows]
    if any(v is None for v in values):
        raise AnalysisError(f"a latency-eligible query has an empty {column} ({what}): the run files contradict themselves")
    return [float(v) for v in values]


def _latency_block(comparator: Comparator, rows: Sequence[Row], system: str) -> dict[str, Any]:
    chain = chain_of(system)
    eligible = [r for r in rows if exclusion_reason(r, system) is None]
    totals = _column(eligible, chain.total, system)
    stages = {
        stage: {
            "median": _interval(comparator, _column(eligible, column, system), 0.5),
            "p95": _p95(comparator, _column(eligible, column, system)),
        }
        for stage, column in chain.stages.items()
    }
    return {
        "n_latency_eligible": len(eligible),
        "median": _interval(comparator, totals, 0.5),
        "p95": _p95(comparator, totals),
        "ecdf_ms": sorted(totals),
        "stages": stages,
    }


def _call_stats(system: str, calls: Sequence[Row], phase: str) -> tuple[dict[str, Any], int]:
    """``(connection_reuse, retries)`` over the API calls of ``system``'s own chain in ``phase`` (DESIGN.md §10.4)."""
    if system in OPEN_WEIGHT_VARIANTS:
        return {"share_fresh": None, "stale_reconnects": 0}, 0
    labels = CHAIN_CALL_SYSTEMS[system]
    chain_calls = [c for c in calls if c["phase"] == phase and c["system"] in labels and c["call"] != "local_embed"]
    live = [c for c in chain_calls if c["connection_reused"] is not None]
    fresh = sum(1 for c in live if c["connection_reused"] is False)
    reuse = {
        "share_fresh": fresh / len(live) if live else None,
        "stale_reconnects": sum(c["stale_reconnects"] or 0 for c in live),
    }
    retries = sum(c["attempts"] - 1 for c in chain_calls if c["attempts"] is not None)
    return reuse, retries


def _cost_block(
    comparator: Comparator,
    rows: Sequence[Row],
    system: str,
    models: costs.RunModels,
    prices: Prices,
) -> tuple[dict[str, Any], dict[str, float]]:
    """The ``cost_per_1000_usd`` block and the per-query cost x 1,000 of the completed queries."""
    if system in OPEN_WEIGHT_VARIANTS:
        seconds = costs.gpu_seconds(rows, system)
        per_query = costs.gpu_lower_bound_per_1000(list(seconds.values()), prices)
        block: dict[str, Any] = {
            "total": None,
            "ci_lo": None,
            "ci_high": None,
            "breakdown": None,
            "n_completed": len(seconds),
            "gpu_range": {
                "lower_bound": _interval(comparator, per_query, None),
                "dedicated": costs.gpu_dedicated_per_1000(prices),
            },
        }
        return block, {}
    try:
        per_query_cost = costs.query_costs(rows, system, models, prices)
    except ValueError as exc:
        raise AnalysisError(str(exc)) from exc
    totals = {q: sum(parts.values()) * costs.QUERIES_PER_1000 for q, parts in per_query_cost.items()}
    names = sorted({name for parts in per_query_cost.values() for name in parts})
    if not names:  # no completed query: name the components the system uses, all null
        names = sorted({n for n, _, _ in costs.components(system, models, prices)})
    total = _interval(comparator, list(totals.values()), None)
    breakdown = {
        name: (
            sum(parts.get(name, 0.0) for parts in per_query_cost.values()) / len(per_query_cost) * costs.QUERIES_PER_1000
            if per_query_cost
            else None
        )
        for name in names
    }
    block = {
        "total": total["value"],
        "ci_lo": total["ci_lo"],
        "ci_high": total["ci_high"],
        "breakdown": breakdown,
        "n_completed": len(totals),
        "gpu_range": None,
    }
    return block, totals


def _system_block(
    comparator: Comparator,
    rows: Sequence[Row],
    system: str,
    metrics: Mapping[str, Mapping[str, float]],
    run: RunInputs,
    models: costs.RunModels,
    prices: Prices,
) -> tuple[dict[str, Any], dict[str, float]]:
    phase = PHASE_SMOKE if run.run_config["is_smoke"] else PHASE_MEASURED
    qids = [r["query_id"] for r in rows]
    block: dict[str, Any] = {m: _mean_block(comparator, [metrics[q][m] for q in qids]) for m in DESCRIPTIVE_METRICS}
    block["latency_ms"] = _latency_block(comparator, rows, system)
    reuse, retries = _call_stats(system, run.calls, phase)
    block["connection_reuse"] = reuse
    cost_block, per_query_total = _cost_block(comparator, rows, system, models, prices)
    block["cost_per_1000_usd"] = cost_block
    block["failures"] = sum(1 for r in rows if has_error(r, system))
    block["refusals"] = sum(1 for r in rows if is_refused(r, system))
    block["retries"] = retries
    reasons = [exclusion_reason(r, system) for r in rows]
    block["latency_exclusions"] = {reason: sum(1 for x in reasons if x == reason) for reason in EXCLUSION_REASONS}
    block["refused_query_ids"] = sorted(r["query_id"] for r in rows if is_refused(r, system))
    block["failed_query_ids"] = sorted(r["query_id"] for r in rows if has_error(r, system))
    block["token_means"] = costs.token_means(rows, system, models, prices)
    return block, per_query_total


# --- the analysis ------------------------------------------------------------------------------------------


#: The VLM settings the manifest summary shows next to the provider and model ID (DESIGN.md §7.2).
_VLM_MANIFEST_FIELDS = ("temperature", "max_tokens", "extra_params")


def _manifest(run: RunInputs, prices: Prices) -> dict[str, Any]:
    """The manifest summary of DESIGN.md §7.2, copied from ``run_config_{ts}.json`` (secrets are never in it)."""
    config, snapshot = run.run_config, run.run_config["config"]
    models: dict[str, dict[str, Any]] = {}
    for name in ("embed", "rerank", "vlm"):
        block = snapshot["models"][name]
        models[name] = {k: block[k] for k in ("provider", "model_id") if k in block}
    models["vlm"].update({k: snapshot["models"]["vlm"][k] for k in _VLM_MANIFEST_FIELDS if k in snapshot["models"]["vlm"]})
    # The snapshot holds the variant already resolved by the config loader (fields set on it replace the inherited
    # ones whole); only the listed fields are copied, so the key and URL never reach the summary.
    if "a-large" in config["variants"]:
        large = snapshot["variants"]["a-large"]["vlm"]
        models["a-large"] = {k: large[k] for k in ("provider", "model_id", *_VLM_MANIFEST_FIELDS) if k in large}
    if "a+r-fast" in config["variants"]:
        models["a+r-fast"] = {
            "provider": snapshot["models"]["rerank"]["provider"],
            "model_id": snapshot["variants"]["a+r-fast"]["rerank_model_id"],
        }
    price_summary: dict[str, Any] = {
        "currency": prices.currency,
        "looked_up": {
            model_id: price.looked_up
            for model_id, price in sorted(prices.models.items())
            if price.looked_up is not None
        },
    }
    if any(variant in OPEN_WEIGHT_VARIANTS for variant in config["variants"]):
        # The machine the GPU seconds are priced as (DESIGN.md §7.2, §9.6); the machine they were measured on is ``gpu``.
        price_summary["gpu"] = {"type": prices.gpu.type, "price_per_hour": prices.gpu.price_per_hour}
    return {
        "run_mode": config["run_mode"],
        "variants": list(config["variants"]),
        "seed": config["seed"],
        "git_commit": config.get("git_commit"),
        "host": config.get("host"),
        "gpu": config.get("gpu"),
        "library_versions": config.get("library_versions"),
        "models": models,
        "resolved_models": config.get("resolved_models"),
        "embedding_dimension": config.get("embedding_dimension"),
        "rerank_billing_unit": config.get("rerank_billing_unit"),
        "prompt": config.get("prompt"),
        "faiss_threads": config.get("faiss_threads"),
        "indexes": [i["index_id"] for i in config.get("indexes", [])],
        "sessions": (config.get("diagnostics") or {}).get("sessions"),
        "prices": price_summary,
    }


def _product_type_breakdown(
    comparator: Comparator,
    rows: Sequence[Row],
    metrics: Mapping[str, Mapping[str, Mapping[str, float]]],
    products: Mapping[str, Product],
    top_n: int,
) -> list[dict[str, Any]]:
    """Hit@1 of A, B and C for the ``top_n`` most frequent product types among the run's queries (DESIGN.md §7.2).

    A query's type is the ``product_type`` of its own ``product_id``; null types are left out; ties are broken by
    type name ascending.
    """
    by_type: dict[str, list[str]] = {}
    for row in rows:
        product = products.get(row["product_id"])
        if product is None:
            raise AnalysisError(f"query {row['query_id']}: product {row['product_id']!r} is not in products.jsonl")
        if product.product_type is not None:
            by_type.setdefault(product.product_type, []).append(row["query_id"])
    ranked = sorted(by_type, key=lambda t: (-len(by_type[t]), t))[:top_n]
    return [
        {
            "product_type": product_type,
            "n": len(by_type[product_type]),
            "hit@1": {
                system: _mean_block(comparator, [metrics[system][q]["hit@1"] for q in by_type[product_type]])
                for system in EXAMPLE_SYSTEMS
            },
        }
        for product_type in ranked
    ]


def _own_calls(run: RunInputs) -> Sequence[Mapping[str, Any]]:
    """The calls this run made itself: all of them, but for a replay only the lines after the ``n_copied_calls`` copied
    from its source run, whose spend belongs to the source's own analysis (DESIGN.md §10.4, "Actual spend")."""
    if run.run_config["run_mode"] != RUN_MODE_REPLAY:
        return run.calls
    return run.calls[run.run_config["diagnostics"]["n_copied_calls"] :]


def analyze_run(
    run: RunInputs,
    prepared: PreparedInputs,
    index_metas: Mapping[str, Mapping[str, Any]],
    prices: Prices,
    settings: Settings,
    flags: Flags,
    *,
    variability: VariabilityInputs | None,
) -> AnalysisOutput:
    """Analyse a materialised run (DESIGN.md §6, §10.4).

    ``index_metas`` maps an ``indexing_cost`` key (``text``, ``image``, ``image__<variant>``) to its
    ``index_meta.json``. Raises ``HighFailureRateError`` when a main system is above the failure limit and the flag is
    not set (a smoke run is exempt, as in the runner), ``DegenerateFamilyMemberError`` for an untestable family member
    without ``allow_degenerate``, ``ConfigError`` for prices that are missing or in the wrong unit, and
    ``AnalysisError`` for run files that contradict each other.
    """
    config = run.run_config
    if config["run_mode"] not in ANALYZED_RUN_MODES:
        raise ConfigError(f"run {config['run_id']} is a {config['run_mode']} run; analyze --run takes measured, smoke and replay runs")
    rows = list(run.per_query)
    if not rows:
        raise AnalysisError(f"run {config['run_id']} has no measured queries")
    try:
        models = costs.run_models(config)
    except ValueError as exc:
        raise AnalysisError(str(exc)) from exc
    costs.check_prices(models, prices)
    systems = systems_of(config["variants"])
    confirmatory = is_confirmatory(config, settings.stats.confirmatory_run)
    is_smoke = bool(config["is_smoke"])

    rates = failure_rates(rows)
    if not is_smoke and not flags.allow_high_failure_rate:
        over = [s for s in SYSTEM_IDS if rates[s] > settings.max_failure_rate]
        if over:
            raise HighFailureRateError(
                f"{', '.join(over)} failed or were refused for more than {settings.max_failure_rate:.1%} of the queries "
                f"({', '.join(f'{s} {rates[s]:.1%}' for s in over)}); pass --allow-high-failure-rate to analyse it anyway"
            )

    comparator = Comparator(settings.stats, config["seed"])
    metric_rows, metrics = build_metrics(run, prepared, systems)
    qids = sorted(r["query_id"] for r in rows)
    latency = {s: _latency_values(rows, s) for s in systems}

    all_pairs, primary_pairs, _ = contrast_plan(
        settings.stats.families, settings.stats.exploratory_contrasts, config["variants"]
    )
    accuracy = _accuracy_results(comparator, metrics, all_pairs)
    latency_rows = _latency_results(comparator, latency, all_pairs)
    families: dict[str, Any] = {}
    if confirmatory:
        done = apply_holm_families(
            accuracy, latency_rows, settings.stats.families, settings.stats.alpha, allow_degenerate=flags.allow_degenerate
        )
        accuracy, latency_rows = done.accuracy, done.latency
        families = {
            name: {
                "m": record.m,
                "rows": [
                    {
                        "system_a": m.system_a,
                        "system_b": m.system_b,
                        "metric": m.metric,
                        "p_value": m.p_value,
                        "p_value_adjusted": m.p_value_adjusted,
                        "significant": m.significant,
                    }
                    for m in record.rows
                ],
            }
            for name, record in done.families.items()
        }

    # system blocks
    system_blocks: dict[str, Any] = {}
    per_query_costs: dict[str, dict[str, float]] = {}
    for system in systems:
        system_blocks[system], per_query_costs[system] = _system_block(
            comparator, rows, system, metrics[system], run, models, prices
        )

    accuracy_entries = [_accuracy_entry(r, metrics, qids) for r in accuracy]
    latency_entries = [_latency_entry(r) for r in latency_rows]
    primary_keys = {(a, b, m) for (a, b) in primary_pairs for m in settings.stats.families.primary.metrics}

    def family_of(entry: Mapping[str, Any]) -> str:
        key = (entry["system_a"], entry["system_b"], entry["metric"])
        if entry["in_family"]:
            return "primary" if key in primary_keys else "secondary"
        return "exploratory"

    contrasts: dict[str, list[dict[str, Any]]] = {"primary": [], "secondary": [], "exploratory": []}
    for entry in [*accuracy_entries, *latency_entries]:
        if entry["metric"] == METRIC_TOTAL_RETRIES:
            continue  # a sensitivity row: it lives under sensitivity
        contrasts[family_of(entry)].append(entry)

    # cost contrasts
    cost_contrasts = []
    seen: set[tuple[str, str]] = set()
    for a, b in all_pairs:
        if (a, b) in seen or a in OPEN_WEIGHT_VARIANTS or b in OPEN_WEIGHT_VARIANTS:
            continue
        seen.add((a, b))
        maps = {s: {q: {COST_METRIC: v} for q, v in per_query_costs[s].items()} for s in (a, b)}
        (result,) = comparator.compare(maps, [Contrast(a, b)], [COST_METRIC])
        cost_contrasts.append(
            {
                "system_a": a,
                "system_b": b,
                "metric": COST_METRIC,
                "value_a": _finite(result.value_a),
                "value_b": _finite(result.value_b),
                "delta": _finite(result.delta),
                "delta_ci_lo": _finite(result.delta_ci_lo),
                "delta_ci_high": _finite(result.delta_ci_high),
                "n_common": result.n_common,
            }
        )

    # sensitivity
    transport_failed = {
        r["query_id"] for r in rows if any(r[c] is not None for c in ("a_error", "r_error", "q_error"))
    }
    kept = [q for q in qids if q not in transport_failed]
    kept_metrics = {s: {q: metrics[s][q] for q in kept} for s in systems}
    sensitivity_accuracy = [
        _clean(comparison_row(r)) for r in _accuracy_results(comparator, kept_metrics, all_pairs)
    ]
    retry_rows = [r for r in latency_entries if r["metric"] == METRIC_TOTAL_RETRIES]
    retry_systems = {}
    for system in systems:
        values = [r[chain_of(system).incl_retries] for r in rows if retry_ok(r, system)]
        retry_systems[system] = {
            "n": len(values),
            "median": _interval(comparator, [float(v) for v in values], 0.5),
            "p95": _p95(comparator, [float(v) for v in values]),
        }

    # power and discordance
    observed = []
    for a, b in primary_pairs:
        n_10, n_01 = _discordant(metrics, (a, b), "hit@1", qids)
        observed.append(
            {"system_a": a, "system_b": b, "d": (n_10 + n_01) / len(qids), "n_10": n_10, "n_01": n_01}
        )
    power = {
        "n_groups": len(qids),
        "alpha": settings.stats.power.alpha,
        "mde_by_discordance": [
            {"d": e.d, "mde": e.mde, "reachable": e.reachable}
            for e in mde_by_discordance(len(qids), settings.stats.power)
        ],
        "observed_discordance": observed,
    }

    hit1 = {s: {q: v["hit@1"] for q, v in metrics[s].items()} for s in EXAMPLE_SYSTEMS}
    try:
        bucket_sizes, examples = select_examples(
            rows,
            hit1,
            run.rankings,
            groups=prepared.groups,
            products=prepared.products,
            query_paths=prepared.query_paths,
            catalog_image_dir=prepared.catalog_image_dir,
            quotas=settings.examples,
            seed=config["seed"],
        )
    except ExampleError as exc:
        raise AnalysisError(str(exc)) from exc

    try:
        spend = costs.actual_spend(_own_calls(run), models, prices)
    except ValueError as exc:
        raise AnalysisError(str(exc)) from exc
    indexing = {}
    for key in sorted(index_metas):
        variant = key.removeprefix("image__") if key.startswith("image__") else None
        indexing[key] = costs.index_cost(index_metas[key], models, prices, variant=variant)

    variability_block: dict[str, Any] | None = None
    if variability is not None:
        relevant = {r["query_id"]: prepared.groups[r["group_id"]] for r in rows}
        try:
            repeats = variability.run_config["config"]["run"]["variability"]["repeats"]
        except (KeyError, TypeError) as exc:
            raise AnalysisError(f"the variability run's config has no run.variability.repeats ({exc})") from exc
        try:
            variability_block = variability_shares(
                variability.run_config["run_id"],
                variability.rows,
                variability.rankings,
                relevant,
                variability.calls,
                models,
                prices,
                comparator,
                repeats,
            )
        except ValueError as exc:
            raise AnalysisError(str(exc)) from exc

    families_now = _plain(asdict(settings.stats.families))
    families_then = config["config"]["stats"]["families"]
    preregistration_changed = families_now != families_then
    summary_flags = {
        "allow_high_failure_rate": flags.allow_high_failure_rate,
        "is_replay": config["run_mode"] == RUN_MODE_REPLAY,
        "is_smoke": is_smoke,
        "confirmatory": confirmatory,
        "preregistration_changed": preregistration_changed,
    }
    summary: dict[str, Any] = {
        "run_id": config["run_id"],
        "replay_of": config.get("replay_of"),
        "query_set": config["query_set"],
        "gallery": config["gallery"],
        "n_queries": len(rows),
        "systems": system_blocks,
        "actual_spend_usd": {
            "total": spend.total,
            "by_phase": dict(spend.by_phase),
            "gpu_seconds_total": spend.gpu_seconds_total,
        },
        "manifest": _manifest(run, prices),
        "contrasts": contrasts,
        "cost_contrasts": cost_contrasts,
        "indexing_cost": indexing,
        "example_bucket_sizes": bucket_sizes,
        "examples": examples,
        "power": power,
        "by_product_type": _product_type_breakdown(comparator, rows, metrics, prepared.products, settings.top_product_types),
        "sensitivity": {
            "accuracy_excluding_failures": {"n_queries": len(kept), "contrasts": sensitivity_accuracy},
            "latency_including_retries": {"systems": retry_systems, "contrasts": retry_rows},
        },
        "variability": variability_block,
        "settings": {
            "alpha": settings.stats.alpha,
            "combined_alpha_bound": settings.stats.alpha * len(families_now),
            "ci_level": settings.stats.ci_level,
            "power_target": settings.stats.power.power,
            "families": families_now,
            "exploratory_contrasts": _plain(settings.stats.exploratory_contrasts),
            "mde_warn_pp": settings.stats.power.mde_warn_pp,
            "report": {"examples": asdict(settings.examples), "top_product_types": settings.top_product_types},
            "families_at_run": families_then if preregistration_changed else None,
        },
        "flags": summary_flags,
    }
    common_subsets = [
        {"system_a": e["system_a"], "system_b": e["system_b"], "metric": e["metric"], "n_common": e["n_common"]}
        for e in [*accuracy_entries, *latency_entries]
    ]
    all_rows: list[ComparisonResult | LatencyComparisonResult] = [*accuracy, *latency_rows]
    analysis: dict[str, Any] = {
        "run_id": config["run_id"],
        "confirmatory": confirmatory,
        "flags": {
            "allow_high_failure_rate": flags.allow_high_failure_rate,
            "allow_degenerate": flags.allow_degenerate,
        },
        "stats_settings": _stats_settings(settings),
        "families": families,
        "common_subsets": common_subsets,
        "degenerate_rows": [
            {
                "system_a": r.system_a,
                "system_b": r.system_b,
                "metric": r.metric,
                "n_common": r.n_common,
                "reason": r.note,
            }
            for r in all_rows
            if r.note is not None
        ],
        "cost_tables": {
            "systems": {s: system_blocks[s]["cost_per_1000_usd"] for s in systems},
            "cost_contrasts": cost_contrasts,
        },
        "observed_discordance": observed,
        "caption_variability": variability_block,
    }
    return AnalysisOutput(
        metric_rows,
        [comparison_row(r) for r in accuracy],
        [latency_comparison_row(r) for r in latency_rows],
        analysis,
        summary,
    )


def _plain(value: Any) -> Any:
    """``value`` (plain data with tuples) as JSON data, the form of ``config.yaml`` and of a run's config snapshot."""
    return json.loads(json.dumps(value))


def _stats_settings(settings: Settings) -> dict[str, Any]:
    """Every analyze setting taken from the current config, as plain data in the layout of ``config.yaml``.

    The ``stats`` block (power settings included), ``report.examples``, ``report.top_product_types`` and
    ``run.max_failure_rate``: the output is a pure function of the run, the prepared data, the index metadata, the prices
    and these settings (DESIGN.md §10.4).
    """
    return {
        "stats": asdict(settings.stats),
        "report": {"examples": asdict(settings.examples), "top_product_types": settings.top_product_types},
        "run": {"max_failure_rate": settings.max_failure_rate},
    }

