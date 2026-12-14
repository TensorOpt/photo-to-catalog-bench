"""Caption variability shares from a variability run (DESIGN.md §5.8, §10.4).

``bench run --variability`` captions a seeded sample of a run's queries several times (``A-rep0``, ``A-rep1``, ...)
and searches each caption as in A. This module turns its files into three shares over the sampled queries, each with a
bootstrap CI: top-1 instability, Hit@1 instability and caption-text instability. A refusal or an error is its own
outcome, ``None``, in every comparison. The calls of a variability run stay out of the latency and cost tables; only
their spend is reported.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from benchmark.config import ConfigError, Prices
from benchmark.evaluation.cost import RunModels, actual_spend
from benchmark.evaluation.metrics import hit_at_k
from benchmark.evaluation.stats import Comparator
from benchmark.io_csv import RUN_MODE_VARIABILITY

REPEAT_VARIANT = re.compile(r"^A-rep(\d+)$")


def check_variability_run(variability_config: Mapping[str, Any], run_id: str) -> None:
    """``ConfigError`` unless this is a variability run made from run ``run_id`` (DESIGN.md §9.3, §5.8)."""
    mode = variability_config.get("run_mode")
    if mode != RUN_MODE_VARIABILITY:
        raise ConfigError(f"--variability-run must be a variability run, but run {variability_config.get('run_id')} is {mode!r}")
    if variability_config.get("variability_of") != run_id:
        raise ConfigError(
            f"variability run {variability_config.get('run_id')} was made from {variability_config.get('variability_of')!r}, not {run_id!r}"
        )


def _share(flags: Sequence[float], comparator: Comparator) -> dict[str, float | None]:
    ci = comparator.mean_ci(flags)
    return {"value": ci.estimate, "ci_lo": ci.ci_lo, "ci_high": ci.ci_high}


def variability_shares(
    variability_run_id: str,
    rows: Sequence[Mapping[str, Any]],
    rankings: Mapping[str, Mapping[str, Sequence[tuple[str, float]]]],
    relevant: Mapping[str, frozenset[str]],
    calls: Sequence[Mapping[str, Any]],
    models: RunModels,
    prices: Prices,
    comparator: Comparator,
    repeats: int,
) -> dict[str, Any]:
    """The ``variability`` block of ``summary.json``.

    ``rows`` are the rows of ``variability_{ts}.csv``, ``rankings`` the ``A-rep<k>`` lists of its ``result_{ts}.csv``,
    ``relevant`` the relevant set of every sampled query (from the source run), ``repeats`` the run's configured number of
    repeats ``R``. Every sampled query must have exactly the repeats ``0..R-1``; ``ValueError`` otherwise, or for a query
    outside ``relevant``.
    """
    expected = list(range(repeats))
    if repeats < 1:
        raise ValueError(f"variability run {variability_run_id}: repeats must be at least 1, got {repeats}")
    by_query: dict[str, dict[int, Mapping[str, Any]]] = {}
    for row in rows:
        by_query.setdefault(row["query_id"], {})[row["repeat"]] = row
    queries = sorted(by_query)
    flags: dict[str, list[float]] = {"top1": [], "hit1": [], "caption": []}
    for query_id in queries:
        if sorted(by_query[query_id]) != expected:
            raise ValueError(f"variability run {variability_run_id}: query {query_id} does not have exactly the repeats {expected}")
        if query_id not in relevant:
            raise ValueError(f"variability run {variability_run_id}: query {query_id} is not a query of the analysed run")
        top1: list[str | None] = []
        hits: list[int] = []
        captions: list[str | None] = []
        for repeat in expected:
            row = by_query[query_id][repeat]
            failed = row["error"] is not None or row["refused"] is True
            ranking = [] if failed else [p for p, _ in rankings.get(f"A-rep{repeat}", {}).get(query_id, ())]
            top1.append(ranking[0] if ranking else None)
            hits.append(hit_at_k(ranking, relevant[query_id], 1))
            captions.append(None if failed else row["caption"])
        flags["top1"].append(float(len(set(top1)) > 1))
        flags["hit1"].append(float(len(set(hits)) > 1))
        flags["caption"].append(float(len(set(captions)) > 1))
    if not queries:
        raise ValueError(f"variability run {variability_run_id} has no queries")
    return {
        "variability_run_id": variability_run_id,
        "n_queries": len(queries),
        "repeats": repeats,
        "top1_instability": _share(flags["top1"], comparator),
        "hit1_instability": _share(flags["hit1"], comparator),
        "caption_text_instability": _share(flags["caption"], comparator),
        "actual_spend_usd": actual_spend(calls, models, prices).total,
    }
