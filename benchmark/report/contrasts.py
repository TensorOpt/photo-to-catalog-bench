"""Plain-words sentences and table rows for the contrast rows of ``summary.json`` (DESIGN.md §6.4, §6.5, §6.6, §7).

A contrast row holds ``system_a`` (the alternative) and ``system_b`` (the reference); ``delta`` is
``value_a - value_b`` for accuracy and the median of the per-query ``ms_a - ms_b`` for latency (DESIGN.md §6.3).
Nothing here computes a number: every figure is formatted from the row. A p-value appears only through
:func:`family_test_row`, which the caller feeds with rows of the two pre-registered families of a confirmatory run
(DESIGN.md §6.5); sentences and :func:`effect_row` never show one.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from benchmark.config import ACCURACY_METRICS, HIT_METRICS, LATENCY_METRICS
from benchmark.report.formatting import (
    NOT_AVAILABLE,
    ReportError,
    decimal,
    faster_share,
    milliseconds,
    p_value,
    percent,
    plural_queries,
    signed,
)

Row = Mapping[str, Any]

METRIC_LABELS = {
    "hit@1": "Found the right product first",
    "hit@5": "Found it in the first five",
    "hit@10": "Found it in the first ten",
    "mrr@100": "Mean reciprocal rank (MRR@100)",
    "total_ms": "Total response time",
    "total_ms_incl_retries": "Total response time, retried queries included (sensitivity)",
    "search_ms": "Local index scan time only (the shared query-image embedding is not involved)",
}

HOLDS_UP = "This holds up statistically (Holm-adjusted)."
DOES_NOT_HOLD_UP = "This does not hold up statistically (Holm-adjusted)."


def _check_metric(row: Row) -> str:
    metric = str(row["metric"])
    if metric not in ACCURACY_METRICS and metric not in LATENCY_METRICS:
        raise ReportError(f"summary.json holds a contrast with the unknown metric {metric!r}")
    return metric


def is_accuracy(row: Row) -> bool:
    return _check_metric(row) in ACCURACY_METRICS


def _difference(row: Row, delta_key: str, lo_key: str, high_key: str, ci: str) -> str:
    """``+4.0 points (<ci> CI -1.0 to +9.0)`` for Hit@k, ``+0.041 (...)`` for MRR, ``-120 ms (...)`` for latency.

    ``ci`` is the confidence level as text (``summary.json -> settings.ci_level``)."""
    delta, lo, high = row[delta_key], row[lo_key], row[high_key]
    if delta is None:
        return NOT_AVAILABLE
    metric = row["metric"]
    if metric in HIT_METRICS:
        scale, digits, unit = 100.0, 1, " points"
    elif metric == "mrr@100":
        scale, digits, unit = 1.0, 3, ""
    else:
        scale, digits, unit = 1.0, 0, " ms"
    return (
        f"{signed(delta * scale, digits)}{unit} "
        f"({ci} CI {signed(lo * scale, digits)} to {signed(high * scale, digits)}{unit})"
    )


def difference_text(row: Row, ci: str) -> str:
    return _difference(row, "delta", "delta_ci_lo", "delta_ci_high", ci)


def _value(row: Row, key: str) -> str:
    """A system's headline value in a contrast row: a share, a rank mean or a median in ms."""
    metric = row["metric"]
    value = row[key]
    if metric in HIT_METRICS:
        return percent(value, 1)
    if metric == "mrr@100":
        return decimal(value, 3)
    return milliseconds(value)


def verdict(row: Row, *, confirmatory: bool) -> str:
    """The Holm decision in words; empty for an exploratory row and on every non-confirmatory run (DESIGN.md §6.5, §7.1)."""
    if not confirmatory or not row["in_family"]:
        return ""
    significant = row["significant"]
    if significant is None:
        raise ReportError(
            f"summary.json: the family row {row['system_a']} vs {row['system_b']} ({row['metric']}) has no Holm decision"
        )
    return HOLDS_UP if significant else DOES_NOT_HOLD_UP


def sentence(row: Row, *, confirmatory: bool, ci: str) -> str:
    """One plain-words sentence on a contrast, with its effect and CI and, in a family, whether it holds up."""
    metric = _check_metric(row)
    a, b, n = row["system_a"], row["system_b"], row["n_common"]
    label = METRIC_LABELS[metric]
    tail = verdict(row, confirmatory=confirmatory)
    if metric in ACCURACY_METRICS:
        text = (
            f"{label}: {a} {_value(row, 'value_a')} versus {b} {_value(row, 'value_b')}; "
            f"difference ({a} minus {b}) {difference_text(row, ci)}, over {plural_queries(n)}."
        )
        if row.get("n_10") is not None:
            text += f" In {plural_queries(row['n_10'])} only {a} was right, in {row['n_01']} only {b}."
    elif row["delta"] is None:
        text = f"{label}: {a} and {b} could not be compared, since no query had a usable latency for both."
    else:
        # DESIGN.md §6.4: never "the medians differ significantly".
        text = (
            f"{label}: per query, {a} was faster than {b} in {faster_share(row['share_first_faster'])} of queries; "
            f"the median per-query difference ({a} minus {b}) was {difference_text(row, ci)}, over {plural_queries(n)}."
        )
    return f"{text} {tail}".strip()


def effect_row(row: Row, ci: str) -> list[str]:
    """Cells of a contrast table: pair, metric, both values, effect with CI, queries, discordance or share faster. No p-value."""
    metric = _check_metric(row)
    if metric in ACCURACY_METRICS:
        extra = NOT_AVAILABLE if row.get("n_10") is None else f"{row['n_10']} / {row['n_01']}"
        key_a, key_b = "value_a", "value_b"
    else:
        extra = f"{faster_share(row['share_first_faster'])} {row['system_a']} faster"
        key_a, key_b = "median_a", "median_b"
    return [
        f"{row['system_a']} vs {row['system_b']}",
        metric,
        _value(row, key_a),
        _value(row, key_b),
        difference_text(row, ci),
        str(row["n_common"]),
        extra,
    ]


def effect_header(ci: str) -> list[str]:
    return ["Contrast", "Metric", "First system", "Second system", f"Difference ({ci} CI)", "Queries", "Discordant (first only / second only) or share faster"]


def family_test_row(family: str, row: Row, ci: str) -> list[str]:
    """Cells of the pre-registered test table: effect next to the p-values (DESIGN.md §6.6)."""
    metric = _check_metric(row)
    accuracy = metric in ACCURACY_METRICS
    test = "sign-flip permutation" if accuracy else "Wilcoxon signed-rank"
    if row["significant"] is None:
        raise ReportError(f"summary.json: the family row {row['system_a']} vs {row['system_b']} ({metric}) has no Holm decision")
    discordant = f"{row['n_10']} / {row['n_01']}" if accuracy and row.get("n_10") is not None else NOT_AVAILABLE
    return [
        family,
        f"{row['system_a']} vs {row['system_b']}",
        metric,
        test,
        difference_text(row, ci),
        decimal(row["statistic"], 4),
        p_value(row["p_value"]),
        p_value(row["p_value_adjusted"]),
        "yes" if row["significant"] else "no",
        discordant,
        str(row["n_common"]),
    ]


def family_test_header(ci: str) -> list[str]:
    return [
        "Family",
        "Contrast",
        "Metric",
        "Test",
        f"Effect ({ci} CI)",
        "Statistic",
        "Raw p",
        "Holm-adjusted p",
        "Significant",
        "Discordant (first only / second only)",
        "Queries",
    ]
