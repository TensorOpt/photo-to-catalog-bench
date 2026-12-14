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

from benchmark.report.formatting import (
    NOT_AVAILABLE,
    ReportError,
    decimal,
    milliseconds,
    p_value,
    percent,
    signed,
)

Row = Mapping[str, Any]

ACCURACY_METRICS = ("hit@1", "hit@5", "mrr@100")
LATENCY_METRICS = ("total_ms", "total_ms_incl_retries", "search_ms")
METRIC_ORDER = (*ACCURACY_METRICS, "total_ms")

METRIC_LABELS = {
    "hit@1": "Found the right product first",
    "hit@5": "Found it in the first five",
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


def _difference(row: Row, delta_key: str, lo_key: str, high_key: str) -> str:
    """``+4.0 points (95% CI -1.0 to +9.0)`` for Hit@k, ``+0.041 (...)`` for MRR, ``-120 ms (...)`` for latency."""
    delta, lo, high = row[delta_key], row[lo_key], row[high_key]
    if delta is None:
        return NOT_AVAILABLE
    metric = row["metric"]
    if metric in ("hit@1", "hit@5"):
        scale, digits, unit = 100.0, 1, " points"
    elif metric == "mrr@100":
        scale, digits, unit = 1.0, 3, ""
    else:
        scale, digits, unit = 1.0, 0, " ms"
    return (
        f"{signed(delta * scale, digits)}{unit} "
        f"(95% CI {signed(lo * scale, digits)} to {signed(high * scale, digits)}{unit})"
    )


def difference_text(row: Row) -> str:
    return _difference(row, "delta", "delta_ci_lo", "delta_ci_high")


def _value(row: Row, key: str) -> str:
    """A system's headline value in a contrast row: a share, a rank mean or a median in ms."""
    metric = row["metric"]
    value = row[key]
    if metric in ("hit@1", "hit@5"):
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


def sentence(row: Row, *, confirmatory: bool) -> str:
    """One plain-words sentence on a contrast, with its effect and CI and, in a family, whether it holds up."""
    metric = _check_metric(row)
    a, b, n = row["system_a"], row["system_b"], row["n_common"]
    label = METRIC_LABELS[metric]
    tail = verdict(row, confirmatory=confirmatory)
    if metric in ACCURACY_METRICS:
        text = (
            f"{label}: {a} {_value(row, 'value_a')} versus {b} {_value(row, 'value_b')}; "
            f"difference ({a} minus {b}) {difference_text(row)}, over {n} queries."
        )
        if row.get("n_10") is not None:
            text += f" In {row['n_10']} queries only {a} was right, in {row['n_01']} only {b}."
    elif row["delta"] is None:
        text = f"{label}: {a} and {b} could not be compared, since no query had a usable latency for both."
    else:
        # DESIGN.md §6.4: never "the medians differ significantly".
        text = (
            f"{label}: per query, {a} was faster than {b} in {percent(row['share_first_faster'])} of queries; "
            f"the median per-query difference ({a} minus {b}) was {difference_text(row)}, over {n} queries."
        )
    return f"{text} {tail}".strip()


def effect_row(row: Row) -> list[str]:
    """Cells of a contrast table: pair, metric, both values, effect with CI, queries, discordance or share faster. No p-value."""
    metric = _check_metric(row)
    if metric in ACCURACY_METRICS:
        extra = NOT_AVAILABLE if row.get("n_10") is None else f"{row['n_10']} / {row['n_01']}"
        key_a, key_b = "value_a", "value_b"
    else:
        extra = f"{percent(row['share_first_faster'])} {row['system_a']} faster"
        key_a, key_b = "median_a", "median_b"
    return [
        f"{row['system_a']} vs {row['system_b']}",
        metric,
        _value(row, key_a),
        _value(row, key_b),
        difference_text(row),
        str(row["n_common"]),
        extra,
    ]


EFFECT_HEADER = ["Contrast", "Metric", "First system", "Second system", "Difference (95% CI)", "Queries", "Discordant (first only / second only) or share faster"]


def family_test_row(family: str, row: Row) -> list[str]:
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
        difference_text(row),
        decimal(row["statistic"], 4),
        p_value(row["p_value"]),
        p_value(row["p_value_adjusted"]),
        "yes" if row["significant"] else "no",
        discordant,
        str(row["n_common"]),
    ]


FAMILY_TEST_HEADER = [
    "Family",
    "Contrast",
    "Metric",
    "Test",
    "Effect (95% CI)",
    "Statistic",
    "Raw p",
    "Holm-adjusted p",
    "Significant",
    "Discordant (first only / second only)",
    "Queries",
]
