"""The main section of ``report.md``, for a non-technical reader (DESIGN.md §7.1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from benchmark.report.contrasts import METRIC_ORDER, sentence
from benchmark.report.examples import examples_markdown
from benchmark.report.formatting import (
    NOT_AVAILABLE,
    md_escape,
    percent_interval,
    seconds,
    table,
    usd_interval,
)

MAIN_SYSTEMS = ("A", "A+R", "B", "C")
SYSTEM_TITLES = {
    "A": "Describe the photo, then search the text (A)",
    "A+R": "A plus reranking (A+R)",
    "B": "Search the catalog photos (B)",
    "C": "Match the photo to the catalog text (C)",
}
EXTRA_INDEX = {"A": "No", "A+R": "No", "B": "Yes (catalog images)", "C": "No (reuses A's)"}

#: The contrasts of the pre-registered hypotheses (DESIGN.md §6.5): ``(first system, second system)``.
PRE_REGISTERED_PAIRS = (("B", "A"), ("C", "A"))
#: A+R is described as exploratory (DESIGN.md §7.1): its Hit@1 and total latency against each system.
EXPLORATORY_METRICS = ("hit@1", "total_ms")

STACK = (
    "- **A:** an LLM integration for the caption, plus a text-embedding inference endpoint and a vector field.\n"
    "- **C:** the same text index as A; the query photo goes to a multimodal embedding endpoint (in the search engine if "
    "its version supports image input, otherwise called from the application) and is searched against the existing vectors.\n"
    "- **B:** as C, plus a second vector field holding the embedded catalog images."
)


def main_table(summary: Mapping[str, Any]) -> str:
    """The summary table of DESIGN.md §7.1: one column per main system."""
    systems = [s for s in MAIN_SYSTEMS if s in summary["systems"]]
    blocks = [summary["systems"][s] for s in systems]
    rows = [
        ["Found the right product first", *(percent_interval(b["hit@1"]) for b in blocks)],
        ["Found it in the first five", *(percent_interval(b["hit@5"]) for b in blocks)],
        ["Typical response time", *(seconds(b["latency_ms"]["median"]["value"]) for b in blocks)],
        ["Slowest 5% of responses (approximate)", *(seconds(b["latency_ms"]["p95"]["value"]) for b in blocks)],
        [
            "Cost per 1,000 searches",
            *(usd_interval(b["cost_per_1000_usd"], "total", 2) if b["cost_per_1000_usd"]["total"] is not None else NOT_AVAILABLE for b in blocks),
        ],
        ["Extra index needed", *(EXTRA_INDEX[s] for s in systems)],
    ]
    return table(["", *(SYSTEM_TITLES[s] for s in systems)], rows)


def difference_rows(summary: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The contrast rows described in words: the pre-registered pairs, then A+R against each system (exploratory)."""
    contrasts = summary["contrasts"]
    every = [*contrasts["primary"], *contrasts["secondary"], *contrasts["exploratory"]]
    chosen: list[Mapping[str, Any]] = []
    for a, b in PRE_REGISTERED_PAIRS:
        for metric in METRIC_ORDER:
            chosen += [r for r in every if (r["system_a"], r["system_b"], r["metric"]) == (a, b, metric)]
    for system in MAIN_SYSTEMS:
        if system == "A+R":
            continue
        for metric in EXPLORATORY_METRICS:
            chosen += [r for r in every if (r["system_a"], r["system_b"], r["metric"]) == ("A+R", system, metric)]
    return chosen


def main_section(
    summary: Mapping[str, Any], assets: Mapping[str, str], related_runs: Sequence[str], run_links: Mapping[str, str]
) -> str:
    """The seven items of DESIGN.md §7.1; ``run_links`` maps a run ID to its relative report link."""
    flags = summary["flags"]
    confirmatory = flags["confirmatory"]
    n = summary["n_queries"]
    parts = [
        "## What was compared",
        "",
        (f"A customer sends a photo of a product and the shop must find that product in its catalog. This report compares "
        f"four ways of doing it on {n} test photos ({summary['query_set']} query set, {summary['gallery']} gallery): "
        f"{', '.join(f'{SYSTEM_TITLES[s]}' for s in MAIN_SYSTEMS if s in summary['systems'])}. "
        "It measures how often each finds the right product, how fast it answers and what it costs."),
        "",
        "## Results",
        "",
        main_table(summary),
        "",
        ("Figures in brackets are 95% bootstrap confidence intervals; plots are in the technical appendix "
        "([accuracy](plots/hit_at_k.png), [latency](plots/latency_ecdf.png), [cost](plots/cost_per_1000.png))."),
        "",
        "## How the systems differ",
        "",
    ]
    if confirmatory:
        parts += [
            ("Each sentence gives the size of the difference with its confidence interval; \"holds up\" means exactly the "
            "Holm-adjusted significance decision of the pre-registered tests, which the interval does not override. "
            "A+R is exploratory, so its differences come without a verdict."),
            "",
        ]
    else:
        parts += [
            ("This run is not confirmatory (it is exploratory by design): every difference is described by its effect and "
            "confidence interval only, without a verdict."),
            "",
        ]
    rows = difference_rows(summary)
    parts += [f"- {sentence(r, confirmatory=confirmatory)}" for r in rows] or ["No difference could be computed."]
    parts += ["", "## Side-by-side examples", "", examples_markdown(summary, assets), "## How each system maps onto a typical stack", "", STACK, ""]
    if related_runs:
        parts += ["## Related runs", "", *(f"- [{md_escape(r)}]({run_links[r]})" for r in related_runs), ""]
    parts += [
        "## What this does not show",
        "",
        ("The photos are renders of 3D models of household products from one public catalog, not customer photos taken "
        "in a workshop; the catalog text is richer than many real parts catalogs; one embedding model serves all "
        "systems; and response times depend on the host, the region and the provider's load on the day. Small "
        "differences may be undetectable with this many queries. The full list is in the appendix."),
        "",
    ]
    return "\n".join(parts)
