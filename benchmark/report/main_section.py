"""The main section of ``report.md``, for a non-technical reader (DESIGN.md §7.1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from benchmark.config import LATENCY_METRICS, SYSTEM_IDS
from benchmark.report.contrasts import sentence
from benchmark.report.examples import Image, examples_markdown
from benchmark.report.formatting import (
    NOT_AVAILABLE,
    ReportError,
    percent_interval,
    seconds,
    table,
    usd_interval,
)
from benchmark.report.limitations import query_photo_limitation
from benchmark.report.settings import FAMILY_NAMES, ci_text, preregistration_note

SYSTEM_TITLES = {
    "A": "Describe the photo, then search the text (A)",
    "A+R": "A plus reranking (A+R)",
    "B": "Search the catalog photos (B)",
    "C": "Match the photo to the catalog text (C)",
}
EXTRA_INDEX = {"A": "No", "A+R": "No", "B": "Yes (catalog images)", "C": "No (reuses A's)"}

STACK = (
    "The search engine (Elasticsearch 9.5.x or 8.19.x behind Liferay) only stores vectors and runs the nearest-neighbour "
    "search; the application calls every model (VLM, embedding, rerank) itself.\n"
    "\n"
    "- **A:** the application captions the photo with the VLM and embeds the caption; one vector field holds the product "
    "documents' text embeddings.\n"
    "- **A+R:** as A, plus the application reranks A's top 100 with the reranker.\n"
    "- **C:** the same text vector field as A; the application embeds the query photo with the multimodal model and "
    "searches the existing text vectors.\n"
    "- **B:** as C, plus a second vector field holding the embedded catalog images."
)


def main_table(summary: Mapping[str, Any]) -> str:
    """The summary table of DESIGN.md §7.1: one column per main system."""
    systems = [s for s in SYSTEM_IDS if s in summary["systems"]]
    blocks = [summary["systems"][s] for s in systems]
    rows = [
        ["Found the right product first", *(percent_interval(b["hit@1"]) for b in blocks)],
        ["Found it in the first five", *(percent_interval(b["hit@5"]) for b in blocks)],
        ["Found it in the first ten", *(percent_interval(b["hit@10"]) for b in blocks)],
        ["Typical response time", *(seconds(b["latency_ms"]["median"]["value"]) for b in blocks)],
        [
            "Slowest 5% of responses" + (" (approximate)" if any(b["latency_ms"]["p95"]["approximate"] for b in blocks) else ""),
            *(seconds(b["latency_ms"]["p95"]["value"]) for b in blocks),
        ],
        [
            "Cost per 1,000 searches",
            *(usd_interval(b["cost_per_1000_usd"], "total", 2) if b["cost_per_1000_usd"]["total"] is not None else NOT_AVAILABLE for b in blocks),
        ],
        ["Extra index needed", *(EXTRA_INDEX[s] for s in systems)],
    ]
    return table(["", *(SYSTEM_TITLES[s] for s in systems)], rows)


def _find(rows: Sequence[Mapping[str, Any]], a: str, b: str, metric: str, where: str) -> Mapping[str, Any]:
    for row in rows:
        if (row["system_a"], row["system_b"], row["metric"]) == (a, b, metric):
            return row
    raise ReportError(f"summary.json has no {a} vs {b} row for {metric} in contrasts.{where}")


def difference_rows(summary: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The contrast rows described in words (DESIGN.md §7.1, §10.4).

    The contrast x metric pairs of ``settings.families``: on a confirmatory run from ``contrasts.primary`` and
    ``contrasts.secondary``, on any other run from the matching rows of ``contrasts.exploratory``. Then A+R against
    each system it is configured to be compared with (``settings.exploratory_contrasts``), on the metrics of the
    primary family and the latency metric of the secondary one; these are exploratory.
    """
    settings, contrasts = summary["settings"], summary["contrasts"]
    confirmatory = summary["flags"]["confirmatory"]
    chosen: list[Mapping[str, Any]] = []
    for name in FAMILY_NAMES:
        family = settings["families"][name]
        where = name if confirmatory else "exploratory"
        for a, b in family["contrasts"]:
            chosen += [_find(contrasts[where], a, b, metric, where) for metric in family["metrics"]]
    metrics = [
        *settings["families"]["primary"]["metrics"],
        *(m for m in settings["families"]["secondary"]["metrics"] if m in LATENCY_METRICS),
    ]
    for a, b in settings["exploratory_contrasts"]:
        if a == "A+R":
            chosen += [_find(contrasts["exploratory"], a, b, metric, "exploratory") for metric in metrics]
    return chosen


_PHOTOS_IN_WORDS = {
    "mvr": "computer renders of the catalog products",
    "spin": "studio photos of the catalog products",
    "customer": "photos that customers posted with their reviews",
}
_GALLERY_IN_WORDS = {
    "full": "searched against the whole catalog",
    "small-mvr": "searched against a smaller part of the catalog",
    "small-spin": "searched against a smaller part of the catalog",
}


def _test_set_words(summary: Mapping[str, Any]) -> str:
    """Which photos and which part of the catalog, in plain words; an unknown value is an error."""
    query_set, gallery = summary["query_set"], summary["gallery"]
    if query_set not in _PHOTOS_IN_WORDS:
        raise ReportError(f"summary.json: unknown query set {query_set!r}")
    if gallery not in _GALLERY_IN_WORDS:
        raise ReportError(f"summary.json: unknown gallery {gallery!r}")
    return f"{_PHOTOS_IN_WORDS[query_set]}, {_GALLERY_IN_WORDS[gallery]}"


def main_section(summary: Mapping[str, Any], images: Mapping[str, Image]) -> str:
    """The items of DESIGN.md §7.1; related runs are listed in the appendix only (DESIGN.md §7.2)."""
    flags = summary["flags"]
    confirmatory = flags["confirmatory"]
    n = summary["n_queries"]
    parts = [
        "## What was compared",
        "",
        (f"A customer sends a photo of a product and the shop must find that product in its catalog. This report compares "
        f"four ways of doing it on {n} test photos, {_test_set_words(summary)}: "
        f"{', '.join(SYSTEM_TITLES[s] for s in SYSTEM_IDS if s in summary['systems'])}. "
        "It measures how often each finds the right product, how fast it answers and what it costs."),
        "",
        "## Results",
        "",
        main_table(summary),
        "",
        (f"Figures in brackets are {ci_text(summary)} bootstrap confidence intervals; plots are in the technical appendix "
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
    note = preregistration_note(summary)
    if note:
        parts += [note, ""]
    rows = difference_rows(summary)
    parts += [f"- {sentence(r, confirmatory=confirmatory, ci=ci_text(summary))}" for r in rows] or ["No difference could be computed."]
    parts += ["", "## Side-by-side examples", "", examples_markdown(summary, images), "", "## How each system maps onto a typical stack", "", STACK, ""]
    parts += [
        "## What this does not show",
        "",
        query_photo_limitation(summary["query_set"]),
        "",
        ("The catalog is one public catalog of household products; its text is richer than many real parts catalogs; "
        "one embedding model serves all systems; and response times depend on the host, the region and the provider's "
        "load on the day. Small differences may be undetectable with this many queries. The full list is in the appendix."),
        "",
    ]
    return "\n".join(parts)
