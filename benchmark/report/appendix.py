"""The technical appendix of ``report.md`` (DESIGN.md §7.2, §8)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

from benchmark.config import DISCORDANCE_MATCH_TOL, WARN_DISCORDANCE
from benchmark.report.contrasts import (
    EFFECT_HEADER,
    FAMILY_TEST_HEADER,
    effect_row,
    family_test_row,
)
from benchmark.report.formatting import (
    NOT_AVAILABLE,
    ReportError,
    decimal,
    decimal_interval,
    md_escape,
    ms_interval,
    number,
    percent,
    percent_interval,
    table,
    usd,
    usd_interval,
)
from benchmark.report.settings import preregistration_note

#: Float tolerance, in percentage points, when comparing a minimum detectable difference with ``settings.mde_warn_pp``
#: (DESIGN.md §6.7): a value equal to the threshold gives no warning.
_MDE_TOLERANCE = 1e-9

LIMITATIONS = (
    ("**Domain:** ABO is household products, not industrial parts. Real parts catalogs have more near-duplicates (sizes, "
    "thread pitches) that a caption cannot tell apart, so A's accuracy here is likely optimistic for parts."),
    "**Contamination:** Amazon listings are probably in VLM training data, which may favour A. Treat A's results as an upper bound.",
    "**Queries are renders,** not customer photos. The spin set (real studio photos) is a partial check.",
    ("**Catalog text is rich** (brand, model, bullet points). Many real catalogs have only part numbers and terse specs, "
    "which would hurt A, A+R and C."),
    ("**One embedding model** for all main systems. Other models will give other numbers; the point of the benchmark is the "
    "method, not the leaderboard."),
    "**Latency depends on the host, region and provider load** on the day of the run.",
    "**Catalog images are small by default** (long side at most 256 px), which may limit B.",
    ("**The systems index their catalog differently** (one vector per image with max-sim for B, one text vector per product "
    "for A, A+R and C), as each would in a typical implementation."),
    "**Query count is limited** by the number of ABO groups with 3D models. Small accuracy differences may be undetectable.",
    "**Open-weight variant costs are a range** and depend on traffic.",
)

LICENCE = (
    "The data (Amazon Berkeley Objects) is treated as non-commercial, under CC BY-NC 4.0 terms: the bucket's files say "
    "CC BY 4.0, the AWS registry says CC BY-NC 4.0, and the owner decided to apply the stricter terms."
)

WILCOXON_NOTE = (
    "The signed-rank test checks whether the per-query differences are symmetric around zero (its estimand is the "
    "pseudomedian of the differences); it does not test whether the two systems' medians are equal. The effect shown "
    "next to each p-value is the bootstrap CI of the median per-query difference."
)

SEARCH_NOTE = (
    "The `search_ms` contrast (C vs B) compares local index scan time only; the shared query-image embedding is not involved."
)



def multiplicity_note(settings: Mapping[str, Any]) -> str:
    """The family-wise statement of DESIGN.md §6.5 with the alpha and the bound ``analyze`` recorded."""
    return (
        f"The two families are controlled independently, each with Holm-Bonferroni at family-wise alpha "
        f"{number(settings['alpha'])}, not gated one after the other, so the chance of at least one false positive across "
        f"both families together is at most {number(settings['combined_alpha_bound'])}."
    )


def _metrics_table(summary: Mapping[str, Any]) -> str:
    rows = [
        [
            system,
            *(percent_interval(block[m], 1) for m in ("hit@1", "hit@5")),
            decimal_interval(block["mrr@100"], "mean"),
            percent_interval(block["hit@100"], 1),
        ]
        for system, block in summary["systems"].items()
    ]
    return table(["System", "Hit@1", "Hit@5", "MRR@100", "Hit@100"], rows)


def _ceiling(summary: Mapping[str, Any]) -> str:
    systems = summary["systems"]
    if "A" not in systems or "A+R" not in systems:
        return ""
    a, ar = systems["A"], systems["A+R"]
    return (
        "A's Hit@100 is the ceiling of reranking: A+R reorders A's 100 candidates and cannot find a product A's list "
        f"lacks. A Hit@100 {percent_interval(a['hit@100'], 1)}; A+R Hit@1 {percent_interval(ar['hit@1'], 1)}, "
        f"Hit@5 {percent_interval(ar['hit@5'], 1)}."
    )


def _contrast_tables(summary: Mapping[str, Any]) -> list[str]:
    contrasts = summary["contrasts"]
    parts = []
    for name in ("primary", "secondary", "exploratory"):
        rows = contrasts[name]
        if not rows:
            continue
        parts += [f"**{name.capitalize()} contrasts**", "", table(EFFECT_HEADER, [effect_row(r) for r in rows]), ""]
    if not parts:
        parts = ["No contrast was computed."]
    if any(r["metric"] == "search_ms" for name in contrasts for r in contrasts[name]):
        parts += [SEARCH_NOTE]
    return [*parts, ""]


def _tests(summary: Mapping[str, Any]) -> list[str]:
    """The 8 pre-registered tests, on a confirmatory run only; every other row shows effects and CIs, never p-values."""
    if not summary["flags"]["confirmatory"]:
        return ["This run is not confirmatory, so it has no pre-registered tests and no p-value is shown.", ""]
    contrasts = summary["contrasts"]
    rows = [family_test_row(name, r) for name in ("primary", "secondary") for r in contrasts[name]]
    return [
        table(FAMILY_TEST_HEADER, rows),
        "",
        "Exploratory rows (B vs C, A+R, variants, product types) show effects and CIs only.",
        "",
        multiplicity_note(summary["settings"]),
        "",
        WILCOXON_NOTE,
        "",
    ]


def _latency(summary: Mapping[str, Any]) -> list[str]:
    rows, reuse = [], []
    for system, block in summary["systems"].items():
        lat = block["latency_ms"]
        rows.append([system, "total", str(lat["n_latency_eligible"]), ms_interval(lat["median"]), ms_interval(lat["p95"]) + " (approximate)"])
        for stage, values in lat["stages"].items():
            rows.append([system, stage, "", ms_interval(values["median"]), ms_interval(values["p95"]) + " (approximate)"])
        share = block["connection_reuse"]["share_fresh"]
        reuse.append([system, percent(share, 1), str(block["connection_reuse"]["stale_reconnects"])])
    return [
        table(["System", "Stage", "Latency-eligible queries", "Median (95% CI)", "p95 (95% CI)"], rows),
        "",
        ("The p95 intervals are approximate: percentile bootstrap intervals for a tail quantile are unstable on skewed "
        "API latencies, so no conclusion rests on a p95 interval alone."),
        "",
        "![Latency ECDF](plots/latency_ecdf.png) ([SVG](plots/latency_ecdf.svg))",
        "",
        "**Connection reuse**",
        "",
        table(["System", "Share of fresh connections", "Stale reconnects"], reuse),
        "",
    ]


def _cost_cell(block: Mapping[str, Any]) -> list[str]:
    cost = block["cost_per_1000_usd"]
    if cost["total"] is None:
        gpu = cost["gpu_range"]
        if gpu is None:
            return [NOT_AVAILABLE, NOT_AVAILABLE, str(cost["n_completed"])]
        lower = usd_interval(gpu["lower_bound"], "value")
        dedicated = ", ".join(f"{k} queries/day {usd(v, 2)}" for k, v in gpu["dedicated"].items())
        return [f"GPU range: lower bound {lower}; dedicated GPU: {dedicated}", NOT_AVAILABLE, str(cost["n_completed"])]
    parts = ", ".join(f"{k} {usd(v)}" for k, v in sorted(cost["breakdown"].items()))
    return [usd_interval(cost), parts, str(cost["n_completed"])]


def _token_table(summary: Mapping[str, Any]) -> list[str]:
    """Mean tokens and billed units per completed query of A and A+R (DESIGN.md §7.2, §10.4)."""
    rows = [
        [system, column, decimal(mean, 1)]
        for system in ("A", "A+R")
        if system in summary["systems"]
        for column, mean in summary["systems"][system]["token_means"].items()
    ]
    return [
        "**Mean usage per completed query** (tokens and billed units, by `per_query` column)",
        "",
        table(["System", "Column", "Mean"], rows) if rows else "No usage to show.",
        "",
    ]


def _costs(summary: Mapping[str, Any]) -> list[str]:
    spend = summary["actual_spend_usd"]
    by_phase = ", ".join(f"{k} {usd(v)}" for k, v in sorted(spend["by_phase"].items())) or NOT_AVAILABLE
    parts = [
        (
            "The breakdown prices each component (usage times the listed price) per 1,000 queries; the mean usage per "
            "completed query is in the second table."
        ),
        "",
        table(
            ["System", "Cost per 1,000 queries (95% CI)", "Breakdown", "Completed queries"],
            [[s, *_cost_cell(b)] for s, b in summary["systems"].items()],
        ),
        "",
        "![Cost per 1,000](plots/cost_per_1000.png) ([SVG](plots/cost_per_1000.svg))",
        "",
        *_token_table(summary),
    ]
    if summary["cost_contrasts"]:
        parts += [
            "**Cost differences** (mean paired difference of per-query cost per 1,000; no test)",
            "",
            table(
                ["Contrast", "First system", "Second system", "Difference (95% CI)", "Queries"],
                [
                    [
                        f"{c['system_a']} vs {c['system_b']}",
                        usd(c["value_a"]),
                        usd(c["value_b"]),
                        NOT_AVAILABLE if c["delta"] is None else f"{c['delta']:+.3f} USD ({c['delta_ci_lo']:+.3f} to {c['delta_ci_high']:+.3f})",
                        str(c["n_common"]),
                    ]
                    for c in summary["cost_contrasts"]
                ],
            ),
            "",
        ]
    parts += [
        (f"**Actual spend of this run:** {usd(spend['total'])} in total ({by_phase}); local GPU seconds "
        f"{decimal(spend['gpu_seconds_total'], 1)}."),
        "",
        "**One-time indexing cost** (paid: what this build was billed; from scratch: what it would cost without any cache hit)",
        "",
    ]
    rows = []
    for name, entry in summary["indexing_cost"].items():
        paid, scratch = entry["paid"], entry["from_scratch"]
        rows.append(
            [
                name,
                str(paid["tokens"]),
                str(paid["n_calls"]),
                usd(paid["cost_usd"]),
                decimal(scratch["tokens"], 0),
                usd(scratch["cost_usd"]),
                decimal(entry["wall_s_total"], 1),
                str(entry["n_rows"]),
                str(entry["n_duplicate_rows"]),
            ]
        )
    parts += [
        table(
            ["Index", "Paid tokens", "Paid calls", "Paid cost", "From-scratch tokens", "From-scratch cost", "Wall seconds", "Rows", "Duplicate rows"],
            rows,
        )
        if rows
        else "No index cost was recorded.",
        "",
    ]
    return parts


def _errors(summary: Mapping[str, Any]) -> list[str]:
    rows = []
    for system, block in summary["systems"].items():
        excl = block["latency_exclusions"]
        rows.append(
            [system, str(block["failures"]), str(block["refusals"]), str(block["retries"])]
            + [str(excl[k]) for k in ("failure", "refusal", "cache_hit", "retry")]
        )
    parts = [
        table(
            ["System", "Failures", "Refusals", "Retries", "Excluded from latency: failure", "refusal", "cache hit", "retry"],
            rows,
        ),
        "",
    ]
    sens = summary["sensitivity"]
    acc = sens["accuracy_excluding_failures"]
    parts += [
        (f"**Sensitivity: accuracy without the queries that had a transport failure** ({acc['n_queries']} queries kept; "
        "refusals stay in). Effects and CIs only."),
        "",
        table(EFFECT_HEADER, [effect_row(r) for r in acc["contrasts"]]) if acc["contrasts"] else "No contrast.",
        "",
        "**Sensitivity: latency with retried queries included.** Effects and CIs only.",
        "",
        table(
            ["System", "Queries", "Median (95% CI)", "p95 (95% CI)"],
            [
                [s, str(v["n"]), ms_interval(v["median"]), ms_interval(v["p95"]) + " (approximate)"]
                for s, v in sens["latency_including_retries"]["systems"].items()
            ],
        ),
        "",
    ]
    contrasts = sens["latency_including_retries"]["contrasts"]
    if contrasts:
        parts += [table(EFFECT_HEADER, [effect_row(r) for r in contrasts]), ""]
    return parts


def _power(summary: Mapping[str, Any]) -> list[str]:
    power = summary["power"]
    mde = power["mde_by_discordance"]
    parts = [
        (f"{power['n_groups']} usable query groups, alpha {power['alpha']}, 80% power. Minimum detectable Hit@1 "
        "difference by assumed discordance rate:"),
        "",
        table(
            ["Discordance rate", "Minimum detectable difference"],
            [[percent(e["d"]), f"{e['mde'] * 100:.1f} points" if e["reachable"] else "unreachable"] for e in mde],
        ),
        "",
    ]
    at_warn = [e for e in mde if math.isclose(e["d"], WARN_DISCORDANCE, abs_tol=DISCORDANCE_MATCH_TOL)]
    if not at_warn:
        raise ReportError(f"summary.json: power.mde_by_discordance has no entry for the discordance rate {WARN_DISCORDANCE}")
    entry = at_warn[0]
    limit = summary["settings"]["mde_warn_pp"]
    if not entry["reachable"] or entry["mde"] * 100 > limit + _MDE_TOLERANCE:
        parts += ["Small differences could not be detected with this number of queries.", ""]
    observed = power["observed_discordance"]
    if observed:
        parts += [
            "**Observed discordance** (Hit@1)",
            "",
            table(
                ["Contrast", "Discordance rate", "Only first right", "Only second right"],
                [[f"{o['system_a']} vs {o['system_b']}", percent(o["d"], 1), str(o["n_10"]), str(o["n_01"])] for o in observed],
            ),
            "",
        ]
    return parts


def _product_types(summary: Mapping[str, Any]) -> list[str]:
    rows = summary["by_product_type"]
    if not rows:
        return ["No product type to show.", ""]
    return [
        (f"Hit@1 for the {summary['settings']['report']['top_product_types']} most frequent product types among the run's "
        "queries; exploratory, CIs only."),
        "",
        table(
            ["Product type", "Queries", "A", "B", "C"],
            [[md_escape(r["product_type"]), str(r["n"]), *(percent_interval(r["hit@1"][s], 1) for s in ("A", "B", "C"))] for r in rows],
        ),
        "",
    ]


def _variability(summary: Mapping[str, Any]) -> list[str]:
    block = summary["variability"]
    if block is None:
        return ["No caption variability run was given.", ""]
    names = (("top1_instability", "Top-1 product changes between repeats"), ("hit1_instability", "Hit@1 changes between repeats"), ("caption_text_instability", "Caption text changes between repeats"))
    return [
        (f"Variability run {md_escape(str(block['variability_run_id']))}: {block['n_queries']} queries, {block['repeats']} repeats; "
        f"its own spend {usd(block['actual_spend_usd'])}."),
        "",
        table(["Measure", "Share (95% CI)"], [[label, decimal_interval(block[key], "value")] for key, label in names]),
        "",
    ]


def _manifest(summary: Mapping[str, Any]) -> list[str]:
    manifest = summary["manifest"]
    lines = []
    for key in sorted(manifest):
        value = json.dumps(manifest[key], sort_keys=True, ensure_ascii=False)
        lines.append(f"- **{md_escape(key)}:** `{value}`")
    return lines + [""]


def appendix(summary: Mapping[str, Any]) -> str:
    """The appendix of DESIGN.md §7.2 followed by the limitations of §8."""
    variants = summary["manifest"]["variants"]
    sections: list[tuple[str, list[str]]] = [
        ("Metrics per system", [_metrics_table(summary), "", _ceiling(summary), ""]),
        ("Paired differences", _contrast_tables(summary)),
        ("Pre-registered tests", _tests(summary)),
        ("Latency", _latency(summary)),
        ("Cost", _costs(summary)),
        ("Variants", [f"Variants run: {', '.join(variants)}. They appear in the tables above under their IDs; all their contrasts are exploratory." if variants else "No variant was run.", ""]),
        ("Errors, retries and refusals", _errors(summary)),
        ("Sample size", _power(summary)),
        ("Hit@1 by product type", _product_types(summary)),
        ("Caption variability", _variability(summary)),
        ("Manifest", _manifest(summary)),
    ]
    parts = ["# Technical appendix", ""]
    note = preregistration_note(summary)
    if note:
        parts += [note, ""]
    for index, (title, body) in enumerate(sections, start=1):
        parts += [f"## A{index}. {title}", "", *body]
    parts += [f"## A{len(sections) + 1}. Limitations", "", *(f"- {item}" for item in LIMITATIONS), "", LICENCE, ""]
    return "\n".join(parts)
