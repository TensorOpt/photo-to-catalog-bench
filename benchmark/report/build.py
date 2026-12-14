"""``bench report``: ``summary.json`` and its example images in, ``report/`` out (DESIGN.md §7, §9.3, §10.4).

``report`` reads ``summary.json`` and the image files the examples name, and nothing else: no run file, no
prepared data besides those images, no other run (a related run is a link only). It computes no statistic; it
formats what ``summary.json`` holds. The report directory holds ``report.md``, ``examples.html``, ``assets/`` and
``plots/`` and works on its own, without ``data/``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from benchmark.common.logging_setup import get_logger
from benchmark.io_csv import read_summary_json, write_bytes_atomic
from benchmark.report.appendix import appendix
from benchmark.report.examples import copy_assets, examples_html
from benchmark.report.formatting import ReportError
from benchmark.report.main_section import main_section
from benchmark.report.plots import write_plots

logger = get_logger(__name__)

REPORT_DIR = "report"
REPORT_NAME = "report.md"
EXAMPLES_NAME = "examples.html"

_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_REQUIRED_KEYS = (
    "run_id",
    "replay_of",
    "query_set",
    "gallery",
    "n_queries",
    "systems",
    "actual_spend_usd",
    "manifest",
    "contrasts",
    "cost_contrasts",
    "indexing_cost",
    "example_bucket_sizes",
    "examples",
    "power",
    "by_product_type",
    "sensitivity",
    "variability",
    "flags",
)

HIGH_FAILURE_NOTE = (
    "**Analysed above the failure limit.** This run was analysed with `--allow-high-failure-rate`: a main system "
    "failed or was refused for more than the configured share of queries. Read the error counts in the appendix "
    "before trusting any number."
)


def run_link(run_id: str) -> str:
    """The relative link from this report to another run's ``report.md``; ``ReportError`` for an ID that is not a plain name."""
    if not _RUN_ID.match(run_id):
        raise ReportError(f"{run_id!r} is not a run ID (letters, digits, '_', '.' and '-' only)")
    return f"../../{run_id}/{REPORT_DIR}/{REPORT_NAME}"


def _title_block(summary: Mapping[str, Any]) -> list[str]:
    flags, run_id = summary["flags"], summary["run_id"]
    lines = []
    if flags["is_smoke"]:
        lines += [
            f"# Smoke run report: {run_id}",
            "",
            f"**Smoke run: {summary['n_queries']} queries, no conclusions.** Nothing in this report is confirmatory.",
        ]
    elif flags["is_replay"]:
        lines += [f"# Replay report: {run_id}", ""]
    else:
        lines += [f"# Report: run {run_id}"]
    if flags["is_replay"]:
        source = summary["replay_of"]
        lines += [
            (f"This run is a replay of run [{source}]({run_link(source)}): the same query vectors searched again; no new "
            "model call was made except where stated in the cost section.")
        ]
    if not flags["confirmatory"] and not flags["is_smoke"]:
        lines += [
            ("**Not confirmatory.** Only a measured MVR run on the full gallery at small resolution is confirmatory; here "
            "every difference is shown as an effect with its confidence interval and carries no verdict.")
        ]
    if flags["allow_high_failure_rate"]:
        lines += [HIGH_FAILURE_NOTE]
    return [line for entry in lines for line in (entry, "")]


def render_markdown(
    summary: Mapping[str, Any], assets: Mapping[str, str], related_runs: Sequence[str]
) -> str:
    """The text of ``report.md``."""
    links = {r: run_link(r) for r in related_runs}
    parts = [
        *_title_block(summary),
        main_section(summary, assets, related_runs, links),
        appendix(summary, "", []),
    ]
    return "\n".join(parts).rstrip("\n") + "\n"


def build_report(
    summary_path: Path, report_dir: Path, *, related_runs: Sequence[str], base_dir: Path
) -> list[Path]:
    """Write ``report.md``, ``examples.html``, ``assets/`` and ``plots/`` into ``report_dir``; returns the files written.

    Relative image paths of ``summary.json`` are read from ``base_dir`` (the repository root). ``ReportError`` for a
    ``summary.json`` that lacks a key or an image that does not exist, ``FileNotFoundError`` for no ``summary.json``,
    ``ValueError`` for one that is not strict JSON.
    """
    summary = read_summary_json(summary_path)
    missing = [k for k in _REQUIRED_KEYS if k not in summary]
    if missing:
        raise ReportError(f"{summary_path} lacks the keys {missing}: run `bench analyze` with the current code first")
    if summary["run_id"] != summary_path.parent.name:
        raise ReportError(f"{summary_path} belongs to run {summary['run_id']!r}, not {summary_path.parent.name!r}")
    try:
        assets = copy_assets(summary["examples"], base_dir, report_dir)
        written = [
            write_bytes_atomic(report_dir, REPORT_NAME, render_markdown(summary, assets, related_runs).encode("utf-8")),
            write_bytes_atomic(report_dir, EXAMPLES_NAME, examples_html(summary, assets, report_dir).encode("utf-8")),
            *write_plots(summary, report_dir),
        ]
    except KeyError as exc:  # a field the schema of DESIGN.md §10.4 requires is absent
        raise ReportError(f"{summary_path} lacks the field {exc}: it does not follow DESIGN.md §10.4") from exc
    logger.info("reported run %s into %s", summary["run_id"], report_dir)
    return written
