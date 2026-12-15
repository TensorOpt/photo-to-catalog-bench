"""``bench report``: ``summary.json`` and its example images in, ``report/`` out (DESIGN.md §7, §9.3, §10.4).

``report`` reads ``summary.json`` and the image files the examples name, and nothing else: no run file, no
prepared data besides those images, no other run (a related run is a link only). It computes no statistic; it
formats what ``summary.json`` holds. The report directory holds ``report.md``, ``examples.html``, ``assets/`` and
``plots/`` and works on its own, without ``data/``.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from benchmark.common.logging_setup import get_logger
from benchmark.io_csv import SUMMARY_KEYS, read_summary_json, write_bytes_atomic
from benchmark.report.appendix import appendix
from benchmark.report.examples import (
    ASSETS_DIR,
    Image,
    examples_html,
    load_images,
    write_assets,
)
from benchmark.report.formatting import ReportError
from benchmark.report.main_section import main_section
from benchmark.report.plots import PLOT_DIR, render_plots

logger = get_logger(__name__)

REPORT_DIR = "report"
REPORT_NAME = "report.md"
EXAMPLES_NAME = "examples.html"

_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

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
    paragraphs = []
    if flags["is_smoke"]:
        paragraphs += [
            f"# Smoke run report: {run_id}",
            f"**Smoke run: {summary['n_queries']} queries, no conclusions.** Nothing in this report is confirmatory.",
        ]
    elif flags["is_replay"]:
        paragraphs += [f"# Replay report: {run_id}"]
    else:
        paragraphs += [f"# Report: run {run_id}"]
    if flags["is_replay"]:
        source = summary["replay_of"]
        paragraphs += [
            (f"This run is a replay of run [{source}]({run_link(source)}): the same query vectors searched again; no new "
            "model call was made except where stated in the cost section.")
        ]
    if not flags["confirmatory"] and not flags["is_smoke"]:
        paragraphs += [
            ("**Not confirmatory.** Only the one pre-registered run (the first measured MVR run on the full gallery at "
            "small resolution, and its direct replays) is confirmatory; here "
            "every difference is shown as an effect with its confidence interval and carries no verdict.")
        ]
    if flags["allow_high_failure_rate"]:
        paragraphs += [HIGH_FAILURE_NOTE]
    return [line for paragraph in paragraphs for line in (paragraph, "")]


def render_markdown(
    summary: Mapping[str, Any], images: Mapping[str, Image], related_runs: Sequence[str]
) -> str:
    """The text of ``report.md``."""
    links = {r: run_link(r) for r in related_runs}
    parts = [
        *_title_block(summary),
        main_section(summary, images),
        appendix(summary, related_runs, links),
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
    missing = sorted(SUMMARY_KEYS - set(summary))
    if missing:
        raise ReportError(f"{summary_path} lacks the keys {missing}: run `bench analyze` with the current code first")
    if summary["run_id"] != summary_path.parent.name:
        raise ReportError(f"{summary_path} belongs to run {summary['run_id']!r}, not {summary_path.parent.name!r}")
    try:
        # Everything is checked and rendered in memory first: a refused report leaves the previous one untouched.
        images = load_images(summary["examples"], base_dir)
        files = {
            REPORT_NAME: render_markdown(summary, images, related_runs).encode("utf-8"),
            EXAMPLES_NAME: examples_html(summary, images).encode("utf-8"),
            **{f"{PLOT_DIR}/{name}": data for name, data in render_plots(summary).items()},
        }
    except KeyError as exc:  # a field the schema of DESIGN.md §10.4 requires is absent
        raise ReportError(f"{summary_path} lacks the field {exc}: it does not follow DESIGN.md §10.4") from exc
    for directory in (ASSETS_DIR, PLOT_DIR):  # the report owns these two: rewrite them whole, no stale file stays
        if (report_dir / directory).exists():
            shutil.rmtree(report_dir / directory)  # any OSError propagates: a half-cleared report must not look written
    write_assets(images, report_dir)
    written = [write_bytes_atomic(report_dir / Path(name).parent, Path(name).name, data) for name, data in files.items()]
    logger.info("reported run %s into %s", summary["run_id"], report_dir)
    return written
