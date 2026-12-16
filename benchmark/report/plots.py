"""The three plots of the report, as PNG and SVG (DESIGN.md §7.3): Hit@1, Hit@5 and Hit@10 with CIs, latency ECDF, cost per 1,000.

Drawn from ``summary.json`` only (``latency_ms.ecdf_ms`` carries the ECDF values, DESIGN.md §10.4). The figures use
the Agg canvas and fixed file metadata and SVG hash salt, so the same ``summary.json`` gives the same bytes (checked
on the matplotlib of the pinned environment; a matplotlib upgrade may change the bytes).
"""

from __future__ import annotations

import io
from collections.abc import Mapping
from typing import Any

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from benchmark.report.settings import ci_text, ordered_systems

PLOT_DIR = "plots"
PLOT_NAMES = ("hit_at_k", "latency_ecdf", "cost_per_1000")

# Okabe-Ito colours, one per system, fixed so a system has the same colour in every plot.
_COLOURS = {
    "A": "#0072B2",
    "A+R": "#56B4E9",
    "B": "#E69F00",
    "C": "#009E73",
    "a-large": "#CC79A7",
    "a+r-fast": "#D55E00",
    "b-dinov2": "#999999",
    "b-siglip2": "#000000",
}
SVG_HASH_SALT = "photo-to-catalog-bench"
_NAN = float("nan")


def _render(figure: Figure, name: str) -> dict[str, bytes]:
    """``{name.png: bytes, name.svg: bytes}`` of ``figure``."""
    FigureCanvasAgg(figure)
    files = {}
    for extension, metadata in (("png", {"Software": None}), ("svg", {"Date": None})):
        buffer = io.BytesIO()
        with matplotlib.rc_context():
            matplotlib.rcParams["svg.hashsalt"] = SVG_HASH_SALT
            matplotlib.rcParams["svg.fonttype"] = "none"
            figure.savefig(buffer, format=extension, metadata=metadata, dpi=120, bbox_inches="tight")
        files[f"{name}.{extension}"] = buffer.getvalue()
    return files


def _bar_with_ci(summary: Mapping[str, Any]) -> Figure:
    figure = Figure(figsize=(7, 4))
    axes = figure.subplots()
    systems = ordered_systems(summary["systems"])
    metrics = ("hit@1", "hit@5", "hit@10")
    width = 0.8 / max(len(systems), 1)
    for i, system in enumerate(systems):
        means, lower, upper = [], [], []
        for metric in metrics:
            block = summary["systems"][system][metric]
            mean = _NAN if block["mean"] is None else block["mean"] * 100
            means.append(mean)
            lower.append(0.0 if block["mean"] is None else (block["mean"] - block["ci_lo"]) * 100)
            upper.append(0.0 if block["mean"] is None else (block["ci_high"] - block["mean"]) * 100)
        positions = [j + (i - (len(systems) - 1) / 2) * width for j in range(len(metrics))]
        axes.bar(positions, means, width, yerr=[lower, upper], capsize=3, label=system, color=_COLOURS[system])
    axes.set_xticks(range(len(metrics)), ["Hit@1", "Hit@5", "Hit@10"])
    axes.set_ylabel(f"Queries where the right product was found (%), {ci_text(summary)} bootstrap CI")
    axes.set_ylim(0, 100)
    axes.legend(title="System")
    axes.set_title("Found the right product")
    return figure


def _ecdf(summary: Mapping[str, Any]) -> Figure:
    figure = Figure(figsize=(7, 4))
    axes = figure.subplots()
    drawn = 0
    for system in ordered_systems(summary["systems"]):
        block = summary["systems"][system]
        values = block["latency_ms"]["ecdf_ms"]
        if not values:
            continue
        axes.step(values, [(i + 1) / len(values) for i in range(len(values))], where="post", label=system, color=_COLOURS[system])
        drawn += 1
    if drawn == 0:
        axes.text(0.5, 0.5, "no latency-eligible queries", ha="center", va="center", transform=axes.transAxes)
    else:
        axes.legend(title="System")
    axes.set_xlabel("Total latency (ms)")
    axes.set_ylabel("Share of queries")
    axes.set_ylim(0, 1)
    axes.set_title("Total latency, latency-eligible queries")
    return figure


def _cost(summary: Mapping[str, Any]) -> Figure:
    figure = Figure(figsize=(7, 4))
    axes = figure.subplots()
    priced = [
        (s, summary["systems"][s]["cost_per_1000_usd"])
        for s in ordered_systems(summary["systems"])
        if summary["systems"][s]["cost_per_1000_usd"]["total"] is not None
    ]
    if priced:
        totals = [c["total"] for _, c in priced]
        lower = [c["total"] - c["ci_lo"] for _, c in priced]
        upper = [c["ci_high"] - c["total"] for _, c in priced]
        axes.bar([s for s, _ in priced], totals, yerr=[lower, upper], capsize=3, color=[_COLOURS[s] for s, _ in priced])
    else:
        axes.text(0.5, 0.5, "no priced system", ha="center", va="center", transform=axes.transAxes)
    axes.set_ylabel(f"USD per 1,000 queries, {ci_text(summary)} bootstrap CI")
    axes.set_title("Cost per 1,000 searches (per-token systems)")
    return figure


def render_plots(summary: Mapping[str, Any]) -> dict[str, bytes]:
    """The three plots as ``file name -> bytes`` (PNG and SVG of each); nothing is written."""
    files: dict[str, bytes] = {}
    for name, draw in zip(PLOT_NAMES, (_bar_with_ci, _ecdf, _cost), strict=True):
        files.update(_render(draw(summary), name))
    return files
