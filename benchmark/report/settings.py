"""The settings ``analyze`` copied into ``summary.json -> settings`` and the pre-registration note (DESIGN.md §6.5, §10.4).

The report hard-codes no alpha, threshold, quota, metric or contrast: it reads them here.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from benchmark.config import STAGE_ORDER, SYSTEM_IDS, VARIANT_IDS
from benchmark.report.formatting import ReportError, level_label

FAMILY_NAMES = ("primary", "secondary")


def ci_text(summary: Mapping[str, Any]) -> str:
    """The confidence level of the run's intervals as a percentage (``settings.ci_level``)."""
    return level_label(summary["settings"]["ci_level"])


def power_text(summary: Mapping[str, Any]) -> str:
    """The power the sample size check aimed for as a percentage (``settings.power_target``)."""
    return level_label(summary["settings"]["power_target"])


def ordered_systems(present: Mapping[str, Any]) -> list[str]:
    """The keys of a per-system mapping of ``summary.json`` in the order of DESIGN.md §5.2 (A, A+R, B, C, then the variants)."""
    known = (*SYSTEM_IDS, *VARIANT_IDS)
    if unknown := [s for s in present if s not in known]:
        raise ReportError(f"summary.json: unknown system {unknown[0]!r}; expected one of {list(known)}")
    return [s for s in known if s in present]


def ordered_stages(stages: Mapping[str, Any]) -> list[str]:
    """The latency stages of a system in the order of DESIGN.md §5.2 (preprocess, caption, embed, search, rerank)."""
    if unknown := [s for s in stages if s not in STAGE_ORDER]:
        raise ReportError(f"summary.json: unknown latency stage {unknown[0]!r}; expected one of {list(STAGE_ORDER)}")
    return [s for s in STAGE_ORDER if s in stages]


def family_text(families: Mapping[str, Any]) -> str:
    """``primary: Hit@1 for B vs A, C vs A; secondary: ...`` for a ``stats.families`` structure."""
    parts = []
    for name in FAMILY_NAMES:
        family = families[name]
        contrasts = ", ".join(f"{a} vs {b}" for a, b in family["contrasts"])
        parts.append(f"{name} ({family['correction']}): {', '.join(family['metrics'])} for {contrasts}")
    return "; ".join(parts)


def preregistration_note(summary: Mapping[str, Any]) -> str:
    """The statement that the pre-registered families changed after the run; empty when they did not (DESIGN.md §6.5)."""
    if not summary["flags"]["preregistration_changed"]:
        return ""
    settings = summary["settings"]
    at_run = settings["families_at_run"]
    if at_run is None:
        raise ReportError("summary.json: flags.preregistration_changed is true but settings.families_at_run is null")
    return (
        "**The pre-registration was changed after this run.** The families in force when the run was made were: "
        f"{family_text(at_run)}. This analysis used: {family_text(settings['families'])}. Read every test below with "
        "that in mind."
    )
