"""The settings ``analyze`` copied into ``summary.json -> settings`` and the pre-registration note (DESIGN.md §6.5, §10.4).

The report hard-codes no alpha, threshold, quota, metric or contrast: it reads them here.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from benchmark.report.formatting import ReportError

FAMILY_NAMES = ("primary", "secondary")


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
