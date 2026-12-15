"""Number and text formatting of the report (DESIGN.md §7).

Pure functions on values read from ``summary.json``; nothing here computes a statistic. A missing value (``None``,
which ``analyze`` writes for an empty denominator, DESIGN.md §10.4) is shown as ``n/a``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

NOT_AVAILABLE = "n/a"
RANGE_DASH = "–"

# The characters that would start Markdown or HTML markup inside a table cell or a sentence.
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_\[\]<>|#])")


class ReportError(Exception):
    """``summary.json`` or an image it names cannot be reported on (missing key, missing file, unusable value)."""


def md_escape(text: str) -> str:
    """``text`` safe inside a Markdown table cell or sentence: one line, markup characters escaped."""
    return _MARKDOWN_SPECIAL.sub(r"\\\1", " ".join(text.split()))


def percent(value: float | None, digits: int = 0) -> str:
    """A share in [0, 1] as ``41%``."""
    return NOT_AVAILABLE if value is None else f"{value * 100:.{digits}f}%"


#: A share within this distance of 0 or 1 counts as exactly 0 or 1 (DESIGN.md §6.4); far below 1/n for any query count.
_EXACT_SHARE_TOLERANCE = 1e-9


def faster_share(value: float | None) -> str:
    """A share of queries (in [0, 1]) with one decimal; 100% or 0% only when exactly 1 or 0, otherwise
    ``more than 99.9%`` or ``less than 0.1%`` where one decimal would round to them (DESIGN.md §6.4)."""
    if value is None:
        return NOT_AVAILABLE
    if value >= 1 - _EXACT_SHARE_TOLERANCE:
        return "100%"
    if value <= _EXACT_SHARE_TOLERANCE:
        return "0%"
    text = percent(value, 1)
    if text == "100.0%":
        return "more than 99.9%"
    if text == "0.0%":
        return "less than 0.1%"
    return text


def percent_interval(block: Mapping[str, Any], digits: int = 0) -> str:
    """``41% (38-44%)`` from a ``{mean, ci_lo, ci_high}`` block."""
    if block["mean"] is None:
        return NOT_AVAILABLE
    lo, high = block["ci_lo"] * 100, block["ci_high"] * 100
    return f"{block['mean'] * 100:.{digits}f}% ({lo:.{digits}f}{RANGE_DASH}{high:.{digits}f}%)"


def plural_queries(n: int) -> str:
    return f"{n} query" if n == 1 else f"{n} queries"


def number(value: float) -> str:
    """A setting such as alpha or a threshold without trailing zeros (``0.05``, ``8``)."""
    return f"{value:g}"


def decimal(value: float | None, digits: int = 3) -> str:
    return NOT_AVAILABLE if value is None else f"{value:.{digits}f}"


def decimal_interval(block: Mapping[str, Any], key: str, digits: int = 3) -> str:
    """``0.412 (0.381-0.443)`` from a block whose point value is ``block[key]``."""
    if block[key] is None:
        return NOT_AVAILABLE
    return f"{block[key]:.{digits}f} ({block['ci_lo']:.{digits}f}{RANGE_DASH}{block['ci_high']:.{digits}f})"


def seconds(ms: float | None) -> str:
    """A latency given in milliseconds as seconds, ``2.10 s``."""
    return NOT_AVAILABLE if ms is None else f"{ms / 1000:.2f} s"


def milliseconds(ms: float | None) -> str:
    return NOT_AVAILABLE if ms is None else f"{ms:.0f} ms"


def level_label(level: float) -> str:
    """A level in [0, 1] as a percentage, for ``settings.ci_level`` and ``settings.power_target``."""
    return f"{level * 100:g}%"


def ms_interval(block: Mapping[str, Any]) -> str:
    """``2100 ms (1900-2300)`` from a ``{value, ci_lo, ci_high}`` block."""
    if block["value"] is None:
        return NOT_AVAILABLE
    return f"{block['value']:.0f} ms ({block['ci_lo']:.0f}{RANGE_DASH}{block['ci_high']:.0f})"


def p95_interval(block: Mapping[str, Any]) -> str:
    """``ms_interval`` of a p95 block, marked approximate when ``summary.json`` says so (``approximate``, DESIGN.md §6.2)."""
    return ms_interval(block) + (" (approximate)" if block["approximate"] else "")


def usd(value: float | None, digits: int = 3) -> str:
    return NOT_AVAILABLE if value is None else f"${value:.{digits}f}"


def usd_interval(block: Mapping[str, Any], key: str = "total", digits: int = 3) -> str:
    if block[key] is None:
        return NOT_AVAILABLE
    return f"${block[key]:.{digits}f} (${block['ci_lo']:.{digits}f}{RANGE_DASH}${block['ci_high']:.{digits}f})"


def signed(value: float, digits: int) -> str:
    """``value`` with its sign (``+4.0``, ``-120``); a negative value that rounds to zero shows ``+0``, never ``-0``."""
    text = f"{value:+.{digits}f}"
    rounds_to_zero = not any(digit in text for digit in "123456789")  # decided on the text rounding gave
    return "+" + text[1:] if rounds_to_zero else text


def p_value(value: float | None) -> str:
    if value is None:
        return NOT_AVAILABLE
    return "<0.0001" if value < 0.0001 else f"{value:.4f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    """A Markdown table; cells are used as given (escape text with :func:`md_escape` first)."""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)
