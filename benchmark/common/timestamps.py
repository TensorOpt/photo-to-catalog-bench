"""The one timestamp format of run IDs, log files and verify files (DESIGN.md §5.7, §9.3)."""

from __future__ import annotations

from datetime import UTC, datetime

#: ``20261214T101500Z``: the run ID, and the ``{ts}`` of ``run_config_{ts}.json`` and of the log and verify files.
TIMESTAMP_FORMAT = "%Y%m%dT%H%M%SZ"


def timestamp_of(moment: datetime) -> str:
    """``moment`` in UTC in the :data:`TIMESTAMP_FORMAT` (``moment`` must be timezone-aware)."""
    return moment.astimezone(UTC).strftime(TIMESTAMP_FORMAT)
