"""The exit codes of every command and of a finished pass (DESIGN.md §9.3)."""

from __future__ import annotations

#: Success, or an estimate that was asked for.
EXIT_OK = 0
#: A failed run or check (a system above the failure limit, a local model error, a write failure).
EXIT_FAILED = 1
#: A refusal before any paid call (config, price, prepared data, index, progress log, run directory).
EXIT_REFUSED = 2
