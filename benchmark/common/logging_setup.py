"""Console + file logging setup, shared by the harness and the eval scripts.

Use logging everywhere instead of ``print()`` (see CLAUDE.md). Call
:func:`setup_logging` once at program start to attach a console handler (stderr)
and a per-run file handler at ``logs/{name}_{timestamp}.log`` (``name`` is ``run`` unless a command passes its own); obtain module
loggers with :func:`get_logger`.

This is a cross-cutting leaf utility: it imports only the standard library and
may be imported by any module.

Copied from TensorOpt/search-rag-evaluation at commit af05a46 (DESIGN.md §10.1);
the code changes are ``datetime.UTC`` in place of ``timezone.utc`` and the ``name`` parameter
(``data_fetch`` and ``data_prepare`` log to their own files, DESIGN.md §9.3).
"""

from __future__ import annotations

import logging
import os
from datetime import UTC, datetime
from pathlib import Path

from benchmark.common.timestamps import timestamp_of

DEFAULT_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"

#: The handlers the last :func:`setup_logging` call installed on the root logger, and the log file it opened.
_installed: list[logging.Handler] = []
_log_path: Path | None = None


def setup_logging(
    level: str | int | None = None,
    *,
    log_dir: str | Path = "logs",
    timestamp: str | None = None,
    name: str = "run",
) -> Path | None:
    """Configure root logging: console (stderr) plus a per-run file ``{log_dir}/{name}_{timestamp}.log``.

    - ``level`` defaults to the ``LOG_LEVEL`` env var or ``INFO``.
    - ``timestamp`` defaults to the current UTC time as ``YYYYMMDDTHHMMSSZ``
      (the run ID convention, DESIGN.md §5.7); pass the run's timestamp to align the log
      file name with that run's CSV artifacts.
    - ``name`` is ``run`` for the harness; the data commands pass ``data_fetch`` and ``data_prepare``.
    - Set ``LOG_TO_FILE=0`` to disable the file handler (console only).

    Each call replaces the handlers of the previous call (and closes its file), so two entry points in one
    process, as in a test session, each get their own log file and no handler is added twice.
    Returns the log file path, or ``None`` when file logging is disabled.
    """
    global _log_path
    root = logging.getLogger()
    for handler in _installed:
        root.removeHandler(handler)
        handler.close()
    _installed.clear()
    _log_path = None

    root.setLevel(level or os.environ.get("LOG_LEVEL", "INFO").upper())
    fmt = logging.Formatter(DEFAULT_FORMAT)

    console = logging.StreamHandler()  # stderr
    console.setFormatter(fmt)
    root.addHandler(console)
    _installed.append(console)

    if os.environ.get("LOG_TO_FILE", "1") != "0":
        ts = timestamp or timestamp_of(datetime.now(UTC))
        directory = Path(log_dir)
        directory.mkdir(parents=True, exist_ok=True)
        _log_path = directory / f"{name}_{ts}.log"
        file_handler = logging.FileHandler(_log_path, encoding="utf-8")
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
        _installed.append(file_handler)

    return _log_path


def get_logger(name: str) -> logging.Logger:
    """Return a module logger; pair with :func:`setup_logging` at program start."""
    return logging.getLogger(name)
