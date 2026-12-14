"""Helpers shared by the command modules under ``scripts/`` (DESIGN.md §9.3)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

from benchmark.common.determinism import derive_rng
from benchmark.common.exit_codes import EXIT_FAILED, EXIT_OK, EXIT_REFUSED
from benchmark.config import Config
from benchmark.providers.inference import HttpClient

DEFAULT_CONFIG = "config.yaml"
DEFAULT_PRICES = "prices.yaml"
__all__ = ["DEFAULT_CONFIG", "DEFAULT_PRICES", "EXIT_FAILED", "EXIT_OK", "EXIT_REFUSED", "make_http_client", "starting_clock", "utc_now"]



def make_http_client(config: Config) -> HttpClient:
    """The HTTP client of a command: backoff jitter seeded as ``derive_rng(seed, "http_backoff")``."""
    return HttpClient(config.http, rng=derive_rng(config.seed, "http_backoff"))


def utc_now() -> datetime:
    """The current UTC time, to the second (a command's start time and file timestamp)."""
    return datetime.now(UTC).replace(microsecond=0)


def starting_clock(first: datetime, later: Callable[[], datetime] = utc_now) -> Callable[[], datetime]:
    """A clock whose first reading is ``first``, so the run's ID and the log file's timestamp are one; then ``later()``."""
    pending = [first]
    return lambda: pending.pop() if pending else later()
