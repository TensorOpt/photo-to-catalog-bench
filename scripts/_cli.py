"""Helpers shared by the command modules under ``scripts/`` (DESIGN.md §9.3)."""

from __future__ import annotations

from datetime import UTC, datetime

from benchmark.common.determinism import derive_rng
from benchmark.config import Config
from benchmark.providers.inference import HttpClient

DEFAULT_CONFIG = "config.yaml"
DEFAULT_PRICES = "prices.yaml"


def make_http_client(config: Config) -> HttpClient:
    """The HTTP client of a command: backoff jitter seeded as ``derive_rng(seed, "http_backoff")``."""
    return HttpClient(config.http, rng=derive_rng(config.seed, "http_backoff"))


def utc_now() -> datetime:
    """The current UTC time, to the second (a command's start time and file timestamp)."""
    return datetime.now(UTC).replace(microsecond=0)
