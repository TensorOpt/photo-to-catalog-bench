"""Shared plumbing of the ``bench verify`` commands (DESIGN.md §9.3, §9.6).

Exit codes: 0 when the check passes, 1 when it fails (after its JSON file is written and its summary printed) or
when an API call fails, 2 for a config or prepared-data problem found before any paid call.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from benchmark.common.determinism import derive_rng
from benchmark.common.logging_setup import get_logger, setup_logging
from benchmark.common.models import CallError
from benchmark.config import Config, ConfigError, Prices, load_config, load_prices
from benchmark.providers.inference import HttpClient
from benchmark.verify import VerifyError

logger = get_logger(__name__)

DEFAULT_CONFIG = "config.yaml"
DEFAULT_PRICES = "prices.yaml"

#: What a command runs once the config is loaded: its arguments, the config, the prices if the file exists and the
#: time of the check; returns the exit code.
Check = Callable[[argparse.Namespace, Config, Prices | None, datetime], int]


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Add ``--config`` and ``--prices`` (read only to print a cost when it is set, DESIGN.md §9.6)."""
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="path of config.yaml")
    parser.add_argument(
        "--prices", default=DEFAULT_PRICES, help="path of prices.yaml; read only to print the cost, which needs no price"
    )


def load_prices_if_present(path: str) -> Prices | None:
    """The prices at ``path``, or ``None`` when the file does not exist."""
    return load_prices(path) if Path(path).is_file() else None


def make_http_client(config: Config) -> HttpClient:
    """The HTTP client of a verify command: backoff jitter seeded as ``derive_rng(seed, "http_backoff")``."""
    return HttpClient(config.http, rng=derive_rng(config.seed, "http_backoff"))


def utc_now() -> datetime:
    """The current UTC time, to the second (the command's ``checked_at`` and file timestamp)."""
    return datetime.now(UTC).replace(microsecond=0)


def run_verify_command(parser: argparse.ArgumentParser, argv: list[str] | None, log_name: str, check: Check) -> int:
    """Parse ``argv`` (``parser`` already has the common arguments), load the config and prices, set up logging
    and run ``check``; map its failures to the exit codes of the module docstring."""
    args = parser.parse_args(argv)
    checked_at = utc_now()
    try:
        config = load_config(args.config)
        prices = load_prices_if_present(args.prices)
    except FileNotFoundError as exc:  # raised by the loaders for a missing file; any other one is a bug
        logger.error("file not found: %s", exc.filename)
        return 2
    except ConfigError as exc:
        logger.error("%s", exc)
        return 2
    setup_logging(log_dir=config.paths.logs_dir, timestamp=checked_at.strftime("%Y%m%dT%H%M%SZ"), name=log_name)
    try:
        return check(args, config, prices, checked_at)
    except ConfigError as exc:  # includes PreparedDataError and a missing API key
        logger.error("%s", exc)
        return 2
    except (CallError, VerifyError) as exc:
        logger.error("the check did not finish, no report written: %s", exc)
        return 1
