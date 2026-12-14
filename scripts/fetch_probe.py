"""``bench data fetch-probe [--levels N...] [--duration S]``: find the best ``http.fetch_workers`` (DESIGN.md §3.1, §9.3).

For each worker count it runs that many threads of 512-byte ``Range`` reads on the render archive for
``--duration`` seconds, without retries, and logs the reads per second and the failed reads of each level,
then the level with the highest throughput and no failure. Free (public bucket, a few MB of traffic per
level); it writes nothing under ``data/``. Run it while no fetch is running, or the two share the line.
"""

from __future__ import annotations

import argparse
import math
import sys

from benchmark.common.logging_setup import get_logger, setup_logging
from benchmark.config import ConfigError, load_config
from benchmark.datasets.fetch import FetchError
from benchmark.datasets.fetch_probe import DEFAULT_DURATION_S, DEFAULT_LEVELS, run_probe
from scripts._cli import DEFAULT_CONFIG, EXIT_FAILED, EXIT_OK, EXIT_REFUSED

logger = get_logger(__name__)


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if not (value > 0 and math.isfinite(value)):
        raise argparse.ArgumentTypeError(f"must be a finite number greater than 0, got {value}")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="path of config.yaml")
    parser.add_argument(
        "--levels", nargs="+", type=_positive_int, default=list(DEFAULT_LEVELS), metavar="N",
        help="worker counts to probe, in this order (default: %(default)s)",
    )  # fmt: skip
    parser.add_argument(
        "--duration", type=_positive_float, default=DEFAULT_DURATION_S, metavar="S", help="seconds per level (default: %(default)s)"
    )
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except FileNotFoundError as exc:  # raised by load_config for a missing config.yaml; any other one is a bug
        logger.error("config file not found: %s", exc.filename)
        return EXIT_REFUSED
    except ConfigError as exc:
        logger.error("%s", exc)
        return EXIT_REFUSED
    try:
        setup_logging(log_dir=config.paths.logs_dir, name="fetch_probe")
        run_probe(config, args.levels, args.duration)
    except FetchError as exc:
        logger.error("%s", exc)
        return EXIT_FAILED
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
