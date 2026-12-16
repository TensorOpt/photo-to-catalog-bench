"""``bench data customer``: the customer photo query set (DESIGN.md §3.8, §9.3).

Exactly one of two steps, both free (no paid call):

- ``--fetch N`` chooses the candidate photos (one per relevance group, in a seeded walk of the groups) and downloads
  the first ``N`` of the walk into ``data/raw/customer_photos/`` (``candidates.csv``, ``photos/``), continuing after the
  rows an earlier call wrote. It reads the review matches under ``data/raw/customer_photos/matches/`` and the prepared
  gallery, and needs a finished ``bench data prepare``.
- ``--build`` reads ``labels.csv`` (the reader's labels, same directory) and writes ``queries_customer.csv``,
  ``queries/customer/`` and ``customer_meta.json`` into ``data/prepared/``. It changes no file of ``prepare``.

Logs to ``logs/data_customer_{ts}.log``. Exit 0, 1 when a photo could not be fetched or the matches, candidates or
labels are not as DESIGN.md §3.8 requires, 2 for a config problem or missing prepared data.
"""

from __future__ import annotations

import argparse
import sys

from benchmark.common.logging_setup import get_logger, setup_logging
from benchmark.config import ConfigError, load_config
from benchmark.datasets.customer import CustomerError, build_customer, fetch_candidates
from scripts._cli import EXIT_FAILED, EXIT_OK, EXIT_REFUSED

logger = get_logger(__name__)

DEFAULT_CONFIG = "config.yaml"


def _positive(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not at least 1")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    step = parser.add_mutually_exclusive_group(required=True)
    step.add_argument("--fetch", type=_positive, metavar="N", help="download the first N photos of the walk")
    step.add_argument("--build", action="store_true", help="build the query set from labels.csv")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="path of config.yaml")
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
        setup_logging(log_dir=config.paths.logs_dir, name="data_customer")
        if args.build:
            build_customer(config)
        else:
            fetch_candidates(config, args.fetch)
    except ConfigError as exc:  # includes PreparedDataError
        logger.error("%s", exc)
        return EXIT_REFUSED
    except CustomerError as exc:
        logger.error("%s", exc)
        return EXIT_FAILED
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
