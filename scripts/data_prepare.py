"""``bench data prepare``: build everything the later commands read from ``data/raw/`` (DESIGN.md §3.2 to §3.7, §9.3).

Writes the gallery and its documents, the relevance groups, the catalog images, the MVR queries and, unless
``dataset.spin.max_queries`` is 0, the spin queries, plus ``exclusions.csv`` and ``prepare_meta.json``. Reads only
``data/raw/`` and writes only ``data/prepared/``; no network, no paid call. Run it after ``bench data fetch``.
It deletes ``prepare_meta.json`` first and writes it last, so a failed run leaves none (§3.7), and logs to
``logs/data_prepare_{ts}.log``.
"""

from __future__ import annotations

import argparse
import sys

from benchmark.common.logging_setup import get_logger, setup_logging
from benchmark.config import ConfigError, load_config
from benchmark.datasets.prepare import PrepareError, run_prepare
from scripts._cli import EXIT_FAILED, EXIT_OK, EXIT_REFUSED

logger = get_logger(__name__)

DEFAULT_CONFIG = "config.yaml"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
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
        setup_logging(log_dir=config.paths.logs_dir, name="data_prepare")
        run_prepare(config)
    except ConfigError as exc:
        logger.error("%s", exc)
        return EXIT_REFUSED
    except PrepareError as exc:
        logger.error("%s", exc)
        return EXIT_FAILED
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
