"""``bench data fetch [--allow-large-fetch]``: download the ABO data the benchmark needs (DESIGN.md §3.1, §9.3).

Downloads several GB from the public bucket into ``data/raw/`` and is resumable; running it needs the
owner's go-ahead (CLAUDE.md, Guardrails). ``--allow-large-fetch`` is required when the ``full`` gallery is
configured at ``original`` resolution (about 110 GB of originals).
"""

from __future__ import annotations

import argparse
import sys

from benchmark.common.logging_setup import get_logger, setup_logging
from benchmark.config import ConfigError, load_config
from benchmark.datasets.fetch import FetchError, run_fetch
from scripts._cli import EXIT_FAILED, EXIT_OK, EXIT_REFUSED

logger = get_logger(__name__)

DEFAULT_CONFIG = "config.yaml"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="path of config.yaml")
    parser.add_argument(
        "--allow-large-fetch",
        action="store_true",
        help="fetch all original images (about 110 GB) when defaults.catalog_images.full is 'original'",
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
        setup_logging(log_dir=config.paths.logs_dir, name="data_fetch")
        run_fetch(config, allow_large_fetch=args.allow_large_fetch)
    except ConfigError as exc:
        logger.error("%s", exc)
        return EXIT_REFUSED
    except FetchError as exc:
        logger.error("%s", exc)
        return EXIT_FAILED
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
