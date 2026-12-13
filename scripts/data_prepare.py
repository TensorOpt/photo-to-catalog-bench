"""``bench data prepare``: build the gallery, documents and catalog images from ``data/raw/`` (DESIGN.md §3.7, §9.3).

Reads only ``data/raw/`` and writes only ``data/prepared/``; no network, no paid call. Run it after
``bench data fetch``.
"""

from __future__ import annotations

import argparse
import sys

from benchmark.common.logging_setup import get_logger, setup_logging
from benchmark.config import ConfigError, load_config
from benchmark.datasets.prepare import PrepareError, run_prepare

logger = get_logger(__name__)

DEFAULT_CONFIG = "config.yaml"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="path of config.yaml")
    args = parser.parse_args(argv)
    setup_logging()
    try:
        config = load_config(args.config)
        run_prepare(config)
    except FileNotFoundError as exc:  # raised by load_config for a missing config.yaml
        logger.error("file not found: %s", exc.filename)
        return 2
    except ConfigError as exc:
        logger.error("%s", exc)
        return 2
    except PrepareError as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
