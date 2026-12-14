"""``bench cache stats``: entries and stored size per namespace (DESIGN.md §5.9, §9.3).

Reads the cache only.
"""

from __future__ import annotations

import argparse
import sys

from benchmark.common.logging_setup import get_logger, setup_logging
from benchmark.config import ConfigError
from scripts._cache_cli import load_existing_cache, parse_args
from scripts._cli import EXIT_OK, EXIT_REFUSED

logger = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argparse.ArgumentParser(description=__doc__), argv)
    setup_logging()
    try:
        _, cache = load_existing_cache(args.config)
    except ConfigError as exc:
        logger.error("%s", exc)
        return EXIT_REFUSED
    try:
        stats = cache.stats()
    finally:
        cache.close()
    lines = ["| namespace | entries | stored bytes |", "|---|---:|---:|"]
    lines += [f"| {s.namespace} | {s.entries} | {s.stored_bytes} |" for s in stats]
    lines.append(f"| total | {sum(s.entries for s in stats)} | {sum(s.stored_bytes for s in stats)} |")
    sys.stdout.write("\n".join(lines) + "\n")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
