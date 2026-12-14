"""``bench cache verify [--sample N]``: re-hash stored requests against their keys (DESIGN.md §5.9, §9.3).

Exits 1 when an entry's stored request no longer matches its key or a stored value is
unreadable. Reads the cache only; the sample is seeded from ``seed`` in ``config.yaml``.
"""

from __future__ import annotations

import argparse
import sys

from benchmark.common.cache import verify_cache
from benchmark.common.logging_setup import get_logger, setup_logging
from benchmark.config import ConfigError
from scripts._cache_cli import load_existing_cache, parse_args
from scripts._cli import EXIT_FAILED, EXIT_OK, EXIT_REFUSED

logger = get_logger(__name__)


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=_non_negative_int, default=None, help="check N random entries, not all")
    args = parse_args(parser, argv)
    setup_logging()
    try:
        config, cache = load_existing_cache(args.config)
    except ConfigError as exc:
        logger.error("%s", exc)
        return EXIT_REFUSED
    try:
        report = verify_cache(cache, sample=args.sample, seed=config.seed)
    finally:
        cache.close()
    summary = (
        f"Checked {report.checked} entries: {len(report.mismatched)} mismatched, "
        f"{len(report.corrupt)} corrupt."
    )
    lines = [summary]
    lines += [f"- mismatched: {ns} {key}" for ns, key in report.mismatched]
    lines += [f"- corrupt: {ns} {key}" for ns, key in report.corrupt]
    sys.stdout.write("\n".join(lines) + "\n")
    return EXIT_OK if report.ok else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
