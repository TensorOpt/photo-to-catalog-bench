"""``bench cache purge --namespace <ns>``: delete every entry of one namespace (DESIGN.md §5.9, §9.3).

The one command that deletes cache entries, which were paid for. It matches the namespace
exactly (``embed_text/embed-v5.0-pro``, not a prefix) and exits 1 when nothing matched, so a
typo is visible.
"""

from __future__ import annotations

import argparse
import sys

from benchmark.common.logging_setup import get_logger, setup_logging
from benchmark.config import ConfigError
from scripts._cache_cli import load_existing_cache, parse_args

logger = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--namespace", required=True, help="exact namespace, e.g. rerank/rerank-v5.0-pro")
    args = parse_args(parser, argv)
    setup_logging()
    try:
        _, cache = load_existing_cache(args.config)
    except ConfigError as exc:
        logger.error("%s", exc)
        return 2
    try:
        deleted = cache.delete_namespace(args.namespace)
    finally:
        cache.close()
    if deleted == 0:
        logger.error("no entries in namespace %r; nothing deleted", args.namespace)
        return 1
    logger.info("deleted %d entries of namespace %r", deleted, args.namespace)
    return 0


if __name__ == "__main__":
    sys.exit(main())
