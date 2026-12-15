"""``bench index build``: embed a gallery into a FAISS index (DESIGN.md §4.8, §5.5, §9.3, §9.6).

PAID: the cost probe embeds 100 items, and a build embeds every item not yet in the cache. The owner runs it; agents
never do (CLAUDE.md, Guardrails).

``--variant b-dinov2|b-siglip2`` (with ``--index image``) builds the image index of an open-weight variant instead: the
model runs on the local GPU (it needs the optional dependency group and a CUDA or Apple MPS device, detected once; the device is part of the index hash), the usage is GPU seconds priced
from ``prices.yaml -> gpu``, and neither a Cohere key nor a Cohere price is needed. No API is called, but the probe and
the build still need the owner's go-ahead like every other build (they occupy the GPU). The other variants need no index
and ``--index text`` has no variant: both are refused at once (exit 2).

Without ``--confirm-cost`` it embeds a seeded sample of 100 items through the cache, logs them to ``probe_log.jsonl``,
logs a token and dollar estimate for the whole index and exits. With ``--confirm-cost`` it builds the index into
``indexes/<index_id>/``; a directory that already holds a complete matching index is left untouched. It needs prices for
the embedding model before any request, writes only below ``paths.index_dir`` and the cache, and logs to
``logs/index_build_{ts}.log``. Exits 1 when a batch fails (the cache keeps what was stored; run it again to resume), 2
for a config, price or prepared-data problem found before a paid call.
"""

from __future__ import annotations

import argparse
import sys

from benchmark.common.cache import DiskCache
from benchmark.common.logging_setup import get_logger, setup_logging
from benchmark.common.timestamps import timestamp_of
from benchmark.config import VARIANT_IDS, ConfigError, load_config, load_prices
from benchmark.datasets.prepared import GALLERIES
from benchmark.index import (
    INDEX_KINDS,
    IndexBuildError,
    IndexIntegrityError,
    build_index,
    existing_index,
    make_cohere_embedder,
    make_local_embedder,
    plan_build,
)
from benchmark.providers.local_image import load_variant
from scripts._cli import (
    DEFAULT_CONFIG,
    DEFAULT_PRICES,
    EXIT_FAILED,
    EXIT_OK,
    EXIT_REFUSED,
    make_http_client,
    utc_now,
)

logger = get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, choices=INDEX_KINDS, help="the text index (A, A+R, C) or the image index (B)")
    parser.add_argument("--gallery", required=True, choices=GALLERIES, help="the gallery to index")
    parser.add_argument(
        "--variant", choices=VARIANT_IDS, help="build the image index of an open-weight variant (b-dinov2 or b-siglip2) on the GPU"
    )
    parser.add_argument("--confirm-cost", action="store_true", help="build the index; without it, probe and log the estimate")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="path of config.yaml")
    parser.add_argument("--prices", default=DEFAULT_PRICES, help="path of prices.yaml (required: the budget guard needs prices)")
    args = parser.parse_args(argv)
    started = utc_now()
    try:
        config = load_config(args.config)
        prices = load_prices(args.prices)
    except FileNotFoundError as exc:  # raised by the loaders for a missing file; any other one is a bug
        logger.error("file not found: %s", exc.filename)
        return EXIT_REFUSED
    except ConfigError as exc:
        logger.error("%s", exc)
        return EXIT_REFUSED
    setup_logging(log_dir=config.paths.logs_dir, timestamp=timestamp_of(started), name="index_build")
    try:
        # Every check, before any request; a variant's model is loaded last, once the cheaper checks pass.
        plan = plan_build(config, prices, index=args.index, gallery=args.gallery, variant=args.variant, load=load_variant)
        if plan.variant is None:
            config.models.embed.api_key.value()  # a missing key stops the command before the cache file is created
        if existing_index(plan) is not None:
            logger.info("index %s is complete and matches the current settings; nothing to do", plan.settings.index_id)
            return EXIT_OK
        cache = DiskCache(config.paths.cache_file)
        try:
            if plan.variant is not None:
                build_index(plan, make_local_embedder(config, cache, plan.variant), confirm_cost=args.confirm_cost)
            else:
                http = make_http_client(config)
                try:
                    build_index(plan, make_cohere_embedder(config, http, cache, index=args.index), confirm_cost=args.confirm_cost)
                finally:
                    http.close()
        finally:
            cache.close()
    except ConfigError as exc:  # includes PreparedDataError and a missing API key
        logger.error("%s", exc)
        return EXIT_REFUSED
    except (IndexBuildError, IndexIntegrityError) as exc:
        logger.error("%s", exc)
        return EXIT_FAILED
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
