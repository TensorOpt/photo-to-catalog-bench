"""``bench replay``: new rankings for an existing run from its recorded inputs (DESIGN.md §5.9, §9.3, §9.6).

Free by default: the cache is opened ``read_only`` and nothing is called. Searches every query of ``--run`` again from
its recorded captions and vectors, keeps the recorded rerank scores wherever A's top documents are unchanged, and
writes a new ``runs/<ts>/`` with ``run_mode = replay`` and ``replay_of``. Timings and usage are copied from the source
run; a replay never comes with fresh latency numbers.

A changed top set needs rerank scores for documents the source run never scored. They come from the cache; a missing
pair aborts the replay and lists the keys.

- ``--fill-missing-rerank`` (PAID; the owner runs it, agents never do, CLAUDE.md Guardrails): scores the missing pairs
  live (cache ``read_write``), with the recorded caption, for Pro and, when the source run had it, Fast. It needs
  ``prices.yaml`` and ``COHERE_API_KEY``. It searches every query locally first, counts the missing pairs and logs the
  estimated cost; it stops there unless ``--confirm-cost`` is given.
- ``--confirm-cost`` goes only with ``--fill-missing-rerank``.

Exit codes: 0 success (or the estimate, when ``--confirm-cost`` is missing), 1 when a live fill-in call fails (no run
directory is written; the pairs scored so far stay cached), 2 for a refused replay: a config, price, source-run or
index problem, or missing rerank scores without ``--fill-missing-rerank``. Logs to ``logs/replay_{ts}.log``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from datetime import datetime

from benchmark.budget import estimate_replay_fill, require_replay_prices
from benchmark.common.cache import CacheCorruptionError
from benchmark.common.logging_setup import get_logger, setup_logging
from benchmark.config import ConfigError, load_config, load_prices
from benchmark.index import IndexIntegrityError
from benchmark.replay import (
    MissingRerankScoresError,
    ReplayFillError,
    ReplayInputError,
    execute_replay,
    plan_replay,
)
from benchmark.runner import make_client_factory
from scripts._cli import DEFAULT_CONFIG, DEFAULT_PRICES, make_http_client, utc_now

logger = get_logger(__name__)

EXIT_FAILED = 1
EXIT_REFUSED = 2
_TIMESTAMP = "%Y%m%dT%H%M%SZ"


def _clock(first: datetime) -> Callable[[], datetime]:
    """A clock whose first reading is ``first``, so the run's ID and the log file's timestamp are one."""
    pending = [first]
    return lambda: pending.pop() if pending else utc_now()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, metavar="RUN_ID", help="the materialised run to replay")
    parser.add_argument("--fill-missing-rerank", action="store_true", help="PAID: score missing rerank pairs live")
    parser.add_argument("--confirm-cost", action="store_true", help="run the fill-in after its estimate")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="path of config.yaml")
    parser.add_argument("--prices", default=DEFAULT_PRICES, help="path of prices.yaml (read with --fill-missing-rerank)")
    args = parser.parse_args(argv)
    started = utc_now()
    try:
        config = load_config(args.config)
        if args.confirm_cost and not args.fill_missing_rerank:
            raise ConfigError("--confirm-cost goes with --fill-missing-rerank: a replay without it calls nothing")
    except FileNotFoundError as exc:  # raised by the loaders for a missing file; any other one is a bug
        logger.error("file not found: %s", exc.filename)
        return EXIT_REFUSED
    except ConfigError as exc:
        logger.error("%s", exc)
        return EXIT_REFUSED
    setup_logging(log_dir=config.paths.logs_dir, timestamp=started.strftime(_TIMESTAMP), name="replay")
    http = make_http_client(config)
    try:
        make_clients = make_client_factory(config, http)
        plan = plan_replay(config, args.run, fill_missing_rerank=args.fill_missing_rerank, make_clients=make_clients)
        if args.fill_missing_rerank:
            prices = load_prices(args.prices)
            require_replay_prices(config, prices, plan.source.variants)
            if plan.missing:
                logger.info("%d rerank pair(s) are missing from the cache", plan.n_missing_pairs)
                logger.info("%s", estimate_replay_fill(config, prices, plan.demands).describe())
                if not args.confirm_cost:
                    logger.info("nothing was run: pass --confirm-cost to score them live for this estimate")
                    return 0
                config.models.rerank.api_key.value()  # a missing key stops here, before any run directory
        execute_replay(plan, make_clients=make_clients, now=_clock(started))
    except FileNotFoundError as exc:
        logger.error("file not found: %s", exc.filename)
        return EXIT_REFUSED
    except (ConfigError, IndexIntegrityError, ReplayInputError, MissingRerankScoresError) as exc:  # includes PreparedDataError
        logger.error("%s", exc)
        return EXIT_REFUSED
    except (ReplayFillError, CacheCorruptionError) as exc:
        logger.error("%s", exc)
        return EXIT_FAILED
    finally:
        http.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
