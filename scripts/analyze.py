"""``bench analyze``: metrics, comparisons, costs and ``summary.json`` of a materialised run (DESIGN.md §5.4, §6, §9.3, §10.4).

Free: it reads persisted files only, never calls a model and needs no API key and no network. Writes
``metrics_{ts}.csv``, ``comparison_{ts}.csv``, ``latency_comparison_{ts}.csv``, ``analysis_{ts}.json`` and
``summary.json`` into ``runs/<run_id>/`` and modifies no other file of the run.

- ``--variability-run <run_id>``: adds the caption variability shares of a variability run made from ``--run``.
- ``--allow-high-failure-rate``: analyse a run in which a main system failed or was refused for more than
  ``run.max_failure_rate`` of the queries (the flag is recorded in the output and must be stated in the report).
- ``--allow-degenerate``: an untestable member of a pre-registered family (no paired queries) gets ``p = 1.0``
  with the family size unchanged, instead of stopping the command; it acts only on a confirmatory run.

Exit codes: 0 success, 2 for a refused or inconsistent analysis (config, prices, flags, run files). Logs to
``logs/analyze_{ts}.log``.
"""

from __future__ import annotations

import argparse
import sys

from benchmark.analyze import analyze
from benchmark.common.logging_setup import get_logger, setup_logging
from benchmark.config import ConfigError, load_config, load_prices
from benchmark.evaluation.analysis import AnalysisError, Flags
from benchmark.evaluation.stats import DegenerateFamilyMemberError
from scripts._cli import DEFAULT_CONFIG, DEFAULT_PRICES, utc_now

logger = get_logger(__name__)

EXIT_REFUSED = 2
_TIMESTAMP = "%Y%m%dT%H%M%SZ"
_STAMP = "%Y-%m-%dT%H:%M:%SZ"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, metavar="RUN_ID", help="the materialised run to analyse")
    parser.add_argument("--variability-run", metavar="RUN_ID", help="a variability run made from --run")
    parser.add_argument("--allow-high-failure-rate", action="store_true", help="analyse a run above run.max_failure_rate")
    parser.add_argument("--allow-degenerate", action="store_true", help="give an untestable family member p = 1.0")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="path of config.yaml")
    parser.add_argument("--prices", default=DEFAULT_PRICES, help="path of prices.yaml")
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
    setup_logging(log_dir=config.paths.logs_dir, timestamp=started.strftime(_TIMESTAMP), name="analyze")
    try:
        analyze(
            config,
            prices,
            args.run,
            variability_run_id=args.variability_run,
            flags=Flags(args.allow_high_failure_rate, args.allow_degenerate),
            analyzed_at=started.strftime(_STAMP),
        )
    except FileNotFoundError as exc:
        logger.error("file not found: %s", exc.filename)
        return EXIT_REFUSED
    except (ConfigError, AnalysisError, DegenerateFamilyMemberError) as exc:  # ConfigError includes the failure limit
        logger.error("%s", exc)
        return EXIT_REFUSED
    return 0


if __name__ == "__main__":
    sys.exit(main())
