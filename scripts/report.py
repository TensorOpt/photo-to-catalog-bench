"""``bench report``: the report of an analysed run (DESIGN.md §7, §9.3, §10.4).

Free: it reads ``runs/<run_id>/summary.json`` and the example images that file names, never calls a model and needs
no API key and no network. Writes ``runs/<run_id>/report/``: ``report.md``, ``examples.html``, ``assets/`` (copies
of the example images), ``plots/*.png`` and ``plots/*.svg``. It computes no statistic.

- ``--related-run <run_id>`` (repeatable): list another run, such as the ``small``-gallery or spin run, by ID with a
  relative link to its report. Links only: no file of that run is read and no number is copied.

Exit codes: 0 success, 1 when the report directory could not be written, 2 for a refused report (no ``summary.json``, an unusable one, a missing example image).
Logs to ``logs/report_{ts}.log``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from benchmark.common.logging_setup import get_logger, setup_logging
from benchmark.common.timestamps import timestamp_of
from benchmark.config import ConfigError, load_config
from benchmark.io_csv import SUMMARY_NAME
from benchmark.report.build import REPORT_DIR, build_report, run_link
from benchmark.report.formatting import ReportError
from scripts._cli import DEFAULT_CONFIG, EXIT_FAILED, EXIT_OK, EXIT_REFUSED, utc_now

logger = get_logger(__name__)



def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, metavar="RUN_ID", help="the analysed run to report on")
    parser.add_argument("--related-run", action="append", default=[], metavar="RUN_ID", help="link another run's report (repeatable)")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="path of config.yaml")
    args = parser.parse_args(argv)
    started = utc_now()
    try:
        config = load_config(args.config)
    except FileNotFoundError as exc:  # raised by the loader for a missing file; any other one is a bug
        logger.error("file not found: %s", exc.filename)
        return EXIT_REFUSED
    except ConfigError as exc:
        logger.error("%s", exc)
        return EXIT_REFUSED
    setup_logging(log_dir=config.paths.logs_dir, timestamp=timestamp_of(started), name="report")
    run_dir = config.paths.runs_dir / args.run
    try:
        for related in args.related_run:
            run_link(related)  # a malformed ID is refused before anything is written
        build_report(run_dir / SUMMARY_NAME, run_dir / REPORT_DIR, related_runs=args.related_run, base_dir=Path.cwd())
    except FileNotFoundError as exc:
        logger.error("file not found: %s (has `bench analyze --run %s` been run?)", exc.filename, args.run)
        return EXIT_REFUSED
    except (ReportError, ValueError) as exc:
        logger.error("%s", exc)
        return EXIT_REFUSED
    except OSError as exc:  # clearing or writing the report directory failed: it may be half written
        logger.error("could not write the report: %s", exc)
        return EXIT_FAILED
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
