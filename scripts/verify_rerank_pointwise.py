"""``bench verify rerank-pointwise [--model ID]...``: the pointwise check of DESIGN.md §2 item 8 (PAID: about 6,200
document scorings per model).

Checks the configured rerank model and every ``--model`` given besides (for example the Fast model when ``a+r-fast``
will be run). Refuses to start when the prepared documents may exceed ``max_tokens_per_doc`` (DESIGN.md §3.2).
Writes ``verify/rerank_pointwise_{ts}.json`` and prints a Markdown summary. Cache off; needs neither prices nor
``--confirm-cost``. Exits 1 when a model fails (after writing the file). The owner runs it; agents never do.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from datetime import datetime

from benchmark.config import Config, Prices
from benchmark.datasets.layout import prepared_path
from benchmark.datasets.prepared import (
    check_rerank_guard,
    read_prepare_meta,
    read_products,
    read_queries,
)
from benchmark.io_csv import ROLE_MEASURED
from benchmark.providers.inference import CohereReranker
from benchmark.verify import (
    RERANK_POINTWISE_FILE,
    render_rerank_pointwise,
    rerank_cost,
    run_rerank_pointwise,
    select_rerank,
    write_report,
)
from scripts._cli import EXIT_FAILED, EXIT_OK, make_http_client
from scripts._verify_cli import add_common_arguments, run_verify_command


def check(args: argparse.Namespace, config: Config, prices: Prices | None, checked_at: datetime) -> int:
    prepared = prepared_path(config.paths.data_dir)
    check_rerank_guard(read_prepare_meta(prepared), config)
    picks = select_rerank(config.seed, read_products(prepared), read_queries(prepared, "mvr", ROLE_MEASURED))
    model_ids = list(dict.fromkeys([config.models.rerank.model_id, *args.model]))
    http = make_http_client(config)
    try:
        rerankers = {
            model_id: CohereReranker(
                dataclasses.replace(config.models.rerank, model_id=model_id),
                http,
                timeout_s=config.http.timeout_s.rerank,
                via_proxy=config.proxy.layer is not None,
            )
            for model_id in model_ids
        }
        report, usages = run_rerank_pointwise(rerankers, config.models.rerank, config.seed, picks, checked_at)
    finally:
        http.close()
    write_report(report, RERANK_POINTWISE_FILE, checked_at, config.paths.verify_dir)
    costs = {model_id: rerank_cost(prices, model_id, usage) for model_id, usage in usages.items()}
    sys.stdout.write(render_rerank_pointwise(report, costs))
    return EXIT_OK if all(entry["pointwise_passed"] for entry in report["models"]) else EXIT_FAILED


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="ID",
        help="also check this rerank model (repeatable); the configured models.rerank.model_id is always checked",
    )
    return run_verify_command(parser, argv, "verify_rerank_pointwise", check)


if __name__ == "__main__":
    sys.exit(main())
