"""``bench verify cross-modal``: the cross-modal sanity check of DESIGN.md §2 item 7 (PAID: about 110 Cohere embeddings).

Reads ``data/prepared/``, embeds 5 seeded measured MVR query images and 21 documents each, writes
``verify/cross_modal_{ts}.json`` and prints a Markdown summary. Cache off; needs neither prices nor ``--confirm-cost``.
Exits 1 when the check fails (after writing the file). The owner runs it; agents never do (CLAUDE.md, Guardrails).
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime

from benchmark.config import Config, Prices
from benchmark.datasets.layout import prepared_path
from benchmark.datasets.prepared import (
    load_query_image,
    read_prepare_meta,
    read_products,
    read_queries,
)
from benchmark.io_csv import ROLE_MEASURED
from benchmark.providers.inference import CohereEmbedder
from benchmark.verify import (
    CROSS_MODAL_FILE,
    embed_cost,
    render_cross_modal,
    run_cross_modal,
    select_cross_modal,
    write_report,
)
from scripts._cli import EXIT_FAILED, EXIT_OK, make_http_client
from scripts._verify_cli import add_common_arguments, run_verify_command


def check(_args: argparse.Namespace, config: Config, prices: Prices | None, checked_at: datetime) -> int:
    prepared = prepared_path(config.paths.data_dir)
    read_prepare_meta(prepared)  # a prepare that failed half-way left none
    picks = select_cross_modal(
        config.seed,
        read_products(prepared),
        read_queries(prepared, "mvr", ROLE_MEASURED),
        lambda row: load_query_image(prepared, row),
    )
    http = make_http_client(config)
    try:
        embedder = CohereEmbedder(
            config.models.embed,
            http,
            timeout_s=config.http.timeout_s.embed,
            via_proxy=config.proxy.layer is not None,
        )
        report, usage = run_cross_modal(embedder, config.models.embed, config.seed, picks, checked_at)
    finally:
        http.close()
    write_report(report, CROSS_MODAL_FILE, checked_at, config.paths.verify_dir)
    sys.stdout.write(render_cross_modal(report, embed_cost(prices, config.models.embed.model_id, usage)))
    return EXIT_OK if report["passed"] else EXIT_FAILED


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    return run_verify_command(parser, argv, "verify_cross_modal", check)


if __name__ == "__main__":
    sys.exit(main())
