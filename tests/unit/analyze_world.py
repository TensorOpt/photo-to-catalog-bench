"""A synthetic materialised run for the ``analyze`` tests: per-query rows, rankings and calls built by hand.

No model is called and nothing is read from disk by the pure analysis: ``RunInputs``, ``PreparedInputs`` and the
index metadata are built in memory (the loader tests write them to files). Query ``i`` has product ``P<i>`` in its own
group ``G<i>``; a system "hits" query ``i`` when ``hits[system](i)`` is true, which puts ``P<i>`` first in its ranking.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from benchmark.common.models import Product
from benchmark.config import Config, Prices, load_config, load_prices
from benchmark.evaluation.analysis import (
    AnalysisOutput,
    Flags,
    PreparedInputs,
    RunInputs,
    Settings,
    analyze_run,
)
from benchmark.io_csv import per_query_header
from tests.fixture_files import FIXTURE_CONFIG

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261212
N_PRODUCTS_EXTRA = 12
Hits = Callable[[int], bool]

PRICES_TEXT = """\
currency: USD
models:
  embed-v5.0-pro: {unit: per_1m_tokens, input: 2.0, image_input: 4.0, source: x, looked_up: 2026-12-14}
  vlm-stub: {unit: per_1m_tokens, input: 3.0, output: 15.0, source: x, looked_up: 2026-12-14}
  vlm-large-stub: {unit: per_1m_tokens, input: 10.0, output: 50.0, source: x, looked_up: 2026-12-14}
  rerank-v5.0-pro: {unit: per_1m_tokens, input: 1.0, source: x, looked_up: 2026-12-14}
  rerank-v5.0-fast: {unit: per_1m_tokens, input: 0.5, source: x, looked_up: 2026-12-14}
gpu: {type: l4, price_per_hour: 3.6, source: x, looked_up: 2026-12-14}
traffic_scenarios: {queries_per_day: [1000, 10000]}
"""


def settings_and_prices(tmp_path: Path, prices_text: str = PRICES_TEXT) -> tuple[Settings, Prices, Config]:
    config = load_config(FIXTURE_CONFIG)
    path = tmp_path / "prices.yaml"
    path.write_text(prices_text)
    settings = Settings(
        stats=config.stats,
        max_failure_rate=config.run.max_failure_rate,
        examples=config.report.examples,
        top_product_types=config.report.top_product_types,
    )
    return settings, load_prices(path), config


def qid(i: int) -> str:
    return f"mvr-{i:016x}"


def pid(i: int) -> str:
    return f"P{i:03d}@amazon.com"


def config_families() -> dict[str, Any]:
    """``stats.families`` of the test config (``tests/fixture_files.py``) as plain JSON data."""
    return json.loads(json.dumps(dataclasses.asdict(load_config(FIXTURE_CONFIG).stats.families)))


def run_config(
    *,
    variants: Sequence[str] = (),
    run_mode: str = "measured",
    is_smoke: bool = False,
    query_set: str = "mvr",
    gallery: str = "full",
    billing_unit: str = "tokens",
    run_id: str = "20261214T102229Z",
    catalog_resolution: str = "small",
    families: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """A run config; ``families`` are the ``stats.families`` of its snapshot (default: those of ``config.yaml``)."""
    snapshot: dict[str, Any] = {
        "stats": {"families": families if families is not None else config_families()},
        "defaults": {"catalog_images": {"full": catalog_resolution, "small": "small"}},
        "run": {"max_failure_rate": 0.02, "variability": {"n_queries": 100, "repeats": 3}},
        "models": {
            "embed": {"provider": "cohere", "model_id": "embed-v5.0-pro"},
            "rerank": {"provider": "cohere", "model_id": "rerank-v5.0-pro"},
            "vlm": {"provider": "openai", "model_id": "vlm-stub", "temperature": 0.0, "max_tokens": 150},
        },
        "variants": {
            "a-large": {"model_id": "vlm-large-stub", "vlm": {"provider": "openai", "model_id": "vlm-large-stub"}},
            "a+r-fast": {"rerank_model_id": "rerank-v5.0-fast"},
            "b-dinov2": {"hf_model": "facebook/dinov2-large"},
            "b-siglip2": {"hf_model": "google/siglip2-so400m-patch14-384"},
        },
    }
    return {
        "run_id": run_id,
        "run_mode": run_mode,
        "is_smoke": is_smoke,
        "materialized": True,
        "query_set": query_set,
        "gallery": gallery,
        "variants": list(variants),
        "seed": SEED,
        "config": snapshot,
        "rerank_billing_unit": billing_unit,
        "replay_of": None,
        "variability_of": None,
        "indexes": [],
    }


def clean_row(i: int, variants: Sequence[str] = ()) -> dict[str, Any]:
    """A query where every call succeeded first time; timings grow with ``i`` so differences are not all equal."""
    row: dict[str, Any] = dict.fromkeys(per_query_header(variants))
    row.update(
        query_id=qid(i), group_id=f"G{i:03d}", product_id=pid(i), view_id="v1", query_bytes=100, query_width=64,
        query_height=64, pipeline_order="caption>image", search_order="B>C", session=0,
        a_caption=f"caption {i}", a_caption_truncated=False, a_ms_caption=900.0 + i, a_ms_embed=40.0, a_ms_search=1.0,
        a_ms_total=941.0 + i, a_vlm_input_tokens=1000.0, a_vlm_output_tokens=50.0, a_vlm_image_tokens=900.0,
        a_embed_tokens=10.0, r_ms_rerank=300.0, r_ms_total=1241.0 + i, r_billed=80.0, r_billed_live=80.0,
        a_vlm_attempts=1, a_embed_attempts=1, r_attempts=1, a_ms_total_incl_retries=941.0 + i,
        r_ms_total_incl_retries=1241.0 + i, a_refused=False,
        q_ms_embed=40.0, q_embed_tokens=1000.0, q_attempts=1, q_ms_embed_incl_retries=40.0,
        b_ms_search=2.0 + i / 100, b_ms_total=42.0 + i / 100, b_ms_total_incl_retries=42.0 + i / 100,
        c_ms_search=1.0 + i / 100, c_ms_total=41.0 + i / 100, c_ms_total_incl_retries=41.0 + i / 100,
    )  # fmt: skip
    if "a-large" in variants:
        row.update(
            v_a_large_caption="big caption", v_a_large_caption_truncated=False, v_a_large_ms_caption=1500.0,
            v_a_large_ms_embed=40.0, v_a_large_ms_search=1.0, v_a_large_ms_total=1541.0, v_a_large_vlm_input_tokens=1000.0,
            v_a_large_vlm_output_tokens=60.0, v_a_large_vlm_image_tokens=900.0, v_a_large_embed_tokens=12.0,
            v_a_large_vlm_attempts=1, v_a_large_embed_attempts=1, v_a_large_ms_total_incl_retries=1541.0,
            v_a_large_refused=False,
        )  # fmt: skip
    if "a+r-fast" in variants:
        row.update(
            v_a_r_fast_ms_rerank=150.0, v_a_r_fast_ms_total=1091.0 + i, v_a_r_fast_billed=80.0,
            v_a_r_fast_billed_live=80.0, v_a_r_fast_attempts=1, v_a_r_fast_ms_total_incl_retries=1091.0 + i,
        )  # fmt: skip
    for variant in ("b-dinov2", "b-siglip2"):
        if variant in variants:
            p = "v_" + variant.replace("-", "_") + "_"
            row.update(
                {f"{p}ms_preprocess": 5.0, f"{p}ms_embed": 20.0, f"{p}ms_search": 1.0, f"{p}ms_total": 26.0,
                 f"{p}gpu_seconds": 0.02, f"{p}k_final": 10, f"{p}n_images_kept": 10}
            )  # fmt: skip
    return row


def ranking_for(i: int, hit: bool, n: int) -> list[tuple[str, float]]:
    """Ten products; the right one first when ``hit``, else last (never a hit@1, but a hit@5 for the tail test)."""
    others = [pid((i + k) % n) for k in range(1, 10)]
    ids = [pid(i), *others] if hit else [*others, pid(i)]
    return [(p, 1.0 - 0.01 * rank) for rank, p in enumerate(ids)]


def call(query_id: str, system: str, kind: str, usage: Mapping[str, Any] | None, **over: Any) -> dict[str, Any]:
    models = {"vlm": "vlm-stub", "embed_text": "embed-v5.0-pro", "embed_image": "embed-v5.0-pro", "rerank": "rerank-v5.0-pro"}
    row: dict[str, Any] = {
        "query_id": query_id, "session": 0, "phase": "measured", "pipeline": "caption", "system": system, "call": kind,
        "model_id": models.get(kind, "embed-v5.0-pro"), "model_id_returned": None, "attempts": 1, "connection_reused": True,
        "stale_reconnects": 0, "n_items_total": 1, "n_items_cached": 0, "n_items_sent": 1, "failed_attempts": [],
        "error_code": None, "refused": False if kind == "vlm" else None, "refusal_reason": None,
        "caption_truncated": False if kind == "vlm" else None, "ms": 10.0, "ms_incl_retries": 10.0, "usage": usage,
        "cache_keys": [], "cache_namespace": "x", "cache_status": None, "local_cache_hit": False,
    }  # fmt: skip
    row.update(over)
    return row


def calls_for(query_id: str) -> list[dict[str, Any]]:
    return [
        call(query_id, "A", "vlm", {"prompt_tokens": 1000, "completion_tokens": 50}),
        call(query_id, "A", "embed_text", {"input_tokens": 10}),
        call(query_id, "A+R", "rerank", {"input_tokens": 80}),
        call(query_id, "B+C", "embed_image", {"image_tokens": 1000}, pipeline="image"),
    ]


def products(n: int, types: Mapping[int, str | None] | None = None) -> dict[str, Product]:
    types = types or {}
    return {
        pid(i): Product(pid(i), f"G{i:03d}", (), f"item {i}", types.get(i), f"doc {i}", False, {}, (f"img{i}a", f"img{i}b"))
        for i in range(n)
    }


def prepared(n: int, types: Mapping[int, str | None] | None = None) -> PreparedInputs:
    return PreparedInputs(
        groups={f"G{i:03d}": frozenset({pid(i)}) for i in range(n)},
        products=products(n, types),
        query_paths={qid(i): f"data/prepared/queries/mvr/{qid(i)}.jpg" for i in range(n)},
        catalog_image_dir="data/prepared/catalog_small",
    )


def build_run(
    n: int = 40,
    *,
    hits: Mapping[str, Hits] | None = None,
    variants: Sequence[str] = (),
    edit: Callable[[int, dict[str, Any]], None] | None = None,
    **config_args: Any,
) -> RunInputs:
    """``n`` queries; ``hits[system](i)`` says whether the system finds query ``i`` (default: A only the even ones)."""
    hits = {"A": lambda i: i % 2 == 0, "A+R": lambda i: i % 2 == 0, "B": lambda i: i % 4 != 0, "C": lambda i: i % 3 != 0, **(hits or {})}
    rows: list[dict[str, Any]] = []
    for i in range(n):
        row = clean_row(i, variants)
        if edit is not None:
            edit(i, row)
        rows.append(row)
    rankings: dict[str, dict[str, list[tuple[str, float]]]] = {}
    for system in ("A", "A+R", "B", "C", *variants):
        rankings[system] = {}
        hit = hits.get(system, lambda i: True)
        for i, row in enumerate(rows):
            if _no_result(row, system):
                continue
            rankings[system][qid(i)] = ranking_for(i, hit(i), n)
    calls = [c for i in range(n) for c in calls_for(qid(i))]
    config = run_config(variants=variants, **config_args)
    if config["run_mode"] == "replay":  # every call of the fixture was copied from its source run
        config["diagnostics"] = {"n_copied_calls": len(calls)}
    return RunInputs(config, "20261214T102229Z", rows, rankings, calls)


def _no_result(row: Mapping[str, Any], system: str) -> bool:
    from benchmark.chains import is_miss_without_result

    return is_miss_without_result(row, system)


def analyze(
    run: RunInputs,
    tmp_path: Path,
    *,
    n_products: int | None = None,
    types: Mapping[int, str | None] | None = None,
    allow_high_failure_rate: bool = False,
    allow_degenerate: bool = False,
    prices_text: str = PRICES_TEXT,
    index_metas: Mapping[str, Mapping[str, Any]] | None = None,
    variability: Any = None,
    confirmatory_run: str | None = None,
) -> AnalysisOutput:
    settings, prices, _ = settings_and_prices(tmp_path, prices_text)
    settings = dataclasses.replace(settings, stats=dataclasses.replace(settings.stats, confirmatory_run=confirmatory_run))
    n = n_products if n_products is not None else len(run.per_query)
    return analyze_run(
        run,
        prepared(n, types),
        index_metas or {},
        prices,
        settings,
        Flags(allow_high_failure_rate, allow_degenerate),
        variability=variability,
    )
