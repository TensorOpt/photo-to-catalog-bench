"""Facts that live in one place and are shared by the modules that need them (CLAUDE.md, Principles: DRY)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from benchmark.budget import priced_models
from benchmark.chains import is_miss_without_result
from benchmark.config import (
    A_LARGE,
    A_R_FAST,
    EXAMPLE_BUCKETS,
    EXAMPLE_SYSTEMS,
    HIT_METRICS,
    SHARED_IMAGE_CALL_SYSTEM,
    SYSTEM_IDS,
    VARIANT_IDS,
    ReportExamples,
    load_config,
    load_prices,
)
from benchmark.pipelines import A_R_FAST as PIPELINES_A_R_FAST
from benchmark.pricing import components, distinct_components, gpu_seconds_column
from benchmark.report.examples import BUCKET_LABELS
from tests.unit.runner_world import RunWorld, build_run_world, write_run_prices

ROOT = Path(__file__).resolve().parents[2]


def test_the_variant_ids_the_pipelines_use_are_the_configs() -> None:
    assert PIPELINES_A_R_FAST is A_R_FAST and (A_LARGE, A_R_FAST) == VARIANT_IDS[:2]


def test_the_example_quotas_have_one_field_per_bucket_and_the_labels_follow_the_buckets() -> None:
    assert [f.name for f in dataclasses.fields(ReportExamples)] == [bucket for bucket, _, _ in EXAMPLE_BUCKETS]
    assert list(BUCKET_LABELS) == [bucket for bucket, _, _ in EXAMPLE_BUCKETS]
    assert BUCKET_LABELS["b_over_a"] == "B right, A wrong"
    quotas = ReportExamples(b_over_a=1, a_over_b=2, c_over_a=3, a_over_c=4)
    assert [quotas.quota(bucket) for bucket, _, _ in EXAMPLE_BUCKETS] == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="unknown example bucket"):
        quotas.quota("c_over_b")


def test_the_shown_systems_are_main_systems_and_the_hit_metrics_are_the_zero_one_ones() -> None:
    assert set(EXAMPLE_SYSTEMS) <= set(SYSTEM_IDS) and SHARED_IMAGE_CALL_SYSTEM not in SYSTEM_IDS
    assert HIT_METRICS == ("hit@1", "hit@5", "hit@100")


def test_one_rule_says_which_main_system_has_no_result() -> None:
    record = {"a_error": None, "a_refused": True, "r_error": None, "q_error": "http_503"}
    assert [is_miss_without_result(record, s) for s in SYSTEM_IDS] == [True, True, True, True]
    clean = {"a_error": None, "a_refused": False, "r_error": "http_503", "q_error": None}
    assert [is_miss_without_result(clean, s) for s in SYSTEM_IDS] == [False, True, False, False]


@pytest.fixture
def world(tmp_path: Path) -> RunWorld:
    built = build_run_world(tmp_path)
    write_run_prices(tmp_path)
    return built


def test_the_budget_and_the_cost_analysis_price_the_same_columns(world: RunWorld) -> None:
    config = load_config(world.root / "config.yaml")
    prices = load_prices(world.root / "prices.yaml")
    variants = (A_LARGE, A_R_FAST)
    models = priced_models(config, variants)
    columns = [column for _, _, column, _ in distinct_components(["A", "A+R", "B", *variants], models, prices)]
    assert columns == [
        "a_vlm_input_tokens", "a_vlm_output_tokens", "a_embed_tokens", "r_billed", "q_embed_tokens",
        "v_a_large_vlm_input_tokens", "v_a_large_vlm_output_tokens", "v_a_large_embed_tokens", "v_a_r_fast_billed",
    ]  # fmt: skip
    assert [c for _, c, _ in components("C", models, prices)] == ["q_embed_tokens"]
    assert gpu_seconds_column("b-dinov2") == "v_b_dinov2_gpu_seconds"
    with pytest.raises(ValueError, match="not active"):
        components(A_LARGE, priced_models(config, ()), prices)
