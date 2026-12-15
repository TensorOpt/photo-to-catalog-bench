"""The budget guard: prices first, the smoke run an estimate comes from, and the estimate (DESIGN.md §9.6)."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from benchmark.budget import (
    FillDemand,
    estimate_cost,
    estimate_replay_fill,
    estimate_variability_cost,
    find_smoke_run,
    require_replay_prices,
    require_run_prices,
    require_variability_prices,
)
from benchmark.config import ConfigError, Prices, load_prices
from tests.unit.runner_world import (
    GPU_RUN_PRICES,
    RUN_PRICES,
    RunWorld,
    Stubs,
    build_run_world,
    run_config_of,
    write_run_prices,
)

ZERO_ABS_TOL = 1e-9
#: One stub query without variants: 1200 x 3 + 40 x 15 + 11 x 2 + 80 x 1 + 1030 x 4, per million (RUN_PRICES).
PER_QUERY = 0.008422
A_LARGE_PER_QUERY = 0.014022  # 1200 x 10 + 40 x 50 + 11 x 2, per million
FAST_PER_QUERY = 0.00004  # 80 x 0.5, per million


def prompt_of(world: RunWorld, run_dir: Path) -> str:
    return str(run_config_of(run_dir)["prompt"]["sha256"])


def prices(world: RunWorld, text: str = RUN_PRICES) -> Prices:
    return load_prices(write_run_prices(world.root, text))


def rewrite_run_config(run_dir: Path, **changes: object) -> None:
    (path,) = run_dir.glob("run_config_*.json")
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))


# --- prices first --------------------------------------------------------------------------------


def test_every_price_a_run_needs_is_required_and_listed(tmp_path: Path) -> None:
    world = build_run_world(tmp_path)
    require_run_prices(world.config, prices(world), ("a+r-fast", "a-large"))
    only_embed = prices(world, RUN_PRICES.replace("  vlm-stub:", "  other:").replace("  rerank-v5.0-pro:", "  other2:"))
    with pytest.raises(ConfigError) as caught:
        require_run_prices(world.config, only_embed, ())
    assert "vlm-stub" in str(caught.value) and "rerank-v5.0-pro" in str(caught.value)


def test_a_variant_needs_its_own_prices_only_when_it_is_active(tmp_path: Path) -> None:
    world = build_run_world(tmp_path)
    no_variants = prices(world, "\n".join(line for line in RUN_PRICES.splitlines() if "large" not in line and "fast" not in line) + "\n")
    require_run_prices(world.config, no_variants, ())
    with pytest.raises(ConfigError, match="vlm-large-stub"):
        require_run_prices(world.config, no_variants, ("a-large",))
    with pytest.raises(ConfigError, match="rerank-v5.0-fast"):
        require_run_prices(world.config, no_variants, ("a+r-fast",))


def test_the_query_image_price_is_required(tmp_path: Path) -> None:
    world = build_run_world(tmp_path)
    with pytest.raises(ConfigError, match="image_input"):
        require_run_prices(world.config, prices(world, RUN_PRICES.replace("image_input: 4.0, ", "")), ())


def test_a_null_price_stops_the_run_before_any_paid_call(tmp_path: Path) -> None:
    world = build_run_world(tmp_path)
    with pytest.raises(ConfigError, match="vlm-stub.output"):
        require_run_prices(world.config, prices(world, RUN_PRICES.replace("output: 15.0", "output: null")), ())


#: One variant query: 0.01 GPU seconds at $3.6 an hour (a lower bound at full utilisation, DESIGN.md §5.4).
GPU_PER_QUERY = 0.01 * 3.6 / 3600


def test_an_open_weight_variant_is_priced_from_the_gpu_entry_not_from_models(tmp_path: Path) -> None:
    world = build_run_world(tmp_path)
    require_run_prices(world.config, prices(world, GPU_RUN_PRICES), ("b-dinov2", "b-siglip2"))
    with pytest.raises(ConfigError, match=r"gpu\.type.*gpu\.price_per_hour"):
        require_run_prices(world.config, prices(world), ("b-dinov2",))
    require_run_prices(world.config, prices(world), ("a-large",))  # the GPU is only asked for by an open-weight variant


# --- the smoke run to estimate from --------------------------------------------------------------


def smoke(world: RunWorld, **plan: object) -> Path:
    world.clock.advance(60)
    return world.run(smoke=True, **plan).run_dir  # type: ignore[arg-type]


def test_the_latest_matching_eligible_smoke_run_is_chosen(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2)
    older, newer = smoke(world), smoke(world)
    assert find_smoke_run(world.config, (), prompt_of(world, older)) == newer


def test_a_smoke_run_with_a_failed_call_is_never_chosen(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2)
    good = smoke(world)
    world.config.paths.cache_file.unlink()  # the first smoke run cached every query; the failure must be live
    world.stubs.act_on(min(world.smoke), "fail500")
    broken = smoke(world)
    assert run_config_of(broken)["estimate_eligible"] is False
    assert find_smoke_run(world.config, (), prompt_of(world, good)) == good
    with pytest.raises(ConfigError, match="not estimate-eligible"):
        find_smoke_run(world.config, (), prompt_of(world, good), estimate_from=broken.name)


def test_a_smoke_run_with_every_query_refused_is_never_chosen(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2)
    for query_id in world.smoke:
        world.stubs.act_on(query_id, "refuse")
    refused = smoke(world)
    with pytest.raises(ConfigError, match="bench run --smoke"):
        find_smoke_run(world.config, (), prompt_of(world, refused))


def test_a_smoke_run_that_is_not_materialised_is_never_chosen(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2)
    run_dir = smoke(world)
    rewrite_run_config(run_dir, materialized=False)
    with pytest.raises(ConfigError, match="smoke"):
        find_smoke_run(world.config, (), prompt_of(world, run_dir))
    with pytest.raises(ConfigError, match="not materialised"):
        find_smoke_run(world.config, (), prompt_of(world, run_dir), estimate_from=run_dir.name)


def test_a_measured_run_is_not_a_smoke_run(tmp_path: Path) -> None:
    world = build_run_world(tmp_path)
    run_dir = world.run().run_dir
    with pytest.raises(ConfigError, match="not a smoke run"):
        find_smoke_run(world.config, (), prompt_of(world, run_dir), estimate_from=run_dir.name)


def test_a_changed_models_block_prompt_or_preprocessing_no_longer_matches(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2)
    run_dir = smoke(world)
    prompt = prompt_of(world, run_dir)
    config = world.config
    changed = [
        replace(config, models=replace(config.models, vlm=replace(config.models.vlm, max_tokens=999))),
        replace(config, dataset=replace(config.dataset, jpeg_quality=config.dataset.jpeg_quality - 1)),
        replace(config, dataset=replace(config.dataset, doc_char_cap=config.dataset.doc_char_cap - 1)),
    ]
    for other in changed:
        with pytest.raises(ConfigError, match="no materialised smoke run"):
            find_smoke_run(other, (), prompt)
    with pytest.raises(ConfigError, match="no materialised smoke run"):
        find_smoke_run(config, (), "0" * 64)
    with pytest.raises(ConfigError, match="prompt"):
        find_smoke_run(config, (), "0" * 64, estimate_from=run_dir.name)
    assert find_smoke_run(config, (), prompt) == run_dir


def test_the_active_variants_must_be_the_same_and_only_their_blocks_count(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2)
    plain, with_fast = smoke(world), smoke(world, variants=("a+r-fast",))
    prompt = prompt_of(world, plain)
    config = world.config
    assert find_smoke_run(config, (), prompt) == plain
    assert find_smoke_run(config, ("a+r-fast",), prompt) == with_fast
    fast_edited = replace(config, variants=replace(config.variants, a_r_fast=replace(config.variants.a_r_fast, rerank_model_id="other")))
    assert find_smoke_run(fast_edited, (), prompt) == plain  # an inactive variant may change freely
    with pytest.raises(ConfigError, match="a\\+r-fast"):
        find_smoke_run(fast_edited, ("a+r-fast",), prompt, estimate_from=with_fast.name)
    with pytest.raises(ConfigError, match="active variants"):
        find_smoke_run(config, ("a+r-fast",), prompt, estimate_from=plain.name)


def test_query_set_and_gallery_do_not_matter(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2)
    run_dir = smoke(world)
    rewrite_run_config(run_dir, gallery="small-mvr", query_set="spin")  # neither is compared
    assert find_smoke_run(world.config, (), prompt_of(world, run_dir)) == run_dir


def test_a_missing_or_unreadable_run_is_reported_and_stray_directories_are_skipped(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2)
    good = smoke(world)
    (world.config.paths.runs_dir / "99990101T000000Z").mkdir()  # newer, but not a run
    broken = world.config.paths.runs_dir / "99990102T000000Z"
    broken.mkdir()
    (broken / "run_config_99990102T000000Z.json").write_text("{not json")
    assert find_smoke_run(world.config, (), prompt_of(world, good)) == good
    with pytest.raises(ConfigError, match="no run with that ID"):
        find_smoke_run(world.config, (), "x", estimate_from="20000101T000000Z")


# --- the estimate --------------------------------------------------------------------------------


def test_the_estimate_prices_the_average_usage_over_queries_plus_warmup(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2)
    run_dir = smoke(world)
    estimate = estimate_cost(world.config, prices(world), (), run_dir, n_queries=6, n_warmup=3)
    assert math.isclose(estimate.per_query_total, PER_QUERY, abs_tol=ZERO_ABS_TOL)
    assert math.isclose(estimate.total, PER_QUERY * 9, abs_tol=ZERO_ABS_TOL)
    assert (estimate.source_run_id, estimate.currency, estimate.n_queries, estimate.n_warmup) == (run_dir.name, "USD", 6, 3)
    assert math.isclose(estimate.per_query["vlm input"], 1200 * 3 / 1e6, abs_tol=ZERO_ABS_TOL)
    assert "0.0758" in estimate.describe() and run_dir.name in estimate.describe()


def test_variants_add_their_own_calls_to_the_estimate(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2)
    run_dir = smoke(world, variants=("a-large", "a+r-fast"))
    estimate = estimate_cost(world.config, prices(world), ("a-large", "a+r-fast"), run_dir, n_queries=10, n_warmup=0)
    assert math.isclose(estimate.per_query_total, PER_QUERY + A_LARGE_PER_QUERY + FAST_PER_QUERY, abs_tol=ZERO_ABS_TOL)
    assert math.isclose(estimate.per_query["a+r-fast rerank"], FAST_PER_QUERY, abs_tol=ZERO_ABS_TOL)


def test_open_weight_variants_add_gpu_seconds_at_the_hourly_price(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2, variant_indexes=("b-dinov2", "b-siglip2"))
    run_dir = smoke(world, variants=("b-dinov2", "b-siglip2"))
    estimate = estimate_cost(world.config, prices(world, GPU_RUN_PRICES), ("b-dinov2", "b-siglip2"), run_dir, n_queries=10, n_warmup=0)
    assert math.isclose(estimate.per_query["b-dinov2 gpu (lower bound)"], GPU_PER_QUERY, abs_tol=ZERO_ABS_TOL)
    assert math.isclose(estimate.per_query_total, PER_QUERY + 2 * GPU_PER_QUERY, abs_tol=ZERO_ABS_TOL)
    assert "lower bound" in estimate.describe()


def test_a_cached_smoke_run_still_prices_the_gpu(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2, variant_indexes=("b-dinov2",))
    smoke(world, variants=("b-dinov2",))
    cached = smoke(world, variants=("b-dinov2",))  # served from the cache: the timing cells are empty, the usage is not
    estimate = estimate_cost(world.config, prices(world, GPU_RUN_PRICES), ("b-dinov2",), cached, n_queries=1, n_warmup=0)
    assert math.isclose(estimate.per_query["b-dinov2 gpu (lower bound)"], GPU_PER_QUERY, abs_tol=ZERO_ABS_TOL)


def test_a_smoke_run_without_the_variant_does_not_match_a_run_with_it(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2, variant_indexes=("b-dinov2",))
    plain, with_gpu = smoke(world), smoke(world, variants=("b-dinov2",))
    prompt = prompt_of(world, plain)
    assert find_smoke_run(world.config, (), prompt) == plain
    assert find_smoke_run(world.config, ("b-dinov2",), prompt, devices={"b-dinov2": "cuda"}) == with_gpu


def test_a_smoke_run_matches_only_on_the_same_device_of_its_open_weight_variants(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2, variant_indexes=("b-dinov2",))
    on_cuda = smoke(world, variants=("b-dinov2",))
    prompt = prompt_of(world, on_cuda)
    assert find_smoke_run(world.config, ("b-dinov2",), prompt, devices={"b-dinov2": "cuda"}) == on_cuda
    with pytest.raises(ConfigError, match="no materialised smoke run"):
        find_smoke_run(world.config, ("b-dinov2",), prompt, devices={"b-dinov2": "mps"})
    with pytest.raises(ConfigError, match=r"resolved_models\.b-dinov2\.device"):
        find_smoke_run(world.config, ("b-dinov2",), prompt, devices={"b-dinov2": "mps"}, estimate_from=on_cuda.name)
    with pytest.raises(ValueError, match="b-dinov2"):
        find_smoke_run(world.config, ("b-dinov2",), prompt)  # a device is needed for every open-weight variant


def test_a_refused_query_is_left_out_of_the_usage_averages(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=3)
    world.stubs.act_on(world.smoke[0], "refuse")  # input tokens spent, no output
    run_dir = smoke(world)
    assert run_config_of(run_dir)["estimate_eligible"] is True
    estimate = estimate_cost(world.config, prices(world), (), run_dir, n_queries=1, n_warmup=0)
    assert math.isclose(estimate.per_query["vlm output"], 40 * 15 / 1e6, abs_tol=ZERO_ABS_TOL)


def test_search_unit_billing_prices_per_thousand_units(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2, billing_unit="search_units", stubs=Stubs(unit="search_units"))
    run_dir = smoke(world)
    units = RUN_PRICES.replace("rerank-v5.0-pro: {unit: per_1m_tokens, input: 1.0", "rerank-v5.0-pro: {unit: per_1k_search_units, input: 2.5")
    estimate = estimate_cost(world.config, prices(world, units), (), run_dir, n_queries=1, n_warmup=0)
    assert math.isclose(estimate.per_query["rerank"], 1.0 * 2.5 / 1000, abs_tol=ZERO_ABS_TOL)


def test_a_rerank_price_in_the_wrong_unit_is_refused(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2)  # token billing
    run_dir = smoke(world)
    wrong = RUN_PRICES.replace("rerank-v5.0-pro: {unit: per_1m_tokens", "rerank-v5.0-pro: {unit: per_1k_search_units")
    with pytest.raises(ConfigError, match="factor of 1,000"):
        estimate_cost(world.config, prices(world, wrong), (), run_dir, n_queries=1, n_warmup=0)


def fake_smoke_run(root: Path, rows: list[dict[str, str]], extra: tuple[str, ...] = ()) -> Path:
    run_dir = root / "fake-smoke"
    run_dir.mkdir()
    columns = ["a_vlm_input_tokens", "a_vlm_output_tokens", "a_embed_tokens", "r_billed", "q_embed_tokens", "a_refused", *extra]
    with (run_dir / "per_query_x.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        writer.writerows(rows)
    return run_dir


def test_a_refused_query_still_counts_for_the_image_embedding_average(tmp_path: Path) -> None:
    world = build_run_world(tmp_path)
    ok = {"a_vlm_input_tokens": "1000", "a_vlm_output_tokens": "10", "a_embed_tokens": "5", "r_billed": "50", "q_embed_tokens": "1000", "a_refused": "false"}
    refused = {**ok, "a_vlm_output_tokens": "0", "a_embed_tokens": "", "r_billed": "", "q_embed_tokens": "2000", "a_refused": "true"}
    run_dir = fake_smoke_run(tmp_path, [ok, refused])
    estimate = estimate_cost(world.config, prices(world), (), run_dir, n_queries=1, n_warmup=0)
    assert math.isclose(estimate.per_query["query image embedding"], 1500 * 4 / 1e6, abs_tol=ZERO_ABS_TOL)
    assert math.isclose(estimate.per_query["vlm output"], 10 * 15 / 1e6, abs_tol=ZERO_ABS_TOL)  # refused: left out


def test_a_smoke_run_without_rows_or_file_is_a_config_error(tmp_path: Path) -> None:
    world = build_run_world(tmp_path)
    empty = fake_smoke_run(tmp_path, [])
    with pytest.raises(ConfigError, match="no queries"):
        estimate_cost(world.config, prices(world), (), empty, n_queries=1, n_warmup=0)
    (empty / "per_query_x.csv").unlink()
    with pytest.raises(ConfigError, match=r"per_query_\*\.csv.*not materialised"):
        estimate_cost(world.config, prices(world), (), empty, n_queries=1, n_warmup=0)


def test_an_a_large_average_follows_its_own_refusal_not_a_refusal_of_a(tmp_path: Path) -> None:
    world = build_run_world(tmp_path)
    extra = ("v_a_large_vlm_input_tokens", "v_a_large_vlm_output_tokens", "v_a_large_embed_tokens", "v_a_large_refused")
    ok = {
        "a_vlm_input_tokens": "1000", "a_vlm_output_tokens": "10", "a_embed_tokens": "5", "r_billed": "50",
        "q_embed_tokens": "1000", "a_refused": "false", "v_a_large_vlm_input_tokens": "1000",
        "v_a_large_vlm_output_tokens": "10", "v_a_large_embed_tokens": "5", "v_a_large_refused": "false",
    }  # fmt: skip
    a_refused = {**ok, "a_refused": "true", "a_vlm_output_tokens": "0", "v_a_large_vlm_output_tokens": "30"}
    run_dir = fake_smoke_run(tmp_path, [ok, a_refused], extra)
    estimate = estimate_cost(world.config, prices(world), ("a-large",), run_dir, n_queries=1, n_warmup=0)
    assert math.isclose(estimate.per_query["a-large vlm output"], 20 * 50 / 1e6, abs_tol=ZERO_ABS_TOL)  # both rows
    assert math.isclose(estimate.per_query["vlm output"], 10 * 15 / 1e6, abs_tol=ZERO_ABS_TOL)  # A's refusal: one row


# --- the fill-in of a replay ---------------------------------------------------------------------


def test_a_replay_fill_in_needs_only_the_rerank_prices_of_the_models_it_covers(tmp_path: Path) -> None:
    world = build_run_world(tmp_path)
    rerank_only = prices(world, RUN_PRICES.replace("  embed-v5.0-pro:", "  other1:").replace("  vlm-stub:", "  other2:").replace("  vlm-large-stub:", "  other3:"))
    require_replay_prices(world.config, rerank_only, ())
    require_replay_prices(world.config, rerank_only, ("a+r-fast",))
    no_fast = prices(world, RUN_PRICES.replace("  rerank-v5.0-fast:", "  other:"))
    require_replay_prices(world.config, no_fast, ())
    with pytest.raises(ConfigError, match="rerank-v5.0-fast"):
        require_replay_prices(world.config, no_fast, ("a+r-fast",))
    with pytest.raises(ConfigError, match="rerank-v5.0-pro"):
        require_replay_prices(world.config, prices(world, RUN_PRICES.replace("  rerank-v5.0-pro:", "  other:")), ())


def test_the_token_fill_in_estimate_prices_the_documents_at_the_source_usage_per_slot(tmp_path: Path) -> None:
    world = build_run_world(tmp_path)
    demands = [FillDemand("A+R", "rerank-v5.0-pro", (3, 2), 10.0), FillDemand("a+r-fast", "rerank-v5.0-fast", (3,), 10.0)]
    estimate = estimate_replay_fill(world.config, prices(world), demands)
    assert (estimate.n_requests, estimate.n_documents) == (3, 8)
    assert estimate.per_system == pytest.approx({"A+R": 50 * 1.0 / 1e6, "a+r-fast": 30 * 0.5 / 1e6}, abs=ZERO_ABS_TOL)
    assert math.isclose(estimate.total, 65 / 1e6, abs_tol=ZERO_ABS_TOL)
    assert "8 document(s) in 3 rerank request(s)" in estimate.describe() and "A+R" in estimate.describe()


def test_the_search_unit_fill_in_estimate_prices_one_unit_per_started_block_of_each_request(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, billing_unit="search_units")
    text = RUN_PRICES.replace("rerank-v5.0-pro: {unit: per_1m_tokens, input: 1.0", "rerank-v5.0-pro: {unit: per_1k_search_units, input: 2.0")
    estimate = estimate_replay_fill(world.config, prices(world, text), [FillDemand("A+R", "rerank-v5.0-pro", (3, 100, 101), None)])
    assert math.isclose(estimate.total, 4 * 2.0 / 1000, abs_tol=ZERO_ABS_TOL)  # 1 + 1 + 2 units


def test_a_token_fill_in_without_a_source_usage_cannot_be_priced_and_a_unit_mismatch_is_refused(tmp_path: Path) -> None:
    world = build_run_world(tmp_path)
    with pytest.raises(ConfigError, match="no rerank usage per document"):
        estimate_replay_fill(world.config, prices(world), [FillDemand("A+R", "rerank-v5.0-pro", (3,), None)])
    searched = build_run_world(tmp_path / "other", billing_unit="search_units")
    with pytest.raises(ConfigError, match="billing unit"):
        estimate_replay_fill(searched.config, prices(searched), [FillDemand("A+R", "rerank-v5.0-pro", (3,), None)])


# --- the caption variability run (DESIGN.md §9.6) -------------------------------------------------

#: One (query, repeat) pair at RUN_PRICES: 1200 x 3 + 40 x 15 + 11 x 2, per million (no rerank, no image embedding).
PAIR_COST = 0.004222


def test_a_variability_run_needs_only_the_vlm_and_the_text_embedding_price(tmp_path: Path) -> None:
    world = build_run_world(tmp_path)
    only_text = "\n".join(line for line in RUN_PRICES.splitlines() if "rerank" not in line and "large" not in line)
    require_variability_prices(world.config, prices(world, only_text.replace("image_input: 4.0, ", "") + "\n"))
    with pytest.raises(ConfigError, match="vlm-stub"):
        require_variability_prices(world.config, prices(world, RUN_PRICES.replace("  vlm-stub:", "  other:")))
    with pytest.raises(ConfigError, match="embed-v5.0-pro"):
        require_variability_prices(world.config, prices(world, RUN_PRICES.replace("input: 2.0, ", "input: null, ")))


def test_the_variability_estimate_prices_every_pair_at_the_source_runs_average_usage(tmp_path: Path) -> None:
    world = build_run_world(tmp_path)
    run_dir = world.run().run_dir
    estimate = estimate_variability_cost(world.config, prices(world), run_dir, n_calls=18)
    assert math.isclose(estimate.per_query_total, PAIR_COST, abs_tol=ZERO_ABS_TOL)
    assert math.isclose(estimate.total, PAIR_COST * 18, abs_tol=ZERO_ABS_TOL)
    assert set(estimate.per_query) == {"vlm input", "vlm output", "caption embedding"}  # no rerank, no query image
    assert (estimate.source_run_id, estimate.n_queries, estimate.n_warmup) == (run_dir.name, 18, 0)
    text = estimate.describe()
    assert f"from run {run_dir.name}" in text and "(18 caption calls + 0 warm-up)" in text and "0.0760 USD" in text


def test_a_refused_caption_is_left_out_of_the_variability_averages(tmp_path: Path) -> None:
    world = build_run_world(tmp_path)
    world.stubs.act_on(world.measured[0], "refuse")
    run_dir = world.run().run_dir
    estimate = estimate_variability_cost(world.config, prices(world), run_dir, n_calls=1)
    assert math.isclose(estimate.per_query["vlm output"], 40 * 15 / 1e6, abs_tol=ZERO_ABS_TOL)


def test_a_variability_estimate_needs_a_per_query_file_with_usage(tmp_path: Path) -> None:
    world = build_run_world(tmp_path)
    empty = tmp_path / "empty-run"
    empty.mkdir()
    with pytest.raises(ConfigError, match="per_query"):
        estimate_variability_cost(world.config, prices(world), empty, n_calls=1)
    refused = {"a_vlm_input_tokens": "1000", "a_vlm_output_tokens": "0", "a_embed_tokens": "", "r_billed": "", "q_embed_tokens": "1", "a_refused": "true"}
    with pytest.raises(ConfigError, match="no query has a value"):
        estimate_variability_cost(world.config, prices(world), fake_smoke_run(tmp_path, [refused]), n_calls=1)
