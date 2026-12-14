"""``bench analyze``: cost, actual spend, indexing cost and caption variability (DESIGN.md §5.4, §5.5, §5.8, §10.4)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from benchmark.common.usage import vlm_tokens
from benchmark.config import ConfigError
from benchmark.evaluation.analysis import AnalysisError, VariabilityInputs
from benchmark.evaluation.cost import (
    actual_spend,
    call_cost,
    check_prices,
    index_cost,
    run_models,
)
from benchmark.evaluation.variability import check_variability_run
from tests.unit.analyze_world import (
    PRICES_TEXT,
    analyze,
    build_run,
    call,
    calls_for,
    pid,
    qid,
    run_config,
    settings_and_prices,
)

N = 20


def test_cost_per_1000_queries_and_breakdown(tmp_path: Path) -> None:
    out = analyze(build_run(N, variants=("a-large", "a+r-fast")), tmp_path)
    systems = out.summary["systems"]
    a = systems["A"]["cost_per_1000_usd"]
    # 1000 x 3 + 50 x 15 + 10 x 2 = 3,770 micro-USD per query
    assert a["total"] == pytest.approx(3.77)
    assert a["breakdown"] == {"vlm_input": pytest.approx(3.0), "vlm_output": pytest.approx(0.75), "embed": pytest.approx(0.02)}
    assert (a["ci_lo"], a["ci_high"], a["n_completed"], a["gpu_range"]) == (pytest.approx(3.77), pytest.approx(3.77), N, None)
    assert systems["A+R"]["cost_per_1000_usd"]["total"] == pytest.approx(3.77 + 0.08)
    assert systems["A+R"]["cost_per_1000_usd"]["breakdown"]["rerank"] == pytest.approx(0.08)
    assert systems["B"]["cost_per_1000_usd"]["total"] == pytest.approx(4.0)  # 1,000 image tokens at the image price
    assert systems["B"]["cost_per_1000_usd"]["breakdown"] == {"embed": pytest.approx(4.0)}
    assert systems["C"]["cost_per_1000_usd"]["total"] == pytest.approx(4.0)
    assert systems["a-large"]["cost_per_1000_usd"]["total"] == pytest.approx(10.0 + 3.0 + 0.024)
    assert systems["a+r-fast"]["cost_per_1000_usd"]["total"] == pytest.approx(3.77 + 0.04)  # Fast reranker price


def test_cost_covers_completed_queries_only_and_contrasts_use_the_intersection(tmp_path: Path) -> None:
    def edit(i: int, row: dict[str, Any]) -> None:
        if i == 0:
            row.update(q_error="http_503", q_attempts=4, q_ms_embed=None, b_ms_total=None, c_ms_total=None, q_embed_tokens=None)
        if i == 1:
            row.update(a_refused=True, a_embed_attempts=0, r_attempts=0, a_ms_total=None, r_ms_total=None, a_embed_tokens=None)

    out = analyze(build_run(N, edit=edit), tmp_path, allow_high_failure_rate=True)
    systems = out.summary["systems"]
    assert systems["A"]["cost_per_1000_usd"]["n_completed"] == N - 1
    assert systems["B"]["cost_per_1000_usd"]["n_completed"] == N - 1
    contrasts = {(c["system_a"], c["system_b"]): c for c in out.summary["cost_contrasts"]}
    b_vs_a = contrasts[("B", "A")]
    assert b_vs_a["n_common"] == N - 2  # a query neither failed nor was refused for either system
    assert b_vs_a["delta"] == pytest.approx(4.0 - 3.77)
    assert b_vs_a["metric"] == "cost_per_1000_usd"
    assert set(b_vs_a) == {"system_a", "system_b", "metric", "value_a", "value_b", "delta", "delta_ci_lo", "delta_ci_high", "n_common"}
    assert len({(c["system_a"], c["system_b"]) for c in out.summary["cost_contrasts"]}) == len(out.summary["cost_contrasts"])


def test_empty_completed_set_gives_null_cost(tmp_path: Path) -> None:
    def edit(i: int, row: dict[str, Any]) -> None:
        row.update(q_error="http_503", q_attempts=4, q_ms_embed=None, b_ms_total=None, c_ms_total=None, q_embed_tokens=None)

    out = analyze(build_run(N, edit=edit), tmp_path, allow_high_failure_rate=True, allow_degenerate=True)
    b = out.summary["systems"]["B"]["cost_per_1000_usd"]
    assert (b["total"], b["ci_lo"], b["n_completed"]) == (None, None, 0)
    assert b["breakdown"] == {"embed": None}
    row = next(c for c in out.summary["cost_contrasts"] if (c["system_a"], c["system_b"]) == ("B", "A"))
    assert (row["delta"], row["value_a"], row["n_common"]) == (None, None, 0)


def test_completed_query_with_an_empty_usage_cell_is_an_error(tmp_path: Path) -> None:
    def edit(i: int, row: dict[str, Any]) -> None:
        if i == 0:
            row["a_vlm_input_tokens"] = None

    with pytest.raises(ValueError, match="a_vlm_input_tokens is empty"):
        analyze(build_run(N, edit=edit), tmp_path)


def test_rerank_unit_mismatch_stops_the_analysis(tmp_path: Path) -> None:
    prices = PRICES_TEXT.replace("rerank-v5.0-pro: {unit: per_1m_tokens", "rerank-v5.0-pro: {unit: per_1k_search_units")
    with pytest.raises(ConfigError, match="factor of 1,000"):
        analyze(build_run(N), tmp_path, prices_text=prices)
    with pytest.raises(ConfigError, match="factor of 1,000"):  # the Fast reranker is checked too
        analyze(build_run(N, variants=("a+r-fast",)), tmp_path, prices_text=PRICES_TEXT.replace("rerank-v5.0-fast: {unit: per_1m_tokens", "rerank-v5.0-fast: {unit: per_1k_search_units"))


def test_missing_price_is_a_config_error_naming_the_key(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"models\.embed-v5\.0-pro\.image_input"):
        analyze(build_run(N), tmp_path, prices_text=PRICES_TEXT.replace("image_input: 4.0, ", ""))
    no_gpu = PRICES_TEXT.replace("price_per_hour: 3.6", "price_per_hour: null")
    with pytest.raises(ConfigError, match="gpu.price_per_hour"):
        analyze(build_run(N, variants=("b-dinov2",)), tmp_path, prices_text=no_gpu)
    analyze(build_run(N), tmp_path, prices_text=no_gpu)  # GPU prices matter only with an open-weight variant


def test_run_models_reads_the_run_config_and_names_what_is_missing() -> None:
    models = run_models(run_config(variants=("a-large", "a+r-fast")))
    assert (models.vlm_id, models.large_vlm_id, models.fast_rerank_id) == ("vlm-stub", "vlm-large-stub", "rerank-v5.0-fast")
    assert models.vlm_providers == {"vlm-stub": "openai", "vlm-large-stub": "openai"}
    broken = run_config()
    del broken["rerank_billing_unit"]
    with pytest.raises(ValueError, match="rerank_billing_unit"):
        run_models(broken)


# --- actual spend ------------------------------------------------------------------------------------------------


def _models_and_prices(tmp_path: Path) -> Any:
    _, prices, _ = settings_and_prices(tmp_path)
    models = run_models(run_config(variants=("a-large",)))
    check_prices(models, prices)
    return models, prices


def test_actual_spend_prices_live_usage_by_phase_and_skips_cache_hits(tmp_path: Path) -> None:
    models, prices = _models_and_prices(tmp_path)
    warm = [call("w", "A", "vlm", {"prompt_tokens": 2000, "completion_tokens": 100}, phase="warmup")]
    failed_downstream = [call("q", "A", "vlm", {"prompt_tokens": 1000, "completion_tokens": 50})]  # paid, then failed
    failed_call = [call("q", "A", "embed_text", None, attempts=4, error_code="http_503", ms=None)]  # no usage reported
    cached = [call("q", "B+C", "embed_image", {"image_tokens": 5000}, local_cache_hit=True)]
    local = [call("q", "b-dinov2", "local_embed", {"gpu_seconds": 0.5}, model_id="facebook/dinov2-large", pipeline="b-dinov2")]
    fill = [call("q", "A+R", "rerank", {"input_tokens": 100}, phase="replay_fill")]
    spend = actual_spend([*warm, *failed_downstream, *failed_call, *cached, *local, *fill, *calls_for("z")], models, prices)
    assert spend.by_phase == {
        "measured": pytest.approx(0.00375 + 0.00785),  # the paid-then-failed VLM call and a clean query
        "replay_fill": pytest.approx(0.0001),
        "warmup": pytest.approx(0.006 + 0.0015),
    }
    assert spend.total == pytest.approx(sum(spend.by_phase.values()))
    assert math.isclose(spend.gpu_seconds_total, 0.5, abs_tol=1e-9)  # reported, priced at 0.0 per forward pass


def test_a_rerank_call_is_priced_in_the_runs_billing_unit(tmp_path: Path) -> None:
    models, prices = _models_and_prices(tmp_path)
    assert call_cost(call("q", "A+R", "rerank", {"input_tokens": 1_000_000}), models, prices) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="not a model of the run"):
        call_cost(call("q", "A", "vlm", {"prompt_tokens": 1}, model_id="other"), models, prices)


def test_actual_spend_of_a_run_matches_the_fixture(tmp_path: Path) -> None:
    out = analyze(build_run(N), tmp_path)
    assert out.summary["actual_spend_usd"]["total"] == pytest.approx(N * (0.00377 + 0.00008 + 0.004))
    assert out.summary["actual_spend_usd"]["by_phase"] == {"measured": pytest.approx(N * 0.00785)}
    assert out.summary["actual_spend_usd"]["gpu_seconds_total"] == 0.0


def test_vlm_usage_fields_per_provider() -> None:
    assert vlm_tokens("openai", {"prompt_tokens": 10, "completion_tokens": 5, "prompt_tokens_details": {"image_tokens": 7}}) == (10, 5, 7)
    assert vlm_tokens("anthropic", {"input_tokens": 10, "output_tokens": 5}) == (10, 5, None)
    gemini = {"promptTokenCount": 10, "candidatesTokenCount": 5, "thoughtsTokenCount": 3,
              "promptTokensDetails": [{"modality": "IMAGE", "tokenCount": 8}]}  # fmt: skip
    assert vlm_tokens("gemini", gemini) == (10, 8, 8)
    assert vlm_tokens("openai", None) == (None, None, None)
    with pytest.raises(ValueError, match="unknown VLM provider"):
        vlm_tokens("other", {})


# --- indexing cost -----------------------------------------------------------------------------------------------


def _meta(index: str, tokens: float, **over: Any) -> dict[str, Any]:
    meta = {
        "index": index, "model_id": "embed-v5.0-pro", "n_rows": 10, "n_duplicate_rows": 1, "wall_s_total": 12.5, "has_cache_hits": True,
        "paid_usage": {"tokens": tokens, "gpu_seconds": None, "n_calls": 3},
        "from_scratch_usage": {"tokens": tokens * 2, "gpu_seconds": None, "n_items_by_batch_share": 4},
    }  # fmt: skip
    meta.update(over)
    return meta


def test_indexing_cost_prices_text_and_image_tokens_separately(tmp_path: Path) -> None:
    models, prices = _models_and_prices(tmp_path)
    text = index_cost(_meta("text", 1_000_000), models, prices, variant=None)
    image = index_cost(_meta("image", 1_000_000), models, prices, variant=None)
    assert text["paid"] == {"tokens": 1_000_000, "gpu_seconds": None, "n_calls": 3, "cost_usd": pytest.approx(2.0)}
    assert text["from_scratch"]["cost_usd"] == pytest.approx(4.0)
    assert image["paid"]["cost_usd"] == pytest.approx(4.0)
    assert (text["wall_s_total"], text["has_cache_hits"], text["n_rows"], text["n_duplicate_rows"]) == (12.5, True, 10, 1)
    gpu = index_cost(
        _meta("image", 0, paid_usage={"tokens": None, "gpu_seconds": 7200.0, "n_calls": 2},
              from_scratch_usage={"tokens": None, "gpu_seconds": 3600.0, "n_items_by_batch_share": 0}),
        models, prices, variant="b-dinov2",
    )  # fmt: skip
    assert gpu["paid"]["cost_usd"] == pytest.approx(7.2) and gpu["from_scratch"]["cost_usd"] == pytest.approx(3.6)


def test_indexing_cost_lands_in_the_summary_under_the_index_names(tmp_path: Path) -> None:
    out = analyze(build_run(N), tmp_path, index_metas={"text": _meta("text", 500_000), "image": _meta("image", 250_000)})
    assert list(out.summary["indexing_cost"]) == ["image", "text"]
    assert out.summary["indexing_cost"]["text"]["paid"]["cost_usd"] == pytest.approx(1.0)


# --- caption variability --------------------------------------------------------------------------------------------


def _variability(repeats: list[dict[str, Any]], rankings: dict[str, dict[str, list[tuple[str, float]]]], calls: list[dict[str, Any]] | None = None, *, configured: int = 3) -> VariabilityInputs:
    config = run_config(run_mode="variability")
    config["config"]["run"]["variability"]["repeats"] = configured
    config.update(run_id="20261214T120000Z", variability_of="20261214T102229Z")
    return VariabilityInputs(config, repeats, rankings, calls or [])


def _vrow(i: int, repeat: int, caption: str, **over: Any) -> dict[str, Any]:
    row = {"query_id": qid(i), "repeat": repeat, "caption": caption, "caption_truncated": False, "refused": False, "error": None}
    row.update(over)
    return row


def test_variability_shares_on_a_hand_built_run(tmp_path: Path) -> None:
    rows, rankings = [], {"A-rep0": {}, "A-rep1": {}, "A-rep2": {}}
    # query 0: identical captions, same top-1, same hit
    # query 1: identical captions but the search tie-breaks differently: top-1 differs, hit@1 differs
    # query 2: caption differs, top-1 the same (and right)
    # query 3: a refusal in one repeat: its own outcome in all three shares
    for r in range(3):
        rows += [_vrow(0, r, "chair"), _vrow(1, r, "table"), _vrow(2, r, f"lamp {r % 2}")]
        rows.append(_vrow(3, r, "" if r == 1 else "sofa", refused=r == 1))
        rankings[f"A-rep{r}"][qid(0)] = [(pid(0), 1.0), (pid(5), 0.9)]
        rankings[f"A-rep{r}"][qid(1)] = [(pid(1) if r == 0 else pid(7), 1.0)]
        rankings[f"A-rep{r}"][qid(2)] = [(pid(2), 1.0)]
        if r != 1:
            rankings[f"A-rep{r}"][qid(3)] = [(pid(3), 1.0)]
    variability_calls = [call(qid(0), "A", "vlm", {"prompt_tokens": 1000, "completion_tokens": 50}, phase="variability")]
    out = analyze(build_run(N), tmp_path, variability=_variability(rows, rankings, variability_calls))
    block = out.summary["variability"]
    assert (block["variability_run_id"], block["n_queries"], block["repeats"]) == ("20261214T120000Z", 4, 3)
    assert block["top1_instability"]["value"] == pytest.approx(2 / 4)  # queries 1 and 3
    assert block["hit1_instability"]["value"] == pytest.approx(2 / 4)  # queries 1 and 3
    assert block["caption_text_instability"]["value"] == pytest.approx(2 / 4)  # queries 2 and 3
    assert 0.0 <= block["top1_instability"]["ci_lo"] <= 0.5 <= block["top1_instability"]["ci_high"] <= 1.0
    assert block["actual_spend_usd"] == pytest.approx(0.00375)
    assert out.analysis["caption_variability"] == block
    assert out.summary["actual_spend_usd"]["by_phase"] == {"measured": pytest.approx(N * 0.00785)}  # its spend stays out
    assert out.summary["systems"]["A"]["latency_ms"]["n_latency_eligible"] == N  # and its calls out of every table


def test_variability_rejects_incomplete_foreign_and_misconfigured_runs(tmp_path: Path) -> None:
    rows = [_vrow(0, 0, "a"), _vrow(0, 1, "a"), _vrow(0, 2, "a"), _vrow(1, 0, "b"), _vrow(1, 1, "b")]  # query 1 lacks repeat 2
    with pytest.raises(AnalysisError, match="does not have exactly the repeats"):
        analyze(build_run(N), tmp_path, variability=_variability(rows, {}))
    with pytest.raises(AnalysisError, match="not a query of the analysed run"):
        analyze(build_run(N), tmp_path, variability=_variability([_vrow(99, r, "a") for r in range(3)], {}))
    # R is the variability run's own configured repeats: an extra repeat 3 is as wrong as a missing one
    four = [_vrow(0, r, "a") for r in range(4)]
    with pytest.raises(AnalysisError, match="does not have exactly the repeats"):
        analyze(build_run(N), tmp_path, variability=_variability(four, {}))
    assert analyze(build_run(N), tmp_path, variability=_variability(four, {}, configured=4)).summary["variability"]["repeats"] == 4
    short = [_vrow(0, r, "a") for r in range(2)]  # two repeats written, three configured
    with pytest.raises(AnalysisError, match="does not have exactly the repeats"):
        analyze(build_run(N), tmp_path, variability=_variability(short, {}))


def test_check_variability_run_validates_mode_and_source() -> None:
    good = run_config(run_mode="variability")
    good["variability_of"] = "R1"
    check_variability_run(good, "R1")
    with pytest.raises(ConfigError, match="must be a variability run"):
        check_variability_run(run_config(), "R1")
    with pytest.raises(ConfigError, match="not 'R2'"):
        check_variability_run(good, "R2")
