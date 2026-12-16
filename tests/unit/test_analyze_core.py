"""``bench analyze``, the computation (DESIGN.md §6, §9.4): metrics, eligibility, families, sensitivity, examples, power."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import pytest

from benchmark.common.determinism import derive_rng
from benchmark.config import ConfigError, ReportExamples
from benchmark.evaluation.analysis import (
    AnalysisError,
    Flags,
    HighFailureRateError,
    analyze_run,
)
from benchmark.evaluation.stats import DegenerateFamilyMemberError
from benchmark.io_csv import SUMMARY_KEYS
from tests.unit.analyze_world import (
    analyze,
    build_run,
    call,
    config_families,
    prepared,
    qid,
    settings_and_prices,
)

N = 40


def _by(entries: list[dict[str, Any]], a: str, b: str, metric: str) -> dict[str, Any]:
    (found,) = (e for e in entries if (e["system_a"], e["system_b"], e["metric"]) == (a, b, metric))
    return found


def _all_entries(summary: dict[str, Any]) -> list[dict[str, Any]]:
    return [e for key in ("primary", "secondary", "exploratory") for e in summary["contrasts"][key]]


def _metrics_of(out: Any, system: str) -> dict[str, dict[str, Any]]:
    return {r["query_id"]: r for r in out.metrics if r["variant"] == system}


# --- metrics rows ---------------------------------------------------------------------------------------------


def test_metrics_has_one_row_per_system_and_measured_query(tmp_path: Path) -> None:
    out = analyze(build_run(N, variants=("a+r-fast",)), tmp_path)
    assert len(out.metrics) == 5 * N
    keys = [(r["variant"], r["query_id"]) for r in out.metrics]
    assert len(set(keys)) == len(keys)
    assert [r["variant"] for r in out.metrics][::N] == ["A", "A+R", "B", "C", "a+r-fast"]


def test_refused_caption_is_a_miss_for_a_and_a_plus_r_only(tmp_path: Path) -> None:
    def edit(i: int, row: dict[str, Any]) -> None:
        if i == 0:
            row.update(a_refused=True, a_embed_attempts=0, r_attempts=0, a_ms_total=None, r_ms_total=None)

    out = analyze(build_run(N, edit=edit), tmp_path, allow_high_failure_rate=True)
    for system in ("A", "A+R"):
        miss = _metrics_of(out, system)[qid(0)]
        assert (miss["hit@1"], miss["hit@5"], miss["hit@100"], miss["mrr@100"]) == (0, 0, 0, 0.0)
        assert miss["first_relevant_rank"] is None
        assert miss["n_results"] == 0
    assert _metrics_of(out, "B")[qid(0)]["n_results"] == 10
    assert out.summary["systems"]["A"]["refusals"] == 1
    assert out.summary["systems"]["A"]["refused_query_ids"] == [qid(0)]
    assert out.summary["systems"]["B"]["refusals"] == 0
    assert out.summary["systems"]["A"]["failed_query_ids"] == []


def test_failed_query_embedding_is_a_miss_for_b_and_c(tmp_path: Path) -> None:
    def edit(i: int, row: dict[str, Any]) -> None:
        if i == 1:
            row.update(q_error="http_503", q_attempts=4, q_ms_embed=None, b_ms_total=None, c_ms_total=None)

    out = analyze(build_run(N, edit=edit), tmp_path, allow_high_failure_rate=True)
    for system in ("B", "C"):
        assert _metrics_of(out, system)[qid(1)]["n_results"] == 0
        assert _metrics_of(out, system)[qid(1)]["hit@100"] == 0
    assert _metrics_of(out, "A")[qid(1)]["n_results"] == 10
    assert out.summary["systems"]["B"]["failed_query_ids"] == [qid(1)] and out.summary["systems"]["A"]["failed_query_ids"] == []
    # the failed query stays in the common subset of every contrast (a miss, not a dropped query)
    assert _by(out.summary["contrasts"]["primary"], "B", "A", "hit@1")["n_common"] == N


def test_result_for_a_failed_system_is_an_inconsistency(tmp_path: Path) -> None:
    run = build_run(N)
    run.per_query[0]["a_error"] = "timeout"
    with pytest.raises(AnalysisError, match="failed or was refused"):
        analyze(run, tmp_path, allow_high_failure_rate=True)


def test_query_product_outside_its_group_is_an_error(tmp_path: Path) -> None:
    run = build_run(N)
    run.per_query[0]["product_id"] = "P999@amazon.com"
    with pytest.raises(AnalysisError, match="not in group"):
        analyze(run, tmp_path)


# --- failure limit -----------------------------------------------------------------------------------------------


def _failing(n_failed: int) -> Any:
    def edit(i: int, row: dict[str, Any]) -> None:
        if i < n_failed:
            row.update(q_error="http_500", q_attempts=4, q_ms_embed=None, b_ms_total=None, c_ms_total=None)

    return edit


def test_run_above_the_failure_limit_is_refused_without_the_flag(tmp_path: Path) -> None:
    run = build_run(N, edit=_failing(3))  # 7.5% of the queries for B and C
    with pytest.raises(HighFailureRateError, match="allow-high-failure-rate"):
        analyze(run, tmp_path)
    out = analyze(run, tmp_path, allow_high_failure_rate=True)
    assert out.analysis["flags"]["allow_high_failure_rate"] is True
    assert out.summary["flags"]["allow_high_failure_rate"] is True


def test_run_at_the_failure_limit_is_analysed(tmp_path: Path) -> None:
    out = analyze(build_run(50, edit=_failing(1)), tmp_path)  # 2.0% is not "more than" 2%
    assert out.summary["n_queries"] == 50


def test_smoke_run_is_exempt_from_the_failure_limit(tmp_path: Path) -> None:
    out = analyze(build_run(20, edit=_failing(3), run_mode="smoke", is_smoke=True), tmp_path)
    assert out.summary["flags"]["is_smoke"] is True


def test_variability_run_is_not_analysed_as_the_run(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="measured, smoke and replay"):
        analyze(build_run(N, run_mode="variability"), tmp_path)


# --- latency eligibility -----------------------------------------------------------------------------------------


def _vlm_retried(i: int, row: dict[str, Any]) -> None:
    if i == 5:  # two 429s then success: three attempts, the timing cells hold the last attempt only
        row.update(a_vlm_attempts=3, a_ms_total_incl_retries=4000.0, r_ms_total_incl_retries=4300.0)


def test_vlm_retry_leaves_primary_latency_but_not_accuracy(tmp_path: Path) -> None:
    out = analyze(build_run(N, edit=_vlm_retried), tmp_path)
    systems = out.summary["systems"]
    assert systems["A"]["latency_ms"]["n_latency_eligible"] == N - 1
    assert systems["A+R"]["latency_ms"]["n_latency_eligible"] == N - 1
    assert systems["B"]["latency_ms"]["n_latency_eligible"] == N
    assert systems["A"]["latency_exclusions"] == {"failure": 0, "refusal": 0, "cache_hit": 0, "retry": 1}
    assert systems["A"]["retries"] == 0  # retries come from the calls file, which this fixture left at one attempt
    assert _metrics_of(out, "A")[qid(5)]["n_results"] == 10  # counted in accuracy
    assert _by(out.summary["contrasts"]["primary"], "B", "A", "hit@1")["n_common"] == N


def test_rerank_retry_removes_the_query_from_a_plus_r_only(tmp_path: Path) -> None:
    def edit(i: int, row: dict[str, Any]) -> None:
        if i == 7:
            row.update(r_attempts=2, r_ms_total_incl_retries=2500.0)

    out = analyze(build_run(N, edit=edit), tmp_path)
    systems = out.summary["systems"]
    assert systems["A+R"]["latency_ms"]["n_latency_eligible"] == N - 1
    assert systems["A"]["latency_ms"]["n_latency_eligible"] == N
    entries = _all_entries(out.summary)
    assert _by(entries, "B", "A", "total_ms")["n_common"] == N
    assert _by(entries, "C", "A", "total_ms")["n_common"] == N
    assert _by(entries, "A+R", "A", "total_ms")["n_common"] == N - 1
    assert _by(entries, "A+R", "B", "total_ms")["n_common"] == N - 1


def test_exclusion_reasons_one_per_query_in_a_fixed_order(tmp_path: Path) -> None:
    def edit(i: int, row: dict[str, Any]) -> None:
        if i == 0:  # a failure and a retry: counted as a failure
            row.update(a_error="http_503", a_vlm_attempts=4, a_embed_attempts=0, r_attempts=0, a_ms_total=None, r_ms_total=None)
        if i == 1:
            row.update(a_refused=True, a_embed_attempts=0, r_attempts=0, a_ms_total=None, r_ms_total=None)
        if i == 2:
            row.update(a_embed_attempts=None, a_ms_embed=None, a_ms_total=None, r_ms_total=None)
        if i == 3:
            row.update(a_embed_attempts=2)

    out = analyze(build_run(N, edit=edit), tmp_path, allow_high_failure_rate=True)
    exclusions = out.summary["systems"]["A"]["latency_exclusions"]
    assert exclusions == {"failure": 1, "refusal": 1, "cache_hit": 1, "retry": 1}
    assert out.summary["systems"]["A"]["latency_ms"]["n_latency_eligible"] == N - 4
    assert out.summary["systems"]["A"]["failures"] == 1


def test_latency_effect_is_the_median_of_paired_differences(tmp_path: Path) -> None:
    out = analyze(build_run(N), tmp_path)
    row = _by(out.summary["contrasts"]["secondary"], "B", "A", "total_ms")
    assert row["in_family"] is True
    # B total 42 + i/100 against A total 941 + i: every query is faster with B, by about 918 ms
    assert -925.0 < row["delta"] < -910.0
    assert math.isclose(row["share_first_faster"], 1.0, abs_tol=1e-6)
    assert row["n_common"] == N


def test_search_time_row_compares_c_with_b_and_has_no_total_row(tmp_path: Path) -> None:
    def edit(i: int, row: dict[str, Any]) -> None:
        if i == 3:  # a retried query embedding: out of total_ms, but its search time still counts
            row.update(q_attempts=2, q_ms_embed_incl_retries=900.0)
        if i == 4:
            row.update(q_error="http_503", q_attempts=4, q_ms_embed=None, b_ms_search=None, c_ms_search=None, b_ms_total=None, c_ms_total=None)

    out = analyze(build_run(N, edit=edit), tmp_path, allow_high_failure_rate=True)
    entries = [e for e in _all_entries(out.summary) if (e["system_a"], e["system_b"]) == ("C", "B") and "median_a" in e]
    assert [e["metric"] for e in entries] == ["search_ms"]
    assert entries[0]["n_common"] == N - 1  # the failed embedding only
    assert entries[0]["in_family"] is False
    assert [r["metric"] for r in out.latency_comparison if (r["system_a"], r["system_b"]) == ("C", "B")] == ["search_ms"]


def test_retry_sensitivity_row_uses_incl_retries_fields(tmp_path: Path) -> None:
    out = analyze(build_run(N, edit=_vlm_retried), tmp_path)
    sensitivity = out.summary["sensitivity"]["latency_including_retries"]
    assert sensitivity["systems"]["A"]["n"] == N  # the retried query is in
    assert sensitivity["systems"]["A"]["median"]["value"] is not None
    row = _by(sensitivity["contrasts"], "B", "A", "total_ms_incl_retries")
    assert row["in_family"] is False
    assert row["p_value_adjusted"] is None
    assert row["n_common"] == N
    assert all(c["metric"] == "total_ms_incl_retries" for c in sensitivity["contrasts"])
    assert not any(e["metric"] == "total_ms_incl_retries" for e in _all_entries(out.summary))


def test_accuracy_sensitivity_drops_transport_failures_but_keeps_refusals(tmp_path: Path) -> None:
    def edit(i: int, row: dict[str, Any]) -> None:
        if i == 0:
            row.update(q_error="http_503", q_attempts=4, q_ms_embed=None, b_ms_total=None, c_ms_total=None)
        if i == 1:
            row.update(a_refused=True, a_embed_attempts=0, r_attempts=0, a_ms_total=None, r_ms_total=None)
        if i == 2:
            row.update(r_error="timeout", r_attempts=4, r_ms_rerank=None, r_ms_total=None)

    out = analyze(build_run(N, edit=edit), tmp_path, allow_high_failure_rate=True)
    block = out.summary["sensitivity"]["accuracy_excluding_failures"]
    assert block["n_queries"] == N - 2  # query 0 (q_error) and 2 (r_error); the refusal stays
    assert all(r["n_common"] == N - 2 for r in block["contrasts"])
    assert all(r["in_family"] is False for r in block["contrasts"])


# --- confirmatory runs, families -----------------------------------------------------------------------------------


def test_confirmatory_run_has_both_families_with_holm(tmp_path: Path) -> None:
    out = analyze(build_run(N), tmp_path)
    assert out.analysis["confirmatory"] is True
    assert out.analysis["families"]["primary"]["m"] == 2
    assert out.analysis["families"]["secondary"]["m"] == 6
    primary = out.summary["contrasts"]["primary"]
    assert [(e["system_a"], e["system_b"], e["metric"]) for e in primary] == [("B", "A", "hit@1"), ("C", "A", "hit@1")]
    assert all(e["in_family"] and e["significant"] is not None for e in primary)
    ps = sorted(r["p_value"] for r in out.analysis["families"]["primary"]["rows"])
    adjusted = sorted(r["p_value_adjusted"] for r in out.analysis["families"]["primary"]["rows"])
    assert math.isclose(adjusted[0], min(1.0, 2 * ps[0]), abs_tol=1e-9)  # Holm: smallest p times m
    assert len(out.summary["contrasts"]["secondary"]) == 6
    assert any(e["metric"] == "total_ms" for e in out.summary["contrasts"]["secondary"])
    exploratory = out.summary["contrasts"]["exploratory"]
    assert exploratory and all(e["in_family"] is False and e["p_value_adjusted"] is None and e["significant"] is None for e in exploratory)
    assert {(e["system_a"], e["system_b"]) for e in exploratory} >= {("C", "B"), ("A+R", "A")}


def test_hit_at_10_contrasts_are_exploratory_on_a_confirmatory_run(tmp_path: Path) -> None:
    out = analyze(build_run(N), tmp_path)
    assert out.analysis["families"]["primary"]["m"] == 2 and out.analysis["families"]["secondary"]["m"] == 6
    for name in ("primary", "secondary"):
        assert all(e["metric"] != "hit@10" for e in out.summary["contrasts"][name])
    for pair in (("B", "A"), ("C", "A")):
        row = _by(out.summary["contrasts"]["exploratory"], *pair, "hit@10")
        assert row["in_family"] is False and row["p_value_adjusted"] is None and row["significant"] is None
        assert row["n_10"] is not None and row["n_01"] is not None
    csv_rows = [r for r in out.comparison if r["metric"] == "hit@10"]
    assert csv_rows and all(r["in_family"] is False and r["p_value_adjusted"] is None and r["significant"] is None for r in csv_rows)
    assert all(r["hit@10"] in (0, 1) for r in out.metrics)
    for system in out.summary["systems"].values():
        assert set(system["hit@10"]) == {"mean", "ci_lo", "ci_high"}


def test_discordant_counts_and_statistic_on_hit_rows(tmp_path: Path) -> None:
    out = analyze(build_run(N), tmp_path)
    row = _by(out.summary["contrasts"]["primary"], "B", "A", "hit@1")
    assert (row["n_10"], row["n_01"]) == (20, 10)  # B-only right, A-only right
    assert math.isclose(row["statistic"], row["delta"], abs_tol=1e-9)
    assert _by(out.summary["contrasts"]["secondary"], "B", "A", "mrr@100")["n_10"] is None
    latency = _by(out.summary["contrasts"]["secondary"], "B", "A", "total_ms")
    assert latency["statistic"] is not None and latency["statistic"] >= 0.0  # a Wilcoxon W
    assert "n_10" not in latency


def test_observed_discordance_and_power_use_the_runs_own_n(tmp_path: Path) -> None:
    out = analyze(build_run(N), tmp_path)
    power = out.summary["power"]
    assert power["n_groups"] == N
    assert power["alpha"] == pytest.approx(0.025)
    assert [e["d"] for e in power["mde_by_discordance"]] == [0.1, 0.2, 0.3]
    assert power["mde_by_discordance"][0] == {"d": 0.1, "mde": None, "reachable": False}
    assert power["observed_discordance"][0] == {"system_a": "B", "system_b": "A", "d": 0.75, "n_10": 20, "n_01": 10}
    assert out.analysis["observed_discordance"] == power["observed_discordance"]


def test_untestable_family_member_stops_unless_allowed(tmp_path: Path) -> None:
    def edit(i: int, row: dict[str, Any]) -> None:
        row.update(a_vlm_attempts=2)  # every query retried for A: A's latency set is empty

    run = build_run(N, edit=edit)
    with pytest.raises(DegenerateFamilyMemberError, match="total_ms"):
        analyze(run, tmp_path)
    out = analyze(run, tmp_path, allow_degenerate=True)
    assert out.analysis["families"]["secondary"]["m"] == 6
    degenerate = _by(out.summary["contrasts"]["secondary"], "B", "A", "total_ms")
    assert degenerate["p_value"] == 1.0 and degenerate["n_common"] == 0
    assert degenerate["statistic"] is None and degenerate["median_a"] is None
    assert {(r["system_a"], r["metric"]) for r in out.analysis["degenerate_rows"]} >= {("B", "total_ms"), ("C", "total_ms")}
    assert out.analysis["flags"]["allow_degenerate"] is True


@pytest.mark.parametrize(
    "config_args",
    [
        {"query_set": "spin"},
        {"query_set": "customer"},  # exploratory even on the full gallery (DESIGN.md §6.5)
        {"gallery": "small-mvr"},
        {"run_mode": "smoke", "is_smoke": True},
    ],
)
def test_other_runs_are_not_confirmatory_and_have_no_families(tmp_path: Path, config_args: dict[str, Any]) -> None:
    out = analyze(build_run(20, **config_args), tmp_path)
    assert out.analysis["confirmatory"] is False and out.summary["flags"]["confirmatory"] is False
    assert out.analysis["families"] == {}
    assert out.summary["contrasts"]["primary"] == [] and out.summary["contrasts"]["secondary"] == []
    assert out.summary["contrasts"]["exploratory"]
    assert all(r["in_family"] is False and r["p_value_adjusted"] is None and r["significant"] is None for r in out.comparison)
    assert all(r["in_family"] is False for r in out.latency_comparison)
    assert out.summary["power"]["n_groups"] == 20  # power for the run's own query count


def test_replay_of_a_measured_run_is_confirmatory_and_a_replay_of_smoke_is_not(tmp_path: Path) -> None:
    assert analyze(build_run(N, run_mode="replay"), tmp_path).summary["flags"] == {
        "allow_high_failure_rate": False, "is_replay": True, "is_smoke": False, "confirmatory": True, "preregistration_changed": False,
    }  # fmt: skip
    smoke = analyze(build_run(20, run_mode="replay", is_smoke=True), tmp_path)
    assert smoke.summary["flags"]["confirmatory"] is False and smoke.summary["flags"]["is_replay"] is True


FIRST_RUN = "20261215T150512Z"
LATER_RUN = "20261215T195604Z"


def _flags_of(run: Any, tmp_path: Path, confirmatory_run: str | None) -> dict[str, Any]:
    return analyze(run, tmp_path, confirmatory_run=confirmatory_run).summary["flags"]


def test_named_confirmatory_run_is_confirmatory_and_a_later_run_of_the_same_setting_is_not(tmp_path: Path) -> None:
    first = _flags_of(build_run(N, run_id=FIRST_RUN), tmp_path, FIRST_RUN)
    later = analyze(build_run(N, run_id=LATER_RUN), tmp_path, confirmatory_run=FIRST_RUN)
    assert first["confirmatory"] is True and first["preregistration_changed"] is False
    assert later.summary["flags"]["confirmatory"] is False
    assert later.analysis["families"] == {}
    assert all(r["in_family"] is False and r["significant"] is None for r in later.comparison)


def test_null_confirmatory_run_keeps_the_rule_of_the_setting_alone(tmp_path: Path) -> None:
    assert _flags_of(build_run(N, run_id=LATER_RUN), tmp_path, None)["confirmatory"] is True
    run = build_run(N, run_mode="replay", run_id="20261216T090000Z")
    replay = dataclasses.replace(run, run_config={**run.run_config, "replay_of": FIRST_RUN})
    assert _flags_of(replay, tmp_path, None)["confirmatory"] is True  # a real replay_of must not matter when null


def test_replay_of_the_named_run_is_confirmatory_and_a_replay_of_another_run_is_not(tmp_path: Path) -> None:
    def replay(source: str) -> Any:
        run = build_run(N, run_mode="replay", run_id="20261216T090000Z")
        return dataclasses.replace(run, run_config={**run.run_config, "replay_of": source})

    assert _flags_of(replay(FIRST_RUN), tmp_path, FIRST_RUN)["confirmatory"] is True
    assert _flags_of(replay(LATER_RUN), tmp_path, FIRST_RUN)["confirmatory"] is False
    # A replay of a replay names the replay, not the measured run: it is not followed back.
    assert _flags_of(replay("20261216T080000Z"), tmp_path, FIRST_RUN)["confirmatory"] is False


def test_named_run_that_is_a_smoke_or_another_setting_is_still_not_confirmatory(tmp_path: Path) -> None:
    assert _flags_of(build_run(20, run_id=FIRST_RUN, is_smoke=True), tmp_path, FIRST_RUN)["confirmatory"] is False
    assert _flags_of(build_run(N, run_id=FIRST_RUN, gallery="small"), tmp_path, FIRST_RUN)["confirmatory"] is False


def test_confirmatory_run_is_read_from_the_current_settings_not_the_run_snapshot(tmp_path: Path) -> None:
    run = build_run(N, run_id=FIRST_RUN)  # its snapshot has no stats.confirmatory_run, like the runs made before the key
    assert "confirmatory_run" not in run.run_config["config"]["stats"]
    assert _flags_of(run, tmp_path, FIRST_RUN) == {
        "allow_high_failure_rate": False, "is_replay": False, "is_smoke": False, "confirmatory": True, "preregistration_changed": False,
    }  # fmt: skip


def test_variants_get_automatic_exploratory_contrasts(tmp_path: Path) -> None:
    variants = ("a-large", "a+r-fast", "b-dinov2")
    out = analyze(build_run(N, variants=variants), tmp_path)
    pairs = {(e["system_a"], e["system_b"]) for e in out.summary["contrasts"]["exploratory"]}
    assert {("a-large", "A"), ("a+r-fast", "A+R"), ("a+r-fast", "A"), ("b-dinov2", "B"), ("b-dinov2", "A")} <= pairs
    assert len([1 for r in out.comparison if (r["system_a"], r["system_b"]) == ("a-large", "A")]) == 4  # once, not twice
    assert all(not e["in_family"] for e in out.summary["contrasts"]["exploratory"])


# --- smoke runs served from the cache --------------------------------------------------------------------------------


def test_fully_cached_smoke_run_has_null_latency_and_no_nan(tmp_path: Path) -> None:
    def edit(i: int, row: dict[str, Any]) -> None:
        for column in list(row):
            if column.endswith(("_attempts", "_ms_total", "_incl_retries")) or "_ms_" in column:
                row[column] = None

    run = build_run(20, edit=edit, variants=("b-dinov2",), run_mode="smoke", is_smoke=True)
    run = type(run)(run.run_config, run.timestamp, run.per_query, run.rankings, [])  # no live call at all
    out = analyze(run, tmp_path)
    a = out.summary["systems"]["A"]
    assert a["latency_ms"]["n_latency_eligible"] == 0
    assert a["latency_ms"]["median"] == {"value": None, "ci_lo": None, "ci_high": None}
    assert a["latency_ms"]["p95"]["value"] is None and a["latency_ms"]["p95"]["approximate"] is True
    assert a["latency_ms"]["ecdf_ms"] == []
    assert a["connection_reuse"]["share_fresh"] is None
    assert a["latency_exclusions"]["cache_hit"] == 20
    assert out.summary["systems"]["b-dinov2"]["cost_per_1000_usd"]["gpu_range"]["lower_bound"]["value"] is not None
    for document in (out.summary, out.analysis):
        json.dumps(document, allow_nan=False)  # raises on NaN
    for rows in (out.comparison, out.latency_comparison, out.metrics):
        assert all(not (isinstance(v, float) and math.isnan(v)) for r in rows for v in r.values())
    assert out.latency_comparison and all(r["median_a"] is None for r in out.latency_comparison if r["metric"] == "total_ms")


def test_open_weight_variant_gpu_cost_range(tmp_path: Path) -> None:
    out = analyze(build_run(N, variants=("b-dinov2",)), tmp_path)
    block = out.summary["systems"]["b-dinov2"]["cost_per_1000_usd"]
    assert block["total"] is None and block["breakdown"] is None and block["ci_lo"] is None
    assert block["n_completed"] == N
    # 0.02 GPU seconds x 3.6 USD per hour = 2e-5 USD per query = 0.02 USD per 1,000 queries
    assert block["gpu_range"]["lower_bound"]["value"] == pytest.approx(0.02)
    assert block["gpu_range"]["dedicated"] == {"1000": pytest.approx(3.6 / (1000 / 24) * 1000), "10000": pytest.approx(3.6 / (10000 / 24) * 1000)}
    assert out.summary["systems"]["b-dinov2"]["connection_reuse"] == {"share_fresh": None, "stale_reconnects": 0}
    assert not any(c["system_a"] == "b-dinov2" for c in out.summary["cost_contrasts"])


# --- product types, examples -----------------------------------------------------------------------------------------


def test_product_type_breakdown_takes_the_top_types_by_count_then_name(tmp_path: Path) -> None:
    types: dict[int, str | None] = {}
    for i in range(N):
        types[i] = "chair" if i < 10 else "table" if i < 20 else "lamp" if i < 25 else "desk" if i < 30 else None
    out = analyze(build_run(N), tmp_path, types=types)
    breakdown = out.summary["by_product_type"]
    assert [(b["product_type"], b["n"]) for b in breakdown] == [("chair", 10), ("table", 10), ("desk", 5), ("lamp", 5)]
    assert set(breakdown[0]["hit@1"]) == {"A", "B", "C"}
    assert breakdown[0]["hit@1"]["A"]["mean"] is not None  # a mean with a CI, no p-value anywhere


def test_examples_follow_the_bucket_rule(tmp_path: Path) -> None:
    out = analyze(build_run(N), tmp_path)
    summary = out.summary
    assert summary["example_bucket_sizes"] == {"b_over_a": 20, "a_over_b": 10, "c_over_a": 13, "a_over_c": 7}
    examples = summary["examples"]
    assert len(examples) == 8
    assert len({e["query_id"] for e in examples}) == 8
    assert [e["bucket"] for e in examples] == ["b_over_a"] * 3 + ["a_over_b"] + ["c_over_a"] * 3 + ["a_over_c"]
    by_query = {r["query_id"]: r for r in out.metrics if r["variant"] == "A"}
    for example in examples:
        top3 = example["top3"]
        assert len(top3["A"]) == 3 and len(top3["B"]) == 3
        assert example["correct_product_id"] == f"P{int(example['query_id'][4:], 16):03d}@amazon.com"
        assert example["group_size"] == 1
        assert example["correct_image_path"].endswith("catalog_small/img" + str(int(example["query_id"][4:], 16)) + "a.jpg")
        assert example["query_image_path"].endswith(example["query_id"] + ".jpg")
        if example["bucket"].endswith("_over_a"):  # B (or C) right and A wrong
            assert by_query[example["query_id"]]["hit@1"] == 0
        else:  # A right and the other system wrong
            assert by_query[example["query_id"]]["hit@1"] == 1


def test_examples_are_deterministic_and_skip_transport_failures_but_keep_refusals(tmp_path: Path) -> None:
    def edit(i: int, row: dict[str, Any]) -> None:
        if i == 1:  # B right (i % 4 != 0), A wrong (odd): would be a b_over_a candidate; an A transport failure
            row.update(a_error="http_503", a_vlm_attempts=4, a_embed_attempts=0, r_attempts=0, a_ms_total=None, r_ms_total=None)
        if i == 3:  # a refusal stays eligible and is shown with an empty A list
            row.update(a_refused=True, a_embed_attempts=0, r_attempts=0, a_ms_total=None, r_ms_total=None)

    run = build_run(N, edit=edit)
    first = analyze(run, tmp_path, allow_high_failure_rate=True)
    again = analyze(run, tmp_path, allow_high_failure_rate=True)
    assert first.summary["examples"] == again.summary["examples"]
    sizes = first.summary["example_bucket_sizes"]
    assert sizes == {"b_over_a": 19, "a_over_b": 10, "c_over_a": 12, "a_over_c": 7}  # query 1 is in no bucket
    assert qid(1) not in {e["query_id"] for e in first.summary["examples"]}
    # with room for every member, the refused query 3 (B right, A wrong) is shown with an empty A list
    settings, prices, _ = settings_and_prices(tmp_path)
    big = dataclasses.replace(settings, examples=ReportExamples(100, 100, 100, 100))
    out = analyze_run(run, prepared(N), {}, prices, big, Flags(True, False), variability=None)
    (refused,) = [e for e in out.summary["examples"] if e["query_id"] == qid(3)]
    assert refused["a_refused"] is True and refused["top3"]["A"] == [] and len(refused["top3"]["B"]) == 3
    ids = [e["query_id"] for e in out.summary["examples"]]
    assert len(ids) == len(set(ids))  # a query is shown once, in the first bucket that wants it


def test_example_quotas_come_from_config_and_buckets_may_run_dry(tmp_path: Path) -> None:
    hits = {"A": lambda i: True, "B": lambda i: True, "C": lambda i: i < 2}  # C is never right where A is wrong
    out = analyze(build_run(N, hits=hits), tmp_path)
    assert out.summary["example_bucket_sizes"] == {"b_over_a": 0, "a_over_b": 0, "c_over_a": 0, "a_over_c": N - 2}
    assert [e["bucket"] for e in out.summary["examples"]] == ["a_over_c"]


# --- shape of the outputs --------------------------------------------------------------------------------------------


def test_analysis_twice_gives_identical_documents(tmp_path: Path) -> None:
    run = build_run(N, variants=("a-large", "a+r-fast"))
    first, second = analyze(run, tmp_path), analyze(run, tmp_path)
    assert json.dumps(first.summary, sort_keys=True) == json.dumps(second.summary, sort_keys=True)
    assert json.dumps(first.analysis, sort_keys=True) == json.dumps(second.analysis, sort_keys=True)
    assert (first.metrics, first.comparison, first.latency_comparison) == (second.metrics, second.comparison, second.latency_comparison)


def test_documents_are_strict_json_and_have_the_designed_keys(tmp_path: Path) -> None:
    out = analyze(build_run(N, variants=("a-large", "a+r-fast")), tmp_path)
    json.dumps(out.summary, allow_nan=False)
    json.dumps(out.analysis, allow_nan=False)
    assert set(out.summary) == {
        "run_id", "replay_of", "query_set", "gallery", "n_queries", "systems", "actual_spend_usd", "manifest", "contrasts",
        "cost_contrasts", "indexing_cost", "example_bucket_sizes", "examples", "power", "by_product_type", "sensitivity",
        "variability", "settings", "flags",
    }  # fmt: skip
    assert set(out.summary) == SUMMARY_KEYS
    assert set(out.analysis) == {
        "run_id", "confirmatory", "flags", "stats_settings", "families", "common_subsets", "degenerate_rows",
        "cost_tables", "observed_discordance", "caption_variability",
    }  # fmt: skip
    assert out.summary["variability"] is None and out.analysis["caption_variability"] is None
    assert set(out.summary["systems"]) == {"A", "A+R", "B", "C", "a-large", "a+r-fast"}
    a = out.summary["systems"]["A"]
    assert set(a) == {
        "hit@1", "hit@5", "hit@10", "mrr@100", "hit@100", "latency_ms", "connection_reuse", "cost_per_1000_usd", "failures", "refusals",
        "retries", "latency_exclusions", "refused_query_ids", "failed_query_ids", "token_means",
    }  # fmt: skip
    assert set(a["latency_ms"]) == {"n_latency_eligible", "median", "p95", "ecdf_ms", "stages"}
    assert set(a["latency_ms"]["stages"]) == {"caption", "embed", "search"}
    assert set(out.summary["systems"]["A+R"]["latency_ms"]["stages"]) == {"caption", "embed", "search", "rerank"}
    assert set(out.summary["systems"]["B"]["latency_ms"]["stages"]) == {"embed", "search"}
    for metric in ("hit@1", "hit@5", "hit@10", "mrr@100", "hit@100"):  # accuracy blocks say "mean", latency blocks "value"
        assert set(a[metric]) == {"mean", "ci_lo", "ci_high"}
    assert set(a["latency_ms"]["median"]) == {"value", "ci_lo", "ci_high"}
    assert set(a["latency_ms"]["p95"]) == {"value", "ci_lo", "ci_high", "approximate"}
    assert a["latency_ms"]["ecdf_ms"] == sorted(a["latency_ms"]["ecdf_ms"])


def test_a_run_without_queries_or_with_unknown_prices_is_refused(tmp_path: Path) -> None:
    empty = build_run(N)
    empty = type(empty)(empty.run_config, empty.timestamp, [], empty.rankings, empty.calls)
    with pytest.raises(AnalysisError, match="no measured queries"):
        analyze(empty, tmp_path)
    settings, prices, _ = settings_and_prices(tmp_path)
    run = build_run(N, billing_unit="search_units")
    with pytest.raises(ConfigError, match="factor of 1,000"):
        analyze_run(
            run, prepared(N), {}, prices, settings, Flags(False, False), variability=None
        )


# --- review fixes: settings record, degenerate kinds, mutants ----------------------------------------------------------


def test_stats_settings_record_every_analyze_setting(tmp_path: Path) -> None:
    out = analyze(build_run(N), tmp_path)
    recorded = out.analysis["stats_settings"]
    settings, _, config = settings_and_prices(tmp_path)
    assert set(recorded) == {"stats", "report", "run"}
    assert recorded["stats"]["bootstrap_B"] == config.stats.bootstrap_B
    assert recorded["stats"]["power"]["discordance_rates"] == config.stats.power.discordance_rates
    assert recorded["stats"]["families"]["primary"]["metrics"] == ("hit@1",)
    assert recorded["report"] == {"examples": {"b_over_a": 3, "a_over_b": 1, "c_over_a": 3, "a_over_c": 1}, "top_product_types": 10}
    assert recorded["run"] == {"max_failure_rate": 0.02}
    changed = dataclasses.replace(settings, max_failure_rate=0.5, top_product_types=3)
    other = analyze_run(build_run(N), prepared(N), {}, settings_and_prices(tmp_path)[1], changed, Flags(False, False), variability=None)
    assert other.analysis["stats_settings"]["run"] == {"max_failure_rate": 0.5}
    assert other.analysis["stats_settings"]["report"]["top_product_types"] == 3


def test_degenerate_rows_list_empty_sets_and_all_zero_deltas_with_their_reason(tmp_path: Path) -> None:
    hits = {"A": lambda i: i % 2 == 0, "C": lambda i: i % 2 == 0}  # C equals A on every query: all-zero deltas
    run = build_run(N, hits=hits, edit=lambda i, row: row.update(a_vlm_attempts=2))  # A has no latency-eligible query
    out = analyze(run, tmp_path, allow_degenerate=True)
    rows = {(r["system_a"], r["system_b"], r["metric"]): r for r in out.analysis["degenerate_rows"]}
    assert rows[("B", "A", "total_ms")]["reason"] == "empty_paired_set" and rows[("B", "A", "total_ms")]["n_common"] == 0
    assert rows[("C", "A", "hit@1")]["reason"] == "all_zero_delta" and rows[("C", "A", "hit@1")]["n_common"] == N
    assert ("B", "A", "hit@1") not in rows


def test_confirmatory_needs_the_small_catalog_resolution(tmp_path: Path) -> None:
    out = analyze(build_run(20, catalog_resolution="original"), tmp_path)
    assert out.analysis["confirmatory"] is False and out.analysis["families"] == {}


def test_only_calls_of_the_runs_phase_count_for_retries_and_connections(tmp_path: Path) -> None:
    run = build_run(N)
    warm = [
        call(qid(0), "A", "vlm", {"prompt_tokens": 1}, phase="warmup", attempts=3, connection_reused=False, stale_reconnects=2),
        call(qid(0), "B+C", "embed_image", {"image_tokens": 1}, phase="replay_fill", attempts=2, connection_reused=False),
    ]
    run = dataclasses.replace(run, calls=[*run.calls, *warm])
    out = analyze(run, tmp_path)
    for system in ("A", "A+R", "B", "C"):
        block = out.summary["systems"][system]
        assert block["retries"] == 0 and block["connection_reuse"] == {"share_fresh": 0.0, "stale_reconnects": 0}, system


def test_call_statistics_follow_each_systems_own_calls(tmp_path: Path) -> None:
    run = build_run(12, variants=("a-large", "a+r-fast"))
    extra = [
        call(qid(0), "A", "vlm", {"prompt_tokens": 1}, attempts=3),  # A's chain: A, A+R and a+r-fast see it
        call(qid(0), "A+R", "rerank", {"input_tokens": 1}, attempts=2, connection_reused=False),
        call(qid(0), "a+r-fast", "rerank", {"input_tokens": 1}, attempts=4, stale_reconnects=1),
        call(qid(0), "a-large", "vlm", {"prompt_tokens": 1}, attempts=5),
        call(qid(0), "B+C", "embed_image", {"image_tokens": 1}, attempts=6),
    ]
    out = analyze(dataclasses.replace(run, calls=[*run.calls, *extra]), tmp_path)
    s = out.summary["systems"]
    assert [s[k]["retries"] for k in ("A", "A+R", "a+r-fast", "a-large", "B", "C")] == [2, 3, 5, 4, 5, 5]
    assert s["A+R"]["connection_reuse"]["share_fresh"] == pytest.approx(1 / 38)  # 12 queries x (2 A calls + 1 rerank) + 2 extra calls, one fresh
    assert s["a+r-fast"]["connection_reuse"]["stale_reconnects"] == 1
    assert s["A"]["connection_reuse"]["stale_reconnects"] == 0  # the Fast call is not A's


def test_example_selection_pins_the_example_order_label(tmp_path: Path) -> None:
    run = build_run(N)
    out = analyze(run, tmp_path)
    members = sorted(qid(i) for i in range(N) if i % 4 != 0 and i % 2 == 1)  # B right, A wrong
    order = derive_rng(20261212, "example_order", "b_over_a").permutation(len(members))
    expected = [members[int(i)] for i in order][:3]
    assert [e["query_id"] for e in out.summary["examples"] if e["bucket"] == "b_over_a"] == expected


def test_inconsistent_inputs_are_analysis_errors_not_tracebacks(tmp_path: Path) -> None:
    run = build_run(N)
    run.per_query[0]["a_vlm_input_tokens"] = None
    with pytest.raises(AnalysisError, match="a_vlm_input_tokens is empty"):
        analyze(run, tmp_path)
    bad_call = build_run(N)
    bad_call = dataclasses.replace(bad_call, calls=[call(qid(0), "A", "vlm", {"prompt_tokens": 1}, model_id="stranger")])
    with pytest.raises(AnalysisError, match="not a model of the run"):
        analyze(bad_call, tmp_path)
    no_paths = prepared(N)
    no_paths = dataclasses.replace(no_paths, query_paths={})
    settings, prices, _ = settings_and_prices(tmp_path)
    with pytest.raises(AnalysisError, match="not in the prepared data"):
        analyze_run(build_run(N), no_paths, {}, prices, settings, Flags(False, False), variability=None)


# --- settings, pre-registration change and token means (DESIGN.md §10.4) ---------------------------------------------------


def test_settings_record_what_the_report_may_not_hard_code(tmp_path: Path) -> None:
    out = analyze(build_run(N), tmp_path)
    _, _, config = settings_and_prices(tmp_path)
    settings = out.summary["settings"]
    assert settings["alpha"] == config.stats.alpha and settings["families_at_run"] is None
    assert math.isclose(settings["combined_alpha_bound"], 2 * config.stats.alpha, abs_tol=1e-12)
    assert settings["families"]["primary"] == {"correction": "holm", "metrics": ["hit@1"], "contrasts": [["B", "A"], ["C", "A"]]}
    assert settings["exploratory_contrasts"][0] == ["C", "B"]
    assert math.isclose(settings["mde_warn_pp"], 8.0, abs_tol=1e-9)
    assert settings["report"] == {"examples": {"b_over_a": 3, "a_over_b": 1, "c_over_a": 3, "a_over_c": 1}, "top_product_types": 10}
    assert out.summary["flags"]["preregistration_changed"] is False


def test_the_ci_level_and_the_power_target_of_the_config_reach_the_settings(tmp_path: Path) -> None:
    """A config at 0.90 and 0.85 (not the 0.95 and 0.80 of ``config.yaml``): the values are read, not hard-coded."""
    settings, prices, _ = settings_and_prices(tmp_path)
    stats = dataclasses.replace(settings.stats, ci_level=0.90, power=dataclasses.replace(settings.stats.power, power=0.85))
    run = build_run(N)
    out = analyze_run(run, prepared(N, None), {}, prices, dataclasses.replace(settings, stats=stats), Flags(False, False), variability=None)
    assert math.isclose(out.summary["settings"]["ci_level"], 0.90, abs_tol=1e-12)
    assert math.isclose(out.summary["settings"]["power_target"], 0.85, abs_tol=1e-12)


def test_changed_families_set_the_flag_and_keep_the_families_of_the_run(tmp_path: Path) -> None:
    old = config_families()
    old["primary"]["metrics"] = ["hit@5"]
    old["secondary"]["metrics"] = ["hit@1", "mrr@100", "total_ms"]
    out = analyze(build_run(N, families=old), tmp_path)
    assert out.summary["flags"]["preregistration_changed"] is True
    assert out.summary["settings"]["families_at_run"] == old
    assert out.summary["settings"]["families"]["primary"]["metrics"] == ["hit@1"]  # the current ones drive this analysis


def test_token_means_are_the_mean_per_completed_query_of_the_chains_columns(tmp_path: Path) -> None:
    out = analyze(build_run(N, edit=lambda i, row: row.update(a_vlm_input_tokens=1000.0 + (i % 2) * 100)), tmp_path)
    systems = out.summary["systems"]
    assert math.isclose(systems["A"]["token_means"]["a_vlm_input_tokens"], 1050.0, abs_tol=1e-6)
    assert set(systems["A"]["token_means"]) == {"a_vlm_input_tokens", "a_vlm_output_tokens", "a_embed_tokens"}
    assert set(systems["A+R"]["token_means"]) == {"a_vlm_input_tokens", "a_vlm_output_tokens", "a_embed_tokens", "r_billed"}
    assert math.isclose(systems["A+R"]["token_means"]["r_billed"], 80.0, abs_tol=1e-6)
    assert systems["B"]["token_means"] == {"q_embed_tokens": 1000.0} == systems["C"]["token_means"]


def test_token_means_leave_out_failed_and_refused_queries_and_are_null_without_any(tmp_path: Path) -> None:
    def edit(i: int, row: dict[str, Any]) -> None:
        if i == 0:  # refused: a_vlm_input_tokens would drag the mean down if it counted
            row.update(a_refused=True, a_vlm_input_tokens=0.0)

    out = analyze(build_run(N, edit=edit), tmp_path, allow_high_failure_rate=True)
    assert math.isclose(out.summary["systems"]["A"]["token_means"]["a_vlm_input_tokens"], 1000.0, abs_tol=1e-6)
    none_done = analyze(build_run(20, edit=lambda i, row: row.update(a_refused=True)), tmp_path, allow_high_failure_rate=True, allow_degenerate=True)
    assert none_done.summary["systems"]["A"]["token_means"] == dict.fromkeys(("a_vlm_input_tokens", "a_vlm_output_tokens", "a_embed_tokens"))


def test_open_weight_variants_have_no_token_columns(tmp_path: Path) -> None:
    out = analyze(build_run(20, variants=("b-dinov2",)), tmp_path)
    assert out.summary["systems"]["b-dinov2"]["token_means"] == {}


def test_a_replays_actual_spend_prices_only_its_own_calls(tmp_path: Path) -> None:
    run = build_run(N, run_mode="replay")
    own = call(qid(0), "A+R", "rerank", {"input_tokens": 100}, phase="replay_fill")
    replayed = dataclasses.replace(run, calls=[*run.calls, own])
    spend = analyze(replayed, tmp_path).summary["actual_spend_usd"]
    assert spend["by_phase"] == {"replay_fill": pytest.approx(0.0001)}  # the copied calls are the source run's spend
    assert math.isclose(spend["total"], 0.0001, abs_tol=1e-9)
    whole = analyze(build_run(N, run_mode="measured"), tmp_path).summary["actual_spend_usd"]
    assert whole["total"] > spend["total"] and "measured" in whole["by_phase"]


def test_a_replay_without_calls_of_its_own_has_a_float_zero_actual_spend(tmp_path: Path) -> None:
    spend = analyze(build_run(N, run_mode="replay"), tmp_path).summary["actual_spend_usd"]
    assert spend["by_phase"] == {} and isinstance(spend["total"], float)
    assert '"total": 0.0' in json.dumps(spend)


def _variant_run(variants: tuple[str, ...]) -> Any:
    run = build_run(N, variants=variants)
    snapshot = run.run_config["config"]
    snapshot["models"]["vlm"]["extra_params"] = {"thinking": {"type": "between_tools"}}
    snapshot["variants"]["a-large"]["vlm"] = {
        "provider": "anthropic", "model_id": "vlm-large-stub", "temperature": None, "max_tokens": 2000,
        "extra_params": {"output_config": {"effort": "low"}}, "api_key": "${VLM_API_KEY}", "base_url": "https://x",
    }  # fmt: skip
    snapshot["models"]["rerank"]["provider"] = "cohere"
    return run


def test_manifest_models_name_the_api_variants_and_the_vlm_extra_params(tmp_path: Path) -> None:
    models = analyze(_variant_run(("a-large", "a+r-fast", "b-dinov2")), tmp_path).summary["manifest"]["models"]
    assert models["vlm"]["extra_params"] == {"thinking": {"type": "between_tools"}}
    assert models["a-large"] == {
        "provider": "anthropic", "model_id": "vlm-large-stub", "temperature": None, "max_tokens": 2000,
        "extra_params": {"output_config": {"effort": "low"}},
    }  # fmt: skip
    assert models["a+r-fast"] == {"provider": "cohere", "model_id": "rerank-v5.0-fast"}
    assert "b-dinov2" not in models  # open-weight variants are in resolved_models
    assert "VLM_API_KEY" not in json.dumps(models)


def test_the_manifest_has_the_gpu_price_only_on_a_run_with_an_open_weight_variant(tmp_path: Path) -> None:
    with_variant = analyze(_variant_run(("b-dinov2",)), tmp_path).summary["manifest"]["prices"]
    assert with_variant["gpu"] == {"type": "l4", "price_per_hour": 3.6}
    assert "gpu" not in analyze(_variant_run(("a-large",)), tmp_path).summary["manifest"]["prices"]
    assert "gpu" not in analyze(_variant_run(()), tmp_path).summary["manifest"]["prices"]


def test_manifest_models_have_only_the_variants_of_the_run_and_old_configs_work(tmp_path: Path) -> None:
    assert set(analyze(_variant_run(()), tmp_path).summary["manifest"]["models"]) == {"embed", "rerank", "vlm"}
    old = build_run(N)  # a snapshot without extra_params
    del old.run_config["config"]["models"]["vlm"]["temperature"]
    models = analyze(old, tmp_path).summary["manifest"]["models"]
    assert "extra_params" not in models["vlm"] and "temperature" not in models["vlm"]
