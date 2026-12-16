"""Resume, smoke runs and materialisation of both (DESIGN.md §5.3, §5.6, §5.7, §9.3, §9.4 `run`, §9.6, §10.4)."""

from __future__ import annotations

import json
import logging
import math
import sqlite3
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from benchmark.common.cache import CacheMode
from benchmark.config import ConfigError
from benchmark.datasets.prepared import PreparedDataError
from benchmark.runner import ProgressLogError, materialize, plan_resume, plan_run
from tests.unit.index_world import product_id
from tests.unit.runner_world import (
    Killed,
    RunWorld,
    Stubs,
    artifact_names,
    build_run_world,
    doc_text,
    read_csv_rows,
    read_jsonl,
    run_config_of,
)

ZERO_ABS_TOL = 1e-6


def untimed(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """The rows without their timing columns and their session: what two runs of one config must share."""
    return [{k: v for k, v in row.items() if "_ms_" not in k and k != "session"} for row in rows]


def per_query(run_dir: Path) -> list[dict[str, str]]:
    return read_csv_rows(next(run_dir.glob("per_query_*.csv")))


def calls_of(run_dir: Path) -> list[dict[str, Any]]:
    return read_jsonl(next(run_dir.glob("calls_*.jsonl")))


def progress_of(run_dir: Path) -> list[dict[str, Any]]:
    return read_jsonl(run_dir / "progress.jsonl")


# --- resume --------------------------------------------------------------------------------------


@pytest.fixture
def interrupted(tmp_path: Path) -> RunWorld:
    """A run of 20 queries (3 warm-up) killed in the middle of its eighth: 7 measured queries are logged."""
    world = build_run_world(tmp_path / "part", n_measured=20, n_warmup=3)
    world.stubs.act_on(world.run_order[7], "kill")
    with pytest.raises(Killed):
        world.run()
    world.stubs.plan.clear()
    return world


def test_a_run_resumed_after_7_of_20_queries_equals_an_uninterrupted_one(tmp_path: Path, interrupted: RunWorld) -> None:
    whole = build_run_world(tmp_path / "whole", n_measured=20, n_warmup=3)
    whole.run(variants=())
    run_dir = interrupted.only_run()
    assert artifact_names(run_dir) == {"run_config", "progress.jsonl"}  # no CSV before materialisation
    assert len([line for line in progress_of(run_dir) if line["phase"] == "measured"]) == 7

    result = interrupted.resume(run_dir.name)

    assert result.run_dir == run_dir and result.n_queries == 20 and result.exit_code == 0
    resumed, reference = per_query(run_dir), per_query(whole.only_run())
    assert untimed(resumed) == untimed(reference)  # also pipeline_order, search_order and rerank_order
    assert [row["session"] for row in resumed] == ["0"] * 7 + ["1"] * 13
    assert [row["query_id"] for row in resumed] == interrupted.run_order
    assert read_csv_rows(next(run_dir.glob("result_*.csv"))) == read_csv_rows(next(whole.only_run().glob("result_*.csv")))
    config = run_config_of(run_dir)
    assert config["materialized"] is True and config["diagnostics"]["n_queries"] == 20
    assert [s["session"] for s in config["diagnostics"]["sessions"]] == [0, 1]
    assert config["diagnostics"]["warmup_calls"] == 2 * 3 * 4


def test_a_resume_warms_up_again_and_logs_its_own_sessions_calls(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_measured=8, n_warmup=20)
    world.stubs.act_on(world.run_order[5], "kill")
    with pytest.raises(Killed):
        world.run()
    run_dir = world.only_run()
    materialize(run_dir)  # a killed run is materialised first, as `--materialize` does
    assert run_config_of(run_dir)["materialized"] is True
    world.stubs.plan.clear()
    seen: list[bool] = []
    original = world.stubs.captioner.caption

    def spy(image_bytes: bytes) -> Any:
        seen.append(run_config_of(run_dir)["materialized"])
        return original(image_bytes)

    world.stubs.captioner.caption = spy  # type: ignore[method-assign]
    world.resume(run_dir.name)
    assert seen and not any(seen)  # the continuing run is not materialised until it ends
    assert run_config_of(run_dir)["materialized"] is True
    warmup = [call for call in calls_of(run_dir) if call["phase"] == "warmup"]
    assert len(warmup) == 2 * 20 * 4
    assert {call["session"] for call in warmup} == {0, 1}
    assert {call["query_id"] for call in warmup if call["session"] == 1} == set(world.warmup)
    assert [call["session"] for call in calls_of(run_dir) if call["phase"] == "measured"][:20] == [0] * 20


def test_a_second_resume_opens_the_next_session(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_measured=8, n_warmup=1)
    for kill_at in (2, 5):
        world.stubs.act_on(world.run_order[kill_at], "kill")
        with pytest.raises(Killed):
            world.run() if kill_at == 2 else world.resume(world.only_run().name)
        world.stubs.plan.clear()
    world.resume(world.only_run().name)
    sessions = [row["session"] for row in per_query(world.only_run())]
    assert sessions == ["0"] * 2 + ["1"] * 3 + ["2"] * 3


def test_a_resume_with_a_different_config_aborts_before_any_call(interrupted: RunWorld) -> None:
    run_dir = interrupted.only_run()
    before, calls = (run_dir / "progress.jsonl").read_bytes(), interrupted.stubs.captioner.calls
    other = replace(interrupted.config, run=replace(interrupted.config.run, max_failure_rate=0.5))
    with pytest.raises(ConfigError, match="differs.*run"):
        interrupted.resume(run_dir.name, config=other)
    assert (run_dir / "progress.jsonl").read_bytes() == before and interrupted.stubs.captioner.calls == calls
    assert run_config_of(run_dir)["materialized"] is False


@pytest.mark.parametrize(
    ("key", "message"),
    [("query_set_sha256", "queries_mvr.csv differs"), ("prompt", "prompt file"), ("indexes", "indexes differ")],
)
def test_a_resume_aborts_when_a_hash_of_the_run_differs(interrupted: RunWorld, key: str, message: str) -> None:
    run_dir = interrupted.only_run()
    (path,) = run_dir.glob("run_config_*.json")
    stored = json.loads(path.read_text())
    stored[key] = {**stored[key], "sha256": "0" * 64} if key == "prompt" else ("0" * 64 if key == "query_set_sha256" else [])
    path.write_text(json.dumps(stored))
    with pytest.raises(ConfigError, match=message):
        interrupted.resume(run_dir.name)


def test_only_measured_and_smoke_runs_can_be_resumed_and_the_run_must_exist(interrupted: RunWorld) -> None:
    run_dir = interrupted.only_run()
    (path,) = run_dir.glob("run_config_*.json")
    stored = json.loads(path.read_text())
    path.write_text(json.dumps({**stored, "run_mode": "variability"}))
    with pytest.raises(ConfigError, match="variability run"):
        plan_resume(interrupted.config, run_dir.name)
    with pytest.raises(ConfigError, match="no run"):
        plan_resume(interrupted.config, "20000101T000000Z")


def test_a_truncated_final_progress_line_is_dropped_and_its_query_runs_again(
    interrupted: RunWorld, caplog: pytest.LogCaptureFixture
) -> None:
    run_dir = interrupted.only_run()
    with (run_dir / "progress.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"query_id": "mvr-0000000000000005", "phase": "meas')
    with caplog.at_level(logging.WARNING, logger="benchmark.runner"):
        interrupted.resume(run_dir.name)
    assert any("final line" in record.getMessage() for record in caplog.records)
    assert [row["query_id"] for row in per_query(run_dir)] == interrupted.run_order  # every line parsed, none twice
    assert len(progress_of(run_dir)) == len(set(map(json.dumps, progress_of(run_dir))))


def test_a_complete_last_line_without_its_newline_does_not_swallow_the_next_line(interrupted: RunWorld) -> None:
    run_dir = interrupted.only_run()
    path = run_dir / "progress.jsonl"
    path.write_bytes(path.read_bytes().rstrip(b"\n"))
    interrupted.resume(run_dir.name)
    assert [row["query_id"] for row in per_query(run_dir)] == interrupted.run_order


def test_a_corrupt_earlier_progress_line_aborts_a_resume_and_leaves_the_log_alone(interrupted: RunWorld) -> None:
    run_dir = interrupted.only_run()
    lines = (run_dir / "progress.jsonl").read_text().splitlines()
    lines[4] = lines[4][: len(lines[4]) // 2]
    (run_dir / "progress.jsonl").write_text("\n".join(lines) + "\n")
    before, calls = (run_dir / "progress.jsonl").read_bytes(), interrupted.stubs.captioner.calls
    with pytest.raises(ProgressLogError, match="line 5"):
        interrupted.resume(run_dir.name)
    assert (run_dir / "progress.jsonl").read_bytes() == before and interrupted.stubs.captioner.calls == calls


def test_resuming_a_complete_run_makes_no_call_and_materialises_again(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_measured=3, n_warmup=2)
    world.run()
    run_dir = world.only_run()
    calls = world.stubs.captioner.calls
    result = world.resume(run_dir.name)
    assert world.stubs.captioner.calls == calls and result.n_queries == 3
    assert run_config_of(run_dir)["materialized"] is True and len(progress_of(run_dir)) == 2 + 3


def test_the_plan_of_a_resume_counts_what_is_left_and_writes_nothing(interrupted: RunWorld) -> None:
    run_dir = interrupted.only_run()
    before = {path.name: path.read_bytes() for path in run_dir.iterdir()}
    plan = plan_resume(interrupted.config, run_dir.name)
    assert len(plan.queries) == 13 and len(plan.warmup) == 3 and plan.resume is not None and plan.resume.session == 1
    assert [row.query_id for row, _ in plan.queries] == interrupted.run_order[7:]
    assert {path.name: path.read_bytes() for path in run_dir.iterdir()} == before


def test_a_resumed_smoke_run_has_no_warmup_and_keeps_its_cache_mode(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=4)
    world.stubs.act_on(sorted(world.smoke)[2], "kill")
    with pytest.raises(Killed):
        world.run(smoke=True)
    world.stubs.plan.clear()
    result = world.resume(world.only_run().name)
    assert world.stubs.modes == [CacheMode.READ_WRITE, CacheMode.READ_WRITE]
    assert result.n_queries == 4 and all(call["phase"] == "smoke" for call in calls_of(result.run_dir))
    assert run_config_of(result.run_dir)["estimate_eligible"] is True


# --- smoke runs ----------------------------------------------------------------------------------


def test_a_smoke_run_uses_the_smoke_queries_without_warmup_and_reads_and_writes_the_cache(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=3)
    result = world.run(smoke=True)
    config = run_config_of(result.run_dir)
    assert (config["run_mode"], config["is_smoke"], config["query_set"], config["gallery"]) == ("smoke", True, "mvr", "full")
    assert world.stubs.modes == [CacheMode.READ_WRITE] and config["cache"]["mode"] == "read_write"
    assert config["estimate_eligible"] is True and config["materialized"] is True
    assert sorted(row["query_id"] for row in per_query(result.run_dir)) == sorted(world.smoke)
    assert {line["phase"] for line in progress_of(result.run_dir)} == {"smoke"}
    assert {call["phase"] for call in calls_of(result.run_dir)} == {"smoke"}
    assert config["diagnostics"]["warmup_calls"] == 0 and result.exit_code == 0


def test_a_smoke_run_is_always_over_the_mvr_queries(tmp_path: Path) -> None:
    world = build_run_world(tmp_path)
    with pytest.raises(ConfigError, match="smoke"):
        plan_run(world.config, smoke=True, query_set="spin", gallery="full")
    assert not world.runs


@pytest.mark.parametrize("gallery", ["small-mvr", "small-spin", "small"])
def test_a_customer_run_refuses_every_gallery_but_full(tmp_path: Path, gallery: str) -> None:
    world = build_run_world(tmp_path, with_customer=True)
    with pytest.raises(ConfigError, match="customer.*full"):
        plan_run(world.config, smoke=False, query_set="customer", gallery=gallery)
    assert not world.runs


def test_a_customer_run_is_never_a_smoke_run(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, with_customer=True)
    with pytest.raises(ConfigError, match="smoke"):
        plan_run(world.config, smoke=True, query_set="customer", gallery="full")


def test_the_failure_limit_does_not_apply_to_a_smoke_run_but_a_failure_makes_it_ineligible(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2)
    world.stubs.act_on(min(world.smoke), "fail500")
    result = world.run(smoke=True)
    assert result.exit_code == 0 and result.exceeded == () and result.n_queries == 2
    assert run_config_of(result.run_dir)["estimate_eligible"] is False


def test_a_failure_of_any_call_makes_a_smoke_run_ineligible(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2)
    world.stubs.act_on(sorted(world.smoke)[1], "fail_image")
    assert run_config_of(world.run(smoke=True).run_dir)["estimate_eligible"] is False


def test_a_smoke_run_with_every_query_refused_is_ineligible_and_one_refusal_is_not(tmp_path: Path) -> None:
    world = build_run_world(tmp_path / "all", n_smoke=3)
    for query_id in world.smoke:
        world.stubs.act_on(query_id, "refuse")
    result = world.run(smoke=True)
    assert result.exit_code == 0 and run_config_of(result.run_dir)["estimate_eligible"] is False

    some = build_run_world(tmp_path / "some", n_smoke=3)
    some.stubs.act_on(some.smoke[0], "refuse")
    assert run_config_of(some.run(smoke=True).run_dir)["estimate_eligible"] is True


def test_a_smoke_run_stopped_by_empty_output_materialises_what_it_has_and_exits_non_zero(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    world = build_run_world(tmp_path, n_smoke=4)
    plan = plan_run(world.config, smoke=True, query_set="mvr", gallery="full")
    order = [row.query_id for row, _ in plan.queries]
    world.stubs.act_on(order[1], "empty_output")
    with caplog.at_level(logging.ERROR, logger="benchmark.runner"):
        result = world.run(smoke=True)
    assert result.stopped_by == "empty_output" and result.exit_code == 1 and result.n_queries == 2
    assert [line["query_id"] for line in progress_of(result.run_dir)] == order[:2]
    assert {"per_query", "result", "calls", "query_vectors"} <= artifact_names(result.run_dir)
    assert run_config_of(result.run_dir)["estimate_eligible"] is False
    assert any("empty_output" in record.getMessage() and "VLM settings" in record.getMessage() for record in caplog.records)


def test_a_smoke_run_ignores_a_proxy_cache_hit(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2)
    world.stubs.act_on(world.smoke[0], "hit")
    assert world.run(smoke=True).exit_code == 0


def test_a_smoke_run_repeated_is_served_from_the_cache_and_keeps_its_usage(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2)
    first = world.run(smoke=True)
    calls = world.stubs.captioner.calls
    world.clock.advance(60)
    second = world.run(smoke=True)
    assert world.stubs.captioner.calls == calls  # nothing was sent
    rows = per_query(second.run_dir)
    for row, before in zip(rows, per_query(first.run_dir), strict=True):
        assert row["a_vlm_input_tokens"] == before["a_vlm_input_tokens"] != ""  # token cells stay filled on a hit
        assert row["r_billed"] == before["r_billed"] != ""
        assert row["a_ms_caption"] == row["r_ms_rerank"] == row["q_ms_embed"] == "" and row["a_vlm_attempts"] == ""
    hits = calls_of(second.run_dir)
    assert hits and all(call["local_cache_hit"] is True and call["attempts"] is None and call["ms"] is None for call in hits)
    assert all(call["cache_keys"] == [] and call["n_items_sent"] == 0 for call in hits)
    assert all(call["usage"] is not None for call in hits if call["call"] != "vlm")  # the VLM stub reports no raw usage
    rerank = next(call for call in hits if call["call"] == "rerank")
    assert math.isclose(rerank["usage"]["input_tokens"], float(rows[0]["r_billed"]), abs_tol=ZERO_ABS_TOL)
    assert run_config_of(second.run_dir)["estimate_eligible"] is True


def smoke_rows(world: RunWorld) -> tuple[dict[str, str], dict[str, Any]]:
    result = world.run(smoke=True)
    (row,) = per_query(result.run_dir)
    (rerank,) = [call for call in calls_of(result.run_dir) if call["call"] == "rerank"]
    return row, rerank


def duplicate_world(root: Path, unit: str = "tokens") -> RunWorld:
    """A smoke world with 100 products, two of which share their document text, and one smoke query."""
    return build_run_world(
        root, n_products=100, n_smoke=1, billing_unit=unit, stubs=Stubs(unit=unit), texts={product_id(5): doc_text(3)}
    )


def test_a_first_smoke_rerank_with_a_duplicated_document_sends_99_and_bills_100(tmp_path: Path) -> None:
    row, rerank = smoke_rows(duplicate_world(tmp_path))
    assert (rerank["n_items_total"], rerank["n_items_cached"], rerank["n_items_sent"]) == (100, 0, 99)
    assert len(rerank["cache_keys"]) == 99  # one key per document sent, the duplicate counted once
    live = 10.0 * 99
    assert math.isclose(float(row["r_billed_live"]), live, abs_tol=ZERO_ABS_TOL)
    assert math.isclose(float(row["r_billed"]), live * 100 / 99, abs_tol=ZERO_ABS_TOL)


def test_a_measured_run_sends_every_document_even_when_two_are_identical(tmp_path: Path) -> None:
    result = duplicate_world(tmp_path).run()
    rerank = next(c for c in calls_of(result.run_dir) if c["call"] == "rerank" and c["phase"] == "measured")
    assert (rerank["n_items_total"], rerank["n_items_sent"]) == (100, 100)


@pytest.mark.parametrize(("unit", "full", "live"), [("tokens", 1000.0, 700.0), ("search_units", 1.0, 1.0)])
def test_a_partial_rerank_hit_bills_as_a_full_call_and_reports_the_live_call(
    tmp_path: Path, unit: str, full: float, live: float
) -> None:
    world = build_run_world(tmp_path, n_products=100, n_smoke=1, billing_unit=unit, stubs=Stubs(unit=unit))
    first, _ = smoke_rows(world)
    assert math.isclose(float(first["r_billed"]), full, abs_tol=ZERO_ABS_TOL)
    with sqlite3.connect(world.config.paths.cache_file) as connection:
        keys = [k for (k,) in connection.execute("SELECT key FROM cache WHERE namespace LIKE 'rerank/%'")]
        connection.executemany("DELETE FROM cache WHERE key = ?", [(key,) for key in keys[:70]])
    world.clock.advance(60)
    row, rerank = smoke_rows(world)
    assert (rerank["n_items_total"], rerank["n_items_cached"], rerank["n_items_sent"]) == (100, 30, 70)
    assert rerank["local_cache_hit"] is False and rerank["attempts"] == 1 and len(rerank["cache_keys"]) == 70
    assert math.isclose(float(row["r_billed"]), full, abs_tol=ZERO_ABS_TOL)
    assert math.isclose(float(row["r_billed_live"]), live, abs_tol=ZERO_ABS_TOL)
    assert row["r_attempts"] == "1" and row["r_ms_rerank"] == ""  # a partial hit has no timing


def test_a_full_rerank_hit_reconstructs_the_billed_usage_under_search_units(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_products=100, n_smoke=1, billing_unit="search_units", stubs=Stubs(unit="search_units"))
    smoke_rows(world)
    world.clock.advance(60)
    row, rerank = smoke_rows(world)
    assert rerank["local_cache_hit"] is True and rerank["usage"] == {"search_units": 1.0}
    assert math.isclose(float(row["r_billed"]), 1.0, abs_tol=ZERO_ABS_TOL) and row["r_billed_live"] == "0.0"


def test_materialising_a_smoke_run_again_gives_the_same_files(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=2)
    run_dir = world.run(smoke=True).run_dir
    before = {path.name: path.read_bytes() for path in run_dir.iterdir()}
    materialize(run_dir)
    assert {path.name: path.read_bytes() for path in run_dir.iterdir()} == before
    with np.load(next(run_dir.glob("query_vectors_*.npz")), allow_pickle=False) as loaded:
        assert loaded["query_ids"].shape == (2,)


def test_a_smoke_run_killed_part_way_and_materialised_is_not_eligible_and_a_complete_resume_is(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=4)
    order = [row.query_id for row, _ in plan_run(world.config, smoke=True, query_set="mvr", gallery="full").queries]
    world.stubs.act_on(order[2], "kill")  # two clean queries are logged first: only the count can make it ineligible
    with pytest.raises(Killed):
        world.run(smoke=True)
    run_dir = world.only_run()
    assert [line["query_id"] for line in progress_of(run_dir)] == order[:2]
    materialize(run_dir)
    assert run_config_of(run_dir)["estimate_eligible"] is False
    world.stubs.plan.clear()
    world.resume(run_dir.name)
    assert run_config_of(run_dir)["estimate_eligible"] is True


def test_a_smoke_run_needs_exactly_the_configured_number_of_smoke_queries(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_smoke=3)
    dataset = world.config.dataset
    other = replace(world.config, dataset=replace(dataset, reserved_groups=replace(dataset.reserved_groups, smoke=5)))
    with pytest.raises(PreparedDataError, match="smoke"):
        world.run(smoke=True, config=other)
    assert not world.runs
