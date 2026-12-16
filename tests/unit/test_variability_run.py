"""``bench run --variability``: the caption variability run with stubbed clients (DESIGN.md §5.7, §5.8, §5.9, §9.4, §10.4).

No network and no paid call: every model is a stub behind the real caching decorators. The last tests feed a stubbed
variability run to ``bench analyze --variability-run``, so what the run writes is read by the real reader.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import faiss
import pytest

from benchmark import variability_run
from benchmark.common.cache import CacheMode, DiskCache
from benchmark.common.determinism import derive_rng
from benchmark.common.models import Caption
from benchmark.config import Config, ConfigError, Variability
from benchmark.datasets.prepared import read_queries
from benchmark.index import IndexIntegrityError
from benchmark.io_csv import (
    read_per_query_csv,
    read_results_csv,
    read_variability_csv,
    repeat_system_id,
    update_run_config,
    write_groups_csv,
)
from benchmark.runner import (
    ProgressLogError,
    ProxyCacheHitError,
    plan_resume,
    read_progress,
)
from benchmark.variability_run import (
    VariabilityPlan,
    execute_variability,
    finish_variability,
    plan_variability,
    plan_variability_resume,
)
from scripts.analyze import main as analyze_main
from tests.unit.runner_world import (
    ActionCaptioner,
    Killed,
    RunWorld,
    artifact_names,
    build_run_world,
    environment,
    read_csv_rows,
    read_jsonl,
    run_config_of,
    write_run_prices,
)

ABS_TOL = 1e-6
#: The spend of one (query, repeat) pair as the calls report it: the stub VLM reports no usage in its call, so only the
#: caption embedding (11 tokens x 2.0 per million, RUN_PRICES) is priced.
PAIR_SPEND = 11 * 2.0 / 1e6


class Alternating(ActionCaptioner):
    """The VLM stub of the variability tests: every second call returns another caption, and ``kill_at`` kills call N."""

    def __init__(self, events: list[str], plan: dict[bytes, set[str]], *, kill_at: int | None = None) -> None:
        super().__init__(events, plan)
        self.kill_at = kill_at

    def caption(self, image_bytes: bytes) -> Caption:
        number = self.calls + 1
        if self.kill_at == number:
            self.calls = number
            raise Killed()
        result = super().caption(image_bytes)
        return dataclasses.replace(result, text=result.text + " (alt)") if number % 2 == 0 and result.text else result


def _world(root: Path, **kwargs: Any) -> RunWorld:
    world = build_run_world(root, **kwargs)
    queries = [q for role in ("measured", "warmup", "smoke") for q in read_queries(world.prepared, "mvr", role)]
    write_groups_csv([{"group_id": q.group_id, "product_id": q.product_id} for q in queries], world.prepared)
    write_run_prices(root)
    return world


def _with_variability(config: Config, n_queries: int, repeats: int) -> Config:
    return dataclasses.replace(config, run=dataclasses.replace(config.run, variability=Variability(n_queries, repeats)))


def _source(world: RunWorld) -> Path:
    """A finished measured run to make the variability run from."""
    return world.run().run_dir


def _vary(world: RunWorld, source: Path, *, config: Config | None = None) -> Path:
    world.clock.advance(60)
    plan = plan_variability(config or world.config, source.name)
    return execute_variability(plan, make_clients=world.make_clients, now=world.clock, environment=environment).run_dir


def _sampled(world: RunWorld, source: Path, n: int) -> list[str]:
    """The expected sample, in run order: the first ``n`` of the seeded permutation of the sorted query IDs (DESIGN.md §5.8)."""
    ids = sorted(row["query_id"] for row in read_csv_rows(next(source.glob("per_query_*.csv"))))
    order = derive_rng(world.config.seed, "variability_sample", source.name).permutation(len(ids))
    return [ids[int(i)] for i in order][:n]


def _pairs(progress: Path) -> list[tuple[str, int]]:
    return [(line["query_id"], line["repeat"]) for line in read_progress(progress)]


def _var_dir(world: RunWorld) -> Path:
    return world.runs[-1]


# --- the sample and the pairs --------------------------------------------------------------------


def test_the_plan_draws_a_seeded_subset_clamped_to_the_runs_size_and_runs_each_query_through_all_repeats(tmp_path: Path) -> None:
    world = _world(tmp_path, n_measured=10)
    source = _source(world)
    assert plan_variability(world.config, source.name).n_queries == 10  # run.variability.n_queries is 100: clamped to the run
    config = _with_variability(world.config, 4, 3)
    plan = plan_variability(config, source.name)
    expected = _sampled(world, source, 4)
    assert (plan.n_queries, plan.repeats) == (4, 3)
    assert [(image.query_id, repeat) for image, repeat in plan.pairs] == [(q, r) for q in expected for r in range(3)]
    again = plan_variability(config, source.name)
    assert [image.query_id for image, _ in again.pairs] == [image.query_id for image, _ in plan.pairs]  # the same draw twice
    assert all(isinstance(image.image_bytes, bytes) and image.image_bytes.startswith(b"QUERY:") for image, _ in plan.pairs)


def test_a_larger_sample_extends_a_smaller_one(tmp_path: Path) -> None:
    world = _world(tmp_path, n_measured=10)
    source = _source(world)
    small = [i.query_id for i, r in plan_variability(_with_variability(world.config, 3, 1), source.name).pairs]
    large = [i.query_id for i, r in plan_variability(_with_variability(world.config, 7, 1), source.name).pairs]
    assert large[:3] == small and len(set(large)) == 7


# --- one run -------------------------------------------------------------------------------------


def test_a_run_writes_the_reduced_artifact_set_and_no_per_query_or_vector_file(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    var = _vary(world, source)
    assert artifact_names(var) == {"run_config", "progress.jsonl", "variability", "result", "calls"}
    assert not list(var.glob("per_query_*")) and not list(var.glob("query_vectors_*"))
    assert var.name != source.name


def test_the_run_config_records_the_source_run_and_the_write_only_mode(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    var = _vary(world, source)
    config, stored = run_config_of(var), run_config_of(source)
    assert config["run_mode"] == "variability" and config["variability_of"] == source.name
    assert config["is_smoke"] is False and config["materialized"] is True and config["replay_of"] is None
    assert config["estimate_eligible"] is None and config["variants"] == []
    assert (config["query_set"], config["gallery"]) == (stored["query_set"], stored["gallery"])
    assert config["cache"]["mode"] == "write_only" and world.stubs.modes[-1] is CacheMode.WRITE_ONLY
    assert config["query_set_sha256"] == stored["query_set_sha256"] and config["prompt"] == stored["prompt"]
    assert config["config"]["run"]["variability"] == {"n_queries": 100, "repeats": 3}
    (record,) = config["indexes"]  # the text index only: the run has no image pipeline
    assert record in stored["indexes"] and "text" in record["directory"]
    assert {"git_commit", "host", "library_versions", "embedding_dimension", "rerank_billing_unit", "dataset_checksums"} <= set(config)


def test_every_query_has_every_repeat_in_the_variability_csv_and_the_result_systems(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    var = _vary(world, source)
    rows = read_variability_csv(next(var.glob("variability_*.csv")))
    assert len(rows) == 18
    assert sorted((r["query_id"], r["repeat"]) for r in rows) == sorted((q, r) for q in world.measured for r in range(3))
    assert all(r["error"] is None and r["refused"] is False and r["caption"] == "a red wooden chair" for r in rows)
    rankings = read_results_csv(next(var.glob("result_*.csv")))
    assert list(rankings) == ["A-rep0", "A-rep1", "A-rep2"]
    assert all(set(by_query) == set(world.measured) and all(len(docs) > 0 for docs in by_query.values()) for by_query in rankings.values())
    assert read_csv_rows(next(var.glob("variability_*.csv")))[0].keys() == {"query_id", "repeat", "caption", "caption_truncated", "refused", "error"}


def test_the_calls_are_variability_phase_caption_and_embed_calls_of_the_repeat_systems(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    var = _vary(world, source)
    calls = read_jsonl(next(var.glob("calls_*.jsonl")))
    assert len(calls) == 36 and {c["phase"] for c in calls} == {"variability"}
    assert {c["pipeline"] for c in calls} == {"caption"} and {c["call"] for c in calls} == {"vlm", "embed_text"}
    assert sorted({c["system"] for c in calls}) == ["A-rep0", "A-rep1", "A-rep2"]
    assert all(c["model_id"] == ("vlm-stub" if c["call"] == "vlm" else "embed-v5.0-pro") for c in calls)
    assert all(not c["local_cache_hit"] and c["n_items_cached"] == 0 and c["session"] == 0 for c in calls)
    assert not [c for c in calls if c["phase"] == "warmup"]  # a variability run has no warm-up


def test_the_progress_log_has_one_line_per_query_and_repeat(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    var = _vary(world, source)
    lines = read_progress(var / "progress.jsonl")
    order = _sampled(world, source, 6)
    assert [(line["query_id"], line["repeat"]) for line in lines] == [(q, r) for q in order for r in range(3)]
    first = lines[4]
    assert first["phase"] == "variability" and first["session"] == 0
    assert list(first["rankings"]) == ["A-rep1"] and len(first["rankings"]["A-rep1"]) > 0
    assert list(first["vectors"]) == ["caption"] and first["vectors"]["caption"] is not None
    assert first["record"] == {
        "query_id": order[1], "repeat": 1, "caption": "a red wooden chair", "caption_truncated": False, "refused": False, "error": None
    }
    assert [call["call"] for call in first["calls"]] == ["vlm", "embed_text"]


def test_diagnostics_count_the_sampled_queries_the_failed_pairs_and_the_calls(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    world.stubs.act_on(world.measured[0], "retry", "fresh")
    var = _vary(world, source)
    diagnostics = run_config_of(var)["diagnostics"]
    assert (diagnostics["n_queries"], diagnostics["failures"], diagnostics["refusals"], diagnostics["warmup_calls"]) == (6, 0, 0, 0)
    assert diagnostics["retries"] == 3 and len(diagnostics["sessions"]) == 1
    assert diagnostics["cache"]["vlm/vlm-stub"] == {"hits": 0, "misses": 18}
    assert diagnostics["cache"]["embed_text/embed-v5.0-pro"] == {"hits": 0, "misses": 18}


# --- the cache -----------------------------------------------------------------------------------


def test_different_repeat_indexes_give_different_keys_and_every_repeat_stays_in_the_cache(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    source_keys = {k for c in read_jsonl(next(source.glob("calls_*.jsonl"))) if c["call"] == "vlm" for k in c["cache_keys"]}
    var = _vary(world, source)
    vlm_keys = [(c["query_id"], c["system"], k) for c in read_jsonl(next(var.glob("calls_*.jsonl"))) if c["call"] == "vlm" for k in c["cache_keys"]]
    assert len(vlm_keys) == 18 and len({key for *_, key in vlm_keys}) == 18  # one key per (query, repeat)
    assert not {key for *_, key in vlm_keys} & source_keys  # and none is the key of the main run's caption
    cache = DiskCache(world.config.paths.cache_file)
    try:
        stored = {key for namespace, key in cache.all_keys() if namespace == "vlm/vlm-stub"}
    finally:
        cache.close()
    assert {key for *_, key in vlm_keys} <= stored  # INSERT OR REPLACE kept every repeat


def test_a_variability_run_never_reads_the_cache_even_when_it_holds_every_caption(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    _vary(world, source)
    calls_before = world.stubs.captioner.calls
    second = _vary(world, source)  # the same keys again: a reading run would be served from the first one
    assert world.stubs.captioner.calls == calls_before + 18
    calls = read_jsonl(next(second.glob("calls_*.jsonl")))
    assert all(not c["local_cache_hit"] and c["n_items_cached"] == 0 for c in calls)
    assert [m for m in world.stubs.modes if m is not CacheMode.WRITE_ONLY] == []


# --- failures, refusals and the proxy ------------------------------------------------------------


def test_a_refused_or_failed_caption_is_a_row_with_no_ranking_and_the_run_goes_on(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    order = _sampled(world, source, 6)
    world.stubs.act_on(order[0], "refuse")
    world.stubs.act_on(order[1], "fail500")
    var = _vary(world, source)
    rows = {(r["query_id"], r["repeat"]): r for r in read_variability_csv(next(var.glob("variability_*.csv")))}
    assert len(rows) == 18
    assert all(rows[(order[0], r)]["refused"] is True and rows[(order[0], r)]["caption"] is None for r in range(3))
    assert all(rows[(order[1], r)]["error"] == "http_500" and rows[(order[1], r)]["refused"] is False for r in range(3))
    rankings = read_results_csv(next(var.glob("result_*.csv")))
    for system in ("A-rep0", "A-rep1", "A-rep2"):
        assert order[0] not in rankings[system] and order[1] not in rankings[system] and order[2] in rankings[system]
    diagnostics = run_config_of(var)["diagnostics"]
    assert (diagnostics["failures"], diagnostics["refusals"]) == (3, 3)


def test_a_proxy_cache_hit_aborts_the_run_and_logs_no_line_for_the_query(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    order = _sampled(world, source, 6)
    world.stubs.act_on(order[2], "hit")
    with pytest.raises(ProxyCacheHitError, match="proxy cache"):
        _vary(world, source)
    var = _var_dir(world)
    assert _pairs(var / "progress.jsonl") == [(q, r) for q in order[:2] for r in range(3)]
    assert run_config_of(var)["materialized"] is False and not list(var.glob("variability_*.csv"))


def test_a_thread_count_changed_during_the_run_aborts_before_the_next_pair_and_keeps_the_finished_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = _world(tmp_path)
    source = _source(world)
    before = faiss.omp_get_max_threads()
    original = variability_run.assert_faiss_threads
    checks: list[int] = []

    def reset_on_third(threads: int) -> None:
        checks.append(1)
        if len(checks) == 3:
            faiss.omp_set_num_threads(threads + 1)
        original(threads)

    monkeypatch.setattr(variability_run, "assert_faiss_threads", reset_on_third)
    try:
        with pytest.raises(RuntimeError, match="faiss_threads"):
            _vary(world, source)
    finally:
        faiss.omp_set_num_threads(before)
    assert len(_pairs(_var_dir(world) / "progress.jsonl")) == 2


# --- interruption and resume ---------------------------------------------------------------------


def test_a_run_interrupted_after_4_of_10_queries_resumes_at_the_next_pair(tmp_path: Path) -> None:
    world = _world(tmp_path, n_measured=10)
    source = _source(world)
    order = _sampled(world, source, 10)
    world.stubs.act_on(order[4], "kill")
    with pytest.raises(Killed):
        _vary(world, source)
    var = _var_dir(world)
    assert _pairs(var / "progress.jsonl") == [(q, r) for q in order[:4] for r in range(3)]  # 12 repeats written
    assert run_config_of(var)["materialized"] is False and not list(var.glob("variability_*.csv"))

    world.stubs.plan.clear()
    calls = world.stubs.captioner.calls
    plan = plan_variability_resume(world.config, var.name)
    assert [(image.query_id, repeat) for image, repeat in plan.pairs] == [(q, r) for q in order[4:] for r in range(3)]
    world.clock.advance(60)
    result = execute_variability(plan, make_clients=world.make_clients, now=world.clock, environment=environment)
    assert result.run_dir == var and result.exit_code == 0
    assert world.stubs.captioner.calls == calls + 18  # the 12 finished pairs were not captioned again
    lines = read_progress(var / "progress.jsonl")
    assert [(line["query_id"], line["repeat"]) for line in lines] == [(q, r) for q in order for r in range(3)]
    assert [line["session"] for line in lines] == [0] * 12 + [1] * 18
    config = run_config_of(var)
    assert config["materialized"] is True and [s["session"] for s in config["diagnostics"]["sessions"]] == [0, 1]
    assert len(read_variability_csv(next(var.glob("variability_*.csv")))) == 30
    assert len(read_jsonl(next(var.glob("calls_*.jsonl")))) == 60


def test_a_run_killed_in_the_middle_of_a_query_resumes_at_its_next_repeat(tmp_path: Path) -> None:
    world = _world(tmp_path, n_measured=10)
    source = _source(world)
    order = _sampled(world, source, 10)
    world.stubs.captioner = Alternating(world.stubs.events, world.stubs.plan, kill_at=14)  # (order[4], repeat 1)
    with pytest.raises(Killed):
        _vary(world, source)
    var = _var_dir(world)
    assert _pairs(var / "progress.jsonl") == [(q, r) for q in order[:4] for r in range(3)] + [(order[4], 0)]
    world.stubs.captioner.kill_at = None
    plan = plan_variability_resume(world.config, var.name)
    assert [(image.query_id, repeat) for image, repeat in plan.pairs][:3] == [(order[4], 1), (order[4], 2), (order[5], 0)]
    assert len(plan.pairs) == 17


def test_a_torn_final_line_is_dropped_and_its_pair_runs_again(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    world = _world(tmp_path, n_measured=10)
    source = _source(world)
    order = _sampled(world, source, 10)
    world.stubs.act_on(order[4], "kill")
    with pytest.raises(Killed):
        _vary(world, source)
    var = _var_dir(world)
    path = var / "progress.jsonl"
    path.write_bytes(path.read_bytes()[:-15])  # the last line (order[3], repeat 2) is cut mid-write
    world.stubs.plan.clear()
    plan = plan_variability_resume(world.config, var.name)
    assert next((image.query_id, repeat) for image, repeat in plan.pairs) == (order[3], 2) and len(plan.pairs) == 19
    world.clock.advance(60)
    execute_variability(plan, make_clients=world.make_clients, now=world.clock, environment=environment)
    assert _pairs(path) == [(q, r) for q in order for r in range(3)]  # every line whole again, none twice


def test_a_resume_with_nothing_left_only_materialises(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    var = _vary(world, source)
    update_run_config(var, var.name, {"materialized": False})
    calls = world.stubs.captioner.calls
    plan = plan_variability_resume(world.config, var.name)
    assert plan.pairs == ()
    execute_variability(plan, make_clients=world.make_clients, now=world.clock, environment=environment)
    assert world.stubs.captioner.calls == calls and run_config_of(var)["materialized"] is True


def test_materialising_a_killed_run_writes_the_files_of_the_pairs_it_has_and_twice_gives_the_same_bytes(tmp_path: Path) -> None:
    world = _world(tmp_path, n_measured=10)
    source = _source(world)
    order = _sampled(world, source, 10)
    world.stubs.act_on(order[4], "kill")
    with pytest.raises(Killed):
        _vary(world, source)
    var = _var_dir(world)
    result = finish_variability(var)
    assert result.exit_code == 0 and result.n_queries == 4
    assert len(read_variability_csv(next(var.glob("variability_*.csv")))) == 12 and run_config_of(var)["materialized"] is True
    digests = {p.name: p.read_bytes() for p in var.iterdir() if p.name != next(var.glob("run_config_*.json")).name}
    finish_variability(var)
    assert {p.name: p.read_bytes() for p in var.iterdir() if p.name in digests} == digests


# --- what is refused before any call -------------------------------------------------------------


def test_the_source_must_be_a_materialised_measured_run(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    with pytest.raises(ConfigError, match="there is no run"):
        plan_variability(world.config, "20000101T000000Z")
    world.clock.advance(60)
    smoke = world.run(smoke=True).run_dir
    with pytest.raises(ConfigError, match="smoke"):
        plan_variability(world.config, smoke.name)
    var = _vary(world, source)
    with pytest.raises(ConfigError, match="variability"):
        plan_variability(world.config, var.name)
    update_run_config(source, source.name, {"materialized": False})
    with pytest.raises(ConfigError, match="not materialised"):
        plan_variability(world.config, source.name)


def test_the_vlm_settings_the_prompt_and_the_index_must_be_those_of_the_source_run(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    changed = dataclasses.replace(world.config, models=dataclasses.replace(world.config.models, vlm=dataclasses.replace(world.config.models.vlm, max_tokens=999)))
    with pytest.raises(ConfigError, match="models.vlm"):
        plan_variability(changed, source.name)
    stored = run_config_of(source)
    path = next(source.glob("run_config_*.json"))
    path.write_text(json.dumps({**stored, "prompt": {**stored["prompt"], "sha256": "0" * 64}}))
    with pytest.raises(ConfigError, match="prompt"):
        plan_variability(world.config, source.name)
    path.write_text(json.dumps(stored))
    wrong = [{**stored["indexes"][0], "index_meta_sha256": "f" * 64}, *stored["indexes"][1:]]
    update_run_config(source, source.name, {"indexes": wrong})
    with pytest.raises(IndexIntegrityError, match="SHA-256"):
        plan_variability(world.config, source.name)


def test_the_unpinned_vlm_is_refused_before_anything_is_read(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    unpinned = dataclasses.replace(
        world.config, models=dataclasses.replace(world.config.models, vlm=dataclasses.replace(world.config.models.vlm, model_id="PIN_BEFORE_RUN"))
    )
    with pytest.raises(ConfigError, match="not pinned"):
        plan_variability(unpinned, source.name)


def test_a_resume_needs_a_variability_run_and_the_config_it_started_with(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    var = _vary(world, source)
    with pytest.raises(ConfigError, match="not a variability run"):
        plan_variability_resume(world.config, source.name)
    with pytest.raises(ConfigError, match="there is no run"):
        plan_variability_resume(world.config, "20000101T000000Z")
    with pytest.raises(ConfigError, match="differs"):
        plan_variability_resume(_with_variability(world.config, 3, 3), var.name)  # a different sample size
    with pytest.raises(ConfigError, match="variability"):
        plan_resume(world.config, var.name)  # the measured and smoke resume does not take it


def test_the_plan_type_is_what_the_command_prices(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    plan = plan_variability(world.config, source.name)
    assert isinstance(plan, VariabilityPlan) and plan.source_run_id == source.name and plan.resume is None
    assert len(plan.pairs) == 18 and not list(world.config.paths.runs_dir.glob("*/variability_*"))  # planning writes nothing


# --- the output is what `bench analyze --variability-run` reads ---------------------------------


def _analyze_args(world: RunWorld, run_id: str, *extra: str) -> list[str]:
    root = world.root
    return ["--run", run_id, "--config", str(root / "config.yaml"), "--prices", str(root / "prices.yaml"), *extra]


def test_a_stubbed_variability_run_is_analysed_by_the_real_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_TO_FILE", "0")
    world = _world(tmp_path)
    source = _source(world)
    world.stubs.captioner = Alternating(world.stubs.events, world.stubs.plan)  # captions differ between repeats
    var = _vary(world, source)
    assert analyze_main(_analyze_args(world, source.name, "--variability-run", var.name)) == 0
    summary = json.loads((source / "summary.json").read_text())
    block = summary["variability"]
    assert (block["variability_run_id"], block["n_queries"], block["repeats"]) == (var.name, 6, 3)
    assert math.isclose(block["caption_text_instability"]["value"], 1.0, abs_tol=ABS_TOL)  # every query's three captions are not all identical
    assert math.isclose(block["top1_instability"]["value"], 0.0, abs_tol=ABS_TOL)
    assert math.isclose(block["hit1_instability"]["value"], 0.0, abs_tol=ABS_TOL)  # the stub embeds all text alike
    assert math.isclose(block["actual_spend_usd"], PAIR_SPEND * 18, abs_tol=ABS_TOL)
    # the variability calls stay out of the source run's own spend
    assert set(summary["actual_spend_usd"]["by_phase"]) == {"measured", "warmup"}
    assert read_per_query_csv(next(source.glob("per_query_*.csv")), [])  # and the source run's files are intact


def test_analyze_refuses_a_variability_run_given_as_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_TO_FILE", "0")
    world = _world(tmp_path)
    source = _source(world)
    var = _vary(world, source)
    assert analyze_main(_analyze_args(world, var.name)) == 2
    assert analyze_main(_analyze_args(world, source.name, "--variability-run", source.name)) == 2


def test_the_run_and_analyze_share_one_repeat_system_id(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    var = _vary(world, source)
    written = list(read_results_csv(next(var.glob("result_*.csv"))))
    assert written == [repeat_system_id(r) for r in range(3)]  # what the run writes is what analyze looks up


# --- the source rules and the checks of a resume --------------------------------------------------


def test_a_changed_embedding_setting_is_refused_like_a_changed_vlm_setting(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    models = world.config.models
    changed = dataclasses.replace(world.config, models=dataclasses.replace(models, embed=dataclasses.replace(models.embed, model_id="other-embed")))
    with pytest.raises(ConfigError, match="models.embed"):
        plan_variability(changed, source.name)


def test_a_replay_of_a_smoke_run_is_refused_and_a_replay_of_a_measured_run_is_accepted(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    update_run_config(source, source.name, {"run_mode": "replay", "is_smoke": True})
    with pytest.raises(ConfigError, match="smoke"):
        plan_variability(world.config, source.name)
    update_run_config(source, source.name, {"run_mode": "replay", "is_smoke": False})
    assert plan_variability(world.config, source.name).source_run_id == source.name


def test_a_resume_refuses_a_progress_line_of_another_phase(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    var = _vary(world, source)
    line = read_progress(var / "progress.jsonl")[0]
    with (var / "progress.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({**line, "phase": "measured"}) + "\n")
    with pytest.raises(ProgressLogError, match="phase"):
        plan_variability_resume(world.config, var.name)


def test_a_changed_query_set_file_is_refused(tmp_path: Path) -> None:
    world = _world(tmp_path)
    source = _source(world)
    update_run_config(source, source.name, {"query_set_sha256": "0" * 64})
    with pytest.raises(ConfigError, match="differs"):
        plan_variability(world.config, source.name)
