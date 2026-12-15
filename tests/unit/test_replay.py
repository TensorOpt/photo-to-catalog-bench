"""``bench replay``: new rankings for an existing run from its recorded inputs (DESIGN.md §5.9, §9.3, §9.4 `replay`, §9.6).

No network and no paid call: every model is a stub behind the real caching decorators, so a replay runs through the
same wiring as a real one. A changed A top set is made by running the source at ``top_k = 5`` and replaying at the
default ``top_k`` (the stub gallery has 8 products): three documents are new to every query's top set.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from benchmark.analyze import analyze
from benchmark.common.cache import CacheMode, CachingRerankClient, DiskCache
from benchmark.common.models import Caption
from benchmark.config import Config, ConfigError, load_prices
from benchmark.evaluation.analysis import Flags
from benchmark.index import IndexIntegrityError
from benchmark.io_csv import (
    RUN_MODE_REPLAY,
    read_per_query_csv,
    read_results_csv,
    update_run_config,
    write_groups_csv,
)
from benchmark.replay import (
    MissingRerankScoresError,
    ReplayFillError,
    ReplayInputError,
    ReplayPlan,
    ReplayResult,
    _billed,
    _load_recorded_indexes,
    _RerankJob,
    _source_shares,
    execute_replay,
    load_source,
    plan_replay,
)
from benchmark.runner import ModelClients, ProgressLogError
from tests.unit.pipelines_world import StubCaptioner, provider_error
from tests.unit.runner_world import (
    FAST_MODEL,
    GPU_RUN_PRICES,
    N_PRODUCTS,
    Killed,
    RunWorld,
    Stubs,
    artifact_names,
    build_run_world,
    doc_text,
    environment,
    query_image,
    read_csv_rows,
    read_jsonl,
    run_config_of,
    write_run_prices,
)
from tests.unit.test_cache import rerank_scope

CAPTION = "a red wooden chair"
PRO_NAMESPACE = "rerank/rerank-v5.0-pro"
NEW_DOCS = [doc_text(i) for i in (4, 3, 2)]  # what a top 8 adds to the stub's top 5 (P005 P000 P001 P007 P006), in rank order
TOP_8 = [doc_text(i) for i in (5, 0, 1, 7, 6, 4, 3, 2)]


def with_search(config: Config, **changes: Any) -> Config:
    return replace(config, search=replace(config.search, **changes))


def with_rerank(config: Config, **changes: Any) -> Config:
    return replace(config, models=replace(config.models, rerank=replace(config.models.rerank, **changes)))


def replay(
    world: RunWorld, source_id: str, *, config: Config | None = None, fill: bool = False, stubs: Stubs | None = None
) -> tuple[ReplayPlan, ReplayResult]:
    """Plan and execute a replay of ``source_id`` at ``config`` (the world's by default), on a clock that has moved on."""
    world.clock.advance(60)
    factory = (stubs or world.stubs).factory
    plan = plan_replay(config or world.config, source_id, fill_missing_rerank=fill, make_clients=factory)
    return plan, execute_replay(plan, make_clients=factory, now=world.clock, environment=environment)


def files(run_dir: Path, prefix: str, suffix: str = "csv") -> Path:
    (path,) = run_dir.glob(f"{prefix}_*.{suffix}")
    return path


def per_query(run_dir: Path) -> list[dict[str, str]]:
    return read_csv_rows(files(run_dir, "per_query"))


def rankings(run_dir: Path) -> dict[str, dict[str, list[tuple[str, float]]]]:
    return read_results_csv(files(run_dir, "result"))


def leftovers(world: RunWorld) -> list[Path]:
    """Temporary replay directories left behind in ``runs/``."""
    return [path for path in world.config.paths.runs_dir.iterdir() if path.name.startswith(".")]


@pytest.fixture
def world(tmp_path: Path) -> RunWorld:
    return build_run_world(tmp_path)


@pytest.fixture
def source(world: RunWorld) -> Path:
    """A clean measured run at the default ``top_k``: A's top set is all 8 products."""
    world.run()
    return world.only_run()


@pytest.fixture
def top5(world: RunWorld) -> tuple[RunWorld, Path]:
    """A clean measured run at ``top_k = 5``: a replay at the default ``top_k`` adds three documents to every top set."""
    world.run(config=with_search(world.config, top_k=5))
    return world, world.only_run()


# --- an unchanged run ----------------------------------------------------------------------------


def test_a_replay_writes_the_artifact_set_and_records_what_it_replays(world: RunWorld, source: Path) -> None:
    _, result = replay(world, source.name)
    run_dir = result.run_dir
    assert run_dir == world.config.paths.runs_dir / result.run_id and result.run_id != source.name
    assert artifact_names(run_dir) == {"run_config", "progress.jsonl", "per_query", "result", "calls", "query_vectors"}
    assert not leftovers(world) and result.n_queries == 6 and result.exit_code == 0
    config = run_config_of(run_dir)
    assert (config["run_mode"], config["replay_of"], config["materialized"], config["is_smoke"]) == (RUN_MODE_REPLAY, source.name, True, False)
    assert config["cache"]["mode"] == "read_only" and config["variability_of"] is None and config["estimate_eligible"] is None
    source_config = run_config_of(source)
    for key in ("query_set", "gallery", "variants", "indexes", "dataset_checksums", "query_set_sha256", "prompt", "rerank_billing_unit"):
        assert config[key] == source_config[key], key
    assert config["run_id"] == result.run_id and config["git_commit"] == environment()["git_commit"]


def test_an_unchanged_replay_reproduces_rankings_scores_vectors_calls_and_every_copied_column(world: RunWorld, source: Path) -> None:
    _, result = replay(world, source.name)
    assert files(result.run_dir, "result").read_bytes() == files(source, "result").read_bytes()
    assert files(result.run_dir, "calls", "jsonl").read_bytes() == files(source, "calls", "jsonl").read_bytes()
    new, old = per_query(result.run_dir), per_query(source)
    assert len(new) == len(old) == 6
    for new_row, old_row in zip(new, old, strict=True):
        assert {**new_row, "r_billed_live": None} == {**old_row, "r_billed_live": None}  # timings, usage, orders: copied
        assert old_row["r_billed_live"] == old_row["r_billed"] == "80.0" and new_row["r_billed_live"] == "0.0"
    with (
        np.load(files(result.run_dir, "query_vectors", "npz"), allow_pickle=False) as new_vectors,
        np.load(files(source, "query_vectors", "npz"), allow_pickle=False) as old_vectors,
    ):
        assert sorted(new_vectors.files) == sorted(old_vectors.files)
        for name in old_vectors.files:
            assert np.array_equal(new_vectors[name], old_vectors[name]), name


def test_an_unchanged_replay_calls_no_model_and_never_opens_the_cache(world: RunWorld, source: Path) -> None:
    events, modes, size = list(world.stubs.events), list(world.stubs.modes), world.config.paths.cache_file.stat().st_size
    replay(world, source.name)
    assert world.stubs.events == events and world.stubs.modes == modes  # no client was even built
    assert world.config.paths.cache_file.stat().st_size == size


def test_replay_diagnostics_cover_the_fill_in_only_and_keep_the_source_query_counts(world: RunWorld, source: Path) -> None:
    diagnostics = run_config_of(replay(world, source.name)[1].run_dir)["diagnostics"]
    assert (diagnostics["n_queries"], diagnostics["failures"], diagnostics["refusals"], diagnostics["retries"]) == (6, 0, 0, 0)
    assert diagnostics["cache"] == {} and diagnostics["connections"] == {} and diagnostics["warmup_calls"] == 0
    assert [entry["session"] for entry in diagnostics["sessions"]] == [0]
    assert run_config_of(source)["diagnostics"]["warmup_calls"] == 12  # the copied warm-up calls are not the replay's own


def test_a_replay_of_a_smoke_run_is_a_smoke_replay(world: RunWorld) -> None:
    world.run(smoke=True)
    smoke = world.only_run()
    result = replay(world, smoke.name)[1]
    config = run_config_of(result.run_dir)
    assert (config["run_mode"], config["is_smoke"], config["estimate_eligible"]) == ("replay", True, None)
    assert len(per_query(result.run_dir)) == 2
    assert files(result.run_dir, "result").read_bytes() == files(smoke, "result").read_bytes()


def test_a_replay_of_a_replay_replays_the_replay(world: RunWorld, top5: tuple[RunWorld, Path]) -> None:
    world, source_run = top5
    _, first = replay(world, source_run.name, fill=True)
    _, second = replay(world, first.run_id)
    assert run_config_of(second.run_dir)["replay_of"] == first.run_id
    assert files(second.run_dir, "result").read_bytes() == files(first.run_dir, "result").read_bytes()
    assert files(second.run_dir, "calls", "jsonl").read_bytes() == files(first.run_dir, "calls", "jsonl").read_bytes()
    assert {row["r_billed_live"] for row in per_query(second.run_dir)} == {"0.0"}  # only this replay's own fill-in counts


# --- a change in search code ---------------------------------------------------------------------


def test_a_search_change_recomputes_b_and_c_and_every_adaptive_k_column(world: RunWorld, source: Path) -> None:
    changed = with_search(world.config, top_k=3, b_initial_k=4)
    _, result = replay(world, source.name, config=changed)
    new, old = rankings(result.run_dir), rankings(source)
    for system in ("B", "C", "A"):
        for query_id, ranked in old[system].items():
            assert new[system][query_id] == ranked[:3], (system, query_id)  # the same search, cut at 3
    for row, old_row in zip(per_query(result.run_dir), per_query(source), strict=True):
        assert (old_row["b_k_final"], row["b_k_final"]) == ("16", "4") and int(row["b_n_images_kept"]) >= 4
        assert row["a_caption"] == old_row["a_caption"] and row["q_ms_embed"] == old_row["q_ms_embed"]  # copied


def test_a_smaller_top_set_keeps_the_recorded_scores_without_the_cache(world: RunWorld, source: Path) -> None:
    modes = list(world.stubs.modes)
    _, result = replay(world, source.name, config=with_search(world.config, top_k=3))
    assert world.stubs.modes == modes  # every document of the new set was scored in the source run: no lookup
    old = rankings(source)["A+R"]
    for query_id, ranked in rankings(result.run_dir)["A+R"].items():
        assert [doc for doc, _ in ranked] == [doc for doc, _ in old[query_id] if doc in {d for d, _ in ranked}]
        assert len(ranked) == 3 and all(score in dict(old[query_id]).values() for _, score in ranked)
    for row in per_query(result.run_dir):
        assert (row["r_billed"], row["r_billed_live"]) == ("30.0", "0.0")  # 3 kept slots at 10 tokens each


def test_a_change_of_b_alone_keeps_a_and_a_plus_r_and_survives_a_cache_purge(world: RunWorld, source: Path) -> None:
    cache = DiskCache(world.config.paths.cache_file)
    try:
        assert cache.delete_namespace(PRO_NAMESPACE) == N_PRODUCTS  # every pair of the source run, now purged
    finally:
        cache.close()
    _, result = replay(world, source.name, config=with_search(world.config, b_initial_k=4))
    assert rankings(result.run_dir)["A+R"] == rankings(source)["A+R"]
    assert {row["r_billed_live"] for row in per_query(result.run_dir)} == {"0.0"}
    assert {row["r_billed"] for row in per_query(result.run_dir)} == {"80.0"}


def test_the_recorded_caption_and_vectors_are_used_even_after_a_later_run_overwrote_the_cache(top5: tuple[RunWorld, Path]) -> None:
    world, first = top5
    other = Stubs()
    other.captioner = StubCaptioner(
        other.events, caption=Caption("a blue sofa", False, False, "stop", input_tokens=1200, output_tokens=40, image_tokens=1100)
    )
    world.clock.advance(3600)
    world.run(make_clients=other.factory)  # a later live run on the same cache: same keys, other answers
    _, result = replay(world, first.name, fill=True)
    assert world.stubs.pro.sent[-1] == (CAPTION, NEW_DOCS)  # keyed from the source run's recorded caption
    assert {row["a_caption"] for row in per_query(result.run_dir)} == {CAPTION}


# --- a changed top set: the cache, and the live fill-in ------------------------------------------


def test_a_changed_top_set_aborts_without_the_fill_in_and_lists_the_missing_pairs(top5: tuple[RunWorld, Path]) -> None:
    world, source_run = top5
    modes, requests = list(world.stubs.modes), len(world.stubs.pro.sent)
    world.clock.advance(60)
    plan = plan_replay(world.config, source_run.name, fill_missing_rerank=False, make_clients=world.stubs.factory)
    assert set(plan.missing) == {PRO_NAMESPACE} and plan.n_missing_pairs == 3  # one caption: 3 pairs for all 6 queries
    with pytest.raises(MissingRerankScoresError) as caught:
        execute_replay(plan, make_clients=world.stubs.factory, now=world.clock, environment=environment)
    assert all(key in str(caught.value) for key in plan.missing[PRO_NAMESPACE]) and "--fill-missing-rerank" in str(caught.value)
    assert world.stubs.modes[len(modes) :] == [CacheMode.READ_ONLY] and len(world.stubs.pro.sent) == requests  # nothing was called
    assert world.runs == [source_run] and not leftovers(world)  # no run directory, not even a temporary one


def test_cached_pairs_of_a_changed_top_set_are_read_not_scored(top5: tuple[RunWorld, Path]) -> None:
    world, source_run = top5
    replay(world, source_run.name, fill=True)  # scores the three new documents and caches them
    modes, requests = len(world.stubs.modes), len(world.stubs.pro.sent)
    plan, result = replay(world, source_run.name)  # read_only now succeeds: nothing is missing
    assert not plan.missing and world.stubs.modes[modes:] == [CacheMode.READ_ONLY] and len(world.stubs.pro.sent) == requests
    rows = per_query(result.run_dir)
    assert {(row["r_billed"], row["r_billed_live"]) for row in rows} == {("80.0", "0.0")}  # stored shares: 5 x 10 + 3 x 10
    assert not [call for call in read_jsonl(files(result.run_dir, "calls", "jsonl")) if call["phase"] == "replay_fill"]


def test_the_fill_in_scores_only_the_missing_pairs_live_and_changes_no_latency(top5: tuple[RunWorld, Path]) -> None:
    world, source_run = top5
    requests = len(world.stubs.pro.sent)
    plan, result = replay(world, source_run.name, fill=True)
    assert plan.n_missing_pairs == 3 and world.stubs.modes[-2:] == [CacheMode.READ_ONLY, CacheMode.READ_WRITE]
    assert world.stubs.pro.sent[requests:] == [(CAPTION, NEW_DOCS)]  # one request, the three missing pairs; the rest hit
    old = {row["query_id"]: row for row in per_query(source_run)}
    new = per_query(result.run_dir)
    for row in new:
        assert {**row, "r_billed": None, "r_billed_live": None} == {**old[row["query_id"]], "r_billed": None, "r_billed_live": None}
    assert [(row["r_billed"], row["r_billed_live"]) for row in new] == [("80.0", "30.0")] + [("80.0", "0.0")] * 5
    assert {row["r_billed"] for row in old.values()} == {"50.0"}  # the source run billed 5 documents
    config = run_config_of(result.run_dir)
    assert config["cache"]["mode"] == "read_write" and config["diagnostics"]["cache"] == {PRO_NAMESPACE: {"hits": 0, "misses": 3}}


def test_the_fill_in_ranks_kept_and_new_documents_together_by_their_scores(top5: tuple[RunWorld, Path]) -> None:
    world, source_run = top5
    result = replay(world, source_run.name, fill=True)[1]
    old = rankings(source_run)["A+R"]
    for query_id, ranked in rankings(result.run_dir)["A+R"].items():
        assert [doc for doc, _ in ranked] == [f"P{i:03d}@amazon.com" for i in range(7, -1, -1)]  # the stub scores by number
        recorded = dict(old[query_id])
        assert all(score == recorded[doc] for doc, score in ranked if doc in recorded)  # kept: the recorded score
        assert [score for _, score in ranked] == sorted((score for _, score in ranked), reverse=True)
        assert {doc: score for doc, score in ranked if doc not in recorded} == pytest.approx({f"P{i:03d}@amazon.com": i / 1000 for i in (4, 3, 2)})


def test_fill_in_calls_follow_the_copied_calls_with_the_replay_fill_phase(top5: tuple[RunWorld, Path]) -> None:
    world, source_run = top5
    result = replay(world, source_run.name, fill=True)[1]
    old = files(source_run, "calls", "jsonl").read_text().splitlines()
    new = files(result.run_dir, "calls", "jsonl").read_text().splitlines()
    assert new[: len(old)] == old and len(new) == len(old) + 1  # copied unchanged, then the one live request
    fill = json.loads(new[-1])
    assert (fill["phase"], fill["system"], fill["call"], fill["pipeline"], fill["model_id"]) == ("replay_fill", "A+R", "rerank", "caption", "rerank-v5.0-pro")
    assert (fill["n_items_total"], fill["n_items_cached"], fill["n_items_sent"], fill["local_cache_hit"]) == (3, 0, 3, False)
    assert fill["usage"] == {"input_tokens": 30.0} and len(fill["cache_keys"]) == 3 and fill["error_code"] is None
    assert result.n_fill_requests == 1


def test_search_unit_billing_bills_the_changed_set_by_the_rule_over_all_documents(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, billing_unit="search_units", stubs=Stubs(unit="search_units"))
    world.run(config=with_search(world.config, top_k=5))
    source_run = world.only_run()
    result = replay(world, source_run.name, fill=True)[1]
    assert {row["r_billed"] for row in per_query(source_run)} == {"1.0"}
    assert [(row["r_billed"], row["r_billed_live"]) for row in per_query(result.run_dir)] == [("1.0", "1.0")] + [("1.0", "0.0")] * 5


def test_a_fill_in_covers_both_rerank_models_when_the_source_had_a_plus_r_fast(world: RunWorld) -> None:
    world.run(config=with_search(world.config, top_k=5), variants=("a+r-fast",))
    source_run = world.only_run()
    world.clock.advance(60)
    plan = plan_replay(world.config, source_run.name, fill_missing_rerank=True, make_clients=world.stubs.factory)
    assert set(plan.missing) == {PRO_NAMESPACE, f"rerank/{FAST_MODEL}"} and plan.n_missing_pairs == 6
    assert {demand.system for demand in plan.demands} == {"A+R", "a+r-fast"}
    result = execute_replay(plan, make_clients=world.stubs.factory, now=world.clock, environment=environment)
    assert world.stubs.pro.sent[-1] == (CAPTION, NEW_DOCS) and world.stubs.fast.sent[-1] == (CAPTION, NEW_DOCS)
    fills = [call for call in read_jsonl(files(result.run_dir, "calls", "jsonl")) if call["phase"] == "replay_fill"]
    assert [(call["system"], call["model_id"]) for call in fills] == [("A+R", "rerank-v5.0-pro"), ("a+r-fast", FAST_MODEL)]
    first = per_query(result.run_dir)[0]
    assert (first["r_billed"], first["r_billed_live"], first["v_a_r_fast_billed"], first["v_a_r_fast_billed_live"]) == ("80.0", "30.0", "80.0", "30.0")
    fast = rankings(result.run_dir)["a+r-fast"]
    assert all(len(ranked) == 8 for ranked in fast.values())
    assert all(len(rows) == 8 for rows in rankings(result.run_dir)["A+R"].values())


class WholeStubs(Stubs):
    """Stubs whose Pro reranker caches whole requests (``pointwise_cache: false``, DESIGN.md §2 item 8)."""

    def factory(self, cache: DiskCache, mode: CacheMode) -> ModelClients:
        clients = super().factory(cache, mode)
        pro = CachingRerankClient(self.pro, cache, mode=mode, scope=rerank_scope(), pointwise=False, read_call=self.pro.read_call)
        return dataclasses.replace(clients, rerank_pro=pro)


def test_a_changed_top_set_under_the_whole_request_fallback_scores_whole_requests(tmp_path: Path) -> None:
    stubs = WholeStubs()
    world = build_run_world(tmp_path, stubs=stubs)
    whole = with_rerank(world.config, pointwise_cache=False)
    world.run(config=with_search(whole, top_k=5))
    source_run = world.only_run()
    requests = len(stubs.pro.sent)
    world.clock.advance(60)
    plan = plan_replay(whole, source_run.name, fill_missing_rerank=True, make_clients=stubs.factory)
    assert plan.n_missing_pairs == 1 and [demand.request_sizes for demand in plan.demands] == [(8,)]  # one whole 8-document request
    result = execute_replay(plan, make_clients=stubs.factory, now=world.clock, environment=environment)
    assert stubs.pro.sent[requests:] == [(CAPTION, TOP_8)]
    assert [(row["r_billed"], row["r_billed_live"]) for row in per_query(result.run_dir)] == [("80.0", "80.0")] + [("80.0", "0.0")] * 5


def test_an_unchanged_top_set_under_the_whole_request_fallback_reads_no_cache(tmp_path: Path) -> None:
    stubs = WholeStubs()
    world = build_run_world(tmp_path, stubs=stubs)
    whole = with_rerank(world.config, pointwise_cache=False)
    world.run(config=whole)
    source_run = world.only_run()
    cache = DiskCache(world.config.paths.cache_file)
    try:
        assert cache.delete_namespace(PRO_NAMESPACE) == 1  # the one whole-request entry (the stub captions are all alike)
    finally:
        cache.close()
    modes = list(stubs.modes)
    plan, result = replay(world, source_run.name, config=with_search(whole, b_initial_k=4), stubs=stubs)
    assert not plan.jobs and stubs.modes == modes
    assert rankings(result.run_dir)["A+R"] == rankings(source_run)["A+R"]


def test_a_failed_fill_in_call_aborts_and_leaves_no_run_directory(top5: tuple[RunWorld, Path]) -> None:
    world, source_run = top5
    world.stubs.pro.script.failures = [provider_error("http_503")]
    with pytest.raises(ReplayFillError, match="http_503"):
        replay(world, source_run.name, fill=True)
    assert world.runs == [source_run] and not leftovers(world)
    replay(world, source_run.name, fill=True)  # the script is spent: a re-run goes through
    assert len(world.runs) == 2


def test_a_failure_while_writing_leaves_no_temporary_directory(world: RunWorld, source: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(_run_dir: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("benchmark.replay.materialize", broken)
    with pytest.raises(OSError, match="disk full"):
        replay(world, source.name)
    assert world.runs == [source] and not leftovers(world)


# --- failures carry over -------------------------------------------------------------------------


def test_failures_and_refusals_of_the_source_keep_their_outcome_and_are_never_looked_up(world: RunWorld) -> None:
    refused, no_image, rerank_failed = world.run_order[:3]
    world.stubs.act_on(refused, "refuse")
    world.stubs.act_on(no_image, "fail_image")
    world.stubs.pro.script.failures = [None] * 4 + [provider_error("http_503")]  # 3 warm-up calls, the 2nd query, then the 3rd query fails
    world.run(config=with_search(world.config, top_k=5))
    source_run = world.only_run()
    old = {row["query_id"]: row for row in per_query(source_run)}
    assert (old[refused]["a_refused"], old[no_image]["q_error"], old[rerank_failed]["r_error"]) == ("true", "http_503", "http_503")
    requests = len(world.stubs.pro.sent)
    world.clock.advance(60)
    plan = plan_replay(world.config, source_run.name, fill_missing_rerank=True, make_clients=world.stubs.factory)
    assert len(plan.jobs) == 4  # six queries, one refused, one with a failed rerank: neither is looked up
    result = execute_replay(plan, make_clients=world.stubs.factory, now=world.clock, environment=environment)
    assert len(world.stubs.pro.sent) == requests + 1
    new = {row["query_id"]: row for row in per_query(result.run_dir)}
    assert new[refused] == old[refused] and new[rerank_failed] == old[rerank_failed]  # every cell, billed_live included
    assert {k: v for k, v in new[no_image].items() if k not in ("r_billed", "r_billed_live")} == {
        k: v for k, v in old[no_image].items() if k not in ("r_billed", "r_billed_live")
    }
    new_ranks = rankings(result.run_dir)
    for system in ("A", "A+R", "B", "C"):
        assert refused not in new_ranks["A"] and refused not in new_ranks["A+R"]
    assert refused in new_ranks["B"] and no_image not in new_ranks["B"] and no_image not in new_ranks["C"]
    assert no_image in new_ranks["A+R"] and rerank_failed in new_ranks["A"] and rerank_failed not in new_ranks["A+R"]
    assert len(new_ranks["A"][rerank_failed]) == 8 and len(new_ranks["A"][no_image]) == 8  # A is recomputed
    assert run_config_of(result.run_dir)["diagnostics"]["failures"] == 2 and run_config_of(result.run_dir)["diagnostics"]["refusals"] == 1


# --- a source run that cannot be replayed --------------------------------------------------------


def test_a_variability_run_and_an_unmaterialised_run_are_refused_before_any_work(world: RunWorld, source: Path) -> None:
    variability = world.config.paths.runs_dir / "20261201T000000Z"
    shutil.copytree(source, variability)
    (path,) = variability.glob("run_config_*.json")
    update_run_config(variability, path.stem.removeprefix("run_config_"), {"run_mode": "variability"})
    with pytest.raises(ConfigError, match="variability run"):
        plan_replay(world.config, variability.name, fill_missing_rerank=False, make_clients=world.stubs.factory)
    update_run_config(variability, path.stem.removeprefix("run_config_"), {"run_mode": "measured", "materialized": False})
    modes = list(world.stubs.modes)
    with pytest.raises(ConfigError, match="not materialised"):
        plan_replay(world.config, variability.name, fill_missing_rerank=False, make_clients=world.stubs.factory)
    with pytest.raises(ConfigError, match="no run '20261202T000000Z'"):
        plan_replay(world.config, "20261202T000000Z", fill_missing_rerank=False, make_clients=world.stubs.factory)
    assert world.stubs.modes == modes


def _drifted(config: Config, section: str) -> Config:
    """``config`` with one value of ``section`` changed."""
    if section == "models":
        return with_rerank(config, billing_unit="search_units")
    if section == "defaults":
        return replace(config, defaults=replace(config.defaults, gallery="small-spin"))
    if section == "dataset":
        return replace(config, dataset=replace(config.dataset, doc_char_cap=config.dataset.doc_char_cap + 1))
    if section == "variants":
        return replace(config, variants=replace(config.variants, a_r_fast=replace(config.variants.a_r_fast, rerank_model_id=config.variants.a_r_fast.rerank_model_id + "-x")))
    if section == "seed":
        return replace(config, seed=config.seed + 1)
    raise AssertionError(section)


@pytest.mark.parametrize("section", ["models", "defaults", "dataset", "seed"])
def test_a_replay_refuses_drift_in_each_section_a_run_depends_on(world: RunWorld, source: Path, section: str) -> None:
    modes = list(world.stubs.modes)
    with pytest.raises(ConfigError, match=f"differs.*{section}"):
        plan_replay(_drifted(world.config, section), source.name, fill_missing_rerank=False, make_clients=world.stubs.factory)
    assert world.stubs.modes == modes  # refused before any work


def _with_a_large(config: Config, model_id: str) -> Config:
    large = config.variants.a_large
    return replace(config, variants=replace(config.variants, a_large=replace(large, vlm=replace(large.vlm, model_id=model_id))))


def test_an_inactive_variant_that_differs_changes_no_result_of_a_replay_or_of_a_replay_of_it(world: RunWorld, source: Path) -> None:
    write_groups(world)
    write_run_prices(world.root)
    prices = load_prices(world.root / "prices.yaml")
    flags = Flags(allow_high_failure_rate=False, allow_degenerate=True)
    drifted = _with_a_large(world.config, "claude-opus-x")
    first = replay(world, source.name, config=drifted)[1].run_dir
    second = replay(world, first.name, config=world.config)[1].run_dir  # a replay of a replay, back at the original block
    for run_dir in (source, first, second):
        analyze(drifted, prices, run_dir.name, variability_run_id=None, flags=flags)
    for prefix in ("metrics", "comparison", "latency_comparison"):
        assert files(first, prefix).read_bytes() == files(source, prefix).read_bytes() == files(second, prefix).read_bytes(), prefix
    assert files(first, "result").read_bytes() == files(source, "result").read_bytes()
    for run_dir in (first, second):
        summary = json.loads((run_dir / "summary.json").read_text())
        assert "a-large" not in summary["manifest"]["models"]


def test_a_replay_ignores_a_variant_the_source_run_did_not_use(world: RunWorld, source: Path) -> None:
    drifted = _with_a_large(world.config, "claude-opus-x")
    plan = plan_replay(drifted, source.name, fill_missing_rerank=False, make_clients=world.stubs.factory)
    assert plan.source.variants == ()


def test_a_replay_refuses_a_drifted_active_variant_and_names_it(world: RunWorld) -> None:
    world.run(variants=("a+r-fast",))
    fast_world_source = world.only_run()
    with pytest.raises(ConfigError, match=r"variants\.a\+r-fast"):
        plan_replay(_drifted(world.config, "variants"), fast_world_source.name, fill_missing_rerank=False, make_clients=world.stubs.factory)
    ignored = _with_a_large(world.config, "claude-opus-x")  # the other variant is inactive in that run
    plan_replay(ignored, fast_world_source.name, fill_missing_rerank=False, make_clients=world.stubs.factory)


def test_a_replay_refuses_a_changed_prompt_and_names_every_refused_section(
    world: RunWorld, source: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("benchmark.replay.prompt_sha256_of", lambda config: "0" * 64)  # the prompt file itself is the repository's
    with pytest.raises(ConfigError, match="prompt"):
        plan_replay(world.config, source.name, fill_missing_rerank=False, make_clients=world.stubs.factory)
    with pytest.raises(ConfigError, match=r"models, seed.*prompt|models.*seed.*prompt"):
        plan_replay(replace(_drifted(world.config, "models"), seed=world.config.seed + 1), source.name, fill_missing_rerank=False, make_clients=world.stubs.factory)


# --- the indexes come from the source run, through the integrity check ---------------------------


def test_the_indexes_are_loaded_from_the_directories_the_run_recorded(world: RunWorld, source: Path) -> None:
    plan = plan_replay(world.config, source.name, fill_missing_rerank=False, make_clients=world.stubs.factory)
    recorded = run_config_of(source)["indexes"]
    assert plan.indexes.records == recorded and {record["index_id"].split("-")[0] for record in recorded} == {"text", "image"}
    moved = Path(recorded[0]["directory"])
    assert moved.is_dir()


@pytest.mark.parametrize("victim", ["index.faiss", "index_map.csv", "index_meta.json"])
def test_a_changed_index_file_fails_the_integrity_check(world: RunWorld, source: Path, victim: str) -> None:
    directory = Path(run_config_of(source)["indexes"][0]["directory"])
    with (directory / victim).open("ab") as handle:
        handle.write(b" ")
    with pytest.raises(IndexIntegrityError):
        plan_replay(world.config, source.name, fill_missing_rerank=False, make_clients=world.stubs.factory)
    assert world.runs == [source]


def test_a_query_without_a_recorded_vector_is_a_replay_input_error(world: RunWorld, source: Path) -> None:
    path = files(source, "query_vectors", "npz")
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name].copy() for name in data.files}
    arrays["image_vectors"][0, :] = np.nan  # a vector row without the q_error that would explain it
    np.savez(path, **arrays)
    with pytest.raises(ReplayInputError, match="no recorded image vector"):
        plan_replay(world.config, source.name, fill_missing_rerank=False, make_clients=world.stubs.factory)


def test_the_recorded_per_query_file_reads_back_with_the_schema(world: RunWorld, source: Path) -> None:
    result = replay(world, source.name)[1]
    rows = read_per_query_csv(files(result.run_dir, "per_query"), [])
    assert [row["query_id"] for row in rows] == world.run_order


# --- the house reproducibility test --------------------------------------------------------------


def write_groups(world: RunWorld) -> None:
    """Each query's group holds its own product and the next one, so systems can hit by rank and miss otherwise."""
    rows = []
    for index, query_id in enumerate(world.measured + world.smoke):
        for offset in (0, 1):
            rows.append({"group_id": f"G-{query_id}", "product_id": f"P{(index + offset) % N_PRODUCTS:03d}@amazon.com"})
    write_groups_csv(rows, world.prepared)


def test_replay_of_an_unchanged_run_reproduces_its_metrics_and_comparison_files_byte_for_byte(world: RunWorld, source: Path) -> None:
    write_groups(world)
    write_run_prices(world.root)
    prices = load_prices(world.root / "prices.yaml")
    flags = Flags(allow_high_failure_rate=False, allow_degenerate=True)
    replayed = replay(world, source.name)[1].run_dir
    for run_dir in (source, replayed):
        analyze(world.config, prices, run_dir.name, variability_run_id=None, flags=flags)
    for prefix in ("metrics", "comparison", "latency_comparison"):
        assert files(replayed, prefix).read_bytes() == files(source, prefix).read_bytes(), prefix
    metrics = read_csv_rows(files(replayed, "metrics"))
    assert {row["variant"] for row in metrics} == {"A", "A+R", "B", "C"} and len(metrics) == 24
    assert {row["hit@1"] for row in metrics} == {"0", "1"}  # a run with hits and misses: the comparison is not vacuous
    summary = json.loads((replayed / "summary.json").read_text())
    assert summary["replay_of"] == source.name and summary["flags"]["is_replay"] is True


def test_a_replay_of_a_resumed_run_copies_its_calls_line_for_line_in_the_source_order(world: RunWorld) -> None:
    world.stubs.act_on(world.run_order[3], "kill")
    with pytest.raises(Killed):
        world.run()
    world.stubs.plan.clear()
    source_run = world.only_run()
    world.resume(source_run.name)  # session 1 warms up again, after session 0's three measured queries
    source_calls = files(source_run, "calls", "jsonl").read_text().splitlines()
    phases = [json.loads(line)["phase"] for line in source_calls]
    first_measured = phases.index("measured")
    assert "warmup" in phases[first_measured:], "the source must interleave warm-up and measured calls"
    for config in (world.config, with_search(world.config, top_k=3)):  # unchanged, and a changed top set without fill-in
        result = replay(world, source_run.name, config=config)[1]
        assert files(result.run_dir, "calls", "jsonl").read_text().splitlines() == source_calls


# --- a replay's own calls versus the copied ones (DESIGN.md §5.9) --------------------------------


class VariedCaptioner(StubCaptioner):
    """A VLM stub whose caption names the query, so every query has rerank pairs of its own."""

    def caption(self, image_bytes: bytes) -> Caption:
        self.caption_to_return = Caption(
            f"a chair as {image_bytes.decode()}", False, False, "stop", input_tokens=1200, output_tokens=40, image_tokens=1100
        )
        return super().caption(image_bytes)


@pytest.fixture
def filled(world: RunWorld) -> tuple[RunWorld, Path, ReplayResult]:
    """A source run at ``top_k = 5`` with a caption per query, and its replay with a live fill-in for every query."""
    world.stubs.captioner = VariedCaptioner(world.stubs.events)
    world.run(config=with_search(world.config, top_k=5))
    source_run = world.only_run()
    return world, source_run, replay(world, source_run.name, fill=True)[1]


def test_the_copied_calls_are_the_source_file_byte_for_byte_and_progress_holds_only_own_calls(
    filled: tuple[RunWorld, Path, ReplayResult],
) -> None:
    _, source_run, first = filled
    source_bytes = files(source_run, "calls", "jsonl").read_bytes()
    new_bytes = files(first.run_dir, "calls", "jsonl").read_bytes()
    assert new_bytes.startswith(source_bytes) and first.n_fill_requests == 6  # one live request per query: 6 captions
    own = new_bytes[len(source_bytes) :].decode().splitlines()
    assert [json.loads(line)["phase"] for line in own] == ["replay_fill"] * 6
    diagnostics = run_config_of(first.run_dir)["diagnostics"]
    assert diagnostics["n_copied_calls"] == len(source_bytes.splitlines())
    progress = read_jsonl(first.run_dir / "progress.jsonl")
    assert [call for line in progress for call in line["calls"]] == [json.loads(line) for line in own]


def test_a_replay_of_a_filled_replay_copies_its_file_and_reports_no_activity_of_its_own(
    filled: tuple[RunWorld, Path, ReplayResult],
) -> None:
    world, _, first = filled
    first_bytes = files(first.run_dir, "calls", "jsonl").read_bytes()
    second = replay(world, first.run_id)[1]
    assert files(second.run_dir, "calls", "jsonl").read_bytes() == first_bytes  # the fill-in lines are copied, not redone
    diagnostics = run_config_of(second.run_dir)["diagnostics"]
    assert diagnostics["n_copied_calls"] == len(first_bytes.splitlines()) and second.n_fill_requests == 0
    assert (diagnostics["cache"], diagnostics["connections"], diagnostics["retries"], diagnostics["warmup_calls"]) == ({}, {}, 0, 0)


def test_a_replays_own_diagnostics_count_its_fill_in_calls_only(filled: tuple[RunWorld, Path, ReplayResult]) -> None:
    diagnostics = run_config_of(filled[2].run_dir)["diagnostics"]
    assert diagnostics["cache"] == {PRO_NAMESPACE: {"hits": 0, "misses": 18}} and diagnostics["warmup_calls"] == 0


def test_the_shares_of_a_replayed_source_come_from_the_calls_that_made_them(filled: tuple[RunWorld, Path, ReplayResult]) -> None:
    world, _, first = filled
    shares = _source_shares(load_source(world.config, first.run_id))
    assert set(shares.values()) == {16.0}  # r_billed 80 over the original 5 slots, not over a fill-in call's 3


def test_a_replay_of_a_replay_prices_kept_slots_at_the_original_share(filled: tuple[RunWorld, Path, ReplayResult]) -> None:
    world, _, first = filled
    smaller = replay(world, first.run_id, config=with_search(world.config, top_k=3))[1]  # no new documents: all kept
    assert {row["r_billed"] for row in per_query(smaller.run_dir)} == {"48.0"}  # 3 kept slots at 16.0


# --- the v2.8.52 and v2.8.56 rules ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("what", "change"),
    [("gallery", {"gallery": "small-mvr"}), ("dimension", {"embedding_dimension": 99}), ("model_id", None)],
)
def test_an_index_whose_meta_disagrees_with_the_run_is_an_integrity_error(
    world: RunWorld, source: Path, what: str, change: dict[str, Any] | None
) -> None:
    loaded = load_source(world.config, source.name)
    stored = {**loaded.stored, **(change or {})}
    if change is None:
        stored["config"] = {**stored["config"], "models": {**stored["config"]["models"], "embed": {**stored["config"]["models"]["embed"], "model_id": "other"}}}
    with pytest.raises(IndexIntegrityError, match=what):
        _load_recorded_indexes(dataclasses.replace(loaded, stored=stored))


def test_a_run_must_record_exactly_one_text_and_one_image_index(world: RunWorld, source: Path) -> None:
    loaded = load_source(world.config, source.name)
    records = loaded.stored["indexes"]
    with pytest.raises(IndexIntegrityError, match="no image index"):
        _load_recorded_indexes(dataclasses.replace(loaded, stored={**loaded.stored, "indexes": records[:1]}))
    with pytest.raises(IndexIntegrityError, match="two text indexes"):
        _load_recorded_indexes(dataclasses.replace(loaded, stored={**loaded.stored, "indexes": [records[0], records[0]]}))


def test_a_search_only_change_replays(world: RunWorld, source: Path) -> None:
    plan = plan_replay(with_search(world.config, top_k=3), source.name, fill_missing_rerank=False, make_clients=world.stubs.factory)
    assert plan.source.run_id == source.name


def test_the_rerank_guard_is_checked_before_a_fill_in_and_only_then(top5: tuple[RunWorld, Path]) -> None:
    world, source_run = top5
    meta_path = world.prepared / "prepare_meta.json"
    meta = json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps({**meta, "max_doc_text_bytes": 10**9}))
    requests = len(world.stubs.pro.sent)
    plan_replay(world.config, source_run.name, fill_missing_rerank=False, make_clients=world.stubs.factory)  # read_only: no guard
    with pytest.raises(ConfigError, match="max_tokens_per_doc"):
        plan_replay(world.config, source_run.name, fill_missing_rerank=True, make_clients=world.stubs.factory)
    assert len(world.stubs.pro.sent) == requests


def test_two_replays_in_the_same_second_refuse_cleanly_while_the_first_still_writes(world: RunWorld, source: Path) -> None:
    from datetime import UTC, datetime

    from benchmark.common.timestamps import timestamp_of
    from benchmark.replay import TEMP_PREFIX

    moment = datetime(2030, 1, 1, tzinfo=UTC)
    plan = plan_replay(world.config, source.name, fill_missing_rerank=False, make_clients=world.stubs.factory)
    other = world.config.paths.runs_dir / f"{TEMP_PREFIX}{timestamp_of(moment)}"
    other.mkdir()  # the other replay's temporary directory
    with pytest.raises(ConfigError, match="same second"):
        execute_replay(plan, make_clients=world.stubs.factory, now=lambda: moment, environment=environment)
    assert world.runs == [other, source]  # nothing else was written


def test_a_replay_cannot_take_the_run_id_of_an_existing_run(world: RunWorld, source: Path) -> None:
    plan = plan_replay(world.config, source.name, fill_missing_rerank=False, make_clients=world.stubs.factory)
    with pytest.raises(ConfigError, match="already exists"):
        execute_replay(plan, make_clients=world.stubs.factory, now=world.clock, environment=environment)  # the source's own second
    assert world.runs == [source] and not leftovers(world)


def test_a_whole_request_with_the_wrong_number_of_scores_aborts_like_a_failed_call(tmp_path: Path) -> None:
    stubs = WholeStubs()
    world = build_run_world(tmp_path, stubs=stubs)
    whole = with_rerank(world.config, pointwise_cache=False)
    world.run(config=with_search(whole, top_k=5))
    stubs.pro.short = True
    with pytest.raises(ReplayFillError, match="scores"):
        replay(world, world.only_run().name, config=whole, fill=True, stubs=stubs)
    assert len(world.runs) == 1 and not leftovers(world)


def _job(n_documents: int, n_kept: int, report: Any = None) -> _RerankJob:
    ids = [f"P{i}" for i in range(n_documents)]
    return _RerankJob(
        system="A+R", prefix="r_", query_id="q", caption="c", doc_ids=ids, kept={doc: 0.5 for doc in ids[:n_kept]},
        send_ids=ids[n_kept:], source_share=2.0, whole_request=False, report=report,
    )  # fmt: skip


def test_the_kept_slots_of_more_than_a_hundred_documents_cost_one_unit_per_started_block() -> None:
    assert _billed(_job(150, 150), "search_units") == 2.0 and _billed(_job(100, 100), "search_units") == 1.0
    assert _billed(_job(101, 101), "search_units") == 2.0
    assert _billed(_job(150, 150), "tokens") == 300.0  # 150 kept slots at the source share of 2.0
    with pytest.raises(ValueError, match="unknown billing unit"):
        _billed(_job(3, 3), "documents")


def test_an_a_large_replay_recomputes_its_search_and_carries_its_failures(world: RunWorld) -> None:
    refused, failed = world.run_order[:2]
    world.stubs.large.plan[query_image(refused)] = {"refuse"}
    world.stubs.large.plan[query_image(failed)] = {"fail"}
    world.run(variants=("a-large",))
    source_run = world.only_run()
    result = replay(world, source_run.name, config=with_search(world.config, top_k=3))[1]
    old, new = rankings(source_run)["a-large"], rankings(result.run_dir)["a-large"]
    assert refused not in new and failed not in new and set(new) == set(old) and len(new) == 4
    assert all(new[query_id] == old[query_id][:3] for query_id in new)  # searched again, cut at 3
    rows = {row["query_id"]: row for row in per_query(result.run_dir)}
    old_rows = {row["query_id"]: row for row in per_query(source_run)}
    assert (rows[refused]["v_a_large_refused"], rows[failed]["v_a_large_error"]) == ("true", "http_503")
    for query_id in (refused, failed):  # every a-large column of a failed or refused stage is the source's, as it was
        assert {k: v for k, v in rows[query_id].items() if k.startswith("v_a_large_")} == {
            k: v for k, v in old_rows[query_id].items() if k.startswith("v_a_large_")
        }


def test_a_source_calls_file_without_a_final_newline_is_not_copied(world: RunWorld, source: Path) -> None:
    calls = files(source, "calls", "jsonl")
    calls.write_bytes(calls.read_bytes().rstrip(b"\n"))
    with pytest.raises(ProgressLogError, match="newline"):
        replay(world, source.name)
    assert world.runs == [source] and not leftovers(world)


# --- open-weight variants ------------------------------------------------------------------------


@pytest.fixture
def gpu_world(tmp_path: Path) -> RunWorld:
    return build_run_world(tmp_path, variant_indexes=("b-dinov2", "b-siglip2"))


@pytest.fixture
def gpu_source(gpu_world: RunWorld) -> Path:
    gpu_world.run(variants=("b-dinov2", "b-siglip2"))
    return gpu_world.only_run()


def test_a_replay_recomputes_a_variants_ranking_from_its_recorded_vector_and_copies_its_timings(gpu_world: RunWorld, gpu_source: Path) -> None:
    _, result = replay(gpu_world, gpu_source.name)
    for system in ("b-dinov2", "b-siglip2"):
        assert rankings(result.run_dir)[system] == rankings(gpu_source)[system]
    before, after = per_query(gpu_source), per_query(result.run_dir)
    assert len(before) == len(after) == 6
    for old, new in zip(before, after, strict=True):
        for column in old:
            if column.startswith(("v_b_dinov2_", "v_b_siglip2_")) or column == "pipeline_order":
                assert old[column] == new[column], column  # timings, usage, k_final and n_images_kept are the same text
    config = run_config_of(result.run_dir)
    assert config["variants"] == ["b-dinov2", "b-siglip2"] and config["resolved_models"] == run_config_of(gpu_source)["resolved_models"]
    assert [record["index_id"] for record in config["indexes"]] == [record["index_id"] for record in run_config_of(gpu_source)["indexes"]]
    with np.load(files(result.run_dir, "query_vectors", "npz"), allow_pickle=False) as new, np.load(files(gpu_source, "query_vectors", "npz"), allow_pickle=False) as old:
        for name in ("image_vectors__b-dinov2", "image_vectors__b-siglip2"):
            assert np.array_equal(new[name], old[name])


def test_a_replay_refuses_an_index_of_another_device_than_the_run_recorded(gpu_world: RunWorld, gpu_source: Path) -> None:
    (path,) = gpu_source.glob("run_config_*.json")
    stored = run_config_of(gpu_source)["resolved_models"]
    stored["b-dinov2"]["device"] = "mps"
    update_run_config(gpu_source, path.stem.removeprefix("run_config_"), {"resolved_models": stored})
    with pytest.raises(IndexIntegrityError, match="device"):
        plan_replay(gpu_world.config, gpu_source.name, fill_missing_rerank=False, make_clients=gpu_world.stubs.factory)


def test_a_replay_makes_no_gpu_call_and_loads_no_model(gpu_world: RunWorld, gpu_source: Path) -> None:
    calls_before = list(gpu_world.loader.calls or [])
    plan, result = replay(gpu_world, gpu_source.name)
    assert calls_before == ["b-dinov2", "b-siglip2"]  # loaded once, by the source run
    assert gpu_world.loader.calls == calls_before  # a replay loads none: it never recomputes <cfg8>
    assert set(plan.indexes.variants) == {"b-dinov2", "b-siglip2"}
    assert [row["call"] for row in read_jsonl(files(result.run_dir, "calls", "jsonl"))].count("local_embed") == len(
        [row for row in read_jsonl(files(gpu_source, "calls", "jsonl")) if row["call"] == "local_embed"]
    )  # the source's calls are copied, none is added


def test_a_replay_with_a_changed_variant_search_recomputes_the_ranking_and_k_final(gpu_world: RunWorld, gpu_source: Path) -> None:
    changed = with_search(gpu_world.config, top_k=3)
    _, result = replay(gpu_world, gpu_source.name, config=changed)
    ranked = rankings(result.run_dir)["b-dinov2"]
    assert all(len(docs) == 3 for docs in ranked.values())
    assert {tuple(docs) for docs in ranked.values()} and per_query(result.run_dir)[0]["v_b_dinov2_k_final"] != ""


def test_a_failed_variant_query_keeps_its_outcome_and_an_empty_ranking(gpu_world: RunWorld, gpu_source: Path) -> None:
    (path,) = gpu_source.glob("progress.jsonl")
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    first = next(line for line in lines if line["record"] is not None)
    first["record"]["v_b_dinov2_error"] = "local_error"
    first["record"].update(v_b_dinov2_ms_embed=None, v_b_dinov2_k_final=None, v_b_dinov2_n_images_kept=None)
    first["rankings"]["b-dinov2"] = []
    first["vectors"]["image__b-dinov2"] = None
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    from benchmark.runner import materialize

    materialize(gpu_source)
    _, result = replay(gpu_world, gpu_source.name)
    failed = next(row for row in per_query(result.run_dir) if row["query_id"] == first["query_id"])
    assert failed["v_b_dinov2_error"] == "local_error" and failed["v_b_dinov2_k_final"] == ""
    assert first["query_id"] not in rankings(result.run_dir)["b-dinov2"]


def test_a_variant_index_that_changed_since_the_run_fails_the_integrity_check(gpu_world: RunWorld, gpu_source: Path) -> None:
    record = next(r for r in run_config_of(gpu_source)["indexes"] if "dinov2" in r["index_id"])
    with (Path(record["directory"]) / "index.faiss").open("ab") as handle:
        handle.write(b" ")
    with pytest.raises(IndexIntegrityError):
        plan_replay(gpu_world.config, gpu_source.name, fill_missing_rerank=False, make_clients=gpu_world.stubs.factory)


def test_a_recorded_variant_index_for_another_model_than_the_run_used_is_refused(gpu_world: RunWorld, gpu_source: Path) -> None:
    (path,) = gpu_source.glob("run_config_*.json")
    stored = json.loads(path.read_text())
    stored["resolved_models"]["b-dinov2"]["revision"] = "f" * 40
    path.write_text(json.dumps(stored))
    with pytest.raises(IndexIntegrityError, match="revision"):
        plan_replay(gpu_world.config, gpu_source.name, fill_missing_rerank=False, make_clients=gpu_world.stubs.factory)


def test_a_run_recording_a_variant_without_its_index_is_refused(gpu_world: RunWorld, gpu_source: Path) -> None:
    (path,) = gpu_source.glob("run_config_*.json")
    stored = json.loads(path.read_text())
    stored["indexes"] = [record for record in stored["indexes"] if "siglip2" not in record["index_id"]]
    path.write_text(json.dumps(stored))
    with pytest.raises(IndexIntegrityError, match="b-siglip2"):
        plan_replay(gpu_world.config, gpu_source.name, fill_missing_rerank=False, make_clients=gpu_world.stubs.factory)


def test_analyze_reads_a_variant_run_and_its_replay_alike(gpu_world: RunWorld, gpu_source: Path) -> None:
    """Analysis of a run with open-weight variants: GPU cost from the usage columns and the index metadata, no tokens."""
    write_groups(gpu_world)
    write_run_prices(gpu_world.root, GPU_RUN_PRICES)
    prices = load_prices(gpu_world.root / "prices.yaml")
    flags = Flags(allow_high_failure_rate=False, allow_degenerate=True)
    replayed = replay(gpu_world, gpu_source.name)[1].run_dir
    for run_dir in (gpu_source, replayed):
        analyze(gpu_world.config, prices, run_dir.name, variability_run_id=None, flags=flags)
    for prefix in ("metrics", "comparison"):
        assert files(replayed, prefix).read_bytes() == files(gpu_source, prefix).read_bytes(), prefix
    summary = json.loads((replayed / "summary.json").read_text())
    block = summary["systems"]["b-dinov2"]["cost_per_1000_usd"]
    assert block["gpu_range"]["lower_bound"]["value"] > 0 and summary["systems"]["b-dinov2"]["token_means"] == {}
    assert {row["variant"] for row in read_csv_rows(files(replayed, "metrics"))} >= {"A", "B", "b-dinov2", "b-siglip2"}
    indexing = summary["indexing_cost"]["image__b-dinov2"]
    assert indexing["paid"]["gpu_seconds"] > 0 and indexing["paid"]["tokens"] is None
