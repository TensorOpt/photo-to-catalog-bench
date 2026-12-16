"""The measured live pass and its materialisation (DESIGN.md §5.3, §5.6, §5.7, §9.4 `run`, §10.4)."""

from __future__ import annotations

import csv
import inspect
import json
import logging
import os
import shutil
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pytest

from benchmark import runner
from benchmark.common.cache import CacheMode, DiskCache
from benchmark.common.determinism import derive_rng
from benchmark.config import ConfigError
from benchmark.datasets.prepared import PreparedDataError
from benchmark.index import IndexIntegrityError
from benchmark.io_csv import CALL_KEYS, per_query_header
from benchmark.runner import (
    ProxyCacheHitError,
    execute,
    materialize,
    plan_resume,
    plan_run,
    read_progress,
)
from tests.unit.index_world import build_prepared, product_id
from tests.unit.pipelines_world import provider_error
from tests.unit.runner_world import (
    LARGE_MODEL,
    N_PRODUCTS,
    Killed,
    RunWorld,
    artifact_names,
    build_run_world,
    doc_text,
    query_image,
    read_csv_rows,
    read_jsonl,
    run_config_of,
)

N_CALLS = 4  # vlm, embed_text, rerank, embed_image of one query without variants


@pytest.fixture
def world(tmp_path: Path) -> RunWorld:
    return build_run_world(tmp_path)


# --- the pass, end to end ------------------------------------------------------------------------


def test_a_clean_run_writes_every_artifact_and_reports_success(world: RunWorld) -> None:
    result = world.run()
    run_dir = world.only_run()
    assert run_dir == result.run_dir and run_dir.name == result.run_id == "20261214T102229Z"
    assert artifact_names(run_dir) == {"run_config", "progress.jsonl", "per_query", "result", "calls", "query_vectors"}
    assert result.n_queries == 6 and result.exit_code == 0 and result.exceeded == ()
    assert dict(result.failure_rates) == {"A": 0.0, "A+R": 0.0, "B": 0.0, "C": 0.0}
    assert not [p for p in run_dir.iterdir() if p.name.startswith(".")]  # no temporary file is left behind


def test_the_runner_owns_the_ground_truth_columns_and_pipelines_never_see_them(world: RunWorld) -> None:
    world.run()
    rows = read_csv_rows(next(world.only_run().glob("per_query_*.csv")))
    assert [row["query_id"] for row in rows] == world.run_order
    first = rows[0]
    position = world.measured.index(first["query_id"])  # the stand-in query CSV derives product and size from it
    assert (first["group_id"], first["product_id"]) == (f"G-{first['query_id']}", product_id(position % N_PRODUCTS))
    assert (first["view_id"], first["frame_index"]) == ("v1", "")
    assert (first["query_bytes"], first["query_width"], first["query_height"]) == (
        str(len(query_image(first["query_id"]))), str(640 + position), "480",
    )  # fmt: skip
    assert {row["session"] for row in rows} == {"0"}
    # a pipeline got the bytes of the materialised query and nothing else: the stub only ever sees image bytes
    assert set(world.stubs.captioner.sent) == {query_image(q) for q in [*world.warmup, *world.run_order]}


def test_a_spin_run_has_a_frame_and_no_view_and_takes_its_warmup_from_the_mvr_queries(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, with_spin=True)
    world.run(query_set="spin")
    rows = read_csv_rows(next(world.only_run().glob("per_query_*.csv")))
    assert all(row["view_id"] == "" and row["frame_index"] == "6" for row in rows)
    assert all(row["query_id"].startswith("spin-") for row in rows)
    warm_ups = {call["query_id"] for call in read_jsonl(next(world.only_run().glob("calls_*.jsonl"))) if call["phase"] == "warmup"}
    assert warm_ups == set(world.warmup)
    assert run_config_of(world.only_run())["query_set"] == "spin"


def test_a_customer_run_has_no_view_and_no_frame_and_takes_its_warmup_from_the_mvr_queries(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, with_customer=True)
    world.run(query_set="customer")
    rows = read_csv_rows(next(world.only_run().glob("per_query_*.csv")))
    assert all(row["view_id"] == "" and row["frame_index"] == "" for row in rows)
    assert sorted(row["query_id"] for row in rows) == sorted(f"customer-{i:016x}" for i in range(6))
    warm_ups = {call["query_id"] for call in read_jsonl(next(world.only_run().glob("calls_*.jsonl"))) if call["phase"] == "warmup"}
    assert warm_ups == set(world.warmup)
    config = run_config_of(world.only_run())
    assert (config["query_set"], config["gallery"], config["run_mode"]) == ("customer", "full", "measured")


def test_per_query_rows_and_header_follow_the_schema_and_the_stub_records(world: RunWorld) -> None:
    world.run()
    path = next(world.only_run().glob("per_query_*.csv"))
    with path.open(newline="", encoding="utf-8") as handle:
        assert next(csv.reader(handle)) == list(per_query_header(()))
    row = read_csv_rows(path)[0]
    assert row["a_caption"] == "a red wooden chair" and row["a_vlm_attempts"] == "1" and row["a_error"] == ""
    assert row["a_refused"] == "false" and row["a_caption_truncated"] == "false"
    assert row["a_vlm_input_tokens"] == "1200" and row["a_embed_tokens"] == "11.0"
    search = float(row["a_ms_search"])  # the one local timing; the API stages are the connector's
    assert (float(row["a_ms_caption"]), float(row["a_ms_embed"])) == (900.0, 40.0)
    assert float(row["a_ms_total"]) == pytest.approx(940.0 + search) and float(row["r_ms_total"]) == pytest.approx(1240.0 + search)
    assert row["q_embed_tokens"] == "1030.0" and row["q_attempts"] == "1"
    assert set(row["pipeline_order"].split(">")) == {"caption", "image"} and row["search_order"] in ("B>C", "C>B")
    assert row["rerank_order"] == ""  # a+r-fast is not active


def test_result_csv_holds_the_ranked_lists_of_every_system(world: RunWorld) -> None:
    world.run()
    rows = read_csv_rows(next(world.only_run().glob("result_*.csv")))
    assert {row["variant"] for row in rows} == {"A", "A+R", "B", "C"}
    first = [row for row in rows if row["query_id"] == world.run_order[0] and row["variant"] == "A"]
    assert [row["position"] for row in first] == [str(i) for i in range(1, N_PRODUCTS + 1)]
    reranked = [row["product_id"] for row in rows if row["query_id"] == world.run_order[0] and row["variant"] == "A+R"]
    assert sorted(reranked) == sorted(row["product_id"] for row in first)  # A+R only reorders A's list


def test_calls_hold_every_call_with_the_phase_system_and_model(world: RunWorld) -> None:
    world.run()
    calls = read_jsonl(next(world.only_run().glob("calls_*.jsonl")))
    assert len(calls) == (3 + 6) * N_CALLS and all(set(call) == CALL_KEYS for call in calls)
    assert [call["phase"] for call in calls[: 3 * N_CALLS]] == ["warmup"] * (3 * N_CALLS)  # warm-up first, as it ran
    assert {call["phase"] for call in calls[3 * N_CALLS :]} == {"measured"}
    by_kind = {(call["call"], call["system"]): call for call in calls if call["query_id"] == world.run_order[0]}
    assert set(by_kind) == {("vlm", "A"), ("embed_text", "A"), ("rerank", "A+R"), ("embed_image", "B+C")}
    assert by_kind["vlm", "A"]["model_id"] == "vlm-stub" and by_kind["vlm", "A"]["pipeline"] == "caption"
    assert by_kind["embed_image", "B+C"]["pipeline"] == "image"
    assert by_kind["rerank", "A+R"]["model_id"] == "rerank-v5.0-pro" and by_kind["rerank", "A+R"]["n_items_total"] == N_PRODUCTS
    vlm = by_kind["vlm", "A"]
    assert (vlm["attempts"], vlm["ms"], vlm["ms_incl_retries"], vlm["session"]) == (1, 900.0, 900.0, 0)
    assert vlm["cache_namespace"] == "vlm/vlm-stub" and len(vlm["cache_keys"]) == 1 and vlm["local_cache_hit"] is False
    assert vlm["refused"] is False and vlm["caption_truncated"] is False and vlm["usage"] is None
    assert by_kind["embed_text", "A"]["refused"] is None and by_kind["embed_text", "A"]["usage"] == {"input_tokens": 11}


def test_query_vectors_load_without_pickle_and_are_aligned_unit_vectors(world: RunWorld) -> None:
    world.run()
    with np.load(next(world.only_run().glob("query_vectors_*.npz")), allow_pickle=False) as loaded:
        assert sorted(loaded.files) == ["caption_vectors", "image_vectors", "query_ids"]
        assert loaded["query_ids"].tolist() == world.run_order
        for name in ("caption_vectors", "image_vectors"):
            assert loaded[name].shape == (6, 4) and loaded[name].dtype == np.float32
            assert np.allclose(np.linalg.norm(loaded[name], axis=1), 1.0, rtol=0.0, atol=1e-6)


def test_variants_add_their_columns_calls_rankings_and_vector_arrays(world: RunWorld) -> None:
    result = world.run(variants=("a+r-fast", "a-large"))
    run_dir = result.run_dir
    path = next(run_dir.glob("per_query_*.csv"))
    with path.open(newline="", encoding="utf-8") as handle:
        assert next(csv.reader(handle)) == list(per_query_header(("a-large", "a+r-fast")))
    rows = read_csv_rows(path)
    assert rows[0]["v_a_large_caption"] == "a red wooden chair" and rows[0]["v_a_r_fast_attempts"] == "1"
    assert rows[0]["rerank_order"] in ("pro>fast", "fast>pro") and set(rows[0]["pipeline_order"].split(">")) == {"caption", "image", "a-large"}
    calls = read_jsonl(next(run_dir.glob("calls_*.jsonl")))
    own = {(c["pipeline"], c["system"], c["call"], c["model_id"]) for c in calls if c["query_id"] == world.run_order[0]}
    assert own == {
        ("caption", "A", "vlm", "vlm-stub"), ("caption", "A", "embed_text", "embed-v5.0-pro"),
        ("caption", "A+R", "rerank", "rerank-v5.0-pro"), ("caption", "a+r-fast", "rerank", "rerank-v5.0-fast"),
        ("image", "B+C", "embed_image", "embed-v5.0-pro"), ("a-large", "a-large", "vlm", LARGE_MODEL),
        ("a-large", "a-large", "embed_text", "embed-v5.0-pro"),
    }  # fmt: skip
    assert {row["variant"] for row in read_csv_rows(next(run_dir.glob("result_*.csv")))} == {"A", "A+R", "B", "C", "a-large", "a+r-fast"}
    with np.load(next(run_dir.glob("query_vectors_*.npz")), allow_pickle=False) as loaded:
        assert sorted(loaded.files) == ["caption_vectors", "caption_vectors__a-large", "image_vectors", "query_ids"]
    assert run_config_of(run_dir)["variants"] == ["a-large", "a+r-fast"]


def test_the_variant_flag_order_changes_nothing(tmp_path: Path) -> None:
    def untimed(run_dir: Path, pattern: str) -> list[dict[str, str]]:
        rows = read_csv_rows(next(run_dir.glob(pattern)))
        return [{k: v for k, v in row.items() if "_ms_" not in k} for row in rows]

    one = build_run_world(tmp_path / "a").run(variants=("a+r-fast", "a-large")).run_dir
    two = build_run_world(tmp_path / "b").run(variants=("a-large", "a+r-fast")).run_dir
    assert untimed(one, "per_query_*.csv") == untimed(two, "per_query_*.csv") != []
    assert untimed(one, "result_*.csv") == untimed(two, "result_*.csv")


# --- the run config ------------------------------------------------------------------------------


def test_the_run_config_records_the_run_and_ends_materialised_with_diagnostics(world: RunWorld) -> None:
    world.run(variants=("a+r-fast",))
    config = run_config_of(world.only_run())
    assert config["run_id"] == "20261214T102229Z" and config["run_mode"] == "measured" and config["is_smoke"] is False
    assert config["materialized"] is True and (config["query_set"], config["gallery"]) == ("mvr", "full")
    assert config["variants"] == ["a+r-fast"] and config["resolved_models"] == {}
    assert config["cache"] == {"file": str(world.config.paths.cache_file), "mode": "write_only"}
    assert config["faiss_threads"] == 1 and config["embedding_dimension"] == 4 and config["rerank_billing_unit"] == "tokens"
    assert config["seed"] == world.config.seed and config["replay_of"] is None and config["variability_of"] is None
    assert config["estimate_eligible"] is None and config["git_commit"] == "0123abcd" and config["gpu"] is None
    assert config["host"] == {"platform": "test-os", "machine": "x86_64"} and config["library_versions"]["numpy"] == "1"
    assert config["prompt"]["file"].endswith("prompts/caption_v1.txt") and len(config["prompt"]["sha256"]) == 64
    assert config["dataset_checksums"] == {"abo-listings.tar": "f" * 64} and len(config["query_set_sha256"]) == 64
    assert {index["index_id"].split("-")[0] for index in config["indexes"]} == {"text", "image"}
    for index in config["indexes"]:
        assert Path(index["directory"]).name == index["index_id"] and len(index["index_meta_sha256"]) == 64
    assert config["config"]["models"]["vlm"]["api_key"] == "${VLM_API_KEY}"  # secrets are names, never values


RUN_CONFIG_KEYS = {
    "run_id", "run_mode", "is_smoke", "materialized", "query_set", "gallery", "variants", "config", "resolved_models",
    "prompt", "embedding_dimension", "rerank_billing_unit", "indexes", "dataset_checksums", "query_set_sha256", "seed",
    "faiss_threads", "cache", "git_commit", "host", "gpu", "library_versions", "replay_of", "variability_of",
    "estimate_eligible",
}  # fmt: skip


def test_the_run_config_has_exactly_the_keys_of_the_design_and_diagnostics_only_after_materialisation(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_measured=3, n_warmup=1)
    world.stubs.act_on(world.run_order[1], "kill")
    with pytest.raises(Killed):
        world.run()
    started = run_config_of(world.only_run())
    assert set(started) == RUN_CONFIG_KEYS and started["materialized"] is False
    assert started["seed"] == world.config.seed and set(started["config"]) >= {"models", "variants", "search"}
    assert "models" not in started and started["variants"] == []
    materialize(world.only_run())
    done = run_config_of(world.only_run())
    assert set(done) == RUN_CONFIG_KEYS | {"diagnostics"} and done["materialized"] is True
    assert {key: value for key, value in done.items() if key not in ("materialized", "diagnostics")} == {
        key: value for key, value in started.items() if key != "materialized"
    }


def test_the_run_config_exists_before_the_first_call_and_is_not_materialised_yet(world: RunWorld) -> None:
    seen: list[tuple[set[str], bool]] = []
    original = world.stubs.captioner.caption

    def spy(image_bytes: bytes) -> Any:
        run_dir = world.only_run()
        seen.append((artifact_names(run_dir), run_config_of(run_dir)["materialized"]))
        return original(image_bytes)

    world.stubs.captioner.caption = spy  # type: ignore[method-assign]
    world.run()
    assert seen and all(names <= {"run_config", "progress.jsonl"} and not materialised for names, materialised in seen)
    assert {"run_config"} <= seen[0][0]


def test_diagnostics_count_queries_failures_refusals_retries_connections_cache_and_sessions(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_measured=6, n_warmup=1)
    world.stubs.act_on(world.run_order[0], "fail")  # A fails after 4 attempts: 3 retries
    world.stubs.act_on(world.run_order[1], "fail_image")  # B and C fail after 4 attempts: 3 retries
    world.stubs.act_on(world.run_order[2], "refuse")
    world.stubs.act_on(world.run_order[3], "retry")  # one retry
    world.stubs.act_on(world.run_order[4], "fresh")  # a fresh connection for the VLM and the image embedding
    world.run()
    diagnostics = run_config_of(world.only_run())["diagnostics"]
    assert (diagnostics["n_queries"], diagnostics["failures"], diagnostics["refusals"], diagnostics["retries"]) == (6, 2, 1, 7)
    assert diagnostics["warmup_calls"] == N_CALLS
    # 7 queries make 7 VLM calls (one failed, no connection) and 28 - 7 = 21 Cohere calls (one failed, one skipped)
    assert diagnostics["connections"] == {
        "vlm.example.test": {"fresh": 1, "reused": 5},  # the failed call had no connection to count
        "api.cohere.com": {"fresh": 1, "reused": 15},  # 5 text embeddings, 5 reranks and 6 image embeddings
    }  # fmt: skip
    cache = diagnostics["cache"]
    assert cache["vlm/vlm-stub"]["hits"] == 0 and cache["embed_image/embed-v5.0-pro"]["hits"] == 0
    assert cache["embed_text/embed-v5.0-pro"] == {"hits": 0, "misses": 5}  # not for the failed or the refused caption
    assert cache["rerank/rerank-v5.0-pro"] == {"hits": 0, "misses": 5 * N_PRODUCTS}
    assert diagnostics["sessions"] == [{"session": 0, "started_at": "2026-12-14T10:22:29Z", "ended_at": "2026-12-14T10:22:29Z"}]


def test_session_times_are_the_first_and_last_progress_stamp_warmup_included(world: RunWorld) -> None:
    original = world.stubs.captioner.caption

    def advancing(image_bytes: bytes) -> Any:
        world.clock.advance(5)
        return original(image_bytes)

    world.stubs.captioner.caption = advancing  # type: ignore[method-assign]
    world.run()
    run_dir = world.only_run()
    stamps = [line["completed_at"] for line in read_jsonl(run_dir / "progress.jsonl")]
    assert stamps == sorted(stamps) and len(set(stamps)) == len(stamps) == 9
    (session,) = run_config_of(run_dir)["diagnostics"]["sessions"]
    assert session == {"session": 0, "started_at": stamps[0], "ended_at": stamps[-1]}
    assert stamps[0] == "2026-12-14T10:22:34Z"  # the run started at :29; the first warm-up query finished 5 s later


def test_measured_queries_run_in_the_seeded_order_and_warmup_queries_in_id_order(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_measured=20, n_warmup=4)
    assert world.run_order != sorted(world.measured)  # the seeded order differs from the ascending one
    world.run()
    lines = read_jsonl(world.only_run() / "progress.jsonl")
    assert [line["query_id"] for line in lines if line["phase"] == "warmup"] == sorted(world.warmup)
    assert [line["query_id"] for line in lines if line["phase"] == "measured"] == world.run_order
    assert [row["query_id"] for row in read_csv_rows(next(world.only_run().glob("per_query_*.csv")))] == world.run_order


def test_a_spin_run_is_ordered_by_the_seed_of_its_own_query_set(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_measured=12, with_spin=True)
    spin_ids = sorted(f"spin-{i:016x}" for i in range(12))
    expected = [spin_ids[int(i)] for i in derive_rng(world.config.seed, "query_order", "spin").permutation(12)]
    assert expected != [spin_ids[int(i)] for i in derive_rng(world.config.seed, "query_order", "mvr").permutation(12)]
    world.run(query_set="spin")
    lines = read_jsonl(world.only_run() / "progress.jsonl")
    assert [line["query_id"] for line in lines if line["phase"] == "measured"] == expected


@pytest.mark.parametrize("configured", [2, 4])
def test_a_run_without_exactly_the_configured_warmup_queries_stops_before_anything(tmp_path: Path, configured: int) -> None:
    world = build_run_world(tmp_path, n_warmup=3)
    models = world.config.dataset
    config = replace(world.config, dataset=replace(models, reserved_groups=replace(models.reserved_groups, warmup=configured)))
    with pytest.raises(PreparedDataError, match="warm-up"):
        world.run(config=config)
    assert_nothing_started(world)


def test_a_retried_warmup_call_counts_for_connections_and_cache_but_not_for_retries(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_measured=2, n_warmup=1)
    world.stubs.act_on(world.warmup[0], "retry", "fresh")
    world.run()
    diagnostics = run_config_of(world.only_run())["diagnostics"]
    assert diagnostics["retries"] == 0
    assert diagnostics["connections"] == {"vlm.example.test": {"fresh": 1, "reused": 2}, "api.cohere.com": {"fresh": 1, "reused": 8}}
    assert diagnostics["cache"]["vlm/vlm-stub"] == {"hits": 0, "misses": 3}


def test_a_progress_line_without_an_expected_vector_is_a_progress_log_error(world: RunWorld) -> None:
    result = world.run()
    path = result.run_dir / "progress.jsonl"
    lines = read_jsonl(path)
    del lines[-1]["vectors"]["image"]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    with pytest.raises(runner.ProgressLogError, match="no vector image"):
        materialize(result.run_dir)


# --- the cache mode ------------------------------------------------------------------------------


def test_the_measured_pass_asks_for_write_only_and_has_no_parameter_to_change_it(world: RunWorld) -> None:
    assert runner.MEASURED_CACHE_MODE is CacheMode.WRITE_ONLY
    for entry in (plan_run, plan_resume, execute):
        assert not {name for name in inspect.signature(entry).parameters if "cache" in name or "mode" in name}
    world.run()
    assert world.stubs.modes == [CacheMode.WRITE_ONLY]


def test_a_second_run_never_reads_what_the_first_wrote(world: RunWorld) -> None:
    world.run()
    n_vlm = len(world.stubs.captioner.sent)
    world.clock.advance(60)
    world.run()  # the very same queries: every answer is in the cache now, and none is used
    assert len(world.stubs.captioner.sent) == 2 * n_vlm == 2 * (3 + 6)
    first, second = world.runs
    for run_dir in (first, second):
        calls = read_jsonl(next(run_dir.glob("calls_*.jsonl")))
        assert all(call["n_items_cached"] == 0 and call["local_cache_hit"] is False for call in calls)
    assert len(world.stubs.pro.sent) == 2 * (3 + 6)


# --- pre-flight: nothing is made before every check has passed -----------------------------------


def assert_nothing_started(world: RunWorld) -> None:
    assert world.runs == [] and world.stubs.events == [] and world.stubs.modes == []


def test_an_unpinned_vlm_is_refused_before_anything_happens(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, pin_vlm=False)
    with pytest.raises(ConfigError, match="not pinned"):
        world.run()
    assert_nothing_started(world)


@pytest.mark.parametrize("what", ["output_dimension", "billing_unit"])
def test_a_null_dimension_or_billing_unit_is_refused(world: RunWorld, what: str) -> None:
    models = world.config.models
    if what == "output_dimension":
        config = replace(world.config, models=replace(models, embed=replace(models.embed, output_dimension=None)))
    else:
        config = replace(world.config, models=replace(models, rerank=replace(models.rerank, billing_unit=None)))
    with pytest.raises(ConfigError, match=what):
        world.run(config=config)
    assert_nothing_started(world)


def test_prepared_documents_with_other_caps_than_the_config_are_refused(world: RunWorld) -> None:
    config = replace(world.config, dataset=replace(world.config.dataset, doc_char_cap=1999))
    with pytest.raises(ConfigError, match="doc_char_cap"):
        world.run(config=config)
    assert_nothing_started(world)


def test_documents_that_the_reranker_could_truncate_are_refused(world: RunWorld) -> None:
    models = world.config.models
    config = replace(world.config, models=replace(models, rerank=replace(models.rerank, max_tokens_per_doc=10)))
    with pytest.raises(ConfigError, match="truncate"):
        world.run(config=config)
    assert_nothing_started(world)


@pytest.mark.parametrize(
    ("variants", "message"),
    [(("nope",), "unknown variant"), (("a-large", "a-large"), "duplicate"), (("b-dinov2", "b-dinov2"), "duplicate")],
)
def test_an_unsupported_or_invalid_variant_is_refused(world: RunWorld, variants: tuple[str, ...], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        world.run(variants=variants)
    assert_nothing_started(world)


def test_a_large_needs_its_model_to_be_configured(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, large=False)
    with pytest.raises(ConfigError, match="a-large"):
        world.run(variants=("a-large",))
    assert_nothing_started(world)


def test_a_stale_index_is_refused(world: RunWorld) -> None:
    texts = {product_id(i): doc_text(i) for i in range(N_PRODUCTS)}
    build_prepared(world.root, n_products=N_PRODUCTS, texts=texts, salt="other-seed")  # prepare again with another seed
    with pytest.raises(IndexIntegrityError, match="index_meta.json does not exist"):  # the new gallery hash names another directory
        world.run()
    assert_nothing_started(world)


def test_a_missing_index_is_refused(world: RunWorld) -> None:
    shutil.rmtree(world.config.paths.index_dir)
    with pytest.raises(IndexIntegrityError, match="does not exist"):
        world.run()
    assert_nothing_started(world)


def test_a_changed_index_file_is_refused(world: RunWorld) -> None:
    image_index = next(world.config.paths.index_dir.glob("image-*")) / "index.faiss"
    data = bytearray(image_index.read_bytes())
    data[-1] ^= 0xFF
    image_index.write_bytes(bytes(data))
    with pytest.raises(IndexIntegrityError, match="SHA-256"):
        world.run()
    assert_nothing_started(world)


def test_a_query_image_that_does_not_match_its_hash_is_refused(world: RunWorld) -> None:
    (world.prepared / "queries" / "mvr" / f"{world.run_order[2]}.jpg").write_bytes(b"tampered")
    with pytest.raises(PreparedDataError, match="SHA-512"):
        world.run()
    assert_nothing_started(world)


def test_an_empty_measured_query_set_is_refused(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_measured=0)
    with pytest.raises(PreparedDataError, match="no measured queries"):
        world.run()
    assert_nothing_started(world)


@pytest.fixture
def faiss_threads() -> Iterator[None]:
    before = faiss.omp_get_max_threads()
    yield
    faiss.omp_set_num_threads(before)


def test_the_faiss_thread_count_is_applied_and_recorded(world: RunWorld, faiss_threads: None) -> None:
    faiss.omp_set_num_threads(3)
    world.run()
    assert faiss.omp_get_max_threads() == 1 and run_config_of(world.only_run())["faiss_threads"] == 1


def test_a_wrong_faiss_thread_count_stops_the_run_before_the_warmup(
    world: RunWorld, monkeypatch: pytest.MonkeyPatch, faiss_threads: None
) -> None:
    monkeypatch.setattr(runner, "apply_faiss_threads", lambda threads: faiss.omp_set_num_threads(2))
    with pytest.raises(RuntimeError, match="faiss_threads"):
        world.run()
    assert world.stubs.events == []  # not one model call
    run_dir = world.only_run()
    assert artifact_names(run_dir) == {"run_config", "progress.jsonl"} and run_config_of(run_dir)["materialized"] is False
    assert read_progress(run_dir / "progress.jsonl") == []  # the check sits before the first query's line


def test_the_thread_count_is_checked_before_every_warmup_and_every_measured_query(
    world: RunWorld, monkeypatch: pytest.MonkeyPatch, faiss_threads: None
) -> None:
    seen: list[int] = []
    monkeypatch.setattr(runner, "assert_faiss_threads", lambda threads: seen.append(len(world.stubs.events)))
    world.run()
    assert len(seen) == 3 + 6  # the world's warm-up and measured queries
    assert seen == sorted(seen) and len(set(seen)) == len(seen)  # each check sits before that query's own calls


def test_a_thread_count_changed_during_the_pass_aborts_before_the_next_query_and_keeps_the_finished_ones(
    world: RunWorld, monkeypatch: pytest.MonkeyPatch, faiss_threads: None
) -> None:
    n_warmup = 3
    original = runner.assert_faiss_threads
    checks: list[int] = []

    def reset_after(threads: int) -> None:
        checks.append(1)
        if len(checks) == n_warmup + 2:  # the second measured query: something reset the shared count
            faiss.omp_set_num_threads(threads + 1)
        original(threads)

    monkeypatch.setattr(runner, "assert_faiss_threads", reset_after)
    with pytest.raises(RuntimeError, match="faiss_threads"):
        world.run()
    lines = read_progress(world.only_run() / "progress.jsonl")
    assert [line["phase"] for line in lines].count("measured") == 1


# --- progress.jsonl ------------------------------------------------------------------------------


def test_progress_holds_warmup_lines_with_calls_only_then_one_full_line_per_query(world: RunWorld) -> None:
    world.run()
    lines = read_progress(world.only_run() / "progress.jsonl")
    assert [line["phase"] for line in lines] == ["warmup"] * 3 + ["measured"] * 6
    assert [line["query_id"] for line in lines] == [*world.warmup, *world.run_order]
    for line in lines[:3]:
        assert (line["record"], line["rankings"], line["vectors"]) == (None, None, None)
        assert len(line["calls"]) == N_CALLS and {call["phase"] for call in line["calls"]} == {"warmup"}
    full = lines[3]
    assert full["session"] == 0 and full["completed_at"] == "2026-12-14T10:22:29Z"
    assert set(full["record"]) == set(per_query_header(())) and set(full["rankings"]) == {"A", "A+R", "B", "C"}
    assert set(full["vectors"]) == {"caption", "image"} and all(isinstance(v, str) for v in full["vectors"].values())
    assert len(full["rankings"]["A"]) == N_PRODUCTS and all(len(pair) == 2 for pair in full["rankings"]["A"])


def test_every_progress_line_is_fsynced_when_it_is_written(world: RunWorld, monkeypatch: pytest.MonkeyPatch) -> None:
    synced: list[int] = []
    real_fsync = os.fsync

    def recording_fsync(fd: int) -> None:
        synced.append(os.fstat(fd).st_size)
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", recording_fsync)
    world.run()
    offsets, position = [], 0
    for raw in (world.only_run() / "progress.jsonl").read_bytes().splitlines(keepends=True):
        position += len(raw)
        offsets.append(position)
    assert len(offsets) == 9 and set(offsets) <= set(synced)


def test_no_csv_exists_before_materialisation(world: RunWorld) -> None:
    snapshots: list[set[str]] = []
    original = world.stubs.captioner.caption

    def spy(image_bytes: bytes) -> Any:
        snapshots.append({p.name for p in world.only_run().iterdir()})
        return original(image_bytes)

    world.stubs.captioner.caption = spy  # type: ignore[method-assign]
    world.run()
    assert len(snapshots) == 9
    assert all(not any(name.endswith((".csv", ".npz")) or name.startswith("calls_") for name in names) for names in snapshots)


# --- failures, refusals and the failure limit ---------------------------------------------------


def test_three_of_fifty_failed_embeddings_materialise_everything_and_signal_failure(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_measured=50, n_warmup=2)
    failing = [world.run_order[3], world.run_order[17], world.run_order[40]]
    for query_id in failing:
        world.stubs.act_on(query_id, "fail_image")
    result = world.run()
    run_dir = world.only_run()
    assert artifact_names(run_dir) == {"run_config", "progress.jsonl", "per_query", "result", "calls", "query_vectors"}
    assert result.exit_code == 1 and result.exceeded == ("B", "C") and result.n_queries == 50
    assert result.failure_rates["B"] == pytest.approx(0.06) and result.failure_rates["A"] == pytest.approx(0.0)
    with np.load(next(run_dir.glob("query_vectors_*.npz")), allow_pickle=False) as loaded:
        ids = loaded["query_ids"].tolist()
        for query_id in failing:
            row = ids.index(query_id)
            assert np.isnan(loaded["image_vectors"][row]).all() and not np.isnan(loaded["caption_vectors"][row]).any()
        failed_rows = [ids.index(q) for q in failing]
        kept = [i for i in range(50) if i not in failed_rows]
        assert not np.isnan(loaded["image_vectors"][kept]).any()
    per_query = {row["query_id"]: row for row in read_csv_rows(next(run_dir.glob("per_query_*.csv")))}
    assert per_query[failing[0]]["q_error"] == "http_503" and per_query[failing[0]]["q_attempts"] == "4"
    assert per_query[failing[0]]["b_ms_total"] == "" and per_query[failing[0]]["a_error"] == ""
    result_rows = read_csv_rows(next(run_dir.glob("result_*.csv")))
    assert not [r for r in result_rows if r["query_id"] == failing[0] and r["variant"] in ("B", "C")]
    assert [r for r in result_rows if r["query_id"] == failing[0] and r["variant"] == "A"]
    assert run_config_of(run_dir)["materialized"] is True and run_config_of(run_dir)["diagnostics"]["failures"] == 3


def test_a_failure_rate_exactly_at_the_limit_does_not_signal_failure(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_measured=50, n_warmup=1)
    world.stubs.act_on(world.run_order[7], "fail_image")  # 1 of 50 is 2%, not more than 2%
    result = world.run()
    assert result.failure_rates["B"] == pytest.approx(0.02) and result.exit_code == 0 and result.exceeded == ()


def test_refusals_and_caption_failures_count_against_a_and_a_plus_r(world: RunWorld) -> None:
    world.stubs.act_on(world.run_order[0], "refuse")
    world.stubs.act_on(world.run_order[1], "fail")
    result = world.run()
    assert result.exceeded == ("A", "A+R") and result.exit_code == 1
    assert result.failure_rates["A"] == result.failure_rates["A+R"] == pytest.approx(2 / 6)
    assert result.failure_rates["B"] == 0.0 == result.failure_rates["C"]


def test_a_failing_rerank_counts_against_a_plus_r_only(world: RunWorld) -> None:
    world.stubs.pro.script.failures = [None, None, None, provider_error("http_503")]  # the first measured query
    result = world.run()
    assert result.exceeded == ("A+R",) and result.failure_rates["A"] == 0.0
    row = read_csv_rows(next(world.only_run().glob("per_query_*.csv")))[0]
    assert row["r_error"] == "http_503" and row["r_attempts"] == "4" and row["a_error"] == "" and row["r_ms_total"] == ""


def test_variant_failures_do_not_trigger_the_limit(world: RunWorld) -> None:
    for query_id in world.run_order:
        world.stubs.large.plan[query_image(query_id)] = {"fail"}
    result = world.run(variants=("a-large",))
    assert result.exit_code == 0 and set(result.failure_rates) == {"A", "A+R", "B", "C"}
    rows = read_csv_rows(next(world.only_run().glob("per_query_*.csv")))
    assert {row["v_a_large_error"] for row in rows} == {"http_503"}
    with np.load(next(world.only_run().glob("query_vectors_*.npz")), allow_pickle=False) as loaded:
        assert np.isnan(loaded["caption_vectors__a-large"]).all() and not np.isnan(loaded["caption_vectors"]).any()


def test_an_empty_caption_with_a_normal_stop_is_a_refusal_and_is_never_embedded(world: RunWorld) -> None:
    world.stubs.act_on(world.run_order[0], "empty")
    world.run()
    row = read_csv_rows(next(world.only_run().glob("per_query_*.csv")))[0]
    assert (row["a_refused"], row["a_error"], row["a_embed_attempts"], row["r_attempts"]) == ("true", "", "0", "0")
    assert row["a_ms_caption"] == "" and row["a_ms_total"] == ""
    calls = [c for c in read_jsonl(next(world.only_run().glob("calls_*.jsonl"))) if c["query_id"] == world.run_order[0]]
    assert sorted(c["call"] for c in calls) == ["embed_image", "vlm"]
    vlm = next(c for c in calls if c["call"] == "vlm")
    assert vlm["refused"] is True and vlm["refusal_reason"] == "stop" and vlm["cache_keys"] == [] and vlm["error_code"] is None
    assert all(sent != [""] for sent in world.stubs.embedder.sent)
    with np.load(next(world.only_run().glob("query_vectors_*.npz")), allow_pickle=False) as loaded:
        assert np.isnan(loaded["caption_vectors"][0]).all()
    result_rows = read_csv_rows(next(world.only_run().glob("result_*.csv")))
    assert not [r for r in result_rows if r["query_id"] == world.run_order[0] and r["variant"] in ("A", "A+R")]


def test_a_stop_at_max_tokens_without_text_is_empty_output_and_is_never_embedded(world: RunWorld) -> None:
    world.stubs.act_on(world.run_order[1], "empty_output")
    world.run()
    row = read_csv_rows(next(world.only_run().glob("per_query_*.csv")))[1]
    assert (row["a_error"], row["a_refused"], row["a_embed_attempts"], row["r_attempts"]) == ("empty_output", "false", "0", "0")
    calls = [c for c in read_jsonl(next(world.only_run().glob("calls_*.jsonl"))) if c["query_id"] == world.run_order[1]]
    assert sorted(c["call"] for c in calls) == ["embed_image", "vlm"]
    vlm = next(c for c in calls if c["call"] == "vlm")
    assert vlm["error_code"] == "empty_output" and vlm["cache_keys"] == [] and vlm["refused"] is False
    assert len(world.stubs.embedder.sent) == 3 + 6 - 1


def test_a_refused_caption_is_not_written_to_the_cache(world: RunWorld) -> None:
    world.stubs.act_on(world.run_order[0], "refuse")
    world.run()
    cache = DiskCache(world.config.paths.cache_file)
    try:
        keys = [key for namespace, key in cache.all_keys() if namespace == "vlm/vlm-stub"]
    finally:
        cache.close()
    assert len(keys) == 3 + 6 - 1  # every caption but the refused one: one entry per image


def test_a_retried_call_keeps_its_failed_attempts_and_both_timings(world: RunWorld) -> None:
    world.stubs.act_on(world.run_order[2], "retry")
    world.run()
    calls = read_jsonl(next(world.only_run().glob("calls_*.jsonl")))
    vlm = next(c for c in calls if c["query_id"] == world.run_order[2] and c["call"] == "vlm")
    assert vlm["attempts"] == 2 and vlm["failed_attempts"] == [{"attempt": 1, "error_code": "http_503", "status": 503, "ms": 5.0}]
    row = read_csv_rows(next(world.only_run().glob("per_query_*.csv")))[2]
    assert row["a_vlm_attempts"] == "2"


# --- the proxy cache-hit abort -------------------------------------------------------------------


def test_a_proxy_cache_hit_during_a_measured_query_aborts_the_run_and_keeps_progress(world: RunWorld) -> None:
    world.stubs.act_on(world.run_order[2], "hit")
    with pytest.raises(ProxyCacheHitError, match="X-Cache"):
        world.run()
    run_dir = world.only_run()
    lines = read_jsonl(run_dir / "progress.jsonl")
    assert [line["query_id"] for line in lines] == [*world.warmup, *world.run_order[:2]]  # the query with the hit is not done
    assert artifact_names(run_dir) == {"run_config", "progress.jsonl"} and run_config_of(run_dir)["materialized"] is False


def test_a_proxy_cache_hit_during_the_warmup_aborts_the_run(world: RunWorld) -> None:
    world.stubs.act_on(world.warmup[1], "hit")
    with pytest.raises(ProxyCacheHitError):
        world.run()
    assert [line["query_id"] for line in read_jsonl(world.only_run() / "progress.jsonl")] == [world.warmup[0]]
    assert world.stubs.captioner.calls == 2


def test_other_x_cache_values_do_not_abort(world: RunWorld) -> None:
    world.stubs.act_on(world.run_order[0], "miss")
    assert world.run().exit_code == 0


# --- a killed run and materialize ----------------------------------------------------------------


@pytest.fixture
def killed(tmp_path: Path) -> tuple[RunWorld, Path]:
    """A run killed in the middle of its sixth measured query, after 20 warm-up queries."""
    world = build_run_world(tmp_path, n_measured=8, n_warmup=20)
    world.stubs.act_on(world.run_order[5], "kill")
    with pytest.raises(Killed):
        world.run()
    return world, world.only_run()


def test_a_killed_run_has_progress_and_no_csv(killed: tuple[RunWorld, Path]) -> None:
    _, run_dir = killed
    assert artifact_names(run_dir) == {"run_config", "progress.jsonl"}
    assert len(read_jsonl(run_dir / "progress.jsonl")) == 20 + 5
    assert run_config_of(run_dir)["materialized"] is False


def test_materialising_a_killed_run_keeps_every_warmup_call_and_the_five_measured_queries(killed: tuple[RunWorld, Path]) -> None:
    world, run_dir = killed
    done = materialize(run_dir)
    assert done.n_queries == 5 and dict(done.failures) == {"A": 0, "A+R": 0, "B": 0, "C": 0}
    calls = read_jsonl(next(run_dir.glob("calls_*.jsonl")))
    warmup = [call for call in calls if call["phase"] == "warmup"]
    assert len(warmup) == 20 * N_CALLS and {call["query_id"] for call in warmup} == set(world.warmup)
    assert [call["phase"] for call in calls[: 20 * N_CALLS]] == ["warmup"] * (20 * N_CALLS)
    assert len([call for call in calls if call["phase"] == "measured"]) == 5 * N_CALLS
    rows = read_csv_rows(next(run_dir.glob("per_query_*.csv")))
    assert [row["query_id"] for row in rows] == world.run_order[:5]
    config = run_config_of(run_dir)
    assert config["materialized"] is True and config["diagnostics"]["n_queries"] == 5
    assert config["diagnostics"]["warmup_calls"] == 20 * N_CALLS
    with np.load(next(run_dir.glob("query_vectors_*.npz")), allow_pickle=False) as loaded:
        assert loaded["query_ids"].tolist() == world.run_order[:5] and loaded["caption_vectors"].shape == (5, 4)


def test_materialising_twice_gives_identical_files(killed: tuple[RunWorld, Path]) -> None:
    _, run_dir = killed
    materialize(run_dir)
    first = {path.name: path.read_bytes() for path in run_dir.iterdir()}
    materialize(run_dir)
    assert {path.name: path.read_bytes() for path in run_dir.iterdir()} == first


def test_materialising_a_finished_run_reproduces_what_the_run_wrote(world: RunWorld) -> None:
    result = world.run(variants=("a+r-fast",))
    before = {path.name: path.read_bytes() for path in result.run_dir.iterdir()}
    materialize(result.run_dir)
    assert {path.name: path.read_bytes() for path in result.run_dir.iterdir()} == before


def test_a_run_killed_after_the_warmup_materialises_with_no_measured_rows(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, n_measured=3, n_warmup=2)
    world.stubs.act_on(world.run_order[0], "kill")
    with pytest.raises(Killed):
        world.run(variants=("a-large",))
    run_dir = world.only_run()
    done = materialize(run_dir)
    assert done.n_queries == 0 and dict(done.failures) == {"A": 0, "A+R": 0, "B": 0, "C": 0}
    with next(run_dir.glob("per_query_*.csv")).open(newline="", encoding="utf-8") as handle:
        assert list(csv.reader(handle)) == [list(per_query_header(("a-large",)))]
    assert read_csv_rows(next(run_dir.glob("result_*.csv"))) == []
    with np.load(next(run_dir.glob("query_vectors_*.npz")), allow_pickle=False) as loaded:
        assert loaded["query_ids"].shape == (0,) and loaded["image_vectors"].shape == (0, 4)
        assert loaded["caption_vectors__a-large"].shape == (0, 4)
    assert run_config_of(run_dir)["diagnostics"]["n_queries"] == 0


def test_a_truncated_final_progress_line_is_dropped_with_a_warning(
    killed: tuple[RunWorld, Path], caplog: pytest.LogCaptureFixture
) -> None:
    _, run_dir = killed
    with (run_dir / "progress.jsonl").open("a", encoding="utf-8") as handle:
        handle.write('{"query_id": "mvr-0000000000000005", "phase": "meas')
    with caplog.at_level(logging.WARNING, logger="benchmark.runner"):
        assert materialize(run_dir).n_queries == 5
    assert any("progress.jsonl" in record.getMessage() and "final line" in record.getMessage() for record in caplog.records)


def test_a_corrupt_earlier_progress_line_is_an_error(killed: tuple[RunWorld, Path]) -> None:
    _, run_dir = killed
    lines = (run_dir / "progress.jsonl").read_text(encoding="utf-8").splitlines()
    lines[4] = lines[4][: len(lines[4]) // 2]
    (run_dir / "progress.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(runner.ProgressLogError, match="line 5"):
        materialize(run_dir)
    assert artifact_names(run_dir) == {"run_config", "progress.jsonl"}


def test_materialize_needs_a_run_directory_with_its_config_and_progress(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="run_config"):
        materialize(tmp_path)
    (tmp_path / "run_config_20261214T102229Z.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="progress.jsonl"):
        materialize(tmp_path)


def test_read_progress_accepts_a_missing_trailing_newline_and_an_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "progress.jsonl"
    path.write_text("", encoding="utf-8")
    assert read_progress(path) == []
    path.write_text('{"a": 1}\n{"b": 2}', encoding="utf-8")
    assert read_progress(path) == [{"a": 1}, {"b": 2}]
