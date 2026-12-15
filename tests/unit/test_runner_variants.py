"""The open-weight variants in the live pass: pipelines, columns, calls, vectors, run config and resume (DESIGN.md §4.6, §5.1, §5.2, §10.4)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from benchmark.common.cache import CacheMode
from benchmark.config import ConfigError
from benchmark.index import IndexIntegrityError
from benchmark.io_csv import per_query_header
from benchmark.providers.local_image import LocalEmbeddingError, ResolvedVariant
from benchmark.runner import check_variants, vector_keys
from tests.unit.runner_world import (
    RunWorld,
    build_run_world,
    read_csv_rows,
    read_jsonl,
    run_config_of,
)
from tests.unit.variant_world import (
    EMBED_MS,
    GPU_DESCRIPTION,
    GPU_SECONDS_PER_IMAGE,
    PREPROCESS_MS,
    SHA,
    Loader,
)

ABS_TOL = 1e-6
BOTH = ("b-dinov2", "b-siglip2")


@pytest.fixture
def world(tmp_path: Path) -> RunWorld:
    return build_run_world(tmp_path, variant_indexes=BOTH)


def only_files(world: RunWorld, prefix: str) -> Path:
    (path,) = world.only_run().glob(f"{prefix}_*")
    return path


def stage_rows(world: RunWorld, call: str) -> list[dict[str, object]]:
    return [row for row in read_jsonl(only_files(world, "calls")) if row["call"] == call]


def test_check_variants_accepts_open_weight_variants_in_their_fixed_order(world: RunWorld) -> None:
    assert check_variants(world.config, ["b-siglip2", "a-large", "b-dinov2", "a+r-fast"]) == ("a-large", "a+r-fast", "b-dinov2", "b-siglip2")
    assert vector_keys(["a-large", "b-siglip2", "b-dinov2"]) == ["caption", "image", "caption__a-large", "image__b-siglip2", "image__b-dinov2"]


def test_a_measured_run_with_a_variant_fills_its_columns(world: RunWorld) -> None:
    assert world.run(variants=("b-dinov2",)).exit_code == 0
    rows = read_csv_rows(only_files(world, "per_query"))
    assert len(rows) == len(world.measured)
    for row in rows:
        assert math.isclose(float(row["v_b_dinov2_ms_preprocess"]), PREPROCESS_MS, abs_tol=ABS_TOL)
        assert math.isclose(float(row["v_b_dinov2_ms_embed"]), EMBED_MS, abs_tol=ABS_TOL)
        assert math.isclose(float(row["v_b_dinov2_gpu_seconds"]), GPU_SECONDS_PER_IMAGE, abs_tol=ABS_TOL)
        assert float(row["v_b_dinov2_ms_total"]) > PREPROCESS_MS + EMBED_MS  # plus its own search
        assert row["v_b_dinov2_error"] == "" and int(row["v_b_dinov2_k_final"]) >= 1 and int(row["v_b_dinov2_n_images_kept"]) >= 1
        assert "b-dinov2" in row["pipeline_order"].split(">") and "b-siglip2" not in row["pipeline_order"]
    assert list(rows[0]) == list(per_query_header(("b-dinov2",)))


def test_both_variants_get_their_own_ranking_and_vector(world: RunWorld) -> None:
    world.run(variants=BOTH)
    systems = {row["variant"] for row in read_csv_rows(only_files(world, "result"))}
    assert {"b-dinov2", "b-siglip2", "A", "B", "C"} <= systems
    with np.load(only_files(world, "query_vectors"), allow_pickle=False) as data:
        assert {"image_vectors__b-dinov2", "image_vectors__b-siglip2", "image_vectors", "caption_vectors"} <= set(data.files)
        for name in ("image_vectors__b-dinov2", "image_vectors__b-siglip2"):
            assert data[name].shape == (len(world.measured), world.loader.dimension) and data[name].dtype == np.float32
            assert np.allclose(np.linalg.norm(data[name], axis=1), 1.0, rtol=0.0, atol=ABS_TOL)
        # the dinov2 and siglip2 vectors of one query differ: each model embeds in its own space
        assert not np.allclose(data["image_vectors__b-dinov2"], data["image_vectors__b-siglip2"])


def test_a_variant_call_is_a_local_embed_row_with_gpu_usage(world: RunWorld) -> None:
    world.run(variants=("b-dinov2",))
    rows = stage_rows(world, "local_embed")
    assert len(rows) == len(world.measured) + len(world.warmup)  # the warm-up runs the variant pipeline too
    assert {row["phase"] for row in rows} == {"warmup", "measured"}
    for row in rows:
        assert (row["pipeline"], row["system"], row["model_id"]) == ("b-dinov2", "b-dinov2", "facebook/dinov2-large")
        assert (row["attempts"], row["connection_reused"], row["stale_reconnects"], row["cache_status"]) == (1, None, None, None)
        assert row["failed_attempts"] == [] and row["error_code"] is None
        assert row["ms"] == EMBED_MS == row["ms_incl_retries"]
        assert row["usage"] == {"gpu_seconds": GPU_SECONDS_PER_IMAGE}
        assert row["cache_namespace"] == f"local_embed/facebook/dinov2-large@{SHA}"
        assert (row["n_items_total"], row["n_items_cached"], row["n_items_sent"], row["local_cache_hit"]) == (1, 0, 1, False)
        assert row["refused"] is None and row["caption_truncated"] is None


def test_the_pass_is_write_only_for_the_variant_too(world: RunWorld) -> None:
    world.run(variants=("b-dinov2",))
    assert set(world.stubs.modes) == {CacheMode.WRITE_ONLY}
    embedders = world.loader.embedders
    assert embedders is not None and len(embedders) == 1
    assert len(embedders[0].sent) == len(world.measured) + len(world.warmup) and all(len(batch) == 1 for batch in embedders[0].sent)


def test_the_variant_connector_is_built_for_single_image_queries(world: RunWorld) -> None:
    world.run(variants=("b-dinov2",))
    assert world.loader.embedders is not None and world.loader.embedders[0].image_batch_limit == 1


def test_the_run_config_records_resolved_models_gpu_and_the_variant_indexes(world: RunWorld) -> None:
    world.run(variants=BOTH)
    stored = run_config_of(world.only_run())
    assert stored["variants"] == ["b-dinov2", "b-siglip2"]
    assert stored["resolved_models"] == {
        "b-dinov2": {"hf_model": "facebook/dinov2-large", "revision": SHA, "processor_class": "BitImageProcessorPil", "dimension": world.loader.dimension, "device": "cuda"},
        "b-siglip2": {
            "hf_model": "google/siglip2-so400m-patch14-384", "revision": SHA, "processor_class": "SiglipImageProcessorPil",
            "dimension": world.loader.dimension, "device": "cuda",
        },
    }  # fmt: skip
    assert stored["gpu"] == GPU_DESCRIPTION
    assert [record["index_id"].split("-")[0] for record in stored["indexes"]] == ["text", "image", "image", "image"]
    assert "facebook--dinov2-large" in stored["indexes"][2]["index_id"] and "google--siglip2" in stored["indexes"][3]["index_id"]
    assert stored["config"]["variants"]["b-dinov2"]["revision"] is None  # the snapshot keeps the config's null


def test_a_run_without_a_variant_records_no_gpu_and_loads_no_model(world: RunWorld) -> None:
    world.run()
    stored = run_config_of(world.only_run())
    assert stored["gpu"] is None and stored["resolved_models"] == {}
    assert world.loader.calls == []


def test_a_smoke_run_serves_a_repeat_from_the_cache_and_keeps_the_gpu_seconds(world: RunWorld) -> None:
    world.run(variants=("b-dinov2",), smoke=True)
    world.clock.advance(3600)  # the next run ID
    world.run(variants=("b-dinov2",), smoke=True)
    first, second = world.runs
    for run_dir, hit in ((first, False), (second, True)):
        (per_query,) = run_dir.glob("per_query_*.csv")
        (calls,) = run_dir.glob("calls_*.jsonl")
        rows = read_csv_rows(per_query)
        local = [row for row in read_jsonl(calls) if row["call"] == "local_embed"]
        assert all(row["local_cache_hit"] is hit for row in local)
        for row in rows:
            assert math.isclose(float(row["v_b_dinov2_gpu_seconds"]), GPU_SECONDS_PER_IMAGE, abs_tol=ABS_TOL)
            assert (row["v_b_dinov2_ms_embed"] == "") is hit and (row["v_b_dinov2_ms_total"] == "") is hit
            assert (row["v_b_dinov2_ms_preprocess"] == "") is hit
        if hit:
            assert all(row["attempts"] is None and row["usage"] == {"gpu_seconds": GPU_SECONDS_PER_IMAGE} for row in local)


def test_a_local_error_aborts_the_run_and_progress_keeps_the_finished_queries(world: RunWorld) -> None:
    world.loader.fail_on_call = len(world.warmup) + 3  # the third measured query
    world.loader.failure = LocalEmbeddingError("b-dinov2 returned values that are not finite")
    with pytest.raises(LocalEmbeddingError):
        world.run(variants=("b-dinov2",))
    lines = read_jsonl(world.only_run() / "progress.jsonl")
    assert sum(1 for line in lines if line["phase"] == "measured") == 2
    assert not list(world.only_run().glob("per_query_*.csv"))  # nothing is materialised after a local abort


def test_an_aborted_variant_run_resumes_after_the_fix_and_materialises(world: RunWorld) -> None:
    from benchmark.runner import materialize, plan_resume

    world.loader.fail_on_call = len(world.warmup) + 3
    with pytest.raises(LocalEmbeddingError, match="gave up"):
        world.run(variants=("b-dinov2",))
    run_dir = world.only_run()
    world.loader.fail_on_call = None  # the GPU is fixed
    plan = plan_resume(world.config, run_dir.name, load=world.loader)
    assert len(plan.queries) == len(world.measured) - 2
    world.resume(run_dir.name)
    assert len(read_csv_rows(next(run_dir.glob("per_query_*.csv")))) == len(world.measured)
    assert materialize(run_dir).n_queries == len(world.measured)


def test_a_variant_without_a_built_index_stops_before_any_run_directory(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, variant_indexes=("b-dinov2",))
    with pytest.raises(IndexIntegrityError, match="siglip2"):
        world.run(variants=("b-siglip2",))
    assert world.runs == [] and world.stubs.events == []


def test_another_resolved_revision_finds_no_index(world: RunWorld) -> None:
    world.loader.revision = "f" * 40  # the model on the hub moved: the directory name has another hash
    with pytest.raises(IndexIntegrityError, match="does not exist"):
        world.run(variants=("b-dinov2",))
    assert world.runs == []


def test_resume_checks_the_resolved_revisions_against_the_run(world: RunWorld) -> None:
    from benchmark.runner import plan_resume

    world.run(variants=("b-dinov2",), smoke=True)
    run_id = world.only_run().name
    stored = run_config_of(world.only_run())
    plan = plan_resume(world.config, run_id, load=world.loader)
    assert {v: m.resolved.record() for v, m in plan.variant_models.items()} == stored["resolved_models"] and plan.queries == ()
    with pytest.raises(ConfigError, match="open-weight models differ"):
        plan_resume(world.config, run_id, load=Loader(dimension=world.loader.dimension + 1))


def test_resume_loads_the_recorded_revision_after_the_hub_moved_on(world: RunWorld) -> None:
    from benchmark.runner import plan_resume

    world.loader.fail_on_call = len(world.warmup) + 3
    with pytest.raises(LocalEmbeddingError):
        world.run(variants=("b-dinov2",))
    run_dir = world.only_run()
    world.loader.fail_on_call = None
    world.loader.revision = "f" * 40  # `main` moved after the run started
    assert world.loader.calls is not None
    world.loader.calls.clear()
    world.loader.configs.clear()
    plan = plan_resume(world.config, run_dir.name, load=world.loader)
    assert [config.revision for config in world.loader.configs] == [SHA]  # asked for the recorded commit, not `main`
    assert plan.variant_models["b-dinov2"].resolved.revision == SHA
    world.resume(run_dir.name)
    assert len(read_csv_rows(next(run_dir.glob("per_query_*.csv")))) == len(world.measured)
    assert run_config_of(run_dir)["resolved_models"]["b-dinov2"]["revision"] == SHA


def test_resume_of_a_variant_run_continues_where_it_stopped(world: RunWorld) -> None:
    from benchmark.runner import plan_resume

    world.run(variants=("b-dinov2",), smoke=True)
    run_dir = world.only_run()
    lines = (run_dir / "progress.jsonl").read_text().splitlines()
    (run_dir / "progress.jsonl").write_text("\n".join(lines[:1]) + "\n")  # the first of the smoke queries only
    plan = plan_resume(world.config, run_dir.name, load=world.loader)
    assert len(plan.queries) == len(world.smoke) - 1 and set(plan.variant_models) == {"b-dinov2"}
    world.resume(run_dir.name)
    rows = read_csv_rows(next(run_dir.glob("per_query_*.csv")))
    assert len(rows) == len(world.smoke) and all(row["v_b_dinov2_gpu_seconds"] != "" for row in rows)
    assert json.loads(next(run_dir.glob("run_config_*.json")).read_text())["materialized"] is True


def test_a_smoke_resolved_variant_record_is_what_a_resolved_variant_reports() -> None:
    resolved = ResolvedVariant("b-dinov2", "facebook/dinov2-large", SHA, "BitImageProcessorPil", 3, 8, 224, "mps")
    assert resolved.record() == {
        "hf_model": "facebook/dinov2-large", "revision": SHA, "processor_class": "BitImageProcessorPil", "dimension": 8, "device": "mps",
    }  # fmt: skip


WIDE = 6  # the variants' vector width, unlike the embedding dimension (4): DINOv2 is 1024 and SigLIP2 1152 in production


def test_variant_vectors_have_the_variants_width_not_the_embedding_dimension(tmp_path: Path) -> None:
    world = build_run_world(tmp_path, variant_indexes=("b-dinov2",), variant_dimension=WIDE)
    world.run(variants=("b-dinov2",))
    stored = run_config_of(world.only_run())
    assert stored["embedding_dimension"] == 4 and stored["resolved_models"]["b-dinov2"]["dimension"] == WIDE
    with np.load(only_files(world, "query_vectors"), allow_pickle=False) as data:
        assert data["image_vectors__b-dinov2"].shape == (len(world.measured), WIDE)
        assert data["image_vectors"].shape == (len(world.measured), 4)
    from tests.unit.test_replay import replay

    _, result = replay(world, world.only_run().name)
    with np.load(next(result.run_dir.glob("query_vectors_*.npz")), allow_pickle=False) as data:
        assert data["image_vectors__b-dinov2"].shape == (len(world.measured), WIDE)


def test_a_replay_of_a_run_with_a_large_and_an_open_weight_variant(tmp_path: Path) -> None:
    """a-large has no ``hf_model``: the owner lookup must skip it rather than read its block."""
    from tests.unit.test_replay import rankings, replay

    world = build_run_world(tmp_path, variant_indexes=("b-dinov2",))
    world.run(variants=("a-large", "b-dinov2"))
    _, result = replay(world, world.only_run().name)
    assert {"a-large", "b-dinov2"} <= rankings(result.run_dir).keys()
