"""Open-weight variant indexes: settings, hash, planning, the GPU probe and the build (DESIGN.md §4.8, §5.5, §9.3, §9.6)."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from benchmark.common.cache import CacheMode, CachingImageEmbedder, DiskCache
from benchmark.common.determinism import canonical_json
from benchmark.config import ConfigError, load_config, load_prices
from benchmark.datasets.prepared import PreparedDataError
from benchmark.index import (
    BuildPlan,
    IndexBuildError,
    IndexIntegrityError,
    build_index,
    expected_settings,
    index_directory,
    load_index,
    make_local_embedder,
    open_weight_index_settings,
    plan_build,
    read_gallery_rows,
    settings_from_meta,
)
from benchmark.index import _read_meta as read_meta
from benchmark.io_csv import BUILD_LOG_NAME, PROBE_LOG_NAME
from benchmark.providers.local_image import LocalEmbeddingError, preprocess_settings
from tests.unit.index_world import (
    BATCH,
    DIM,
    FakeClock,
    build_prepared,
    load_world_config,
    write_prices,
)
from tests.unit.variant_world import (
    GPU_PRICE_PER_HOUR,
    GPU_PRICES_YAML,
    GPU_SECONDS_PER_IMAGE,
    SHA,
    Loader,
    resolved_for,
)

ABS_TOL = 1e-6
VARIANTS = ("b-dinov2", "b-siglip2")


@pytest.fixture
def cache(tmp_path: Path) -> Iterator[DiskCache]:
    store = DiskCache(tmp_path / "cache" / "cache.sqlite")
    yield store
    store.close()


def world(root: Path, *, prices: str = GPU_PRICES_YAML, **prepared: Any) -> tuple[Any, Any]:
    build_prepared(root, **prepared)
    return load_world_config(root), load_prices(write_prices(root, prices))


def variant_plan(root: Path, variant: str = "b-dinov2", *, loader: Loader | None = None, gallery: str = "full", **prepared: Any) -> BuildPlan:
    config, prices = world(root, **prepared)
    return plan_build(config, prices, index="image", gallery=gallery, variant=variant, load=loader or Loader())


def read_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


# --- settings, hash, directory ----------------------------------------------------------------------------------------


def test_an_open_weight_index_hashes_the_resolved_revision_the_preprocess_object_and_no_input_type(tmp_path: Path) -> None:
    config, _ = world(tmp_path)
    rows = read_gallery_rows(tmp_path / "prepared", index="image", gallery="full", resolution="small")
    resolved = resolved_for("b-dinov2", config.variants.b_dinov2)
    settings = open_weight_index_settings(rows, resolved, gallery="full")
    assert settings.as_meta_fields() == {
        "index": "image", "gallery": "full", "resolution": "small", "model_id": "facebook/dinov2-large", "model_revision": SHA,
        "dimension": DIM, "input_type": None, "device": "cuda",
        "preprocess": {"mode": "pad", "size": 224, "pad_rgb": [255, 255, 255], "resample": 3},
        "doc_char_cap": None, "doc_byte_cap": None, "doc_template_sha256": None, "gallery_data_sha256": rows.data_sha256,
    }  # fmt: skip
    assert type(settings.as_meta_fields()["preprocess"]["resample"]) is int
    assert json.loads(canonical_json(settings.as_meta_fields()))["model_revision"] == SHA
    assert settings.index_id == f"image-full-small-facebook--dinov2-large-{settings.cfg8}"


def test_every_hashed_ingredient_changes_the_directory(tmp_path: Path) -> None:
    config, _ = world(tmp_path)
    rows = read_gallery_rows(tmp_path / "prepared", index="image", gallery="full", resolution="small")
    base = resolved_for("b-dinov2", config.variants.b_dinov2)
    ids = {open_weight_index_settings(rows, base, gallery="full").cfg8}
    for changed in (
        replace(base, revision="f" * 40), replace(base, resample=2), replace(base, dimension=DIM + 1), replace(base, image_size=256),
    ):
        ids.add(open_weight_index_settings(rows, changed, gallery="full").cfg8)
    assert len(ids) == 5
    assert open_weight_index_settings(rows, replace(base, device="mps"), gallery="full").cfg8 not in ids
    other = open_weight_index_settings(rows, resolved_for("b-siglip2", config.variants.b_siglip2), gallery="full")
    assert other.index_id.startswith("image-full-small-google--siglip2-so400m-patch14-384-") and other.cfg8 not in ids


def test_the_device_is_in_the_hash_the_directory_and_the_meta_and_an_index_of_one_device_is_not_loadable_on_the_other(tmp_path: Path) -> None:
    config, _ = world(tmp_path)
    rows = read_gallery_rows(tmp_path / "prepared", index="image", gallery="full", resolution="small")
    base = resolved_for("b-dinov2", config.variants.b_dinov2)
    on_cuda = open_weight_index_settings(rows, base, gallery="full")
    on_mps = open_weight_index_settings(rows, replace(base, device="mps"), gallery="full")
    assert on_cuda.as_meta_fields()["device"] == "cuda" and on_mps.as_meta_fields()["device"] == "mps"
    assert on_cuda.index_id != on_mps.index_id and on_cuda.cfg8 != on_mps.cfg8
    # a recorded index reads its device back, so its own settings reproduce its directory name
    assert settings_from_meta(on_mps.as_meta_fields(), tmp_path).index_id == on_mps.index_id


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"device": None}, "device"),
        ({"device": "cpu"}, "device"),
        ({"device": ""}, "device"),
        ({"device": 3}, "device"),
        ({"model_revision": None}, "model_revision"),
    ],
)
def test_a_meta_with_a_revision_and_no_valid_device_or_the_reverse_is_refused_when_read(
    tmp_path: Path, changes: dict[str, Any], message: str
) -> None:
    config, _ = world(tmp_path)
    rows = read_gallery_rows(tmp_path / "prepared", index="image", gallery="full", resolution="small")
    settings = open_weight_index_settings(rows, resolved_for("b-dinov2", config.variants.b_dinov2), gallery="full")
    meta = {**settings.as_meta_fields(), "index_id": settings.index_id, **changes}
    directory = tmp_path / "idx"
    directory.mkdir()
    meta = {key: value for key, value in meta.items() if not (key == "device" and value is None)}
    (directory / "index_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(IndexIntegrityError, match=message):
        settings_from_meta(read_meta(directory), directory)


def test_a_cohere_meta_with_a_device_is_refused_when_read(tmp_path: Path) -> None:
    directory = tmp_path / "idx"
    directory.mkdir()
    (directory / "index_meta.json").write_text(json.dumps({"model_revision": None, "device": "cuda"}), encoding="utf-8")
    with pytest.raises(IndexIntegrityError, match="device"):
        read_meta(directory)


def test_the_hash_does_not_depend_on_the_cohere_embedding_settings(tmp_path: Path) -> None:
    first = variant_plan(tmp_path / "a")
    second_config, second_prices = world(tmp_path / "b")
    second = plan_build(replace_dimension(second_config), second_prices, index="image", gallery="full", variant="b-dinov2", load=Loader())
    assert first.settings.cfg8 == second.settings.cfg8


def replace_dimension(config: Any) -> Any:
    text = (config.paths.data_dir / "config.yaml").read_text().replace(f"output_dimension: {DIM}", "output_dimension: 1536")
    path = config.paths.data_dir / "config.yaml"
    path.write_text(text)
    return load_config(path)


def test_the_expected_settings_a_run_loads_by_equal_the_plans(tmp_path: Path) -> None:
    loader = Loader()
    plan = variant_plan(tmp_path, loader=loader)
    assert plan.variant is not None
    expected = expected_settings(
        load_world_config(tmp_path), tmp_path / "prepared", index="image", gallery="full", variant=plan.variant.resolved
    )
    assert expected == plan.settings


# --- planning ---------------------------------------------------------------------------------------------------------


def test_a_plan_prices_gpu_seconds_and_loads_the_model_once(tmp_path: Path) -> None:
    loader = Loader()
    plan = variant_plan(tmp_path, loader=loader)
    assert loader.calls == ["b-dinov2"]
    assert plan.usage_field == "gpu_seconds" and plan.usage_unit == "gpu_seconds"
    assert math.isclose(plan.price, GPU_PRICE_PER_HOUR, abs_tol=ABS_TOL) and math.isclose(plan.usage_per_price, 3600.0, abs_tol=ABS_TOL)
    assert plan.directory == load_world_config(tmp_path).paths.index_dir / plan.settings.index_id
    assert plan.variant is not None and plan.variant.resolved.revision == SHA


def test_a_missing_gpu_price_stops_before_the_model_is_loaded(tmp_path: Path) -> None:
    loader = Loader()
    config, prices = world(tmp_path, prices=GPU_PRICES_YAML.replace("price_per_hour: 3.6", "price_per_hour: null").replace("type: nvidia-l4", "type: null"))
    with pytest.raises(ConfigError, match=r"gpu\.type.*gpu\.price_per_hour"):
        plan_build(config, prices, index="image", gallery="full", variant="b-dinov2", load=loader)
    assert loader.calls == []


def test_missing_prepared_data_stops_before_the_model_is_loaded(tmp_path: Path) -> None:
    loader = Loader()
    config = load_world_config(tmp_path)
    prices = load_prices(write_prices(tmp_path, GPU_PRICES_YAML))
    with pytest.raises(PreparedDataError):
        plan_build(config, prices, index="image", gallery="full", variant="b-dinov2", load=loader)
    assert loader.calls == []


def test_the_cohere_prices_are_not_needed_for_a_variant(tmp_path: Path) -> None:
    bare = "currency: USD\nmodels: {}\ngpu: {type: nvidia-l4, price_per_hour: 3.6, source: x, looked_up: 2026-12-14}\ntraffic_scenarios: {queries_per_day: [1000]}\n"
    config, prices = world(tmp_path, prices=bare)
    plan_build(config, prices, index="image", gallery="full", variant="b-dinov2", load=Loader())


def test_a_variant_needs_neither_output_dimension_nor_batch_size_image(tmp_path: Path) -> None:
    build_prepared(tmp_path)
    config = load_world_config(tmp_path, dimension=None, batch_image=None)
    prices = load_prices(write_prices(tmp_path, GPU_PRICES_YAML))
    plan = plan_build(config, prices, index="image", gallery="full", variant="b-siglip2", load=Loader())
    assert plan.settings.model_id == "google/siglip2-so400m-patch14-384"


@pytest.mark.parametrize(
    ("index", "variant", "message"),
    [
        ("text", "b-dinov2", "--index image"),
        ("image", "a-large", "needs no index"),
        ("image", "a+r-fast", "needs no index"),
        ("image", "b-nope", "unknown variant"),
    ],
)
def test_invalid_variant_combinations_fail_at_once(tmp_path: Path, index: str, variant: str, message: str) -> None:
    loader = Loader()
    config, prices = world(tmp_path)
    with pytest.raises(ConfigError, match=message):
        plan_build(config, prices, index=index, gallery="full", variant=variant, load=loader)
    assert loader.calls == []


def test_the_plan_of_a_small_gallery_uses_the_small_catalog(tmp_path: Path) -> None:
    plan = variant_plan(tmp_path, gallery="small-mvr")
    assert plan.settings.gallery == "small-mvr" and plan.settings.resolution == "small"


# --- the probe and the build ------------------------------------------------------------------------------------------


def make_embedder(plan: BuildPlan, cache: DiskCache, config: Any) -> Any:
    assert plan.variant is not None
    return make_local_embedder(config, cache, plan.variant)


def test_the_embedder_batches_by_the_variants_batch_size_and_uses_the_local_embed_namespace(tmp_path: Path, cache: DiskCache) -> None:
    plan = variant_plan(tmp_path)
    config = load_world_config(tmp_path)
    embedder = make_embedder(plan, cache, config)
    assert embedder.batch_limit == config.variants.b_dinov2.batch_size
    embedder.embed([b"x"])
    assert embedder.last_report().namespace == f"local_embed/facebook/dinov2-large@{SHA}"


def test_the_probe_logs_gpu_seconds_and_estimates_cost_from_the_gpu_price(tmp_path: Path, cache: DiskCache) -> None:
    plan = variant_plan(tmp_path, n_products=3)
    result = build_index(plan, make_embedder(plan, cache, load_world_config(tmp_path)), confirm_cost=False, clock=FakeClock())
    estimate = result.estimate
    assert result.status == "probed" and estimate is not None and estimate.n_probe_items == estimate.n_unique_keys == 6
    assert math.isclose(estimate.probe_usage, 6 * GPU_SECONDS_PER_IMAGE, abs_tol=ABS_TOL)
    assert math.isclose(estimate.estimated_usage, 6 * GPU_SECONDS_PER_IMAGE, abs_tol=ABS_TOL)
    assert math.isclose(estimate.estimated_cost, 6 * GPU_SECONDS_PER_IMAGE / 3600 * GPU_PRICE_PER_HOUR, abs_tol=1e-9)
    lines = read_lines(plan.directory / PROBE_LOG_NAME)
    assert lines and all(line["usage"] == {"gpu_seconds": GPU_SECONDS_PER_IMAGE * line["n_items"]} for line in lines)
    assert {line["namespace"] for line in lines} == {f"local_embed/facebook/dinov2-large@{SHA}"}


def test_a_build_writes_an_index_with_gpu_seconds_and_no_tokens(tmp_path: Path, cache: DiskCache) -> None:
    plan = variant_plan(tmp_path, n_products=3, shared_image=True)
    config = load_world_config(tmp_path)
    meta = build_index(plan, make_embedder(plan, cache, config), confirm_cost=True, clock=FakeClock()).meta
    assert meta is not None
    assert (meta["model_id"], meta["model_revision"], meta["input_type"]) == ("facebook/dinov2-large", SHA, None)
    assert meta["preprocess"] == preprocess_settings(224, 3) and meta["dimension"] == DIM
    assert (meta["n_rows"], meta["n_unique_keys"]) == (7, 6)
    n_calls = len(read_lines(plan.directory / BUILD_LOG_NAME))
    assert meta["paid_usage"]["tokens"] is None and meta["paid_usage"]["n_calls"] == n_calls
    assert math.isclose(meta["paid_usage"]["gpu_seconds"], 6 * GPU_SECONDS_PER_IMAGE, abs_tol=ABS_TOL)
    assert meta["from_scratch_usage"]["tokens"] is None
    assert math.isclose(meta["from_scratch_usage"]["gpu_seconds"], 6 * GPU_SECONDS_PER_IMAGE, abs_tol=ABS_TOL)
    loaded = load_index(plan.directory, plan.settings)
    vectors = loaded.index.reconstruct_n(0, 7)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=0.0, atol=ABS_TOL)  # normalised client-side


def test_a_rebuild_from_the_cache_counts_batch_shares_as_from_scratch(tmp_path: Path, cache: DiskCache) -> None:
    plan = variant_plan(tmp_path, n_products=3)
    config = load_world_config(tmp_path)
    build_index(plan, make_embedder(plan, cache, config), confirm_cost=True, clock=FakeClock())
    for path in plan.directory.iterdir():
        path.unlink()
    meta = build_index(plan, make_embedder(plan, cache, config), confirm_cost=True, clock=FakeClock()).meta
    assert meta is not None
    assert meta["paid_usage"] == {"tokens": None, "gpu_seconds": 0, "n_calls": 0}
    assert math.isclose(meta["from_scratch_usage"]["gpu_seconds"], 6 * GPU_SECONDS_PER_IMAGE, abs_tol=ABS_TOL)
    assert meta["from_scratch_usage"]["n_items_by_batch_share"] == 6


def test_a_complete_variant_index_is_left_untouched(tmp_path: Path, cache: DiskCache) -> None:
    plan = variant_plan(tmp_path, n_products=3)
    config = load_world_config(tmp_path)
    build_index(plan, make_embedder(plan, cache, config), confirm_cost=True, clock=FakeClock())
    before = (plan.directory / "index_meta.json").read_bytes()
    assert build_index(plan, make_embedder(plan, cache, config), confirm_cost=True, clock=FakeClock()).status == "complete"
    assert (plan.directory / "index_meta.json").read_bytes() == before


def test_another_revision_is_another_directory_and_cache_namespace(tmp_path: Path, cache: DiskCache) -> None:
    first = variant_plan(tmp_path, n_products=3)
    config = load_world_config(tmp_path)
    build_index(first, make_embedder(first, cache, config), confirm_cost=True, clock=FakeClock())
    prices = load_prices(tmp_path / "prices.yaml")
    second = plan_build(config, prices, index="image", gallery="full", variant="b-dinov2", load=Loader(revision="f" * 40))
    assert second.directory != first.directory and not second.directory.exists()
    embedder = make_embedder(second, cache, config)
    embedder.embed([b"x"])
    assert not second.directory.exists() and f"@{'f' * 40}" in embedder.last_report().namespace
    assert index_directory(config.paths.index_dir, second.settings) == second.directory
    with pytest.raises(IndexIntegrityError):
        load_index(first.directory, second.settings)


def test_a_failed_gpu_batch_writes_no_final_file(tmp_path: Path, cache: DiskCache) -> None:
    loader = Loader()
    plan = variant_plan(tmp_path, n_products=3, loader=loader)
    assert plan.variant is not None
    embedder = make_embedder(plan, cache, load_world_config(tmp_path))
    assert loader.embedders and BATCH  # the stub handed out by the plan's loaded variant
    loader.embedders[-1].fail_on_call = 1
    with pytest.raises(IndexBuildError, match="LocalEmbeddingError.*gave up"):
        build_index(plan, embedder, confirm_cost=True, clock=FakeClock())
    assert not (plan.directory / "index.faiss").exists() and not (plan.directory / "index_meta.json").exists()


def test_the_variant_decorator_is_the_image_embedding_decorator(tmp_path: Path, cache: DiskCache) -> None:
    plan = variant_plan(tmp_path)
    assert plan.variant is not None
    connector = plan.variant.embedder(batch_size=2)
    caching = CachingImageEmbedder(connector, cache, mode=CacheMode.READ_WRITE, scope=connector.cache_scope(), read_call=connector.read_call)
    assert caching.image_batch_limit == 2


def test_a_local_model_error_is_logged_and_aborts_without_a_final_file(tmp_path: Path, cache: DiskCache) -> None:
    loader = Loader()
    plan = variant_plan(tmp_path, n_products=3, loader=loader)
    embedder = make_embedder(plan, cache, load_world_config(tmp_path))
    assert loader.embedders
    loader.embedders[-1].fail_on_call = 1
    loader.embedders[-1].failure = LocalEmbeddingError("b-dinov2 returned values that are not finite")
    with pytest.raises(IndexBuildError, match="LocalEmbeddingError"):
        build_index(plan, embedder, confirm_cost=True, clock=FakeClock())
    lines = read_lines(plan.directory / BUILD_LOG_NAME)
    assert [line["status"] for line in lines] == ["error"] and lines[-1]["error_code"] == "LocalEmbeddingError"
    assert not (plan.directory / "index_meta.json").exists()
