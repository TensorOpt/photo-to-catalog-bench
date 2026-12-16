"""``bench index build --variant``: the GPU index of an open-weight variant, with a stub loader (DESIGN.md §9.3, §9.6)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from benchmark import index as index_module
from benchmark.io_csv import (
    BUILD_LOG_NAME,
    INDEX_FILE_NAME,
    INDEX_MAP_NAME,
    INDEX_META_NAME,
    PROBE_LOG_NAME,
)
from benchmark.providers.local_image import LocalEmbeddingError
from scripts import index_build
from tests.unit.index_world import build_prepared, write_index_config, write_prices
from tests.unit.variant_world import GPU_PRICES_YAML, SHA, Loader

N_PRODUCTS = 6


class World:
    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch, *, prices: str = GPU_PRICES_YAML) -> None:
        self.root = root
        build_prepared(root, n_products=N_PRODUCTS)
        self.config = write_index_config(root, dimension=None, batch_image=None)  # a variant needs neither
        self.prices = write_prices(root, prices)
        self.loader = Loader()
        monkeypatch.setattr(index_build, "load_variant", self.loader)

        def no_http(_config: Any) -> Any:
            raise AssertionError("a variant build makes no HTTP request")

        monkeypatch.setattr(index_build, "make_http_client", no_http)

    def args(self, *extra: str) -> list[str]:
        return ["--config", str(self.config), "--prices", str(self.prices), *extra]

    def directories(self) -> list[Path]:
        return sorted((self.root / "indexes").glob("*")) if (self.root / "indexes").exists() else []


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_TO_FILE", "0")
    monkeypatch.delenv("COHERE_API_KEY", raising=False)  # a variant build reads no key


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return World(tmp_path, monkeypatch)


def test_a_variant_probe_logs_gpu_seconds_and_a_gpu_priced_estimate(world: World, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO"):
        assert index_build.main(world.args("--index", "image", "--gallery", "full", "--variant", "b-dinov2")) == 0
    (directory,) = world.directories()
    assert {path.name for path in directory.iterdir()} == {PROBE_LOG_NAME}
    assert "gpu_seconds" in caplog.text and "estimate" in caplog.text
    assert directory.name.startswith("image-full-small-facebook--dinov2-large-")
    assert world.loader.calls == ["b-dinov2"] and world.loader.threads == [1]  # search.faiss_threads (DESIGN.md §5.3)


def test_a_variant_build_writes_the_index_and_a_second_run_changes_nothing(world: World) -> None:
    args = world.args("--index", "image", "--gallery", "full", "--variant", "b-siglip2", "--confirm-cost")
    assert index_build.main(args) == 0
    (directory,) = world.directories()
    assert {path.name for path in directory.iterdir()} == {INDEX_FILE_NAME, INDEX_MAP_NAME, INDEX_META_NAME, BUILD_LOG_NAME}
    meta = json.loads((directory / INDEX_META_NAME).read_text())
    assert meta["model_id"] == "google/siglip2-so400m-patch14-384" and meta["model_revision"] == SHA
    assert meta["paid_usage"]["tokens"] is None and meta["paid_usage"]["gpu_seconds"] > 0
    before = {path.name: path.read_bytes() for path in directory.iterdir()}
    assert index_build.main(args) == 0
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == before


@pytest.mark.parametrize(
    "bad",
    [
        ["--index", "text", "--gallery", "full", "--variant", "b-dinov2"],
        ["--index", "image", "--gallery", "full", "--variant", "a-large"],
        ["--index", "image", "--gallery", "full", "--variant", "a+r-fast"],
    ],
)
def test_invalid_variant_combinations_exit_2_before_the_model_is_loaded(world: World, bad: list[str]) -> None:
    assert index_build.main(world.args(*bad)) == 2
    assert world.loader.calls == [] and world.directories() == []


def test_a_missing_gpu_price_exits_2_before_the_model_is_loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    gpu_less = GPU_PRICES_YAML.replace("price_per_hour: 3.6", "price_per_hour: null")
    world = World(tmp_path, monkeypatch, prices=gpu_less)
    assert index_build.main(world.args("--index", "image", "--gallery", "full", "--variant", "b-dinov2")) == 2
    assert "gpu.price_per_hour" in caplog.text and world.loader.calls == []


def test_an_unknown_variant_is_an_argument_error(world: World) -> None:
    with pytest.raises(SystemExit) as exit_info:
        index_build.main(world.args("--index", "image", "--gallery", "full", "--variant", "b-nope"))
    assert exit_info.value.code == 2


@pytest.mark.parametrize("failure", [RuntimeError("CUDA out of memory"), LocalEmbeddingError("not finite")])
def test_a_local_model_error_exits_1_logs_the_batch_and_keeps_the_log(
    world: World, failure: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    world.loader.fail_on_call = 1
    world.loader.failure = failure
    assert index_build.main(world.args("--index", "image", "--gallery", "full", "--variant", "b-dinov2", "--confirm-cost")) == 1
    (directory,) = world.directories()
    assert {path.name for path in directory.iterdir()} == {BUILD_LOG_NAME}
    (line,) = [json.loads(text) for text in (directory / BUILD_LOG_NAME).read_text().splitlines()]
    assert line["status"] == "error" and line["error_code"] == "LocalEmbeddingError"
    assert "batch 0 failed" in caplog.text and str(failure) in caplog.text


def test_a_variant_build_is_never_rate_limited(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    world.config = write_index_config(world.root, dimension=None, batch_image=None, rate_limit_per_min=(120.0, 30.0))

    def no_limiter(*_args: Any) -> Any:
        raise AssertionError("an open-weight variant makes no API call and has no rate limit")

    monkeypatch.setattr(index_module, "RateLimiter", no_limiter)
    assert index_build.main(world.args("--index", "image", "--gallery", "full", "--variant", "b-dinov2", "--confirm-cost")) == 0
    assert len(world.directories()) == 1
