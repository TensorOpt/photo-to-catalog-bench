"""``bench index build`` end to end with fake HTTP and the real Cohere connector (DESIGN.md §9.3, §9.6, §10.3)."""

from __future__ import annotations

import json
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from benchmark import index as index_module
from benchmark.common.models import CallRecord, FailedAttempt
from benchmark.config import ConfigError, IndexRateLimits, load_config
from benchmark.index import index_request_rate
from benchmark.io_csv import (
    BUILD_LOG_NAME,
    INDEX_FILE_NAME,
    INDEX_MAP_NAME,
    INDEX_META_NAME,
    PROBE_LOG_NAME,
)
from benchmark.providers.inference import ProviderError, RateLimiter
from scripts import index_build
from tests.fixture_files import SHIPPED_CONFIG
from tests.unit.index_world import (
    PRICES_YAML,
    ROOT,
    build_prepared,
    write_index_config,
    write_prices,
)
from tests.unit.test_cohere_connectors import FakeHttp
from tests.unit.verify_world import DIM as SERVER_DIM
from tests.unit.verify_world import fake_embed_server

N_PRODUCTS = 8
RATE_ABS_TOL = 1e-9


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_TO_FILE", "0")
    monkeypatch.setenv("COHERE_API_KEY", "test-key-not-real")


class World:
    """A prepared tree, its config and prices, and the fake HTTP client the command under test will use."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch, **config: Any) -> None:
        self.root = root
        self.monkeypatch = monkeypatch
        build_prepared(root, n_products=N_PRODUCTS)
        self.config = write_index_config(root, **{"dimension": SERVER_DIM, **config})
        self.prices = write_prices(root)
        self.http = FakeHttp(fake_embed_server())
        monkeypatch.setattr(index_build, "make_http_client", lambda _config: self.http)

    def serve(self, responder: Callable[[Mapping[str, Any]], dict[str, Any]]) -> None:
        self.http.responder = responder

    def args(self, *extra: str) -> list[str]:
        return ["--config", str(self.config), "--prices", str(self.prices), *extra]

    def directories(self) -> list[Path]:
        return sorted((self.root / "indexes").glob("*")) if (self.root / "indexes").exists() else []

    @property
    def cache_file(self) -> Path:
        return self.root / "cache" / "cache.sqlite"


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return World(tmp_path, monkeypatch)


def names(directory: Path) -> set[str]:
    return {path.name for path in directory.iterdir()}


def test_the_hatch_eval_script_is_listed() -> None:
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["hatch"]["envs"]["eval"]["scripts"]
    assert scripts["index-build"] == "python -m scripts.index_build {args}"


def test_a_probe_without_confirm_cost_writes_only_the_probe_log_and_logs_the_estimate(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("INFO"):
        assert index_build.main(world.args("--index", "text", "--gallery", "full")) == 0
    (directory,) = world.directories()
    assert names(directory) == {PROBE_LOG_NAME}
    assert [sent.url for sent in world.http.sent] == ["https://api.cohere.com/v2/embed"] * 3  # 8 texts, batches of 3
    assert "estimate" in caplog.text and "80 tokens" in caplog.text and "$0.00016" in caplog.text


def test_a_build_with_confirm_cost_writes_the_index_and_a_second_run_changes_nothing(world: World) -> None:
    assert index_build.main(world.args("--index", "text", "--gallery", "full", "--confirm-cost")) == 0
    (directory,) = world.directories()
    assert names(directory) == {INDEX_FILE_NAME, INDEX_MAP_NAME, INDEX_META_NAME, BUILD_LOG_NAME}
    before = {path.name: path.read_bytes() for path in directory.iterdir()}
    n_requests = len(world.http.sent)
    assert index_build.main(world.args("--index", "text", "--gallery", "full", "--confirm-cost")) == 0
    assert index_build.main(world.args("--index", "text", "--gallery", "full")) == 0  # a probe of a complete index
    assert len(world.http.sent) == n_requests
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == before


def test_the_requests_are_document_embeddings_with_the_index_rate_limiter(world: World) -> None:
    assert index_build.main(world.args("--index", "text", "--gallery", "full", "--confirm-cost")) == 0
    for sent in world.http.sent:
        assert sent.payload["input_type"] == "search_document" and sent.payload["output_dimension"] == SERVER_DIM
        assert sent.payload["truncate"] == "NONE"
        assert isinstance(sent.rate_limiter, RateLimiter)  # only index build constructs one (DESIGN.md §10.3)


def test_the_image_index_sends_the_catalog_images_in_batches_of_batch_size_image(world: World) -> None:
    assert index_build.main(world.args("--index", "image", "--gallery", "small-mvr", "--confirm-cost")) == 0
    images = [len(sent.payload["images"]) for sent in world.http.sent]
    assert images == [3, 3, 2] and all("texts" not in sent.payload for sent in world.http.sent)  # 4 products, 2 images each
    (directory,) = world.directories()
    meta = json.loads((directory / INDEX_META_NAME).read_text())
    assert meta["index"] == "image" and meta["gallery"] == "small-mvr" and meta["n_rows"] == 8
    assert directory.name == f"image-small-mvr-small-embed-v5.0-pro-{meta['index_id'].rsplit('-', 1)[1]}"


def test_missing_prices_stop_the_command_before_any_request_or_write(world: World) -> None:
    write_prices(world.root, PRICES_YAML.replace("input: 2.0", "input: null"))
    assert index_build.main(world.args("--index", "text", "--gallery", "full", "--confirm-cost")) == 2
    assert world.http.sent == [] and world.directories() == [] and not world.cache_file.exists()


def test_a_missing_prices_file_stops_the_command(world: World) -> None:
    world.prices = world.root / "absent.yaml"
    assert index_build.main(world.args("--index", "text", "--gallery", "full")) == 2
    assert world.http.sent == []


def test_a_null_output_dimension_stops_the_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(tmp_path, monkeypatch, dimension=None)
    assert index_build.main(world.args("--index", "text", "--gallery", "full", "--confirm-cost")) == 2
    assert world.http.sent == [] and world.directories() == []


def test_a_null_batch_size_image_stops_the_image_index_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(tmp_path, monkeypatch, batch_image=None)
    assert index_build.main(world.args("--index", "image", "--gallery", "full")) == 2
    assert world.http.sent == []
    assert index_build.main(world.args("--index", "text", "--gallery", "full")) == 0


def test_unfinished_prepared_data_stops_the_command(world: World) -> None:
    (world.root / "prepared" / "prepare_meta.json").unlink()
    assert index_build.main(world.args("--index", "text", "--gallery", "full")) == 2
    assert world.http.sent == []


def test_a_missing_api_key_stops_the_command_before_any_request(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COHERE_API_KEY")
    assert index_build.main(world.args("--index", "text", "--gallery", "full", "--confirm-cost")) == 2
    assert world.http.sent == [] and not world.cache_file.exists() and world.directories() == []


def test_a_short_vector_is_an_invalid_response_logged_with_its_usage_and_writes_no_final_file(world: World) -> None:
    inner = fake_embed_server()

    def short(payload: Mapping[str, Any]) -> dict[str, Any]:
        body = inner(payload)
        body["embeddings"]["float"] = [vector[:-1] for vector in body["embeddings"]["float"]]
        return body

    world.serve(short)
    assert index_build.main(world.args("--index", "text", "--gallery", "full", "--confirm-cost")) == 1
    (directory,) = world.directories()
    assert names(directory) == {BUILD_LOG_NAME}
    (line,) = [json.loads(text) for text in (directory / BUILD_LOG_NAME).read_text().splitlines()]
    assert (line["status"], line["error_code"]) == ("error", "invalid_response")
    assert line["usage"] == {"input_tokens": 30}  # the exchange was paid for, though its answer was unusable


def test_an_image_index_probe_then_build_then_rebuild_sends_nothing_twice(world: World) -> None:
    image = world.args("--index", "image", "--gallery", "full")
    assert index_build.main(image) == 0  # probe: 16 images in batches of 3
    n_probe = len(world.http.sent)
    assert n_probe == 6
    assert index_build.main([*image, "--confirm-cost"]) == 0
    assert len(world.http.sent) == n_probe  # the probe items were cache hits, the rest were sent
    assert world.http.sent[-1].payload["images"]
    assert index_build.main([*image, "--confirm-cost"]) == 0
    assert len(world.http.sent) == n_probe  # a complete index is left alone


def test_a_failing_batch_exits_one_leaving_no_final_file_and_a_log(world: World) -> None:
    inner = fake_embed_server()
    calls: list[int] = []

    def flaky(payload: Mapping[str, Any]) -> dict[str, Any]:
        calls.append(1)
        if len(calls) == 2:
            record = CallRecord(
                attempts=1, failed_attempts=(FailedAttempt(1, "http_400", 400, 3.0),), ms=None, ms_incl_retries=3.0,
                usage=None, connection_reused=None, stale_reconnects=0, error_code="http_400", cache_status=None,
            )  # fmt: skip
            raise ProviderError("cohere", 400, "https://api.cohere.com/v2/embed", "bad", error_code="http_400", record=record)
        return inner(payload)

    world.serve(flaky)
    assert index_build.main(world.args("--index", "text", "--gallery", "full", "--confirm-cost")) == 1
    (directory,) = world.directories()
    assert names(directory) == {BUILD_LOG_NAME}
    assert [json.loads(line)["status"] for line in (directory / BUILD_LOG_NAME).read_text().splitlines()] == ["ok", "error"]
    world.serve(inner)  # a rerun resumes: the first batch is cached
    assert index_build.main(world.args("--index", "text", "--gallery", "full", "--confirm-cost")) == 0
    assert {json.loads(line)["session"] for line in (directory / BUILD_LOG_NAME).read_text().splitlines()} == {0, 1}
    assert len(calls) == 2 and len(world.http.sent) == 4  # one failed, one ok, then the two remaining batches


@pytest.mark.parametrize("bad", [["--index", "audio", "--gallery", "full"], ["--index", "text", "--gallery", "medium"], ["--index", "text"]])
def test_invalid_arguments_fail_before_any_work(world: World, bad: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        index_build.main(world.args(*bad))
    assert exit_info.value.code == 2
    assert world.http.sent == [] and world.directories() == []


def test_the_command_logs_to_index_build_in_the_configured_logs_dir(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(index_build, "setup_logging", lambda **kwargs: calls.append(kwargs))
    assert index_build.main(world.args("--index", "text", "--gallery", "full")) == 0
    (call,) = calls
    assert call["name"] == "index_build" and call["log_dir"] == world.root / "logs"
    assert len(call["timestamp"]) == len("20261214T102231Z")


def test_the_cache_is_used_in_read_write_mode_so_a_rebuild_costs_nothing(world: World) -> None:
    assert index_build.main(world.args("--index", "text", "--gallery", "full")) == 0  # probe: all 8 items
    n_requests = len(world.http.sent)
    assert index_build.main(world.args("--index", "text", "--gallery", "full", "--confirm-cost")) == 0
    assert len(world.http.sent) == n_requests  # the probe items were cache hits
    (directory,) = world.directories()
    meta = json.loads((directory / INDEX_META_NAME).read_text())
    assert meta["paid_usage"]["n_calls"] == 3 and meta["from_scratch_usage"]["n_items_by_batch_share"] == 0


# --- the rate limit per index kind (DESIGN.md §5.5) ----------------------------------------------------------------


class RateLimiterSpy:
    """Stands in for ``RateLimiter`` in ``benchmark.index``: records the rate of every limiter constructed."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.rates: list[float | None] = []
        self.made: list[RateLimiter] = []
        monkeypatch.setattr(index_module, "RateLimiter", self)

    def __call__(self, requests_per_second: float | None) -> RateLimiter:
        self.rates.append(requests_per_second)
        limiter = RateLimiter(None)  # the spy never waits
        self.made.append(limiter)
        return limiter


@pytest.mark.parametrize(
    ("index", "gallery", "limits", "expected"),
    [
        ("text", "full", (120.0, 30.0), 120.0 / 60.0 / 3),  # batch_size_text is 3 in the test config
        ("image", "small-mvr", (120.0, 30.0), 30.0 / 60.0 / 2),  # batch_size_image is 2: differs from the text size
        ("text", "full", (None, 30.0), None),
        ("image", "small-mvr", (120.0, None), None),
    ],
)
def test_the_limiter_rate_is_the_inputs_per_minute_over_sixty_over_the_batch_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, index: str, gallery: str, limits: tuple[float | None, float | None], expected: float | None
) -> None:
    spy = RateLimiterSpy(monkeypatch)
    world = World(tmp_path, monkeypatch, rate_limit_per_min=limits, batch_image=2)
    assert index_build.main(world.args("--index", index, "--gallery", gallery, "--confirm-cost")) == 0
    assert len(spy.rates) == 1
    rate = spy.rates[0]
    if expected is None:
        assert rate is None
    else:
        assert rate is not None and abs(rate - expected) <= RATE_ABS_TOL
    assert all(sent.rate_limiter is spy.made[0] for sent in world.http.sent)


def test_the_cost_probe_is_limited_like_the_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spy = RateLimiterSpy(monkeypatch)
    world = World(tmp_path, monkeypatch, rate_limit_per_min=(120.0, 30.0))
    assert index_build.main(world.args("--index", "text", "--gallery", "full")) == 0  # no --confirm-cost: the probe
    assert len(world.http.sent) == 3
    assert len(spy.rates) == 1 and spy.rates[0] is not None and abs(spy.rates[0] - 120.0 / 60.0 / 3) <= RATE_ABS_TOL
    assert all(sent.rate_limiter is spy.made[0] for sent in world.http.sent)


def test_an_unknown_index_kind_has_no_rate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_config(write_index_config(tmp_path, rate_limit_per_min=(120.0, 30.0)))
    with pytest.raises(ValueError, match="unknown index kind"):
        index_request_rate(config, "audio")


def test_a_limit_with_a_null_image_batch_size_cannot_give_a_rate(tmp_path: Path) -> None:
    config = load_config(write_index_config(tmp_path, batch_image=None, rate_limit_per_min=(120.0, 30.0)))
    with pytest.raises(ConfigError, match="batch_size_image"):
        index_request_rate(config, "image")
    assert index_request_rate(replace(config, http=replace(config.http, index_rate_limit_per_min=IndexRateLimits(None, None))), "image") is None


@pytest.mark.parametrize("index", ["text", "image"])
def test_the_shipped_limits_give_the_rate_of_their_own_batch_size(index: str) -> None:
    """Whatever the owner has set: the expectation is computed from the shipped file, a null limit gives None."""
    config = load_config(SHIPPED_CONFIG)
    limits = config.http.index_rate_limit_per_min
    embed = config.models.embed
    per_minute, batch_size = (limits.text, embed.batch_size_text) if index == "text" else (limits.image, embed.batch_size_image)
    rate = index_request_rate(config, index)
    if per_minute is None:
        assert rate is None
    else:
        assert batch_size is not None
        assert rate is not None and abs(rate - per_minute / 60.0 / batch_size) <= RATE_ABS_TOL
        assert abs(batch_size / rate - 60.0 * batch_size**2 / per_minute) <= 1e-6  # seconds between requests
