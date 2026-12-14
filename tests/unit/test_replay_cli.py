"""``bench replay`` end to end with stubbed clients: exit codes, the fill-in guard and invalid combinations
(DESIGN.md §9.3, §9.4 `replay`, §9.6). No network and no paid call: the client factory and the HTTP client are stubs."""

from __future__ import annotations

import logging
import shutil
import tomllib
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from benchmark.common.cache import CacheMode
from benchmark.io_csv import update_run_config
from scripts import replay
from tests.unit.index_world import ROOT
from tests.unit.runner_world import (
    RunWorld,
    build_run_world,
    run_config_of,
    write_run_prices,
)

PRO_NAMESPACE = "rerank/rerank-v5.0-pro"


class FakeHttp:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class Cli:
    """A world with a source run at ``top_k = 5``, its config and prices on disk, and ``replay.main`` on its stubs.

    The config file on disk has the default ``top_k``, so replaying it changes every query's A top set.
    """

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.world: RunWorld = build_run_world(root)
        self.http = FakeHttp()
        self.starts = 0
        write_run_prices(root)
        self.world.run(config=replace(self.world.config, search=replace(self.world.config.search, top_k=5)))
        self.source = self.world.only_run()
        self.modes = len(self.world.stubs.modes)
        self.requests = len(self.world.stubs.pro.sent)
        monkeypatch.setattr(replay, "make_http_client", lambda _config: self.http)
        monkeypatch.setattr(replay, "make_client_factory", lambda _config, _http: self.world.stubs.factory)
        monkeypatch.setattr(replay, "utc_now", self._utc_now)

    def _utc_now(self) -> datetime:
        self.starts += 1
        return datetime(2026, 12, 15, 10, 0, 0, tzinfo=UTC) + timedelta(minutes=self.starts)

    def main(self, *args: str, run: str | None = None) -> int:
        paths = ["--config", str(self.world.root / "config.yaml"), "--prices", str(self.world.root / "prices.yaml")]
        return replay.main([*paths, "--run", run or self.source.name, *args])

    @property
    def new_runs(self) -> list[Path]:
        return [run for run in self.world.runs if run != self.source]

    @property
    def new_modes(self) -> list[CacheMode]:
        return self.world.stubs.modes[self.modes :]


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_TO_FILE", "0")
    monkeypatch.setenv("COHERE_API_KEY", "test-key-not-real")


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Cli:
    return Cli(tmp_path, monkeypatch)


def test_the_hatch_eval_script_is_listed() -> None:
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["hatch"]["envs"]["eval"]["scripts"]
    assert scripts["replay"] == "python -m scripts.replay {args}"


def test_a_replay_without_missing_pairs_succeeds_and_calls_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    unchanged = Cli(tmp_path, monkeypatch)
    unchanged.world.clock.advance(60)
    unchanged.world.run()  # a second run at the default top_k: replaying it changes no top set
    run_id = unchanged.world.runs[-1].name
    requests = len(unchanged.world.stubs.pro.sent)
    assert unchanged.main(run=run_id) == 0
    (new,) = [run for run in unchanged.world.runs if run.name not in (unchanged.source.name, run_id)]
    assert run_config_of(new)["replay_of"] == run_id and unchanged.http.closed
    assert len(unchanged.world.stubs.pro.sent) == requests


def test_confirm_cost_without_the_fill_in_is_an_invalid_combination(cli: Cli, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR):
        assert cli.main("--confirm-cost") == 2
    assert "--fill-missing-rerank" in caplog.text and not cli.new_runs and cli.new_modes == [] and cli.starts == 1


def test_missing_rerank_pairs_without_the_fill_in_abort_and_list_the_keys(cli: Cli, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR):
        assert cli.main() == 2
    assert "3 rerank score(s)" in caplog.text and PRO_NAMESPACE in caplog.text
    assert not cli.new_runs and cli.new_modes == [CacheMode.READ_ONLY] and len(cli.world.stubs.pro.sent) == cli.requests


def test_the_fill_in_without_confirm_cost_prints_the_estimate_and_stops(cli: Cli, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        assert cli.main("--fill-missing-rerank") == 0
    assert "3 rerank pair(s) are missing" in caplog.text and "3 document(s) in 1 rerank request(s)" in caplog.text
    assert "0.000030 USD" in caplog.text  # 3 documents x 10 tokens at 1.0 per 1M tokens
    assert "pass --confirm-cost" in caplog.text
    assert not cli.new_runs and cli.new_modes == [CacheMode.READ_ONLY] and len(cli.world.stubs.pro.sent) == cli.requests


def test_the_fill_in_with_confirm_cost_scores_the_missing_pairs_and_writes_the_run(cli: Cli) -> None:
    assert cli.main("--fill-missing-rerank", "--confirm-cost") == 0
    (new,) = cli.new_runs
    assert cli.new_modes == [CacheMode.READ_ONLY, CacheMode.READ_WRITE] and len(cli.world.stubs.pro.sent) == cli.requests + 1
    assert run_config_of(new)["cache"]["mode"] == "read_write" and run_config_of(new)["replay_of"] == cli.source.name
    assert cli.http.closed


def test_the_fill_in_needs_prices_before_anything_is_written(cli: Cli, caplog: pytest.LogCaptureFixture) -> None:
    (cli.world.root / "prices.yaml").unlink()
    with caplog.at_level(logging.ERROR):
        assert cli.main("--fill-missing-rerank", "--confirm-cost") == 2
    assert not cli.new_runs and len(cli.world.stubs.pro.sent) == cli.requests


def test_the_fill_in_needs_a_price_for_the_rerank_model(cli: Cli, caplog: pytest.LogCaptureFixture) -> None:
    text = (cli.world.root / "prices.yaml").read_text().replace("  rerank-v5.0-pro: {unit: per_1m_tokens, input: 1.0,", "  rerank-v5.0-pro: {unit: per_1m_tokens, input: null,")
    (cli.world.root / "prices.yaml").write_text(text)
    with caplog.at_level(logging.ERROR):
        assert cli.main("--fill-missing-rerank", "--confirm-cost") == 2
    assert "rerank-v5.0-pro" in caplog.text and not cli.new_runs and len(cli.world.stubs.pro.sent) == cli.requests


def test_the_fill_in_needs_the_api_key_before_any_call(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COHERE_API_KEY")
    assert cli.main("--fill-missing-rerank", "--confirm-cost") == 2
    assert not cli.new_runs and len(cli.world.stubs.pro.sent) == cli.requests


def test_a_failed_fill_in_call_exits_with_one_and_writes_no_run(cli: Cli) -> None:
    from tests.unit.pipelines_world import provider_error

    cli.world.stubs.pro.script.failures = [provider_error("http_503")]
    assert cli.main("--fill-missing-rerank", "--confirm-cost") == 1
    assert not cli.new_runs and not [p for p in cli.world.config.paths.runs_dir.iterdir() if p.name.startswith(".")]


@pytest.mark.parametrize("state", ["variability", "unmaterialised", "unknown"])
def test_a_run_that_cannot_be_replayed_is_refused_before_any_work(cli: Cli, state: str, caplog: pytest.LogCaptureFixture) -> None:
    run_id: Any = "20261201T000000Z"
    if state != "unknown":
        shutil.copytree(cli.source, cli.world.config.paths.runs_dir / run_id)
        (path,) = (cli.world.config.paths.runs_dir / run_id).glob("run_config_*.json")
        update_run_config(
            cli.world.config.paths.runs_dir / run_id, path.stem.removeprefix("run_config_"),
            {"run_mode": "variability"} if state == "variability" else {"materialized": False},
        )  # fmt: skip
    with caplog.at_level(logging.ERROR):
        assert cli.main(run=run_id) == 2
    assert caplog.records and cli.new_modes == [] and not [r for r in cli.new_runs if r.name != run_id]


def test_a_missing_config_file_is_a_refusal(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR):
        assert replay.main(["--config", str(tmp_path / "nope.yaml"), "--run", "X"]) == 2
    assert "file not found" in caplog.text
