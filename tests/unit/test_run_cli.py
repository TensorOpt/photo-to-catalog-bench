"""``bench run`` end to end with stubbed clients: modes, the budget guard, exit codes and invalid combinations
(DESIGN.md §9.3, §9.4 `run`, §9.6). No network and no paid call: the client factory and the HTTP client are stubs."""

from __future__ import annotations

import logging
import shutil
import tomllib
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import faiss
import pytest

from benchmark import runner
from benchmark.common.cache import CacheMode
from benchmark.config import ConfigError
from benchmark.providers.local_image import LocalEmbeddingError
from benchmark.variability_run import plan_variability
from scripts import run
from tests.unit.index_world import ROOT
from tests.unit.runner_world import (
    GPU_RUN_PRICES,
    Killed,
    RunWorld,
    build_run_world,
    read_csv_rows,
    read_jsonl,
    run_config_of,
    write_prices,
    write_run_prices,
)

PER_QUERY_TOTAL = 0.075798  # (6 measured + 3 warm-up) x 0.008422, the stub usage at RUN_PRICES


class FakeHttp:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class Cli:
    """A world with its config and prices on disk, and ``run.main`` pointed at its stub models."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch, **world: Any) -> None:
        self.world: RunWorld = build_run_world(root, **{"n_smoke": 2, **world})
        self.http = FakeHttp()
        self.starts = 0
        write_run_prices(root)
        monkeypatch.setattr(run, "make_http_client", lambda _config: self.http)
        monkeypatch.setattr(run, "make_client_factory", lambda _config, _http: self.world.stubs.factory)
        monkeypatch.setattr(run, "utc_now", self._utc_now)
        monkeypatch.setattr(run, "load_variant", self.world.loader)

    def _utc_now(self) -> datetime:
        self.starts += 1
        return datetime(2026, 12, 14, 10, 0, 0, tzinfo=UTC) + timedelta(minutes=self.starts)

    def main(self, *args: str) -> int:
        return run.main(["--config", str(self.world.root / "config.yaml"), "--prices", str(self.world.root / "prices.yaml"), *args])

    @property
    def calls(self) -> int:
        return self.world.stubs.captioner.calls

    @property
    def runs(self) -> list[Path]:
        return self.world.runs


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_TO_FILE", "0")
    monkeypatch.setenv("COHERE_API_KEY", "test-key-not-real")
    monkeypatch.setenv("VLM_API_KEY", "test-key-not-real")


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Cli:
    return Cli(tmp_path, monkeypatch)


def test_the_hatch_eval_script_is_listed() -> None:
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["hatch"]["envs"]["eval"]["scripts"]
    assert scripts["run"] == "python -m scripts.run {args}"


# --- invalid combinations fail before any work ---------------------------------------------------

INVALID = [
    ["--smoke", "--resume", "X"],
    ["--smoke", "--materialize", "X"],
    ["--resume", "X", "--materialize", "Y"],
    ["--resume", "X", "--query-set", "mvr"],
    ["--resume", "X", "--gallery", "full"],
    ["--resume", "X", "--variant", "a+r-fast"],
    ["--materialize", "X", "--query-set", "spin"],
    ["--materialize", "X", "--gallery", "small"],
    ["--materialize", "X", "--variant", "a-large"],
    ["--query-set", "mvr", "--gallery", "small-spin"],
    ["--query-set", "spin", "--gallery", "small-mvr"],
    ["--gallery", "small-spin"],  # the default query set is mvr
    ["--smoke", "--query-set", "spin"],
    ["--smoke", "--query-set", "customer"],
    ["--query-set", "customer", "--gallery", "small"],  # the customer set has no small gallery (DESIGN.md §3.8)
    ["--query-set", "customer", "--gallery", "small-mvr"],
    ["--query-set", "customer", "--gallery", "small-spin"],
    ["--materialize", "X", "--query-set", "customer"],
    ["--smoke", "--gallery", "small-spin"],
    ["--smoke", "--confirm-cost"],
    ["--smoke", "--estimate-from", "X"],
    ["--materialize", "X", "--confirm-cost"],
    ["--materialize", "X", "--estimate-from", "Y"],
    ["--variability", "X", "--query-set", "mvr"],
    ["--variability", "X", "--gallery", "full"],
    ["--variability", "X", "--variant", "a-large"],
    ["--variability", "X", "--smoke"],
    ["--variability", "X", "--resume", "Y"],
    ["--variability", "X", "--materialize", "Y"],
    ["--variability", "X", "--estimate-from", "Y"],
]


@pytest.mark.parametrize("arguments", INVALID, ids=[" ".join(a) for a in INVALID])
def test_an_invalid_combination_fails_at_once_before_any_work(cli: Cli, arguments: list[str], caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR):
        assert cli.main(*arguments) == 2
    assert caplog.records and cli.calls == 0 and not cli.runs
    assert not (cli.world.root / "cache").exists() and cli.starts == 1  # no cache file, no run directory


FLAG_WITH_SOURCE = [
    (["--resume", "{src}", "--query-set", "mvr"], "--query-set"),
    (["--resume", "{src}", "--gallery", "full"], "--gallery"),
    (["--resume", "{src}", "--variant", "a+r-fast"], "--variant"),
    (["--materialize", "{src}", "--query-set", "spin"], "--query-set"),
    (["--materialize", "{src}", "--gallery", "small"], "--gallery"),
    (["--materialize", "{src}", "--variant", "a-large"], "--variant"),
    (["--variability", "{src}", "--query-set", "mvr"], "--query-set"),
    (["--variability", "{src}", "--gallery", "full"], "--gallery"),
    (["--variability", "{src}", "--variant", "a-large"], "--variant"),
    (["--variability", "{src}", "--estimate-from", "{src}"], "--estimate-from"),
    (["--variability", "{src}", "--smoke"], "--smoke"),
    (["--variability", "{src}", "--resume", "{src}"], "--resume"),
    (["--variability", "{src}", "--materialize", "{src}"], "--materialize"),
]


@pytest.mark.parametrize("arguments, flag", FLAG_WITH_SOURCE, ids=[" ".join(a) for a, _ in FLAG_WITH_SOURCE])
def test_a_flag_that_clashes_with_a_mode_is_refused_for_that_reason_even_when_the_run_exists(
    cli: Cli, arguments: list[str], flag: str, caplog: pytest.LogCaptureFixture
) -> None:
    assert cli.main("--smoke") == 0
    source = cli.runs[-1].name  # a real run: only the combination can be what is refused
    calls, runs = cli.calls, len(cli.runs)
    with caplog.at_level(logging.ERROR):
        assert cli.main(*[source if a == "{src}" else a for a in arguments]) == 2
    assert "cannot be combined" in caplog.text and flag in caplog.text
    assert cli.calls == calls and len(cli.runs) == runs


def test_a_large_needs_its_model_in_the_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    cli = Cli(tmp_path, monkeypatch, large=False)
    with caplog.at_level(logging.ERROR):
        assert cli.main("--variant", "a-large") == 2
    assert "a-large" in caplog.text and not cli.runs


def test_a_missing_config_or_prices_file_is_a_refusal(cli: Cli, tmp_path: Path) -> None:
    assert run.main(["--config", str(tmp_path / "nope.yaml")]) == 2
    (cli.world.root / "prices.yaml").unlink()
    assert cli.main("--smoke") == 2 and not cli.runs and cli.calls == 0


# --- the guard -----------------------------------------------------------------------------------


def test_prices_are_checked_before_any_paid_call(cli: Cli, caplog: pytest.LogCaptureFixture) -> None:
    write_prices(cli.world.root)  # the embedding model only
    with caplog.at_level(logging.ERROR):
        assert cli.main("--smoke") == 2
    assert "vlm-stub" in caplog.text and cli.calls == 0 and not cli.runs


def test_a_missing_api_key_is_a_refusal_before_the_run_directory_exists(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLM_API_KEY")
    assert cli.main("--smoke") == 2 and not cli.runs and not (cli.world.root / "cache").exists()


def test_a_measured_run_without_a_smoke_run_asks_for_one(cli: Cli, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR):
        assert cli.main("--confirm-cost") == 2
    assert "bench run --smoke" in caplog.text and cli.calls == 0 and not cli.runs


def test_a_smoke_run_needs_no_confirm_cost_and_is_the_source_of_estimates(cli: Cli) -> None:
    assert cli.main("--smoke") == 0
    (smoke,) = cli.runs
    assert run_config_of(smoke)["run_mode"] == "smoke" and cli.world.stubs.modes == [CacheMode.READ_WRITE] and cli.http.closed


def test_a_measured_run_prints_the_estimate_and_stops_without_confirm_cost(cli: Cli, caplog: pytest.LogCaptureFixture) -> None:
    cli.main("--smoke")
    calls = cli.calls
    with caplog.at_level(logging.INFO):
        assert cli.main() == 0
    assert f"{PER_QUERY_TOTAL:.4f} USD" in caplog.text and "--confirm-cost" in caplog.text and "6 queries + 3 warm-up" in caplog.text
    assert cli.calls == calls and len(cli.runs) == 1  # nothing ran


@pytest.mark.parametrize("arguments", [["--query-set", "customer"], ["--query-set", "customer", "--gallery", "full"]])
def test_a_customer_run_estimates_from_the_mvr_smoke_run_and_counts_its_queries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, arguments: list[str]
) -> None:
    cli = Cli(tmp_path, monkeypatch, with_customer=True, n_measured=6)
    cli.main("--smoke")
    calls = cli.calls
    with caplog.at_level(logging.INFO):
        assert cli.main(*arguments) == 0
    assert f"{PER_QUERY_TOTAL:.4f} USD" in caplog.text and "6 queries + 3 warm-up" in caplog.text
    assert cli.calls == calls and len(cli.runs) == 1  # stopped at the estimate


def test_a_measured_run_with_confirm_cost_runs_in_write_only_mode_after_the_estimate(cli: Cli, caplog: pytest.LogCaptureFixture) -> None:
    cli.main("--smoke")
    with caplog.at_level(logging.INFO):
        assert cli.main("--confirm-cost") == 0
    smoke, measured = cli.runs
    assert f"{PER_QUERY_TOTAL:.4f} USD" in caplog.text and smoke.name in caplog.text
    config = run_config_of(measured)
    assert config["run_mode"] == "measured" and config["cache"]["mode"] == "write_only" and config["materialized"] is True
    assert cli.world.stubs.modes == [CacheMode.READ_WRITE, CacheMode.WRITE_ONLY]
    assert len(read_csv_rows(next(measured.glob("per_query_*.csv")))) == 6


def test_a_smoke_run_with_a_failure_is_never_chosen_by_the_guard(cli: Cli, caplog: pytest.LogCaptureFixture) -> None:
    cli.world.stubs.act_on(min(cli.world.smoke), "fail500")
    assert cli.main("--smoke") == 0
    with caplog.at_level(logging.ERROR):
        assert cli.main("--confirm-cost") == 2
    assert "smoke" in caplog.text and len(cli.runs) == 1


def test_estimate_from_names_the_smoke_run_to_use(cli: Cli, caplog: pytest.LogCaptureFixture) -> None:
    cli.main("--smoke")
    cli.world.config.paths.cache_file.unlink()
    cli.world.stubs.act_on(min(cli.world.smoke), "fail500")
    cli.main("--smoke")  # a newer, ineligible one
    good, _ = cli.runs
    with caplog.at_level(logging.INFO):
        assert cli.main("--estimate-from", good.name) == 0
    assert good.name in caplog.text
    with caplog.at_level(logging.ERROR):
        assert cli.main("--estimate-from", "20000101T000000Z", "--confirm-cost") == 2
    assert len(cli.runs) == 2


def test_a_smoke_run_in_the_small_gallery_resolves_to_small_mvr(cli: Cli, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR):
        assert cli.main("--smoke", "--gallery", "small") == 2  # the world builds no small index: refused after resolving
    assert "small-mvr" in caplog.text


# --- exit codes ----------------------------------------------------------------------------------


def test_a_failure_rate_above_the_limit_exits_non_zero_with_every_artifact(cli: Cli) -> None:
    cli.main("--smoke")
    cli.world.stubs.act_on(cli.world.measured[0], "fail_image")
    assert cli.main("--confirm-cost") == 1
    assert {"per_query", "result", "calls", "query_vectors"} <= {p.name.rsplit("_", 1)[0] for p in cli.runs[-1].iterdir()}


def test_a_smoke_run_stopped_by_empty_output_exits_non_zero(cli: Cli) -> None:
    cli.world.stubs.act_on(min(cli.world.smoke), "empty_output")
    cli.world.stubs.act_on(max(cli.world.smoke), "empty_output")
    assert cli.main("--smoke") == 1
    (smoke,) = cli.runs
    assert run_config_of(smoke)["estimate_eligible"] is False and run_config_of(smoke)["materialized"] is True


def test_a_proxy_cache_hit_exits_non_zero_and_a_resume_continues_after_the_fix(cli: Cli, caplog: pytest.LogCaptureFixture) -> None:
    cli.main("--smoke")
    order = [row.query_id for row, _ in run.plan_run(cli.world.config, smoke=False, query_set="mvr", gallery="full").queries]
    cli.world.stubs.act_on(order[2], "hit")
    with caplog.at_level(logging.ERROR):
        assert cli.main("--confirm-cost") == 1
    assert "proxy cache" in caplog.text and cli.http.closed
    measured = cli.runs[-1]
    assert run_config_of(measured)["materialized"] is False
    cli.world.stubs.plan.clear()
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert cli.main("--resume", measured.name) == 0  # no --confirm-cost: the run's approval is inherited
    assert "4 queries + 3 warm-up" in caplog.text  # the estimate of what is left, warm-up included
    assert run_config_of(measured)["materialized"] is True and len(read_csv_rows(next(measured.glob("per_query_*.csv")))) == 6


def test_a_resume_without_a_matching_smoke_run_logs_that_no_estimate_is_available_and_continues(
    cli: Cli, caplog: pytest.LogCaptureFixture
) -> None:
    cli.main("--smoke")
    (smoke,) = cli.runs
    cli.world.stubs.act_on(cli.world.measured[0], "kill")
    with pytest.raises(Killed):
        cli.main("--confirm-cost")
    cli.world.stubs.plan.clear()
    measured = cli.runs[-1]
    shutil.rmtree(smoke)  # the estimate's source is gone
    with caplog.at_level(logging.INFO):
        assert cli.main("--resume", measured.name) == 0  # the approval is inherited (DESIGN.md §9.6)
    assert "no estimate is available" in caplog.text and "run --smoke" not in caplog.text
    assert run_config_of(measured)["materialized"] is True and len(read_csv_rows(next(measured.glob("per_query_*.csv")))) == 6


def test_a_new_run_without_a_matching_smoke_run_is_still_refused(cli: Cli, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR):
        assert cli.main("--confirm-cost") == 2
    assert "run `bench run --smoke` first" in caplog.text and cli.calls == 0


def test_a_second_run_in_the_same_second_is_refused_before_any_client_and_names_the_directory(
    cli: Cli, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    moment = datetime(2026, 12, 14, 10, 0, 0, tzinfo=UTC)
    monkeypatch.setattr(run, "utc_now", lambda: moment)
    assert cli.main("--smoke") == 0
    (first,) = cli.runs
    built: list[str] = []
    monkeypatch.setattr(run, "make_client_factory", lambda *_: built.append("factory") or cli.world.stubs.factory)
    calls, before = cli.calls, {path.name: path.read_bytes() for path in first.iterdir()}
    with caplog.at_level(logging.ERROR):
        assert cli.main("--smoke") == 2
    assert str(first) in caplog.text and "Traceback" not in caplog.text
    assert built == [] and cli.calls == calls and cli.runs == [first]
    assert {path.name: path.read_bytes() for path in first.iterdir()} == before  # the finished run is untouched


def test_a_refused_open_weight_run_loads_no_model_and_writes_no_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli = Cli(tmp_path, monkeypatch, variant_indexes=("b-dinov2",))
    write_run_prices(tmp_path, GPU_RUN_PRICES)
    moment = datetime(2026, 12, 14, 10, 0, 0, tzinfo=UTC)
    monkeypatch.setattr(run, "utc_now", lambda: moment)
    assert cli.main("--smoke") == 0
    cli.world.loader.calls.clear()  # type: ignore[union-attr]
    started: list[object] = []
    monkeypatch.setattr(run, "setup_logging", lambda **kwargs: started.append(kwargs))
    assert cli.main("--smoke", "--variant", "b-dinov2") == 2
    assert cli.world.loader.calls == [] and started == []


def test_resume_with_a_bad_estimate_from_is_refused(cli: Cli, caplog: pytest.LogCaptureFixture) -> None:
    cli.main("--smoke")
    cli.world.stubs.act_on(cli.world.measured[0], "kill")
    with pytest.raises(Killed):
        cli.main("--confirm-cost")
    cli.world.stubs.plan.clear()
    measured = cli.runs[-1]
    with caplog.at_level(logging.ERROR):
        assert cli.main("--resume", measured.name, "--estimate-from", "20000101T000000Z") == 2
    assert "--estimate-from" in caplog.text


def test_a_variability_run_in_the_same_second_as_an_existing_run_is_refused(
    cli: Cli, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    source = measured_run(cli)
    monkeypatch.setattr(run, "utc_now", lambda: datetime.strptime(source.name, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC))
    calls = cli.calls
    with caplog.at_level(logging.ERROR):
        assert cli.main("--variability", source.name, "--confirm-cost") == 2
    assert str(source) in caplog.text and cli.calls == calls


def test_materialize_of_a_replay_is_refused_for_that_reason(cli: Cli, caplog: pytest.LogCaptureFixture) -> None:
    assert cli.main("--smoke") == 0
    (smoke,) = cli.runs
    config_path = next(smoke.glob("run_config_*.json"))
    config_path.write_text(config_path.read_text().replace('"run_mode": "smoke"', '"run_mode": "replay"'))
    with caplog.at_level(logging.ERROR):
        assert cli.main("--materialize", smoke.name) == 2
    assert "replay" in caplog.text and "materialised when it finishes" in caplog.text and "Traceback" not in caplog.text


def test_a_resume_checks_prices_and_the_config_first(cli: Cli, caplog: pytest.LogCaptureFixture) -> None:
    cli.main("--smoke")
    cli.world.stubs.act_on(cli.world.measured[0], "kill")
    with pytest.raises(Killed):
        cli.main("--confirm-cost")
    cli.world.stubs.plan.clear()
    measured = cli.runs[-1]
    calls = cli.calls
    write_prices(cli.world.root)
    with caplog.at_level(logging.ERROR):
        assert cli.main("--resume", measured.name) == 2
    assert "vlm-stub" in caplog.text and cli.calls == calls
    write_run_prices(cli.world.root)
    config_text = (cli.world.root / "config.yaml").read_text()
    (cli.world.root / "config.yaml").write_text(config_text.replace("max_failure_rate: 0.02", "max_failure_rate: 0.5"))
    assert cli.main("--resume", measured.name) == 2 and cli.calls == calls


def test_resume_of_a_missing_run_is_a_refusal(cli: Cli) -> None:
    assert cli.main("--resume", "20000101T000000Z") == 2 and cli.calls == 0


def test_materialize_rebuilds_the_files_of_a_killed_run_without_any_call(cli: Cli) -> None:
    cli.main("--smoke")
    cli.world.stubs.act_on(cli.world.measured[0], "kill")
    with pytest.raises(Killed):
        cli.main("--confirm-cost")
    cli.world.stubs.plan.clear()
    killed = cli.runs[-1]
    calls = cli.calls
    assert cli.main("--materialize", killed.name) == 0
    assert cli.calls == calls and run_config_of(killed)["materialized"] is True
    assert len([c for c in read_jsonl(next(killed.glob("calls_*.jsonl"))) if c["phase"] == "warmup"]) > 0
    assert cli.main("--materialize", "20000101T000000Z") == 2


def test_the_log_file_is_named_after_the_run(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(run, "setup_logging", lambda **kwargs: seen.append(kwargs))
    cli.main("--smoke")
    (smoke,) = cli.runs
    assert seen == [{"log_dir": cli.world.config.paths.logs_dir, "timestamp": smoke.name, "name": "run"}]


def test_the_cli_never_builds_a_client_before_the_guard_has_passed(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[Callable[..., Any]] = []
    monkeypatch.setattr(run, "make_client_factory", lambda *_: built.append(run.make_client_factory) or cli.world.stubs.factory)
    cli.main("--confirm-cost")  # no smoke run: refused
    cli.main()  # still none
    assert built == [] and not cli.http.closed


# --- the caption variability run (DESIGN.md §5.8, §9.3, §9.6) ---------------------------------------

VARIABILITY_TOTAL = 0.004222 * 18  # 6 queries x 3 repeats at the stub usage of one caption and one caption embedding


def measured_run(cli: Cli) -> Path:
    """A finished measured run (after the smoke run its estimate needs) to make a variability run from."""
    assert cli.main("--smoke") == 0 and cli.main("--confirm-cost") == 0
    return cli.runs[-1]


def test_a_variability_run_prints_the_estimate_and_stops_without_confirm_cost(cli: Cli, caplog: pytest.LogCaptureFixture) -> None:
    source = measured_run(cli)
    calls = cli.calls
    with caplog.at_level(logging.INFO):
        assert cli.main("--variability", source.name) == 0
    assert f"{VARIABILITY_TOTAL:.4f} USD" in caplog.text and "18 caption calls + 0 warm-up" in caplog.text
    assert source.name in caplog.text and "--confirm-cost" in caplog.text
    assert cli.calls == calls and cli.runs == [*cli.runs[:2]] and len(cli.runs) == 2  # nothing ran, no run directory


def test_a_variability_run_with_confirm_cost_runs_write_only_and_writes_the_reduced_artifact_set(cli: Cli, caplog: pytest.LogCaptureFixture) -> None:
    source = measured_run(cli)
    calls = cli.calls
    with caplog.at_level(logging.INFO):
        assert cli.main("--variability", source.name, "--confirm-cost") == 0
    var = cli.runs[-1]
    assert cli.calls == calls + 18 and cli.world.stubs.modes[-1] is CacheMode.WRITE_ONLY and cli.http.closed
    config = run_config_of(var)
    assert config["run_mode"] == "variability" and config["variability_of"] == source.name and config["materialized"] is True
    assert {p.name.rsplit("_", 1)[0] for p in var.iterdir()} == {"run_config", "progress.jsonl", "variability", "result", "calls"}
    assert len(read_csv_rows(next(var.glob("variability_*.csv")))) == 18


def test_the_variability_guard_checks_the_source_the_prices_and_the_keys_before_any_call(
    cli: Cli, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    source = measured_run(cli)
    calls, runs = cli.calls, len(cli.runs)
    with caplog.at_level(logging.ERROR):
        assert cli.main("--variability", "20000101T000000Z", "--confirm-cost") == 2  # no such run
        assert cli.main("--variability", cli.runs[0].name, "--confirm-cost") == 2  # the smoke run is not a measured one
    write_prices(cli.world.root)  # the embedding model only
    assert cli.main("--variability", source.name, "--confirm-cost") == 2 and "vlm-stub" in caplog.text
    write_run_prices(cli.world.root)
    monkeypatch.delenv("VLM_API_KEY")
    assert cli.main("--variability", source.name, "--confirm-cost") == 2
    monkeypatch.setenv("VLM_API_KEY", "test-key-not-real")
    monkeypatch.delenv("COHERE_API_KEY")
    assert cli.main("--variability", source.name, "--confirm-cost") == 2
    assert cli.calls == calls and len(cli.runs) == runs


def test_a_variability_run_needs_no_rerank_key(cli: Cli) -> None:
    source = measured_run(cli)
    path = cli.world.root / "config.yaml"
    text, key = path.read_text(), "api_key: ${COHERE_API_KEY}"
    second = text.index(key, text.index(key) + 1)  # the rerank model's key now names a variable that is not set
    path.write_text(text[:second] + "api_key: ${RERANK_KEY_NOT_SET}" + text[second + len(key) :])
    assert cli.main("--variability", source.name, "--confirm-cost") == 0
    assert cli.main("--smoke") == 2  # a run that reranks does need it
def test_an_interrupted_variability_run_is_resumed_without_confirm_cost_and_materialised_on_request(
    cli: Cli, caplog: pytest.LogCaptureFixture
) -> None:
    source = measured_run(cli)
    order = [image.query_id for image, repeat in plan_variability(cli.world.config, source.name).pairs if repeat == 0]
    cli.world.stubs.act_on(order[4], "kill")
    with pytest.raises(Killed):
        cli.main("--variability", source.name, "--confirm-cost")
    cli.world.stubs.plan.clear()
    var = cli.runs[-1]
    assert run_config_of(var)["materialized"] is False
    assert cli.main("--materialize", var.name) == 0  # the pairs written so far
    assert len(read_csv_rows(next(var.glob("variability_*.csv")))) == 12
    calls = cli.calls
    with caplog.at_level(logging.INFO):
        assert cli.main("--resume", var.name) == 0  # no --confirm-cost: the run's approval is inherited
    assert "6 caption calls" in caplog.text and cli.calls == calls + 6  # 2 queries x 3 repeats were left
    assert run_config_of(var)["materialized"] is True and len(read_csv_rows(next(var.glob("variability_*.csv")))) == 18


def test_a_proxy_cache_hit_exits_non_zero_for_a_variability_run(cli: Cli, caplog: pytest.LogCaptureFixture) -> None:
    source = measured_run(cli)
    order = [image.query_id for image, repeat in plan_variability(cli.world.config, source.name).pairs if repeat == 0]
    cli.world.stubs.act_on(order[1], "hit")
    with caplog.at_level(logging.ERROR):
        assert cli.main("--variability", source.name, "--confirm-cost") == 1
    assert "proxy cache" in caplog.text and cli.http.closed and run_config_of(cli.runs[-1])["materialized"] is False


def test_a_changed_faiss_thread_count_stops_the_run_with_exit_1_and_a_log_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cli = Cli(tmp_path, monkeypatch)

    def reset(threads: int) -> None:
        faiss.omp_set_num_threads(threads + 1)

    before = faiss.omp_get_max_threads()
    monkeypatch.setattr(runner, "apply_faiss_threads", reset)
    try:
        with caplog.at_level(logging.ERROR):
            assert cli.main("--smoke") == 1
    finally:
        faiss.omp_set_num_threads(before)
    assert "faiss_threads" in caplog.text and cli.http.closed


# --- open-weight variants ------------------------------------------------------------------------


def test_a_variant_smoke_and_measured_run_through_the_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    cli = Cli(tmp_path, monkeypatch, variant_indexes=("b-dinov2",))
    write_run_prices(tmp_path, GPU_RUN_PRICES)
    assert cli.main("--smoke", "--variant", "b-dinov2") == 0
    assert run_config_of(cli.runs[0])["variants"] == ["b-dinov2"] and cli.world.loader.calls == ["b-dinov2"]
    assert cli.world.loader.threads == [1]  # search.faiss_threads, given to the loader (DESIGN.md §5.3)
    with caplog.at_level(logging.INFO):
        assert cli.main("--variant", "b-dinov2") == 0  # the estimate, without --confirm-cost
    assert "b-dinov2 gpu (lower bound)" in caplog.text and len(cli.runs) == 1
    assert cli.main("--variant", "b-dinov2", "--confirm-cost") == 0
    measured = run_config_of(cli.runs[-1])
    assert measured["run_mode"] == "measured" and measured["gpu"]["type"] == "NVIDIA L4" and "b-dinov2" in measured["resolved_models"]


def test_a_variant_run_needs_the_gpu_price_and_stops_before_any_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    cli = Cli(tmp_path, monkeypatch, variant_indexes=("b-dinov2",))
    with caplog.at_level(logging.ERROR):
        assert cli.main("--smoke", "--variant", "b-dinov2") == 2
    assert "gpu.price_per_hour" in caplog.text and cli.calls == 0 and not cli.runs


def test_a_variant_without_its_index_is_refused_before_any_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    cli = Cli(tmp_path, monkeypatch)  # no variant index built
    write_run_prices(tmp_path, GPU_RUN_PRICES)
    with caplog.at_level(logging.ERROR):
        assert cli.main("--smoke", "--variant", "b-siglip2") == 2
    assert "build the index" in caplog.text and cli.calls == 0 and not cli.runs


def test_a_machine_without_a_gpu_is_refused_before_any_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    cli = Cli(tmp_path, monkeypatch, variant_indexes=("b-dinov2",))
    write_run_prices(tmp_path, GPU_RUN_PRICES)

    def no_gpu(variant: str, config: object, faiss_threads: int) -> object:
        raise ConfigError(f"variant {variant} runs on a GPU, but torch.cuda.is_available() is False: it needs a CUDA device")

    monkeypatch.setattr(run, "load_variant", no_gpu)
    with caplog.at_level(logging.ERROR):
        assert cli.main("--smoke", "--variant", "b-dinov2") == 2
    assert "CUDA" in caplog.text and cli.calls == 0 and not cli.runs


def test_prices_are_checked_before_the_open_weight_model_is_loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli = Cli(tmp_path, monkeypatch, variant_indexes=("b-dinov2",))  # RUN_PRICES has no GPU price
    assert cli.main("--smoke", "--variant", "b-dinov2") == 2
    assert cli.world.loader.calls == []


def test_a_resume_on_another_device_is_refused_before_any_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    cli = Cli(tmp_path, monkeypatch, variant_indexes=("b-dinov2",))
    write_run_prices(tmp_path, GPU_RUN_PRICES)
    cli.world.loader.fail_on_call = 2
    assert cli.main("--smoke", "--variant", "b-dinov2") == 1
    (run_dir,) = cli.runs
    assert run_config_of(run_dir)["resolved_models"]["b-dinov2"]["device"] == "cuda" and run_config_of(run_dir)["gpu"]["device"] == "cuda"
    cli.world.loader.fail_on_call = None
    cli.world.loader.device = "mps"
    calls_before = cli.calls
    with caplog.at_level(logging.ERROR):
        assert cli.main("--resume", run_dir.name) == 2
    assert "differ from the ones the run started with" in caplog.text and cli.calls == calls_before


def test_an_index_built_on_one_device_is_not_found_on_the_other(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    cli = Cli(tmp_path, monkeypatch, variant_indexes=("b-dinov2",))  # built for the stub's device, cuda
    write_run_prices(tmp_path, GPU_RUN_PRICES)
    cli.world.loader.device = "mps"
    with caplog.at_level(logging.ERROR):
        assert cli.main("--smoke", "--variant", "b-dinov2") == 2
    assert "build the index" in caplog.text and cli.calls == 0 and not cli.runs


@pytest.mark.parametrize("failure", [RuntimeError("CUDA out of memory"), LocalEmbeddingError("not finite")])
def test_a_local_model_error_exits_1_logs_it_and_resume_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    cli = Cli(tmp_path, monkeypatch, variant_indexes=("b-dinov2",))
    write_run_prices(tmp_path, GPU_RUN_PRICES)
    cli.world.loader.fail_on_call = 2
    cli.world.loader.failure = failure
    assert cli.main("--smoke", "--variant", "b-dinov2") == 1
    assert "a local model failed" in caplog.text and str(failure) in caplog.text
    (run_dir,) = cli.runs
    assert len(read_jsonl(run_dir / "progress.jsonl")) == 1  # the first query is kept
    cli.world.loader.fail_on_call = None
    assert cli.main("--resume", run_dir.name) == 0
