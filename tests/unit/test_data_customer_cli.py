"""``bench data customer`` command line (DESIGN.md §3.8, §9.3)."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import pytest

from benchmark.config import Config, ConfigError
from benchmark.datasets.customer import CustomerError
from benchmark.datasets.prepared import PreparedDataError
from scripts import data_customer
from tests.fixture_files import FIXTURE_CONFIG

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _no_log_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_TO_FILE", "0")


def test_the_hatch_eval_script_is_listed() -> None:
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["hatch"]["envs"]["eval"]["scripts"]
    assert scripts["data-customer"] == "python -m scripts.data_customer {args}"


def test_fetch_passes_the_count(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Config, int]] = []
    monkeypatch.setattr(data_customer, "fetch_candidates", lambda config, count: calls.append((config, count)))
    assert data_customer.main(["--config", str(FIXTURE_CONFIG), "--fetch", "2600"]) == 0
    assert len(calls) == 1 and calls[0][1] == 2600 and calls[0][0].seed == 20261212


def test_build_runs_the_build(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Config] = []
    monkeypatch.setattr(data_customer, "build_customer", lambda config: calls.append(config) or {})
    monkeypatch.setattr(data_customer, "fetch_candidates", lambda *_a, **_k: pytest.fail("--build must not fetch"))
    assert data_customer.main(["--config", str(FIXTURE_CONFIG), "--build"]) == 0
    assert len(calls) == 1


@pytest.mark.parametrize("argv", [[], ["--build", "--fetch", "5"], ["--fetch", "0"], ["--fetch", "-3"], ["--fetch", "many"]])
def test_exactly_one_step_and_a_positive_count_are_required(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(data_customer, "fetch_candidates", lambda *_a, **_k: pytest.fail("nothing may run"))
    monkeypatch.setattr(data_customer, "build_customer", lambda *_a, **_k: pytest.fail("nothing may run"))
    with pytest.raises(SystemExit) as stop:
        data_customer.main(["--config", str(FIXTURE_CONFIG), *argv])
    assert stop.value.code == 2


@pytest.mark.parametrize(
    ("error", "code"),
    [(ConfigError("bad"), 2), (PreparedDataError("run prepare"), 2), (CustomerError("labels.csv line 3: bad"), 1)],
)
def test_main_maps_failures_to_exit_codes(monkeypatch: pytest.MonkeyPatch, error: Exception, code: int) -> None:
    def failing(*_args: Any, **_kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(data_customer, "build_customer", failing)
    assert data_customer.main(["--config", str(FIXTURE_CONFIG), "--build"]) == code


def test_main_reports_an_unreadable_config(tmp_path: Path) -> None:
    assert data_customer.main(["--config", str(tmp_path / "missing.yaml"), "--build"]) == 2


def test_main_logs_to_data_customer_in_the_configured_logs_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(data_customer, "setup_logging", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(data_customer, "build_customer", lambda config: {})
    assert data_customer.main(["--config", str(FIXTURE_CONFIG), "--build"]) == 0
    assert calls == [{"log_dir": Path("logs"), "name": "data_customer"}]
