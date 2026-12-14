"""``bench data prepare`` command line (DESIGN.md §9.3)."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import pytest

from benchmark.config import Config, ConfigError
from benchmark.datasets.prepare import PrepareError
from scripts import data_prepare
from tests.fixture_files import FIXTURE_CONFIG

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _no_log_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_TO_FILE", "0")


def test_the_hatch_eval_script_is_listed() -> None:
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["hatch"]["envs"]["eval"]["scripts"]
    assert scripts["data-prepare"] == "python -m scripts.data_prepare {args}"


def test_main_runs_prepare_with_the_loaded_config(monkeypatch: pytest.MonkeyPatch) -> None:
    configs: list[Config] = []
    monkeypatch.setattr(data_prepare, "run_prepare", lambda config: configs.append(config) or {})
    assert data_prepare.main(["--config", str(FIXTURE_CONFIG)]) == 0
    assert len(configs) == 1 and configs[0].seed == 20261212


@pytest.mark.parametrize(("error", "code"), [(ConfigError("bad"), 2), (PrepareError("fetch first"), 1)])
def test_main_maps_failures_to_exit_codes(monkeypatch: pytest.MonkeyPatch, error: Exception, code: int) -> None:
    def failing(*_args: Any, **_kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(data_prepare, "run_prepare", failing)
    assert data_prepare.main(["--config", str(FIXTURE_CONFIG)]) == code


def test_main_reports_an_unreadable_config(tmp_path: Path) -> None:
    assert data_prepare.main(["--config", str(tmp_path / "missing.yaml")]) == 2


def test_main_logs_to_data_prepare_in_the_configured_logs_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(data_prepare, "setup_logging", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(data_prepare, "run_prepare", lambda config: {})
    assert data_prepare.main(["--config", str(FIXTURE_CONFIG)]) == 0
    assert calls == [{"log_dir": Path("logs"), "name": "data_prepare"}]


def test_main_says_config_file_not_found_only_for_the_config_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    missing = tmp_path / "missing.yaml"
    with caplog.at_level("ERROR"):
        assert data_prepare.main(["--config", str(missing)]) == 2
    assert f"config file not found: {missing}" in caplog.text
    caplog.clear()

    def failing(*_args: Any, **_kwargs: Any) -> None:
        raise FileNotFoundError(2, "No such file or directory", "logs/elsewhere")

    monkeypatch.setattr(data_prepare, "run_prepare", failing)
    with caplog.at_level("ERROR"), pytest.raises(FileNotFoundError, match="elsewhere"):
        data_prepare.main(["--config", str(FIXTURE_CONFIG)])
    assert "file not found" not in caplog.text
