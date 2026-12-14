"""``bench data fetch`` command line (DESIGN.md §9.3)."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import pytest

from benchmark.config import Config, ConfigError
from benchmark.datasets.fetch import FetchError
from scripts import data_fetch
from tests.fixture_files import FIXTURE_CONFIG

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _no_log_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_TO_FILE", "0")


def test_the_hatch_eval_script_is_listed() -> None:
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["hatch"]["envs"]["eval"]["scripts"]
    assert scripts["data-fetch"] == "python -m scripts.data_fetch {args}"


@pytest.mark.parametrize(("argv", "expected"), [([], False), (["--allow-large-fetch"], True)])
def test_main_passes_the_config_and_the_large_fetch_flag(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], expected: bool
) -> None:
    calls: list[tuple[Config, bool]] = []
    monkeypatch.setattr(data_fetch, "run_fetch", lambda config, *, allow_large_fetch: calls.append((config, allow_large_fetch)))
    assert data_fetch.main(["--config", str(FIXTURE_CONFIG), *argv]) == 0
    assert len(calls) == 1 and calls[0][1] is expected and calls[0][0].seed == 20261212


@pytest.mark.parametrize(("error", "code"), [(ConfigError("bad"), 2), (FetchError("2 objects failed"), 1)])
def test_main_maps_failures_to_exit_codes(monkeypatch: pytest.MonkeyPatch, error: Exception, code: int) -> None:
    def failing(*_args: Any, **_kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(data_fetch, "run_fetch", failing)
    assert data_fetch.main(["--config", str(FIXTURE_CONFIG)]) == code


def test_main_reports_an_unreadable_config(tmp_path: Path) -> None:
    assert data_fetch.main(["--config", str(tmp_path / "missing.yaml")]) == 2


def test_main_says_config_file_not_found_only_for_the_config_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    missing = tmp_path / "missing.yaml"
    with caplog.at_level("ERROR"):
        assert data_fetch.main(["--config", str(missing)]) == 2
    assert f"config file not found: {missing}" in caplog.text
    caplog.clear()

    def failing_logging(**_kwargs: Any) -> None:
        raise FileNotFoundError(2, "No such file or directory", "logs/elsewhere")

    monkeypatch.setattr(data_fetch, "setup_logging", failing_logging)
    monkeypatch.setattr(data_fetch, "run_fetch", lambda config, *, allow_large_fetch: None)
    with caplog.at_level("ERROR"), pytest.raises(FileNotFoundError, match="elsewhere"):
        data_fetch.main(["--config", str(FIXTURE_CONFIG)])  # not a missing config: it is not reported as one
    assert "config file not found" not in caplog.text


def test_main_logs_to_data_fetch_in_the_configured_logs_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(data_fetch, "setup_logging", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(data_fetch, "run_fetch", lambda config, *, allow_large_fetch: None)
    assert data_fetch.main(["--config", str(FIXTURE_CONFIG)]) == 0
    assert calls == [{"log_dir": Path("logs"), "name": "data_fetch"}]
