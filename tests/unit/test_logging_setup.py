"""``setup_logging`` file naming (DESIGN.md §9.3, §10.4)."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

from benchmark.common import logging_setup


@pytest.fixture(autouse=True)
def _fresh_logging(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    monkeypatch.setattr(logging_setup, "_configured", False)
    monkeypatch.setattr(logging_setup, "_log_path", None)
    monkeypatch.delenv("LOG_TO_FILE", raising=False)
    yield
    for handler in root.handlers[:]:
        if handler not in handlers:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(level)


def test_the_log_file_is_named_run_by_default(tmp_path: Path) -> None:
    assert logging_setup.setup_logging(log_dir=tmp_path, timestamp="20261212T000000Z") == tmp_path / "run_20261212T000000Z.log"


@pytest.mark.parametrize("name", ["data_fetch", "data_prepare"])
def test_the_log_file_carries_the_name_of_the_command(tmp_path: Path, name: str) -> None:
    path = logging_setup.setup_logging(log_dir=tmp_path, timestamp="20261212T000000Z", name=name)
    assert path == tmp_path / f"{name}_20261212T000000Z.log"
    logging_setup.get_logger("probe").warning("hello %s", name)
    assert f"hello {name}" in path.read_text(encoding="utf-8")
