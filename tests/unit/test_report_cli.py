"""``bench report`` on the summary.json that ``bench analyze`` really writes (DESIGN.md §9.3, §10.4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import scripts.report as report_script
from scripts.analyze import main as analyze_main
from scripts.report import main
from tests.unit.report_world import make_summary
from tests.unit.test_analyze_cli import _args, _world


def _analysed(tmp_path: Path, *, smoke: bool = False) -> tuple[Path, list[str]]:
    world = _world(tmp_path)
    world.run(smoke=smoke, variants=("a-large", "a+r-fast"))
    run_dir = world.only_run()
    assert analyze_main(_args(world, run_dir.name)) == 0
    return run_dir, ["--run", run_dir.name, "--config", str(world.root / "config.yaml")]


def test_report_on_a_real_summary_writes_the_report_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir, args = _analysed(tmp_path)
    monkeypatch.chdir(tmp_path)
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(report_script, "setup_logging", lambda **kwargs: calls.append(kwargs))
    assert main([*args, "--related-run", "20261214T120000Z"]) == 0
    report = run_dir / "report"
    text = (report / "report.md").read_text(encoding="utf-8")
    assert text.startswith(f"# Report: run {run_dir.name}")
    assert "../../20261214T120000Z/report/report.md" in text
    assert (report / "examples.html").is_file() and len(list((report / "plots").iterdir())) == 6
    assert json.loads((run_dir / "summary.json").read_text())["run_id"] == run_dir.name
    (call,) = calls  # the log is logs/report_{ts}.log
    assert call["name"] == "report" and call["log_dir"] == tmp_path / "logs" and len(call["timestamp"]) == len(run_dir.name)


def test_report_on_a_real_smoke_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir, args = _analysed(tmp_path, smoke=True)
    monkeypatch.chdir(tmp_path)
    assert main(args) == 0
    text = (run_dir / "report" / "report.md").read_text(encoding="utf-8")
    assert text.startswith("# Smoke run report:") and "no conclusions" in text and "nan" not in text.lower()


def test_report_without_summary_json_is_refused(tmp_path: Path) -> None:
    run_dir, args = _analysed(tmp_path)
    (run_dir / "summary.json").unlink()
    assert main(args) == 2
    assert not (run_dir / "report").exists()


def test_report_refuses_a_malformed_related_run_before_writing(tmp_path: Path) -> None:
    run_dir, args = _analysed(tmp_path)
    assert main([*args, "--related-run", "../x"]) == 2
    assert not (run_dir / "report").exists()


def test_report_refuses_a_missing_example_image(tmp_path: Path) -> None:
    run_dir, args = _analysed(tmp_path)
    summary = json.loads((run_dir / "summary.json").read_text())
    nowhere = str(tmp_path / "nowhere.jpg")
    summary["examples"] = make_summary(dict.fromkeys(("query", "catalog_a", "catalog_b", "correct"), nowhere))["examples"]
    (run_dir / "summary.json").write_text(json.dumps(summary))
    assert main(args) == 2
    assert not (run_dir / "report" / "report.md").exists()
