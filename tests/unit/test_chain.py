"""One real chain: a measured stub run, ``analyze`` and ``report`` as the commands run them (DESIGN.md §9.3, §10.4).

Nothing here is a fixture ``summary.json``: the report reads what ``analyze`` wrote from the run the stubbed runner
materialised. The two commands also run in one process, so each must get its own log file.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from scripts.analyze import main as analyze_main
from scripts.report import main as report_main
from tests.unit.test_analyze_cli import _args, _world


def test_a_measured_stub_run_goes_through_analyze_and_report_in_one_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = _world(tmp_path)
    failing = world.measured[0]
    world.stubs.act_on(failing, "fail_image")  # B and C have no result for this query
    world.run(variants=("a-large", "a+r-fast"))
    run_dir = world.only_run()
    monkeypatch.chdir(tmp_path)  # the report reads the example images by their relative paths

    assert analyze_main([*_args(world, run_dir.name), "--allow-high-failure-rate"]) == 0
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert report_main(["--run", run_dir.name, "--config", str(world.root / "config.yaml")]) == 0

    text = (run_dir / "report" / "report.md").read_text(encoding="utf-8")
    assert summary["flags"]["allow_high_failure_rate"] is True and "Analysed above the failure limit" in text
    assert summary["systems"]["B"]["failed_query_ids"] == [failing]
    assert f"`{failing}`" in text.split("# Technical appendix")[1]  # the appendix names the query behind the failure count
    ci = f"{summary['settings']['ci_level'] * 100:g}%"  # the real config's level, read from summary.json
    assert f"{ci} bootstrap confidence intervals" in text
    assert set(summary["systems"]) == {"A", "A+R", "B", "C", "a-large", "a+r-fast"}
    for name in ("hit_at_k", "latency_ecdf", "cost_per_1000"):
        assert (run_dir / "report" / "plots" / f"{name}.png").is_file()
    assert (run_dir / "report" / "examples.html").is_file()

    # both commands ran in this process: each has its own log file (setup_logging replaces the previous handlers)
    logs = sorted(p.name for p in (tmp_path / "logs").glob("*.log"))
    assert [re.match(r"[a-z]+", name)[0] for name in logs] == ["analyze", "report"]  # type: ignore[index]
