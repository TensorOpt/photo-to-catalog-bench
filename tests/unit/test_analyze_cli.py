"""``bench analyze``: the loader and the command on runs materialised by the stubbed runner (DESIGN.md §9.3, §10.4)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from benchmark.analyze import analyze, load_index_metas, load_run
from benchmark.config import ConfigError, load_config, load_prices
from benchmark.datasets.prepared import read_groups, read_queries
from benchmark.evaluation.analysis import AnalysisError, Flags
from benchmark.io_csv import update_run_config, write_groups_csv
from scripts.analyze import main
from tests.unit.runner_world import RunWorld, build_run_world, write_run_prices

STAMP = "2026-12-14T10:22:31Z"
OUTPUTS = ("metrics_", "comparison_", "latency_comparison_", "analysis_")


def _world(tmp_path: Path, **kwargs: object) -> RunWorld:
    world = build_run_world(tmp_path, **kwargs)  # type: ignore[arg-type]
    queries = [q for role in ("measured", "warmup", "smoke") for q in read_queries(world.prepared, "mvr", role)]
    write_groups_csv([{"group_id": q.group_id, "product_id": q.product_id} for q in queries], world.prepared)
    write_run_prices(tmp_path)
    return world


def _digests(run_dir: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(run_dir.iterdir())}


def _args(world: RunWorld, run_id: str, *extra: str) -> list[str]:
    root = world.root
    return ["--run", run_id, "--config", str(root / "config.yaml"), "--prices", str(root / "prices.yaml"), *extra]


def test_groups_reader_returns_the_products_of_each_group(tmp_path: Path) -> None:
    write_groups_csv(
        [{"group_id": "G2", "product_id": "P2"}, {"group_id": "G1", "product_id": "P1"}, {"group_id": "G1", "product_id": "P0"}], tmp_path
    )
    assert read_groups(tmp_path) == {"G1": frozenset({"P0", "P1"}), "G2": frozenset({"P2"})}


def test_analyze_writes_the_five_files_and_modifies_no_run_file(tmp_path: Path) -> None:
    world = _world(tmp_path)
    world.run(variants=("a-large", "a+r-fast"))
    run_dir = world.only_run()
    before = _digests(run_dir)
    assert main(_args(world, run_dir.name)) == 0
    after = _digests(run_dir)
    assert {k: v for k, v in after.items() if k in before} == before  # nothing of the run changed
    new = sorted(set(after) - set(before))
    assert [n.rsplit("_", 1)[0] for n in new if n != "summary.json"] == ["analysis", "comparison", "latency_comparison", "metrics"]
    assert "summary.json" in new
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["run_id"] == run_dir.name and summary["n_queries"] == 6
    assert summary["flags"] == {"allow_high_failure_rate": False, "is_replay": False, "is_smoke": False, "confirmatory": True}
    assert set(summary["indexing_cost"]) == {"text", "image"}
    assert summary["actual_spend_usd"]["by_phase"]["warmup"] > 0  # the warm-up calls are paid and reported
    assert summary["actual_spend_usd"]["by_phase"]["measured"] > 0
    lines = (run_dir / f"metrics_{run_dir.name}.csv").read_text().splitlines()
    assert len(lines) == 1 + 6 * 6  # A, A+R, B, C and two variants
    assert next((tmp_path / "logs").glob("analyze_*.log")).is_file()


def test_analyze_twice_gives_byte_identical_files(tmp_path: Path) -> None:
    world = _world(tmp_path)
    world.run()
    run_dir = world.only_run()
    config, prices = load_config(tmp_path / "config.yaml"), load_prices(tmp_path / "prices.yaml")
    analyze(config, prices, run_dir.name, variability_run_id=None, flags=Flags(False, False), analyzed_at=STAMP)
    first = _digests(run_dir)
    analyze(config, prices, run_dir.name, variability_run_id=None, flags=Flags(False, False), analyzed_at=STAMP)
    assert _digests(run_dir) == first


def test_a_failed_and_a_refused_query_become_misses_in_the_files(tmp_path: Path) -> None:
    world = _world(tmp_path, n_measured=50)
    world.stubs.act_on(world.measured[0], "refuse")
    world.stubs.act_on(world.measured[1], "fail_image")
    world.stubs.act_on(world.measured[2], "retry")
    world.run()
    run_dir = world.only_run()
    assert main(_args(world, run_dir.name)) == 0  # 1 of 50 refused for A and 1 of 50 failed for B and C: at the 2% limit, not above
    rows = [line.split(",") for line in (run_dir / f"metrics_{run_dir.name}.csv").read_text().splitlines()[1:]]
    miss = {(r[0], r[1]): r for r in rows}
    assert miss[("A", world.measured[0])][2:6] == ["0", "0", "0", "0.0"] and miss[("A", world.measured[0])][7] == "0"
    assert miss[("B", world.measured[1])][7] == "0" and miss[("C", world.measured[1])][7] == "0"
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["systems"]["A"]["latency_exclusions"]["retry"] == 1  # the stub VLM took two attempts
    assert summary["systems"]["A"]["retries"] == 1
    assert summary["systems"]["A"]["refused_query_ids"] == [world.measured[0]]


def test_a_run_above_the_failure_limit_is_refused_without_the_flag(tmp_path: Path) -> None:
    world = _world(tmp_path)
    world.stubs.act_on(world.measured[0], "fail_image")
    world.run()
    run_dir = world.only_run()
    assert main(_args(world, run_dir.name)) == 2
    assert not (run_dir / "summary.json").exists()
    assert main(_args(world, run_dir.name, "--allow-high-failure-rate")) == 0
    flags = json.loads((run_dir / "summary.json").read_text())["flags"]
    assert flags["allow_high_failure_rate"] is True


def test_smoke_run_is_analysed_without_families(tmp_path: Path) -> None:
    world = _world(tmp_path)
    world.run(smoke=True)
    run_dir = world.only_run()
    assert main(_args(world, run_dir.name)) == 0
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["flags"]["is_smoke"] is True and summary["flags"]["confirmatory"] is False
    assert summary["contrasts"]["primary"] == [] and summary["n_queries"] == 2
    assert summary["actual_spend_usd"]["by_phase"].keys() == {"smoke"}
    assert json.loads(next(run_dir.glob("analysis_*.json")).read_text())["families"] == {}


def test_unknown_missing_unmaterialised_and_variability_runs_are_refused(tmp_path: Path) -> None:
    world = _world(tmp_path)
    world.run()
    run_dir = world.only_run()
    assert main(_args(world, "20200101T000000Z")) == 2  # no such run
    config = load_config(tmp_path / "config.yaml")
    update_run_config(run_dir, run_dir.name, {"materialized": False})
    with pytest.raises(ConfigError, match="not materialised"):
        load_run(config, run_dir.name)
    assert main(_args(world, run_dir.name)) == 2
    update_run_config(run_dir, run_dir.name, {"materialized": True, "run_mode": "variability"})
    with pytest.raises(ConfigError, match="--variability-run"):
        load_run(config, run_dir.name)
    assert main(_args(world, run_dir.name)) == 2


def test_variability_run_must_be_a_variability_run_of_this_run(tmp_path: Path) -> None:
    world = _world(tmp_path)
    world.run()
    run_dir = world.only_run()
    assert main(_args(world, run_dir.name, "--variability-run", run_dir.name)) == 2  # a measured run is not one
    assert main(_args(world, run_dir.name, "--variability-run", "20200101T000000Z")) == 2


def test_a_changed_index_meta_is_refused(tmp_path: Path) -> None:
    world = _world(tmp_path)
    world.run()
    run_dir = world.only_run()
    config_json = json.loads(next(run_dir.glob("run_config_*.json")).read_text())
    assert set(load_index_metas(config_json)) == {"text", "image"}
    meta_path = Path(config_json["indexes"][0]["directory"]) / "index_meta.json"
    meta_path.write_text(meta_path.read_text() + " ")
    with pytest.raises(ConfigError, match="hash mismatch"):
        load_index_metas(config_json)
    assert main(_args(world, run_dir.name)) == 2


def test_run_files_that_contradict_each_other_are_refused(tmp_path: Path) -> None:
    world = _world(tmp_path)
    world.run()
    run_dir = world.only_run()
    per_query = next(run_dir.glob("per_query_*.csv"))
    per_query.write_text(per_query.read_text().replace("query_id,", "query_ids,", 1))
    with pytest.raises(AnalysisError, match="header differs"):
        load_run(load_config(tmp_path / "config.yaml"), run_dir.name)
    assert main(_args(world, run_dir.name)) == 2


def test_missing_prices_file_and_missing_price_are_refused(tmp_path: Path) -> None:
    world = _world(tmp_path)
    world.run()
    run_dir = world.only_run()
    assert main([*_args(world, run_dir.name)[:-2], "--prices", str(tmp_path / "nope.yaml")]) == 2
    (tmp_path / "prices.yaml").write_text((tmp_path / "prices.yaml").read_text().replace("image_input: 4.0, ", ""))
    assert main(_args(world, run_dir.name)) == 2
