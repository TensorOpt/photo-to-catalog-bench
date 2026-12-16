"""``bench analyze``: the loader and the command on runs materialised by the stubbed runner (DESIGN.md §9.3, §10.4)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from benchmark.analyze import load_index_metas, load_run, load_variability
from benchmark.config import ConfigError, load_config
from benchmark.datasets.prepared import read_groups, read_queries
from benchmark.evaluation.analysis import AnalysisError
from benchmark.io_csv import update_run_config, write_groups_csv
from scripts.analyze import main
from tests.unit.runner_world import RunWorld, build_run_world, write_run_prices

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
    assert summary["flags"] == {"allow_high_failure_rate": False, "is_replay": False, "is_smoke": False, "confirmatory": True, "preregistration_changed": False}
    assert set(summary["indexing_cost"]) == {"text", "image"}
    assert summary["actual_spend_usd"]["by_phase"]["warmup"] > 0  # the warm-up calls are paid and reported
    assert summary["actual_spend_usd"]["by_phase"]["measured"] > 0
    lines = (run_dir / f"metrics_{run_dir.name}.csv").read_text().splitlines()
    assert len(lines) == 1 + 6 * 6  # A, A+R, B, C and two variants
    assert next((tmp_path / "logs").glob("analyze_*.log")).is_file()


def test_analyze_twice_gives_byte_identical_files(tmp_path: Path) -> None:
    world = _world(tmp_path)
    world.run(variants=("a-large", "a+r-fast"))
    run_dir = world.only_run()
    assert main(_args(world, run_dir.name)) == 0
    first = _digests(run_dir)
    assert main(_args(world, run_dir.name)) == 0  # a real second invocation, a later start time and all
    assert _digests(run_dir) == first
    assert "analyzed_at" not in (run_dir / next(n for n in first if n.startswith("analysis_"))).read_text()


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
    assert miss[("A", world.measured[0])][2:7] == ["0", "0", "0", "0", "0.0"] and miss[("A", world.measured[0])][8] == "0"
    assert miss[("B", world.measured[1])][8] == "0" and miss[("C", world.measured[1])][8] == "0"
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


def test_inconsistent_run_files_exit_2_with_a_logged_error_not_a_traceback(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    world = _world(tmp_path)
    world.run()
    run_dir = world.only_run()
    per_query = next(run_dir.glob("per_query_*.csv"))
    lines = per_query.read_text().splitlines()
    header = lines[0].split(",")
    assert "a_vlm_input_tokens" in header
    # blank a usage cell of a completed query: the cost of that query would silently be zero
    import csv
    import io

    rows = list(csv.reader(io.StringIO(per_query.read_text())))
    column = rows[0].index("a_vlm_input_tokens")
    rows[1][column] = ""
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerows(rows)
    per_query.write_text(buffer.getvalue())
    caplog.set_level("ERROR")
    assert main(_args(world, run_dir.name)) == 2
    assert any("a_vlm_input_tokens is empty" in r.getMessage() for r in caplog.records if r.levelname == "ERROR")


def test_a_variability_run_that_is_not_materialised_is_refused(tmp_path: Path) -> None:
    world = _world(tmp_path)
    world.run()
    run_dir = world.only_run()
    var_dir = tmp_path / "runs" / "20261215T000000Z"
    var_dir.mkdir()
    base = json.loads(next(run_dir.glob("run_config_*.json")).read_text())
    base.update(run_mode="variability", variability_of=run_dir.name, run_id=var_dir.name, materialized=False)
    (var_dir / f"run_config_{var_dir.name}.json").write_text(json.dumps(base))
    run = load_run(load_config(tmp_path / "config.yaml"), run_dir.name)
    with pytest.raises(ConfigError, match="not materialised"):
        load_variability(load_config(tmp_path / "config.yaml"), run, var_dir.name)
    assert main(_args(world, run_dir.name, "--variability-run", var_dir.name)) == 2


# --- which index belongs to which variant (DESIGN.md §10.4) ---------------------------------------------------------


def _index(root: Path, name: str, meta: dict[str, object]) -> dict[str, str]:
    directory = root / name
    directory.mkdir()
    data = json.dumps(meta).encode()
    (directory / "index_meta.json").write_bytes(data)
    return {"index_id": name, "directory": str(directory), "index_meta_sha256": hashlib.sha256(data).hexdigest()}


def _config_with(indexes: list[dict[str, str]], variants: list[str]) -> dict[str, object]:
    return {
        "run_id": "R", "variants": variants, "indexes": indexes,
        "config": {
            "models": {"embed": {"model_id": "embed-v5.0-pro"}},
            "variants": {"b-dinov2": {"hf_model": "facebook/dinov2-large"}, "b-siglip2": {"hf_model": "google/siglip2-so400m-patch14-384"}},
        },
    }  # fmt: skip


def test_each_variant_image_index_has_one_owner_and_each_variant_one_index(tmp_path: Path) -> None:
    text = _index(tmp_path, "text", {"index": "text", "model_id": "embed-v5.0-pro"})
    image = _index(tmp_path, "image", {"index": "image", "model_id": "embed-v5.0-pro"})
    dino = _index(tmp_path, "dino", {"index": "image", "model_id": "facebook/dinov2-large"})
    sig = _index(tmp_path, "sig", {"index": "image", "model_id": "google/siglip2-so400m-patch14-384"})
    metas = load_index_metas(_config_with([text, image, dino], ["b-dinov2"]))
    assert list(metas) == ["text", "image", "image__b-dinov2"]
    assert metas["image__b-dinov2"]["model_id"] == "facebook/dinov2-large"
    assert metas["image"]["model_id"] == "embed-v5.0-pro"
    both = load_index_metas(_config_with([text, image, dino, sig], ["b-dinov2", "b-siglip2"]))
    assert set(both) == {"text", "image", "image__b-dinov2", "image__b-siglip2"}
    with pytest.raises(AnalysisError, match="belongs to 0 active variants"):  # an index of a variant that is not active
        load_index_metas(_config_with([text, image, sig], ["b-dinov2"]))
    stranger = _index(tmp_path, "stranger", {"index": "image", "model_id": "nobody/model"})
    with pytest.raises(AnalysisError, match="belongs to 0 active variants"):
        load_index_metas(_config_with([text, image, stranger], []))
    with pytest.raises(AnalysisError, match="names no index of its model"):  # an active variant without an index
        load_index_metas(_config_with([text, image], ["b-dinov2"]))
    dino2 = _index(tmp_path, "dino2", {"index": "image", "model_id": "facebook/dinov2-large", "x": 1})
    with pytest.raises(AnalysisError, match="two indexes for image__b-dinov2"):
        load_index_metas(_config_with([text, image, dino, dino2], ["b-dinov2"]))
