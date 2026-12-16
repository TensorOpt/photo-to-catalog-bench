"""Facts that live in one place and are shared by the modules that need them (CLAUDE.md, Principles: DRY)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from benchmark.budget import priced_models
from benchmark.chains import is_miss_without_result
from benchmark.config import (
    A_LARGE,
    A_R_FAST,
    ACCURACY_METRICS,
    EXAMPLE_BUCKETS,
    EXAMPLE_SYSTEMS,
    FAMILY_METRICS,
    HIT_METRICS,
    SHARED_IMAGE_CALL_SYSTEM,
    SYSTEM_IDS,
    VARIANT_IDS,
    ReportExamples,
    load_config,
    load_prices,
)
from benchmark.pipelines import A_R_FAST as PIPELINES_A_R_FAST
from benchmark.pricing import components, distinct_components, gpu_seconds_column
from benchmark.report.examples import BUCKET_LABELS
from tests.unit.runner_world import RunWorld, build_run_world, write_run_prices

ROOT = Path(__file__).resolve().parents[2]


def test_the_variant_ids_the_pipelines_use_are_the_configs() -> None:
    assert PIPELINES_A_R_FAST is A_R_FAST and (A_LARGE, A_R_FAST) == VARIANT_IDS[:2]


def test_the_example_quotas_have_one_field_per_bucket_and_the_labels_follow_the_buckets() -> None:
    assert [f.name for f in dataclasses.fields(ReportExamples)] == [bucket for bucket, _, _ in EXAMPLE_BUCKETS]
    assert list(BUCKET_LABELS) == [bucket for bucket, _, _ in EXAMPLE_BUCKETS]
    assert BUCKET_LABELS["b_over_a"] == "B right, A wrong"
    quotas = ReportExamples(b_over_a=1, a_over_b=2, c_over_a=3, a_over_c=4)
    assert [quotas.quota(bucket) for bucket, _, _ in EXAMPLE_BUCKETS] == [1, 2, 3, 4]
    with pytest.raises(ValueError, match="unknown example bucket"):
        quotas.quota("c_over_b")


def test_the_shown_systems_are_main_systems_and_the_hit_metrics_are_the_zero_one_ones() -> None:
    assert set(EXAMPLE_SYSTEMS) <= set(SYSTEM_IDS) and SHARED_IMAGE_CALL_SYSTEM not in SYSTEM_IDS
    assert HIT_METRICS == ("hit@1", "hit@5", "hit@10", "hit@100")


def test_hit_at_10_is_an_accuracy_metric_but_never_a_family_metric() -> None:
    """DESIGN.md §6.5: Hit@10 was added after the confirmatory run, so no family may hold it."""
    assert ACCURACY_METRICS == ("hit@1", "hit@5", "hit@10", "mrr@100")
    assert FAMILY_METRICS == ("hit@1", "hit@5", "mrr@100", "total_ms")


def test_one_rule_says_which_main_system_has_no_result() -> None:
    record = {"a_error": None, "a_refused": True, "r_error": None, "q_error": "http_503"}
    assert [is_miss_without_result(record, s) for s in SYSTEM_IDS] == [True, True, True, True]
    clean = {"a_error": None, "a_refused": False, "r_error": "http_503", "q_error": None}
    assert [is_miss_without_result(clean, s) for s in SYSTEM_IDS] == [False, True, False, False]


@pytest.fixture
def world(tmp_path: Path) -> RunWorld:
    built = build_run_world(tmp_path)
    write_run_prices(tmp_path)
    return built


def test_the_budget_and_the_cost_analysis_price_the_same_columns(world: RunWorld) -> None:
    config = load_config(world.root / "config.yaml")
    prices = load_prices(world.root / "prices.yaml")
    variants = (A_LARGE, A_R_FAST)
    models = priced_models(config, variants)
    columns = [column for _, _, column, _ in distinct_components(["A", "A+R", "B", *variants], models, prices)]
    assert columns == [
        "a_vlm_input_tokens", "a_vlm_output_tokens", "a_embed_tokens", "r_billed", "q_embed_tokens",
        "v_a_large_vlm_input_tokens", "v_a_large_vlm_output_tokens", "v_a_large_embed_tokens", "v_a_r_fast_billed",
    ]  # fmt: skip
    assert [c for _, c, _ in components("C", models, prices)] == ["q_embed_tokens"]
    assert gpu_seconds_column("b-dinov2") == "v_b_dinov2_gpu_seconds"
    with pytest.raises(ValueError, match="not active"):
        components(A_LARGE, priced_models(config, ()), prices)


# --- the audit's one-home items (DESIGN.md §9.3, §5.7) --------------------------------------------------------------


def _sources(directory: str) -> dict[Path, str]:
    return {path: path.read_text(encoding="utf-8") for path in sorted((ROOT / directory).rglob("*.py"))}


def test_the_exit_codes_have_one_home_and_no_command_returns_a_bare_number() -> None:
    import ast

    from benchmark.common import exit_codes
    from scripts import _cli

    assert (_cli.EXIT_OK, _cli.EXIT_FAILED, _cli.EXIT_REFUSED) == (exit_codes.EXIT_OK, exit_codes.EXIT_FAILED, exit_codes.EXIT_REFUSED) == (0, 1, 2)
    offenders = []
    for path, source in _sources("scripts").items():
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, int):
                offenders.append(f"{path.name}:{node.lineno} returns {node.value.value}")
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id.startswith("EXIT_") for t in node.targets) and path.name != "_cli.py":
                offenders.append(f"{path.name}:{node.lineno} defines {ast.unparse(node.targets[0])}")
    assert offenders == []


def test_the_timestamp_format_is_spelled_once() -> None:
    from benchmark.common.timestamps import TIMESTAMP_FORMAT, timestamp_of

    assert TIMESTAMP_FORMAT == "%Y%m%dT%H%M%SZ"
    offenders = [
        str(path.relative_to(ROOT))
        for directory in ("benchmark", "scripts")
        for path, source in _sources(directory).items()
        if "%Y%m%dT%H%M%SZ" in source and path.name != "timestamps.py"
    ]
    assert offenders == []
    from datetime import UTC, datetime, timedelta, timezone

    assert timestamp_of(datetime(2026, 12, 14, 10, 15, 0, tzinfo=UTC)) == "20261214T101500Z"
    assert timestamp_of(datetime(2026, 12, 14, 12, 15, 0, tzinfo=timezone(timedelta(hours=2)))) == "20261214T101500Z"  # always UTC


def test_the_starting_clock_reads_the_start_once_and_then_the_later_clock() -> None:
    from datetime import UTC, datetime

    from scripts._cli import starting_clock

    first, later = datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 2, tzinfo=UTC)
    clock = starting_clock(first, lambda: later)
    assert [clock(), clock(), clock()] == [first, later, later]


def test_the_run_progress_constants_are_the_runners() -> None:
    from benchmark import runner, variability_run

    assert variability_run.FIRST_SESSION is runner.FIRST_SESSION and variability_run.LOG_EVERY is runner.LOG_EVERY
    assert not hasattr(variability_run, "_LOG_EVERY") and not hasattr(runner, "_LOG_EVERY")


def test_the_artifact_names_are_spelled_in_io_csv_only() -> None:
    import re

    from benchmark import io_csv

    pattern = re.compile(r"(run_config|per_query|result|calls|variability|query_vectors|metrics|comparison|latency_comparison|analysis)_(\{|\*)")
    offenders = []
    for path, source in _sources("benchmark").items():
        if path.name == "io_csv.py":
            continue
        for number, line in enumerate(source.splitlines(), 1):
            code = line.split("#")[0]
            if code.lstrip().startswith(('"', "'", "`")) or '"""' in code or "``" in code:
                continue  # docstrings and prose name the files; code must not build them
            if re.search('f?"' + pattern.pattern, code):
                offenders.append(f"{path.relative_to(ROOT)}:{number}")
    assert offenders == []
    assert io_csv.artifact_name("per_query", "20261214T101500Z") == "per_query_20261214T101500Z.csv"
    assert io_csv.artifact_name("run_config", "T") == "run_config_T.json"
    with pytest.raises(ValueError, match="unknown run artifact"):
        io_csv.artifact_name("progress", "T")


def test_one_function_finds_the_run_config_for_every_reader(tmp_path: Path) -> None:
    from benchmark.io_csv import artifact_name, find_artifact, find_run_config

    with pytest.raises(FileNotFoundError, match="exactly one run_config_"):
        find_run_config(tmp_path)
    (tmp_path / artifact_name("run_config", "20261214T101500Z")).write_text("{}")
    (tmp_path / artifact_name("per_query", "20261214T101500Z")).write_text("")
    path, timestamp = find_run_config(tmp_path)
    assert path.name == "run_config_20261214T101500Z.json" and timestamp == "20261214T101500Z"
    assert find_artifact(tmp_path, "per_query")[1] == "20261214T101500Z"
    (tmp_path / artifact_name("run_config", "20261214T101501Z")).write_text("{}")
    with pytest.raises(FileNotFoundError, match="found 2"):
        find_run_config(tmp_path)


def test_the_variant_ids_are_not_spelled_out_in_the_runner() -> None:
    source = (ROOT / "benchmark" / "runner.py").read_text(encoding="utf-8")
    code = "\n".join(line.split("#")[0] for line in source.splitlines())
    assert '"a-large"' not in code and '"a+r-fast"' not in code and '"b-dinov2"' not in code and '"b-siglip2"' not in code


def test_an_index_build_names_its_cache_mode() -> None:
    from benchmark import index
    from benchmark.common.cache import CacheMode

    assert index.INDEX_BUILD_CACHE_MODE is CacheMode.READ_WRITE
    assert "CacheMode.READ_WRITE" not in (ROOT / "benchmark" / "index.py").read_text(encoding="utf-8").replace("INDEX_BUILD_CACHE_MODE = CacheMode.READ_WRITE", "")
