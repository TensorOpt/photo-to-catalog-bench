"""The report shows what ``summary.json`` holds: settings, excluded queries, order and number formats (DESIGN.md §6.6, §7.1, §7.2)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from benchmark.report.build import build_report
from benchmark.report.formatting import signed
from tests.unit.report_world import clone, make_summary, write_images, write_summary

REPORT_SOURCE = Path(__file__).resolve().parents[2] / "benchmark" / "report"


def _build(root: Path, mutate: Any = None, *, related: tuple[str, ...] = ()) -> tuple[Path, str]:
    summary = make_summary(write_images(root))
    if mutate is not None:
        mutate(summary)
    path = write_summary(root, summary)
    report_dir = path.parent / "report"
    build_report(path, report_dir, related_runs=related, base_dir=root)
    return report_dir, (report_dir / "report.md").read_text(encoding="utf-8")


def _appendix(text: str) -> str:
    return text.split("# Technical appendix")[1]


def test_the_ci_level_and_the_power_target_are_read_from_summary_json(tmp_path: Path) -> None:
    report_dir, text = _build(tmp_path)  # the fixture says 0.90 and 0.85
    assert "90% bootstrap confidence intervals" in text and "90% CI" in text and "85% power" in text
    assert "95%" not in text and "80%" not in text
    for name in ("hit_at_k", "cost_per_1000"):
        assert "90% bootstrap CI" in (report_dir / "plots" / f"{name}.svg").read_text(encoding="utf-8")


def test_no_literal_ci_level_or_power_is_left_in_the_report_code() -> None:
    offenders = [f"{p.name}:{n}" for p in sorted(REPORT_SOURCE.glob("*.py")) for n, line in enumerate(p.read_text().splitlines(), 1) if "95%" in line or "80%" in line]
    assert offenders == []


def test_the_appendix_lists_failed_and_refused_query_ids_with_their_reason(tmp_path: Path) -> None:
    def mutate(summary: dict[str, Any]) -> None:
        summary["systems"]["A"].update(failed_query_ids=["mvr-failed-1", "mvr-failed-2"], refused_query_ids=["mvr-refused-1"], failures=2, refusals=1)
        summary["systems"]["B"].update(failed_query_ids=["mvr-b-failed"], failures=1)
        summary["systems"]["A+R"].update(failed_query_ids=["mvr-r-only"], failures=1)
        summary["systems"]["b-dinov2"] = clone(summary["systems"]["B"])

    _, text = _build(tmp_path, mutate)
    rows = {tuple(c.strip() for c in line.strip("|").split("|")) for line in _appendix(text).splitlines() if line.startswith("| ") and "Query IDs" not in line}
    rows = {r for r in rows if len(r) == 3 and r[1].startswith(("transport failure", "caption refused"))}
    assert ("A", "transport failure in the system's chain (scored as a miss)", "`mvr-failed-1`, `mvr-failed-2`") in rows
    assert ("A", "caption refused (scored as a miss; stays in the examples)", "`mvr-refused-1`") in rows
    assert ("B", "transport failure in the system's chain (scored as a miss)", "`mvr-b-failed`") in rows
    assert ("A+R", "transport failure in the system's chain (scored as a miss)", "`mvr-r-only`") in rows
    refusing = {system for system, reason, _ in rows if reason.startswith("caption refused")}
    assert refusing == {"A", "A+R", "a-large", "a+r-fast"}  # B, C and the open-weight variants cannot be refused
    failing = {system for system, reason, _ in rows if reason.startswith("transport failure")}
    assert failing == {"A", "A+R", "B", "C", "a-large", "a+r-fast", "b-dinov2"}
    assert not any("mvr-" in line for line in text.split("# Technical appendix")[0].splitlines() if "query_id" in line)  # IDs only in the appendix


def test_a_p95_is_marked_approximate_only_when_summary_json_says_so(tmp_path: Path) -> None:
    def mutate(summary: dict[str, Any]) -> None:
        for block in summary["systems"].values():
            block["latency_ms"]["p95"]["approximate"] = False
            for stage in block["latency_ms"]["stages"].values():
                stage["p95"]["approximate"] = False
        summary["sensitivity"]["latency_including_retries"]["systems"]["A"]["p95"]["approximate"] = False

    _, text = _build(tmp_path, mutate)
    assert "(approximate)" not in text
    assert "(approximate)" in _build(tmp_path / "other")[1]


def test_an_open_weight_index_shows_n_a_for_tokens_not_none(tmp_path: Path) -> None:
    def mutate(summary: dict[str, Any]) -> None:
        entry = summary["indexing_cost"]["text"]
        summary["indexing_cost"]["image__b-dinov2"] = {
            **entry,
            "paid": {"tokens": None, "gpu_seconds": 12.0, "n_calls": 3, "cost_usd": 0.01},
            "from_scratch": {"tokens": None, "gpu_seconds": 12.0, "n_items_by_batch_share": 10, "cost_usd": 0.01},
        }

    _, text = _build(tmp_path, mutate)
    assert "None" not in text
    row = next(line for line in text.splitlines() if line.startswith("| image__b-dinov2"))
    assert row.count("n/a") == 2


def test_has_cache_hits_is_noted_under_the_indexing_table(tmp_path: Path) -> None:
    def mutate(summary: dict[str, Any]) -> None:
        summary["indexing_cost"]["text"]["has_cache_hits"] = True

    _, text = _build(tmp_path, mutate)
    after_table = text.split("| Index | Paid tokens")[1]
    assert "had cache hits" in after_table and "`text`" in after_table
    assert "had cache hits" not in _build(tmp_path / "other")[1]


def test_related_runs_are_listed_in_the_appendix_under_results_for_variants_only(tmp_path: Path) -> None:
    _, text = _build(tmp_path, related=("20261214T110000Z",))
    main, appendix = text.split("# Technical appendix")
    assert "20261214T110000Z" not in main
    section = appendix.split("Results for variants")[1].split("\n## A")[0]
    assert "[20261214T110000Z](../../20261214T110000Z/report/report.md)" in section


def _reversed_keys(summary: dict[str, Any]) -> None:
    summary["systems"] = dict(reversed(list(summary["systems"].items())))
    for block in summary["systems"].values():
        block["latency_ms"]["stages"] = dict(reversed(list(block["latency_ms"]["stages"].items())))
    retry = summary["sensitivity"]["latency_including_retries"]["systems"]
    retry["C"] = retry["A"]
    summary["sensitivity"]["latency_including_retries"]["systems"] = dict(reversed(list(retry.items())))


def _first_column(section: str, pattern: str = r"(A|A\+R|B|C|a-large|a\+r-fast)") -> list[str]:
    return [line.split("|")[1].strip() for line in section.splitlines() if re.match(rf"^\| {pattern} \|", line)]


def _distinct(names: list[str]) -> list[str]:
    return list(dict.fromkeys(names))


def test_systems_and_stages_follow_the_design_order_whatever_the_key_order(tmp_path: Path) -> None:
    def retried(summary: dict[str, Any]) -> None:
        retry = summary["sensitivity"]["latency_including_retries"]["systems"]
        for system in ("C", "a-large", "a+r-fast"):
            retry[system] = retry["A"]

    def shuffled_retried(summary: dict[str, Any]) -> None:
        retried(summary)
        _reversed_keys(summary)

    _, shuffled = _build(tmp_path / "a", shuffled_retried)
    _, plain = _build(tmp_path / "b", retried)
    assert shuffled == plain
    appendix = _appendix(plain)
    # summary.json is written with sorted keys, which would put "a+r-fast" before "a-large": the §5.2 order must come from the report
    expected = ["A", "A+R", "B", "C", "a-large", "a+r-fast"]
    assert _first_column(appendix.split("## A2")[0]) == expected  # metrics
    latency = appendix.split("## A4. Latency")[1].split("**Connection reuse**")[0]
    assert _distinct(_first_column(latency)) == expected
    reuse = appendix.split("**Connection reuse**")[1].split("## A5")[0]
    assert _first_column(reuse) == expected
    costs = appendix.split("## A5. Cost")[1].split("## A6")[0]
    assert _first_column(costs.split("**Mean usage")[0]) == expected
    errors = appendix.split("## A7. Errors, retries and refusals")[1].split("**Sensitivity: accuracy")[0]
    assert _first_column(errors.split("**Excluded and refused")[0]) == expected
    assert _distinct(_first_column(errors.split("**Excluded and refused")[1])) == expected
    retry_table = appendix.split("**Sensitivity: latency with retried queries included.**")[1]
    assert _first_column(retry_table) == ["A", "C", "a-large", "a+r-fast"]  # the systems the sensitivity block holds
    stages = re.findall(r"^\| A\+R \| (\w+) \|", latency, flags=re.MULTILINE)
    assert stages == ["total", "caption", "embed", "search", "rerank"]


def test_the_plots_follow_the_system_order_too(tmp_path: Path) -> None:
    first, _ = _build(tmp_path / "a", _reversed_keys)
    second, _ = _build(tmp_path / "b")
    for name in ("hit_at_k", "latency_ecdf", "cost_per_1000"):
        svg = (first / "plots" / f"{name}.svg").read_text(encoding="utf-8")
        assert svg == (second / "plots" / f"{name}.svg").read_text(encoding="utf-8")
        positions = [svg.index(f">{system}<") for system in ("A", "A+R", "B", "C", "a-large", "a+r-fast") if f">{system}<" in svg]
        assert positions == sorted(positions) and svg.index(">a-large<") < svg.index(">a+r-fast<")


@pytest.mark.parametrize(("value", "digits", "text"), [(-0.2, 0, "+0"), (-0.0004, 3, "+0.000"), (0.0, 1, "+0.0"), (-1.5, 1, "-1.5"), (4.0, 0, "+4")])
def test_a_number_that_rounds_to_zero_never_shows_minus_zero(value: float, digits: int, text: str) -> None:
    assert signed(value, digits) == text


def test_a_small_negative_latency_difference_is_not_minus_zero_ms(tmp_path: Path) -> None:
    def mutate(summary: dict[str, Any]) -> None:
        row = next(r for r in summary["contrasts"]["exploratory"] if r["metric"] == "total_ms")
        row.update(delta=-0.2, delta_ci_lo=-0.4, delta_ci_high=0.3)

    _, text = _build(tmp_path, mutate)
    assert "-0 ms" not in text and "-0)" not in text


def test_the_combined_alpha_has_two_decimals(tmp_path: Path) -> None:
    def mutate(summary: dict[str, Any]) -> None:
        summary["settings"]["combined_alpha_bound"] = 0.1

    _, text = _build(tmp_path, mutate)
    assert "at most 0.10." in text
