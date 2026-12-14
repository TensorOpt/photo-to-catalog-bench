"""``bench report``: the report built from a fixture ``summary.json`` (DESIGN.md §6.4, §6.5, §7, §9.4, §10.4)."""

from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from benchmark.io_csv import read_summary_json
from benchmark.report.build import build_report, run_link
from benchmark.report.formatting import ReportError, md_escape
from tests.unit.report_world import (
    EXPLORATORY_P_TEXT,
    RUN_ID,
    TOP3_NAME,
    clone,
    make_summary,
    write_images,
    write_summary,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _build(
    root: Path, summary: dict[str, Any] | None = None, *, related: tuple[str, ...] = (), **options: Any
) -> tuple[Path, str]:
    images = write_images(root)
    path = write_summary(root, summary or make_summary(images, **options))
    report_dir = path.parent / "report"
    build_report(path, report_dir, related_runs=related, base_dir=root)
    return report_dir, (report_dir / "report.md").read_text(encoding="utf-8")


def test_report_directory_holds_every_output_and_works_without_data(tmp_path: Path) -> None:
    report_dir, text = _build(tmp_path)
    for name in ("hit_at_k", "latency_ecdf", "cost_per_1000"):
        assert (report_dir / "plots" / f"{name}.png").read_bytes().startswith(PNG_MAGIC)
        assert ET.parse(report_dir / "plots" / f"{name}.svg").getroot().tag.endswith("svg")
    links = re.findall(r"\]\((assets/[^)]+)\)", text)
    assert links and all((report_dir / link).is_file() for link in links)
    html = (report_dir / "examples.html").read_text(encoding="utf-8")
    assert html.count("data:image/jpeg;base64,") >= 4 and 'src="assets/' not in html
    shutil_data = tmp_path / "data"
    for file in sorted(shutil_data.rglob("*"), reverse=True):  # the data directory is gone: the report stands alone
        file.unlink() if file.is_file() else file.rmdir()
    shutil_data.rmdir()
    assert all((report_dir / link).is_file() for link in links)


def test_report_reads_only_summary_json_and_the_example_images(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    path = write_summary(tmp_path, make_summary(images))
    (path.parent / "per_query_x.csv").write_text("not a csv at all")  # a run file the report must not read
    (tmp_path / "data" / "prepared" / "products.jsonl").write_text("garbage")
    opened: list[str] = []
    recording = True

    def hook(event: str, args: tuple[Any, ...]) -> None:
        if recording and event == "open" and isinstance(args[0], str):
            opened.append(args[0])

    sys.addaudithook(hook)
    try:
        build_report(path, path.parent / "report", related_runs=("20260101T000000Z",), base_dir=tmp_path)
    finally:
        recording = False
    read = {Path(p).resolve() for p in opened if Path(p).resolve().is_relative_to(tmp_path.resolve())}
    read = {p for p in read if "report" not in p.relative_to(tmp_path.resolve()).parts}
    expected = {(tmp_path / rel).resolve() for rel in images.values()} | {path.resolve()}
    assert read == expected


def test_report_is_deterministic_to_the_byte(tmp_path: Path) -> None:
    first, _ = _build(tmp_path / "one")
    second, _ = _build(tmp_path / "two")
    files = sorted(p.relative_to(first) for p in first.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(second) for p in second.rglob("*") if p.is_file())
    assert len(files) == 2 + 6 + 4  # report.md, examples.html, six plot files, four distinct images
    for rel in files:
        assert (first / rel).read_bytes() == (second / rel).read_bytes(), rel


def test_no_p_value_appears_for_an_exploratory_row(tmp_path: Path) -> None:
    _, text = _build(tmp_path)
    assert EXPLORATORY_P_TEXT not in text  # exploratory and sensitivity rows carry it in the fixture
    assert "0.0123" in text and "0.2468" in text  # the pre-registered rows do
    appendix_tests = text.split("Pre-registered tests")[1].split("## A4")[0]
    assert appendix_tests.count("| primary |") == 2 and appendix_tests.count("| secondary |") == 2
    assert "A+R vs A" not in appendix_tests and "C vs B" not in appendix_tests


def test_a_non_confirmatory_run_shows_effects_without_verdicts_or_p_values(tmp_path: Path) -> None:
    _, text = _build(tmp_path, confirmatory=False)
    assert "Not confirmatory" in text
    assert "holds up" not in text and "does not hold up" not in text
    assert "Holm-adjusted p" not in text and "Raw p" not in text
    assert "no p-value is shown" in text
    assert "95% CI" in text and "B 55.0%" in text  # the effects stay
    for p in ("0.0123", "0.2468", "0.1357", EXPLORATORY_P_TEXT):
        assert p not in text


def test_confirmatory_run_states_holm_verdicts_in_words(tmp_path: Path) -> None:
    _, text = _build(tmp_path)
    main = text.split("## How the systems differ")[1].split("## Side-by-side")[0]
    assert "Found the right product first: B 55.0% versus A 50.0%" in main
    assert main.count("This holds up statistically (Holm-adjusted).") == 2  # B vs A Hit@1 and total latency
    assert main.count("This does not hold up statistically (Holm-adjusted).") == 2  # C vs A Hit@1, B vs A Hit@5
    a_plus_r = [line for line in main.splitlines() if "A+R" in line]
    assert a_plus_r and all("statistically" not in line for line in a_plus_r)  # A+R is exploratory: no verdict
    assert "at most 0.10" in text and "family-wise alpha 0.05" in text


def test_latency_is_worded_per_query_and_never_as_medians_differing(tmp_path: Path) -> None:
    _, text = _build(tmp_path)
    assert "per query, B was faster than A in 62% of queries; the median per-query difference (B minus A) was -1100 ms (95% CI -1150 to -1050 ms)" in text
    assert "medians differ significantly" not in text
    assert "it does not test whether the two systems' medians are equal" in text
    assert "Wilcoxon signed-rank" in text and "compares local index scan time only" in text


def test_an_empty_top3_is_a_no_result_slot_and_a_refusal_has_its_marker(tmp_path: Path) -> None:
    report_dir, text = _build(tmp_path)
    assert "| C | no result |  |  |" in text and "| A | no result |  |  |" in text
    assert "Caption by A: [caption refused by the model]" in text
    html = (report_dir / "examples.html").read_text(encoding="utf-8")
    assert html.count("no result") == 2 and "[caption refused by the model]" in html
    assert "Its group has 2 other listing(s)" in text


def test_item_names_cannot_break_a_table_row(tmp_path: Path) -> None:
    report_dir, text = _build(tmp_path)
    assert md_escape(TOP3_NAME) in text and TOP3_NAME not in text
    row = next(line for line in text.splitlines() if line.startswith("| B |") and "oak" in line)
    assert len(re.findall(r"(?<!\\)\|", row)) == 5  # four cells
    html = (report_dir / "examples.html").read_text(encoding="utf-8")
    assert "Blue chair | oak *frame*" in html  # HTML escapes by itself; no markup characters here to break


def test_the_selection_rule_and_bucket_sizes_are_printed(tmp_path: Path) -> None:
    _, text = _build(tmp_path)
    assert "Nothing is picked by hand." in text
    assert "| B right, A wrong | 7 | 1 |" in text and "| A right, B wrong | 2 | 1 |" in text


def test_smoke_run_is_headed_as_smoke_without_conclusions(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    summary = make_summary(images, confirmatory=False, smoke=True)
    summary["n_queries"] = 20
    _, text = _build(tmp_path, summary)
    assert text.startswith(f"# Smoke run report: {RUN_ID}")
    assert "Smoke run: 20 queries, no conclusions." in text
    assert "Not confirmatory" not in text.split("## What was compared")[0]


def test_replay_is_headed_as_replay_with_a_link_to_its_source(tmp_path: Path) -> None:
    _, text = _build(tmp_path, replay_of="20261201T080000Z")
    assert text.startswith(f"# Replay report: {RUN_ID}")
    assert "[20261201T080000Z](../../20261201T080000Z/report/report.md)" in text


def test_high_failure_flag_is_stated(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    summary = make_summary(images)
    summary["flags"]["allow_high_failure_rate"] = True
    _, text = _build(tmp_path, summary)
    assert "--allow-high-failure-rate" in text.split("## What was compared")[0]


def test_related_runs_are_links_only(tmp_path: Path) -> None:
    _, text = _build(tmp_path, related=("20261214T110000Z", "spin-run_1"))
    assert "[20261214T110000Z](../../20261214T110000Z/report/report.md)" in text
    assert "[spin-run\\_1](../../spin-run_1/report/report.md)" in text
    assert "## Related runs" not in _build(tmp_path / "other")[1]


@pytest.mark.parametrize("bad", ["../etc", "a/b", "", "x y", ".hidden", "a)b"])
def test_a_related_run_id_must_be_a_plain_name(bad: str) -> None:
    with pytest.raises(ReportError):
        run_link(bad)


def test_a_fully_cached_smoke_run_reports_n_a_not_nan(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    summary = make_summary(images, confirmatory=False, smoke=True)
    for block in summary["systems"].values():
        lat = block["latency_ms"]
        lat.update(n_latency_eligible=0, ecdf_ms=[], median={"value": None, "ci_lo": None, "ci_high": None},
                   p95={"value": None, "ci_lo": None, "ci_high": None, "approximate": True}, stages={})
        block["connection_reuse"]["share_fresh"] = None
        block["cost_per_1000_usd"].update(total=None, ci_lo=None, ci_high=None, breakdown=None)
    for row in summary["contrasts"]["exploratory"]:
        if "median_a" in row:
            row.update(median_a=None, median_b=None, delta=None, delta_ci_lo=None, delta_ci_high=None, share_first_faster=None)
    report_dir, text = _build(tmp_path, summary)
    assert "n/a" in text and "nan" not in text.lower().replace("nanosecond", "")
    assert (report_dir / "plots" / "latency_ecdf.png").read_bytes().startswith(PNG_MAGIC)
    assert "could not be compared" in text


def test_an_open_weight_variant_shows_its_gpu_range(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    summary = make_summary(images)
    summary["systems"]["b-dinov2"] = clone(summary["systems"]["B"])
    summary["systems"]["b-dinov2"]["cost_per_1000_usd"] = {
        "total": None, "ci_lo": None, "ci_high": None, "breakdown": None, "n_completed": 3,
        "gpu_range": {"lower_bound": {"value": 0.2, "ci_lo": 0.1, "ci_high": 0.3}, "dedicated": {"1000": 5.0, "10000": 0.5}},
    }
    summary["manifest"]["variants"] = ["a-large", "b-dinov2"]
    _, text = _build(tmp_path, summary)
    assert "GPU range: lower bound $0.200" in text and "1000 queries/day $5.00" in text


def test_the_mde_warning_follows_the_design_threshold(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    summary = make_summary(images)
    summary["power"]["mde_by_discordance"][1]["mde"] = 0.09
    assert "could not be detected" in _build(tmp_path / "wide", summary)[1]
    summary = make_summary(images)
    summary["power"]["mde_by_discordance"][1]["mde"] = 0.05
    assert "could not be detected" not in _build(tmp_path / "narrow", summary)[1]
    summary["power"]["mde_by_discordance"][1].update(mde=None, reachable=False)
    assert "could not be detected" in _build(tmp_path / "unreachable", summary)[1]


def test_summary_that_lacks_a_key_or_holds_nan_or_belongs_to_another_run_is_refused(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    summary = make_summary(images)
    del summary["power"]
    path = write_summary(tmp_path, summary)
    with pytest.raises(ReportError, match="power"):
        build_report(path, path.parent / "report", related_runs=(), base_dir=tmp_path)
    broken = make_summary(images)
    del broken["systems"]["A"]["latency_ms"]["median"]
    path = write_summary(tmp_path / "second", broken)
    with pytest.raises(ReportError, match="median"):
        build_report(path, path.parent / "report", related_runs=(), base_dir=tmp_path)
    path.write_text(path.read_text().replace('"n_queries": 100', '"n_queries": NaN'), encoding="utf-8")
    with pytest.raises(ValueError, match="NaN"):
        build_report(path, path.parent / "report", related_runs=(), base_dir=tmp_path)
    with pytest.raises(ValueError, match="top level"):
        path.write_text("[1]")
        read_summary_json(path)
    other = write_summary(tmp_path / "third", make_summary(images))
    renamed = other.parent.parent / "other-run"
    other.parent.rename(renamed)
    with pytest.raises(ReportError, match="belongs to run"):
        build_report(renamed / "summary.json", renamed / "report", related_runs=(), base_dir=tmp_path)


def test_a_missing_example_image_is_refused_naming_the_file(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    (tmp_path / images["catalog_b"]).unlink()
    path = write_summary(tmp_path, make_summary(images))
    with pytest.raises(ReportError, match="b.jpg"):
        build_report(path, path.parent / "report", related_runs=(), base_dir=tmp_path)
    assert not (path.parent / "report" / "report.md").exists()


def test_an_example_image_must_be_a_jpeg_or_png(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    summary = make_summary(images)
    summary["examples"][0]["query_image_path"] = "data/prepared/queries/q1.gif"
    path = write_summary(tmp_path, summary)
    with pytest.raises(ReportError, match=r"\.jpg or \.png"):
        build_report(path, path.parent / "report", related_runs=(), base_dir=tmp_path)


def test_a_run_without_examples_still_reports(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    summary = make_summary(images)
    summary["examples"] = []
    summary["example_bucket_sizes"] = dict.fromkeys(summary["example_bucket_sizes"], 0)
    report_dir, text = _build(tmp_path, summary)
    assert "No example qualified." in text
    assert "No example qualified." in (report_dir / "examples.html").read_text(encoding="utf-8")
    assert not (report_dir / "assets").exists()


def test_an_unknown_contrast_metric_is_an_error(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    summary = make_summary(images)
    summary["contrasts"]["exploratory"][0]["metric"] = "recall@7"
    summary["contrasts"]["exploratory"][0]["system_a"] = "B"
    summary["contrasts"]["exploratory"][0]["system_b"] = "A"
    path = write_summary(tmp_path, summary)
    with pytest.raises(ReportError, match="recall@7"):
        build_report(path, path.parent / "report", related_runs=(), base_dir=tmp_path)


def test_a_family_row_without_a_holm_decision_is_an_error(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    summary = make_summary(images)
    summary["contrasts"]["primary"][0]["significant"] = None
    path = write_summary(tmp_path, summary)
    with pytest.raises(ReportError, match="no Holm decision"):
        build_report(path, path.parent / "report", related_runs=(), base_dir=tmp_path)


def test_plots_use_the_data_of_summary_json(tmp_path: Path) -> None:
    first, _ = _build(tmp_path / "one")
    images = write_images(tmp_path / "two")
    summary = make_summary(images)
    summary["systems"]["B"]["hit@1"] = {"mean": 0.9, "ci_lo": 0.8, "ci_high": 0.95}
    second, _ = _build(tmp_path / "two", summary)
    assert (first / "plots" / "hit_at_k.svg").read_bytes() != (second / "plots" / "hit_at_k.svg").read_bytes()
    assert (first / "plots" / "latency_ecdf.svg").read_bytes() == (second / "plots" / "latency_ecdf.svg").read_bytes()


def test_report_changes_no_file_outside_its_directory(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    path = write_summary(tmp_path, make_summary(images))
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    build_report(path, path.parent / "report", related_runs=(), base_dir=tmp_path)
    outside = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file() and path.parent / "report" not in p.parents}
    assert outside == before
    assert json.loads(path.read_text())["run_id"] == RUN_ID
