"""``bench report``: the report built from a fixture ``summary.json`` (DESIGN.md §6.4, §6.5, §7, §9.4, §10.4)."""

from __future__ import annotations

import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from benchmark.io_csv import read_summary_json
from benchmark.report.build import build_report, run_link
from benchmark.report.contrasts import family_test_header, family_test_row, sentence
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
    assert appendix_tests.count("| primary |") == 2 and appendix_tests.count("| secondary |") == 6
    assert "A+R vs A" not in appendix_tests and "C vs B" not in appendix_tests


def test_hit_at_10_has_a_table_row_a_column_contrast_rows_and_a_note_but_no_p_value(tmp_path: Path) -> None:
    _, text = _build(tmp_path)
    main = text.split("## How the systems differ")[0]
    lines = [line for line in main.splitlines() if line.startswith("|")]
    labels = [line.split("|")[1].strip() for line in lines]
    assert labels.index("Found it in the first ten") == labels.index("Found it in the first five") + 1
    a1 = text.split("## A1. Metrics per system")[1].split("## A2.")[0]
    assert "| System | Hit@1 | Hit@5 | Hit@10 | MRR@100 | Hit@100 |" in a1
    a2 = text.split("## A2. Paired differences")[1].split("## A3.")[0]
    assert a2.count("| hit@10 |") == 2 and "| B vs A | hit@10 |" in a2 and "| C vs A | hit@10 |" in a2
    assert "Hit@10 was added after the runs and is exploratory" in a1 + a2
    assert "hit@10" not in text.split("Pre-registered tests")[1].split("## A4")[0]  # no test row, no p-value
    assert "0.0420" not in text and EXPLORATORY_P_TEXT not in text


def test_the_main_sections_sentences_do_not_use_hit_at_10(tmp_path: Path) -> None:
    _, text = _build(tmp_path)
    main = text.split("## How the systems differ")[1].split("## ")[0]
    assert "first ten" not in main and "hit@10" not in main
    _, other = _build(tmp_path / "other", confirmatory=False)
    assert "first ten" not in other.split("## How the systems differ")[1].split("## ")[0]


def test_the_accuracy_plot_has_three_groups(tmp_path: Path) -> None:
    report_dir, _ = _build(tmp_path)
    svg = (report_dir / "plots" / "hit_at_k.svg").read_text(encoding="utf-8")
    assert "Hit@10" in svg and "Hit@1" in svg and "Hit@5" in svg


def test_a_non_confirmatory_run_shows_effects_without_verdicts_or_p_values(tmp_path: Path) -> None:
    _, text = _build(tmp_path, confirmatory=False)
    assert "Not confirmatory" in text
    assert "holds up" not in text and "does not hold up" not in text
    assert "Holm-adjusted p" not in text and "Raw p" not in text
    assert "no p-value is shown" in text
    assert "90% CI" in text and "B 55.0%" in text  # the effects stay
    for p in ("0.0123", "0.2468", "0.1357", EXPLORATORY_P_TEXT):
        assert p not in text


def test_confirmatory_run_states_holm_verdicts_in_words(tmp_path: Path) -> None:
    _, text = _build(tmp_path)
    main = text.split("## How the systems differ")[1].split("## Side-by-side")[0]
    assert "Found the right product first: B 55.0% versus A 50.0%" in main
    assert main.count("This holds up statistically (Holm-adjusted).") == 3  # B vs A Hit@1, B and C total latency
    assert main.count("This does not hold up statistically (Holm-adjusted).") == 5
    a_plus_r = [line for line in main.splitlines() if "A+R" in line]
    assert a_plus_r and all("statistically" not in line for line in a_plus_r)  # A+R is exploratory: no verdict
    assert "at most 0.06" in text and "family-wise alpha 0.03" in text  # read from settings, not the design defaults


def test_latency_is_worded_per_query_and_never_as_medians_differing(tmp_path: Path) -> None:
    _, text = _build(tmp_path)
    assert "per query, B was faster than A in 62.0% of queries; the median per-query difference (B minus A) was -1100 ms (90% CI -1150 to -1050 ms)" in text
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


def test_related_runs_sentence_is_true_for_every_kind_of_run(tmp_path: Path) -> None:
    _, text = _build(tmp_path, related=("20261214T110000Z",))
    assert "Related runs, each with its own analysis and report; none of their figures are used here:" in text
    assert "spin query set" not in text


def test_not_confirmatory_sentence_names_direct_replays(tmp_path: Path) -> None:
    _, text = _build(tmp_path, confirmatory=False)
    assert (
        "**Not confirmatory.** Only the one pre-registered run (the first measured MVR run on the full gallery at "
        "small resolution, and its direct replays) is confirmatory;"
    ) in text


def test_related_runs_are_links_only(tmp_path: Path) -> None:
    _, text = _build(tmp_path, related=("20261214T110000Z", "spin-run_1"))
    assert "[20261214T110000Z](../../20261214T110000Z/report/report.md)" in text
    assert "[spin-run\\_1](../../spin-run_1/report/report.md)" in text
    assert "20261214T110000Z" not in text.split("# Technical appendix")[0]  # the main section carries no related run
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


def _gpu_sentence_text(tmp_path: Path, *, gpu: dict[str, Any] | None, priced: bool) -> str:
    images = write_images(tmp_path)
    summary = make_summary(images)
    summary["manifest"]["variants"] = ["a-large", "b-dinov2"]
    summary["manifest"]["gpu"] = gpu
    if priced:
        summary["manifest"]["prices"] = {"currency": "USD", "looked_up": {}, "gpu": {"type": "nvidia-l4", "price_per_hour": 0.8}}
    return _build(tmp_path, summary)[1]


def test_the_cost_section_names_the_machine_measured_and_the_machine_priced(tmp_path: Path) -> None:
    text = _gpu_sentence_text(tmp_path, gpu={"device": "mps", "type": "Apple M1 Pro"}, priced=True)
    assert "measured on Apple M1 Pro (mps)" in text and "priced as nvidia-l4 at $0.80 per hour" in text


def test_a_replay_without_a_recorded_gpu_still_names_the_machine_priced(tmp_path: Path) -> None:
    text = _gpu_sentence_text(tmp_path, gpu=None, priced=True)
    assert "priced as nvidia-l4" in text and "source run" in text


def test_a_run_without_an_open_weight_variant_has_no_gpu_sentence(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    assert "priced as" not in _build(tmp_path, make_summary(images))[1]


def _with_mde(tmp_path: Path, mde: float | None, *, reachable: bool = True, warn: float | None = None) -> str:
    images = write_images(tmp_path)
    summary = make_summary(images)
    summary["power"]["mde_by_discordance"][1].update(mde=mde, reachable=reachable)
    if warn is not None:
        summary["settings"]["mde_warn_pp"] = warn
    return _build(tmp_path, summary)[1]


def test_the_mde_warning_boundary_is_the_setting_not_a_constant(tmp_path: Path) -> None:
    assert "could not be detected" not in _with_mde(tmp_path / "equal", 0.09)  # equal to settings.mde_warn_pp (9): no warning
    assert "could not be detected" in _with_mde(tmp_path / "above", 0.0901)
    assert "could not be detected" not in _with_mde(tmp_path / "default8", 0.085, warn=12)  # above 8 but under this run's setting
    assert "could not be detected" in _with_mde(tmp_path / "low", 0.05, warn=4)
    assert "could not be detected" in _with_mde(tmp_path / "unreachable", None, reachable=False)


def test_a_missing_discordance_row_for_the_mde_warning_is_an_error(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    summary = make_summary(images)
    del summary["power"]["mde_by_discordance"][1]
    path = write_summary(tmp_path, summary)
    with pytest.raises(ReportError, match="discordance rate 0.2"):
        build_report(path, path.parent / "report", related_runs=(), base_dir=tmp_path)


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
    summary["contrasts"]["exploratory"][1]["metric"] = "recall@7"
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


def test_the_settings_of_summary_json_are_printed_not_hard_coded(tmp_path: Path) -> None:
    _, text = _build(tmp_path)
    assert "Quotas (B right, A wrong: up to 2; A right, B wrong: up to 1; C right, A wrong: up to 5; A right, C wrong: up to 4)" in text
    assert "the 7 most frequent product types" in text
    assert "(`P-correct`)" in text  # §7.1: the correct product is shown by its product_id
    images = write_images(tmp_path / "other")
    summary = make_summary(images)
    summary["settings"].update(alpha=0.2, combined_alpha_bound=0.4)
    summary["settings"]["report"] = {"examples": {"b_over_a": 9, "a_over_b": 8, "c_over_a": 7, "a_over_c": 6}, "top_product_types": 3}
    other = _build(tmp_path / "other", summary)[1]
    assert "alpha 0.2" in other and "at most 0.40" in other and "up to 9" in other and "the 3 most frequent" in other


def test_a_changed_pre_registration_is_stated_in_the_main_section_and_the_appendix(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    at_run = {
        "primary": {"correction": "holm", "metrics": ["hit@5"], "contrasts": [["C", "B"]]},
        "secondary": {"correction": "holm", "metrics": ["mrr@100"], "contrasts": [["C", "B"]]},
    }
    _, text = _build(tmp_path, make_summary(images, families_at_run=at_run))
    main, appendix = text.split("# Technical appendix")
    for part in (main, appendix):
        assert "The pre-registration was changed after this run" in part
        assert "primary (holm): hit@5 for C vs B" in part and "primary (holm): hit@1 for B vs A, C vs A" in part
    assert "pre-registration was changed" not in _build(tmp_path / "plain")[1]


def test_a_changed_pre_registration_without_the_old_families_is_an_error(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    summary = make_summary(images)
    summary["flags"]["preregistration_changed"] = True
    path = write_summary(tmp_path, summary)
    with pytest.raises(ReportError, match="families_at_run"):
        build_report(path, path.parent / "report", related_runs=(), base_dir=tmp_path)


def test_token_means_of_a_and_a_plus_r_sit_next_to_the_cost_table(tmp_path: Path) -> None:
    _, text = _build(tmp_path)
    assert "Token counts are not part" not in text
    section = text.split("## A5. Cost")[1].split("## A6")[0]
    assert "| A | a_vlm_input_tokens | 1234.5 |" in section and "| A+R | r_billed | 77.0 |" in section
    assert "| B | " not in section.split("Mean usage per completed query")[1].split("**One-time")[0]


def test_the_main_section_follows_the_families_of_the_settings(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    summary = make_summary(images)
    summary["settings"]["families"] = {
        "primary": {"correction": "holm", "metrics": ["hit@1"], "contrasts": [["C", "A"]]},
        "secondary": {"correction": "holm", "metrics": ["hit@5", "total_ms"], "contrasts": [["B", "A"]]},
    }
    main = _build(tmp_path, summary)[1].split("## How the systems differ")[1].split("## Side-by-side")[0]
    assert "C 40.0% versus A 50.0%" in main and "B 53.0% versus A 50.0%" in main  # C vs A Hit@1, B vs A Hit@5
    assert "B 55.0% versus A 50.0%" not in main and "Mean reciprocal rank" not in main  # B vs A Hit@1 and MRR are not configured
    assert main.count("Total response time") == 2  # B vs A, then the exploratory A+R vs A


def test_a_non_confirmatory_main_section_reads_the_exploratory_rows_of_the_same_pairs(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    summary = make_summary(images, confirmatory=False)
    summary["settings"]["families"]["primary"]["contrasts"] = [["C", "A"]]
    main = _build(tmp_path, summary)[1].split("## How the systems differ")[1].split("## Side-by-side")[0]
    assert "C 40.0% versus A 50.0%" in main and "statistically" not in main.split("-", 1)[1]


def test_a_configured_pair_without_a_row_is_an_error(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    summary = make_summary(images)
    summary["settings"]["families"]["primary"]["contrasts"] = [["A", "C"]]
    path = write_summary(tmp_path, summary)
    with pytest.raises(ReportError, match="no A vs C row"):
        build_report(path, path.parent / "report", related_runs=(), base_dir=tmp_path)


def test_a_re_report_rewrites_assets_and_plots_whole(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    summary = make_summary(images)
    report_dir, _ = _build(tmp_path, summary)
    (report_dir / "plots" / "stale.png").write_bytes(b"x")
    old_assets = {p.name for p in (report_dir / "assets").iterdir()}
    for shade, path in enumerate(("query", "catalog_a", "catalog_b", "correct")):
        Image.new("RGB", (8, 8), (7, 9 + shade, 11)).save(tmp_path / images[path], "JPEG")  # four new images
    path = write_summary(tmp_path, summary)
    build_report(path, report_dir, related_runs=(), base_dir=tmp_path)
    new_assets = {p.name for p in (report_dir / "assets").iterdir()}
    assert len(new_assets) == 4 and not new_assets & old_assets
    assert not (report_dir / "plots" / "stale.png").exists() and len(list((report_dir / "plots").iterdir())) == 6


def test_a_refused_report_leaves_the_previous_one_intact(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    summary = make_summary(images)
    report_dir, _ = _build(tmp_path, summary)
    before = {p: p.read_bytes() for p in report_dir.rglob("*") if p.is_file()}
    (tmp_path / images["catalog_b"]).unlink()  # the second build is refused: an example image is gone
    with pytest.raises(ReportError):
        build_report(write_summary(tmp_path, summary), report_dir, related_runs=(), base_dir=tmp_path)
    broken = make_summary(images)
    del broken["systems"]["A"]["latency_ms"]["median"]  # refused while rendering, after the images were read
    Image.new("RGB", (8, 8), (80, 20, 200)).save(tmp_path / images["catalog_b"], "JPEG")
    with pytest.raises(ReportError):
        build_report(write_summary(tmp_path, broken), report_dir, related_runs=(), base_dir=tmp_path)
    assert {p: p.read_bytes() for p in report_dir.rglob("*") if p.is_file()} == before


def test_the_plots_draw_the_ecdf_and_the_cost_totals_of_summary_json(tmp_path: Path) -> None:
    images = write_images(tmp_path)
    plot = lambda summary, name, where: _build(tmp_path / where, summary)[0] / "plots" / name
    base = make_summary(images)
    no_ecdf = make_summary(images)
    for block in no_ecdf["systems"].values():
        block["latency_ms"]["ecdf_ms"] = []
    cheaper = make_summary(images)
    cheaper["systems"]["A"]["cost_per_1000_usd"].update(total=0.5, ci_lo=0.4, ci_high=0.6)
    for name in ("latency_ecdf.svg", "latency_ecdf.png"):
        assert plot(base, name, "b1").read_bytes() != plot(no_ecdf, name, "b2").read_bytes()
    assert "no latency-eligible queries" in plot(no_ecdf, "latency_ecdf.svg", "b3").read_text()
    for name in ("cost_per_1000.svg", "cost_per_1000.png"):
        assert plot(base, name, "b4").read_bytes() != plot(cheaper, name, "b5").read_bytes()
    assert plot(base, "latency_ecdf.svg", "b6").read_bytes() == plot(cheaper, "latency_ecdf.svg", "b7").read_bytes()


def test_a_family_test_row_lists_raw_then_adjusted_p_in_column_order() -> None:
    row = make_summary(write_images_stub())["contrasts"]["primary"][0]
    cells = dict(zip(family_test_header("90%"), family_test_row("primary", row, "90%"), strict=True))
    assert cells["Raw p"] == "0.0123" and cells["Holm-adjusted p"] == "0.0246" and "Effect (90% CI)" in cells
    assert family_test_row("primary", row, "90%") == [
        "primary", "B vs A", "hit@1", "sign-flip permutation", "+5.0 points (90% CI +0.0 to +10.0 points)",
        "0.0500", "0.0123", "0.0246", "yes", "12 / 4", "100",
    ]  # fmt: skip


def write_images_stub() -> dict[str, str]:
    return dict.fromkeys(("query", "catalog_a", "catalog_b", "correct"), "x.jpg")


def test_one_query_is_not_pluralised() -> None:
    row = make_summary(write_images_stub())["contrasts"]["primary"][0]
    row.update(n_common=1, n_10=1)
    assert "over 1 query." in sentence(row, confirmatory=True, ci="95%") and "In 1 query only B was right" in sentence(row, confirmatory=True, ci="95%")


def test_the_stack_mapping_follows_the_owners_answer(tmp_path: Path) -> None:
    _, text = _build(tmp_path)
    section = text.split("## How each system maps onto a typical stack")[1].split("## What this does not show")[0]
    assert "only stores vectors and runs the nearest-neighbour search" in section
    assert "Elasticsearch 9.5.x or 8.19.x behind Liferay" in section
    assert "the application calls every model (VLM, embedding, rerank) itself" in section
    for bullet in (
        "- **A:** the application captions the photo with the VLM and embeds the caption;",
        "- **A+R:** as A, plus the application reranks A's top 100 with the reranker.",
        "- **C:** the same text vector field as A; the application embeds the query photo with the multimodal model",
        "- **B:** as C, plus a second vector field holding the embedded catalog images.",
    ):
        assert bullet in section
    assert "inference endpoint" not in text and "supports image input" not in text


def _unlink_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make removing a file fail beneath the real ``shutil.rmtree`` (the suite runs as root, so chmod cannot)."""
    real_unlink = os.unlink

    def refuse(path: Any, *args: Any, **kwargs: Any) -> None:
        if kwargs.get("dir_fd") is not None or "report" in str(path):
            raise PermissionError(f"cannot remove {path}")
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", refuse)


def test_a_cleanup_failure_fails_the_report_instead_of_being_swallowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report_dir, _ = _build(tmp_path)
    path = report_dir.parent / "summary.json"
    _unlink_fails(monkeypatch)
    with pytest.raises(PermissionError):
        build_report(path, report_dir, related_runs=(), base_dir=tmp_path)


def test_the_command_exits_1_when_cleanup_fails_and_2_when_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import report as report_script
    from tests.unit.index_world import write_index_config

    report_dir, _ = _build(tmp_path)
    config = write_index_config(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(report_script, "setup_logging", lambda **kwargs: None)
    args = ["--run", report_dir.parent.name, "--config", str(config)]
    _unlink_fails(monkeypatch)
    assert report_script.main(args) == 1  # a cleanup or write failure
    assert report_script.main(["--run", "no-such-run", "--config", str(config)]) == 2  # a refused report
