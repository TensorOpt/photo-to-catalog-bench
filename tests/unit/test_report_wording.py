"""Wording of the report after the first measured run (DESIGN.md §6.4, §7.1, §8)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from benchmark.report.appendix import limitations
from benchmark.report.build import build_report
from benchmark.report.formatting import ReportError, faster_share
from benchmark.report.limitations import CAPTIONS_NOT_REPEATABLE, query_photo_limitation
from tests.unit.report_world import make_summary, write_images, write_summary


def _build(root: Path, mutate: Any = None) -> tuple[Path, str]:
    summary = make_summary(write_images(root))
    if mutate is not None:
        mutate(summary)
    path = write_summary(root, summary)
    report_dir = path.parent / "report"
    build_report(path, report_dir, related_runs=(), base_dir=root)
    return report_dir, (report_dir / "report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (1.0, "100%"),
        (0.0, "0%"),
        (1159 / 1161, "99.8%"),
        (1163 / 1164, "99.9%"),
        (1 - 1 / 1_000_000, "more than 99.9%"),
        (2 / 1161, "0.2%"),
        (1 / 1_000_000, "less than 0.1%"),
        (0.62, "62.0%"),
        (0.5, "50.0%"),
        (None, "n/a"),
    ],
)
def test_a_share_of_faster_queries_is_never_rounded_to_all_or_none(value: float | None, text: str) -> None:
    assert faster_share(value) == text


def test_a_share_just_below_one_is_not_shown_as_100_percent() -> None:
    assert faster_share(1 - 1e-4) == "more than 99.9%"
    assert faster_share(1e-4) == "less than 0.1%"


def test_the_sentences_and_tables_use_the_share_rule(tmp_path: Path) -> None:
    def mutate(summary: dict[str, Any]) -> None:
        rows = [r for group in summary["contrasts"].values() for r in group]
        rows += summary["sensitivity"]["latency_including_retries"]["contrasts"]
        for row in rows:
            if row["metric"] == "total_ms":
                row["share_first_faster"] = 1 - 1e-5

    _, text = _build(tmp_path, mutate)
    assert "in more than 99.9% of queries" in text
    assert "more than 99.9% " in text.split("# Technical appendix")[1]
    assert "100%" not in text.replace("(0-100%)", "")


def test_the_query_photo_limitation_follows_the_query_set() -> None:
    mvr, spin = query_photo_limitation("mvr"), query_photo_limitation("spin")
    assert "computer renders" in mvr and "render" not in spin and "turntable" in spin
    with pytest.raises(ReportError, match="query set"):
        query_photo_limitation("other")


CUSTOMER_PHOTOS_TEXT = (
    "The test photos were posted by customers with their Amazon reviews. They were checked by an AI model before any "
    "search, and only photos in which the product can be recognised were kept, so the set is easier than everything "
    "customers would send. People who photograph a product for a review already own it and often show it in use or in "
    "its packaging; someone searching for a product may photograph it differently. The photos are public and may be in "
    "the training data of the models."
)


def test_the_customer_limitation_is_the_text_of_design_section_8() -> None:
    assert query_photo_limitation("customer") == CUSTOMER_PHOTOS_TEXT
    assert CUSTOMER_PHOTOS_TEXT in (Path(__file__).resolve().parents[2] / "DESIGN.md").read_text(encoding="utf-8")


def test_the_customer_report_says_who_took_the_photos_and_shows_no_p_values(tmp_path: Path) -> None:
    def mutate(summary: dict[str, Any]) -> None:
        summary["query_set"] = "customer"

    _, text = _build(tmp_path, mutate)
    main, appendix = text.split("# Technical appendix")
    assert "photos that customers posted with their reviews, searched against the whole catalog" in main.split("## Results")[0]
    for section in (main, appendix):
        assert CUSTOMER_PHOTOS_TEXT in section
    assert "renders" not in main and "Query set: customer" in appendix


@pytest.mark.parametrize("query_set", ["mvr", "spin"])
def test_both_sections_carry_the_same_query_photo_text(tmp_path: Path, query_set: str) -> None:
    def mutate(summary: dict[str, Any]) -> None:
        summary["query_set"] = query_set

    _, text = _build(tmp_path, mutate)
    main, appendix = text.split("# Technical appendix")
    for section in (main, appendix):
        assert query_photo_limitation(query_set) in section
    if query_set == "spin":
        assert "renders" not in main
    assert "Re-listed copies count as wrong" in appendix


def test_the_caption_limitation_is_in_the_appendix_between_query_photos_and_relisted_copies(tmp_path: Path) -> None:
    _, text = _build(tmp_path)
    appendix = text.split("# Technical appendix")[1]
    marker = "**Captions are not repeatable.** "
    assert marker + CAPTIONS_NOT_REPEATABLE in appendix
    assert "no longer offer a temperature setting" in CAPTIONS_NOT_REPEATABLE
    assert appendix.index("**Query photos:**") < appendix.index(marker) < appendix.index("**Re-listed copies count as wrong.**")


def test_an_unknown_query_set_is_a_report_error(tmp_path: Path) -> None:
    def mutate(summary: dict[str, Any]) -> None:
        summary["query_set"] = "other"

    with pytest.raises(ReportError, match="query set"):
        _build(tmp_path, mutate)


def test_an_unknown_gallery_is_a_report_error(tmp_path: Path) -> None:
    def mutate(summary: dict[str, Any]) -> None:
        summary["gallery"] = "small"

    with pytest.raises(ReportError, match="unknown gallery"):
        _build(tmp_path, mutate)


def test_the_spin_limitation_states_the_side_angle() -> None:
    spin = query_photo_limitation("spin")
    assert "45 to 135 degrees" in spin and "not documented" in spin and "work against" in spin


def test_the_main_section_describes_the_test_set_in_plain_words(tmp_path: Path) -> None:
    _, text = _build(tmp_path)
    first = text.split("## Results")[0]
    assert "query set" not in first and "gallery" not in first and "mvr" not in first
    assert "Query set: mvr" in text.split("# Technical appendix")[1]


def test_the_hit_plot_axis_says_what_was_found(tmp_path: Path) -> None:
    report_dir, _ = _build(tmp_path)
    svg = (report_dir / "plots" / "hit_at_k.svg").read_text(encoding="utf-8")
    assert "Queries where the right product was found (%)" in svg and "Queries answered" not in svg


def _limitations_with_variants(variants: list[str]) -> list[str]:
    return limitations({"query_set": "mvr", "manifest": {"variants": variants}})


def test_the_siglip2_limitation_follows_the_catalog_image_item_when_the_variant_ran() -> None:
    items = _limitations_with_variants(["b-dinov2", "b-siglip2"])
    position = next(i for i, item in enumerate(items) if item.startswith("**Catalog images are small by default**"))
    assert items[position + 1].startswith("**Small catalog images handicap `b-siglip2`**")
    assert "The model expects 384 px images." in items[position + 1]
    assert "Its accuracy may be higher with larger catalog images." in items[position + 1]


@pytest.mark.parametrize("variants", [[], ["b-dinov2"], ["a-large"]])
def test_the_siglip2_limitation_is_absent_without_the_variant(variants: list[str]) -> None:
    items = _limitations_with_variants(variants)
    assert not any("b-siglip2" in item for item in items)
    assert len(items) == len(_limitations_with_variants([]))


CUSTOMER_LICENCE_PARAGRAPH = (
    "The query photos come from the Amazon Reviews 2023 dataset (McAuley Lab, UC San Diego), which states no licence. The "
    "rights stay with the people who took the photos. They are used here for research only; the photo set is not "
    "redistributed, and only the few examples above are shown."
)
RENDER_LISTING = "the listing the photo was made from"
CUSTOMER_LISTING = "the listing the photo was posted for"
RENDER_QUERY_COUNT = "**Query count is limited** by the number of ABO groups with 3D models. Small accuracy differences may be undetectable."
CUSTOMER_QUERY_COUNT = (
    "**Query count is limited** to one photo per relevance group and about 1,000 photos in total. Small accuracy "
    "differences may be undetectable."
)


@pytest.mark.parametrize("query_set", ["mvr", "spin", "customer"])
def test_listing_query_count_and_licence_follow_the_query_set(tmp_path: Path, query_set: str) -> None:
    def mutate(summary: dict[str, Any]) -> None:
        summary["query_set"] = query_set

    report_dir, text = _build(tmp_path, mutate)
    html = (report_dir / "examples.html").read_text(encoding="utf-8")
    customer = query_set == "customer"
    listing, other = (CUSTOMER_LISTING, RENDER_LISTING) if customer else (RENDER_LISTING, CUSTOMER_LISTING)
    for page in (text, html):
        assert listing in page and other not in page
    assert (CUSTOMER_QUERY_COUNT in text) is customer
    assert (RENDER_QUERY_COUNT in text) is not customer
    assert (CUSTOMER_LICENCE_PARAGRAPH in text) is customer
    assert "non-commercial, under CC BY-NC 4.0" in text


def test_the_customer_licence_paragraph_follows_the_abo_licence(tmp_path: Path) -> None:
    def mutate(summary: dict[str, Any]) -> None:
        summary["query_set"] = "customer"

    _, text = _build(tmp_path, mutate)
    assert text.index("non-commercial, under CC BY-NC 4.0") < text.index(CUSTOMER_LICENCE_PARAGRAPH)
