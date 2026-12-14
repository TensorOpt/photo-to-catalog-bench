"""Readers of run files, strict JSON writers and the chain rules used by ``bench analyze`` (DESIGN.md §5.2, §5.6, §10.4)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from benchmark.common.models import RankedResult, ScoredDoc
from benchmark.config import ConfigError, load_prices, rerank_unit_price, token_price
from benchmark.evaluation.chains import chain_of, exclusion_reason, retry_ok
from benchmark.evaluation.stats import Comparator, Contrast
from benchmark.io_csv import (
    CALL_KEYS,
    SUMMARY_KEYS,
    per_query_header,
    read_calls_jsonl,
    read_per_query_csv,
    read_results_csv,
    read_variability_csv,
    write_analysis_json,
    write_calls_jsonl,
    write_per_query_csv,
    write_results_csv,
    write_summary_json,
    write_variability_csv,
)
from tests.unit.analyze_world import PRICES_TEXT, call, clean_row, settings_and_prices

TS = "20261214T102229Z"


def test_per_query_round_trips_with_typed_cells(tmp_path: Path) -> None:
    variants = ("a-large", "a+r-fast", "b-dinov2")
    row = clean_row(3, variants)
    row.update(a_caption='a "red", chair\nwith a newline', a_error="http_503", q_attempts=None, frame_index=None)
    path = write_per_query_csv([row], TS, tmp_path, variants=variants)
    (read,) = read_per_query_csv(path, variants)
    assert read == row  # floats, ints, bools, strings and empty cells (None) all come back as written
    assert isinstance(read["a_ms_caption"], float) and isinstance(read["a_vlm_attempts"], int)
    assert isinstance(read["v_a_large_ms_caption"], float)  # "..._ms_caption" is a timing, not the caption text
    assert read["a_refused"] is False and read["v_a_large_caption"] == "big caption"


def test_per_query_reader_rejects_a_foreign_header_and_a_bad_cell(tmp_path: Path) -> None:
    path = write_per_query_csv([clean_row(0)], TS, tmp_path, variants=())
    with pytest.raises(ValueError, match="header differs"):
        read_per_query_csv(path, ("a-large",))
    path.write_text(path.read_text().replace(",false,", ",maybe,", 1))
    with pytest.raises(ValueError, match="true or false"):
        read_per_query_csv(path, ())
    assert len(per_query_header(())) == len(clean_row(0))


def test_results_reader_groups_by_variant_and_query_in_rank_order(tmp_path: Path) -> None:
    path = write_results_csv(
        {"A": [RankedResult("q1", [ScoredDoc("p2", 0.9), ScoredDoc("p1", 0.5)]), RankedResult("q2", [])], "B": [RankedResult("q1", [ScoredDoc("p1", 0.7)])]},
        TS, tmp_path,
    )  # fmt: skip
    assert read_results_csv(path) == {"A": {"q1": [("p2", 0.9), ("p1", 0.5)]}, "B": {"q1": [("p1", 0.7)]}}
    path.write_text(path.read_text().replace(",2\n", ",3\n"))
    with pytest.raises(ValueError, match="position 3 follows 1 rows"):
        read_results_csv(path)


def test_calls_reader_round_trips_and_checks_keys(tmp_path: Path) -> None:
    calls = [call("q", "A", "vlm", {"prompt_tokens": 1})]
    path = write_calls_jsonl(calls, TS, tmp_path)
    assert read_calls_jsonl(path) == calls
    path.write_text(json.dumps({"query_id": "q"}) + "\n")
    with pytest.raises(ValueError, match="keys of DESIGN.md"):
        read_calls_jsonl(path)
    assert set(calls[0]) == CALL_KEYS


def test_variability_reader(tmp_path: Path) -> None:
    path = tmp_path / "variability_x.csv"
    path.write_text("query_id,repeat,caption,caption_truncated,refused,error\nq1,0,a chair,false,false,\nq1,1,,false,true,\n")
    rows = read_variability_csv(path)
    assert rows[0] == {"query_id": "q1", "repeat": 0, "caption": "a chair", "caption_truncated": False, "refused": False, "error": None}
    assert rows[1]["caption"] is None and rows[1]["refused"] is True


def test_variability_writer_round_trips_through_the_reader_and_is_byte_stable(tmp_path: Path) -> None:
    rows = [
        {"query_id": "q1", "repeat": 0, "caption": "a chair, red", "caption_truncated": False, "refused": False, "error": None},
        {"query_id": "q1", "repeat": 1, "caption": "", "caption_truncated": False, "refused": True, "error": None},
        {"query_id": "q2", "repeat": 0, "caption": None, "caption_truncated": None, "refused": False, "error": "http_500"},
    ]
    path = write_variability_csv(rows, "20261214T102231Z", tmp_path)
    assert path.name == "variability_20261214T102231Z.csv"
    assert path.read_text().splitlines()[0] == "query_id,repeat,caption,caption_truncated,refused,error"
    back = read_variability_csv(path)
    assert back[0] == rows[0] and back[1] == {**rows[1], "caption": None} and back[2] == rows[2]  # an empty caption reads back as None
    first = path.read_bytes()
    assert write_variability_csv(rows, "20261214T102231Z", tmp_path).read_bytes() == first


def test_variability_writer_refuses_a_row_off_the_schema(tmp_path: Path) -> None:
    row = {"query_id": "q1", "repeat": 0, "caption": "c", "caption_truncated": False, "refused": False, "error": None}
    with pytest.raises(ValueError, match="columns differ"):
        write_variability_csv([{k: v for k, v in row.items() if k != "error"}], "20261214T102231Z", tmp_path)
    with pytest.raises(ValueError, match="columns differ"):
        write_variability_csv([{**row, "extra": 1}], "20261214T102231Z", tmp_path)


def test_strict_json_writers_refuse_nan_and_are_byte_stable(tmp_path: Path) -> None:
    summary = {**dict.fromkeys(SUMMARY_KEYS), "flags": {"z": 1, "y": True}, "systems": [1.5, None]}
    first = write_summary_json(summary, tmp_path).read_bytes()
    assert write_summary_json(dict(reversed(summary.items())), tmp_path).read_bytes() == first
    assert first.endswith(b"\n") and json.loads(first) == summary
    with pytest.raises(ValueError, match="Out of range float"):
        write_summary_json({**summary, "n_queries": math.nan}, tmp_path)
    with pytest.raises(ValueError, match="exactly the keys"):
        write_summary_json({**summary, "extra": 1}, tmp_path)
    with pytest.raises(ValueError, match="exactly the keys"):
        write_summary_json({k: v for k, v in summary.items() if k != "settings"}, tmp_path)
    assert write_analysis_json({"run_id": "r"}, TS, tmp_path).name == f"analysis_{TS}.json"
    with pytest.raises(ValueError, match="Out of range float"):
        write_analysis_json({"x": math.inf}, TS, tmp_path)


# --- chains ------------------------------------------------------------------------------------------------------


def _row(**over: Any) -> dict[str, Any]:
    row = clean_row(0, ("a-large", "a+r-fast", "b-dinov2"))
    row.update(over)
    return row


@pytest.mark.parametrize(
    ("over", "expected"),
    [
        ({}, {"A": None, "A+R": None, "B": None, "C": None, "a-large": None, "a+r-fast": None, "b-dinov2": None}),
        ({"a_vlm_attempts": 3}, {"A": "retry", "A+R": "retry", "B": None, "C": None, "a-large": None, "a+r-fast": "retry"}),
        ({"r_attempts": 2}, {"A": None, "A+R": "retry", "a+r-fast": None, "B": None}),  # a rerank retry touches A+R only
        ({"v_a_r_fast_attempts": 2}, {"A": None, "A+R": None, "a+r-fast": "retry"}),
        ({"v_a_large_vlm_attempts": 2}, {"A": None, "a-large": "retry"}),  # a retry inside a-large alone
        ({"q_attempts": 2}, {"A": None, "B": "retry", "C": "retry"}),
        ({"q_error": "timeout", "q_attempts": 4}, {"B": "failure", "C": "failure", "A": None}),
        ({"a_error": "http_500", "a_vlm_attempts": 4}, {"A": "failure", "A+R": "failure", "a+r-fast": "failure", "a-large": None, "B": None}),
        ({"r_error": "timeout", "r_attempts": 4}, {"A": None, "A+R": "failure", "a+r-fast": None}),
        ({"a_refused": True, "a_embed_attempts": 0, "r_attempts": 0}, {"A": "refusal", "A+R": "refusal", "a+r-fast": "refusal", "a-large": None}),
        ({"v_a_large_refused": True}, {"a-large": "refusal", "A": None}),
        ({"a_embed_attempts": None, "a_ms_total": None}, {"A": "cache_hit", "A+R": "cache_hit", "B": None}),
        ({"r_ms_total": None}, {"A": None, "A+R": "cache_hit"}),  # a partial rerank cache hit: attempts filled, timing empty
        ({"v_b_dinov2_error": "x"}, {"b-dinov2": "failure"}),
        ({"v_b_dinov2_ms_total": None}, {"b-dinov2": "cache_hit"}),
    ],
)
def test_latency_eligibility_follows_each_systems_own_chain(over: dict[str, Any], expected: dict[str, str | None]) -> None:
    row = _row(**over)
    for system, reason in expected.items():
        assert exclusion_reason(row, system) == reason, system


def test_retry_sensitivity_needs_no_failure_and_filled_retry_timings() -> None:
    assert retry_ok(_row(a_vlm_attempts=3), "A")
    assert not retry_ok(_row(a_error="timeout"), "A")
    assert not retry_ok(_row(a_refused=True), "A+R")
    assert not retry_ok(_row(a_ms_total_incl_retries=None), "A")
    assert chain_of("b-dinov2").total == "v_b_dinov2_ms_total"
    with pytest.raises(ValueError, match="unknown system"):
        chain_of("X")


# --- stats extension, price helpers ------------------------------------------------------------------------------


def test_comparator_reports_the_test_statistics(tmp_path: Path) -> None:
    _, _, config = settings_and_prices(tmp_path)
    comparator = Comparator(config.stats, 1)
    systems = {
        "x": {f"q{i}": {"m": float(i % 2)} for i in range(8)},
        "y": {f"q{i}": {"m": 0.0} for i in range(8)},
    }
    (result,) = comparator.compare(systems, [Contrast("x", "y")], ["m"])
    assert result.statistic == pytest.approx(0.5)  # the mean difference the permutation test uses
    (same,) = comparator.compare({"x": systems["y"], "y": systems["y"]}, [Contrast("x", "y")], ["m"])
    assert same.statistic == 0.0 and same.note == "all_zero_delta"  # a sentinel
    (empty,) = comparator.compare({"x": {}, "y": {}}, [Contrast("x", "y")], ["m"])
    assert empty.statistic is None
    lat = {"x": {f"q{i}": {"ms": 100.0 + i} for i in range(30)}, "y": {f"q{i}": {"ms": 90.0 + (i % 5)} for i in range(30)}}
    (latency,) = comparator.compare_latency(lat, [Contrast("x", "y")], "ms")
    assert latency.statistic is not None and latency.statistic >= 0.0


def test_price_helpers_check_the_unit(tmp_path: Path) -> None:
    path = tmp_path / "prices.yaml"
    path.write_text(PRICES_TEXT)
    prices = load_prices(path)
    assert token_price(prices, "vlm-stub", "output") == pytest.approx(15.0 / 1e6)
    assert rerank_unit_price("tokens", prices, "rerank-v5.0-pro") == pytest.approx(1.0 / 1e6)
    with pytest.raises(ConfigError, match="factor of 1,000"):
        rerank_unit_price("search_units", prices, "rerank-v5.0-pro")
    search_units = load_prices(_write(tmp_path, PRICES_TEXT.replace("rerank-v5.0-pro: {unit: per_1m_tokens", "rerank-v5.0-pro: {unit: per_1k_search_units")))
    with pytest.raises(ConfigError, match="expected per_1m_tokens"):
        token_price(search_units, "rerank-v5.0-pro", "input")


def _write(root: Path, text: str) -> Path:
    path = root / "other_prices.yaml"
    path.write_text(text)
    return path
