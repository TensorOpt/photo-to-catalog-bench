"""Artifact writers: byte-stable CSV and JSON files (DESIGN.md §5.2, §10.1, §10.3, §10.4)."""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from benchmark import io_csv
from benchmark.common.models import Product, RankedResult, ScoredDoc
from benchmark.config import Config, load_config
from tests.fixture_files import FIXTURE_CONFIG

REPO_ROOT = Path(__file__).resolve().parents[2]
TS = "20261214T102231Z"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _row(header: tuple[str, ...], **values: Any) -> dict[str, Any]:
    """A row with every column empty except the given ones."""
    row: dict[str, Any] = {column: None for column in header}
    row.update(values)
    return row


@pytest.fixture
def config(monkeypatch: pytest.MonkeyPatch) -> Config:
    for var in ("COHERE_API_KEY", "VLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    return load_config(FIXTURE_CONFIG)


# --- cells -----------------------------------------------------------------------------------


def test_float_cell_nan_and_none_are_empty() -> None:
    assert io_csv._float_cell(math.nan) == ""
    assert io_csv._float_cell(None) == ""


def test_float_cell_uses_repr_even_for_numpy_floats() -> None:
    assert io_csv._float_cell(0.1) == "0.1"
    assert io_csv._float_cell(1e-07) == "1e-07"
    assert io_csv._float_cell(float(np.float64(0.30000000000000004))) == "0.30000000000000004"
    assert io_csv._float_cell(np.float64(0.5)) == "0.5"  # not "np.float64(0.5)"


def test_bool_cell() -> None:
    assert io_csv._bool_cell(True) == "true"
    assert io_csv._bool_cell(False) == "false"
    assert io_csv._bool_cell(None) == ""


def test_cell_dispatches_on_type() -> None:
    assert io_csv._cell(None) == ""
    assert io_csv._cell(True) == "true"  # bool before int
    assert io_csv._cell(3) == "3"
    assert io_csv._cell(1.5) == "1.5"
    assert io_csv._cell(math.nan) == ""
    assert io_csv._cell("x") == "x"
    with pytest.raises(TypeError):
        io_csv._cell([1, 2])  # no CSV cell holds a list or JSON (DESIGN.md §5.2)


# --- result_{ts}.csv -------------------------------------------------------------------------


def _results() -> dict[str, list[RankedResult]]:
    return {
        "A": [RankedResult("q1", [ScoredDoc("P2", 0.5), ScoredDoc("P1", 0.25)])],
        "A+R": [RankedResult("q1", [ScoredDoc("P1", 0.1)]), RankedResult("q2", [])],
    }


def test_write_results_csv_content_and_position(tmp_path: Path) -> None:
    path = io_csv.write_results_csv(_results(), TS, tmp_path)
    assert path == tmp_path / f"result_{TS}.csv"
    assert _read(path).splitlines() == [
        "variant,query_id,product_id,score,position",
        "A,q1,P2,0.5,1",
        "A,q1,P1,0.25,2",
        "A+R,q1,P1,0.1,1",
    ]


def test_write_results_csv_twice_is_byte_identical(tmp_path: Path) -> None:
    first = io_csv.write_results_csv(_results(), TS, tmp_path / "a").read_bytes()
    second = io_csv.write_results_csv(_results(), TS, tmp_path / "b").read_bytes()
    assert first == second


def test_write_results_csv_overwrite_same_path(tmp_path: Path) -> None:
    io_csv.write_results_csv(_results(), TS, tmp_path)
    path = io_csv.write_results_csv({"A": []}, TS, tmp_path)
    assert _read(path) == "variant,query_id,product_id,score,position\n"


def test_write_results_csv_numpy_score_uses_plain_repr(tmp_path: Path) -> None:
    results = {"B": [RankedResult("q", [ScoredDoc("P", np.float64(0.125))])]}  # type: ignore[arg-type]
    assert "B,q,P,0.125,1" in _read(io_csv.write_results_csv(results, TS, tmp_path))


# --- atomic writes ---------------------------------------------------------------------------


def test_write_is_atomic_failure_keeps_old_file_and_leaves_no_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = io_csv.write_results_csv(_results(), TS, tmp_path)
    before = path.read_bytes()

    def boom(src: object, dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        io_csv.write_results_csv({"A": []}, TS, tmp_path)
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


def test_write_uses_temporary_name_in_same_directory_then_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def spy(src: Any, dst: Any) -> None:
        calls.append((Path(src), Path(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    path = io_csv.write_results_csv(_results(), TS, tmp_path)
    assert len(calls) == 1
    src, dst = calls[0]
    assert dst == path
    assert src.parent == path.parent
    assert src != dst


def test_artifact_mode_matches_plain_open(tmp_path: Path) -> None:
    umask = os.umask(0)
    os.umask(umask)
    path = io_csv.write_results_csv(_results(), TS, tmp_path)
    assert path.stat().st_mode & 0o777 == 0o666 & ~umask


def test_output_dir_is_created(tmp_path: Path) -> None:
    path = io_csv.write_results_csv({}, TS, tmp_path / "runs" / TS)
    assert path.is_file()


# --- per_query_{ts}.csv ----------------------------------------------------------------------


def test_per_query_header_order_without_variants() -> None:
    header = io_csv.per_query_header(())
    assert header[:12] == (
        "query_id", "group_id", "product_id", "view_id", "frame_index", "query_bytes",
        "query_width", "query_height", "pipeline_order", "search_order", "rerank_order", "session",
    )  # fmt: skip
    assert header[12] == "a_caption"
    assert header.index("q_ms_embed") > header.index("a_refused")
    assert header[-1] == "c_ms_total_incl_retries"
    assert len(header) == len(set(header))


def test_per_query_variant_columns_in_fixed_order_not_flag_order() -> None:
    forward = io_csv.per_query_header(("a-large", "a+r-fast", "b-dinov2", "b-siglip2"))
    flipped = io_csv.per_query_header(("b-siglip2", "a+r-fast", "a-large", "b-dinov2"))
    assert forward == flipped
    base = io_csv.per_query_header(())
    assert forward[: len(base)] == base
    extra = forward[len(base) :]
    assert extra.index("v_a_large_caption") < extra.index("v_a_r_fast_ms_rerank")
    assert extra.index("v_a_r_fast_ms_rerank") < extra.index("v_b_dinov2_ms_preprocess")
    assert extra.index("v_b_dinov2_ms_preprocess") < extra.index("v_b_siglip2_ms_preprocess")


def test_per_query_a_large_columns_follow_a_order() -> None:
    header = io_csv.per_query_header(("a-large",))
    a_suffixes = [c[2:] for c in header if c.startswith("a_")]
    v_suffixes = [c[len("v_a_large_") :] for c in header if c.startswith("v_a_large_")]
    assert v_suffixes == a_suffixes
    assert "caption" in v_suffixes and "refused" in v_suffixes


def test_per_query_variants_columns_exact() -> None:
    header = io_csv.per_query_header(("a+r-fast", "b-dinov2"))
    base = io_csv.per_query_header(())
    assert header[len(base) :] == (
        "v_a_r_fast_ms_rerank", "v_a_r_fast_ms_total", "v_a_r_fast_billed",
        "v_a_r_fast_billed_live", "v_a_r_fast_attempts", "v_a_r_fast_error",
        "v_a_r_fast_ms_total_incl_retries",
        "v_b_dinov2_ms_preprocess", "v_b_dinov2_ms_embed", "v_b_dinov2_ms_search",
        "v_b_dinov2_ms_total", "v_b_dinov2_gpu_seconds", "v_b_dinov2_k_final",
        "v_b_dinov2_n_images_kept", "v_b_dinov2_error",
    )  # fmt: skip


def test_per_query_unknown_or_duplicate_variant_is_an_error() -> None:
    with pytest.raises(ValueError, match="nope"):
        io_csv.per_query_header(("nope",))
    with pytest.raises(ValueError, match="duplicate"):
        io_csv.per_query_header(("a-large", "a-large"))


def test_write_per_query_csv_cells(tmp_path: Path) -> None:
    header = io_csv.per_query_header(())
    caption = 'a "red", chair\nwith ünïcode'
    row = _row(
        header,
        query_id="mvr-1",
        session=0,
        a_caption=caption,
        a_caption_truncated=False,
        a_refused=True,
        a_ms_caption=math.nan,
        a_ms_embed=12.5,
        a_vlm_input_tokens=1234.0,
    )
    path = io_csv.write_per_query_csv([row], TS, tmp_path, variants=())
    assert path == tmp_path / f"per_query_{TS}.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        parsed = list(csv.DictReader(handle))
    assert len(parsed) == 1
    cells = parsed[0]
    assert cells["a_caption"] == caption
    assert cells["a_caption_truncated"] == "false"
    assert cells["a_refused"] == "true"
    assert cells["a_ms_caption"] == ""  # NaN becomes an empty cell
    assert cells["a_ms_embed"] == "12.5"
    assert cells["a_vlm_input_tokens"] == "1234.0"
    assert cells["view_id"] == ""
    assert "\r" not in _read(path)


def test_write_per_query_csv_twice_is_byte_identical(tmp_path: Path) -> None:
    header = io_csv.per_query_header(("a-large",))
    rows = [_row(header, query_id=f"q{i}", a_ms_total=0.1 * i) for i in range(5)]
    first = io_csv.write_per_query_csv(rows, TS, tmp_path / "a", variants=("a-large",))
    second = io_csv.write_per_query_csv(rows, TS, tmp_path / "b", variants=("a-large",))
    assert first.read_bytes() == second.read_bytes()


def test_write_per_query_csv_rejects_missing_and_unknown_columns(tmp_path: Path) -> None:
    header = io_csv.per_query_header(())
    missing = {k: None for k in header if k != "a_caption"}
    with pytest.raises(ValueError, match="a_caption"):
        io_csv.write_per_query_csv([missing], TS, tmp_path, variants=())
    unknown = _row(header)
    unknown["surprise"] = 1
    with pytest.raises(ValueError, match="surprise"):
        io_csv.write_per_query_csv([unknown], TS, tmp_path, variants=())
    assert list(tmp_path.iterdir()) == []  # nothing written on a bad row


def test_write_per_query_csv_rejects_variant_columns_of_inactive_variant(tmp_path: Path) -> None:
    header = io_csv.per_query_header(("a-large",))
    with pytest.raises(ValueError, match="v_a_large_caption"):
        io_csv.write_per_query_csv([_row(header)], TS, tmp_path, variants=())


def test_write_per_query_csv_rejects_list_cell(tmp_path: Path) -> None:
    header = io_csv.per_query_header(())
    with pytest.raises(TypeError):
        io_csv.write_per_query_csv([_row(header, a_caption=["x"])], TS, tmp_path, variants=())


# --- calls_{ts}.jsonl ------------------------------------------------------------------------


def _call(**overrides: Any) -> dict[str, Any]:
    call: dict[str, Any] = {
        "query_id": "mvr-123", "session": 0, "phase": "measured", "pipeline": "caption",
        "system": "A", "call": "vlm", "model_id": "m", "model_id_returned": "m-2",
        "attempts": 2, "connection_reused": True, "stale_reconnects": 0,
        "n_items_total": 1, "n_items_cached": 0, "n_items_sent": 1,
        "failed_attempts": [{"attempt": 1, "error_code": "http_503", "status": 503, "ms": 812.4}],
        "error_code": None, "refused": False, "refusal_reason": None, "caption_truncated": False,
        "ms": 1530.2, "ms_incl_retries": 3391.0, "usage": {"input": 10, "output": 5},
        "cache_keys": ["ab"], "cache_namespace": "vlm/m", "cache_status": None,
        "local_cache_hit": False,
    }  # fmt: skip
    call.update(overrides)
    return call


def test_write_calls_jsonl_one_canonical_line_per_call(tmp_path: Path) -> None:
    calls = [_call(), _call(query_id="mvr-124", ms=None, error_code="http_503")]
    path = io_csv.write_calls_jsonl(calls, TS, tmp_path)
    assert path == tmp_path / f"calls_{TS}.jsonl"
    text = _read(path)
    lines = text.splitlines()
    assert text.endswith("\n") and len(lines) == 2
    assert [json.loads(line) for line in lines] == calls
    assert lines[0] == json.dumps(calls[0], sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def test_write_calls_jsonl_twice_is_byte_identical(tmp_path: Path) -> None:
    calls = [_call(), _call(query_id="b")]
    first = io_csv.write_calls_jsonl(calls, TS, tmp_path / "a").read_bytes()
    second = io_csv.write_calls_jsonl(calls, TS, tmp_path / "b").read_bytes()
    assert first == second


def test_write_calls_jsonl_empty(tmp_path: Path) -> None:
    assert io_csv.write_calls_jsonl([], TS, tmp_path).read_bytes() == b""


def test_write_calls_jsonl_rejects_wrong_keys(tmp_path: Path) -> None:
    missing = _call()
    del missing["usage"]
    with pytest.raises(ValueError, match="usage"):
        io_csv.write_calls_jsonl([missing], TS, tmp_path)
    with pytest.raises(ValueError, match="extra"):
        io_csv.write_calls_jsonl([_call(extra=1)], TS, tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(("key", "value"), [("phase", "bogus"), ("call", "bogus")])
def test_write_calls_jsonl_rejects_unknown_enumerated_values(
    tmp_path: Path, key: str, value: str
) -> None:
    with pytest.raises(ValueError, match=value):
        io_csv.write_calls_jsonl([_call(**{key: value})], TS, tmp_path)


def test_write_calls_jsonl_accepts_every_documented_phase_and_call(tmp_path: Path) -> None:
    phases = ("warmup", "measured", "smoke", "variability", "replay_fill")
    kinds = ("vlm", "embed_text", "embed_image", "rerank", "local_embed")
    calls = [_call(phase=p) for p in phases] + [_call(call=k) for k in kinds]
    io_csv.write_calls_jsonl(calls, TS, tmp_path)


def test_write_calls_jsonl_nan_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        io_csv.write_calls_jsonl([_call(ms=math.nan)], TS, tmp_path)
    assert list(tmp_path.iterdir()) == []


# --- metrics_{ts}.csv, comparison_{ts}.csv, latency_comparison_{ts}.csv ----------------------


def test_write_metrics_csv(tmp_path: Path) -> None:
    header = io_csv.METRICS_HEADER
    rows = [
        _row(header, variant="A", query_id="q1", **{"hit@1": 1, "hit@5": 1, "hit@10": 1, "hit@100": 1},
             **{"mrr@100": 1.0, "first_relevant_rank": 1, "n_results": 100}),
        _row(header, variant="A", query_id="q2", **{"hit@1": 0, "hit@5": 0, "hit@10": 0, "hit@100": 0},
             **{"mrr@100": 0.0, "first_relevant_rank": None, "n_results": 0}),
    ]  # fmt: skip
    path = io_csv.write_metrics_csv(rows, TS, tmp_path)
    assert path == tmp_path / f"metrics_{TS}.csv"
    assert _read(path).splitlines() == [
        "variant,query_id,hit@1,hit@5,hit@10,hit@100,mrr@100,first_relevant_rank,n_results",
        "A,q1,1,1,1,1,1.0,1,100",
        "A,q2,0,0,0,0,0.0,,0",
    ]


def test_write_comparison_csv_nan_empty_bool_lowercase(tmp_path: Path) -> None:
    header = io_csv.COMPARISON_HEADER
    row = _row(
        header, system_a="B", system_b="A", metric="hit@1", value_a=0.5, value_b=math.nan,
        delta=None, p_value=0.04, significant_raw=True, in_family=False,
        p_value_adjusted=None, significant=None, n_common=50,
    )  # fmt: skip
    path = io_csv.write_comparison_csv([row], TS, tmp_path)
    assert _read(path).splitlines()[1] == "B,A,hit@1,0.5,,,,,0.04,true,false,,,50"


def test_write_latency_comparison_csv(tmp_path: Path) -> None:
    header = io_csv.LATENCY_COMPARISON_HEADER
    row = _row(
        header, system_a="B", system_b="A", metric="total_ms", median_a=410.5, median_b=1930.25,
        delta=-1519.75, share_first_faster=0.98, significant_raw=True, in_family=True,
        p_value_adjusted=0.001, significant=True, n_common=48,
    )  # fmt: skip
    path = io_csv.write_latency_comparison_csv([row, row], TS, tmp_path)
    assert path == tmp_path / f"latency_comparison_{TS}.csv"
    lines = _read(path).splitlines()
    assert lines[1] == "B,A,total_ms,410.5,1930.25,-1519.75,,,0.98,,true,true,0.001,true,48"
    assert lines[1] == lines[2]


@pytest.mark.parametrize(
    "writer_name",
    ["write_metrics_csv", "write_comparison_csv", "write_latency_comparison_csv"],
)
def test_table_writers_reject_wrong_columns(tmp_path: Path, writer_name: str) -> None:
    writer = getattr(io_csv, writer_name)
    with pytest.raises(ValueError, match="bogus"):
        writer([{"bogus": 1}], TS, tmp_path)
    assert list(tmp_path.iterdir()) == []


# --- run_config_{ts}.json --------------------------------------------------------------------


def test_run_config_has_secret_names_never_values_even_when_env_is_set(
    tmp_path: Path, config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COHERE_API_KEY", "co-super-secret-value")
    monkeypatch.setenv("VLM_API_KEY", "vlm-super-secret-value")
    path = io_csv.write_run_config(config, TS, tmp_path)
    assert path == tmp_path / f"run_config_{TS}.json"
    text = _read(path)
    assert "super-secret-value" not in text
    payload = json.loads(text)
    assert payload["config"]["models"]["embed"]["api_key"] == "${COHERE_API_KEY}"
    assert payload["config"]["models"]["rerank"]["api_key"] == "${COHERE_API_KEY}"
    assert payload["config"]["models"]["vlm"]["api_key"] == "${VLM_API_KEY}"


def test_run_config_never_reads_the_secret(
    tmp_path: Path, config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    from benchmark.config import Secret

    def forbidden(self: Secret) -> str:
        raise AssertionError("a writer must never call Secret.value()")

    monkeypatch.setattr(Secret, "value", forbidden)
    io_csv.write_run_config(config, TS, tmp_path)


def test_run_config_keeps_non_secret_values_under_secret_looking_keys(
    tmp_path: Path, config: Config
) -> None:
    payload = json.loads(_read(io_csv.write_run_config(config, TS, tmp_path)))
    assert payload["config"]["models"]["vlm"]["max_tokens_field"] == config.models.vlm.max_tokens_field
    assert payload["config"]["models"]["rerank"]["max_tokens_per_doc"] == config.models.rerank.max_tokens_per_doc


def test_run_config_matches_config_snapshot_plus_extra(tmp_path: Path, config: Config) -> None:
    extra = {"resolved_models": {"b-dinov2": "abc123"}, "run_mode": "measured", "materialized": False}
    payload = json.loads(_read(io_csv.write_run_config(config, TS, tmp_path, extra=extra)))
    assert payload["config"] == config.snapshot() and payload["seed"] == config.seed
    assert {k: v for k, v in payload.items() if k not in extra} == {"config": config.snapshot(), "seed": config.seed}
    assert {k: payload[k] for k in extra} == extra


@pytest.mark.parametrize("key", ["seed", "config"])
def test_run_config_extra_may_not_overwrite_the_snapshot_or_the_seed(tmp_path: Path, config: Config, key: str) -> None:
    with pytest.raises(ValueError, match=key):
        io_csv.write_run_config(config, TS, tmp_path, extra={key: 1})
    assert list(tmp_path.iterdir()) == []


def test_run_config_redacts_secret_named_extra_values(tmp_path: Path, config: Config) -> None:
    extra = {
        "host": {"api_key": "literal-leak", "ok": "fine", "token": "${KEPT_NAME}"},
        "headers": [{"password": "p4ss"}, {"secret": ["x", "${V}"]}],
    }
    text = _read(io_csv.write_run_config(config, TS, tmp_path, extra=extra))
    assert "literal-leak" not in text and "p4ss" not in text and '"x"' not in text
    payload = json.loads(text)
    assert payload["host"] == {"api_key": "${REDACTED}", "ok": "fine", "token": "${KEPT_NAME}"}
    assert payload["headers"] == [{"password": "${REDACTED}"}, {"secret": ["${REDACTED}", "${V}"]}]


def test_redact_secrets_is_pure_and_keeps_non_strings() -> None:
    original = {"api_key": "leak", "max_tokens": 150, "nested": {"credential": None}}
    redacted = io_csv._redact_secrets(original)
    assert original["api_key"] == "leak"
    assert redacted == {"api_key": "${REDACTED}", "max_tokens": 150, "nested": {"credential": None}}


def test_run_config_twice_is_byte_identical_and_sorted(tmp_path: Path, config: Config) -> None:
    first = io_csv.write_run_config(config, TS, tmp_path / "a", extra={"z": 1, "a": 2})
    second = io_csv.write_run_config(config, TS, tmp_path / "b", extra={"a": 2, "z": 1})
    assert first.read_bytes() == second.read_bytes()
    text = _read(first)
    assert text.endswith("}\n")
    assert text.index('"a": 2') < text.index('"z": 1')


def test_run_config_nan_is_refused(tmp_path: Path, config: Config) -> None:
    with pytest.raises(ValueError):
        io_csv.write_run_config(config, TS, tmp_path, extra={"x": math.nan})
    assert list(tmp_path.iterdir()) == []


def test_update_run_config_sets_run_items_and_keeps_the_rest(tmp_path: Path, config: Config) -> None:
    io_csv.write_run_config(config, TS, tmp_path, extra={"materialized": False, "run_id": TS})
    before = json.loads(_read(tmp_path / f"run_config_{TS}.json"))
    path = io_csv.update_run_config(tmp_path, TS, {"materialized": True, "diagnostics": {"n_queries": 3}})
    assert path == tmp_path / f"run_config_{TS}.json"
    after = json.loads(_read(path))
    assert after["materialized"] is True and after["diagnostics"] == {"n_queries": 3}
    assert {k: v for k, v in after.items() if k not in ("materialized", "diagnostics")} == {
        k: v for k, v in before.items() if k != "materialized"
    }
    assert _read(path).endswith("}\n") and not [p for p in tmp_path.iterdir() if p.name != path.name]


def test_update_run_config_is_byte_identical_when_applied_twice(tmp_path: Path, config: Config) -> None:
    io_csv.write_run_config(config, TS, tmp_path, extra={"materialized": False})
    first = io_csv.update_run_config(tmp_path, TS, {"materialized": True, "diagnostics": {"a": 1}}).read_bytes()
    assert io_csv.update_run_config(tmp_path, TS, {"materialized": True, "diagnostics": {"a": 1}}).read_bytes() == first


@pytest.mark.parametrize("key", ["config", "seed", "variants", "run_id"])
def test_update_run_config_refuses_the_snapshot_and_the_start_items_and_redacts_secrets(
    tmp_path: Path, config: Config, key: str
) -> None:
    io_csv.write_run_config(config, TS, tmp_path)
    before = (tmp_path / f"run_config_{TS}.json").read_bytes()
    with pytest.raises(ValueError, match=key):
        io_csv.update_run_config(tmp_path, TS, {key: 2})
    assert (tmp_path / f"run_config_{TS}.json").read_bytes() == before
    text = _read(io_csv.update_run_config(tmp_path, TS, {"host": {"api_key": "leak"}}))
    assert "leak" not in text and json.loads(text)["host"] == {"api_key": "${REDACTED}"}


def test_update_run_config_needs_an_existing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        io_csv.update_run_config(tmp_path, TS, {"materialized": True})


# --- query_vectors_{ts}.npz --------------------------------------------------------------------


def test_query_vectors_npz_loads_without_pickle_and_keeps_names_nan_and_dtype(tmp_path: Path) -> None:
    arrays = {
        "caption_vectors": np.array([[1, 0], [np.nan, np.nan]], dtype=np.float32),
        "image_vectors__b-dinov2": np.array([[0, 1], [1, 0]], dtype=np.float32),
    }
    path = io_csv.write_query_vectors_npz(["mvr-a", "mvr-bb"], arrays, TS, tmp_path)
    assert path == tmp_path / f"query_vectors_{TS}.npz"
    with np.load(path, allow_pickle=False) as loaded:
        assert sorted(loaded.files) == ["caption_vectors", "image_vectors__b-dinov2", "query_ids"]
        assert loaded["query_ids"].tolist() == ["mvr-a", "mvr-bb"] and loaded["query_ids"].dtype.kind == "U"
        assert loaded["caption_vectors"].dtype == np.float32
        assert np.isnan(loaded["caption_vectors"][1]).all() and not np.isnan(loaded["caption_vectors"][0]).any()
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_query_vectors_npz_without_queries_holds_empty_arrays(tmp_path: Path) -> None:
    path = io_csv.write_query_vectors_npz([], {"caption_vectors": np.zeros((0, 4), dtype=np.float32)}, TS, tmp_path)
    with np.load(path, allow_pickle=False) as loaded:
        assert loaded["query_ids"].shape == (0,) and loaded["caption_vectors"].shape == (0, 4)


@pytest.mark.parametrize(
    "array",
    [np.zeros((3, 2), dtype=np.float32), np.zeros((2, 2), dtype=np.float64), np.zeros(2, dtype=np.float32)],
    ids=["wrong rows", "not float32", "not 2D"],
)
def test_query_vectors_npz_refuses_a_malformed_array(tmp_path: Path, array: np.ndarray) -> None:
    with pytest.raises(ValueError, match="caption_vectors"):
        io_csv.write_query_vectors_npz(["a", "b"], {"caption_vectors": array}, TS, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_query_vectors_npz_refuses_the_reserved_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="query_ids"):
        io_csv.write_query_vectors_npz(["a"], {"query_ids": np.zeros((1, 2), dtype=np.float32)}, TS, tmp_path)


# --- prepared data (DESIGN.md §3.7) ------------------------------------------------------------


def _product(product_id: str) -> Product:
    return Product(
        product_id=product_id, group_id="single-" + product_id, small_galleries=("small-mvr",), item_name="Chair",
        product_type=None, doc_text="Chair.", doc_capped=False, lang_tags={"item_name": "en_US"}, image_ids=("a",),
    )  # fmt: skip


def test_products_jsonl_is_sorted_canonical_lines(tmp_path: Path) -> None:
    path = io_csv.write_products_jsonl([_product("B@x"), _product("A@x")], tmp_path)
    lines = _read(path).splitlines()
    assert [json.loads(line)["product_id"] for line in lines] == ["A@x", "B@x"]
    assert lines[0] == json.dumps(json.loads(lines[0]), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def test_a_products_jsonl_line_has_the_fields_of_product_with_plain_json_containers(tmp_path: Path) -> None:
    path = io_csv.write_products_jsonl([_product("A@x")], tmp_path)
    assert json.loads(_read(path)) == {
        "product_id": "A@x", "group_id": "single-A@x", "small_galleries": ["small-mvr"], "item_name": "Chair",
        "product_type": None, "doc_text": "Chair.", "doc_capped": False, "lang_tags": {"item_name": "en_US"},
        "image_ids": ["a"],
    }  # fmt: skip
    assert set(json.loads(_read(path))) == {f.name for f in dataclasses.fields(Product)}


def test_catalog_images_csv_is_sorted_by_product_image_resolution(tmp_path: Path) -> None:
    def row(product: str, image: str, resolution: str) -> dict[str, Any]:
        return {"image_id": image, "product_id": product, "resolution": resolution, "path": "p", "width": 1,
                "height": 2, "bytes": 3, "sha512": "ff"}  # fmt: skip

    rows = [row("B", "a", "small"), row("A", "b", "small"), row("A", "a", "small"), row("A", "a", "original")]
    path = io_csv.write_catalog_images_csv(rows, tmp_path)
    parsed = list(csv.DictReader(_read(path).splitlines()))
    assert [(r["product_id"], r["image_id"], r["resolution"]) for r in parsed] == [
        ("A", "a", "original"), ("A", "a", "small"), ("A", "b", "small"), ("B", "a", "small"),
    ]  # fmt: skip
    assert _read(path).splitlines()[0] == "image_id,product_id,resolution,path,width,height,bytes,sha512"


def test_exclusions_csv_is_sorted_by_entity_id_reason(tmp_path: Path) -> None:
    rows = [
        {"entity": "product", "id": "B", "reason": "x"}, {"entity": "image", "id": "z", "reason": "invalid"},
        {"entity": "product", "id": "A", "reason": "y"}, {"entity": "product", "id": "A", "reason": "x"},
    ]  # fmt: skip
    path = io_csv.write_exclusions_csv(rows, tmp_path)
    assert _read(path) == "entity,id,reason\nimage,z,invalid\nproduct,A,x\nproduct,A,y\nproduct,B,x\n"


def test_groups_csv_is_sorted_by_group_then_product(tmp_path: Path) -> None:
    rows = [
        {"group_id": "turntable-s1", "product_id": "B"}, {"group_id": "G2", "product_id": "Z"},
        {"group_id": "G2", "product_id": "A"}, {"group_id": "G1", "product_id": "M"},
    ]  # fmt: skip
    path = io_csv.write_groups_csv(rows, tmp_path)
    assert path.name == "groups.csv"
    assert _read(path) == "group_id,product_id\nG1,M\nG2,A\nG2,Z\nturntable-s1,B\n"


def _query_row(query_id: str, **override: object) -> dict[str, object]:
    row: dict[str, object] = {
        "query_id": query_id, "group_id": "G1", "product_id": "A@x", "role": "measured", "source_path": "renders/M/0/render_1.jpg",
        "view_id": 1, "env_map": 0, "frame_index": None, "yaw_deg": None, "query_path": f"queries/mvr/{query_id}.jpg",
        "width": 768, "height": 512, "bytes": 1234, "sha512": "ab",
    }  # fmt: skip
    return row | override


def test_queries_csv_columns_order_and_empty_cells(tmp_path: Path) -> None:
    path = io_csv.write_queries_csv([_query_row("mvr-G2"), _query_row("mvr-G1")], "mvr", tmp_path)
    assert path.name == "queries_mvr.csv"
    lines = _read(path).splitlines()
    assert lines[0] == (
        "query_id,group_id,product_id,role,source_path,view_id,env_map,frame_index,yaw_deg,query_path,width,height,bytes,sha512"
    )
    assert lines[1].startswith("mvr-G1,G1,A@x,measured,renders/M/0/render_1.jpg,1,0,,,queries/mvr/mvr-G1.jpg,768,512,1234,ab")
    assert lines[2].startswith("mvr-G2,")


def test_the_query_sets_have_one_home_in_the_config() -> None:
    from benchmark import config

    assert config.QUERY_SETS == ("mvr", "spin", "customer") and io_csv.QUERY_SETS is config.QUERY_SETS


def test_queries_csv_names_the_query_set_and_rejects_an_unknown_one(tmp_path: Path) -> None:
    assert io_csv.write_queries_csv([], "spin", tmp_path).name == "queries_spin.csv"
    with pytest.raises(ValueError, match="query set"):
        io_csv.write_queries_csv([], "other", tmp_path)
    with pytest.raises(ValueError, match="missing"):
        io_csv.write_queries_csv([{"query_id": "q"}], "mvr", tmp_path)


def test_prepare_meta_has_sorted_keys_and_a_final_newline(tmp_path: Path) -> None:
    path = io_csv.write_prepare_meta({"seed": 1, "a": {"z": 1, "b": 2}}, tmp_path)
    text = _read(path)
    assert text.endswith("}\n") and text.index('"a"') < text.index('"seed"') and text.index('"b"') < text.index('"z"')
    with pytest.raises(ValueError):
        io_csv.write_prepare_meta({"x": math.nan}, tmp_path)


def test_write_bytes_atomic_replaces_and_leaves_no_temporary(tmp_path: Path) -> None:
    destination = io_csv.write_bytes_atomic(tmp_path / "sub", "a.jpg", b"one")
    io_csv.write_bytes_atomic(tmp_path / "sub", "a.jpg", b"two")
    assert destination.read_bytes() == b"two"
    assert [path.name for path in destination.parent.iterdir()] == ["a.jpg"]
    assert destination.stat().st_mode & 0o777 == 0o666 & ~io_csv._read_umask()
