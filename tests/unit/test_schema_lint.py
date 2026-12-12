"""Schema lint: every artifact header the writers define matches DESIGN.md §5.2 and §10.4.

The headers are spelled out here, not imported from ``benchmark.io_csv``, so a rename or reorder
in a writer fails this test. Each file is written through its writer and its first line is read
back byte for byte.

Out of scope here: ``variability_{ts}.csv`` (written by ``run --variability``) and the
``analyze`` and ``run`` artifacts that are not CSV or JSON Lines tables.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmark import io_csv

TS = "20261214T102231Z"

RESULT_HEADER = "variant,query_id,product_id,score,position"
METRICS_HEADER = "variant,query_id,hit@1,hit@5,hit@100,mrr@100,first_relevant_rank,n_results"
COMPARISON_HEADER = (
    "system_a,system_b,metric,value_a,value_b,delta,delta_ci_lo,delta_ci_high,p_value,"
    "significant_raw,in_family,p_value_adjusted,significant,n_common"
)
LATENCY_COMPARISON_HEADER = (
    "system_a,system_b,metric,median_a,median_b,delta,delta_ci_lo,delta_ci_high,"
    "share_first_faster,p_value,significant_raw,in_family,p_value_adjusted,significant,n_common"
)
PER_QUERY_SHARED = (
    "query_id,group_id,product_id,view_id,frame_index,query_bytes,query_width,query_height,"
    "pipeline_order,search_order,rerank_order,session"
)
PER_QUERY_CAPTION = (
    "a_caption,a_caption_truncated,a_ms_caption,a_ms_embed,a_ms_search,a_ms_total,"
    "a_vlm_input_tokens,a_vlm_output_tokens,a_vlm_image_tokens,a_embed_tokens,"
    "r_ms_rerank,r_ms_total,r_billed,r_billed_live,"
    "a_vlm_attempts,a_embed_attempts,r_attempts,a_error,r_error,"
    "a_ms_total_incl_retries,r_ms_total_incl_retries,a_refused"
)
PER_QUERY_IMAGE = (
    "q_ms_embed,q_embed_tokens,q_attempts,q_error,q_ms_embed_incl_retries,"
    "b_ms_search,b_ms_total,b_ms_total_incl_retries,b_k_final,b_n_images_kept,"
    "c_ms_search,c_ms_total,c_ms_total_incl_retries"
)
V_A_LARGE = (
    "v_a_large_caption,v_a_large_caption_truncated,v_a_large_ms_caption,v_a_large_ms_embed,"
    "v_a_large_ms_search,v_a_large_ms_total,v_a_large_vlm_input_tokens,"
    "v_a_large_vlm_output_tokens,v_a_large_vlm_image_tokens,v_a_large_embed_tokens,"
    "v_a_large_vlm_attempts,v_a_large_embed_attempts,v_a_large_error,"
    "v_a_large_ms_total_incl_retries,v_a_large_refused"
)
V_A_R_FAST = (
    "v_a_r_fast_ms_rerank,v_a_r_fast_ms_total,v_a_r_fast_billed,v_a_r_fast_billed_live,"
    "v_a_r_fast_attempts,v_a_r_fast_error,v_a_r_fast_ms_total_incl_retries"
)


def _v_b(model: str) -> str:
    suffixes = ["ms_preprocess", "ms_embed", "ms_search", "ms_total"]
    suffixes += ["gpu_seconds", "k_final", "n_images_kept", "error"]
    return ",".join(f"v_b_{model}_{s}" for s in suffixes)


PER_QUERY_BASE = f"{PER_QUERY_SHARED},{PER_QUERY_CAPTION},{PER_QUERY_IMAGE}"
PER_QUERY_ALL = f"{PER_QUERY_BASE},{V_A_LARGE},{V_A_R_FAST},{_v_b('dinov2')},{_v_b('siglip2')}"
ALL_VARIANTS = ("a-large", "a+r-fast", "b-dinov2", "b-siglip2")

CALLS_KEYS = [
    "query_id", "session", "phase", "pipeline", "system", "call", "model_id",
    "model_id_returned", "attempts", "connection_reused", "stale_reconnects", "n_items_total",
    "n_items_cached", "n_items_sent", "failed_attempts", "error_code", "refused",
    "refusal_reason", "caption_truncated", "ms", "ms_incl_retries", "usage", "cache_keys",
    "cache_namespace", "cache_status", "local_cache_hit",
]  # fmt: skip


def _first_line(path: Path) -> str:
    return path.read_text(encoding="utf-8").splitlines()[0]


def _blank_rows(header: str) -> list[dict[str, object]]:
    return [dict.fromkeys(header.split(","))]


def test_result_header(tmp_path: Path) -> None:
    path = io_csv.write_results_csv({}, TS, tmp_path)
    assert _first_line(path) == RESULT_HEADER


def test_metrics_header(tmp_path: Path) -> None:
    path = io_csv.write_metrics_csv(_blank_rows(METRICS_HEADER), TS, tmp_path)
    assert _first_line(path) == METRICS_HEADER


def test_comparison_header(tmp_path: Path) -> None:
    path = io_csv.write_comparison_csv(_blank_rows(COMPARISON_HEADER), TS, tmp_path)
    assert _first_line(path) == COMPARISON_HEADER


def test_latency_comparison_header(tmp_path: Path) -> None:
    path = io_csv.write_latency_comparison_csv(
        _blank_rows(LATENCY_COMPARISON_HEADER), TS, tmp_path
    )
    assert _first_line(path) == LATENCY_COMPARISON_HEADER


def test_per_query_header_without_variants(tmp_path: Path) -> None:
    path = io_csv.write_per_query_csv(_blank_rows(PER_QUERY_BASE), TS, tmp_path, variants=())
    assert _first_line(path) == PER_QUERY_BASE


def test_per_query_header_with_all_variants_in_fixed_order(tmp_path: Path) -> None:
    flag_order = ("b-siglip2", "a+r-fast", "b-dinov2", "a-large")
    path = io_csv.write_per_query_csv(
        _blank_rows(PER_QUERY_ALL), TS, tmp_path, variants=flag_order
    )
    assert _first_line(path) == PER_QUERY_ALL


@pytest.mark.parametrize("variant", ALL_VARIANTS)
def test_per_query_header_with_one_variant(tmp_path: Path, variant: str) -> None:
    columns = {
        "a-large": V_A_LARGE,
        "a+r-fast": V_A_R_FAST,
        "b-dinov2": _v_b("dinov2"),
        "b-siglip2": _v_b("siglip2"),
    }[variant]
    header = f"{PER_QUERY_BASE},{columns}"
    path = io_csv.write_per_query_csv(_blank_rows(header), TS, tmp_path, variants=(variant,))
    assert _first_line(path) == header


def test_per_query_columns_are_unique() -> None:
    columns = PER_QUERY_ALL.split(",")
    assert len(columns) == len(set(columns))


def test_calls_keys(tmp_path: Path) -> None:
    call = dict.fromkeys(CALLS_KEYS)
    call.update(phase="measured", call="vlm")
    path = io_csv.write_calls_jsonl([call], TS, tmp_path)
    line = path.read_text(encoding="utf-8").splitlines()[0]
    assert sorted(json.loads(line)) == sorted(CALLS_KEYS)


def test_run_config_is_json_with_sorted_keys(tmp_path: Path) -> None:
    from benchmark.config import load_config

    repo_root = Path(__file__).resolve().parents[2]
    path = io_csv.write_run_config(load_config(repo_root / "config.yaml"), TS, tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert list(payload) == sorted(payload)
