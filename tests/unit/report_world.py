"""A fixture ``summary.json`` and tiny images for the report tests (DESIGN.md §10.4); no run file, no network."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from PIL import Image

RUN_ID = "20261214T100000Z"
EXPLORATORY_P = 0.4321  # a distinctive raw p-value that must never reach the report
EXPLORATORY_P_TEXT = "0.4321"
TOP3_NAME = "Blue chair | oak *frame*"


def _mean(value: float, half: float = 0.03) -> dict[str, float]:
    return {"mean": value, "ci_lo": value - half, "ci_high": value + half}


def _interval(value: float, half: float = 100.0) -> dict[str, Any]:
    return {"value": value, "ci_lo": value - half, "ci_high": value + half}


def _system(hit1: float, *, has_rerank: bool = False, total_ms: float = 2000.0, cost: float | None = 3.0) -> dict[str, Any]:
    stages = {"caption": {"median": _interval(1500), "p95": {**_interval(2500), "approximate": True}}}
    stages["embed"] = {"median": _interval(200), "p95": {**_interval(300), "approximate": True}}
    stages["search"] = {"median": _interval(5), "p95": {**_interval(9), "approximate": True}}
    if has_rerank:
        stages["rerank"] = {"median": _interval(300), "p95": {**_interval(500), "approximate": True}}
    return {
        "hit@1": _mean(hit1),
        "hit@5": _mean(min(hit1 + 0.2, 1.0)),
        "hit@10": _mean(min(hit1 + 0.25, 1.0)),
        "mrr@100": _mean(hit1 + 0.1),
        "hit@100": _mean(0.9),
        "latency_ms": {
            "n_latency_eligible": 3,
            "median": _interval(total_ms),
            "p95": {**_interval(total_ms * 2), "approximate": True},
            "ecdf_ms": [total_ms - 100, total_ms, total_ms + 100],
            "stages": stages,
        },
        "connection_reuse": {"share_fresh": 0.1, "stale_reconnects": 0},
        "cost_per_1000_usd": {
            "total": cost,
            "ci_lo": None if cost is None else cost - 0.1,
            "ci_high": None if cost is None else cost + 0.1,
            "breakdown": None if cost is None else {"embed": cost / 3, "vlm_input": cost * 2 / 3},
            "n_completed": 3,
            "gpu_range": None,
        },
        "token_means": {"a_vlm_input_tokens": 1234.5, "a_vlm_output_tokens": 55.5, "a_embed_tokens": 11.0, **({"r_billed": 77.0} if has_rerank else {})},
        "failures": 0,
        "refusals": 1,
        "retries": 0,
        "latency_exclusions": {"retry": 0, "failure": 0, "refusal": 1, "cache_hit": 0},
        "refused_query_ids": [],
        "failed_query_ids": [],
    }


def _accuracy_row(a: str, b: str, metric: str, delta: float, *, family: str | None, significant: bool | None, p: float) -> dict[str, Any]:
    return {
        "system_a": a, "system_b": b, "metric": metric, "value_a": 0.5 + delta, "value_b": 0.5, "delta": delta,
        "delta_ci_lo": delta - 0.05, "delta_ci_high": delta + 0.05, "p_value": p, "significant_raw": p < 0.05,
        "in_family": family is not None, "p_value_adjusted": None if family is None else p * 2, "significant": significant,
        "n_common": 100, "statistic": delta, "n_10": 12, "n_01": 4,
    }


def _latency_row(a: str, b: str, metric: str, delta: float, *, family: str | None, significant: bool | None, p: float) -> dict[str, Any]:
    return {
        "system_a": a, "system_b": b, "metric": metric, "median_a": 1900.0, "median_b": 2000.0, "delta": delta,
        "delta_ci_lo": delta - 50, "delta_ci_high": delta + 50, "share_first_faster": 0.62, "p_value": p,
        "significant_raw": p < 0.05, "in_family": family is not None, "p_value_adjusted": None if family is None else p * 2,
        "significant": significant, "n_common": 98, "statistic": 1234.0,
    }


def _slot(name: str, image: str, relevant: bool) -> dict[str, Any]:
    return {"product_id": f"P-{name}", "item_name": name, "score": 0.5, "is_relevant": relevant, "image_path": image}


ALPHA, COMBINED, MDE_WARN_PP, TOP_TYPES = 0.03, 0.06, 9, 7
CI_LEVEL, POWER_TARGET = 0.90, 0.85  # not the 0.95 and 0.80 of config.yaml: the report must read them
QUOTAS = {"b_over_a": 2, "a_over_b": 1, "c_over_a": 5, "a_over_c": 4}
FAMILIES = {
    "primary": {"correction": "holm", "metrics": ["hit@1"], "contrasts": [["B", "A"], ["C", "A"]]},
    "secondary": {"correction": "holm", "metrics": ["hit@5", "mrr@100", "total_ms"], "contrasts": [["B", "A"], ["C", "A"]]},
}


def make_summary(
    images: dict[str, str],
    *,
    confirmatory: bool = True,
    smoke: bool = False,
    replay_of: str | None = None,
    families_at_run: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A summary.json as ``analyze`` writes it; ``images`` names ``query``, ``catalog_a``, ``catalog_b`` and ``correct`` files."""
    systems = {
        "A": _system(0.4),
        "A+R": _system(0.5, has_rerank=True, total_ms=2400.0, cost=3.5),
        "B": _system(0.45, total_ms=900.0, cost=1.0),
        "C": _system(0.3, total_ms=800.0, cost=0.9),
        "a-large": _system(0.42, cost=9.0),
        "a+r-fast": _system(0.48, has_rerank=True, total_ms=2200.0, cost=3.2),  # sorts before a-large in a sorted JSON
    }
    primary_family = "primary" if confirmatory else None
    secondary_family = "secondary" if confirmatory else None
    primary = [
        _accuracy_row("B", "A", "hit@1", 0.05, family=primary_family, significant=True if confirmatory else None, p=0.0123),
        _accuracy_row("C", "A", "hit@1", -0.10, family=primary_family, significant=False if confirmatory else None, p=0.2468),
    ]
    secondary = [
        _accuracy_row("B", "A", "hit@5", 0.03, family=secondary_family, significant=False if confirmatory else None, p=0.1357),
        _accuracy_row("B", "A", "mrr@100", 0.02, family=secondary_family, significant=False if confirmatory else None, p=0.1111),
        _latency_row("B", "A", "total_ms", -1100.0, family=secondary_family, significant=True if confirmatory else None, p=0.0099),
        _accuracy_row("C", "A", "hit@5", -0.05, family=secondary_family, significant=False if confirmatory else None, p=0.3333),
        _accuracy_row("C", "A", "mrr@100", -0.06, family=secondary_family, significant=False if confirmatory else None, p=0.2222),
        _latency_row("C", "A", "total_ms", -1200.0, family=secondary_family, significant=True if confirmatory else None, p=0.0088),
    ]
    exploratory = [
        _accuracy_row("B", "A", "hit@10", 0.021, family=None, significant=None, p=EXPLORATORY_P),
        _accuracy_row("C", "A", "hit@10", -0.043, family=None, significant=None, p=EXPLORATORY_P),
        _accuracy_row("A+R", "A", "hit@1", 0.10, family=None, significant=None, p=EXPLORATORY_P),
        _accuracy_row("C", "B", "hit@1", -0.15, family=None, significant=None, p=EXPLORATORY_P),
        _latency_row("A+R", "A", "total_ms", 400.0, family=None, significant=None, p=EXPLORATORY_P),
        _latency_row("C", "B", "search_ms", 1.0, family=None, significant=None, p=EXPLORATORY_P),
    ]
    if not confirmatory:  # no families: every row is exploratory (DESIGN.md §6.5)
        exploratory = [
            *(dict(r, in_family=False, p_value_adjusted=None, significant=None) for r in [*primary, *secondary]),
            *exploratory,
        ]
        primary, secondary = [], []
    example = {
        "query_id": "q1", "bucket": "b_over_a", "query_image_path": images["query"], "a_caption": "a blue chair", "a_refused": False,
        "top3": {
            "A": [_slot("Red table", images["catalog_a"], False)],
            "B": [_slot(TOP3_NAME, images["catalog_b"], True), _slot("Stool", images["catalog_a"], False)],
            "C": [],
        },
        "correct_product_id": "P-correct", "correct_item_name": "Blue chair", "correct_image_path": images["correct"], "group_size": 3,
    }
    refused = {
        "query_id": "q2", "bucket": "a_over_b", "query_image_path": images["query"], "a_caption": "", "a_refused": True,
        "top3": {"A": [], "B": [_slot("Stool", images["catalog_a"], False)], "C": [_slot("Stool", images["catalog_a"], False)]},
        "correct_product_id": "P-correct", "correct_item_name": "Blue chair", "correct_image_path": images["correct"], "group_size": 1,
    }
    return {
        "run_id": RUN_ID, "replay_of": replay_of, "query_set": "mvr", "gallery": "full" if confirmatory else "small-mvr", "n_queries": 100,
        "systems": systems,
        "actual_spend_usd": {"total": 12.5, "by_phase": {"warmup": 0.5, "measured": 12.0}, "gpu_seconds_total": 0.0},
        "manifest": {"run_mode": "measured", "variants": ["a-large"], "seed": 1, "models": {"embed": {"model_id": "embed-v5.0-pro"}}, "host": None,
                     "prices": {"currency": "USD", "looked_up": {}}},
        "contrasts": {"primary": primary, "secondary": secondary, "exploratory": exploratory},
        "cost_contrasts": [{"system_a": "B", "system_b": "A", "metric": "cost_per_1000_usd", "value_a": 1.0, "value_b": 3.0, "delta": -2.0,
                            "delta_ci_lo": -2.1, "delta_ci_high": -1.9, "n_common": 100}],
        "indexing_cost": {"text": {"paid": {"tokens": 1000, "gpu_seconds": None, "n_calls": 5, "cost_usd": 0.12},
                                   "from_scratch": {"tokens": 1000.0, "gpu_seconds": None, "n_items_by_batch_share": 10, "cost_usd": 0.12},
                                   "wall_s_total": 12.0, "has_cache_hits": False, "n_rows": 10, "n_duplicate_rows": 0}},
        "example_bucket_sizes": {"b_over_a": 7, "a_over_b": 2, "c_over_a": 0, "a_over_c": 0},
        "examples": [example, refused],
        "power": {"n_groups": 100, "alpha": 0.025,
                  "mde_by_discordance": [{"d": 0.1, "mde": 0.08, "reachable": True}, {"d": 0.2, "mde": 0.1, "reachable": True},
                                         {"d": 0.3, "mde": None, "reachable": False}],
                  "observed_discordance": [{"system_a": "B", "system_b": "A", "d": 0.16, "n_10": 12, "n_01": 4}]},
        "by_product_type": [{"product_type": "CHAIR", "n": 40, "hit@1": {"A": _mean(0.4), "B": _mean(0.5), "C": _mean(0.3)}}],
        "sensitivity": {
            "accuracy_excluding_failures": {"n_queries": 98, "contrasts": [
                dict(_accuracy_row("B", "A", "hit@1", 0.06, family=None, significant=None, p=EXPLORATORY_P)),
            ]},
            "latency_including_retries": {"systems": {"A": {"n": 99, "median": _interval(2100), "p95": {**_interval(4000), "approximate": True}}},
                                          "contrasts": [_latency_row("B", "A", "total_ms_incl_retries", -1000.0, family=None, significant=None, p=EXPLORATORY_P)]},
        },
        "variability": None,
        "settings": {
            "alpha": ALPHA, "combined_alpha_bound": COMBINED, "ci_level": CI_LEVEL, "power_target": POWER_TARGET, "families": copy.deepcopy(FAMILIES),
            "exploratory_contrasts": [["C", "B"], ["A+R", "A"]], "mde_warn_pp": MDE_WARN_PP,
            "report": {"examples": dict(QUOTAS), "top_product_types": TOP_TYPES},
            "families_at_run": families_at_run,
        },
        "flags": {
            "allow_high_failure_rate": False, "is_replay": replay_of is not None, "is_smoke": smoke, "confirmatory": confirmatory,
            "preregistration_changed": families_at_run is not None,
        },
    }


def write_images(root: Path) -> dict[str, str]:
    """Four tiny distinct JPEGs under ``root/data/prepared``; returns the paths as ``summary.json`` holds them (relative)."""
    paths = {"query": "data/prepared/queries/q1.jpg", "catalog_a": "data/prepared/catalog_small/a.jpg",
             "catalog_b": "data/prepared/catalog_small/b.jpg", "correct": "data/prepared/catalog_small/c.jpg"}
    for shade, relative in enumerate(paths.values()):
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), (40 * shade, 20, 200)).save(target, "JPEG")
    return paths


def write_summary(root: Path, summary: dict[str, Any]) -> Path:
    """``root/runs/<run_id>/summary.json``; returns the file."""
    run_dir = root / "runs" / summary["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return path


def clone(summary: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(summary)
