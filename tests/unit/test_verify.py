"""The checks of DESIGN.md §2 items 7 and 8 with stubbed servers, no network (DESIGN.md §9.4)."""

from __future__ import annotations

import base64
import dataclasses
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from benchmark import verify
from benchmark.common.models import Product
from benchmark.config import (
    Config,
    ConfigError,
    GpuPrice,
    ModelPrice,
    Prices,
    TrafficScenarios,
    load_config,
)
from benchmark.datasets.prepared import (
    QueryRow,
    load_query_image,
    read_products,
    read_queries,
)
from benchmark.providers.inference import CohereEmbedder, CohereReranker
from tests.unit.test_cohere_connectors import TIMEOUT_S
from tests.unit.verify_world import (
    DATA_URL_PREFIX,
    IMAGE_PREFIX,
    build_prepared,
    fake_embed_server,
    fake_rerank_server,
    make_fake_http,
    product_id,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKED_AT = datetime(2026, 12, 14, 10, 22, 31, tzinfo=UTC)
ABS_TOL = 1e-6
SEED = 20261212


@pytest.fixture(autouse=True)
def _api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COHERE_API_KEY", "test-key-not-real")


@pytest.fixture
def config() -> Config:
    return load_config(REPO_ROOT / "config.yaml")


@pytest.fixture
def world(tmp_path: Path) -> Path:
    return build_prepared(tmp_path, n_products=130, n_measured=25)


def selection_inputs(prepared: Path) -> tuple[list[Product], list[QueryRow]]:
    return read_products(prepared), read_queries(prepared, "mvr", "measured")


def cross_picks(prepared: Path, seed: int = SEED) -> list[verify.CrossModalPick]:
    products, queries = selection_inputs(prepared)
    return verify.select_cross_modal(seed, products, queries, lambda row: load_query_image(prepared, row))


def embedder_for(config: Config, responder: Any) -> tuple[CohereEmbedder, Any]:
    http = make_fake_http(responder)
    return CohereEmbedder(config.models.embed, http, timeout_s=TIMEOUT_S), http


def reranker_for(config: Config, responder: Any, model_id: str | None = None) -> tuple[CohereReranker, Any]:
    http = make_fake_http(responder)
    rerank = config.models.rerank if model_id is None else dataclasses.replace(config.models.rerank, model_id=model_id)
    return CohereReranker(rerank, http, timeout_s=TIMEOUT_S), http


# --- cross-modal selection -----------------------------------------------------------------------


def test_cross_modal_picks_five_measured_queries_and_twenty_others_outside_their_group(world: Path) -> None:
    picks = cross_picks(world)
    measured = {row.query_id: row for row in read_queries(world, "mvr", "measured")}
    products = {p.product_id: p for p in read_products(world)}
    assert len(picks) == verify.CROSS_MODAL_QUERIES == 5
    assert len({pick.query.query_id for pick in picks}) == 5
    for pick in picks:
        row = measured[pick.query.query_id]
        assert pick.own.product_id == row.product_id and pick.group_id == row.group_id
        assert len(pick.others) == verify.CROSS_MODAL_OTHERS == 20
        assert len({other.product_id for other in pick.others}) == 20
        assert all(products[other.product_id].group_id != row.group_id for other in pick.others)
        assert pick.own.product_id not in {other.product_id for other in pick.others}


def test_cross_modal_picks_are_deterministic_and_seeded(world: Path) -> None:
    assert cross_picks(world) == cross_picks(world)
    assert cross_picks(world, SEED + 1) != cross_picks(world)


def test_cross_modal_picks_do_not_depend_on_the_input_order(world: Path) -> None:
    products, queries = selection_inputs(world)
    load = lambda row: load_query_image(world, row)
    shuffled = verify.select_cross_modal(SEED, products[::-1], queries[::-1], load)
    assert shuffled == cross_picks(world)


def test_cross_modal_loads_only_the_picked_images(world: Path) -> None:
    products, queries = selection_inputs(world)
    loaded: list[str] = []

    def load(row: QueryRow) -> Any:
        loaded.append(row.query_id)
        return load_query_image(world, row)

    verify.select_cross_modal(SEED, products, queries, load)
    assert len(loaded) == 5


def test_cross_modal_other_documents_differ_between_queries(world: Path) -> None:
    picks = cross_picks(world)
    assert len({tuple(o.product_id for o in pick.others) for pick in picks}) == 5


def test_cross_modal_needs_five_measured_queries(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path, n_products=130, n_measured=4)
    products, queries = selection_inputs(prepared)
    with pytest.raises(ConfigError, match="needs 5 measured"):
        verify.select_cross_modal(SEED, products, queries, lambda row: load_query_image(prepared, row))


def test_cross_modal_needs_the_query_product_in_the_gallery(world: Path) -> None:
    products, queries = selection_inputs(world)
    without_queried = [p for p in products if p.product_id not in {q.product_id for q in queries}]
    with pytest.raises(ConfigError, match="products.jsonl"):
        verify.select_cross_modal(SEED, without_queried, queries, lambda row: load_query_image(world, row))


def test_cross_modal_needs_twenty_products_outside_the_group(tmp_path: Path) -> None:
    prepared = build_prepared(tmp_path, n_products=30, n_measured=10)  # 15 groups of two: 28 outside any group
    products, queries = selection_inputs(prepared)
    groups = {"G000", "G001", "G002", "G003", "G004", "G005", "G006"}
    few = [p for p in products if p.group_id in groups]
    in_few = [q for q in queries if q.group_id in groups]
    with pytest.raises(ConfigError, match=r"only 12 products lie outside group .*needs 20"):
        verify.select_cross_modal(SEED, few, in_few, lambda row: load_query_image(prepared, row))


# --- rerank selection ------------------------------------------------------------------------------


def rerank_picks(prepared: Path, seed: int = SEED) -> list[verify.RerankPick]:
    products, queries = selection_inputs(prepared)
    return verify.select_rerank(seed, products, queries)


def test_rerank_picks_twenty_queries_with_a_hundred_documents_each(world: Path) -> None:
    picks = rerank_picks(world)
    products = {p.product_id: p for p in read_products(world)}
    measured = {row.product_id for row in read_queries(world, "mvr", "measured")}
    assert len(picks) == verify.RERANK_QUERIES == 20
    assert len({pick.product_id for pick in picks}) == 20
    for pick in picks:
        assert pick.product_id in measured
        assert pick.query == products[pick.product_id].item_name
        assert len(pick.documents) == verify.RERANK_DOCUMENTS == 100
        assert len(set(pick.documents)) == 100  # the fixture's document texts are all different
        assert pick.documents.count(products[pick.product_id].doc_text) == 1
        assert set(pick.documents) <= {p.doc_text for p in products.values()}


def test_rerank_permutation_and_subset(world: Path) -> None:
    for pick in rerank_picks(world):
        assert sorted(pick.permutation) == list(range(100))
        assert pick.permutation != tuple(range(100))
        assert len(pick.subset) == verify.RERANK_SUBSET == 10
        assert list(pick.subset) == sorted(set(pick.subset)) and 0 <= pick.subset[0] and pick.subset[-1] < 100


def test_rerank_picks_are_deterministic_seeded_and_order_independent(world: Path) -> None:
    assert rerank_picks(world) == rerank_picks(world)
    assert rerank_picks(world, SEED + 1) != rerank_picks(world)
    products, queries = selection_inputs(world)
    assert verify.select_rerank(SEED, products[::-1], queries[::-1]) == rerank_picks(world)


def test_rerank_picks_differ_between_queries(world: Path) -> None:
    picks = rerank_picks(world)
    assert len({pick.documents for pick in picks}) == 20
    assert len({pick.permutation for pick in picks}) == 20


def test_rerank_needs_twenty_queries_and_a_hundred_products(tmp_path: Path) -> None:
    few_queries = build_prepared(tmp_path / "a", n_products=130, n_measured=19)
    products, queries = selection_inputs(few_queries)
    with pytest.raises(ConfigError, match="needs 20 measured"):
        verify.select_rerank(SEED, products, queries)
    few_products = build_prepared(tmp_path / "b", n_products=99, n_measured=25)
    products, queries = selection_inputs(few_products)
    with pytest.raises(ConfigError, match="needs 100 documents"):
        verify.select_rerank(SEED, products, queries)


# --- the rerank guard ------------------------------------------------------------------------------


def guard_config(config: Config, **rerank: Any) -> Config:
    return dataclasses.replace(config, models=dataclasses.replace(config.models, rerank=dataclasses.replace(config.models.rerank, **rerank)))


def meta_for(config: Config, max_bytes: int = 400, **settings: int) -> dict[str, Any]:
    caps = {"doc_char_cap": config.dataset.doc_char_cap, "doc_byte_cap": config.dataset.doc_byte_cap, **settings}
    return {"settings": caps, "max_doc_text_bytes": max_bytes}


def test_guard_passes_when_the_longest_document_and_query_budget_fit(config: Config) -> None:
    limit = config.models.rerank.max_tokens_per_doc
    verify.check_rerank_guard(meta_for(config, limit), config)  # budget 0: exactly the limit fits
    verify.check_rerank_guard(meta_for(config, limit - 100), guard_config(config, query_budget_tokens=100))


def test_guard_refuses_documents_plus_query_budget_over_the_limit(config: Config) -> None:
    limit = config.models.rerank.max_tokens_per_doc
    with pytest.raises(ConfigError, match="max_tokens_per_doc"):
        verify.check_rerank_guard(meta_for(config, limit + 1), config)
    with pytest.raises(ConfigError, match="query_budget_tokens"):
        verify.check_rerank_guard(meta_for(config, limit - 99), guard_config(config, query_budget_tokens=100))


@pytest.mark.parametrize("setting", ["doc_char_cap", "doc_byte_cap"])
def test_guard_refuses_caps_that_differ_from_the_config(config: Config, setting: str) -> None:
    other = {setting: getattr(config.dataset, setting) + 1}
    with pytest.raises(ConfigError, match=setting):
        verify.check_rerank_guard(meta_for(config, **other), config)


@pytest.mark.parametrize("meta", [{}, {"max_doc_text_bytes": 1}, {"settings": {}, "max_doc_text_bytes": 1}])
def test_guard_refuses_a_meta_without_the_recorded_values(config: Config, meta: dict[str, Any]) -> None:
    with pytest.raises(ConfigError, match="prepare_meta.json"):
        verify.check_rerank_guard(meta, config)


# --- run_cross_modal -------------------------------------------------------------------------------


def test_cross_modal_passes_when_images_and_texts_are_aligned(world: Path, config: Config) -> None:
    embedder, _ = embedder_for(config, fake_embed_server(aligned=True))
    report, usage = verify.run_cross_modal(embedder, config.models.embed, SEED, cross_picks(world), CHECKED_AT)
    assert report["passed"] is True and report["n_passed"] == 5 and report["required"] == 4
    assert report["checked_at"] == "2026-12-14T10:22:31Z" and report["seed"] == SEED
    assert report["model_id"] == "embed-v5.0-pro"
    assert report["query_input_type"] == "search_query" and report["document_input_type"] == "search_document"
    assert len(report["cases"]) == 5
    for case in report["cases"]:
        assert set(case) == {"query_id", "product_id", "own_similarity", "max_other_similarity", "n_others", "passed"}
        assert case["n_others"] == 20 and case["passed"] is True
        assert math.isclose(case["own_similarity"], 1.0, abs_tol=ABS_TOL)
        assert case["own_similarity"] > case["max_other_similarity"]
    assert usage == verify.EmbedUsage(text_tokens=5 * 21 * 10, image_tokens=5 * 100)
    json.dumps(report, allow_nan=False)  # plain JSON data


def test_cross_modal_sends_no_dimension_and_embeds_one_image_per_call(world: Path, config: Config) -> None:
    assert config.models.embed.output_dimension is None and config.models.embed.batch_size_image is None
    embedder, http = embedder_for(config, fake_embed_server())
    report, _ = verify.run_cross_modal(embedder, config.models.embed, SEED, cross_picks(world), CHECKED_AT)
    image_calls = [s for s in http.sent if "images" in s.payload]
    text_calls = [s for s in http.sent if "texts" in s.payload]
    assert len(image_calls) == 5 and all(len(s.payload["images"]) == 1 for s in image_calls)
    assert all(s.payload["images"][0].startswith(DATA_URL_PREFIX) for s in image_calls)
    assert len(text_calls) == 5 and all(len(s.payload["texts"]) == 21 for s in text_calls)
    assert all(s.payload["input_type"] == "search_query" for s in image_calls)
    assert all(s.payload["input_type"] == "search_document" for s in text_calls)
    assert all("output_dimension" not in s.payload for s in http.sent)
    assert report["output_dimension_sent"] is None and report["vector_length"] == 8


def test_cross_modal_text_calls_follow_the_batch_limit_and_count_every_request(world: Path, config: Config) -> None:
    small = dataclasses.replace(config.models.embed, batch_size_text=8, output_dimension=8, batch_size_image=2)
    http = make_fake_http(fake_embed_server())
    embedder = CohereEmbedder(small, http, timeout_s=TIMEOUT_S)
    report, usage = verify.run_cross_modal(embedder, small, SEED, cross_picks(world), CHECKED_AT)
    assert all(len(s.payload["texts"]) <= 8 for s in http.sent if "texts" in s.payload)
    assert all(len(s.payload["images"]) == 1 for s in http.sent if "images" in s.payload)
    assert usage.text_tokens == 5 * 21 * 10 and usage.image_tokens == 500
    assert report["output_dimension_sent"] == 8


def test_cross_modal_fails_when_images_and_texts_are_not_aligned(world: Path, config: Config) -> None:
    embedder, _ = embedder_for(config, fake_embed_server(aligned=False))
    report, _ = verify.run_cross_modal(embedder, config.models.embed, SEED, cross_picks(world), CHECKED_AT)
    assert report["passed"] is False and report["n_passed"] < 4
    assert all(case["passed"] == (case["own_similarity"] > case["max_other_similarity"]) for case in report["cases"])


def test_cross_modal_passes_at_four_of_five_and_fails_at_three(world: Path, config: Config) -> None:
    picks = cross_picks(world)

    def server_misaligning(count: int) -> Any:
        wrong = {pick.own.product_id for pick in picks[:count]}
        aligned = fake_embed_server(aligned=True)
        unaligned = fake_embed_server(aligned=False)

        def responder(payload: Any) -> Any:
            if "images" in payload:
                pid = base64.b64decode(payload["images"][0].removeprefix(DATA_URL_PREFIX)).removeprefix(IMAGE_PREFIX).decode()
                return unaligned(payload) if pid in wrong else aligned(payload)
            return aligned(payload)

        return responder

    one_wrong, _ = verify.run_cross_modal(embedder_for(config, server_misaligning(1))[0], config.models.embed, SEED, picks, CHECKED_AT)
    assert one_wrong["n_passed"] == 4 and one_wrong["passed"] is True
    two_wrong, _ = verify.run_cross_modal(embedder_for(config, server_misaligning(2))[0], config.models.embed, SEED, picks, CHECKED_AT)
    assert two_wrong["n_passed"] == 3 and two_wrong["passed"] is False


def test_cross_modal_an_equal_similarity_is_not_a_pass(world: Path, config: Config) -> None:
    def constant(payload: Any) -> Any:
        count = len(payload.get("texts") or payload["images"])
        return {"embeddings": {"float": [[1.0, 2.0, 3.0]] * count}, "meta": {"billed_units": {"input_tokens": 1, "image_tokens": 1}}}

    embedder, _ = embedder_for(config, constant)
    report, _ = verify.run_cross_modal(embedder, config.models.embed, SEED, cross_picks(world), CHECKED_AT)
    assert report["n_passed"] == 0 and report["passed"] is False
    assert report["vector_length"] == 3


def test_cross_modal_refuses_image_and_text_vectors_of_different_lengths(world: Path, config: Config) -> None:
    def responder(payload: Any) -> Any:
        count = len(payload.get("texts") or payload["images"])
        length = 3 if "images" in payload else 4
        return {"embeddings": {"float": [[1.0] * length] * count}, "meta": {"billed_units": {"input_tokens": 1, "image_tokens": 1}}}

    embedder, _ = embedder_for(config, responder)
    with pytest.raises(verify.VerifyError, match="3 .* 4"):
        verify.run_cross_modal(embedder, config.models.embed, SEED, cross_picks(world), CHECKED_AT)


# --- run_rerank_pointwise ---------------------------------------------------------------------------


def run_rerank(config: Config, responder: Any, models: tuple[str, ...] = ("rerank-v5.0-pro",), world: Path | None = None) -> Any:
    assert world is not None
    rerankers = {}
    https = {}
    for model_id in models:
        rerankers[model_id], https[model_id] = reranker_for(config, responder, model_id)
    report, usage = verify.run_rerank_pointwise(rerankers, config.models.rerank, SEED, rerank_picks(world), CHECKED_AT)
    return report, usage, https


def test_pointwise_model_passes_and_reports_the_three_maxima(world: Path, config: Config) -> None:
    report, usage, _ = run_rerank(config, fake_rerank_server(), world=world)
    assert report["checked_at"] == "2026-12-14T10:22:31Z" and report["seed"] == SEED
    (entry,) = report["models"]
    assert entry["model_id"] == "rerank-v5.0-pro" and entry["n_queries"] == 20 and entry["n_docs"] == 100
    for name in ("noise_floor_max_diff", "permutation_max_diff", "subset_max_diff"):
        assert math.isclose(entry[name], 0.0, abs_tol=ABS_TOL)
    assert math.isclose(entry["tolerance"], config.models.rerank.pointwise_tolerance, abs_tol=ABS_TOL)
    assert entry["pointwise_passed"] is True
    assert entry["billed_units"] == {"search_units": 1, "input_tokens": 50 * 10}  # the last request: the subset
    json.dumps(report, allow_nan=False)
    assert usage["rerank-v5.0-pro"].n_calls == 80
    assert usage["rerank-v5.0-pro"].billed == {"search_units": 80, "input_tokens": 20 * 50 * (100 + 100 + 100 + 10)}


def test_pointwise_sends_four_requests_per_query_with_the_documented_shapes(world: Path, config: Config) -> None:
    _, _, https = run_rerank(config, fake_rerank_server(), world=world)
    sent = https["rerank-v5.0-pro"].sent
    picks = rerank_picks(world)
    assert len(sent) == 80 and all(s.url == "https://api.cohere.com/v2/rerank" for s in sent)
    for pick, group in zip(picks, (sent[i : i + 4] for i in range(0, 80, 4)), strict=True):
        base, repeat, permuted, subset = (s.payload for s in group)
        assert base["query"] == pick.query and list(base["documents"]) == list(pick.documents)
        assert repeat["documents"] == base["documents"] and repeat["query"] == base["query"]
        assert permuted["documents"] == [pick.documents[i] for i in pick.permutation]
        assert subset["documents"] == [pick.documents[i] for i in pick.subset]
        assert [len(p["documents"]) for p in (base, repeat, permuted, subset)] == [100, 100, 100, 10]


def test_pointwise_accepts_noise_up_to_three_times_the_noise_floor(world: Path, config: Config) -> None:
    report, _, _ = run_rerank(config, fake_rerank_server(noise=0.01, seed=3), world=world)
    (entry,) = report["models"]
    assert entry["noise_floor_max_diff"] > 0.01
    assert math.isclose(entry["tolerance"], 3 * entry["noise_floor_max_diff"], abs_tol=ABS_TOL)
    assert entry["tolerance"] > config.models.rerank.pointwise_tolerance
    assert entry["pointwise_passed"] is True


def test_pointwise_fails_when_scores_depend_on_the_other_documents(world: Path, config: Config) -> None:
    report, _, _ = run_rerank(config, fake_rerank_server(dependence=0.001), world=world)
    (entry,) = report["models"]
    assert entry["subset_max_diff"] > 0.05  # 90 fewer documents shift every score by 0.09
    assert math.isclose(entry["permutation_max_diff"], 0.0, abs_tol=ABS_TOL)  # the count is unchanged
    assert entry["pointwise_passed"] is False


def test_pointwise_checks_every_model_with_its_own_connector(world: Path, config: Config) -> None:
    report, usage, https = run_rerank(config, fake_rerank_server(), ("rerank-v5.0-pro", "rerank-v5.0-fast"), world=world)
    assert [m["model_id"] for m in report["models"]] == ["rerank-v5.0-pro", "rerank-v5.0-fast"]
    assert set(usage) == {"rerank-v5.0-pro", "rerank-v5.0-fast"}
    assert {s.payload["model"] for s in https["rerank-v5.0-fast"].sent} == {"rerank-v5.0-fast"}


# --- cost ---------------------------------------------------------------------------------------------


def prices_with(**models: ModelPrice) -> Prices:
    return Prices("USD", models, GpuPrice(None, None, None, None), TrafficScenarios((1000,)))


def price(unit: str | None, input: float | None, image_input: float | None = None) -> ModelPrice:
    return ModelPrice(unit, input, None, image_input, None, None)


def test_embed_cost_prices_text_and_image_tokens() -> None:
    prices = prices_with(**{"embed-v5.0-pro": price("per_1m_tokens", 0.12, 0.47)})
    cost = verify.embed_cost(prices, "embed-v5.0-pro", verify.EmbedUsage(text_tokens=1_000_000, image_tokens=2_000_000))
    assert cost is not None and math.isclose(cost, 0.12 + 0.94, abs_tol=ABS_TOL)


def test_embed_cost_is_none_without_prices() -> None:
    usage = verify.EmbedUsage(10, 10)
    assert verify.embed_cost(None, "embed-v5.0-pro", usage) is None
    assert verify.embed_cost(prices_with(), "embed-v5.0-pro", usage) is None
    assert verify.embed_cost(prices_with(**{"embed-v5.0-pro": price("per_1m_tokens", 0.12, None)}), "embed-v5.0-pro", usage) is None
    assert verify.embed_cost(prices_with(**{"embed-v5.0-pro": price(None, None, None)}), "embed-v5.0-pro", usage) is None


def test_rerank_cost_by_price_unit() -> None:
    usage = verify.ModelUsage(n_calls=80, billed={"search_units": 80.0, "input_tokens": 2_000_000.0})
    per_token = prices_with(m=price("per_1m_tokens", 0.5))
    per_unit = prices_with(m=price("per_1k_search_units", 2.5))
    token_cost = verify.rerank_cost(per_token, "m", usage)
    unit_cost = verify.rerank_cost(per_unit, "m", usage)
    assert token_cost is not None and math.isclose(token_cost, 1.0, abs_tol=ABS_TOL)
    assert unit_cost is not None and math.isclose(unit_cost, 0.2, abs_tol=ABS_TOL)


def test_rerank_cost_is_none_when_unpriced_or_the_billed_field_is_missing() -> None:
    usage = verify.ModelUsage(n_calls=1, billed={"search_units": 1.0})
    assert verify.rerank_cost(None, "m", usage) is None
    assert verify.rerank_cost(prices_with(), "m", usage) is None
    assert verify.rerank_cost(prices_with(m=price("per_1m_tokens", 0.5)), "m", usage) is None  # no input_tokens reported
    assert verify.rerank_cost(prices_with(m=price(None, None)), "m", usage) is None


# --- rendering and writing -------------------------------------------------------------------------------


CROSS_REPORT = {
    "checked_at": "2026-12-14T10:22:31Z", "seed": SEED, "model_id": "embed-v5.0-pro", "output_dimension_sent": None,
    "vector_length": 1536, "query_input_type": "search_query", "document_input_type": "search_document",
    "cases": [{"query_id": "mvr-0000000000000001", "product_id": "P1", "own_similarity": 0.5, "max_other_similarity": 0.25, "n_others": 20, "passed": True}],
    "n_passed": 1, "required": 4, "passed": False,
}  # fmt: skip

RERANK_REPORT = {
    "checked_at": "2026-12-14T10:22:31Z", "seed": SEED,
    "models": [{"model_id": "rerank-v5.0-pro", "n_queries": 20, "n_docs": 100, "noise_floor_max_diff": 0.0, "permutation_max_diff": 0.002,
                "subset_max_diff": 0.0, "tolerance": 0.001, "pointwise_passed": False, "billed_units": {"search_units": 1}}],
}  # fmt: skip


def test_render_cross_modal_summarises_the_cases_and_the_verdict() -> None:
    text = verify.render_cross_modal(CROSS_REPORT, None)
    assert "mvr-0000000000000001" in text and "1536" in text and "FAIL" in text and "1 of" in text
    assert "cost" not in text.lower()
    assert "$" in verify.render_cross_modal(CROSS_REPORT, 0.0123) and "0.0123" in verify.render_cross_modal(CROSS_REPORT, 0.0123)


def test_render_rerank_pointwise_summarises_each_model() -> None:
    text = verify.render_rerank_pointwise(RERANK_REPORT, {"rerank-v5.0-pro": None})
    assert "rerank-v5.0-pro" in text and "FAIL" in text and "pointwise_cache" in text
    assert "cost" not in text.lower()
    priced = verify.render_rerank_pointwise(RERANK_REPORT, {"rerank-v5.0-pro": 1.5})
    assert "1.5" in priced and "cost" in priced.lower()


def test_write_report_names_the_file_with_the_timestamp(tmp_path: Path) -> None:
    path = verify.write_report(CROSS_REPORT, verify.CROSS_MODAL_FILE, CHECKED_AT, tmp_path / "verify")
    assert path == tmp_path / "verify" / "cross_modal_20261214T102231Z.json"
    assert json.loads(path.read_text()) == CROSS_REPORT
    other = verify.write_report(RERANK_REPORT, verify.RERANK_POINTWISE_FILE, CHECKED_AT, tmp_path / "verify")
    assert other.name == "rerank_pointwise_20261214T102231Z.json"


def test_the_module_uses_no_disk_cache() -> None:
    source = (REPO_ROOT / "benchmark" / "verify.py").read_text()
    assert "DiskCache" not in source.replace("no ``DiskCache``", "") and "Caching" not in source


def test_product_id_helper_matches_the_fixture(world: Path) -> None:
    assert read_products(world)[0].product_id == product_id(0)


# --- review additions ------------------------------------------------------------------------------------


def test_the_other_documents_may_come_from_the_query_group(world: Path) -> None:
    products = {p.product_id: p for p in read_products(world)}
    sibling_in_documents = 0
    for pick in rerank_picks(world):
        siblings = [p for p in products.values() if p.group_id == products[pick.product_id].group_id and p.product_id != pick.product_id]
        assert siblings  # two products per group in the fixture
        sibling_in_documents += any(sibling.doc_text in pick.documents for sibling in siblings)
    assert sibling_in_documents >= 1  # pinned by the seed: the query's group is not excluded


def test_pointwise_fails_when_scores_depend_on_the_position_in_the_request(world: Path, config: Config) -> None:
    report, _, _ = run_rerank(config, fake_rerank_server(position=0.001), world=world)
    (entry,) = report["models"]
    assert math.isclose(entry["noise_floor_max_diff"], 0.0, abs_tol=ABS_TOL)  # the repeat keeps the order
    assert entry["permutation_max_diff"] > entry["tolerance"]
    assert entry["pointwise_passed"] is False


RERANK_ENTRY_KEYS = {
    "model_id", "n_queries", "n_docs", "noise_floor_max_diff", "permutation_max_diff", "subset_max_diff",
    "tolerance", "pointwise_passed", "billed_units",
}  # fmt: skip


def test_a_rerank_entry_has_exactly_the_documented_keys(world: Path, config: Config) -> None:
    report, _, _ = run_rerank(config, fake_rerank_server(), world=world)
    assert set(report) == {"checked_at", "seed", "models"}
    assert set(report["models"][0]) == RERANK_ENTRY_KEYS


def count_scaled_server(payload: Any) -> Any:
    """Every document scores ``len(documents) / 512``: only the subset request differs, by exactly 90 / 512."""
    count = len(payload["documents"])
    return {"results": [{"index": i, "relevance_score": count / 512} for i in range(count)], "meta": {"billed_units": {"search_units": 1}}}


@pytest.mark.parametrize(("tolerance_512ths", "passed"), [(90, True), (89, False)])
def test_a_difference_equal_to_the_tolerance_passes(world: Path, config: Config, tolerance_512ths: int, passed: bool) -> None:
    exact = guard_config(config, pointwise_tolerance=tolerance_512ths / 512)
    report, _, _ = run_rerank(exact, count_scaled_server, world=world)
    (entry,) = report["models"]
    assert math.isclose(entry["subset_max_diff"], 90 / 512, abs_tol=ABS_TOL)
    assert entry["pointwise_passed"] is passed


def test_a_response_without_billed_units_is_recorded_as_null_usage(world: Path, config: Config) -> None:
    assert config.models.rerank.billing_unit is None

    def no_usage(payload: Any) -> Any:
        count = len(payload["documents"])
        return {"results": [{"index": i, "relevance_score": 0.5} for i in range(count)]}

    report, usage, _ = run_rerank(config, no_usage, world=world)
    assert report["models"][0]["billed_units"] is None and report["models"][0]["pointwise_passed"] is True
    assert usage["rerank-v5.0-pro"] == verify.ModelUsage(80, {})
    assert verify.rerank_cost(prices_with(m=price("per_1m_tokens", 0.5)), "m", usage["rerank-v5.0-pro"]) is None


def with_cache_status(http: Any, status: Any) -> None:
    http.cache_status = status


def test_a_proxy_cache_hit_on_the_repeat_request_aborts_the_check(world: Path, config: Config) -> None:
    reranker, http = reranker_for(config, fake_rerank_server())
    with_cache_status(http, lambda _payload, n: "HIT from proxy" if n == 2 else "MISS")
    with pytest.raises(verify.ProxyCacheHitError, match=r"rerank-v5.0-pro.*repeat rerank.*HIT from proxy"):
        verify.run_rerank_pointwise({"rerank-v5.0-pro": reranker}, config.models.rerank, SEED, rerank_picks(world), CHECKED_AT)


@pytest.mark.parametrize("kind", ["image", "text"])
def test_a_proxy_cache_hit_on_a_cross_modal_request_aborts_the_check(world: Path, config: Config, kind: str) -> None:
    embedder, http = embedder_for(config, fake_embed_server())
    with_cache_status(http, lambda payload, _n: "RefreshHit" if kind in ("image" if "images" in payload else "text") else None)
    with pytest.raises(verify.ProxyCacheHitError, match=f"{kind} embedding.*RefreshHit"):
        verify.run_cross_modal(embedder, config.models.embed, SEED, cross_picks(world), CHECKED_AT)


def reorder_sensitive_server() -> Any:
    """Scores depend on the position of a document only in a full-size request whose order differs from the first
    request of its query (the original order): the permutation request alone is shifted."""
    plain = fake_rerank_server()
    originals: dict[str, list[str]] = {}

    def responder(payload: Any) -> Any:
        body = plain(payload)
        docs = list(payload["documents"])
        original = originals.setdefault(payload["query"], docs)
        if len(docs) == len(original) and docs != original:
            for result in body["results"]:
                result["relevance_score"] += 0.01 * result["index"]
        return body

    return responder


def test_pointwise_fails_when_only_the_permutation_request_differs(world: Path, config: Config) -> None:
    report, _, _ = run_rerank(config, reorder_sensitive_server(), world=world)
    (entry,) = report["models"]
    assert math.isclose(entry["noise_floor_max_diff"], 0.0, abs_tol=ABS_TOL)
    assert math.isclose(entry["subset_max_diff"], 0.0, abs_tol=ABS_TOL)
    assert entry["permutation_max_diff"] > entry["tolerance"]
    assert entry["pointwise_passed"] is False
