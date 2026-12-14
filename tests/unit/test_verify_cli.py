"""``bench verify cross-modal`` and ``bench verify rerank-pointwise`` end to end with fake HTTP (DESIGN.md §9.3, §9.6)."""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from benchmark.common.models import CallError
from benchmark.providers.inference import ProviderError
from scripts import verify_cross_modal, verify_rerank_pointwise
from tests.fixture_files import FIXTURE_PRICES
from tests.unit.test_cohere_connectors import FakeHttp
from tests.unit.verify_world import (
    build_prepared,
    fake_embed_server,
    fake_rerank_server,
    make_fake_http,
    read_json,
    write_config,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOG_TO_FILE", "0")
    monkeypatch.setenv("COHERE_API_KEY", "test-key-not-real")


class World:
    """A prepared tree, its config and the fake HTTP client the command under test will use."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch, **prepared: Any) -> None:
        self.root = root
        self.monkeypatch = monkeypatch
        build_prepared(root, n_products=130, n_measured=25, **prepared)
        self.config = write_config(root)
        self.prices = root / "no_prices.yaml"  # does not exist: the commands need no prices
        self.http: FakeHttp | None = None

    def args(self, *extra: str) -> list[str]:
        return ["--config", str(self.config), "--prices", str(self.prices), *extra]

    def serve(self, module: Any, responder: Callable[[Mapping[str, Any]], dict[str, Any]]) -> None:
        self.http = make_fake_http(responder)
        self.monkeypatch.setattr(module, "make_http_client", lambda config: self.http)

    def reports(self, name: str) -> list[Path]:
        return sorted((self.root / "verify").glob(f"{name}_*.json"))


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return World(tmp_path, monkeypatch)


def test_the_hatch_eval_scripts_are_listed() -> None:
    scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["hatch"]["envs"]["eval"]["scripts"]
    assert scripts["verify-cross-modal"] == "python -m scripts.verify_cross_modal {args}"
    assert scripts["verify-rerank-pointwise"] == "python -m scripts.verify_rerank_pointwise {args}"


# --- cross-modal ----------------------------------------------------------------------------------------------


def test_cross_modal_passes_writes_its_json_and_prints_a_summary(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    world.serve(verify_cross_modal, fake_embed_server(aligned=True))
    assert verify_cross_modal.main(world.args()) == 0
    (path,) = world.reports("cross_modal")
    report = read_json(path)
    assert report["passed"] is True and report["n_passed"] == 5 and report["output_dimension_sent"] is None
    assert report["seed"] == 20261212 and len(report["cases"]) == 5
    out = capsys.readouterr().out
    assert out.startswith("## Cross-modal sanity check") and "PASS" in out
    assert "cost" not in out.lower()  # no prices: no cost line


def test_cross_modal_failure_exits_non_zero_after_writing_the_json(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    world.serve(verify_cross_modal, fake_embed_server(aligned=False))
    assert verify_cross_modal.main(world.args()) == 1
    (path,) = world.reports("cross_modal")
    assert read_json(path)["passed"] is False
    assert "FAIL" in capsys.readouterr().out


PRICES = """\
currency: USD
models:
  embed-v5.0-pro: {unit: per_1m_tokens, input: 2.0, image_input: 4.0, source: x, looked_up: 2026-12-14}
  rerank-v5.0-pro: {unit: per_1k_search_units, input: 2.0, source: x, looked_up: 2026-12-14}
gpu: {type: null, price_per_hour: null, source: null, looked_up: null}
traffic_scenarios: {queries_per_day: [1000]}
"""


def test_the_cost_is_printed_only_when_prices_are_set(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    world.prices = world.root / "prices.yaml"
    world.prices.write_text(PRICES)
    world.serve(verify_cross_modal, fake_embed_server())
    assert verify_cross_modal.main(world.args()) == 0
    # 1050 text tokens at 2.0 and 500 image tokens at 4.0 per million
    assert "Estimated cost: $0.0041" in capsys.readouterr().out
    world.serve(verify_rerank_pointwise, fake_rerank_server())
    assert verify_rerank_pointwise.main(world.args()) == 0
    # 80 requests of one search unit at 2.0 per thousand
    assert "Estimated cost of `rerank-v5.0-pro`: $0.1600" in capsys.readouterr().out


def test_prices_with_null_entries_print_no_cost(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    world.prices = FIXTURE_PRICES  # the test prices (tests/fixture_files.py): the rerank prices are null
    world.serve(verify_rerank_pointwise, fake_rerank_server())
    assert verify_rerank_pointwise.main(world.args()) == 0
    assert "cost" not in capsys.readouterr().out.lower()


def test_cross_modal_needs_finished_prepared_data_and_makes_no_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(tmp_path, monkeypatch)
    (tmp_path / "prepared" / "prepare_meta.json").unlink()
    world.serve(verify_cross_modal, fake_embed_server())
    assert verify_cross_modal.main(world.args()) == 2
    assert world.http is not None and world.http.sent == [] and world.reports("cross_modal") == []


def test_cross_modal_refuses_a_changed_query_image_before_any_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(tmp_path, monkeypatch)
    for image in (tmp_path / "prepared" / "queries" / "mvr").glob("*.jpg"):
        image.write_bytes(b"changed")
    world.serve(verify_cross_modal, fake_embed_server())
    assert verify_cross_modal.main(world.args()) == 2
    assert world.http is not None and world.http.sent == []


def test_cross_modal_provider_failure_exits_one_without_a_report(world: World) -> None:
    def failing(_payload: Mapping[str, Any]) -> dict[str, Any]:
        raise ProviderError("cohere", 500, "https://api.cohere.com/v2/embed", "boom", error_code="http_error")

    world.serve(verify_cross_modal, failing)
    assert verify_cross_modal.main(world.args()) == 1
    assert world.reports("cross_modal") == []


def test_cross_modal_reports_a_missing_config_and_a_missing_key(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    assert verify_cross_modal.main(["--config", str(world.root / "missing.yaml")]) == 2
    monkeypatch.delenv("COHERE_API_KEY")
    world.serve(verify_cross_modal, fake_embed_server())
    assert verify_cross_modal.main(world.args()) == 2
    assert world.reports("cross_modal") == []


def test_the_commands_take_no_cost_confirmation_flag(world: World) -> None:
    with pytest.raises(SystemExit):
        verify_cross_modal.main(world.args("--confirm-cost"))
    with pytest.raises(SystemExit):
        verify_rerank_pointwise.main(world.args("--confirm-cost"))


# --- rerank-pointwise -------------------------------------------------------------------------------------------


def test_rerank_passes_writes_its_json_and_prints_a_summary(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    world.serve(verify_rerank_pointwise, fake_rerank_server())
    assert verify_rerank_pointwise.main(world.args()) == 0
    (path,) = world.reports("rerank_pointwise")
    (entry,) = read_json(path)["models"]
    assert entry["model_id"] == "rerank-v5.0-pro" and entry["pointwise_passed"] is True
    assert world.http is not None and len(world.http.sent) == 80  # 20 queries x 4 requests, nothing cached
    out = capsys.readouterr().out
    assert out.startswith("## Rerank pointwise check") and "PASS" in out


def test_rerank_failure_exits_non_zero_after_writing_the_json(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    world.serve(verify_rerank_pointwise, fake_rerank_server(dependence=0.001))
    assert verify_rerank_pointwise.main(world.args()) == 1
    (path,) = world.reports("rerank_pointwise")
    assert read_json(path)["models"][0]["pointwise_passed"] is False
    assert "pointwise_cache" in capsys.readouterr().out


def test_rerank_model_option_adds_models_without_duplicates(world: World) -> None:
    world.serve(verify_rerank_pointwise, fake_rerank_server())
    args = world.args("--model", "rerank-v5.0-fast", "--model", "rerank-v5.0-pro", "--model", "rerank-v5.0-fast")
    assert verify_rerank_pointwise.main(args) == 0
    (path,) = world.reports("rerank_pointwise")
    assert [m["model_id"] for m in read_json(path)["models"]] == ["rerank-v5.0-pro", "rerank-v5.0-fast"]
    assert world.http is not None and len(world.http.sent) == 160
    assert {s.payload["model"] for s in world.http.sent} == {"rerank-v5.0-pro", "rerank-v5.0-fast"}


def test_rerank_one_failing_model_fails_the_command(world: World) -> None:
    pro = fake_rerank_server()
    fast = fake_rerank_server(dependence=0.001)
    world.serve(verify_rerank_pointwise, lambda payload: fast(payload) if payload["model"].endswith("fast") else pro(payload))
    assert verify_rerank_pointwise.main(world.args("--model", "rerank-v5.0-fast")) == 1
    entries = read_json(world.reports("rerank_pointwise")[0])["models"]
    assert [e["pointwise_passed"] for e in entries] == [True, False]


def test_rerank_refuses_documents_that_may_exceed_the_token_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(tmp_path, monkeypatch, max_doc_text_bytes=4097)  # config: max_tokens_per_doc 4096, query budget 0
    world.serve(verify_rerank_pointwise, fake_rerank_server())
    assert verify_rerank_pointwise.main(world.args()) == 2
    assert world.http is not None and world.http.sent == [] and world.reports("rerank_pointwise") == []


def test_rerank_refuses_prepared_caps_that_differ_from_the_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    world = World(tmp_path, monkeypatch, doc_char_cap=1500)
    world.serve(verify_rerank_pointwise, fake_rerank_server())
    assert verify_rerank_pointwise.main(world.args()) == 2
    assert world.http is not None and world.http.sent == [] and world.reports("rerank_pointwise") == []


def test_rerank_accepts_a_null_billing_unit_and_needs_no_prices(world: World) -> None:
    text = world.config.read_text()
    assert "billing_unit: null" in text
    world.serve(verify_rerank_pointwise, fake_rerank_server())
    assert verify_rerank_pointwise.main(world.args()) == 0


def test_rerank_provider_failure_exits_one_without_a_report(world: World) -> None:
    calls = 0

    def failing_after_two(payload: Mapping[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls > 2:
            raise ProviderError("cohere", None, "https://api.cohere.com/v2/rerank", "slow", error_code="timeout")
        return fake_rerank_server()(payload)

    world.serve(verify_rerank_pointwise, failing_after_two)
    assert verify_rerank_pointwise.main(world.args()) == 1
    assert world.reports("rerank_pointwise") == []


def test_provider_error_is_a_call_error() -> None:
    assert issubclass(ProviderError, CallError)


def test_the_json_files_are_plain_json(world: World) -> None:
    world.serve(verify_rerank_pointwise, fake_rerank_server())
    verify_rerank_pointwise.main(world.args())
    text = world.reports("rerank_pointwise")[0].read_text()
    assert json.loads(text)["models"][0]["n_docs"] == 100 and text.endswith("\n")


# --- proxy cache hits (DESIGN.md §5.3) ----------------------------------------------------------------------------


def use_proxy(world: World) -> None:
    text = world.config.read_text()
    text, layers = re.subn(r"^  layer: null", "  layer: layer-1", text, flags=re.MULTILINE)
    text, epochs = re.subn(r"^  epoch: null", "  epoch: 1", text, flags=re.MULTILINE)
    assert layers == epochs == 1
    world.config.write_text(text)


def test_a_non_hit_x_cache_value_with_the_proxy_configured_still_passes(world: World) -> None:
    use_proxy(world)
    world.serve(verify_rerank_pointwise, fake_rerank_server())
    assert world.http is not None
    world.http.cache_status = lambda _payload, _n: "MISS"
    assert verify_rerank_pointwise.main(world.args()) == 0
    assert all(sent.via_proxy for sent in world.http.sent) and len(world.reports("rerank_pointwise")) == 1


def test_a_cache_hit_on_the_rerank_repeat_exits_one_without_a_report(world: World, caplog: pytest.LogCaptureFixture) -> None:
    use_proxy(world)
    world.serve(verify_rerank_pointwise, fake_rerank_server())
    assert world.http is not None
    world.http.cache_status = lambda _payload, n: "HIT" if n == 2 else "MISS"
    with caplog.at_level("ERROR"):
        assert verify_rerank_pointwise.main(world.args()) == 1
    assert world.reports("rerank_pointwise") == []
    assert "rerank-v5.0-pro" in caplog.text and "repeat rerank" in caplog.text and "X-Cache: HIT" in caplog.text


def test_a_cache_hit_on_a_cross_modal_request_exits_one_without_a_report(world: World) -> None:
    use_proxy(world)
    world.serve(verify_cross_modal, fake_embed_server())
    assert world.http is not None
    world.http.cache_status = lambda _payload, n: "STALE" if n == 3 else None
    assert verify_cross_modal.main(world.args()) == 1
    assert world.reports("cross_modal") == []
