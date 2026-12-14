"""The real client wiring of ``bench run`` (fake HTTP only), the call rows and the run environment (DESIGN.md §5.3, §10.4)."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from benchmark import runner
from benchmark.common.cache import (
    CacheMode,
    CacheReport,
    CallFailure,
    CallMeta,
    DiskCache,
    HitRecord,
)
from benchmark.common.models import CallRecord, Caption, FailedAttempt
from benchmark.config import Config, Secret
from benchmark.pipelines import StageCall
from benchmark.runner import call_row, describe_environment, make_client_factory
from tests.unit.pipelines_world import failed_record
from tests.unit.runner_world import pinned_config
from tests.unit.test_cohere_connectors import FakeHttp, embed_body, rerank_body
from tests.unit.test_vlm_connectors import openai_reply

COHERE_KEY, VLM_KEY = "TEST_COHERE_KEY", "TEST_VLM_KEY"


@pytest.fixture(autouse=True)
def test_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(COHERE_KEY, "test-only-value")
    monkeypatch.setenv(VLM_KEY, "test-only-value")


@pytest.fixture
def cache(tmp_path: Path) -> Iterator[DiskCache]:
    store = DiskCache(tmp_path / "cache.sqlite")
    yield store
    store.close()


@pytest.fixture
def config(tmp_path: Path) -> Config:
    base = pinned_config(tmp_path)
    models = base.models
    large = base.variants.a_large
    assert large.vlm is not None
    return replace(
        base,
        variants=replace(base.variants, a_large=replace(large, vlm=replace(large.vlm, api_key=Secret(VLM_KEY)))),
        models=replace(
            models,
            embed=replace(models.embed, api_key=Secret(COHERE_KEY)),
            rerank=replace(models.rerank, api_key=Secret(COHERE_KEY)),
            vlm=replace(models.vlm, api_key=Secret(VLM_KEY)),
        ),
    )


def respond(payload: Any) -> dict[str, Any]:
    if "messages" in payload:
        return openai_reply()
    if "documents" in payload:
        return rerank_body(payload, billed={"input_tokens": 7})
    return embed_body(payload)


# --- make_client_factory --------------------------------------------------------------------------


def test_the_factory_builds_write_only_clients_that_always_call_the_api(config: Config, cache: DiskCache) -> None:
    http = FakeHttp(respond)
    clients = make_client_factory(config, http)(cache, CacheMode.WRITE_ONLY)
    for _ in range(2):  # the same request twice: the second is not served from what the first stored
        clients.text_embedder.embed_queries(["a red chair"])
        report = clients.text_embedder.last_report()
        assert report.namespace == "embed_text/embed-v5.0-pro" and report.n_items_cached == 0 and report.n_items_sent == 1
    assert [sent.payload["input_type"] for sent in http.sent] == ["search_query"] * 2
    clients.image_embedder.embed_image_queries([b"img"])
    assert clients.image_embedder.last_report().namespace == "embed_image/embed-v5.0-pro"
    assert http.sent[-1].payload["input_type"] == "search_query"


def test_the_factory_builds_the_captioner_the_two_rerankers_and_a_large(config: Config, cache: DiskCache) -> None:
    http = FakeHttp(respond)
    clients = make_client_factory(config, http)(cache, CacheMode.WRITE_ONLY)
    assert clients.captioner.caption(b"photo").text
    assert clients.captioner.last_report().namespace == "vlm/vlm-stub"
    assert clients.captioner_large is not None and clients.captioner_large.caption(b"photo").text
    assert clients.captioner_large.last_report().namespace == "vlm/vlm-large-stub"
    assert clients.rerank_fast is not None
    clients.rerank_pro.rerank_scores("q", ["d1", "d2"])
    clients.rerank_fast.rerank_scores("q", ["d1", "d2"])
    assert clients.rerank_pro.last_report().namespace == "rerank/rerank-v5.0-pro"
    assert clients.rerank_fast.last_report().namespace == "rerank/rerank-v5.0-fast"
    models = [sent.payload["model"] for sent in http.sent]
    assert models == ["vlm-stub", "vlm-large-stub", "rerank-v5.0-pro", "rerank-v5.0-fast"]


def test_the_repeat_captioners_key_every_repeat_apart_and_keep_them_all(config: Config, cache: DiskCache) -> None:
    http = FakeHttp(respond)
    clients = make_client_factory(config, http)(cache, CacheMode.WRITE_ONLY)
    assert clients.repeat_captioner is not None
    keys = []
    for repeat in range(3):
        captioner = clients.repeat_captioner(repeat)
        captioner.caption(b"photo")
        report = captioner.last_report()
        assert report.namespace == "vlm/vlm-stub" and report.n_items_cached == 0
        keys.extend(report.keys)
    clients.captioner.caption(b"photo")  # the main captioner has no repeat_index: a fourth key
    keys.extend(clients.captioner.last_report().keys)
    assert len(set(keys)) == 4
    assert sorted(key for _, key in cache.all_keys()) == sorted(keys)  # nothing overwritten
    assert len(http.sent) == 4  # write_only: every repeat is a live call


def test_a_large_is_absent_while_it_is_not_configured(tmp_path: Path, cache: DiskCache) -> None:
    clients = make_client_factory(pinned_config(tmp_path, large=False), FakeHttp(respond))(cache, CacheMode.WRITE_ONLY)
    assert clients.captioner_large is None


def test_the_factory_hands_its_mode_to_every_decorator(config: Config, cache: DiskCache) -> None:
    http = FakeHttp(respond)
    clients = make_client_factory(config, http)(cache, CacheMode.READ_ONLY)
    with pytest.raises(Exception, match="read_only"):  # a miss is an error in read_only: the mode reached the decorator
        clients.text_embedder.embed_queries(["never stored"])
    assert http.sent == []


def test_the_proxy_status_reaches_the_report_when_a_proxy_is_configured(config: Config, cache: DiskCache) -> None:
    proxied = replace(config, proxy=replace(config.proxy, layer="layer-1", epoch=3))
    http = FakeHttp(respond)
    http.cache_status = lambda _payload, _n: "HIT from proxy"
    clients = make_client_factory(proxied, http)(cache, CacheMode.WRITE_ONLY)
    clients.text_embedder.embed_queries(["x"])
    assert http.sent[0].via_proxy is True
    report = clients.text_embedder.last_report()
    assert report.namespace == "embed_text/embed-v5.0-pro/layer-1@3"
    assert report.calls[0].record.cache_status == "HIT from proxy"


# --- call_row -------------------------------------------------------------------------------------


def success_report(*, usage: dict[str, Any] | None = None, **record: Any) -> CacheReport:
    fields: dict[str, Any] = {
        "attempts": 1, "failed_attempts": (), "ms": 12.5, "ms_incl_retries": 12.5, "usage": usage,
        "connection_reused": True, "stale_reconnects": 0, "error_code": None, "cache_status": None,
    }  # fmt: skip
    meta = CallMeta(CallRecord(**{**fields, **record}), "returned-model")
    return CacheReport("vlm/m", ("k1",), 1, 0, 1, (meta,), {})


def row_of(report: CacheReport, *, caption: Caption | None = None, call: str = "vlm") -> dict[str, Any]:
    stage = StageCall("caption", "A", call, report, caption)
    return call_row(stage, query_id="mvr-1", session=0, phase="measured", model_id="m")


def test_a_successful_call_row() -> None:
    caption = Caption("text", True, False, "length", input_tokens=5)
    row = row_of(success_report(usage={"prompt_tokens": 5}), caption=caption)
    assert row == {
        "query_id": "mvr-1", "session": 0, "phase": "measured", "pipeline": "caption", "system": "A", "call": "vlm",
        "model_id": "m", "model_id_returned": "returned-model", "attempts": 1, "connection_reused": True,
        "stale_reconnects": 0, "n_items_total": 1, "n_items_cached": 0, "n_items_sent": 1, "failed_attempts": [],
        "error_code": None, "refused": False, "refusal_reason": None, "caption_truncated": True, "ms": 12.5,
        "ms_incl_retries": 12.5, "usage": {"prompt_tokens": 5}, "cache_keys": ["k1"], "cache_namespace": "vlm/m",
        "cache_status": None, "local_cache_hit": False,
    }  # fmt: skip


def test_a_refusal_names_its_source_else_the_stop_reason_and_stores_no_key() -> None:
    blocked = Caption("", False, True, "stop", refusal_source="message.refusal")
    row = row_of(success_report(), caption=blocked)
    assert (row["refused"], row["refusal_reason"], row["cache_keys"], row["caption_truncated"]) == (True, "message.refusal", [], False)
    assert row_of(success_report(), caption=Caption("", False, True, "content_filter"))["refusal_reason"] == "content_filter"


def test_non_vlm_calls_have_null_refusal_fields() -> None:
    row = row_of(success_report(), call="embed_text")
    assert (row["refused"], row["refusal_reason"], row["caption_truncated"]) == (None, None, None)


def test_a_failed_call_row_has_no_ms_no_usage_no_keys_and_its_failed_attempts() -> None:
    record = failed_record("http_503", attempts=4)
    report = CacheReport("vlm/m", ("k1",), 1, 0, 1, (), {}, CallFailure("ProviderError", "http_503", record))
    row = row_of(report)
    assert (row["attempts"], row["ms"], row["ms_incl_retries"], row["usage"], row["cache_keys"]) == (4, None, 7000.0, None, [])
    assert row["error_code"] == "http_503" and row["connection_reused"] is None and row["model_id_returned"] is None
    assert row["failed_attempts"][0] == {"attempt": 1, "error_code": "http_503", "status": 503, "ms": 5.0}
    assert (row["refused"], row["caption_truncated"]) == (False, False)


def test_an_empty_output_failure_keeps_the_completed_requests_timing_and_usage() -> None:
    record = CallRecord(1, (), 800.0, 800.0, {"completion_tokens": 150}, True, 0, None, None)
    report = CacheReport("vlm/m", ("k1",), 1, 0, 1, (), {}, CallFailure("ProviderError", "empty_output", record))
    row = row_of(report)
    assert (row["error_code"], row["attempts"], row["ms"], row["usage"], row["cache_keys"]) == ("empty_output", 1, 800.0, {"completion_tokens": 150}, [])


def test_a_failure_without_a_record_has_null_timings_and_attempts() -> None:
    report = CacheReport("vlm/m", ("k1",), 1, 0, 1, (), {}, CallFailure("ProviderError", "http_503", None))
    row = row_of(report)
    assert (row["attempts"], row["ms"], row["ms_incl_retries"], row["error_code"]) == (None, None, None, "http_503")
    assert (row["failed_attempts"], row["connection_reused"], row["stale_reconnects"]) == ([], None, None)


def test_a_retry_lists_its_failed_attempts_and_the_proxy_status() -> None:
    attempts = (FailedAttempt(1, "http_429", 429, 3.5),)
    row = row_of(success_report(attempts=2, failed_attempts=attempts, ms_incl_retries=40.0, cache_status="MISS"))
    assert row["attempts"] == 2 and row["failed_attempts"] == [{"attempt": 1, "error_code": "http_429", "status": 429, "ms": 3.5}]
    assert (row["ms"], row["ms_incl_retries"], row["cache_status"]) == (12.5, 40.0, "MISS")


def test_a_call_served_from_the_cache_is_refused_because_the_measured_pass_never_reads_it() -> None:
    hit = HitRecord("m", 1, {"x": 1})
    report = CacheReport("vlm/m", ("k1",), 1, 1, 0, (), {"k1": hit})
    with pytest.raises(ValueError, match="never reads the cache"):
        row_of(report)


# --- describe_environment -------------------------------------------------------------------------


def test_the_environment_names_the_commit_host_and_libraries() -> None:
    env = describe_environment()
    assert set(env) == {"git_commit", "host", "gpu", "library_versions"}
    assert re.fullmatch(r"[0-9a-f]{40}", env["git_commit"]) and env["gpu"] is None
    assert {"platform", "machine", "cpu_count"} <= set(env["host"])
    assert {"python", "numpy", "faiss"} <= set(env["library_versions"])


def test_a_missing_git_is_an_error_not_a_null_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_git(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.setattr(runner.subprocess, "run", no_git)
    with pytest.raises(RuntimeError, match="git"):
        describe_environment()


def test_the_exit_code_follows_the_failure_limit(tmp_path: Path) -> None:
    ok = runner.RunResult(tmp_path, "id", 10, {"A": 0.0, "A+R": 0.0, "B": 0.0, "C": 0.0}, ())
    bad = runner.RunResult(tmp_path, "id", 10, {"A": 0.5, "A+R": 0.5, "B": 0.0, "C": 0.0}, ("A", "A+R"))
    assert (ok.exit_code, bad.exit_code) == (0, 1)
