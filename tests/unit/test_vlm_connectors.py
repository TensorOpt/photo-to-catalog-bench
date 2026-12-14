"""VLM captioner connector tests with fake HTTP responses, no network (DESIGN.md §4.2, §5.6, §9.4, §10.3)."""

from __future__ import annotations

import base64
import copy
import dataclasses
import hashlib
import json
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

from benchmark.common.cache import (
    CacheMissError,
    CacheMode,
    CacheScope,
    CachingCaptioner,
    DiskCache,
    cache_key,
)
from benchmark.common.models import Caption
from benchmark.common.protocols import Captioner
from benchmark.config import (
    PIN_BEFORE_RUN,
    ConfigError,
    ProxyConfig,
    Secret,
    VlmConfig,
    load_config,
)
from benchmark.providers.inference import (
    AnthropicCaptioner,
    GeminiCaptioner,
    OpenAiCaptioner,
    ProviderError,
    make_captioner,
)
from tests.fixture_files import FIXTURE_CONFIG
from tests.unit.test_cohere_connectors import FakeHttp

KEY_VAR = "TEST_VLM_KEY"
KEY_VALUE = "sk-test-vlm-secret"
REPO_ROOT = Path(__file__).resolve().parents[2]
TIMEOUT_S = 60.0
NO_PROXY = ProxyConfig(layer=None, epoch=None)
IMAGE = b"\xff\xd8 photo bytes"
IMAGE_B64 = base64.b64encode(IMAGE).decode("ascii")
PROMPT = "Describe the product.\nOne paragraph."
CAPTION = "A red wooden chair with four legs."
PROVIDERS = ("openai", "anthropic", "gemini")
BASE_URLS = {
    "openai": "https://api.example.com/v1",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com",
}
MODEL_ID = "test-model-1"


@pytest.fixture(autouse=True)
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KEY_VAR, KEY_VALUE)


@pytest.fixture
def prompt_file(tmp_path: Path) -> Path:
    path = tmp_path / "prompt.txt"
    path.write_text(PROMPT, encoding="utf-8")
    return path


@pytest.fixture
def cache(tmp_path: Path) -> Iterator[DiskCache]:
    store = DiskCache(tmp_path / "cache.sqlite")
    yield store
    store.close()


def vlm_config(provider: str, prompt_file: Path, **overrides: Any) -> VlmConfig:
    fields: dict[str, Any] = {
        "provider": provider,
        "model_id": MODEL_ID,
        "base_url": BASE_URLS.get(provider, "https://api.example.com"),
        "api_key": Secret(KEY_VAR),
        "temperature": 0,
        "max_tokens": 150,
        "max_tokens_field": "max_tokens",
        "extra_params": {},
        "prompt_file": prompt_file,
    }
    return VlmConfig(**{**fields, **overrides})


# --- response fixtures, one builder per provider ----------------------------------------------


def openai_reply(
    text: str | None = CAPTION, *, finish: str = "stop", refusal: str | None = None, **extra: Any
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": text, "refusal": refusal}
    return {
        "id": "chatcmpl-1",
        "model": "gpt-returned-2026",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": 1200,
            "completion_tokens": 40,
            "prompt_tokens_details": {"image_tokens": 1100},
        },
        **extra,
    }


def anthropic_reply(text: str | None = CAPTION, *, stop: str = "end_turn", blocks: Any = None) -> dict[str, Any]:
    content = blocks if blocks is not None else ([] if text is None else [{"type": "text", "text": text}])
    return {
        "id": "msg_1",
        "model": "claude-returned-2026",
        "content": content,
        "stop_reason": stop,
        "usage": {"input_tokens": 900, "output_tokens": 35},
    }


def gemini_reply(
    text: str | None = CAPTION,
    *,
    finish: str = "STOP",
    parts: Any = None,
    candidate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    chosen = parts if parts is not None else ([] if text is None else [{"text": text}])
    built = candidate if candidate is not None else {"content": {"role": "model", "parts": chosen}, "finishReason": finish}
    return {
        "candidates": [built],
        "usageMetadata": {
            "promptTokenCount": 300,
            "candidatesTokenCount": 20,
            "thoughtsTokenCount": 50,
            "totalTokenCount": 370,
            "promptTokensDetails": [
                {"modality": "TEXT", "tokenCount": 42},
                {"modality": "IMAGE", "tokenCount": 258},
            ],
        },
        "modelVersion": "gemini-returned-2026",
    }


def reply(provider: str, text: str | None = CAPTION, *, stop: str | None = None) -> dict[str, Any]:
    """A normal reply of ``provider`` with ``text``; ``stop`` is the provider's own stop reason."""
    match provider:
        case "openai":
            return openai_reply(text, finish=stop or "stop")
        case "anthropic":
            return anthropic_reply(text, stop=stop or "end_turn")
        case "gemini":
            return gemini_reply(text, finish=stop or "STOP")
    raise AssertionError(provider)


#: (provider, token-limit stop reason, refusal-signalling stop reasons) per DESIGN.md §5.6.
LENGTH_STOP = {"openai": "length", "anthropic": "max_tokens", "gemini": "MAX_TOKENS"}
REFUSAL_STOPS: list[tuple[str, str]] = [
    ("openai", "content_filter"),
    ("anthropic", "refusal"),
    *[
        ("gemini", reason)
        for reason in ("SAFETY", "IMAGE_SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII")
    ],
]


def make(
    provider: str,
    prompt_file: Path,
    body: dict[str, Any] | Callable[[Mapping[str, Any]], dict[str, Any]] | None = None,
    **config: Any,
) -> tuple[Any, FakeHttp]:
    fixed = body if body is not None else reply(provider)
    http = FakeHttp(body if callable(body) else (lambda payload: copy.deepcopy(fixed)))
    return make_captioner(vlm_config(provider, prompt_file, **config), http, timeout_s=TIMEOUT_S), http


# --- factory and interfaces --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("provider", "cls"), [("openai", OpenAiCaptioner), ("anthropic", AnthropicCaptioner), ("gemini", GeminiCaptioner)]
)
def test_factory_builds_one_connector_per_provider(provider: str, cls: type, prompt_file: Path) -> None:
    captioner, _ = make(provider, prompt_file)
    assert isinstance(captioner, cls)
    assert isinstance(captioner, Captioner)
    assert captioner.id == MODEL_ID


def test_factory_rejects_unpinned_and_unknown_providers(prompt_file: Path) -> None:
    http = FakeHttp(lambda payload: {})
    with pytest.raises(ConfigError, match=PIN_BEFORE_RUN):
        make_captioner(vlm_config(PIN_BEFORE_RUN, prompt_file), http, timeout_s=TIMEOUT_S)
    with pytest.raises(ConfigError, match="mistral"):
        make_captioner(vlm_config("mistral", prompt_file), http, timeout_s=TIMEOUT_S)


# --- requests ------------------------------------------------------------------------------------


def test_openai_request(prompt_file: Path) -> None:
    captioner, http = make("openai", prompt_file)
    captioner.caption(IMAGE)
    (sent,) = http.sent
    assert sent.url == "https://api.example.com/v1/chat/completions"
    assert sent.payload == {
        "model": MODEL_ID,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + IMAGE_B64}},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ],
        "max_tokens": 150,
        "temperature": 0,
    }
    assert sent.headers == {"Authorization": f"Bearer {KEY_VALUE}"}
    assert sent.provider == "openai"
    assert sent.timeout_s == TIMEOUT_S
    assert sent.usage_path == ("usage",)
    assert sent.rate_limiter is None


def test_openai_uses_the_configured_token_limit_field(prompt_file: Path) -> None:
    captioner, http = make("openai", prompt_file, max_tokens_field="max_completion_tokens")
    captioner.caption(IMAGE)
    payload = http.sent[0].payload
    assert payload["max_completion_tokens"] == 150
    assert "max_tokens" not in payload


def test_null_temperature_is_omitted(prompt_file: Path) -> None:
    for provider in PROVIDERS:
        captioner, http = make(provider, prompt_file, temperature=None)
        captioner.caption(IMAGE)
        assert "temperature" not in http.sent[0].payload
        assert "temperature" not in http.sent[0].payload.get("generationConfig", {})


def test_base_url_trailing_slash_is_ignored(prompt_file: Path) -> None:
    captioner, http = make("openai", prompt_file, base_url="https://api.example.com/v1/")
    captioner.caption(IMAGE)
    assert http.sent[0].url == "https://api.example.com/v1/chat/completions"


def test_anthropic_request(prompt_file: Path) -> None:
    captioner, http = make("anthropic", prompt_file)
    captioner.caption(IMAGE)
    (sent,) = http.sent
    assert sent.url == "https://api.anthropic.com/v1/messages"
    assert sent.payload == {
        "model": MODEL_ID,
        "max_tokens": 150,
        "temperature": 0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": IMAGE_B64}},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ],
    }
    assert sent.headers == {"x-api-key": KEY_VALUE, "anthropic-version": "2023-06-01"}
    assert sent.provider == "anthropic"
    assert sent.usage_path == ("usage",)


def test_anthropic_ignores_max_tokens_field(prompt_file: Path) -> None:
    captioner, http = make("anthropic", prompt_file, max_tokens_field="max_completion_tokens")
    captioner.caption(IMAGE)
    assert http.sent[0].payload["max_tokens"] == 150
    assert "max_completion_tokens" not in http.sent[0].payload


def test_gemini_request_and_the_key_never_reaches_the_url(prompt_file: Path) -> None:
    captioner, http = make("gemini", prompt_file)
    captioner.caption(IMAGE)
    (sent,) = http.sent
    assert sent.url == f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL_ID}:generateContent"
    assert KEY_VALUE not in sent.url
    assert "key=" not in sent.url
    assert "?" not in sent.url
    assert sent.headers == {"x-goog-api-key": KEY_VALUE}
    assert sent.payload == {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"inlineData": {"mimeType": "image/jpeg", "data": IMAGE_B64}},
                    {"text": PROMPT},
                ],
            }
        ],
        "generationConfig": {"maxOutputTokens": 150, "temperature": 0},
    }
    assert sent.provider == "gemini"
    assert sent.usage_path == ("usageMetadata",)


def test_gemini_max_tokens_field_does_not_apply(prompt_file: Path) -> None:
    captioner, http = make("gemini", prompt_file, max_tokens_field="max_completion_tokens")
    captioner.caption(IMAGE)
    assert http.sent[0].payload["generationConfig"]["maxOutputTokens"] == 150


@pytest.mark.parametrize("provider", PROVIDERS)
def test_one_user_message_with_the_image_first_and_no_system_prompt(provider: str, prompt_file: Path) -> None:
    captioner, http = make(provider, prompt_file)
    captioner.caption(IMAGE)
    payload = http.sent[0].payload
    messages = payload.get("messages") or payload["contents"]
    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    parts = messages[0]["content"] if "messages" in payload else messages[0]["parts"]
    assert len(parts) == 2
    assert parts[1]["text"] == PROMPT
    assert IMAGE_B64 in json.dumps(parts[0])
    assert "text" not in parts[0]
    assert "system" not in payload
    assert "systemInstruction" not in payload
    assert "system_instruction" not in payload


@pytest.mark.parametrize("provider", PROVIDERS)
def test_api_key_is_read_on_first_use_only_and_never_in_errors_or_repr(
    provider: str, prompt_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(KEY_VAR)
    captioner, http = make(provider, prompt_file)  # construction needs no key
    assert KEY_VALUE not in repr(captioner.__dict__)
    with pytest.raises(ConfigError, match=KEY_VAR):
        captioner.caption(IMAGE)
    assert http.sent == []
    monkeypatch.setenv(KEY_VAR, KEY_VALUE)
    captioner.caption(IMAGE)
    assert len(http.sent) == 1
    monkeypatch.setenv(KEY_VAR, "rotated")
    captioner.caption(IMAGE)  # the value is read once
    assert KEY_VALUE in str(http.sent[1].headers)


# --- extra_params -------------------------------------------------------------------------------


def test_extra_params_merge_into_the_body(prompt_file: Path) -> None:
    captioner, http = make("openai", prompt_file, extra_params={"reasoning_effort": "minimal", "seed": 7})
    captioner.caption(IMAGE)
    payload = http.sent[0].payload
    assert payload["reasoning_effort"] == "minimal"
    assert payload["seed"] == 7
    assert payload["max_tokens"] == 150


def test_gemini_thinking_config_merges_inside_generation_config(prompt_file: Path) -> None:
    extra = {"generationConfig": {"thinkingConfig": {"thinkingBudget": 0}}}
    captioner, http = make("gemini", prompt_file, extra_params=extra)
    captioner.caption(IMAGE)
    assert http.sent[0].payload["generationConfig"] == {
        "maxOutputTokens": 150,
        "temperature": 0,
        "thinkingConfig": {"thinkingBudget": 0},
    }


def test_anthropic_extra_params_nest_beside_the_connector_keys(prompt_file: Path) -> None:
    extra = {"thinking": {"type": "disabled"}, "metadata": {"user_id": "bench"}}
    captioner, http = make("anthropic", prompt_file, extra_params=extra)
    captioner.caption(IMAGE)
    assert http.sent[0].payload["thinking"] == {"type": "disabled"}


def test_image_detail_is_never_sent(prompt_file: Path) -> None:
    plain, http_plain = make("openai", prompt_file)
    plain.caption(IMAGE)
    assert "detail" not in json.dumps(http_plain.sent[0].payload)


def test_extra_params_cannot_reach_into_the_message_list(prompt_file: Path) -> None:
    # extra_params merges only into objects; a list the connector sets is a conflict.
    with pytest.raises(ConfigError, match="messages"):
        make("openai", prompt_file, extra_params={"messages": [{"content": [{"image_url": {"detail": "low"}}]}]})


@pytest.mark.parametrize(
    ("provider", "extra"),
    [
        ("openai", {"temperature": 0.5}),
        ("openai", {"max_tokens": 10}),
        ("anthropic", {"temperature": 0.5}),
        ("anthropic", {"max_tokens": 10}),
        ("gemini", {"generationConfig": {"temperature": 0.5}}),
        ("gemini", {"generationConfig": {"maxOutputTokens": 10}}),
        ("openai", {"model": "other"}),
        ("openai", {"messages": []}),
    ],
)
def test_a_key_set_by_extra_params_and_the_connector_is_a_config_error(
    provider: str, extra: dict[str, Any], prompt_file: Path
) -> None:
    with pytest.raises(ConfigError, match=next(iter(extra))):
        make(provider, prompt_file, extra_params=extra)


def test_the_openai_token_field_conflict_follows_max_tokens_field(prompt_file: Path) -> None:
    with pytest.raises(ConfigError, match="max_completion_tokens"):
        make("openai", prompt_file, max_tokens_field="max_completion_tokens", extra_params={"max_completion_tokens": 5})
    # max_tokens is not the connector's field here, so extra_params may carry it.
    captioner, http = make(
        "openai", prompt_file, max_tokens_field="max_completion_tokens", extra_params={"max_tokens": 5}
    )
    captioner.caption(IMAGE)
    assert http.sent[0].payload["max_tokens"] == 5


def test_extra_params_may_set_temperature_when_the_connector_omits_it(prompt_file: Path) -> None:
    captioner, http = make("openai", prompt_file, temperature=None, extra_params={"temperature": 1})
    captioner.caption(IMAGE)
    assert http.sent[0].payload["temperature"] == 1


@pytest.mark.parametrize("provider", PROVIDERS)
def test_vlm_config_extra_params_are_never_mutated_or_aliased(provider: str, prompt_file: Path) -> None:
    extra = {"a": {"b": [1, 2, {"c": 3}]}, "generationConfig": {"thinkingConfig": {"thinkingBudget": 0}}}
    snapshot = copy.deepcopy(extra)
    config = vlm_config(provider, prompt_file, extra_params=extra)
    http = FakeHttp(lambda payload: reply(provider))
    captioner = make_captioner(config, http, timeout_s=TIMEOUT_S)
    captioner.caption(IMAGE)
    captioner.caption(IMAGE)
    assert config.extra_params == snapshot
    sent = http.sent[0].payload
    assert sent["a"] == snapshot["a"]
    assert sent["a"] is not extra["a"]
    assert sent["a"]["b"] is not extra["a"]["b"]
    sent["a"]["b"].append(99)  # a later mutation of the body cannot reach the config
    assert config.extra_params == snapshot
    assert http.sent[1].payload["a"] == snapshot["a"]


# --- caption text: text parts only ---------------------------------------------------------------


def test_gemini_thought_parts_never_reach_the_caption(prompt_file: Path) -> None:
    parts = [
        {"text": "I should describe the chair carefully.", "thought": True},
        {"text": "A red wooden "},
        {"text": "chair.", "thought": False},
        {"inlineData": {"mimeType": "image/png", "data": "xx"}},
    ]
    captioner, _ = make("gemini", prompt_file, gemini_reply(parts=parts))
    caption = captioner.caption(IMAGE)
    assert caption.text == "A red wooden chair."
    assert "describe" not in caption.text
    assert not caption.refused


def test_anthropic_thinking_blocks_never_reach_the_caption(prompt_file: Path) -> None:
    blocks = [
        {"type": "thinking", "thinking": "Let me look at the chair.", "signature": "sig"},
        {"type": "redacted_thinking", "data": "opaque"},
        {"type": "text", "text": "A red wooden "},
        {"type": "text", "text": "chair."},
    ]
    captioner, _ = make("anthropic", prompt_file, anthropic_reply(blocks=blocks))
    caption = captioner.caption(IMAGE)
    assert caption.text == "A red wooden chair."
    assert not caption.refused


def test_text_is_stripped_of_surrounding_whitespace_only_for_the_emptiness_check(prompt_file: Path) -> None:
    captioner, _ = make("openai", prompt_file, openai_reply("  A chair.\n"))
    assert captioner.caption(IMAGE).text == "  A chair.\n"  # raw caption (DESIGN.md §5.2)


# --- refusals, token-limit stops, empty output -------------------------------------------------


def test_a_gemini_prompt_level_block_without_candidates_is_a_refusal(prompt_file: Path) -> None:
    body = {
        "promptFeedback": {"blockReason": "PROHIBITED_CONTENT"},
        "usageMetadata": {"promptTokenCount": 280},
        "modelVersion": "gemini-returned-2026",
    }
    captioner, _ = make("gemini", prompt_file, body)
    caption = captioner.caption(IMAGE)
    assert caption.refused
    assert caption.text == ""
    assert not caption.truncated
    assert caption.stop_reason == "PROHIBITED_CONTENT"
    assert caption.refusal_source == "promptFeedback.blockReason"
    assert caption.input_tokens == 280
    assert caption.output_tokens is None


def test_a_gemini_block_reason_wins_even_when_candidates_are_present(prompt_file: Path) -> None:
    body = gemini_reply()
    body["promptFeedback"] = {"blockReason": "OTHER"}
    captioner, _ = make("gemini", prompt_file, body)
    caption = captioner.caption(IMAGE)
    assert caption.refused


@pytest.mark.parametrize(("provider", "stop"), REFUSAL_STOPS)
def test_provider_refusal_signals_set_refused(provider: str, stop: str, prompt_file: Path) -> None:
    captioner, _ = make(provider, prompt_file, reply(provider, None, stop=stop))
    caption = captioner.caption(IMAGE)
    assert caption.refused
    assert not caption.truncated
    assert caption.stop_reason == stop
    assert caption.refusal_source is None  # the stop reason itself is the signal


@pytest.mark.parametrize(("provider", "stop"), REFUSAL_STOPS)
def test_a_refusal_signal_wins_over_visible_text(provider: str, stop: str, prompt_file: Path) -> None:
    captioner, _ = make(provider, prompt_file, reply(provider, "Partial text", stop=stop))
    assert captioner.caption(IMAGE).refused


def test_openai_message_refusal_field_is_a_refusal(prompt_file: Path) -> None:
    captioner, _ = make("openai", prompt_file, openai_reply(None, refusal="I can't help with that."))
    caption = captioner.caption(IMAGE)
    assert caption.refused
    assert caption.stop_reason == "stop"
    assert caption.refusal_source == "message.refusal"


def test_openai_refusal_field_is_truthiness_checked(prompt_file: Path) -> None:
    empty_string, _ = make("openai", prompt_file, openai_reply(CAPTION, refusal=""))
    assert not empty_string.caption(IMAGE).refused  # compatible servers send "" instead of null
    empty_with_no_text, _ = make("openai", prompt_file, openai_reply("", refusal=""))
    assert empty_with_no_text.caption(IMAGE).refused  # still refused: the caption is empty


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("text", [None, "", "   \n\t "])
def test_an_empty_caption_with_a_normal_stop_is_a_refusal(provider: str, text: str | None, prompt_file: Path) -> None:
    captioner, _ = make(provider, prompt_file, reply(provider, text))
    caption = captioner.caption(IMAGE)
    assert caption.refused
    assert not caption.truncated


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_token_limit_stop_with_text_is_truncated_and_not_refused(provider: str, prompt_file: Path) -> None:
    captioner, _ = make(provider, prompt_file, reply(provider, "A red chair with", stop=LENGTH_STOP[provider]))
    caption = captioner.caption(IMAGE)
    assert caption.truncated
    assert not caption.refused
    assert caption.text == "A red chair with"
    assert caption.stop_reason == LENGTH_STOP[provider]
    assert caption.refusal_source is None


@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("text", [None, "", "  "])
def test_a_token_limit_stop_without_text_is_empty_output(provider: str, text: str | None, prompt_file: Path) -> None:
    captioner, _ = make(provider, prompt_file, reply(provider, text, stop=LENGTH_STOP[provider]))
    with pytest.raises(ProviderError) as info:
        captioner.caption(IMAGE)
    assert info.value.error_code == "empty_output"


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_normal_stop_is_neither_truncated_nor_refused(provider: str, prompt_file: Path) -> None:
    captioner, _ = make(provider, prompt_file)
    caption = captioner.caption(IMAGE)
    assert (caption.text, caption.truncated, caption.refused) == (CAPTION, False, False)


def test_gemini_candidate_without_content_or_parts_reads_with_empty_defaults(prompt_file: Path) -> None:
    safety, _ = make("gemini", prompt_file, gemini_reply(candidate={"finishReason": "SAFETY"}))
    assert safety.caption(IMAGE).refused  # a refusal, never invalid_response
    max_tokens, _ = make("gemini", prompt_file, gemini_reply(candidate={"finishReason": "MAX_TOKENS"}))
    with pytest.raises(ProviderError) as info:
        max_tokens.caption(IMAGE)
    assert info.value.error_code == "empty_output"
    no_parts, _ = make(
        "gemini", prompt_file, gemini_reply(candidate={"content": {"role": "model"}, "finishReason": "MAX_TOKENS"})
    )
    with pytest.raises(ProviderError) as info2:
        no_parts.caption(IMAGE)
    assert info2.value.error_code == "empty_output"


def test_openai_and_anthropic_missing_content_read_with_empty_defaults(prompt_file: Path) -> None:
    body = openai_reply(None, finish="length")
    del body["choices"][0]["message"]["content"]
    openai, _ = make("openai", prompt_file, body)
    with pytest.raises(ProviderError) as info:
        openai.caption(IMAGE)
    assert info.value.error_code == "empty_output"
    anthropic_body = anthropic_reply(None, stop="max_tokens")
    del anthropic_body["content"]
    anthropic, _ = make("anthropic", prompt_file, anthropic_body)
    with pytest.raises(ProviderError) as info2:
        anthropic.caption(IMAGE)
    assert info2.value.error_code == "empty_output"


@pytest.mark.parametrize(
    ("provider", "body"),
    [
        ("openai", {"choices": [], "usage": {}}),
        ("openai", {"usage": {}}),
        ("openai", openai_reply(finish="tool_calls")),
        ("openai", openai_reply(finish="something_new")),
        ("openai", {**openai_reply(), "choices": [{"message": {"content": CAPTION}}]}),
        ("anthropic", {"usage": {}}),
        ("anthropic", anthropic_reply(stop="tool_use")),
        ("anthropic", anthropic_reply(stop="something_new")),
        ("gemini", {"usageMetadata": {}}),
        ("gemini", {"candidates": [], "usageMetadata": {}}),
        ("gemini", gemini_reply(finish="OTHER")),
        ("gemini", gemini_reply(finish="something_new")),
        ("gemini", gemini_reply(candidate={"content": {"parts": [{"text": CAPTION}]}})),
    ],
)
def test_an_unreadable_or_unknown_response_is_invalid_response(
    provider: str, body: dict[str, Any], prompt_file: Path
) -> None:
    captioner, _ = make(provider, prompt_file, body)
    with pytest.raises(ProviderError) as info:
        captioner.caption(IMAGE)
    assert info.value.error_code == "invalid_response"
    assert KEY_VALUE not in str(info.value)


@pytest.mark.parametrize(
    ("provider", "body"),
    [
        ("openai", openai_reply(text=123)),  # type: ignore[arg-type]
        ("anthropic", anthropic_reply(blocks="not a list")),
        ("gemini", gemini_reply(parts="not a list")),
        ("gemini", gemini_reply(parts=[{"text": 5}])),
    ],
)
def test_wrongly_typed_content_is_invalid_response(provider: str, body: dict[str, Any], prompt_file: Path) -> None:
    captioner, _ = make(provider, prompt_file, body)
    with pytest.raises(ProviderError) as info:
        captioner.caption(IMAGE)
    assert info.value.error_code == "invalid_response"


def test_http_failures_propagate_unchanged(prompt_file: Path) -> None:
    def failing(payload: Mapping[str, Any]) -> dict[str, Any]:
        raise ProviderError("openai", 503, "https://x", "down", error_code="http_503")

    captioner, _ = make("openai", prompt_file, failing)
    with pytest.raises(ProviderError) as info:
        captioner.caption(IMAGE)
    assert info.value.error_code == "http_503"


# --- tokens, usage, read_call --------------------------------------------------------------------


def test_gemini_output_tokens_are_candidates_plus_thoughts(prompt_file: Path) -> None:
    captioner, _ = make("gemini", prompt_file)
    caption = captioner.caption(IMAGE)
    assert caption.output_tokens == 20 + 50
    assert caption.input_tokens == 300
    assert caption.image_tokens == 258  # informational, never added to the input tokens


def test_gemini_missing_thoughts_count_as_zero(prompt_file: Path) -> None:
    body = gemini_reply()
    del body["usageMetadata"]["thoughtsTokenCount"]
    del body["usageMetadata"]["promptTokensDetails"]
    captioner, _ = make("gemini", prompt_file, body)
    caption = captioner.caption(IMAGE)
    assert caption.output_tokens == 20
    assert caption.image_tokens is None


def test_openai_and_anthropic_tokens(prompt_file: Path) -> None:
    openai, _ = make("openai", prompt_file)
    caption = openai.caption(IMAGE)
    assert (caption.input_tokens, caption.output_tokens, caption.image_tokens) == (1200, 40, 1100)
    anthropic, _ = make("anthropic", prompt_file)
    caption2 = anthropic.caption(IMAGE)
    assert (caption2.input_tokens, caption2.output_tokens, caption2.image_tokens) == (900, 35, None)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_missing_usage_gives_no_tokens(provider: str, prompt_file: Path) -> None:
    body = reply(provider)
    for key in ("usage", "usageMetadata"):
        body.pop(key, None)
    captioner, _ = make(provider, prompt_file, body)
    caption = captioner.caption(IMAGE)
    assert (caption.input_tokens, caption.output_tokens, caption.image_tokens) == (None, None, None)


@pytest.mark.parametrize("provider", PROVIDERS)
def test_caption_carries_the_call_record(provider: str, prompt_file: Path) -> None:
    captioner, _ = make(provider, prompt_file)
    caption = captioner.caption(IMAGE)
    assert caption.record is not None
    assert caption.record.attempts == 1


@pytest.mark.parametrize(
    ("provider", "returned"),
    [("openai", "gpt-returned-2026"), ("anthropic", "claude-returned-2026"), ("gemini", "gemini-returned-2026")],
)
def test_read_call_describes_the_most_recent_call(provider: str, returned: str, prompt_file: Path) -> None:
    captioner, _ = make(provider, prompt_file)
    assert captioner.read_call() is None
    captioner.caption(IMAGE)
    meta = captioner.read_call()
    assert meta is not None
    assert meta.model_id_returned == returned
    assert meta.usage is not None


def test_read_call_without_a_returned_model_id(prompt_file: Path) -> None:
    body = openai_reply()
    del body["model"]
    captioner, _ = make("openai", prompt_file, body)
    captioner.caption(IMAGE)
    meta = captioner.read_call()
    assert meta is not None and meta.model_id_returned is None


# --- cache scope ---------------------------------------------------------------------------------


def test_cache_scope_carries_every_output_changing_setting(prompt_file: Path) -> None:
    captioner, _ = make("openai", prompt_file, extra_params={"seed": 1})
    scope = captioner.cache_scope(ProxyConfig(layer="L1", epoch=2))
    assert scope.call_type == "vlm"
    assert scope.provider == "openai"
    assert scope.api_path == "/chat/completions"
    assert scope.base_url == "https://api.example.com/v1"
    assert scope.namespace == f"vlm/{MODEL_ID}/L1@2"
    assert scope.params == {
        "prompt": PROMPT,
        "temperature": 0,
        "max_tokens": 150,
        "max_tokens_field": "max_tokens",
        "extra_params": {"seed": 1},
    }
    other = make("gemini", prompt_file)[0].cache_scope(NO_PROXY)
    assert other.api_path == f"/v1beta/models/{MODEL_ID}:generateContent"
    assert other.namespace == f"vlm/{MODEL_ID}"


def test_cache_scope_never_holds_the_secret(prompt_file: Path) -> None:
    for provider in PROVIDERS:
        scope = make(provider, prompt_file)[0].cache_scope(NO_PROXY)
        assert KEY_VALUE not in repr(scope)
        assert KEY_VAR not in repr(scope)


# --- caching decorator -----------------------------------------------------------------------------


def make_cached(
    provider: str,
    prompt_file: Path,
    cache: DiskCache,
    *,
    mode: CacheMode = CacheMode.READ_WRITE,
    body: dict[str, Any] | None = None,
    repeat_index: int | None = None,
    **config: Any,
) -> tuple[CachingCaptioner, Any, FakeHttp]:
    inner, http = make(provider, prompt_file, body, **config)
    cached = CachingCaptioner(
        inner,
        cache,
        mode=mode,
        scope=inner.cache_scope(NO_PROXY),
        repeat_index=repeat_index,
        read_call=inner.read_call,
    )
    return cached, inner, http


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a_hit_is_served_without_a_call(provider: str, prompt_file: Path, cache: DiskCache) -> None:
    cached, _, http = make_cached(provider, prompt_file, cache)
    first = cached.caption(IMAGE)
    assert len(http.sent) == 1
    again = cached.caption(IMAGE)
    assert len(http.sent) == 1
    assert (again.text, again.truncated, again.refused) == (first.text, first.truncated, first.refused)
    assert again.record is None  # served locally: no call, no timing
    assert (again.input_tokens, again.output_tokens, again.image_tokens) == (
        first.input_tokens,
        first.output_tokens,
        first.image_tokens,
    )
    assert first.input_tokens is not None
    assert isinstance(cached, Captioner)
    assert cached.id == MODEL_ID


def test_a_miss_returns_the_live_caption(prompt_file: Path, cache: DiskCache) -> None:
    cached, _, _ = make_cached("gemini", prompt_file, cache)
    live = cached.caption(IMAGE)
    assert live.record is not None
    assert live.output_tokens == 70


def test_the_entry_holds_usage_model_id_and_the_caption(prompt_file: Path, cache: DiskCache) -> None:
    cached, _inner, _ = make_cached("openai", prompt_file, cache)
    cached.caption(IMAGE)
    (stats,) = cache.stats()
    assert stats.namespace == f"vlm/{MODEL_ID}"
    assert stats.entries == 1
    ((namespace, key),) = cache.all_keys()
    entry = cache.get_many(namespace, [key])[key]
    assert entry["response"] == {
        "text": CAPTION,
        "truncated": False,
        "stop_reason": "stop",
        "input_tokens": 1200,
        "output_tokens": 40,
        "image_tokens": 1100,
    }
    assert entry["model_id_returned"] == "gpt-returned-2026"
    assert entry["batch"]["batch_size"] == 1
    assert entry["batch"]["usage"]["completion_tokens"] == 40
    assert entry["usage"]["completion_tokens"] == 40
    request = entry["request"]
    assert request["inputs"]["image_sha512"] == hashlib.sha512(IMAGE).hexdigest()
    assert request["params"]["prompt"] == PROMPT
    assert IMAGE_B64 not in str(request)
    assert "repeat_index" not in str(request)


def test_a_truncated_caption_is_cached_and_stays_truncated(prompt_file: Path, cache: DiskCache) -> None:
    body = reply("openai", "A red chair with", stop="length")
    cached, _, http = make_cached("openai", prompt_file, cache, body=body)
    cached.caption(IMAGE)
    again = cached.caption(IMAGE)
    assert len(http.sent) == 1
    assert again.truncated and not again.refused
    assert again.text == "A red chair with"
    assert again.stop_reason == "length"


@pytest.mark.parametrize(("provider", "stop"), REFUSAL_STOPS[:3])
def test_a_refusal_is_returned_and_never_stored(provider: str, stop: str, prompt_file: Path, cache: DiskCache) -> None:
    for mode in (CacheMode.READ_WRITE, CacheMode.WRITE_ONLY):
        cached, _, http = make_cached(provider, prompt_file, cache, mode=mode, body=reply(provider, None, stop=stop))
        first = cached.caption(IMAGE)
        second = cached.caption(IMAGE)
        assert first.refused and second.refused
        assert first.stop_reason == stop
        assert len(http.sent) == 2  # nothing was stored, so nothing was served
        assert cache.stats() == []


def test_an_empty_caption_refusal_is_never_stored(prompt_file: Path, cache: DiskCache) -> None:
    cached, _, http = make_cached("anthropic", prompt_file, cache, body=anthropic_reply("  "))
    assert cached.caption(IMAGE).refused
    assert cached.caption(IMAGE).refused
    assert len(http.sent) == 2
    assert cache.stats() == []


def test_a_failure_is_never_stored_and_propagates(prompt_file: Path, cache: DiskCache) -> None:
    for body, code in (
        (reply("gemini", None, stop="MAX_TOKENS"), "empty_output"),
        ({"candidates": []}, "invalid_response"),
    ):
        cached, _, _ = make_cached("gemini", prompt_file, cache, body=body)
        with pytest.raises(ProviderError) as info:
            cached.caption(IMAGE)
        assert info.value.error_code == code
        assert cache.stats() == []


def test_a_cache_hit_after_a_refusal_is_a_live_call(prompt_file: Path, cache: DiskCache) -> None:
    refused, _, _ = make_cached("openai", prompt_file, cache, body=reply("openai", None, stop="content_filter"))
    refused.caption(IMAGE)
    ok, _, http = make_cached("openai", prompt_file, cache)
    assert ok.caption(IMAGE).text == CAPTION
    assert len(http.sent) == 1


def test_repeat_index_is_part_of_the_key_for_variability_calls(prompt_file: Path, cache: DiskCache) -> None:
    keys: set[str] = set()
    for repeat in (0, 1, 2):
        cached, _, http = make_cached(
            "openai", prompt_file, cache, mode=CacheMode.WRITE_ONLY, repeat_index=repeat
        )
        cached.caption(IMAGE)
        assert len(http.sent) == 1
        keys = {key for _, key in cache.all_keys()}
        assert len(keys) == repeat + 1  # INSERT OR REPLACE kept every repeat
    plain, _, _ = make_cached("openai", prompt_file, cache, mode=CacheMode.WRITE_ONLY)
    plain.caption(IMAGE)
    assert len(cache.all_keys()) == 4  # no repeat_index differs from repeat 0
    ((namespace, key),) = [pair for pair in cache.all_keys() if pair[1] not in keys]
    assert "repeat_index" not in str(cache.get_many(namespace, [key])[key]["request"])


def test_a_repeat_hits_only_its_own_entry(prompt_file: Path, cache: DiskCache) -> None:
    first, _, http0 = make_cached("openai", prompt_file, cache, repeat_index=0)
    first.caption(IMAGE)
    first.caption(IMAGE)
    assert len(http0.sent) == 1
    second, _, http1 = make_cached("openai", prompt_file, cache, repeat_index=1)
    second.caption(IMAGE)
    assert len(http1.sent) == 1


def test_write_only_never_reads(prompt_file: Path, cache: DiskCache) -> None:
    cached, _, http = make_cached("openai", prompt_file, cache, mode=CacheMode.WRITE_ONLY)
    cached.caption(IMAGE)
    cached.caption(IMAGE)
    assert len(http.sent) == 2
    assert len(cache.all_keys()) == 1


def test_read_only_serves_hits_and_raises_on_a_miss_without_calling(prompt_file: Path, cache: DiskCache) -> None:
    writer, _, _ = make_cached("openai", prompt_file, cache)
    writer.caption(IMAGE)
    reader, _, http = make_cached("openai", prompt_file, cache, mode=CacheMode.READ_ONLY)
    assert reader.caption(IMAGE).text == CAPTION
    with pytest.raises(CacheMissError):
        reader.caption(b"another image")
    assert http.sent == []


def test_the_key_depends_on_the_image_the_prompt_and_the_settings(
    prompt_file: Path, tmp_path: Path, cache: DiskCache
) -> None:
    cached, _, _ = make_cached("openai", prompt_file, cache)
    cached.caption(IMAGE)
    cached.caption(b"another image")
    other_prompt = tmp_path / "prompt2.txt"
    other_prompt.write_text(PROMPT + " Changed.", encoding="utf-8")
    changed_prompt, _, _ = make_cached("openai", other_prompt, cache)
    changed_prompt.caption(IMAGE)
    changed_temp, _, _ = make_cached("openai", prompt_file, cache, temperature=0.2)
    changed_temp.caption(IMAGE)
    changed_tokens, _, _ = make_cached("openai", prompt_file, cache, max_tokens=300)
    changed_tokens.caption(IMAGE)
    changed_extra, _, _ = make_cached("openai", prompt_file, cache, extra_params={"seed": 3})
    changed_extra.caption(IMAGE)
    assert len(cache.all_keys()) == 6


def test_the_decorator_without_a_reader_stores_null_metadata(prompt_file: Path, cache: DiskCache) -> None:
    inner, _ = make("openai", prompt_file)
    cached = CachingCaptioner(
        inner, cache, mode=CacheMode.READ_WRITE, scope=inner.cache_scope(NO_PROXY)
    )
    cached.caption(IMAGE)
    ((namespace, key),) = cache.all_keys()
    entry = cache.get_many(namespace, [key])[key]
    assert entry["model_id_returned"] is None
    assert entry["usage"] is None


def test_the_decorator_rejects_a_scope_of_another_call_type(prompt_file: Path, cache: DiskCache) -> None:
    inner, _ = make("openai", prompt_file)
    scope = inner.cache_scope(NO_PROXY)
    rerank_scope = CacheScope("rerank", "openai", None, None, MODEL_ID, {})
    with pytest.raises(ValueError, match="vlm"):
        CachingCaptioner(inner, cache, mode=CacheMode.READ_WRITE, scope=rerank_scope)
    with pytest.raises(ValueError, match="repeat_index"):
        CachingCaptioner(inner, cache, mode=CacheMode.READ_WRITE, scope=scope, repeat_index=-1)


def test_caption_dataclass_is_frozen() -> None:
    caption = Caption("x", False, False, "stop")
    with pytest.raises(AttributeError):
        caption.text = "y"  # type: ignore[misc]


@pytest.mark.parametrize("candidate", [
    {"content": None, "finishReason": "SAFETY"},
    {"content": {"role": "model", "parts": None}, "finishReason": "SAFETY"},
])
def test_gemini_null_content_or_parts_read_as_empty_defaults(candidate: dict[str, Any], prompt_file: Path) -> None:
    safety, _ = make("gemini", prompt_file, gemini_reply(candidate=candidate))
    assert safety.caption(IMAGE).refused
    limit = {**candidate, "finishReason": "MAX_TOKENS"}
    capped, _ = make("gemini", prompt_file, gemini_reply(candidate=limit))
    with pytest.raises(ProviderError) as info:
        capped.caption(IMAGE)
    assert info.value.error_code == "empty_output"


def test_loaded_frozen_config_gives_the_same_body_and_key_as_a_plain_one(
    prompt_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VLM_API_KEY", "fake-key")
    monkeypatch.setenv("COHERE_API_KEY", "fake-key")
    extra = {"reasoning": {"effort": "low", "stops": ["a", "b"]}, "seed": 7}
    raw = yaml.safe_load(FIXTURE_CONFIG.read_text(encoding="utf-8"))
    raw["models"]["vlm"]["extra_params"] = copy.deepcopy(extra)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    loaded = dataclasses.replace(
        load_config(path).models.vlm, provider="openai", base_url=BASE_URLS["openai"], prompt_file=prompt_file
    )
    assert not isinstance(loaded.extra_params, dict)  # frozen
    frozen_http = FakeHttp(lambda p: reply("openai"))
    frozen_cap = make_captioner(loaded, frozen_http, timeout_s=TIMEOUT_S)
    plain_http = FakeHttp(lambda p: reply("openai"))
    plain = dataclasses.replace(loaded, extra_params=extra)
    plain_cap = make_captioner(plain, plain_http, timeout_s=TIMEOUT_S)
    frozen_cap.caption(IMAGE)
    plain_cap.caption(IMAGE)
    assert frozen_http.sent[0].payload == plain_http.sent[0].payload
    assert frozen_http.sent[0].payload["reasoning"] == {"effort": "low", "stops": ["a", "b"]}
    inputs = {"image_sha512": "ab"}
    frozen_scope = frozen_cap.cache_scope(NO_PROXY)
    plain_scope = plain_cap.cache_scope(NO_PROXY)
    assert cache_key(frozen_scope.request(inputs)) == cache_key(plain_scope.request(inputs))
