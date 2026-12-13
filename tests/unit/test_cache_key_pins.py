"""Pinned cache keys, one per connector type (DESIGN.md §5.9, §10.3).

The keys below were computed on the code before the one-builder refactor; a change to any of them
means every stored entry of that call type would be orphaned. Update a pin only with a deliberate
``CACHE_FORMAT`` or parameter change.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from benchmark.common.cache import cache_key
from tests.unit.test_cohere_connectors import KEY_VAR as COHERE_KEY_VAR
from tests.unit.test_cohere_connectors import NO_PROXY, make_embedder, make_reranker
from tests.unit.test_vlm_connectors import IMAGE, PROMPT, make

PINNED_KEYS = {
    "embed_text": "6bfa26f2d77c59d58c02bf18bc4e10d2fcfc15440e081e98e391652bacdb472831eeaefc08d478c864ddc6b9cce91e42b5733ee9ce38725f0a07c4c5a407f0fc",
    "embed_image": "ef174e02dea6c762f9a9d4ea473598d104b85f67265d59e61c925997fceda509e01e20b7c4aa5a818efacce2861dff832641dce8390088835f9c0890ec959197",
    "rerank": "7d6ff833e24330770a3a2d1efdc0c1ea285807dadc4112dba3a8fd5f6f4474e6138aba9578719c0ff105a9b9d22bf63b32216a1cf1b6c13d57693e2161ed5d18",
    "openai": "d53df7f46d8351fe2d2e1b361d9ac44dfdc9e7c5e6f387aa3a881310580de6b70546df8f11cc1f9e85381c98fb08393571723e60657446ab1cb3e24430c773f8",
    "anthropic": "e7a8c14cde1c43a10e7a3e11991734eb3caf475576de2305c0b364cf7c30b1017143d55b72f54cdb4ff4f95ac6abe4d1a464303d8b1307d7ad1992f5880b790f",
    "gemini": "03e265da3f71895ac82c5dbba8589705671fed5ff41e17e82dc9d1a11bb78f275a73175988a46e8ddfdd05c89776f29cc729159ffb42988c95698732a1308c20",
}


@pytest.fixture(autouse=True)
def api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(COHERE_KEY_VAR, "k")
    monkeypatch.setenv("TEST_VLM_KEY", "k")


def test_embed_text_key_is_pinned() -> None:
    embedder, _ = make_embedder()
    request = embedder.cache_scope("embed_text", NO_PROXY).request({"text": "red chair"}, {"input_type": "document"})
    assert cache_key(request) == PINNED_KEYS["embed_text"]


def test_embed_image_key_is_pinned() -> None:
    embedder, _ = make_embedder()
    request = embedder.cache_scope("embed_image", NO_PROXY).request(
        {"image_sha512": hashlib.sha512(b"img").hexdigest()}, {"input_type": "query"}
    )
    assert cache_key(request) == PINNED_KEYS["embed_image"]


def test_rerank_key_is_pinned() -> None:
    reranker, _ = make_reranker()
    request = reranker.cache_scope(NO_PROXY).request({"query": "q", "document": "d"})
    assert cache_key(request) == PINNED_KEYS["rerank"]


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_vlm_keys_are_pinned(provider: str, tmp_path: Path) -> None:
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(PROMPT, encoding="utf-8")
    captioner, _ = make(provider, prompt_file)
    request = captioner.cache_scope(NO_PROXY).request({"image_sha512": hashlib.sha512(IMAGE).hexdigest()})
    assert cache_key(request) == PINNED_KEYS[provider]
