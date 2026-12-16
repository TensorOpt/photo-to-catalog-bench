"""Token counts of a VLM's raw usage object, per provider (DESIGN.md §5.2, §5.4).

The one home of the usage field names: the VLM connectors read the usage of a response through it, and
``bench analyze`` prices the raw usage of every call in ``calls_{ts}.jsonl`` through it (actual spend,
DESIGN.md §10.4), so the two can never disagree on what a provider bills.

The Anthropic field names are confirmed by real runs (docs/data-notes.md, item 9); those of OpenAI and Gemini
come from their documentation. OpenAI and Anthropic output counts already include
hidden reasoning; Gemini reports ``thoughtsTokenCount`` apart and bills it as output.

Standard library only (a leaf of ``benchmark.common``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

VLM_PROVIDERS = ("openai", "anthropic", "gemini")

#: Usage field billing a Cohere text embedding batch (``meta.billed_units``); also read by the verify commands.
TEXT_TOKEN_FIELD = "input_tokens"
#: The usage field billing a Cohere image embedding batch (confirmed, docs/data-notes.md, item 7).
IMAGE_TOKEN_FIELD = "image_tokens"
#: Usage field of an open-weight embedding batch: the synchronised GPU interval in seconds (DESIGN.md §4.6, §5.4).
GPU_SECONDS_FIELD = "gpu_seconds"
#: Seconds per hour: ``prices.yaml -> gpu.price_per_hour`` is per hour, GPU usage is in seconds.
SECONDS_PER_HOUR = 3600.0

_OPENAI_INPUT_TOKENS = "prompt_tokens"
_OPENAI_OUTPUT_TOKENS = "completion_tokens"
_OPENAI_IMAGE_TOKENS = ("prompt_tokens_details", "image_tokens")
_ANTHROPIC_INPUT_TOKENS = "input_tokens"
_ANTHROPIC_OUTPUT_TOKENS = "output_tokens"
_GEMINI_INPUT_TOKENS = "promptTokenCount"
_GEMINI_OUTPUT_TOKENS = "candidatesTokenCount"
_GEMINI_THOUGHT_TOKENS = "thoughtsTokenCount"
_GEMINI_DETAILS = "promptTokensDetails"
_GEMINI_IMAGE_MODALITY = "IMAGE"


def number(value: Any) -> float | None:
    """``value`` as a float if it is a JSON number (not a bool), else ``None``."""
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def walk(value: Mapping[str, Any], path: Sequence[str]) -> Mapping[str, Any] | None:
    """The mapping at ``path`` inside ``value``, or ``None`` if any step is missing or not a mapping."""
    node: Any = value
    for key in path:
        if not isinstance(node, Mapping) or key not in node:
            return None
        node = node[key]
    return node if isinstance(node, Mapping) else None


def _count(usage: Mapping[str, Any] | None, name: str) -> int | None:
    value = number(usage.get(name)) if usage is not None else None
    return None if value is None else int(value)


def vlm_tokens(provider: str, usage: Mapping[str, Any] | None) -> tuple[int | None, int | None, int | None]:
    """``(input, output, image)`` tokens of a VLM usage object; ``None`` where the provider reports none.

    Input and output are the total billed counts (DESIGN.md §5.2); the image count is informational and is
    already inside the input. ``ValueError`` for a provider other than :data:`VLM_PROVIDERS`.
    """
    if provider == "openai":
        details = walk(usage, _OPENAI_IMAGE_TOKENS[:-1]) if usage is not None else None
        return (
            _count(usage, _OPENAI_INPUT_TOKENS),
            _count(usage, _OPENAI_OUTPUT_TOKENS),
            _count(details, _OPENAI_IMAGE_TOKENS[-1]),
        )
    if provider == "anthropic":
        return _count(usage, _ANTHROPIC_INPUT_TOKENS), _count(usage, _ANTHROPIC_OUTPUT_TOKENS), None
    if provider == "gemini":
        candidates = _count(usage, _GEMINI_OUTPUT_TOKENS)
        thoughts = _count(usage, _GEMINI_THOUGHT_TOKENS)
        output = None if candidates is None and thoughts is None else (candidates or 0) + (thoughts or 0)
        image: int | None = None
        details = usage.get(_GEMINI_DETAILS) if usage is not None else None
        if isinstance(details, list):
            for entry in details:
                if isinstance(entry, Mapping) and entry.get("modality") == _GEMINI_IMAGE_MODALITY:
                    image = _count(entry, "tokenCount")
        return _count(usage, _GEMINI_INPUT_TOKENS), output, image
    raise ValueError(f"unknown VLM provider {provider!r}; expected one of {VLM_PROVIDERS}")
