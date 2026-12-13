"""Seeded randomness and canonical JSON (DESIGN.md §3).

``derive_rng`` and ``canonical_json`` are the only implementations of these two rules. Leaf module:
standard library and numpy only.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np


def derive_rng(seed: int, *parts: str) -> np.random.Generator:
    """Return a generator seeded from ``seed`` and the purpose ``parts`` (DESIGN.md §3).

    SHA-256 of ``f"{seed}:" + ":".join(parts)`` (UTF-8), first 16 bytes as a big-endian unsigned
    integer, passed to ``numpy.random.SeedSequence``. The built-in ``hash()`` is never used: it is
    salted per process. Pass a fixed purpose label as the first part, and sort candidates by their
    fixed key before drawing.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    for part in parts:
        if not isinstance(part, str):
            raise TypeError(f"parts must be str, got {type(part).__name__}")
    digest = hashlib.sha256(f"{seed}:{':'.join(parts)}".encode()).digest()
    entropy = int.from_bytes(digest[:16], "big")
    return np.random.default_rng(np.random.SeedSequence(entropy))


def canonical_json(obj: Any) -> str:
    """Serialise ``obj`` to canonical JSON (DESIGN.md §3); callers encode it as UTF-8.

    Raises ``ValueError`` on NaN or infinity.
    """
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=_frozen_mapping,
    )


def _frozen_mapping(obj: Any) -> dict[Any, Any]:
    """``json`` hook: a read-only mapping serialises as the dict it wraps; anything else is an error."""
    if isinstance(obj, Mapping):
        return dict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def freeze(obj: Any) -> Any:
    """Read-only deep copy: mappings become ``MappingProxyType``, lists and tuples become tuples.

    ``copy.deepcopy`` rejects a ``MappingProxyType``; ``thaw`` is the way back to plain data.
    """
    if isinstance(obj, Mapping):
        return MappingProxyType({key: freeze(value) for key, value in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(freeze(item) for item in obj)
    return obj


def thaw(obj: Any) -> Any:
    """Fresh plain data from ``freeze`` output: mappings become dicts, sequences become lists."""
    if isinstance(obj, Mapping):
        return {key: thaw(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [thaw(item) for item in obj]
    return obj
