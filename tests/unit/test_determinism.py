"""derive_rng and canonical_json (DESIGN.md §3)."""

import hashlib
import json
import os
import subprocess
import sys
from collections import ChainMap, UserDict
from types import MappingProxyType

import numpy as np
import pytest

from benchmark.common.determinism import canonical_json, derive_rng, freeze, thaw

_DRAW = (
    "from benchmark.common.determinism import derive_rng\n"
    "print(derive_rng(42, 'render', 'B0001').integers(0, 10**9, 5).tolist())\n"
)


def _draw_with_hashseed(hashseed: str) -> str:
    env = {**os.environ, "PYTHONHASHSEED": hashseed}
    proc = subprocess.run(
        [sys.executable, "-c", _DRAW], capture_output=True, text=True, check=True, env=env
    )
    return proc.stdout


def test_derive_rng_identical_across_hash_seeds() -> None:
    assert _draw_with_hashseed("1") == _draw_with_hashseed("2") == _draw_with_hashseed("random")


def test_derive_rng_same_inputs_same_stream() -> None:
    first = derive_rng(7, "a", "b").integers(0, 10**9, 8)
    second = derive_rng(7, "a", "b").integers(0, 10**9, 8)
    assert np.array_equal(first, second)


def test_derive_rng_different_parts_different_streams() -> None:
    base = derive_rng(7, "a", "b").integers(0, 10**9, 8)
    assert not np.array_equal(base, derive_rng(7, "a", "c").integers(0, 10**9, 8))
    assert not np.array_equal(base, derive_rng(8, "a", "b").integers(0, 10**9, 8))
    assert not np.array_equal(base, derive_rng(7, "b", "a").integers(0, 10**9, 8))


def _expected_generator(seed: int, *parts: str) -> np.random.Generator:
    """DESIGN.md §3, written out independently of the implementation."""
    text = f"{seed}:" + ":".join(parts)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    entropy = int.from_bytes(digest[:16], "big")
    return np.random.default_rng(np.random.SeedSequence(entropy))


@pytest.mark.parametrize(
    ("seed", "parts"),
    [(42, ("render", "B0001")), (7, ()), (0, ("spin", "Ünï")), (3, ("a",)), (3, ("a", ""))],
)
def test_derive_rng_follows_the_section_3_formula(seed: int, parts: tuple[str, ...]) -> None:
    actual = derive_rng(seed, *parts).integers(0, 2**62, 16, dtype=np.int64).tolist()
    expected = _expected_generator(seed, *parts).integers(0, 2**62, 16, dtype=np.int64).tolist()
    assert actual == expected


@pytest.mark.parametrize(
    ("seed", "parts", "expected"),
    [
        (42, ("render", "B0001"), [517239900, 592693342, 341303893]),
        (7, (), [237517488, 47808727, 395166593]),
        (0, ("spin", "Ünï"), [250397713, 940816583, 594688826]),
    ],
)
def test_derive_rng_golden_integers(seed: int, parts: tuple[str, ...], expected: list[int]) -> None:
    """Literal values, so a formula change is caught even if the test's own copy changes too."""
    assert derive_rng(seed, *parts).integers(0, 10**9, 3).tolist() == expected


def test_derive_rng_returns_generator() -> None:
    assert isinstance(derive_rng(1, "x"), np.random.Generator)


@pytest.mark.parametrize("seed", ["1", 1.0, None, True])
def test_derive_rng_rejects_non_int_seed(seed: object) -> None:
    with pytest.raises(TypeError):
        derive_rng(seed, "x")  # type: ignore[arg-type]


@pytest.mark.parametrize("part", [1, None, b"x", 1.5])
def test_derive_rng_rejects_non_str_part(part: object) -> None:
    with pytest.raises(TypeError):
        derive_rng(1, "ok", part)  # type: ignore[arg-type]


OBJ = {"b": [1, 2.5, None, True], "a": {"z": "é", "y": "日本"}, "c": "x"}


def test_canonical_json_matches_json_dumps() -> None:
    expected = json.dumps(
        OBJ, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    assert canonical_json(OBJ) == expected


def test_canonical_json_independent_of_key_order() -> None:
    assert canonical_json({"a": 1, "b": 2}) == canonical_json({"b": 2, "a": 1})


def test_canonical_json_keeps_non_ascii() -> None:
    assert canonical_json({"k": "é日"}) == '{"k":"é日"}'


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_canonical_json_rejects_non_finite(value: float) -> None:
    with pytest.raises(ValueError):
        canonical_json({"x": value})


def test_freeze_is_read_only_deep_and_thaw_restores_plain_data() -> None:
    plain = {"a": {"b": [1, {"c": [2]}]}, "d": None}
    frozen = freeze(plain)
    with pytest.raises(TypeError):
        frozen["a"]["b"] = 1
    assert isinstance(frozen["a"]["b"], tuple)
    thawed = thaw(frozen)
    assert thawed == plain
    assert type(thawed["a"]) is dict and type(thawed["a"]["b"]) is list
    thawed["a"]["b"].append(3)  # a fresh copy: the frozen value is unaffected
    assert thaw(frozen) == plain


def test_canonical_json_of_thawed_equals_that_of_plain() -> None:
    plain = {"z": {"y": [1, 2], "x": "é"}, "a": 1.5}
    assert canonical_json(thaw(freeze(plain))) == canonical_json(plain)


def test_canonical_json_rejects_every_mapping_that_is_not_a_dict() -> None:
    for obj in (MappingProxyType({"a": 1}), ChainMap({"a": 1}), UserDict({"a": 1})):
        with pytest.raises(TypeError):
            canonical_json(obj)
    assert canonical_json(thaw(MappingProxyType({"a": 1}))) == '{"a":1}'
