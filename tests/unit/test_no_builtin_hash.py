"""Lint: the built-in ``hash()`` is never called (DESIGN.md §3, §9.4)."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _builtin_hash_calls(source: str) -> list[int]:
    return [
        node.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "hash"
    ]


def test_detector_flags_builtin_hash_only() -> None:
    assert _builtin_hash_calls("x = hash('a')") == [1]
    assert _builtin_hash_calls("import hashlib, imagehash\nhashlib.sha256(b'')\nimagehash.phash(i)") == []


def test_no_module_calls_builtin_hash() -> None:
    offenders = [
        f"{path.relative_to(ROOT)}:{line}"
        for directory in ("benchmark", "scripts")
        for path in sorted((ROOT / directory).rglob("*.py"))
        for line in _builtin_hash_calls(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []
