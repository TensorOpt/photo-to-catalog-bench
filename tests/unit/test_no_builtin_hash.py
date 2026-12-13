"""Lint: the built-in ``hash`` is never used (DESIGN.md §3, §9.4).

It is salted per process, so any use (call, alias, ``key=hash``, ``builtins.hash``) can make two runs
differ. The checker flags every load of the name ``hash`` and every import of it from ``builtins``.
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _is_hash_use(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "hash" and isinstance(node.ctx, ast.Load)
    if isinstance(node, ast.Attribute):
        return node.attr == "hash" and isinstance(node.value, ast.Name) and node.value.id == "builtins"
    if isinstance(node, ast.ImportFrom):
        return node.module == "builtins" and any(alias.name == "hash" for alias in node.names)
    return False


def builtin_hash_uses(source: str) -> list[int]:
    """Return the line numbers of every use of the built-in ``hash`` in ``source``."""
    return sorted(node.lineno for node in ast.walk(ast.parse(source)) if _is_hash_use(node))


@pytest.mark.parametrize(
    "snippet",
    [
        "x = hash('a')",
        "h = hash\nh('a')",
        "sorted(items, key=hash)",
        "import builtins\nbuiltins.hash('a')",
        "from builtins import hash",
        "from builtins import hash as h",
        "from builtins import len, hash as h",
        "fns = [hash, len]",
        "def f(fn=hash):\n    return fn",
    ],
)
def test_checker_flags_every_use_of_builtin_hash(snippet: str) -> None:
    assert builtin_hash_uses(snippet) != []


@pytest.mark.parametrize(
    "snippet",
    [
        "import hashlib, imagehash\nhashlib.sha256(b'')\nimagehash.phash(i)",
        "hash_value = 1\nprint(hash_value)",
        "obj.hash = 1\nobj.hash",
        "def hash(x):\n    return x",
        "hash = 3",
        "from hashlib import sha256",
        "from os import hash",
        "__hash__ = None\nx.__hash__()",
    ],
)
def test_checker_ignores_lookalikes(snippet: str) -> None:
    assert builtin_hash_uses(snippet) == []


def test_no_module_uses_builtin_hash() -> None:
    offenders = [
        f"{path.relative_to(ROOT)}:{line}"
        for directory in ("benchmark", "scripts", "tests")
        for path in sorted((ROOT / directory).rglob("*.py"))
        for line in builtin_hash_uses(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []
