"""Lint: the built-in ``hash`` is never used (DESIGN.md §3, §9.4).

It is salted per process, so any use (call, alias, ``key=hash``, ``builtins.hash``) can make two runs
differ. The checker flags every load of the name ``hash`` and every import of it from ``builtins``.
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _builtins_names(tree: ast.AST) -> set[str]:
    """Names bound to the ``builtins`` module: ``builtins``, ``__builtins__``, ``import builtins as x``."""
    names = {"builtins", "__builtins__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.asname for alias in node.names if alias.name == "builtins" and alias.asname)
    return names


def _is_builtins_module(node: ast.AST, names: set[str]) -> bool:
    return isinstance(node, ast.Name) and node.id in names


def _is_hash_str(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value == "hash"


def _is_hash_use(node: ast.AST, names: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "hash" and isinstance(node.ctx, ast.Load)
    if isinstance(node, ast.Attribute):
        return node.attr == "hash" and _is_builtins_module(node.value, names)
    if isinstance(node, ast.ImportFrom):
        return node.module == "builtins" and any(alias.name == "hash" for alias in node.names)
    if isinstance(node, ast.Call):  # getattr(builtins, "hash")
        return (
            isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and _is_builtins_module(node.args[0], names)
            and _is_hash_str(node.args[1])
        )
    if isinstance(node, ast.Subscript) and _is_hash_str(node.slice):
        target = node.value  # builtins["hash"], builtins.__dict__["hash"] or vars(builtins)["hash"]
        if _is_builtins_module(target, names):
            return True
        if isinstance(target, ast.Attribute):
            return target.attr == "__dict__" and _is_builtins_module(target.value, names)
        return (
            isinstance(target, ast.Call)
            and isinstance(target.func, ast.Name)
            and target.func.id == "vars"
            and len(target.args) == 1
            and _is_builtins_module(target.args[0], names)
        )
    return False


def builtin_hash_uses(source: str) -> list[int]:
    """Return the line numbers of every use of the built-in ``hash`` in ``source``.

    Flagged: any load of the name ``hash`` (calls, aliases, ``key=hash``), the attribute ``hash`` on
    the builtins module under any of its names, ``getattr(<builtins>, "hash")``,
    ``<builtins>["hash"]``, ``<builtins>.__dict__["hash"]``, ``vars(<builtins>)["hash"]`` and ``from builtins import hash``.
    The check is deliberately conservative: a parameter or local variable named ``hash`` is flagged
    too (rename it); that costs nothing here and a shadowing check could miss real uses.
    """
    tree = ast.parse(source)
    names = _builtins_names(tree)
    return sorted(node.lineno for node in ast.walk(tree) if _is_hash_use(node, names))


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
        "import builtins as b\nb.hash('a')",
        "import builtins\ngetattr(builtins, 'hash')('a')",
        "import builtins as b\ngetattr(b, 'hash')",
        "__builtins__.hash('a')",
        "import builtins\nbuiltins.__dict__['hash']('a')",
        "import builtins as b\nvars(b)['hash']('a')",
        "vars(__builtins__)['hash']",
        "__builtins__['hash']('a')",
        "import builtins as b\nb['hash']",
        # Conservative: a parameter or local named ``hash`` is flagged too (see the docstring).
        "def f(hash):\n    return hash",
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
        "import os as b\nb.hash",
        "getattr(obj, 'hash')",
        "d['hash']",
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
