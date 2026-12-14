"""Every ``derive_rng`` purpose label in the code is in the one list of DESIGN.md §3 (v2.8.61).

The list is parsed from ``DESIGN.md`` (its one home); the labels in use are read from the source with ``ast``: the
literal or named constant passed as the first part of a ``derive_rng`` call, and every module constant named ``*PURPOSE*``
(the labels that reach ``derive_rng`` through a parameter, such as the shuffles of ``benchmark.pipelines``).
"""

from __future__ import annotations

import ast
import re
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_LIST_START = "**Purpose labels**"
_LABEL = re.compile(r"[a-z][a-z_]*\*?")


def listed_labels(design_text: str) -> list[str]:
    """The backticked labels (``name`` or the pattern ``prefix_*``) of the paragraph that starts ``**Purpose labels**``."""
    start = design_text.index(_LIST_START)
    paragraph = design_text[start : design_text.index("\n\n", start)]
    return [token for token in re.findall(r"`([^`]+)`", paragraph) if _LABEL.fullmatch(token)]


def _string_constants(tree: ast.Module) -> dict[str, str]:
    found: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            found.update({target.id: node.value.value for target in node.targets if isinstance(target, ast.Name)})
    return found


def _is_derive_rng(call: ast.Call) -> bool:
    func = call.func
    return (isinstance(func, ast.Name) and func.id == "derive_rng") or (isinstance(func, ast.Attribute) and func.attr == "derive_rng")


def labels_in_use(sources: dict[str, str]) -> dict[str, set[str]]:
    """Label -> the modules that use it, over ``{module name: source}``; a named label that cannot be resolved fails."""
    trees = {module: ast.parse(source) for module, source in sources.items()}
    constants = {module: _string_constants(tree) for module, tree in trees.items()}
    everywhere = {name: value for table in constants.values() for name, value in table.items()}
    used: dict[str, set[str]] = {}
    for module, tree in trees.items():
        for name, value in constants[module].items():
            if "PURPOSE" in name:
                used.setdefault(value, set()).add(module)
        parameters = {arg.arg for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for arg in node.args.args}
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and _is_derive_rng(node) and len(node.args) >= 2):
                continue
            label = node.args[1]
            if isinstance(label, ast.Constant) and isinstance(label.value, str):
                used.setdefault(label.value, set()).add(module)
            elif isinstance(label, ast.Name) and label.id in parameters:
                continue  # a helper's ``purpose`` parameter: the callers' *PURPOSE* constants are collected above
            elif isinstance(label, ast.Name) and label.id in everywhere:
                used.setdefault(everywhere[label.id], set()).add(module)
            else:
                pytest.fail(f"{module}: the purpose label of derive_rng ({ast.unparse(label)}) is neither a string, a module constant nor a parameter")
    return used


def unlisted(used: dict[str, set[str]], listed: list[str]) -> list[str]:
    return sorted(label for label in used if not any(fnmatchcase(label, pattern) for pattern in listed))


def _real_sources() -> dict[str, str]:
    return {
        ".".join(path.relative_to(_ROOT).with_suffix("").parts): path.read_text(encoding="utf-8")
        for directory in ("benchmark", "scripts")
        for path in sorted((_ROOT / directory).rglob("*.py"))
    }


def test_the_design_list_is_parsed() -> None:
    listed = listed_labels((_ROOT / "DESIGN.md").read_text(encoding="utf-8"))
    assert {"render", "spin_*", "query_order", "http_backoff", "verify_cross_modal_*", "verify_rerank_*"} <= set(listed)
    assert "bench cache verify" not in listed and len(listed) == len(set(listed))


def test_every_label_in_the_code_is_in_the_design_list() -> None:
    used = labels_in_use(_real_sources())
    assert {"render", "query_order", "pipeline_order", "http_backoff", "cache_verify_sample", "verify_rerank_subset"} <= set(used)  # not vacuous
    listed = listed_labels((_ROOT / "DESIGN.md").read_text(encoding="utf-8"))
    assert unlisted(used, listed) == [], "a derive_rng label not listed in DESIGN.md section 3 (Purpose labels) is a bug"


def test_every_listed_label_is_used_in_the_code() -> None:
    used = labels_in_use(_real_sources())
    listed = listed_labels((_ROOT / "DESIGN.md").read_text(encoding="utf-8"))
    assert [pattern for pattern in listed if not any(fnmatchcase(label, pattern) for label in used)] == []


def test_a_planted_label_is_found() -> None:
    sources = {
        "benchmark.x": 'from benchmark.common.determinism import derive_rng\nderive_rng(1, "not_in_the_list", "a")\n',
        "benchmark.y": 'PURPOSE_NEW = "also_missing"\nOK_PURPOSE = "render"\n',
        "benchmark.z": 'P = "named_missing"\ndef f(seed):\n    return derive_rng(seed, P)\n',
        "benchmark.w": 'def g(seed, purpose):\n    return derive_rng(seed, purpose)\n',
    }
    used = labels_in_use(sources)
    assert unlisted(used, ["render", "spin_*"]) == ["also_missing", "named_missing", "not_in_the_list"]


def test_a_label_that_cannot_be_resolved_fails_the_scan() -> None:
    with pytest.raises(pytest.fail.Exception, match="neither a string"):
        labels_in_use({"benchmark.x": "def f(seed):\n    return derive_rng(seed, make_label())\n"})
