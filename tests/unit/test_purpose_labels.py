"""Every ``derive_rng`` purpose label in the code is in the one list of DESIGN.md §3 (v2.8.61).

The list is parsed from ``DESIGN.md`` (its one home); the labels in use are read from the source with ``ast``: the
literal or named constant passed as the first part of a ``derive_rng`` call, and the same at every call of a helper that
forwards one of its parameters there (such as ``_shuffled`` of ``benchmark.pipelines``).
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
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


def _callee(call: ast.Call) -> str | None:
    func = call.func
    return func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None


def _visible_constants(tree: ast.Module, constants: dict[str, dict[str, str]], own: dict[str, str]) -> dict[str, str]:
    """The string constants a module can name: its own and those it imports from another scanned module."""
    found: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module in constants:
            found.update({(a.asname or a.name): constants[node.module][a.name] for a in node.names if a.name in constants[node.module]})
    return {**found, **own}


def _calls(node: ast.AST, function: str | None = None, params: frozenset[str] = frozenset()) -> Iterator[tuple[ast.Call, str | None, frozenset[str]]]:
    """Every call with the name and the parameters of its innermost enclosing function."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield from _calls(child, child.name, frozenset(a.arg for a in [*child.args.args, *child.args.kwonlyargs]))
            continue
        if isinstance(child, ast.Call):
            yield child, function, params
        yield from _calls(child, function, params)


def _parameter_names(trees: dict[str, ast.Module]) -> dict[str, list[str]]:
    """Function name -> its parameter names in order, without ``self`` and ``cls``."""
    return {
        node.name: [a.arg for a in [*node.args.args, *node.args.kwonlyargs] if a.arg not in ("self", "cls")]
        for tree in trees.values()
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _label_argument(call: ast.Call, forwarded: dict[str, str], names: dict[str, list[str]]) -> ast.expr | None:
    """The expression a call passes as a purpose label: derive_rng's second argument, or a forwarding helper's parameter."""
    if _is_derive_rng(call):
        return call.args[1] if len(call.args) >= 2 else None
    callee = _callee(call)
    if callee not in forwarded:
        return None
    parameter = forwarded[callee]
    for keyword in call.keywords:
        if keyword.arg == parameter:
            return keyword.value
    position = names[callee].index(parameter)
    return call.args[position] if position < len(call.args) else None


def labels_in_use(sources: dict[str, str]) -> dict[str, set[str]]:
    """Label -> the modules that use it, over ``{module name: source}``.

    A label is the argument after the seed of ``derive_rng``, or the argument passed for a helper's parameter that the
    helper forwards there (found to a fixed point, so chains of helpers count; per function, not per name). Every label
    must be a string literal or a string constant of the calling module (its own or imported); anything else fails.
    """
    trees = {module: ast.parse(source) for module, source in sources.items()}
    constants = {module: _string_constants(tree) for module, tree in trees.items()}
    names = _parameter_names(trees)
    forwarded: dict[str, str] = {}  # helper -> the parameter it passes on as a label
    changed = True
    while changed:
        changed = False
        for tree in trees.values():
            for call, function, params in _calls(tree):
                label = _label_argument(call, forwarded, names)
                if isinstance(label, ast.Name) and label.id in params and function is not None and function not in forwarded:
                    forwarded[function] = label.id
                    changed = True
    used: dict[str, set[str]] = {}
    for module, tree in trees.items():
        visible = _visible_constants(tree, constants, constants[module])
        for call, _, params in _calls(tree):
            label = _label_argument(call, forwarded, names)
            if label is None or (isinstance(label, ast.Name) and label.id in params):
                continue  # no label argument, or a parameter that the function forwards (its callers are checked)
            if isinstance(label, ast.Constant) and isinstance(label.value, str):
                used.setdefault(label.value, set()).add(module)
            elif isinstance(label, ast.Name) and label.id in visible:
                used.setdefault(visible[label.id], set()).add(module)
            else:
                pytest.fail(f"{module}: the purpose label ({ast.unparse(label)}) is neither a string, a module constant nor a forwarded parameter")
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
        "benchmark.y": 'PURPOSE_NEW = "also_missing"\nOK_PURPOSE = "render"\ndef h(seed):\n    return derive_rng(seed, PURPOSE_NEW)\n',
        "benchmark.z": 'P = "named_missing"\ndef f(seed):\n    return derive_rng(seed, P)\n',
    }
    assert unlisted(labels_in_use(sources), ["render", "spin_*"]) == ["also_missing", "named_missing", "not_in_the_list"]


def test_a_label_passed_through_a_helper_is_checked_at_the_call() -> None:
    helper = "def _shuffled(seed, purpose, query_id, items):\n    return derive_rng(seed, purpose, query_id)\n"
    sources = {
        "benchmark.p": helper + 'ORDER_LABEL = "unlisted_order"\nGOOD = "render"\n'
        '_shuffled(1, "bogus_label", "q", [])\n_shuffled(1, ORDER_LABEL, "q", [])\n_shuffled(1, GOOD, "q", [])\n'
        '_shuffled(seed=1, purpose="kw_bogus", query_id="q", items=[])\n',
        "benchmark.q": 'def outer(seed, kind):\n    return _shuffled(seed, kind, "q", [])\nouter(1, "chained_bogus")\n',
    }
    assert unlisted(labels_in_use(sources), ["render"]) == ["bogus_label", "chained_bogus", "kw_bogus", "unlisted_order"]


def test_constants_are_resolved_per_module() -> None:
    sources = {
        "benchmark.a": 'LABEL = "render"\nderive_rng(1, LABEL)\n',
        "benchmark.b": 'LABEL = "other_unlisted"\nderive_rng(1, LABEL)\n',
    }
    assert unlisted(labels_in_use(sources), ["render"]) == ["other_unlisted"]


def test_a_parameter_is_forwarded_per_function_not_per_name() -> None:
    sources = {"benchmark.a": 'def f(seed, purpose):\n    return derive_rng(seed, purpose)\ndef g(seed, purpose):\n    return derive_rng(seed, purpose)\n'
               'def k(purpose):\n    return purpose\nk("not_a_label")\n'}
    assert labels_in_use(sources) == {}


def test_a_label_that_cannot_be_resolved_fails_the_scan() -> None:
    with pytest.raises(pytest.fail.Exception, match="neither a string"):
        labels_in_use({"benchmark.x": "def f(seed):\n    return derive_rng(seed, make_label())\n"})
