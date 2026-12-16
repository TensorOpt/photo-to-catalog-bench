"""Layering check (DESIGN.md §10.1): benchmark.common imports nothing else from benchmark.

Each common module is imported in a FRESH interpreter, and that interpreter's ``sys.modules`` is
inspected for any ``benchmark.*`` key outside ``benchmark.common``. A fresh subprocess is the robust
probe: importing in-process would see modules other tests already pulled in.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

_COMMON_MODULES = (
    "benchmark.common",
    "benchmark.common.cache",
    "benchmark.common.determinism",
    "benchmark.common.exit_codes",
    "benchmark.common.logging_setup",
    "benchmark.common.models",
    "benchmark.common.protocols",
    "benchmark.common.ranking",
    "benchmark.common.timestamps",
)

# Import ``module``, then print every benchmark.* sys.modules key outside benchmark.common.
_PROBE = (
    "import importlib, sys\n"
    "importlib.import_module({module!r})\n"
    "print('\\n'.join(k for k in sys.modules\n"
    "                 if (k == 'benchmark' or k.startswith('benchmark.'))\n"
    "                 and k != 'benchmark'\n"
    "                 and not (k == 'benchmark.common' or k.startswith('benchmark.common.'))))\n"
)


def _outside_modules_after_importing(module: str) -> set[str]:
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE.format(module=module)],
        capture_output=True,
        text=True,
        check=True,
    )
    return {line for line in proc.stdout.splitlines() if line}


@pytest.mark.parametrize("module", _COMMON_MODULES)
def test_common_module_imports_nothing_outside_common(module: str) -> None:
    pulled = _outside_modules_after_importing(module)
    assert pulled == set(), (
        f"{module} pulled in modules outside benchmark.common at import time: {sorted(pulled)}"
    )


def test_config_imports_no_providers_or_datasets() -> None:
    """The config loader sits above benchmark.common only (DESIGN.md §9.2)."""
    pulled = _outside_modules_after_importing("benchmark.config")
    assert pulled == {"benchmark.config"}, (
        f"benchmark.config pulled in modules beyond itself: {sorted(pulled - {'benchmark.config'})}"
    )


def test_io_csv_imports_only_common_and_config() -> None:
    """The writers sit above benchmark.common and benchmark.config only (DESIGN.md §9.2)."""
    pulled = _outside_modules_after_importing("benchmark.io_csv")
    assert pulled == {"benchmark.io_csv", "benchmark.config"}, (
        f"benchmark.io_csv pulled in unexpected modules: {sorted(pulled)}"
    )


# ---------------------------------------------------------------------------------------------
# Static layering rules (DESIGN.md §9.2, §5.7). The import map is read from the source with ``ast``
# (every import statement counts, also those inside functions), so a violation is caught even when
# the importing code path is not run. The checker works on any map, so each rule is also tested
# against a synthetic violation.
# ---------------------------------------------------------------------------------------------

_ROOT = Path(__file__).resolve().parents[2]

# Source module prefix -> the only ``benchmark``/``scripts`` module prefixes it may import directly.
# The longest matching source prefix applies.
ALLOWED_IMPORTS: dict[str, tuple[str, ...]] = {
    "benchmark.common": ("benchmark.common",),
    "benchmark.config": ("benchmark.common",),
    "benchmark.io_csv": ("benchmark.common", "benchmark.config"),
    # The per-system call chains and the failed/refused rule (DESIGN.md §5.6): one home for the runner and the analysis.
    "benchmark.chains": ("benchmark.config", "benchmark.io_csv"),
    "benchmark.search": ("benchmark.common",),
    # The index build and loader (DESIGN.md §9.2): above the providers, which only it constructs a RateLimiter for.
    "benchmark.index": (
        "benchmark.common",
        "benchmark.config",
        "benchmark.io_csv",
        "benchmark.providers",
        "benchmark.search",
        "benchmark.datasets.prepared",
    ),
    # The query pipelines (DESIGN.md §9.2): clients arrive as protocols; only the usage-field names are read from
    # the providers, and nothing above them (the runner, the index build, evaluation, report) is reachable.
    "benchmark.pipelines": (
        "benchmark.common",
        "benchmark.config",
        "benchmark.io_csv",
        "benchmark.providers.inference",
        "benchmark.search",
    ),
    # The runner (DESIGN.md §9.2): the top of the live path. It wires the connectors, the pipelines and the checked
    # index loader; nothing below it may reach back up to it, and it never touches evaluation or the report.
    "benchmark.runner": (
        "benchmark.common",
        "benchmark.config",
        "benchmark.datasets.layout",
        "benchmark.chains",
        "benchmark.datasets.prepared",
        "benchmark.index",
        "benchmark.io_csv",
        "benchmark.pipelines",
        "benchmark.providers.inference",
        "benchmark.providers.local_image",
        "benchmark.search",
    ),
    # The budget guard (DESIGN.md §9.6): prices and usage only; it never reaches a model.
    "benchmark.budget": (
        "benchmark.chains",
        "benchmark.common",
        "benchmark.config",
        "benchmark.io_csv",
        "benchmark.pipelines",
        "benchmark.pricing",
    ),
    # The column-to-price mapping shared by the budget guard and the cost analysis (DESIGN.md §5.4, §9.6).
    "benchmark.pricing": ("benchmark.common", "benchmark.config", "benchmark.io_csv"),
    # Replay (DESIGN.md §5.9): above the runner, whose searchers, call rows and materialisation it reuses; the
    # cache-decorated clients arrive from the command, so it never reaches the providers or the evaluation.
    "benchmark.replay": (
        "benchmark.budget",
        "benchmark.common",
        "benchmark.config",
        "benchmark.datasets.layout",
        "benchmark.datasets.prepared",
        "benchmark.index",
        "benchmark.io_csv",
        "benchmark.pipelines",
        "benchmark.runner",
        "benchmark.search",
    ),
    # The caption variability run (DESIGN.md §5.8): above the runner, whose progress log, call rows and run directory
    # it reuses; the clients arrive from the command.
    "benchmark.variability_run": (
        "benchmark.common",
        "benchmark.config",
        "benchmark.datasets.layout",
        "benchmark.datasets.prepared",
        "benchmark.index",
        "benchmark.io_csv",
        "benchmark.pipelines",
        "benchmark.runner",
        "benchmark.search",
    ),
    "benchmark.providers": ("benchmark.common", "benchmark.config", "benchmark.providers"),
    # The data modules (DESIGN.md §9.2). ``layout`` and ``images`` are leaves, ``abo`` and ``tar_index`` read the raw
    # layout, ``documents`` renders from ``abo``, ``prepared`` is the reader every later command uses (it never reaches
    # back into the writers), and ``fetch`` and ``prepare`` are the two commands' cores: ``fetch`` alone reaches the
    # HTTP client, ``prepare`` alone the power check of the evaluation.
    "benchmark.datasets": (),
    "benchmark.datasets.layout": (),
    "benchmark.datasets.images": (),
    "benchmark.datasets.tar_index": ("benchmark.common", "benchmark.datasets.layout"),
    "benchmark.datasets.abo": ("benchmark.common", "benchmark.config", "benchmark.datasets.layout"),
    "benchmark.datasets.documents": ("benchmark.datasets.abo",),
    "benchmark.datasets.prepared": ("benchmark.common", "benchmark.config", "benchmark.io_csv"),
    "benchmark.datasets.fetch": (
        "benchmark.common",
        "benchmark.config",
        "benchmark.datasets.abo",
        "benchmark.datasets.layout",
        "benchmark.datasets.tar_index",
        "benchmark.io_csv",
        "benchmark.providers.inference",
    ),
    "benchmark.datasets.fetch_probe": (
        "benchmark.common",
        "benchmark.config",
        "benchmark.datasets.fetch",
        "benchmark.datasets.layout",
        "benchmark.datasets.tar_index",
        "benchmark.providers.inference",
    ),
    "benchmark.datasets.prepare": (
        "benchmark.common",
        "benchmark.config",
        "benchmark.datasets.abo",
        "benchmark.datasets.documents",
        "benchmark.datasets.fetch",
        "benchmark.datasets.images",
        "benchmark.datasets.layout",
        "benchmark.datasets.prepared",
        "benchmark.evaluation.stats",
        "benchmark.io_csv",
    ),
    # The customer photo query set (DESIGN.md §3.8): fetches photos like fetch and builds queries like prepare.
    "benchmark.datasets.customer": (
        "benchmark.common",
        "benchmark.config",
        "benchmark.datasets.fetch",
        "benchmark.datasets.images",
        "benchmark.datasets.layout",
        "benchmark.datasets.prepare",
        "benchmark.datasets.prepared",
        "benchmark.io_csv",
        "benchmark.providers.inference",
    ),
    # The two paid verification checks (DESIGN.md §2, §9.3): they call the connectors directly.
    "benchmark.verify": (
        "benchmark.common",
        "benchmark.config",
        "benchmark.datasets.prepared",
        "benchmark.io_csv",
        "benchmark.providers.inference",
    ),
    # The analysis loader (DESIGN.md §9.3): reads the run, the prepared data and the index metadata, and writes the
    # analysis files; it computes through benchmark.evaluation and never reaches a model.
    "benchmark.analyze": (
        "benchmark.common",
        "benchmark.config",
        "benchmark.io_csv",
        "benchmark.datasets.layout",
        "benchmark.datasets.prepared",
        "benchmark.evaluation",
    ),
    "benchmark.evaluation": (
        "benchmark.chains",
        "benchmark.common",
        "benchmark.config",
        "benchmark.io_csv",
        "benchmark.evaluation",
        "benchmark.pricing",
    ),
    "benchmark.report": ("benchmark.chains", "benchmark.common", "benchmark.config", "benchmark.io_csv", "benchmark.report"),
    "scripts": ("benchmark", "scripts"),
}

# Source prefix -> prefixes it must not reach even through other modules (transitive closure).
NEVER_REACHES: dict[str, tuple[str, ...]] = {
    "benchmark.evaluation": ("benchmark.providers",),  # DESIGN.md §5.7: analyze never calls a model
    "benchmark.analyze": ("benchmark.providers",),  # DESIGN.md §5.7: analyze never calls a model
    "benchmark.report": ("benchmark.providers",),  # DESIGN.md §5.7: report never calls a model
    "benchmark.search": ("benchmark.providers",),
}


def _under(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + ".")


def _module_name(path: Path, root: Path) -> str:
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _imports_of(source: str) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative imports are not used in this repository"
            assert node.module is not None
            found.add(node.module)
            # ``from benchmark import providers`` imports the submodule benchmark.providers.
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return {name for name in found if _under(name, "benchmark") or _under(name, "scripts")}


def read_import_map(root: Path) -> dict[str, set[str]]:
    """Map every module under ``benchmark`` and ``scripts`` to the repository modules it imports."""
    root = root.resolve()
    return {
        _module_name(path, root): _imports_of(path.read_text(encoding="utf-8"))
        for directory in ("benchmark", "scripts")
        for path in sorted((root / directory).rglob("*.py"))
    }


def _rule_for(module: str, rules: dict[str, tuple[str, ...]]) -> tuple[str, ...] | None:
    matching = [prefix for prefix in rules if _under(module, prefix)]
    return rules[max(matching, key=len)] if matching else None


def _reachable(import_map: dict[str, set[str]], start: str) -> set[str]:
    seen: set[str] = set()
    stack = [start]
    while stack:
        for target in import_map.get(stack.pop(), ()):
            # Importing ``a.b.c`` also executes the packages ``a`` and ``a.b``.
            chain = [".".join(target.split(".")[:i]) for i in range(1, len(target.split(".")) + 1)]
            for module in chain:
                if module not in seen:
                    seen.add(module)
                    stack.append(module)
    return seen


def layering_violations(
    import_map: dict[str, set[str]],
    allowed: dict[str, tuple[str, ...]] = ALLOWED_IMPORTS,
    never_reaches: dict[str, tuple[str, ...]] = NEVER_REACHES,
) -> list[str]:
    """Return a message for every import that breaks a layering rule."""
    problems: list[str] = []
    for module, targets in sorted(import_map.items()):
        if not _under(module, "scripts") and any(_under(t, "scripts") for t in targets):
            problems.append(f"{module} imports scripts")
        allowed_prefixes = _rule_for(module, allowed)
        if allowed_prefixes is not None:
            problems.extend(
                f"{module} imports {target}, outside {allowed_prefixes}"
                for target in sorted(targets)
                if not any(_under(target, prefix) for prefix in allowed_prefixes)
            )
        forbidden = _rule_for(module, never_reaches)
        if forbidden is not None:
            problems.extend(
                f"{module} reaches {reached} (transitively)"
                for reached in sorted(_reachable(import_map, module))
                if any(_under(reached, prefix) for prefix in forbidden)
            )
    return problems


def test_real_tree_respects_the_layering() -> None:
    assert layering_violations(read_import_map(_ROOT)) == []


#: The rule keys that cover every module of their package; every other module needs a rule of its own.
_PACKAGE_RULES = ("benchmark.common", "benchmark.providers", "benchmark.evaluation", "benchmark.report", "scripts")


def _uncovered_modules(import_map: dict[str, set[str]], allowed: dict[str, tuple[str, ...]]) -> list[str]:
    """The ``benchmark`` modules whose rule is neither their own nor one of a package that covers its modules."""
    uncovered = []
    for module in sorted(import_map):
        if module == "benchmark" or not _under(module, "benchmark"):
            continue  # the package root imports nothing; scripts are covered by their package rule
        key = max((prefix for prefix in allowed if _under(module, prefix)), key=len, default=None)
        if key is None or (key != module and key not in _PACKAGE_RULES):
            uncovered.append(module)
    return uncovered


def test_every_benchmark_module_has_an_import_rule() -> None:
    """A new module, such as one more under ``benchmark.datasets``, must get a rule: no module is unchecked."""
    assert _uncovered_modules(read_import_map(_ROOT), ALLOWED_IMPORTS) == []


def test_the_coverage_check_flags_a_module_without_a_rule() -> None:
    planted = {**_CLEAN_MAP, "benchmark.datasets.newcomer": set(), "benchmark.newcomer": set()}
    assert _uncovered_modules(planted, ALLOWED_IMPORTS) == ["benchmark.datasets.newcomer", "benchmark.newcomer"]


def test_real_import_map_covers_the_checked_modules() -> None:
    """The rules are not vacuous: the modules they name exist and the reader sees their imports."""
    import_map = read_import_map(_ROOT)
    for module in (
        "benchmark.search",
        "benchmark.evaluation.metrics",
        "benchmark.evaluation.stats",
        "benchmark.providers.inference",
        "scripts.cache_stats",
    ):
        assert module in import_map
    assert "benchmark.config" in import_map["benchmark.evaluation.stats"]
    assert "benchmark.common.protocols" in import_map["benchmark.providers.inference"]


_CLEAN_MAP: dict[str, set[str]] = {
    "benchmark.common.models": set(),
    "benchmark.config": {"benchmark.common.models"},
    "benchmark.io_csv": {"benchmark.config"},
    "benchmark.search": {"benchmark.common.models"},
    "benchmark.index": {"benchmark.providers.inference", "benchmark.search", "benchmark.datasets.prepared"},
    "benchmark.pipelines": {"benchmark.providers.inference", "benchmark.search", "benchmark.io_csv"},
    "benchmark.runner": {"benchmark.index", "benchmark.pipelines", "benchmark.providers.inference"},
    "benchmark.providers.inference": {"benchmark.config", "benchmark.common.models"},
    "benchmark.evaluation.metrics": {"benchmark.config"},
    "benchmark.evaluation.stats": {"benchmark.config", "benchmark.io_csv"},
    "benchmark.datasets.layout": set(),
    "benchmark.datasets.prepared": {"benchmark.config", "benchmark.io_csv"},
    "benchmark.datasets.abo": {"benchmark.config", "benchmark.datasets.layout"},
    "benchmark.datasets.documents": {"benchmark.datasets.abo"},
    "benchmark.datasets.tar_index": {"benchmark.datasets.layout"},
    "benchmark.verify": {"benchmark.providers.inference", "benchmark.datasets.prepared"},
    "benchmark.report.tables": {"benchmark.io_csv"},
    "scripts.run": {"benchmark.providers.inference", "benchmark.search", "scripts._cli"},
    "scripts._cli": {"benchmark.config"},
}


def test_checker_accepts_a_clean_map() -> None:
    assert layering_violations(_CLEAN_MAP) == []


@pytest.mark.parametrize(
    ("module", "planted_import"),
    [
        ("benchmark.common.models", "benchmark.config"),
        ("benchmark.config", "benchmark.providers.inference"),
        ("benchmark.io_csv", "benchmark.providers.inference"),
        ("benchmark.search", "benchmark.config"),
        ("benchmark.search", "benchmark.providers.inference"),
        ("benchmark.providers.inference", "benchmark.search"),
        ("benchmark.providers.inference", "benchmark.evaluation.stats"),
        ("benchmark.evaluation.metrics", "benchmark.providers.inference"),
        ("benchmark.evaluation.stats", "benchmark.providers.inference"),
        ("benchmark.evaluation.stats", "benchmark.search"),
        ("benchmark.report.tables", "benchmark.providers.inference"),
        ("benchmark.report.tables", "benchmark.evaluation.stats"),
        ("benchmark.config", "scripts._cli"),
        ("benchmark.search", "scripts.run"),
        ("benchmark.index", "benchmark.datasets.prepare"),
        ("benchmark.index", "benchmark.evaluation.stats"),
        ("benchmark.providers.inference", "benchmark.index"),
        ("benchmark.pipelines", "benchmark.index"),
        ("benchmark.pipelines", "benchmark.evaluation.stats"),
        ("benchmark.search", "benchmark.pipelines"),
        ("benchmark.runner", "benchmark.evaluation.stats"),
        ("benchmark.runner", "benchmark.report.tables"),
        ("benchmark.pipelines", "benchmark.runner"),
        ("benchmark.index", "benchmark.runner"),
        ("benchmark.datasets.layout", "benchmark.config"),
        ("benchmark.datasets.prepared", "benchmark.datasets.prepare"),
        ("benchmark.datasets.abo", "benchmark.providers.inference"),
        ("benchmark.datasets.documents", "benchmark.config"),
        ("benchmark.datasets.tar_index", "benchmark.io_csv"),
        ("benchmark.verify", "benchmark.runner"),
        ("benchmark.verify", "benchmark.evaluation.stats"),
    ],
)
def test_checker_flags_a_planted_direct_violation(module: str, planted_import: str) -> None:
    planted = {name: set(targets) for name, targets in _CLEAN_MAP.items()}
    planted[module].add(planted_import)
    assert layering_violations(planted) != []


@pytest.mark.parametrize("start", ["benchmark.evaluation.stats", "benchmark.report.tables"])
def test_checker_flags_an_indirect_path_to_providers(start: str) -> None:
    """Evaluation and report reach providers through an allowed module (DESIGN.md §5.7)."""
    planted = {name: set(targets) for name, targets in _CLEAN_MAP.items()}
    planted["benchmark.io_csv"].add("benchmark.providers.inference")  # io_csv itself is also flagged
    planted["benchmark.evaluation.stats"].add("benchmark.io_csv")
    planted["benchmark.report.tables"].add("benchmark.io_csv")
    problems = layering_violations(planted)
    assert any(p.startswith(f"{start} reaches benchmark.providers") for p in problems), problems


@pytest.mark.parametrize("module", ["benchmark.search", "benchmark.evaluation.metrics", "benchmark.evaluation.stats"])
def test_runtime_import_does_not_load_providers(module: str) -> None:
    """The same rule in a fresh interpreter, which also sees imports made through other modules."""
    probe = (
        f"import importlib, sys\nimportlib.import_module({module!r})\n"
        "print('\\n'.join(k for k in sys.modules if k.startswith('benchmark.providers')))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.split() == []


def test_read_import_map_uses_the_given_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The root passed in decides the module names, and a relative root works."""
    (tmp_path / "benchmark" / "evaluation").mkdir(parents=True)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "benchmark" / "__init__.py").write_text("")
    (tmp_path / "benchmark" / "evaluation" / "__init__.py").write_text("")
    (tmp_path / "benchmark" / "evaluation" / "x.py").write_text("from benchmark.providers import inference\n")
    (tmp_path / "scripts" / "go.py").write_text("import benchmark.search\n")
    monkeypatch.chdir(tmp_path)
    for root in (tmp_path, Path(".")):
        import_map = read_import_map(root)
        assert import_map["benchmark.evaluation.x"] == {
            "benchmark.providers",
            "benchmark.providers.inference",
        }
        assert import_map["scripts.go"] == {"benchmark.search"}
        assert "benchmark.evaluation" in import_map
        assert layering_violations(import_map) != []
