"""Layering check (DESIGN.md §10.1): benchmark.common imports nothing else from benchmark.

Each common module is imported in a FRESH interpreter, and that interpreter's ``sys.modules`` is
inspected for any ``benchmark.*`` key outside ``benchmark.common``. A fresh subprocess is the robust
probe: importing in-process would see modules other tests already pulled in.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

_COMMON_MODULES = (
    "benchmark.common",
    "benchmark.common.cache",
    "benchmark.common.determinism",
    "benchmark.common.logging_setup",
    "benchmark.common.models",
    "benchmark.common.protocols",
    "benchmark.common.ranking",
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
