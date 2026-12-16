"""Share one OpenMP runtime in the ``gpu`` environment on macOS (DESIGN.md §9.1).

The macOS wheels of torch and faiss-cpu each ship a ``libomp.dylib``; with both loaded, loading a model
crashes. This replaces faiss's copy with a relative link to torch's copy. Hatch runs it once, after the
project and its ``open-weight`` feature are installed, as a post-install command of the ``gpu`` environment
(``pyproject.toml``). The packages are located without being imported.
"""

from __future__ import annotations

import os
import sys
from importlib.machinery import PathFinder
from pathlib import Path

from benchmark.common.logging_setup import get_logger, setup_logging
from scripts._cli import EXIT_FAILED, EXIT_OK

logger = get_logger(__name__)

TORCH_LIBOMP = Path("lib") / "libomp.dylib"
FAISS_LIBOMP = Path(".dylibs") / "libomp.dylib"


class OpenMPLinkError(RuntimeError):
    """A package or a ``libomp.dylib`` that the link needs is missing."""


def _package_dir(name: str, search_path: list[str] | None) -> Path:
    spec = PathFinder.find_spec(name, search_path)
    if spec is None or not spec.submodule_search_locations:
        raise OpenMPLinkError(f"package {name!r} is not installed in this environment")
    return Path(next(iter(spec.submodule_search_locations)))


def link_shared_openmp(search_path: list[str] | None = None) -> Path:
    """Make faiss's ``libomp.dylib`` a relative link to torch's; return the link.

    ``search_path`` defaults to ``sys.path``. Idempotent: a link that already points at torch's copy is left
    alone. Raises ``OpenMPLinkError`` when either package or either file is missing.
    """
    torch_lib = _package_dir("torch", search_path) / TORCH_LIBOMP
    faiss_lib = _package_dir("faiss", search_path) / FAISS_LIBOMP
    if not torch_lib.is_file():
        raise OpenMPLinkError(f"torch's libomp.dylib is missing: {torch_lib}")
    if not faiss_lib.exists() and not faiss_lib.is_symlink():
        raise OpenMPLinkError(f"faiss's libomp.dylib is missing: {faiss_lib}")
    target = Path(os.path.relpath(torch_lib, faiss_lib.parent))
    if faiss_lib.is_symlink() and Path(faiss_lib.readlink()) == target:
        logger.info("%s already links to %s", faiss_lib, target)
        return faiss_lib
    staged = faiss_lib.with_name(faiss_lib.name + ".tmp")  # replaced in one step: faiss's copy is never missing
    staged.unlink(missing_ok=True)
    staged.symlink_to(target)
    os.replace(staged, faiss_lib)
    logger.info("linked %s to %s", faiss_lib, target)
    return faiss_lib


def main() -> int:
    setup_logging(name="link_openmp")
    try:
        link_shared_openmp()
    except OpenMPLinkError as exc:
        logger.error("%s", exc)
        return EXIT_FAILED
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
