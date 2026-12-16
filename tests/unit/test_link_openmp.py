"""Tests for scripts/link_openmp.py (DESIGN.md §9.1)."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.link_openmp import OpenMPLinkError, link_shared_openmp


def _site(tmp_path: Path, torch_copy: bool = True, faiss_copy: bool = True) -> Path:
    site = tmp_path / "site-packages"
    (site / "torch" / "lib").mkdir(parents=True)
    (site / "faiss" / ".dylibs").mkdir(parents=True)
    (site / "torch" / "__init__.py").write_text("raise RuntimeError('must not be imported')")
    (site / "faiss" / "__init__.py").write_text("raise RuntimeError('must not be imported')")
    if torch_copy:
        (site / "torch" / "lib" / "libomp.dylib").write_bytes(b"torch")
    if faiss_copy:
        (site / "faiss" / ".dylibs" / "libomp.dylib").write_bytes(b"faiss")
    return site


def test_replaces_the_faiss_copy_with_a_relative_link(tmp_path: Path) -> None:
    site = _site(tmp_path)
    link = link_shared_openmp([str(site)])
    assert link == site / "faiss" / ".dylibs" / "libomp.dylib"
    assert link.is_symlink()
    assert link.readlink() == Path("../../torch/lib/libomp.dylib")
    assert link.read_bytes() == b"torch"


def test_is_idempotent(tmp_path: Path) -> None:
    site = _site(tmp_path)
    link_shared_openmp([str(site)])
    link = link_shared_openmp([str(site)])
    assert link.readlink() == Path("../../torch/lib/libomp.dylib")
    assert link.read_bytes() == b"torch"


def test_repoints_a_wrong_link(tmp_path: Path) -> None:
    site = _site(tmp_path)
    link = site / "faiss" / ".dylibs" / "libomp.dylib"
    link.unlink()
    link.symlink_to("elsewhere.dylib")
    link_shared_openmp([str(site)])
    assert link.readlink() == Path("../../torch/lib/libomp.dylib")


def test_missing_torch_copy(tmp_path: Path) -> None:
    site = _site(tmp_path, torch_copy=False)
    with pytest.raises(OpenMPLinkError, match="torch's libomp"):
        link_shared_openmp([str(site)])
    assert (site / "faiss" / ".dylibs" / "libomp.dylib").read_bytes() == b"faiss"


def test_missing_faiss_copy(tmp_path: Path) -> None:
    site = _site(tmp_path, faiss_copy=False)
    with pytest.raises(OpenMPLinkError, match="faiss's libomp"):
        link_shared_openmp([str(site)])


def test_missing_package(tmp_path: Path) -> None:
    site = _site(tmp_path)
    (site / "faiss" / "__init__.py").unlink()
    (site / "faiss" / ".dylibs" / "libomp.dylib").unlink()
    (site / "faiss" / ".dylibs").rmdir()
    (site / "faiss").rmdir()
    with pytest.raises(OpenMPLinkError, match="faiss"):
        link_shared_openmp([str(site)])
