"""Tests for scripts/link_openmp.py (DESIGN.md §9.1)."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import link_openmp
from scripts._cli import EXIT_FAILED, EXIT_OK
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


def test_no_temporary_link_is_left_behind(tmp_path: Path) -> None:
    site = _site(tmp_path)
    link_shared_openmp([str(site)])
    assert sorted(path.name for path in (site / "faiss" / ".dylibs").iterdir()) == ["libomp.dylib"]


def test_main_exits_0_when_the_link_is_made(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LOG_TO_FILE", "0")
    calls: list[int] = []
    monkeypatch.setattr(link_openmp, "link_shared_openmp", lambda: calls.append(1) or tmp_path)
    assert link_openmp.main() == EXIT_OK and calls == [1]


def test_main_exits_1_and_logs_when_a_package_is_missing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("LOG_TO_FILE", "0")

    def missing() -> Path:
        raise OpenMPLinkError("package 'torch' is not installed in this environment")

    monkeypatch.setattr(link_openmp, "link_shared_openmp", missing)
    assert link_openmp.main() == EXIT_FAILED
    assert "torch" in caplog.text
