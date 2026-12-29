"""Watch denylist, recursive mode, and the FTS size cap."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from agent_core.codeintel.config import CodeIntelConfig
from agent_core.codeintel.service import CodeIntelligenceService
from agent_core.codeintel.watcher import WatchChanges, _dense_path


def test_dense_path_denies_vcs_and_dependency_dirs() -> None:
    assert _dense_path(Path(".git/hooks/pre-commit"))
    assert _dense_path(Path("frontend/node_modules/react/index.js"))
    assert _dense_path(Path("pkg/.venv/lib/x.py"))
    assert not _dense_path(Path("pkg/auth/login.py"))


def test_watch_queue_drops_dense_and_keeps_sources(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / ".git" / "objects").mkdir(parents=True)
    changes = WatchChanges(root, ())
    changes.event(str(root / "src" / "a.py"), False)
    changes.event(str(root / ".git" / "objects" / "abc"), False)
    assert [path for path, _ in changes.batch()] == ["src/a.py"]


def test_fts_max_file_bytes_config_parses() -> None:
    assert CodeIntelConfig.from_dict({"fts_max_file_bytes": 1024}).fts_max_file_bytes == 1024
    assert CodeIntelConfig.from_dict({"fts_max_file_bytes": 0}).fts_max_file_bytes == 0
    assert CodeIntelConfig().fts_max_file_bytes == 0
    assert CodeIntelConfig().watch_recursive is True
    assert CodeIntelConfig.from_dict({"watch_recursive": False}).watch_recursive is False
    # The non-recursive per-directory watch budget is configurable (inotify caps
    # vary by host); deeper directories fall back to periodic reconciliation.
    assert CodeIntelConfig().watch_max_dirs == 512
    assert CodeIntelConfig.from_dict({"watch_max_dirs": 128}).watch_max_dirs == 128
    with pytest.raises(ValueError, match="positive"):
        CodeIntelConfig.from_dict({"watch_max_dirs": 0})


async def test_fts_cap_skips_large_files_but_keeps_symbols(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    big_body = "\n".join(f"line_{i}" for i in range(500))
    (root / "big.py").write_text(f"def big_target():\n    return 1\n{big_body}\n", encoding="utf-8")
    (root / "small.py").write_text("def small_target():\n    return 2\n", encoding="utf-8")
    service = CodeIntelligenceService(
        root,
        CodeIntelConfig(watch=False, fts_max_file_bytes=256),
        database=tmp_path / "index" / "code.sqlite3",
    )
    try:
        for _ in range(100):
            status = await service.ensure_index()
            if status["catalog_complete"] and not status["pending"]:
                break
        with sqlite3.connect(tmp_path / "index" / "code.sqlite3") as db:
            fts_paths = {
                row[0]
                for row in db.execute(
                    "SELECT f.path FROM text_fts t JOIN files f ON f.id=t.rowid"
                ).fetchall()
            }
            diagnostics = dict(
                db.execute("SELECT path, diagnostic FROM files").fetchall()
            )
            symbol_paths = {
                row[0]
                for row in db.execute(
                    "SELECT DISTINCT f.path FROM symbols s JOIN files f ON f.id=s.file_id"
                ).fetchall()
            }
        # Large file: no FTS copy, but symbols and a declared diagnostic remain.
        assert "big.py" not in fts_paths
        assert "small.py" in fts_paths
        assert {"big.py", "small.py"} <= symbol_paths
        assert diagnostics["big.py"] == "fts_skipped_large_file"
        assert diagnostics["small.py"] == ""
    finally:
        await service.close()


async def test_unlimited_fts_is_default(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "big.py").write_text(
        "def big_target():\n    return 1\n" + "\n".join(f"line_{i}" for i in range(500)),
        encoding="utf-8",
    )
    service = CodeIntelligenceService(
        root, CodeIntelConfig(watch=False), database=tmp_path / "index" / "code.sqlite3"
    )
    try:
        for _ in range(100):
            status = await service.ensure_index()
            if status["catalog_complete"] and not status["pending"]:
                break
        with sqlite3.connect(tmp_path / "index" / "code.sqlite3") as db:
            fts_paths = {
                row[0]
                for row in db.execute(
                    "SELECT f.path FROM text_fts t JOIN files f ON f.id=t.rowid"
                ).fetchall()
            }
        assert "big.py" in fts_paths
    finally:
        await service.close()
