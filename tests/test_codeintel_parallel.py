"""Parallel code-index builds: worker outcomes, serial-equivalence, fallback."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from agent_core.codeintel.build_worker import parse_batch, parse_file
from agent_core.codeintel.config import CodeIntelConfig
from agent_core.codeintel.service import CodeIntelligenceService


def _make_repo(root: Path, count: int = 96) -> None:
    """Deterministic mixed repo: python modules, manifests, docs, a binary file."""
    (root / "pkg").mkdir(parents=True)
    (root / "docs").mkdir(parents=True)
    for index in range(count):
        (root / "pkg" / f"mod_{index:03d}.py").write_text(
            f"def target_{index}():\n    return {index}\n\n"
            f"def caller_{index}():\n    return target_{index}()\n",
            encoding="utf-8",
        )
    for index in range(8):
        (root / "docs" / f"note_{index}.md").write_text(f"# Note {index}\n", encoding="utf-8")
    (root / "pkg" / "data.bin").write_bytes(b"\x00\x01\x02binary")
    (root / "package.json").write_text(
        json.dumps({"name": "demo", "dependencies": {"react": "^19.0.0"}}),
        encoding="utf-8",
    )


async def _build(workspace: Path, database: Path, **config) -> CodeIntelligenceService:
    service = CodeIntelligenceService(
        workspace, CodeIntelConfig(watch=False, **config), database=database
    )
    try:
        for _ in range(200):
            status = await service.ensure_index()
            if status["catalog_complete"] and not status["pending"]:
                return service
        raise AssertionError(status)
    except BaseException:
        await service.close()
        raise


def _index_digest(database: Path) -> str:
    """Order-stable digest of files/symbols/edges/fts, keyed by path (not rowid)."""
    digest = hashlib.sha256()
    with sqlite3.connect(database) as db:
        files = db.execute(
            "SELECT path,language,hash,state,diagnostic,size FROM files ORDER BY path"
        ).fetchall()
        digest.update(repr(files).encode())
        symbols = db.execute(
            """SELECT f.path,s.name,s.qualified,s.kind,s.line,s.end_line
               FROM symbols s JOIN files f ON f.id=s.file_id
               ORDER BY f.path,s.name,s.line,s.kind"""
        ).fetchall()
        digest.update(repr(symbols).encode())
        edges = db.execute(
            """SELECT f.path,e.source,e.target,e.kind,e.line,e.precision
               FROM edges e JOIN files f ON f.id=e.file_id
               ORDER BY f.path,e.source,e.target,e.kind,e.line"""
        ).fetchall()
        digest.update(repr(edges).encode())
        try:
            texts = db.execute(
                "SELECT f.path,t.text FROM text_fts t JOIN files f ON f.id=t.rowid ORDER BY f.path"
            ).fetchall()
        except sqlite3.OperationalError:
            texts = []
        digest.update(repr(texts).encode())
    return digest.hexdigest()


def test_parse_file_worker_outcomes(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "a.py").write_text(
        "def target():\n    return 1\n\ndef caller():\n    return target()\n", encoding="utf-8"
    )
    (root / "blob.bin").write_bytes(b"\x00binary")
    excludes = CodeIntelConfig().exclude_paths

    ready = parse_file(str(root), "pkg/a.py", "scan", "", "", 2 * 1024 * 1024, excludes)
    assert ready.outcome == "ready"
    assert ready.digest
    assert any(symbol[0] == "target" for symbol in ready.symbols)
    assert any(edge[2] == "calls" for edge in ready.edges)

    missing = parse_file(str(root), "pkg/gone.py", "scan", "", "", 2 * 1024 * 1024, excludes)
    assert missing.outcome == "deleted"

    binary = parse_file(str(root), "blob.bin", "scan", "", "", 2 * 1024 * 1024, excludes)
    assert binary.outcome == "skipped"
    assert binary.diagnostic == "binary"

    audit = parse_file(
        str(root), "pkg/a.py", "audit", ready.digest, "ready", 2 * 1024 * 1024, excludes
    )
    assert audit.outcome == "audit_unchanged"
    assert audit.size == (root / "pkg" / "a.py").stat().st_size

    stale_audit = parse_file(
        str(root), "pkg/a.py", "audit", "0" * 64, "ready", 2 * 1024 * 1024, excludes
    )
    assert stale_audit.outcome == "ready"  # hash changed -> full re-parse

    excluded = parse_file(str(root), "runs/x.py", "scan", "", "", 2 * 1024 * 1024, excludes)
    assert excluded.outcome == "deleted"


def test_parse_batch_roundtrip(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text("def a():\n    return 1\n", encoding="utf-8")
    (root / "b.py").write_text("def b():\n    return 2\n", encoding="utf-8")
    job = (
        str(root),
        [("a.py", "scan", "", ""), ("b.py", "scan", "", "")],
        2 * 1024 * 1024,
        CodeIntelConfig().exclude_paths,
    )
    results = parse_batch(job)
    assert [facts.raw for facts in results] == ["a.py", "b.py"]
    assert all(facts.outcome == "ready" for facts in results)


async def test_parallel_and_serial_builds_are_identical(tmp_path: Path) -> None:
    _make_repo(tmp_path / "repo")
    serial = await _build(
        tmp_path / "repo", tmp_path / "serial" / "code.sqlite3", build_workers=1
    )
    parallel = await _build(
        tmp_path / "repo", tmp_path / "parallel" / "code.sqlite3", build_workers=2
    )
    try:
        serial_status = await serial.status()
        parallel_status = await parallel.status()
        assert serial_status["files"] == parallel_status["files"] == 106
        assert (
            _index_digest(tmp_path / "serial" / "code.sqlite3")
            == _index_digest(tmp_path / "parallel" / "code.sqlite3")
        )
    finally:
        await serial.close()
        await parallel.close()


async def test_burst_build_profile_produces_identical_index(tmp_path: Path) -> None:
    """The CLI build profile (widened slice budgets) must publish byte-identical
    facts; only the pacing changes, never the content."""
    _make_repo(tmp_path / "repo")
    service = CodeIntelligenceService(
        tmp_path / "repo",
        CodeIntelConfig(watch=False, build_workers=2),
        database=tmp_path / "burst" / "code.sqlite3",
    )
    try:
        for _ in range(200):
            status = await service.ensure_index(burst=True)
            if status["catalog_complete"] and not status["pending"]:
                break
        else:
            raise AssertionError(status)
        assert status["files"] == 106
        reference = await _index_digest_for_reference(tmp_path)
        assert _index_digest(tmp_path / "burst" / "code.sqlite3") == reference
    finally:
        await service.close()


async def _index_digest_for_reference(tmp_path: Path) -> str:
    serial = await _build(
        tmp_path / "repo", tmp_path / "reference" / "code.sqlite3", build_workers=1
    )
    try:
        return _index_digest(tmp_path / "reference" / "code.sqlite3")
    finally:
        await serial.close()


async def test_parallel_wave_falls_back_to_serial_on_pool_failure(tmp_path: Path) -> None:
    class _BrokenExecutor:
        def map(self, *args, **kwargs):
            raise RuntimeError("spawn failed")

    _make_repo(tmp_path / "repo")
    service = CodeIntelligenceService(
        tmp_path / "repo",
        CodeIntelConfig(watch=False, build_workers=4),
        database=tmp_path / "index" / "code.sqlite3",
    )
    service._build_pool = _BrokenExecutor()
    try:
        for _ in range(200):
            status = await service.ensure_index()
            if status["catalog_complete"] and not status["pending"]:
                break
        else:
            raise AssertionError(status)
        assert service._build_pool_failed is True
        # The serial fallback completed the build with full facts.
        status = await service.status()
        assert status["files"] == 106
        with sqlite3.connect(tmp_path / "index" / "code.sqlite3") as db:
            assert db.execute("SELECT COUNT(*) FROM symbols").fetchone()[0] > 0
    finally:
        await service.close()


async def test_serial_path_used_for_small_queues(tmp_path: Path) -> None:
    _make_repo(tmp_path / "repo", count=16)
    service = await _build(
        tmp_path / "repo", tmp_path / "index" / "code.sqlite3", build_workers=4
    )
    try:
        # Queue stayed below the parallel threshold, so the pool was never created.
        assert service._build_pool is None
        assert service._build_pool_failed is False
    finally:
        await service.close()
