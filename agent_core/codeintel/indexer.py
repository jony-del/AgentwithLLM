from __future__ import annotations

import logging
import time
from typing import Callable, Any

from agent_core.codeintel.backends import language, module, structure, manifest_dependencies
from agent_core.codeintel.budget import BudgetExceeded, QueryBudget
from agent_core.codeintel.models import StaleEvidence
from agent_core.codeintel.modules import resolve_module, update_boundary, update_package_links
from agent_core.codeintel.paths import excluded_path
from agent_core.codeintel.snapshots import BudgetError, contained, read_snapshot
from agent_core.codeintel.store import CodeStore

logger = logging.getLogger(__name__)


def _apply_deleted(db: Any, store: CodeStore, raw: str) -> None:
    """Purge one vanished/excluded file's facts (update_pending's delete branch)."""
    row = db.execute("SELECT id FROM files WHERE path=?", (raw,)).fetchone()
    if row and store.get(db, "fts") == "1":
        db.execute("DELETE FROM text_fts WHERE rowid=?", (row[0],))
    update_package_links(db, raw, "")
    update_boundary(db, raw, "", "")
    db.execute("DELETE FROM files WHERE path=?", (raw,))
    db.execute("DELETE FROM pending WHERE path=?", (raw,))
    db.execute("DELETE FROM embedding_pending WHERE path=?", (raw,))
    store.bump(db)


def _apply_audit(db: Any, store: CodeStore, raw: str, size: int, mtime_ns: int) -> None:
    """Refresh stat metadata for a hash-unchanged audit hit (no re-parse)."""
    db.execute("UPDATE files SET size=?,mtime_ns=? WHERE path=?", (size, mtime_ns, raw))
    db.execute("DELETE FROM pending WHERE path=?", (raw,))
    store.bump(db)


def _apply_facts(
    db: Any,
    store: CodeStore,
    *,
    raw: str,
    text: str,
    digest: str,
    state: str,
    diagnostic: str,
    size: int,
    mtime_ns: int,
    symbols: list[tuple[str, str, str, int, int]],
    edges: list[tuple[str, str, str, int, str]],
    fts_max_bytes: int = 0,
) -> None:
    """Publish one file's facts atomically (update_pending's write branch).

    Shared verbatim by the serial drain and the parallel build wave so both
    produce byte-identical index content. ``fts_max_bytes`` (>0) skips the FTS
    copy for oversized files — their symbols/edges are still indexed, and the
    diagnostic marks the text as symbol-only for coverage reporting.
    """
    update_boundary(db, raw, text, digest)
    update_package_links(db, raw, text)
    epoch = int(store.get(db, "scan_epoch"))
    db.execute("""INSERT INTO files(path,language,module,size,mtime_ns,seen) VALUES(?,?,?,?,?,?)
        ON CONFLICT(path) DO NOTHING""", (raw, language(raw), module(raw),
        size, mtime_ns, epoch))
    row = db.execute("SELECT id,hash FROM files WHERE path=?", (raw,)).fetchone()
    file_id = row[0]
    db.execute("DELETE FROM symbols WHERE file_id=?", (file_id,))
    db.execute("DELETE FROM edges WHERE file_id=?", (file_id,))
    fts_text = text
    if fts_max_bytes > 0 and text and len(text.encode("utf-8")) > fts_max_bytes:
        fts_text = ""
        if not diagnostic:
            diagnostic = "fts_skipped_large_file"
    if store.get(db, "fts") == "1":
        db.execute("DELETE FROM text_fts WHERE rowid=?", (file_id,))
        if fts_text:
            db.execute("INSERT INTO text_fts(rowid,text) VALUES(?,?)", (file_id, fts_text))
    db.executemany("INSERT INTO symbols VALUES(?,?,?,?,?,?)",
                   ((file_id, name, qualified, kind, line, end_line)
                    for name, qualified, kind, line, end_line in symbols))
    db.executemany("INSERT INTO edges VALUES(?,?,?,?,?,?)",
                   ((file_id, source, target, kind, line, precision)
                    for source, target, kind, line, precision in edges))
    db.execute("""UPDATE files SET hash=?,revision=revision+1,state=?,diagnostic=?,size=?,mtime_ns=?,module=? WHERE id=?""",
               (digest, state, diagnostic, size, mtime_ns, resolve_module(db, raw), file_id))
    if state in {"ready", "text_only"}:
        # Cheap one-row marker; the optional semantic drain consumes it when enabled.
        db.execute("INSERT OR REPLACE INTO embedding_pending(path) VALUES(?)", (raw,))
    db.execute("DELETE FROM pending WHERE path=?", (raw,))
    store.bump(db)


def update_pending(store: CodeStore, budget: QueryBudget, allowed: Callable[[str], bool] | None = None,
                   *, chunk: int | None = None, metrics: dict[str, int] | None = None, until: float | None = None) -> bool:
    """Drain the pending queue; returns True when the chunk limit cut the pass short.

    Chunking lets the caller commit intermediate transactions so a bounded slice does
    not hold the SQLite write lock for its whole duration.
    """
    processed = 0
    while True:
        if until is not None and time.monotonic() >= until:
            raise BudgetExceeded("maintenance_slice")
        budget.check()
        with store.connect() as db:
            item = db.execute("""SELECT p.path,p.reason,f.hash,f.state FROM pending p
                LEFT JOIN files f ON f.path=p.path ORDER BY p.rowid LIMIT 1""").fetchone()
            if store.get(db, "parser_fingerprint") != store.parser_fingerprint:
                raise RuntimeError("code parser changed; reopen the index service")
        if item is None:
            return False
        raw = str(item[0])
        state, diagnostic, text, digest = "ready", "", "", ""
        symbols: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        try:
            if excluded_path(raw, budget.config.exclude_paths):
                # Remove stale policy entries, including events replayed from the
                # transaction outbox; never read excluded content to do so.
                raise FileNotFoundError(raw)
            if allowed is not None and not allowed(raw):
                raise BudgetError("permission_filtered")
            path = contained(store.root, raw)
            observed_stat = path.stat()
            content, version = read_snapshot(store.root, raw, budget)
            digest = version.sha256
            if item[1] == "audit" and digest == item[2] and item[3] in {"ready", "text_only"}:
                stat = path.stat()
                if (observed_stat.st_size, observed_stat.st_mtime_ns, observed_stat.st_ino) != (stat.st_size, stat.st_mtime_ns, stat.st_ino):
                    raise StaleEvidence("file changed during audit")
                budget.check()
                with store.connect() as db:
                    if store.get(db, "parser_fingerprint") != store.parser_fingerprint:
                        raise RuntimeError("code parser changed during audit; reopen the index service")
                    current = db.execute("SELECT reason FROM pending WHERE path=?", (raw,)).fetchone()
                    if current is None or current[0] != item[1]:
                        return False
                    _apply_audit(db, store, raw, stat.st_size, stat.st_mtime_ns)
                processed += 1
                if metrics is not None:
                    metrics["processed_files"] += 1
                    metrics["unchanged_files"] += 1
                if chunk is not None and processed >= chunk:
                    return True
                continue
            if b"\x00" in content[:8192]:
                raise BudgetError("binary")
            text = content.decode("utf-8")
            parsed = structure(raw, text)
            if parsed is not None:
                # AST/tree-sitter extraction never executes repository code.
                symbols, edges = parsed
            else:
                try:
                    edges = manifest_dependencies(raw, text)
                except (ValueError, TypeError, AttributeError) as exc:
                    # A malformed/partially edited manifest remains searchable text.
                    state, diagnostic = "text_only", f"manifest_parse_failed:{type(exc).__name__}"
            stat = path.stat()
            if (observed_stat.st_size, observed_stat.st_mtime_ns, observed_stat.st_ino) != (stat.st_size, stat.st_mtime_ns, stat.st_ino):
                raise StaleEvidence("file changed while parsing")
        except FileNotFoundError:
            with store.connect() as db:
                current = db.execute("SELECT reason FROM pending WHERE path=?", (raw,)).fetchone()
                if current is None or current[0] != item[1]:
                    return False
                _apply_deleted(db, store, raw)
            processed += 1
            if metrics is not None:
                metrics["processed_files"] += 1
            if chunk is not None and processed >= chunk:
                return True
            continue
        except BudgetExceeded:
            raise
        except StaleEvidence:
            # Keep queued; never publish a parse of moving content.
            return False
        except (SyntaxError, RecursionError) as exc:
            state, diagnostic = "text_only", f"parse_failed:{type(exc).__name__}"
            stat = path.stat()
            if (observed_stat.st_size, observed_stat.st_mtime_ns, observed_stat.st_ino) != (stat.st_size, stat.st_mtime_ns, stat.st_ino):
                return False
        except (OSError, ValueError, UnicodeError) as exc:
            state, diagnostic = "skipped", str(exc)[:200]
            text = ""
            try:
                stat = contained(store.root, raw).stat()
            except (OSError, ValueError):
                stat = None
        budget.check()
        with store.connect() as db:
            # Each file's facts publish atomically inside the caller's chunk transaction.
            if store.get(db, "parser_fingerprint") != store.parser_fingerprint:
                raise RuntimeError("code parser changed during extraction; reopen the index service")
            current = db.execute("SELECT reason FROM pending WHERE path=?", (raw,)).fetchone()
            if current is None or current[0] != item[1]:
                # Another producer reported a newer revision while this file was parsed.
                return False
            _apply_facts(
                db,
                store,
                raw=raw,
                text=text,
                digest=digest,
                state=state,
                diagnostic=diagnostic,
                size=stat.st_size if stat else 0,
                mtime_ns=stat.st_mtime_ns if stat else 0,
                fts_max_bytes=int(getattr(budget.config, "fts_max_file_bytes", 0)),
                symbols=[(s["name"], s["qualified"], s["kind"], s["line"], s["end_line"]) for s in symbols],
                edges=[(e["source"], e["target"], e["kind"], e["line"], e["precision"]) for e in edges],
            )
        processed += 1
        if metrics is not None:
            metrics["processed_files"] += 1
        if chunk is not None and processed >= chunk:
            return True


def update_pending_parallel(
    store: CodeStore,
    budget: QueryBudget,
    allowed: Callable[[str], bool] | None = None,
    *,
    chunk: int,
    workers: int,
    executor: Any,
    metrics: dict[str, int] | None = None,
    until: float | None = None,
) -> bool:
    """Drain one wave of the pending queue with a parse process pool.

    The pool handles the read/parse half (CPU-bound, GIL-free across processes);
    this parent stays the single SQLite writer and replays results through the
    same ``_apply_*`` helpers as the serial drain, so both paths publish
    byte-identical facts. Returns True when the wave was filled (more queued work
    is likely), False when the queue drained or a concurrent producer bumped it.
    """
    from agent_core.codeintel.build_worker import FileFacts, parse_batch

    with store.connect() as db:
        if store.get(db, "parser_fingerprint") != store.parser_fingerprint:
            raise RuntimeError("code parser changed; reopen the index service")
        rows = db.execute("""SELECT p.path,p.reason,f.hash,f.state FROM pending p
            LEFT JOIN files f ON f.path=p.path ORDER BY p.rowid LIMIT ?""", (chunk,)).fetchall()
    if not rows:
        return False
    items: list[tuple[str, str, str, str]] = []
    pre_filtered: list[FileFacts] = []
    for path_raw, reason, known_hash, known_state in rows:
        raw = str(path_raw)
        if allowed is not None and not allowed(raw):
            pre_filtered.append(
                FileFacts(raw=raw, reason=str(reason), outcome="skipped", diagnostic="permission_filtered")
            )
            continue
        items.append((raw, str(reason), str(known_hash or ""), str(known_state or "")))
    if until is not None and time.monotonic() >= until:
        raise BudgetExceeded("maintenance_slice")
    # Round-robin split keeps large files from clustering in one worker.
    lanes = max(1, min(workers, len(items)))
    jobs = [
        (str(store.root), items[lane::lanes], budget.config.max_file_bytes, tuple(budget.config.exclude_paths))
        for lane in range(lanes)
        if items[lane::lanes]
    ]
    results: list[FileFacts] = list(pre_filtered)
    interrupted = False
    # Pool failures (spawn error, dead worker) propagate to the service wrapper,
    # which flips a sticky serial-fallback flag. Nothing is written yet at that
    # point, so unwritten files simply stay pending.
    for batch in executor.map(parse_batch, jobs):
        results.extend(batch)
    processed = 0
    with store.connect() as db:
        if store.get(db, "parser_fingerprint") != store.parser_fingerprint:
            raise RuntimeError("code parser changed during extraction; reopen the index service")
        for facts in results:
            if facts.outcome == "stale":
                continue  # content moved mid-parse; keep queued like the serial path
            current = db.execute("SELECT reason FROM pending WHERE path=?", (facts.raw,)).fetchone()
            if current is None or current[0] != facts.reason:
                # Another producer reported a newer revision while the wave parsed.
                interrupted = True
                continue
            if facts.outcome == "deleted":
                _apply_deleted(db, store, facts.raw)
            elif facts.outcome == "audit_unchanged":
                _apply_audit(db, store, facts.raw, facts.size, facts.mtime_ns)
                if metrics is not None:
                    metrics["unchanged_files"] += 1
            else:
                budget.consume(files=1, bytes=len(facts.text.encode("utf-8")))
                _apply_facts(
                    db,
                    store,
                    raw=facts.raw,
                    text=facts.text,
                    digest=facts.digest,
                    state=facts.outcome,
                    diagnostic=facts.diagnostic,
                    size=facts.size,
                    mtime_ns=facts.mtime_ns,
                    fts_max_bytes=int(getattr(budget.config, "fts_max_file_bytes", 0)),
                    symbols=facts.symbols,
                    edges=facts.edges,
                )
            processed += 1
            if metrics is not None:
                metrics["processed_files"] += 1
    if interrupted:
        return False
    return len(rows) >= chunk
