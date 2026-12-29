from __future__ import annotations

import asyncio
from contextlib import closing, contextmanager
from dataclasses import asdict, replace
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Callable, Iterable
from agent_core.codeintel.cache import CodeCache

from agent_core.codeintel.budget import BudgetExceeded, QueryBudget
from agent_core.codeintel.catalog import FileCatalog
from agent_core.codeintel.config import CodeIntelConfig
from agent_core.codeintel.indexer import update_pending, update_pending_parallel
from agent_core.codeintel.models import ChangeSet, CodeHit, SearchPage, SearchRequest, StaleEvidence, symbol_reference
from agent_core.codeintel.pagination import SearchPosition, decode_cursor
from agent_core.codeintel.paths import excluded_path, glob_match
from agent_core.codeintel.snapshots import contained, read_snapshot
from agent_core.codeintel.store import CodeStore
from agent_core.file_lock import FileLock

logger = logging.getLogger(__name__)


def _like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class CodeIntelligenceService:
    """Lazy local service. Queries never implicitly enumerate or rebuild the repo."""

    def __init__(self, workspace: str | Path, config: CodeIntelConfig | None = None,
                 *, database: Path | None = None, allowed: Callable[[str], bool] | None = None) -> None:
        self.workspace = Path(workspace).resolve()
        self.config = config or CodeIntelConfig()
        self.store = CodeStore(self.workspace, database)
        if self.config.exclude_paths != CodeIntelConfig().exclude_paths:
            suffix = hashlib.sha256(repr(self.config.exclude_paths).encode()).hexdigest()[:16]
            if not self.store.path.stem.endswith("-" + suffix):
                self.store.path = self.store.path.with_stem(self.store.path.stem + "-" + suffix)
        self.catalog = FileCatalog(self.store, self.config.exclude_paths)
        self._initialized = False
        self._lock = threading.RLock()
        self._background: asyncio.Task[Any] | None = None
        self._observer: Any = None
        self._closed = False
        self._admission = asyncio.Semaphore(self.config.max_concurrent_requests)
        self._active: dict[asyncio.Task[Any], QueryBudget] = {}
        self.watch_state = "not_started"
        self.allowed = allowed
        self.policy_key = ""
        self.cache = CodeCache(self.config.cache_entries)
        # Shared parse pool for large builds (created lazily, shut down on close).
        self._build_pool: Any | None = None
        self._build_pool_failed = False
        # Lazy optional semantic index (memory BGE-M3 bundle); None until probed.
        self._embedder: Any | None = None
        self._embedder_probed = False

    @contextmanager
    def _local_writer(self, budget: QueryBudget):
        while not self._lock.acquire(timeout=0.01):
            budget.check()
        try:
            budget.check()
            yield
        finally:
            self._lock.release()

    @contextmanager
    def _writer(self, budget: QueryBudget):
        with self._local_writer(budget):
            while True:
                budget.check()
                lock = FileLock(self.store.path.with_suffix(".writer.lock"), timeout=0)
                try:
                    lock.__enter__()
                    break
                except TimeoutError:
                    budget.cancelled.wait(0.005)
            try:
                budget.check()
                yield
            finally:
                lock.__exit__(None, None, None)

    def _initialize(self, budget: QueryBudget | None = None) -> None:
        if not self._initialized:
            budget = budget or QueryBudget(self.config)
            with self._local_writer(budget):
                if not self._initialized:
                    self.store.initialize()
                    with self._writer(budget):
                        self.catalog.configure_policy()
                    self._initialized = True

    def _parallel_workers(self) -> int:
        configured = int(getattr(self.config, "build_workers", 0) or 0)
        if configured >= 1:
            return configured
        cpus = os.cpu_count() or 2
        return max(2, min(cpus - 1, 8))

    def _build_executor(self) -> tuple[Any, int] | None:
        """Lazy shared parse pool for large builds; None when serial is forced/failed."""
        if self._build_pool_failed:
            return None
        workers = self._parallel_workers()
        if workers <= 1:
            return None
        if self._build_pool is None:
            try:
                from concurrent.futures import ProcessPoolExecutor

                self._build_pool = ProcessPoolExecutor(max_workers=workers)
            except Exception:  # noqa: BLE001 - serial drain remains fully functional
                logger.warning("parallel build pool unavailable; using serial drain", exc_info=True)
                self._build_pool_failed = True
                return None
        return self._build_pool, workers

    def _drain_pending(self, budget: QueryBudget, metrics: dict[str, int], remaining: int,
                       until: float | None) -> bool:
        """Route one drain slice to the parallel wave or the serial drain.

        Parallel pays off only for sizeable queues: small slices keep the proven
        serial path (no spawn overhead), and any pool failure flips a sticky flag
        so the rest of the process builds serially. Thresholds are checked before
        the pool is created so small builds never pay spawn cost.
        """
        if (
            remaining >= 64
            and not self._build_pool_failed
            and self._parallel_workers() > 1
        ):
            with self.store.connect() as db:
                pending_count = int(db.execute("SELECT COUNT(*) FROM pending").fetchone()[0])
            if pending_count >= 64:
                pool_ctx = self._build_executor()
                if pool_ctx is not None:
                    executor, workers = pool_ctx
                    try:
                        return update_pending_parallel(
                            self.store,
                            budget,
                            self.allowed,
                            chunk=min(remaining, workers * 32),
                            workers=workers,
                            executor=executor,
                            metrics=metrics,
                            until=until,
                        )
                    except (BudgetExceeded, TimeoutError):
                        raise
                    except Exception:  # noqa: BLE001 - unwritten files stay pending
                        logger.warning(
                            "parallel build wave failed; falling back to serial drain",
                            exc_info=True,
                        )
                        self._build_pool_failed = True
        return update_pending(
            self.store,
            budget,
            self.allowed,
            chunk=min(128, remaining),
            metrics=metrics,
            until=until,
        )

    @staticmethod
    async def _drain(tasks) -> bool:
        """Repeated cancellation must not detach a filesystem/SQLite worker."""
        pending = asyncio.gather(*tasks, return_exceptions=True)
        cancelled = False
        while not pending.done():
            try:
                await asyncio.shield(pending)
            except asyncio.CancelledError:
                cancelled = True
        return cancelled

    async def _run(self, work: Callable[[], Any], budget: QueryBudget) -> Any:
        if self._closed:
            raise RuntimeError("code service is closed")
        budget.check()
        admission = asyncio.create_task(self._admission.acquire())
        try:
            while not admission.done():
                budget.check()
                await asyncio.wait((admission,), timeout=min(0.05, max(0, budget.deadline - time.monotonic())))
            await admission
        except BaseException:
            if admission.done() and not admission.cancelled() and admission.exception() is None:
                self._admission.release()
            else:
                admission.cancel()
                await asyncio.gather(admission, return_exceptions=True)
            raise
        try:
            if self._closed:
                raise RuntimeError("code service is closed")
            budget.check()
            task = asyncio.create_task(asyncio.to_thread(work))
            self._active[task] = budget
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                budget.cancelled.set()
                await self._drain((task,))
                raise
            finally:
                self._active.pop(task, None)
        finally:
            self._admission.release()

    async def status(self) -> dict[str, Any]:
        budget = QueryBudget(self.config)
        def work() -> dict[str, Any]:
            self._initialize(budget)
            return {**self.store.status(), "watcher": self.watch_state}
        return await self._run(work, budget)

    async def catalog_ready(self) -> bool:
        budget = QueryBudget(self.config)
        def work() -> bool:
            self._initialize(budget)
            with self.store.connect() as db:
                return self.store.get(db, "catalog_complete") == "1"
        return await self._run(work, budget)

    async def has_pending_work(self) -> bool:
        budget = QueryBudget(self.config)
        def work() -> bool:
            self._initialize(budget)
            with self.store.connect() as db:
                return self.store.get(db, "catalog_complete") != "1" or db.execute("SELECT 1 FROM pending LIMIT 1").fetchone() is not None
        return await self._run(work, budget)

    async def glob_paths(self, arguments: dict[str, Any], *, scope: Any = None,
                         allowed: Callable[[str], bool] | None = None) -> Any:
        from agent_core.models import ToolResult
        budget = QueryBudget(self.config, scope)
        def work() -> ToolResult:
            self._initialize(budget)
            base = contained(self.workspace, str(arguments.get("path", ".")))
            relative = base.relative_to(self.workspace).as_posix()
            pattern = str(arguments["pattern"])
            limit = max(1, min(int(arguments.get("max_results", 200)), 2000))
            shown: list[str] = []
            reasons: list[str] = []
            versions: dict[str, Any] = {}
            with self.store.connect() as db:
                clauses, values = [], []
                if relative != ".":
                    clauses.append("path LIKE ? ESCAPE '\\'")
                    values.append(_like(relative) + "/%")
                sql = "SELECT path FROM files" + (" WHERE " + " AND ".join(clauses) if clauses else "")
                sql += " ORDER BY mtime_ns DESC,path LIMIT ?"
                db.set_progress_handler(lambda: int(time.monotonic() >= budget.deadline or budget.cancelled.is_set()), 1000)
                try:
                    for row in db.execute(sql, [*values, self.config.max_candidates + 1]):
                        budget.consume(candidates=1)
                        raw = str(row[0])
                        if excluded_path(raw, self.config.exclude_paths):
                            continue
                        path = (self.workspace / raw).relative_to(base).as_posix()
                        match = glob_match(path, pattern)
                        if not match or (allowed is not None and not allowed(raw)) or (self.allowed is not None and not self.allowed(raw)):
                            continue
                        if len(shown) >= limit:
                            reasons.append("max_results")
                            break
                        try:
                            _, version = read_snapshot(self.workspace, raw, budget)
                        except (OSError, ValueError, StaleEvidence):
                            reasons.append(f"unavailable:{raw}")
                            continue
                        budget.output(raw + json.dumps(version.to_dict()))
                        shown.append(raw)
                        versions[raw] = version.to_dict()
                except (BudgetExceeded, sqlite3.OperationalError) as exc:
                    if isinstance(exc, sqlite3.OperationalError) and "interrupt" not in str(exc):
                        raise
                    reasons.append(str(exc))
                finally:
                    db.set_progress_handler(None, 0)
                if db.execute("SELECT 1 FROM pending LIMIT 1").fetchone():
                    reasons.append("pending_updates")
            content = "\n".join(shown) or "No files matched."
            if reasons:
                content += "\n[partial listing: " + ", ".join(reasons[:5]) + "; remaining scope not checked]"
            return ToolResult("glob", content, metadata={"matches": len(shown), "truncated": bool(reasons),
                "file_versions": versions, "coverage": {"scope": relative, "complete": not reasons,
                "stop_reasons": reasons}, "usage": budget.usage()})
        return await self._run(work, budget)

    def _code_embedder_instance(self) -> Any | None:
        """Lazy shared embedding backend; None when the memory models are absent."""
        if not self._embedder_probed:
            from agent_core.codeintel.embeddings import CodeEmbedder

            self._embedder = CodeEmbedder.load()
            self._embedder_probed = True
        return self._embedder

    def _drain_embeddings(self, budget: QueryBudget, deadline: float) -> str | None:
        """Embed pending files when [codeintel] semantic_index is enabled."""
        if not self.config.semantic_index:
            return None
        embedder = self._code_embedder_instance()
        if embedder is None:
            return "semantic_unavailable: memory models not installed"
        from agent_core.codeintel.embeddings import drain_embeddings

        report = drain_embeddings(
            self.store,
            embedder,
            max_mb=self.config.semantic_max_mb,
            deadline=min(deadline, budget.deadline),
        )
        if report.get("quota"):
            return "semantic_quota: embedding index byte cap reached"
        return None

    async def _hybrid_search(self, request: SearchRequest, *, scope: Any = None,
                             allowed: Callable[[str], bool] | None = None) -> SearchPage:
        """Reciprocal-rank fusion of lexical (FTS bm25) and semantic recall.

        Both arms run under their own bounded budget and are fused with RRF
        (k=60), the standard rank-only fusion that needs no score calibration
        across retrieval systems. Per-arm provenance is preserved on the hit
        precision field. The fused view is single-shot by design: it answers
        "where should I look first", while deeper paging belongs to the
        underlying kinds.
        """
        from dataclasses import replace as _replace
        from agent_core.tracing import span as _trace_span

        if request.cursor:
            raise ValueError(
                "hybrid search is a single fused page; paginate with kind='text' or kind='semantic'"
            )
        with _trace_span("codeintel.search", kind="hybrid", query_words=len(request.query.split())):
            limit = max(1, min(request.limit, self.config.max_results))
            lexical_request = _replace(request, kind="text", terms_any=True)
            semantic_request = _replace(request, kind="semantic")
            lexical_page, semantic_page = await asyncio.gather(
                self.search(lexical_request, scope=scope, allowed=allowed),
                self.search(semantic_request, scope=scope, allowed=allowed),
            )
            k = 60.0
            fused: dict[tuple[str, int], dict[str, Any]] = {}
            for arm, page in (("bm25", lexical_page), ("embedding", semantic_page)):
                for rank, hit in enumerate(page.hits, 1):
                    entry = fused.setdefault(
                        (hit.path, hit.start_line or 0), {"hit": hit, "score": 0.0, "arms": []}
                    )
                    entry["score"] += 1.0 / (k + rank)
                    if arm not in entry["arms"]:
                        entry["arms"].append(arm)
            ordered = sorted(
                fused.values(),
                key=lambda entry: (-entry["score"], entry["hit"].path, entry["hit"].start_line or 0),
            )
            page = SearchPage()
            page.generation = lexical_page.generation or semantic_page.generation
            page.scan_complete = lexical_page.scan_complete and semantic_page.scan_complete
            for entry in ordered[:limit]:
                hit = entry["hit"]
                provenance = "hybrid:" + "+".join(sorted(entry["arms"]))
                page.hits.append(
                    _replace(hit, score=round(entry["score"], 6), precision=f"{provenance}:{hit.precision}")
                )
            for arm_page in (lexical_page, semantic_page):
                for reason in arm_page.coverage.reasons:
                    page.coverage.add_reason(reason)
                for advisory in arm_page.coverage.advisories:
                    if advisory not in page.coverage.advisories:
                        page.coverage.advisories.append(advisory)
                page.coverage.checked.extend(arm_page.coverage.checked)
                page.coverage.unchecked.extend(arm_page.coverage.unchecked)
            page.coverage.requested = [request.path or "."]
            page.coverage.unchecked.append(
                "hybrid fusion is single-shot RRF over bounded arms; paginate with the underlying kinds"
            )
            page.usage = {
                "lexical_hits": len(lexical_page.hits),
                "semantic_hits": len(semantic_page.hits),
                "fused_hits": len(page.hits),
            }
            return page

    def _semantic_search(self, request: SearchRequest, budget: QueryBudget,
                         allowed: Callable[[str], bool] | None, path: str) -> SearchPage:
        """Best-effort embedding recall over the semantic chunk index."""
        from agent_core.codeintel.embeddings import semantic_search

        page = SearchPage()
        page.coverage.requested = [path]
        page.coverage.checked = [f"{path} (semantic embeddings; returned files hash-verified)"]
        embedder = self._code_embedder_instance()
        if embedder is None:
            page.coverage.add_reason("semantic_unavailable: memory models not installed")
            page.usage = budget.usage()
            return page
        if not self.config.semantic_index:
            page.coverage.add_reason("semantic_index_disabled: set [codeintel] semantic_index = true and rebuild")
        with self.store.connect() as db:
            pending = int(db.execute("SELECT COUNT(*) FROM embedding_pending").fetchone()[0])
            total = int(db.execute("SELECT COUNT(*) FROM code_embeddings").fetchone()[0])
        if pending:
            page.coverage.add_reason(f"semantic_index_incomplete: {pending} files pending")
        if not total:
            page.coverage.add_reason("semantic_index_empty")
        limit = max(1, min(request.limit, self.config.max_results))
        hits = semantic_search(
            self.store,
            embedder,
            request.query,
            limit=limit * 2,
            path_prefix=path,
            module=request.modules[0] if request.modules else None,
        )
        emitted = 0
        try:
            for hit in hits:
                if emitted >= limit:
                    break
                budget.check()
                permitted = not (
                    (allowed is not None and not allowed(hit.path))
                    or (self.allowed is not None and not self.allowed(hit.path))
                )
                if not permitted:
                    if "permission_filtered" not in page.coverage.reasons:
                        page.coverage.add_reason("permission_filtered")
                    continue
                try:
                    data, version = read_snapshot(self.workspace, hit.path, budget)
                except (OSError, ValueError, UnicodeError, StaleEvidence) as exc:
                    page.coverage.add_reason(f"unavailable:{hit.path}:{type(exc).__name__}")
                    continue
                if version.sha256 != hit.digest:
                    page.coverage.add_reason(f"stale:{hit.path}")
                    continue
                lines = data.decode("utf-8", "replace").splitlines()
                excerpt_end = max(hit.end_line, hit.line)
                # Intent queries need breadth over depth: a lean excerpt (like the
                # per-line hits of other kinds) lets one budget carry several
                # ranked regions instead of a single fat one.
                text = "\n".join(lines[hit.line - 1 : excerpt_end])[:800]
                code_hit = CodeHit(
                    hit.path,
                    hit.line,
                    hit.end_line,
                    text,
                    version,
                    "semantic",
                    f"embedding:{embedder.fingerprint}",
                    excerpt_start_line=hit.line,
                    excerpt_end_line=excerpt_end,
                    score=round(hit.score, 4),
                )
                budget.output(json.dumps(asdict(code_hit), ensure_ascii=False))
                page.hits.append(code_hit)
                emitted += 1
        except BudgetExceeded as exc:
            # Same contract as every other kind: budget exhaustion is a coverage
            # fact with the hits already emitted, never a failed query.
            page.coverage.add_reason(str(exc))
        page.scan_complete = not pending
        page.coverage.complete = not pending and not page.coverage.reasons
        if not page.coverage.complete:
            page.coverage.unchecked.append("semantic recall is best-effort (embedding space, not exhaustive)")
        page.usage = budget.usage()
        return page

    async def ensure_index(self, *, scope: Any = None, reconcile: bool = False,
                           audit: bool = False, detailed: bool = True,
                           burst: bool = False) -> dict[str, Any]:
        """Advance the index one bounded maintenance slice.

        ``burst=True`` is the explicit build profile (CLI ``polaris code build``,
        scale benchmarks): the slice caps that keep an in-session maintenance
        tick friendly to concurrent queries (0.25s soft slices, ~128 files,
        narrow candidate windows) are widened, because a dedicated build has no
        concurrent readers to protect and the narrow caps otherwise dominate
        wall time on large trees (catalog discovery feeds the pending queue
        only a handful of files per slice).
        """
        if burst:
            limits = replace(self.config,
                             query_seconds=max(self.config.query_seconds, self.config.maintenance_seconds * 40),
                             max_files=max(min(self.config.max_files, 512), self.config.maintenance_files * 4),
                             max_candidates=self.config.max_candidates * 8)
        else:
            limits = replace(self.config, query_seconds=min(self.config.query_seconds, self.config.maintenance_seconds),
                             max_files=min(self.config.max_files, self.config.maintenance_files),
                             max_candidates=min(self.config.max_candidates, self.config.maintenance_files * 4))
        budget = QueryBudget(limits, scope)
        metrics = {"processed_files": 0, "unchanged_files": 0}
        # The hard budget keeps the raw query_seconds so an already-admitted file
        # can finish past the narrow soft slice (never starve mid-parse); burst
        # widens the soft slice instead, so there its (larger) limit is the cap.
        hard_deadline = min(budget.started + (limits.query_seconds if burst else self.config.query_seconds),
                            scope.deadline if scope is not None and scope.deadline is not None else float("inf"))

        def work() -> dict[str, Any]:
            reason = None
            replay_pending = True
            semantic_note = None
            try:
                self._initialize(budget)
                with self._writer(budget):
                    budget.check()
                    from agent_core.codeintel.changes import replay_commits
                    replay_pending = True  # A failed replay cannot certify an empty outbox.
                    replay_pending = replay_commits(self.store, budget=budget)
                    disk_bytes = sum(p.stat().st_size for p in
                                     (self.store.path, Path(str(self.store.path) + "-wal")) if p.exists())
                    if disk_bytes > self.config.max_index_bytes:
                        raise BudgetExceeded("index_disk_quota")
                    if reconcile:
                        self.catalog.start_reconcile()
                    if audit:
                        with self.store.connect() as db:
                            db.execute("INSERT OR IGNORE INTO pending SELECT path,'audit' FROM files")
                    # Commit progress in bounded chunks: a whole slice in one transaction
                    # held the SQLite write lock long enough to fail concurrent writers.
                    def drain() -> None:
                        nonlocal reason
                        while reason is None:
                            more = False
                            with self.store.batch():
                                try:
                                    remaining = limits.max_files - metrics["processed_files"]
                                    if remaining <= 0:
                                        reason = "maintenance_files"
                                        return
                                    until = budget.deadline
                                    # Finish one admitted file under the original hard budget;
                                    # do not starve files whose parse exceeds the soft slice.
                                    budget.deadline = hard_deadline
                                    try:
                                        more = self._drain_pending(budget, metrics, remaining, until)
                                    finally:
                                        budget.deadline = until
                                except (BudgetExceeded, TimeoutError) as exc:
                                    reason = str(exc)
                            if not more:
                                return
                    drain()
                    if reason is None:
                        self.catalog.advance(budget)
                    drain()
                    semantic_note = None
                    if reason is None:
                        semantic_note = self._drain_embeddings(budget, hard_deadline)
            except (BudgetExceeded, TimeoutError) as exc:
                reason = str(exc)
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc):
                    raise
                reason = "writer_busy"
            status = self.store.status() if detailed else self.store.maintenance_status()
            return {**status, "stop_reason": reason, "usage": budget.usage(), "maintenance": metrics, "replay_pending": replay_pending, "semantic_note": semantic_note}

        return await self._run(work, budget)

    async def publish_changes(self, changes: ChangeSet) -> None:
        budget = QueryBudget(self.config)
        def work() -> None:
            self._initialize(budget)
            paths = []
            for raw in changes.paths:
                try:
                    relative = contained(self.workspace, raw).relative_to(self.workspace).as_posix()
                    if not excluded_path(relative, self.config.exclude_paths):
                        paths.append(relative)
                except ValueError:
                    continue
            with self._writer(budget):
                self.store.enqueue(changes.event_id, tuple(paths), changes.source)
        await self._run(work, budget)

    async def validate_candidate(self, path, expected_version, anchor, symbol=None, *, scope=None,
                                 budget: QueryBudget | None = None):
        from agent_core.codeintel.candidates import validate_candidate
        budget = budget if budget is not None else QueryBudget(self.config, scope)
        def work():
            relative = contained(self.workspace, path).relative_to(self.workspace).as_posix()
            if self.allowed is not None and not self.allowed(relative):
                raise PermissionError("candidate is restricted by read policy")
            return validate_candidate(self.workspace, relative, expected_version, anchor, symbol, budget)
        return await self._run(work, budget)

    async def read_region(self, path: str, start: int = 1, limit: int = 200, *,
                          expected_version: dict[str, Any] | None = None, scope: Any = None,
                          budget: QueryBudget | None = None) -> CodeHit:
        budget = budget if budget is not None else QueryBudget(self.config, scope)
        def work() -> CodeHit:
            relative = contained(self.workspace, path).relative_to(self.workspace).as_posix()
            if self.allowed is not None and not self.allowed(relative):
                raise PermissionError("code path is restricted by read policy")
            data, version = read_snapshot(self.workspace, path, budget)
            if expected_version and (expected_version.get("sha256") != version.sha256
                                     or expected_version.get("worktree_id") != version.worktree_id
                                     or expected_version.get("path") != version.path):
                raise StaleEvidence("read version changed; retrieve current evidence")
            lines = data.decode("utf-8").splitlines()
            first = max(1, start)
            chosen: list[str] = []
            requested_end = min(len(lines), first - 1 + max(1, limit))
            for line in lines[first - 1:requested_end]:
                try:
                    budget.output(line + "\n")
                except BudgetExceeded:
                    break
                chosen.append(line)
            last = first + len(chosen) - 1
            truncated = last < len(lines)
            from agent_core.codeintel.modules import resolve_module
            with self.store.connect() as db:
                owner = resolve_module(db, version.path)
            return CodeHit(version.path, first if chosen else None, last if chosen else None,
                           "\n".join(chosen), version, module=owner,
                           excerpt_start_line=first if chosen else None, excerpt_end_line=last if chosen else None,
                           truncated=truncated, next_start_line=last + 1 if truncated else None)
        return await self._run(work, budget)

    async def search(self, request: SearchRequest, *, scope: Any = None,
                     allowed: Callable[[str], bool] | None = None,
                     budget: QueryBudget | None = None) -> SearchPage:
        if request.kind == "hybrid":
            return await self._hybrid_search(request, scope=scope, allowed=allowed)
        budget = budget if budget is not None else QueryBudget(self.config, scope)
        def stage(modules: tuple[str, ...] | None = None) -> SearchPage:
            page = self._search(request, budget, allowed, resolved_modules=modules)
            if (request.kind == "auto" and request.query.isidentifier() and not page.hits
                    and page.scan_complete and request.cursor is None):
                try:
                    budget.check()
                    fallback = self._search(request, budget, allowed, resolved_kind="text", resolved_modules=modules)
                    fallback.coverage.checked = page.coverage.checked + fallback.coverage.checked
                    for reason in page.coverage.reasons:
                        fallback.coverage.add_reason(reason)
                    for advisory in page.coverage.advisories:
                        if advisory not in fallback.coverage.advisories:
                            fallback.coverage.advisories.append(advisory)
                    fallback.coverage.complete = fallback.coverage.complete and not fallback.coverage.reasons
                    return fallback
                except BudgetExceeded as exc:
                    page.coverage.add_reason(str(exc))
            return page
        def work() -> SearchPage:
            page = stage()
            if request.expand_scope and request.modules and not page.hits and page.scan_complete and request.cursor is None:
                try:
                    budget.check()
                    wider = stage(())
                    wider.coverage.checked = page.coverage.checked + wider.coverage.checked
                    for reason in page.coverage.reasons:
                        wider.coverage.add_reason(reason)
                    wider.coverage.complete = wider.coverage.complete and not wider.coverage.reasons
                    wider.usage["scope_expansions"] = 1
                    return wider
                except BudgetExceeded as exc:
                    page.coverage.add_reason(str(exc))
            return page
        return await self._run(work, budget)

    def _search(self, request: SearchRequest, budget: QueryBudget,
                allowed: Callable[[str], bool] | None, *, resolved_kind: str | None = None,
                resolved_modules: tuple[str, ...] | None = None) -> SearchPage:
        from agent_core.tracing import span as _trace_span

        with _trace_span("codeintel.search", kind=resolved_kind or request.kind, ranked=getattr(request, "rank", True)):
            return self._search_impl(request, budget, allowed, resolved_kind=resolved_kind, resolved_modules=resolved_modules)

    def _search_impl(self, request: SearchRequest, budget: QueryBudget,
                allowed: Callable[[str], bool] | None, *, resolved_kind: str | None = None,
                resolved_modules: tuple[str, ...] | None = None) -> SearchPage:
        self._initialize(budget)
        from agent_core.codeintel.changes import replay_commits
        # This is an indexed outbox lookup, not a repository scan. Replay writes are
        # idempotent; a busy writer (chunked build, CLI, publish) must not fail the
        # query — hits are hash-verified against current bytes and pending rows are
        # already reflected in coverage.
        replay_note = None
        try:
            if replay_commits(self.store, budget=budget):
                replay_note = "commit_replay_pending"
        except (BudgetExceeded, sqlite3.OperationalError, TimeoutError, OSError, ValueError) as exc:
            replay_note = f"commit_replay_deferred:{type(exc).__name__}"
        path = contained(self.workspace, request.path).relative_to(self.workspace).as_posix()
        page = SearchPage()
        if replay_note is not None:
            page.coverage.add_reason(replay_note)
        modules = request.modules if resolved_modules is None else resolved_modules
        kind = resolved_kind or request.kind
        if kind == "auto":
            from agent_core.codeintel.backends import LANGUAGES
            kind = "path" if "/" in request.query or "*" in request.query or Path(request.query).suffix in LANGUAGES else "symbol" if request.query.isidentifier() else "text"
        if kind not in {"path", "text", "symbol", "references", "calls", "imports", "inherits", "package_dependency", "build_dependency", "local_dependency", "semantic"}:
            raise ValueError(f"unsupported query kind: {kind}")
        if kind == "semantic":
            return self._semantic_search(request, budget, allowed, path)
        if len(request.query) > 4096:
            raise ValueError("query exceeds 4096 characters")
        terms = [term for term in request.query.split() if term]
        if request.terms_any and not request.regex and len(terms) > 1:
            matcher = re.compile("|".join(re.escape(term) for term in terms),
                                 re.I if request.ignore_case else 0)
        else:
            matcher = re.compile(request.query if request.regex else re.escape(request.query),
                                 re.I if request.ignore_case else 0)
        signature_fields = {**asdict(request), "cursor": None, "store": str(self.store.path)}
        if request.expand_scope:
            # The task's working set may grow between pages. The cursor owns the
            # resolved scope; newly discovered modules must not change this query.
            signature_fields["modules"] = ()
        signature = hashlib.sha256(json.dumps(signature_fields, sort_keys=True).encode()).hexdigest()
        after = SearchPosition()
        query_generation = None
        if request.cursor:
            after, cursor = decode_cursor(request.cursor, signature)
            query_generation, kind = cursor["generation"], cursor["kind"]
            if request.expand_scope:
                modules = tuple(cursor["modules"])
            if kind not in {"path", "text", "symbol", "references", "calls", "imports", "inherits", "package_dependency", "build_dependency", "local_dependency", "semantic"}:
                raise ValueError("invalid cursor strategy")
        progress = after
        page.coverage.requested = [f"module:{name} under {path}" for name in modules] or [path]
        limit = max(1, min(request.limit, self.config.max_results))
        exhausted = True
        # Relevance ranking applies to symbol and FTS text windows. Regex/ignore-case
        # text scans keep their isolated matcher path and stay unranked.
        fts_text = (
            kind == "text"
            and not request.regex
            and not request.ignore_case
            and len(request.query) >= 3
        )
        ranked = bool(getattr(request, "rank", True)) and (kind == "symbol" or fts_text)
        with self.store.connect() as db:
            db.execute("BEGIN")
            page.generation = int(self.store.get(db, "generation"))
            if self.store.get(db, "parser_fingerprint") != self.store.parser_fingerprint:
                page.coverage.add_reason("parser_changed; reopen the index service")
                return page
            if query_generation is not None and query_generation != page.generation:
                # A moved index mid-pagination is a coverage fact, not a tool error:
                # return an empty page that tells the caller to restart from cursor=None.
                page.coverage.add_reason("generation_changed; restart pagination without cursor")
                page.usage = budget.usage()
                return page
            if self.store.get(db, "catalog_complete") != "1":
                page.coverage.add_reason("catalog_incomplete: run code index build")
            if db.execute("SELECT 1 FROM pending LIMIT 1").fetchone():
                page.coverage.add_reason("pending_updates")
            if self.store.get(db, "scan_error") != "0":
                page.coverage.add_reason("unreadable_catalog_entries")
            if after.ranked > 0:
                # Ranked pagination re-ranks the whole candidate window and skips by
                # offset; a path-based resume would silently drop better candidates.
                clauses = ["1=1"]
                args: list[Any] = []
            else:
                clauses = ["f.path > ?" if after.file_complete else "f.path >= ?"]
                args = [after.path]
            if path != ".":
                clauses.append("(f.path=? OR f.path LIKE ? ESCAPE '\\')")
                args.extend([path, _like(path) + "/%"])
            if modules:
                chosen = modules[:self.config.max_shards]
                clauses.append("f.module IN (" + ",".join("?" for _ in chosen) + ")")
                args.extend(chosen)
                if len(chosen) < len(modules):
                    page.coverage.add_reason("max_shards")
                    page.coverage.unchecked.extend(modules[len(chosen):])
            if request.language:
                clauses.append("f.language=?")
                args.append(request.language)
            join, extra = "", "0 AS match_line, 0 AS match_end, '' AS match_name, '' AS precision"
            fact_id = "0"
            relation_fields = "'' AS source_symbol,'' AS target_symbol"
            if kind == "path":
                if any(char in request.query for char in "*?["):
                    clauses.append("(f.path GLOB ? OR f.path GLOB ?)")
                    args.extend([request.query, request.query.removeprefix("**/")])
                else:
                    clauses.append("f.path LIKE ? ESCAPE '\\'")
                    args.append("%" + _like(request.query) + "%")
            elif kind == "symbol":
                join = "JOIN symbols s ON s.file_id=f.id"
                fact_id = "s.rowid"
                clauses.extend(["f.state='ready'", "(s.name=? OR s.qualified=?)"])
                args.extend([request.query, request.query])
                # Force selective symbol discovery before module/file joins. Without
                # this prefilter SQLite may visit every symbol in a module.
                clauses.append("f.id IN (SELECT file_id FROM symbols WHERE name=? OR qualified=?)")
                args.extend([request.query, request.query])
                extra = ("s.line AS match_line,s.end_line AS match_end,s.qualified AS match_name,"
                         "'syntax_definition' AS precision,s.kind AS symbol_kind,s.name AS symbol_name")
            elif kind in {"references", "calls", "imports", "inherits", "package_dependency", "build_dependency"}:
                join = "JOIN edges e ON e.file_id=f.id"
                fact_id = "e.rowid"
                column = "e.source" if request.direction == "outgoing" else "e.target"
                clauses.extend(["f.state='ready'", "e.kind=?", f"({column}=? OR {column} LIKE ? ESCAPE '\\')"])
                args.extend([kind, request.query, "%." + _like(request.query)])
                extra = "e.line AS match_line,e.line AS match_end,e.target AS match_name,e.precision AS precision"
                relation_fields = "e.source AS source_symbol,e.target AS target_symbol"
            elif kind == "local_dependency":
                # Static workspace/local-package graph edges recorded per manifest;
                # workspace_member_scope rows are glob markers, never evidence.
                join = "JOIN package_links pl ON pl.manifest=f.path"
                fact_id = "pl.rowid"
                clauses.append("pl.resolution != 'workspace_member_scope'")
                if request.direction == "outgoing":
                    clauses.append("(pl.from_name=? OR pl.from_root=?)")
                    args.extend([request.query, request.query])
                else:
                    clauses.append("(pl.to_name=? OR pl.to_root=?)")
                    args.extend([request.query, request.query])
                extra = ("pl.line AS match_line,pl.line AS match_end,pl.to_name AS match_name,"
                         "CASE pl.resolution WHEN 'unresolved' THEN 'manifest_unresolved:' || pl.reason "
                         "ELSE 'manifest_local:' || pl.resolution END AS precision")
                relation_fields = "pl.from_name AS source_symbol,COALESCE(pl.to_root, pl.to_name) AS target_symbol"
            elif kind == "text":
                clauses.append("f.state IN ('ready','text_only')")
                if fts_text and self.store.get(db, "fts") == "1":
                    if ranked:
                        # Joined FTS exposes bm25() for ranking; the subquery form
                        # (unranked) cannot. Same MATCH, same candidates. FTS5
                        # requires the real table name in MATCH (no alias).
                        join = "JOIN text_fts ON text_fts.rowid = f.id"
                        clauses.append("text_fts MATCH ?")
                        extra = extra + ",bm25(text_fts) AS fts_rank"
                    else:
                        clauses.append("f.id IN (SELECT rowid FROM text_fts WHERE text_fts MATCH ?)")
                    if request.terms_any and len(terms) > 1:
                        # ANY-term recall for natural-language queries: a contiguous
                        # phrase almost never appears in code, while bm25 still
                        # scores rarer/more-frequent-term files higher.
                        args.append(" OR ".join('"' + term.replace('"', '""') + '"' for term in terms))
                    else:
                        args.append('"' + request.query.replace('"', '""') + '"')
                else:
                    # Without FTS candidates there is nothing to score on.
                    ranked = False
            if fact_id != "0" and after.path and not after.file_complete and after.ranked == 0:
                line_column = "s.line" if kind == "symbol" else "pl.line" if kind == "local_dependency" else "e.line"
                clauses.append(f"(f.path > ? OR {line_column} > ? OR ({line_column} = ? AND {fact_id} > ?))")
                args.extend([after.path, after.line, after.line, after.fact])
            # A bounded query can never imply absence in skipped/unsupported files.
            if db.execute("SELECT 1 FROM files WHERE state='skipped' LIMIT 1").fetchone():
                page.coverage.add_reason("excluded_unindexable_files")
            if kind not in {"path", "text"}:
                advisory = ("static manifest workspace/local-package resolution; external registries and executed builds excluded"
                            if kind == "local_dependency" else
                            "python_syntax_only; dynamic and other-language relations unresolved")
                if advisory not in page.coverage.advisories:
                    page.coverage.advisories.append(advisory)
            sql = "SELECT f.path,f.hash,f.revision,f.module,f.state,f.mtime_ns," + extra + "," + relation_fields + "," + fact_id + " AS fact_id FROM files f " + join
            sql += " WHERE " + " AND ".join(clauses) + " ORDER BY f.path,match_line,fact_id LIMIT ?"
            args.append(self.config.max_candidates + 1)
            db.set_progress_handler(lambda: int(time.monotonic() >= budget.deadline or budget.cancelled.is_set()
                                               or (budget.scope is not None and budget.scope.cancelled())), 1000)
            verified: dict[str, tuple[list[str], Any]] = {}
            regex_candidates: list[tuple[str, str, int, str, bool]] = []
            row_sequence: Iterable[Any]
            if ranked:
                # Same bounded window as the path-ordered query, re-ordered by
                # relevance. Ranking is total and deterministic, so resuming by
                # offset re-ranks identically on the next page.
                from agent_core.codeintel.ranking import (
                    module_of,
                    symbol_row_key,
                    symbol_score,
                    text_row_key,
                    text_score,
                )

                fetched = list(db.execute(sql, args))
                scored: list[tuple[tuple, float, Any]] = []
                if kind == "symbol":
                    ref_rows = db.execute(
                        "SELECT target, COUNT(*) FROM edges WHERE target = ? OR target LIKE ? ESCAPE '\\' GROUP BY target",
                        (request.query, "%." + _like(request.query)),
                    ).fetchall()
                    ref_map = {str(target): int(count) for target, count in ref_rows}
                    # Import in-degree per candidate module: the attributable
                    # popularity signal that discriminates duplicate definitions.
                    candidate_modules = sorted({module_of(str(row["path"])) for row in fetched})
                    module_refs: dict[str, int] = {}
                    for start in range(0, len(candidate_modules), 500):
                        chunk = candidate_modules[start : start + 500]
                        marks = ",".join("?" for _ in chunk)
                        for target, count in db.execute(
                            "SELECT target, COUNT(*) FROM edges "
                            f"WHERE kind='imports' AND target IN ({marks}) GROUP BY target",
                            chunk,
                        ):
                            module_refs[str(target)] = int(count)
                for row in fetched:
                    if kind == "symbol":
                        name = str(row["symbol_name"])
                        qualified = str(row["match_name"])
                        ref_name = sum(
                            count for target, count in ref_map.items()
                            if target == name or target.endswith("." + name)
                        )
                        ref_qualified = sum(
                            count for target, count in ref_map.items()
                            if target == qualified or target.endswith("." + qualified)
                        )
                        refs_module = module_refs.get(module_of(str(row["path"])), 0)
                        scored.append((
                            symbol_row_key(
                                request.query,
                                name=name,
                                qualified=qualified,
                                kind=str(row["symbol_kind"]),
                                path=str(row["path"]),
                                line=int(row["match_line"]),
                                fact=int(row["fact_id"]),
                                refs_module=refs_module,
                                refs_qualified=ref_qualified,
                                refs_name=ref_name,
                                mtime_ns=int(row["mtime_ns"]),
                            ),
                            symbol_score(refs_module, ref_qualified, ref_name),
                            row,
                        ))
                    else:
                        rank_value = float(row["fts_rank"])
                        scored.append((
                            text_row_key(
                                bm25_rank=rank_value,
                                path=str(row["path"]),
                                line=int(row["match_line"]),
                                fact=int(row["fact_id"]),
                            ),
                            text_score(rank_value),
                            row,
                        ))
                scored.sort(key=lambda item: item[0])
                row_sequence = iter(scored)
            else:
                row_sequence = ((None, None, row) for row in db.execute(sql, args))
            ranked_pos = 0
            # Mutable scratch for the resume position: text scans mark every
            # line, and SearchPosition is frozen, so a fresh dataclass per line
            # dominated ranked latency on duplicate-heavy corpora. Materialized
            # into one SearchPosition when the scan loop exits.
            resume: list[Any] = [after.path, after.line, after.fact, after.file_complete, after.ranked]

            def mark(path: str = "", line: int = 0, fact: int = 0, *,
                     file_complete: bool = False, row_offset: int = 0) -> None:
                resume[0], resume[1], resume[2] = path, line, fact
                resume[3] = file_complete
                resume[4] = ranked_pos + row_offset if ranked else 0

            try:
                for _key, row_score, row in row_sequence:
                    if ranked and ranked_pos < after.ranked:
                        # Rows before the resume offset were fetched (and budgeted)
                        # on the previous page; never charge them twice.
                        ranked_pos += 1
                        continue
                    ranked_pos += 1
                    budget.consume(candidates=1)
                    raw = str(row["path"])
                    permitted = not ((allowed is not None and not allowed(raw)) or (self.allowed is not None and not self.allowed(raw)))
                    excluded = excluded_path(raw, self.config.exclude_paths)
                    if not permitted:
                        if "permission_filtered" not in page.coverage.reasons:
                            page.coverage.add_reason("permission_filtered")
                    if kind == "text" and request.regex:
                        # Do not advance scan progress while collecting/feeding:
                        # the matcher must acknowledge each completed file first.
                        regex_candidates.append((raw, str(row["hash"]), int(row["revision"]), str(row["module"]), permitted and not excluded))
                        continue
                    if not permitted or excluded:
                        mark(raw, file_complete=True)
                        continue
                    if kind == "path":
                        if any(char in request.query for char in "*?["):
                            # Component-aware semantics, same as the glob tool.
                            if not glob_match(raw, request.query):
                                mark(raw, file_complete=True)
                                continue
                        elif request.query not in raw:
                            mark(raw, file_complete=True)
                            continue
                    if raw not in verified:
                        try:
                            data, version = read_snapshot(self.workspace, raw, budget, revision=int(row["revision"]))
                            if kind != "path" and version.sha256 != row["hash"]:
                                page.coverage.add_reason(f"stale:{raw}")
                                mark(raw, file_complete=True)
                                continue
                            verified[raw] = (self.cache.lines(version.sha256, data), version)
                        except (OSError, ValueError, UnicodeError, StaleEvidence) as exc:
                            page.coverage.add_reason(f"unavailable:{raw}:{type(exc).__name__}")
                            mark(raw, file_complete=True)
                            continue
                    lines, version = verified[raw]
                    hits: Iterable[tuple[int, int, str]]
                    if kind == "path":
                        hits = [(0, 0, raw)]
                    elif kind == "text":
                        # Include non-matching lines in scan progress too. An empty
                        # partial page can then resume beyond work already done.
                        hits = ((i, i, line) for i, line in enumerate(lines, 1))
                    else:
                        first, last = int(row["match_line"]), int(row["match_end"])
                        hits = [(first, last, "\n".join(lines[first - 1:min(last, first + 10)]))]
                    for first, last, text in hits:
                        if kind == "text" and raw == after.path and first <= after.line:
                            continue
                        budget.check()
                        if kind == "text" and not matcher.search(text):
                            mark(raw, first, row_offset=-1)
                            continue
                        if len(page.hits) >= limit:
                            exhausted = False
                            raise BudgetExceeded("max_results")
                        excerpt_end = min(last, first + 10) if kind not in {"path", "text"} else last
                        hit = CodeHit(raw, first or None, last or None, text, version, kind,
                                      str(row["precision"]) or "literal", str(row["module"]),
                                      row["source_symbol"] or None, row["target_symbol"] or None,
                                      excerpt_start_line=first or None, excerpt_end_line=excerpt_end or None,
                                      truncated=excerpt_end < last, next_start_line=excerpt_end + 1 if excerpt_end < last else None,
                                      symbol=symbol_reference(version, row["match_name"], row["symbol_kind"], first, last,
                                          self.store.parser_fingerprint) if kind == "symbol" else None,
                                      score=row_score if ranked else None)
                        budget.output(json.dumps(asdict(hit), ensure_ascii=False))
                        page.hits.append(hit)
                        if ranked and kind == "text":
                            # Resume inside this file: same ranked row, skip lines
                            # already emitted (after.line on the next page).
                            mark(raw, first, row_offset=-1)
                        else:
                            mark(raw, first, int(row["fact_id"]))
                    if kind in {"path", "text"}:
                        mark(raw, file_complete=True)
                    # Cache only the current file, not the entire query's source text.
                    verified = {raw: verified[raw]}
            except BudgetExceeded as exc:
                exhausted = False
                page.coverage.add_reason(str(exc))
            except sqlite3.OperationalError as exc:
                if "interrupt" not in str(exc):
                    raise
                exhausted = False
                if budget.scope is not None and budget.scope.cancelled():
                    budget.scope.raise_if_cancelled()
                page.coverage.add_reason("sql_interrupted_or_deadline")
            finally:
                db.set_progress_handler(None, 0)
            progress = SearchPosition(
                resume[0], resume[1], resume[2], file_complete=resume[3], ranked=resume[4]
            )
        if kind == "text" and request.regex and regex_candidates:
            from agent_core.codeintel.scanning import regex_files
            versions: dict[str, tuple[Any, str]] = {}

            def produce() -> Iterable[tuple[str, bytes]]:
                for raw, expected_hash, revision, module_name, eligible in regex_candidates:
                    if not eligible:
                        yield raw, b""
                        continue
                    try:
                        data, version = read_snapshot(self.workspace, raw, budget, revision=revision)
                    except (OSError, ValueError, UnicodeError, StaleEvidence) as exc:
                        page.coverage.add_reason(f"unavailable:{raw}:{type(exc).__name__}")
                        yield raw, b""
                        continue
                    if version.sha256 != expected_hash:
                        page.coverage.add_reason(f"stale:{raw}")
                        yield raw, b""
                        continue
                    versions[raw] = (version, module_name)
                    yield raw, data

            def add_hit(raw: str, first: int, text: str) -> None:
                nonlocal progress
                if raw == after.path and first <= after.line:
                    return
                if len(page.hits) >= limit:
                    raise BudgetExceeded("max_results")
                version, module_name = versions[raw]
                hit = CodeHit(raw, first, first, text, version, kind, "literal", module_name,
                              excerpt_start_line=first, excerpt_end_line=first)
                budget.output(json.dumps(asdict(hit), ensure_ascii=False))
                page.hits.append(hit)
                progress = SearchPosition(raw, first)

            def file_complete(raw: str) -> None:
                nonlocal progress
                progress = SearchPosition(raw, file_complete=True)

            try:
                with closing(regex_files(request.query, produce, self.workspace, budget,
                                         request.ignore_case, on_file_complete=file_complete)) as matches:
                    for raw, first, text in matches:
                        budget.check()
                        add_hit(raw, first, text)
            except BudgetExceeded as exc:
                exhausted = False
                page.coverage.add_reason(str(exc))
            except OSError as exc:
                # Never run an unbounded regex in-process after isolation fails.
                exhausted = False
                page.coverage.add_reason(f"regex_engine_failed:{type(exc).__name__}")
        checked_scopes = [f"module:{name} under {path}" for name in modules[:self.config.max_shards]] or [path]
        page.coverage.checked = [value + " (indexed candidates; returned files hash-verified)" for value in checked_scopes]
        page.scan_complete = exhausted
        page.coverage.complete = exhausted and not page.coverage.reasons
        if not page.coverage.complete:
            page.coverage.unchecked.extend(value + " (remaining, pending, or unindexed candidates)" for value in checked_scopes)
        if not exhausted and progress != after:
            page.cursor = progress.cursor(query=signature, generation=page.generation, kind=kind, modules=modules)
        elif not exhausted:
            page.coverage.add_reason("no_scan_progress; narrow scope or increase the exhausted budget before retrying")
        page.usage = budget.usage()
        return page

    async def expand_relations(self, seeds: list[str], *, relation: str = "references", depth: int = 1,
                               scope: Any = None, direction: str = "incoming", path: str = ".",
                               modules: tuple[str, ...] = (), allowed: Callable[[str], bool] | None = None,
                               budget: QueryBudget | None = None) -> SearchPage:
        budget = budget if budget is not None else QueryBudget(self.config, scope)
        def work() -> SearchPage:
            result = SearchPage()
            frontier, visited = list(seeds), set()
            try:
                for _ in range(min(max(1, depth), self.config.max_depth)):
                    next_frontier = []
                    for seed in frontier:
                        if seed in visited:
                            continue
                        visited.add(seed)
                        page = self._search(SearchRequest(seed, kind=relation, path=path, modules=modules,
                                                          direction=direction), budget, allowed)
                        result.generation = page.generation
                        result.coverage.reasons.extend(page.coverage.reasons)
                        for hit in page.hits:
                            budget.consume(edges=1)
                            result.hits.append(hit)
                            if len(result.hits) >= self.config.max_results:
                                raise BudgetExceeded("max_results")
                            symbol = hit.source_symbol if direction == "incoming" else hit.target_symbol
                            if symbol:
                                next_frontier.append(symbol)
                    frontier = next_frontier
            except BudgetExceeded as exc:
                result.coverage.add_reason(str(exc))
            result.coverage.requested = seeds
            if depth > self.config.max_depth:
                result.coverage.add_reason("max_depth")
            result.coverage.checked = sorted(visited)
            result.coverage.unchecked = frontier
            result.coverage.complete = False  # syntactic graph is not a proof of complete resolution
            result.usage = budget.usage()
            return result
        return await self._run(work, budget)

    async def close(self) -> None:
        self._closed = True
        cancelled = False
        if self._background is not None:
            self._background.cancel()
            cancelled |= await self._drain((self._background,))
            self._background = None
        if self._observer is not None:
            self._observer.stop()
            cancelled |= await self._drain((asyncio.create_task(asyncio.to_thread(self._observer.join, 2)),))
            self._observer = None
        active = tuple(self._active)
        for task in active:
            self._active[task].cancelled.set()
        cancelled |= await self._drain(active)
        if self._build_pool is not None:
            pool, self._build_pool = self._build_pool, None
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except Exception:  # noqa: BLE001 - a broken pool must not break close()
                logger.debug("build pool shutdown failed", exc_info=True)
        self.catalog.close()
        cancelled |= await self._drain((asyncio.create_task(asyncio.to_thread(self.store.close)),))
        if cancelled:
            raise asyncio.CancelledError
