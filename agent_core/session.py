"""Per-run session state shared across tools within a single ``ReActAgent.run()``.

Most tools need nothing beyond a workspace path (see ``WorkspacePathMixin``). A few
need *more*: the task-planning tool needs a mutable to-do list that persists across
tool turns, and the sub-agent (``dispatch_agent``) tool needs a way to spawn a fresh
``ReActAgent``. Threading those through the existing "just a workspace" seam would be
awkward, so they hang off a single ``SessionContext`` the agent owns and binds into
any session-aware tool.

This module deliberately imports nothing from ``agent_core.react`` or
``agent_core.tools`` — the sub-agent factory is injected by ``ReActAgent`` as a plain
callable, so there is no import cycle.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import time
from typing import Any

# Cap on the recently-read file snapshots kept on a session (Phase 3E). Only the most
# recent handful are ever re-injected after compaction, so a small bound is plenty and
# keeps a many-file run from growing the dict unboundedly.
_MAX_READ_FILE_STATE = 20

# Allowed to-do states, mirroring Claude Code's TodoWrite.
VALID_TODO_STATUS = frozenset({"pending", "in_progress", "completed"})
_TODO_MARK = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}


@dataclass(frozen=True, slots=True)
class SessionDescriptor:
    """Frozen contract: stable identity of one resumable session and its owning project.

    ``session_id`` + ``workspace`` + ``transcript_path`` + ``project_id`` together
    identify who owns a transcript and its recovery journals; the descriptor is
    immutable for the lifetime of a session and is the only acceptable source of
    these values (never re-derive them from the current cwd at use time).
    """

    session_id: str
    workspace: Path
    transcript_path: Path | None = None
    project_id: str = ""

    def __post_init__(self) -> None:
        from agent_core.transcript import sanitize_project

        workspace = self.workspace.resolve()
        object.__setattr__(self, "workspace", workspace)
        object.__setattr__(self, "project_id", self.project_id or sanitize_project(workspace))
        if self.transcript_path is not None:
            object.__setattr__(self, "transcript_path", self.transcript_path.resolve())


@dataclass(frozen=True, slots=True)
class SessionSelection:
    """Decision returned by CLI/chat session resolution."""

    action: str
    descriptor: SessionDescriptor
    history: tuple[Any, ...] = ()
    seed: tuple[Any, ...] = ()


@dataclass(slots=True)
class SessionRetentionConfig:
    enabled: bool = True
    transcript_days: int = 90
    max_transcripts_per_project: int = 200
    preserve_tagged: bool = True
    terminal_journal_days: int = 7
    max_terminal_journals_per_session: int = 500
    scan_interval_seconds: int = 86_400

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "SessionRetentionConfig":
        from agent_core.config import overlay_dataclass

        config = overlay_dataclass(cls(), data)
        config.transcript_days = max(1, int(config.transcript_days))
        config.max_transcripts_per_project = max(
            1, int(config.max_transcripts_per_project)
        )
        config.terminal_journal_days = max(1, int(config.terminal_journal_days))
        config.max_terminal_journals_per_session = max(
            1, int(config.max_terminal_journals_per_session)
        )
        config.scan_interval_seconds = max(60, int(config.scan_interval_seconds))
        return config


@dataclass(slots=True)
class DurableHead:
    """Frozen contract: separate live conversation state from the last confirmed transcript record.

    - ``memory_head_id``: head of the in-memory chain (may be ahead of disk).
    - ``durable_head_id``: head of the last record confirmed written to the
      transcript; it must never advance past a failed write.
    - ``persistence_degraded``: sticky once set — after a transcript write failure
      the durable head freezes and the run reports the degradation instead of
      silently building on a broken chain.
    """

    memory_head_id: str | None = None
    durable_head_id: str | None = None
    persistence_degraded: bool = False
    first_error: str | None = None
    operation: str | None = None


@dataclass(slots=True)
class SessionRuntime:
    """Frozen contract: all mutable state and owned resources for one active session.

    Resume semantics (see ``ReActAgent.resume_loaded_session``): build a complete
    new runtime (context, transcript, permissions, supervisor, executor), close
    the old one, then swap the agent's pointers in one step. Session-scoped
    grants and state never survive a resume: session permission rules, session
    allow-lists, todos, plan state, approved workflow digests, read-file state,
    scheduler jobs, and session counters all belong to the old runtime and die
    with it.
    """

    descriptor: SessionDescriptor
    context: "SessionContext"
    transcript: Any | None = None
    permissions: Any | None = None
    process_supervisor: Any | None = None
    scheduler_store: Any | None = None
    counters: dict[str, int] = field(default_factory=dict)
    durable_head: DurableHead = field(default_factory=DurableHead)
    created_at: float = field(default_factory=time.monotonic)
    closed: bool = False

    async def close(self) -> None:
        """Idempotently stop only resources owned by this session."""

        if self.closed:
            return
        self.closed = True
        from agent_core.codeintel.runtime import release_service
        await release_service(self.context)
        if self.context.background_tasks is not None:
            with contextlib.suppress(Exception):
                await self.context.background_tasks.close()
        if self.transcript is not None:
            close_transcript = getattr(self.transcript, "close", None)
            if callable(close_transcript):
                with contextlib.suppress(Exception):
                    close_transcript()
        if self.process_supervisor is not None:
            with contextlib.suppress(Exception):
                await self.process_supervisor.shutdown()
        if self.scheduler_store is not None:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(
                    self.scheduler_store.delete_session_jobs,
                    self.context.session_id,
                    self.context.agent_id,
                )
        if self.context.verifier_workspace is not None:
            await self.context.verifier_workspace.close()
            self.context.verifier_workspace = None
        lsp_manager = self.context.lsp_manager
        close = getattr(lsp_manager, "close", None)
        if callable(close):
            with contextlib.suppress(Exception):
                value = close()
                if asyncio.iscoroutine(value):
                    await value


@dataclass(slots=True)
class PlanState:
    active: bool = False
    previous_mode: str | None = None
    artifact_path: Path | None = None

    def enter(self, previous_mode: str, artifact_path: Path) -> None:
        if not self.active:
            self.previous_mode = previous_mode
        self.active = True
        self.artifact_path = artifact_path

    def clear(self) -> None:
        self.active = False
        self.previous_mode = None
        self.artifact_path = None


class PlanArtifactStore:
    """Agent-owned plan storage; callers never choose an arbitrary output path."""

    def __init__(self, root: str | Path | None = None) -> None:
        if root is None:
            try:
                base = Path.home()
            except RuntimeError:  # embedded/restricted environments may have no HOME
                base = Path.cwd()
            self.root = base / ".polaris" / "plans"
        else:
            self.root = Path(root).expanduser()

    def path_for(self, session_id: str, agent_id: str) -> Path:
        safe_session = _safe_plan_component(session_id or "session")
        safe_agent = _safe_plan_component(agent_id or "leader")
        return self.root / f"{safe_session}-{safe_agent}.md"

    def write(self, path: Path, content: str) -> None:
        encoded = content.encode("utf-8")
        if len(encoded) > 256 * 1024:
            raise ValueError("plan artifact exceeds the 256 KiB limit")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_bytes(encoded)
        try:
            os.chmod(temporary, 0o600)
        except OSError:
            pass
        temporary.replace(path)

    def read(self, path: Path | None) -> str | None:
        if path is None or not path.is_file():
            return None
        try:
            return path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return None


def _safe_plan_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip(".-")
    return cleaned[:80] or "unknown"


@dataclass(slots=True)
class Todo:
    content: str
    status: str = "pending"


class TodoStore:
    """A mutable, per-run to-do list the model overwrites wholesale via ``update_todos``."""

    def __init__(self) -> None:
        self._items: list[Todo] = []

    def replace(self, raw: object) -> list[Todo]:
        """Replace the whole list from a sequence of ``{content, status}`` mappings.

        Empty-content entries are dropped and unknown statuses fall back to
        ``pending`` so a sloppy model call can't corrupt the store.
        """
        items: list[Todo] = []
        if isinstance(raw, list):
            for entry in raw:
                if not isinstance(entry, dict):
                    continue
                content = str(entry.get("content", "")).strip()
                if not content:
                    continue
                status = str(entry.get("status", "pending"))
                if status not in VALID_TODO_STATUS:
                    status = "pending"
                items.append(Todo(content, status))
        self._items = items
        return list(self._items)

    def items(self) -> list[Todo]:
        return list(self._items)

    def render(self) -> str:
        if not self._items:
            return "(no todos)"
        return "\n".join(f"{_TODO_MARK.get(t.status, '[ ]')} {t.content}" for t in self._items)


@dataclass(slots=True)
class SessionContext:
    """State shared across tools for the lifetime of one ``run()``.

    ``subagent_factory`` is injected by ``ReActAgent`` (a closure over the agent) so
    ``dispatch_agent`` can spawn a child without importing the agent class. ``ui_notify``
    lets a tool surface a change (e.g. updated todos) to the live UI without holding a
    UI reference. ``depth``/``max_depth`` bound recursive sub-agent spawning.
    """

    workspace: Path = field(default_factory=lambda: Path.cwd().resolve())
    # Identifier of the resumable session transcript this run writes to. Threaded through
    # to sub-agents so their sidechain transcripts nest under the parent session dir.
    session_id: str = ""
    agent_id: str = "leader"
    parent_agent_id: str | None = None
    todos: TodoStore = field(default_factory=TodoStore)
    # Async factories: children are awaited on the shared event loop so several
    # children's API calls overlap (bounded by the shared provider gate). The trailing
    # ``str | None`` is an optional per-spawn model override (None → inherit the parent's
    # model); each spawn call chooses independently, so one leader can fan out a mix of
    # Haiku/Sonnet/Opus children.
    subagent_factory: Callable[..., Awaitable[str]] | None = None
    teammate_factory: Callable[..., Awaitable[str]] | None = None
    subagent_result_factory: Callable[..., Awaitable[Any]] | None = None
    teammate_result_factory: Callable[..., Awaitable[Any]] | None = None
    team_store: Any | None = None
    agent_name: str = "leader"
    team_id: str | None = None
    # Run id of the agent that spawned this one, for reconstructing concurrent
    # fan-out from the per-run JSONL logs. ``None`` for the top-level agent.
    parent_run_id: str | None = None
    ui_notify: Callable[[list[Todo]], None] | None = None
    # Per-run skill registry (loaded at agent startup), read by the ``skill`` tool to
    # resolve a model-invoked skill by name. ``None``/empty when skills are disabled or
    # none were found; ``Any`` to avoid importing the skills package into this seam.
    skills: Any | None = None
    # Run-log location for the active run, so a programmatic skill (e.g. ``debug``) can
    # read this run's JSONL events. ``run_id`` is the JSONLRunLogger's id.
    run_dir: str = "runs"
    run_id: str = ""
    plan_state: PlanState = field(default_factory=PlanState)
    plan_store: PlanArtifactStore = field(default_factory=PlanArtifactStore)
    permission_mode_setter: Callable[..., object] | None = None
    permission_grant_setter: Callable[[str], object] | None = None
    permission_workspace_setter: Callable[[Path], None] | None = None
    workspace_binding_setter: Callable[[Path], Awaitable[None]] | None = None
    registered_tool_names: frozenset[str] = frozenset()
    process_supervisor: Any | None = None
    background_tasks: Any | None = None
    lsp_manager: Any | None = None
    verifier_workspace: Any | None = None
    worktree_manager: Any | None = None
    mcp_manager: Any | None = None
    tool_suite: Any | None = None
    registry: Any | None = None
    capability_manager: Any | None = None
    plugin_workflows: dict[str, str] = field(default_factory=dict)
    plugin_bin_paths: tuple[str, ...] = ()
    approved_workflow_digests: set[str] = field(default_factory=set)
    plugin_skill_invoked: Callable[[str], Awaitable[None]] | None = None
    ask_user: Callable[[list[dict[str, Any]]], Awaitable[list[dict[str, Any]]]] | None = None
    logger: Any | None = None
    audit_event: Callable[[str, dict[str, object]], Awaitable[None]] | None = None
    scheduler_store: Any | None = None
    memory_repository: Any | None = None
    memory_config: Any | None = None
    memory_retrievers: dict[str, Any] = field(default_factory=dict)
    memory_direct_write: Callable[[], None] | None = None
    should_background: Callable[[], bool] | None = None
    depth: int = 0
    max_depth: int = 1
    # Mirrors ReActConfig.task_scheduler for tools (off/advisory/auto).
    task_scheduler_mode: str = "off"
    # Recently-read file snapshots, keyed by workspace-resolved path string and
    # recorded by the react loop (NOT the read tool — see Phase 3E). Insertion-ordered
    # newest-last so post-compaction re-injection can take the most-recent few. Capped
    # so a long run that reads many files can't grow this unbounded.
    read_file_state: dict[str, str] = field(default_factory=dict)
    codeintel_config: Any | None = None
    codeintel: Any | None = None
    code_working_set: Any | None = None
    code_read_versions: dict[str, dict[str, Any]] = field(default_factory=dict)
    code_permission_rules: Any | None = None
    scheduler_executor: Any | None = None
    notebook_reads: dict[str, dict[str, object]] = field(default_factory=dict)
    task_run: Any | None = None
    task_store: Any | None = None
    bundle_store: Any | None = None
    checkpoint_store: Any | None = None
    revision_tracker: Any | None = None
    review_task: Any | None = None
    plan_code_task: Any | None = None
    record_aux_usage: Any | None = None
    run_verifier: Any | None = None
    review_answer: Any | None = None

    async def capture_revision(self, *, strict: bool = True):
        if self.revision_tracker is not None:
            return await self.revision_tracker.capture(strict=strict)
        import asyncio
        from agent_core.task_runtime import capture_revision
        return await asyncio.to_thread(capture_revision, self.workspace)

    def persist_task(self) -> None:
        if self.task_run is not None and self.task_store is not None:
            if self.code_working_set is not None:
                self.task_run.code_exploration = self.code_working_set.to_state()
            self.task_store.save(self.task_run)

    async def persist_task_async(self) -> None:
        """Drain atomic private writes before cancellation can publish a new status."""
        import asyncio
        pending = asyncio.create_task(asyncio.to_thread(self.persist_task))
        try:
            await asyncio.shield(pending)
        except asyncio.CancelledError:
            await pending
            raise

    def notify_todos(self) -> None:
        if self.ui_notify is not None:
            self.ui_notify(self.todos.items())

    def record_read(self, path: str, content: str) -> None:
        """Record the latest snapshot of a read file, newest-last by recency.

        Re-reading a file moves it to the end (most recent). The dict is capped at
        ``_MAX_READ_FILE_STATE`` entries; the oldest entries are evicted first.
        """
        if path in self.read_file_state:
            # Drop then re-insert so the key lands at the end (most recent).
            del self.read_file_state[path]
        self.read_file_state[path] = content
        while len(self.read_file_state) > _MAX_READ_FILE_STATE:
            oldest = next(iter(self.read_file_state))
            del self.read_file_state[oldest]


class SessionAwareMixin:
    """Mixin for tools that need the per-run ``SessionContext`` instead of just a workspace.

    Built with an optional session (a placeholder when none is given so the tool is
    still constructible during discovery); ``ReActAgent`` then calls ``bind_session``
    to repoint it at the live session — this covers the CLI path where the registry is
    built before the agent exists.
    """

    needs_session = True

    def __init__(self, session: SessionContext | None = None) -> None:
        self.session: SessionContext = session or SessionContext()

    def bind_session(self, session: SessionContext) -> None:
        self.session = session
