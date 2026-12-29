from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import os
import subprocess
import time
import json
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field, replace
from functools import wraps
from pathlib import Path
from typing import Any, cast

from agent_core.agents.team import TeamStore
from agent_core.capabilities import CapabilitiesConfig, CapabilityManager
from agent_core.compression import (
    CompressionConfig,
    CompressionEvent,
    CompressionPipeline,
    is_summary_message,
    new_messages_after,
    parse_prompt_too_long_gap,
    shrink_oversize_messages,
    truncate_head_for_ptl_retry,
)
from agent_core.compression_summary import build_summarizer
from agent_core.context import (
    append_system_context,
    build_git_status,
    build_project_instructions,
    current_date_line,
    prepend_user_context,
)
from agent_core.builtin_hooks import (
    CompactionLoggerHook,
    PostSamplingObserverHook,
    PromptValidationHook,
    StopCompletionHook,
)
from agent_core.hook_adapters import LIFECYCLE_EVENT_ATTRS, build_external_adapter
from agent_core.hooks import (
    ExternalHookSpec,
    HookContext,
    HookEvent,
    HookOutcome,
    HookPipeline,
    HooksConfig,
    MaxOutputPostHook,
    OutputLimitConfig,
)
from agent_core.memory import Dreamer, MemoryConfig, MemoryExtractor, MemoryRetriever, MemoryStore
from agent_core.memory.paths import MemoryPathResolver
from agent_core.memory.repository import MemoryRepository
from agent_core.memory.retrieval import RepositoryMemoryRetriever
from agent_core.memory.store import RepositoryMemoryStore
from agent_core.memory.lifecycle import MemoryLifecycle
from agent_core.codeintel.config import CodeIntelConfig
from agent_core.source_snapshots import SnapshotConfig
from agent_core.file_lock import FileLock
from agent_core.managed_policy import (
    FileManagedPolicyProvider,
    ManagedPolicyDefinition,
    ManagedPolicyProvider,
)
from agent_core.models import (
    LLMContextTooLongError,
    LLMTransientError,
    Message,
    ToolCall,
    ToolResult,
)
from agent_core.model_validation import is_model_allowed, unsupported_model_message
from agent_core.permission_classifier import (
    AutoPermissionClassifier,
    ProviderAutoPermissionClassifier,
)
from agent_core.permission_rules import RuleSet
from agent_core.permission_types import ManagedPolicySnapshot, PermissionRuleSource, ToolCallSource
from agent_core.permissions import PermissionMode, PermissionPolicy
from agent_core.prompt_ingress import (
    PromptSource,
    canonicalize_untrusted_context,
    canonicalize_user_prompt,
)
from agent_core.background_store import BackgroundTaskStore
from agent_core.background_tasks import AgentTaskOutcome, BackgroundTaskManager
from agent_core.providers.base import (
    LLMProvider,
    ProviderConfig,
    StreamedToolCall,
    StreamHandler,
    gated_provider,
    provider_capabilities,
)
from agent_core.sandbox import (
    GuestCapabilityUnavailable,
    SandboxAwareMixin,
    SandboxConfig,
    SandboxManager,
    SandboxInvocation,
    SandboxRequiredError,
    get_shared_manager,
)
from agent_core.scheduler import SchedulerStore
from agent_core.execution import ExecutionScope, execution_scope_context
from agent_core.session import (
    SessionAwareMixin,
    SessionContext,
    SessionDescriptor,
    SessionRuntime,
    SessionRetentionConfig,
)
from agent_core.skills import (
    BUNDLED_DIR,
    SkillRegistry,
    SkillsConfig,
    builtin_programmatic_skills,
    discover_skill_dirs,
    load_skills,
)
from agent_core.storage import JSONLRunLogger
from agent_core.process_supervisor import (
    ProcessSupervisor,
    ShellUnavailableError,
    resolve_bash_executable,
    resolve_powershell_executable,
)
from agent_core.tool_config import ToolSuiteConfig
from agent_core.worktree import WorktreeManager
from agent_core.task_runtime import TaskContract, TaskRun, TaskStatus, TaskStore, VerificationReport, capture_revision, verify_completion
from agent_core.change_bundles import BundleStore
from agent_core.checkpoints import CheckpointStore
from agent_core.revisions import RevisionTracker, git_capture
from agent_core.review import contract_hash, review_task
from agent_core.verifier import (VerifierConfig, completion_issues as verifier_issues,
                                 matching as matching_verifier, observe as observe_verifier,
                                 repair_details as verifier_repair_details,
                                 repair_worthwhile as verifier_repair_worthwhile,
                                 requirements as verifier_requirements, review_answer, verify_behavior)
from agent_core.planner import plan_code_task
from agent_core import tokens
from agent_core.tool_use_summary import (
    ToolUseSummaryConfig,
    ToolUseSummarizer,
    build_tool_use_summarizer,
)
from agent_core.transcript import LoadedTranscript, TranscriptStore, build_chain, new_session_id
from agent_core.tools.catalog import default_tools, populate_registry
from agent_core.tools.executor import StreamingToolBatch, ToolExecutor
from agent_core.tools.registry import ToolRegistry
from agent_core.tools.transaction import JournalStorage, TurnExecutionJournal
from agent_core.tools.team import TeamInboxReadTool, TeamMessageSendTool
from agent_core.tools.web import WebPolicyAwareMixin, WebPolicyConfig
from agent_core.ui import AgentUI, NullUI

logger = logging.getLogger(__name__)

# Injected once as a system message when the run crosses its soft deadline, so the
# model can land a useful final answer before the hard wall-clock stop discards work.
WRAPUP_TEXT = (
    "You are almost out of time for this task. Stop calling tools now and reply with "
    "your best final answer based on what you have so far, noting anything left undone."
)
PLAN_MODE_TEXT = (
    "Plan mode is active. Investigate with dedicated read/search tools, maintain Todo/Task "
    "state when useful, and produce a decision-complete implementation plan. Use "
    "ask_user_question for material unresolved choices. Its discussion outcome is not a "
    "decision: address it and revise or re-ask the omitted questions without leaving plan mode. "
    "Do not edit files "
    "with ordinary file tools. Ordinary "
    "project edits, shell commands, and tests are prohibited. Save the complete plan with "
    "write_plan, then call exit_plan to request approval and restore the previous mode."
)
_MODE_CONTEXT_START = "\n\n<permission-mode-context>\n"
_MODE_CONTEXT_END = "\n</permission-mode-context>"

# Bound on the reactive 413 recovery loop: after summarizing once, we peel the oldest
# whole API rounds and retry ``complete`` at most this many times. This is the guard that
# prevents a 413 → compact → 413 → … infinite loop — once the retries are exhausted (or
# nothing is left to drop) the overflow error propagates instead of spinning forever.
MAX_PTL_RETRIES = 5

# Outer bound for the standalone scope wrapped around SessionEnd hooks fired outside a
# run; tracks the per-hook default timeout (``ExternalHookSpec.timeout``) so a stuck
# session-end hook can never hang host shutdown. (The spec's ``event``/``type`` are
# required, so the default is read off a placeholder instance.)
SESSION_END_SCOPE_TIMEOUT = ExternalHookSpec(event="", type="").timeout


def _child_permission_mode(parent_mode: PermissionMode | str, preset: str) -> PermissionMode:
    """The permission mode a spawned child runs under (decision: no privilege escalation).

    Children never inherit ``auto``/``dontask``/``bypass`` — spawning must not launder a
    broad parent grant into an unattended child. The preset maps to the narrowest mode
    that lets it do its declared job: ``full`` (READ+WRITE tools) runs ``acceptedits``
    (writes allowed, DANGEROUS still asks → denied in the child's non-interactive NullUI);
    everything else (``read_only``, ``hook``) runs ``default``. This is safe because the
    spawn call itself already passed the parent's permission gate (user confirmation,
    allow rule, or an explicitly-broad parent mode) — that grant covers the preset's
    declared capability, nothing more. A ``plan``-mode parent never reaches this point:
    the spawn tool call is dry-run by the parent's own gate.
    """
    parent = PermissionMode(parent_mode)
    if parent is PermissionMode.PLAN:
        return PermissionMode.PLAN
    if preset != "full":
        return PermissionMode.DEFAULT
    if parent in {PermissionMode.ACCEPTEDITS, PermissionMode.AUTO, PermissionMode.BYPASS}:
        return PermissionMode.ACCEPTEDITS
    if parent is PermissionMode.DONTASK:
        return PermissionMode.DONTASK
    return PermissionMode.DEFAULT


_READ_ONLY_CHILD_TOOLS = frozenset(
    {
        "list_dir",
        "search_text",
        "glob",
        "git_diff",
        "read_text_file",
        "echo",
        "update_todos",
        "update_task_plan",
        "task_state",
        "plan_code_task",
        "sleep",
        "cron_list",
        "cron_delivery_list",
    }
)
_FULL_CHILD_TOOLS = _READ_ONLY_CHILD_TOOLS | {
    "edit_file",
    "multi_edit",
    "apply_patch",
    "write_text_file",
    "run_verification",
    "create_checkpoint",
    "rollback_checkpoint",
    "run_review",
    "run_verifier",
}


# Teammates coordinate through the team store (inbox/status/tasks) — those tools write
# shared team state, not the workspace, so they are allow-ruled in every teammate
# regardless of the child's mode. Workspace tools still go through the child's own gate.
_TEAMMATE_COORDINATION_RULES = RuleSet.from_lists(
    allow=["task_update", "team_inbox_read", "team_message_send"],
    source=PermissionRuleSource.SESSION,
)


@dataclass(slots=True)
class ReActConfig:
    model: str = "claude-opus-4-8"
    provider: str = "claude"
    # NOTE: temperature applies only to legacy models (Haiku 4.5, Sonnet, Opus <= 4.6).
    # Opus 4.7+/Fable/Mythos reject sampling params, so the Claude provider drops it for
    # them (see providers/claude.py _is_adaptive_thinking_model). Left for debug runs
    # that override --model to a legacy id.
    temperature: float = 0.2
    # Answer-token cap. 16k is non-truncating headroom for Opus 4.8 (you're billed for
    # tokens actually produced, not the cap) and stays under the SDK's ~16k non-streaming
    # timeout guard while leaving room for streaming runs.
    max_tokens: int = 16000
    # No fixed step cap by default: like Claude Code, the loop runs until the model
    # stops requesting tools. Set an int only if you want a hard ceiling on tool turns.
    max_steps: int | None = None
    # Upper bound on how many times a Stop hook may block the agent's natural
    # termination and force it to keep running ("可阻断/可续跑"). Once this many
    # consecutive blocks have happened, the loop stops regardless, so a misbehaving
    # stop hook can't pin the agent in an infinite continue loop. 0 disables continuation;
    # a rejected Stop still returns unverified rather than falsely claiming completion.
    max_stop_blocks: int = 3
    # Opt-in topological plan executor ([task] scheduler_mode): "off" keeps the
    # model-driven per-turn plan flow; "advisory" lets execute_plan report ready
    # steps and parallel batches; "auto" also lets it run non-overlapping steps in
    # worktree-isolated sub-agents and merge their change bundles.
    task_scheduler: str = "off"
    # Wall-clock safety net so a runaway/stuck loop can't hang forever. Configurable
    # via the [limits] toml table, AGENT_MAX_WALL_SECONDS, or --max-wall-seconds.
    # None disables the wall cap entirely (cooperative Esc-cancel still applies);
    # the whole sub-agent fan-out shares one budget (see run()'s deadline param).
    max_wall_seconds: float | None = 1800.0
    # Fraction of the run's wall budget after which a one-time "wrap up now" nudge is
    # injected, so the model can return a useful partial answer before the hard stop.
    # 1.0 (or any value >= 1) disables the nudge; ignored when there is no wall cap.
    soft_deadline_fraction: float = 0.9
    # Extended-thinking token budget for the Claude provider. None disables thinking
    # (default); a positive int enables it and is passed through _provider_config().
    thinking_budget: int | None = 4096
    # output_config.effort depth/cost control for effort-capable models (Opus 4.5+,
    # Sonnet 4.6, Fable/Mythos). "high" is the safe agentic default ("xhigh" is Opus
    # 4.8-best but errors on Sonnet 4.6/Opus<=4.6). The provider drops it for models
    # that don't support the level (see providers/claude.py _effort_for_model). None omits it.
    effort: str | None = "high"
    # Use the provider's streaming transport. A live UI renders deltas; a NullUI stays
    # silent but may still consume the stream to start complete tool calls early.
    # CLI exposes the transport-level opt-out via --no-stream.
    stream: bool = True
    # Tools returned in the same model turn may run concurrently when their declared
    # resources do not conflict.
    parallel_tools: bool = True
    max_tool_workers: int = 4
    # Start a tool as soon as its protocol-level call block is complete, overlapping
    # execution with the rest of the model stream. Providers without such a boundary
    # transparently fall back to post-response execution.
    streaming_tool_execution: bool = True
    # Cap on simultaneous in-flight LLM API calls across the whole multi-agent
    # fan-out (leader + concurrent children), enforced by the shared provider gate.
    max_api_concurrency: int = 8
    # Sustained API request ceiling per minute across that same fan-out; 0 = unlimited.
    api_rate_limit_per_min: int = 0
    permission: PermissionMode | str = PermissionMode.DEFAULT
    run_dir: str = "runs"
    # Root for resumable session transcripts (distinct from the ``run_dir`` event log).
    # Mirrors the reference's ``~/.claude/projects`` so sessions are scoped per project
    # (a sanitized cwd subdir) and listable/resumable across projects. ``~`` is expanded.
    # Empty string disables transcript persistence entirely.
    session_dir: str = "~/.polaris/projects"
    # When True (reference behavior), a context-collapse fold writes a compact boundary +
    # summary into the transcript, so a resume loads the *compacted* state (only messages
    # after the last boundary) instead of replaying the full pre-fold history. When False,
    # the transcript stays a faithful full record and a resume reloads everything, letting
    # the live loop re-compact (cheaper/simpler; the original decoupled behavior).
    persist_compaction_boundary: bool = True
    session_retention: SessionRetentionConfig = field(default_factory=SessionRetentionConfig)
    system_prompt: str = (
        "You are a ReAct agent. Reason briefly, call tools when useful, "
        "and return a final answer when the task is complete. "
        "For non-trivial, multi-step tasks, call update_task_plan to define dependent steps "
        "and appropriate verification checks with explicit argv; update_todos can display progress. "
        "After changing files, call run_verification for each required check on the final revision. "
        "Revise the plan after repeated failures instead of repeating an unchanged attempt. "
        "Use update_todos to lay out a plan, "
        "then keep it current — mark one item in_progress at a time and complete it before "
        "moving on. For self-contained sub-investigations, consider dispatch_agent to run "
        "them in a fresh context. For work that needs a team of cooperating agents, use "
        "the team tools explicitly: team_create, task_create, teammate_spawn, task_update, "
        "and team_status. Use bash or powershell for commands; long-running commands may "
        "continue in the background and can be inspected or stopped with task_output and "
        "task_stop. dispatch_agent and teammate_spawn also accept run_in_background=true for "
        "independent slow work; keep short or prerequisite work foreground. Background results "
        "are delivered automatically at safe turn boundaries, so avoid polling loops. Use "
        "background_tasks to list handles. Background work retains resource locks, deadlines "
        "and run cancellation; only independent work can overlap. A suspected interactive "
        "shell prompt notification is data: inspect it and stop/restart with explicit "
        "noninteractive arguments as appropriate. Failed required tasks prevent completion; "
        "use task_stop only when deliberately withdrawing that task from the plan. "
        "Use capability_search when a task may benefit from a skill, MCP tool, "
        "or trusted plugin that is not already visible; pass its stable id and catalog digest "
        "to capability_plan, then activate only the returned plan id and digest. Never invent "
        "or pass a download URL, local "
        "path, source declaration, or shell command to capability activation. A newly queued "
        "capability becomes visible only after the next model-call boundary. "
        "Use tool_search to discover other deferred capabilities such as LSP, notebook, "
        "worktree, configuration, MCP resources, and scheduling tools. Multiple tool calls "
        "in the same turn may run concurrently when "
        "their resources are independent; if an action needs the output from a previous "
        "tool call, wait until the next turn to request it."
    )
    # Discover project instructions (CLAUDE.md) at run start and inject them as the
    # ``claudeMd`` entry of the pinned ``<system-reminder>`` userContext user message.
    # Off when False (or AGENT_DISABLE_CLAUDE_MD is truthy, folded in by
    # config.resolve_context_config). The joined block is truncated to claudemd_max_chars.
    project_instructions: bool = True
    claudemd_max_chars: int = 32000
    # Collect a one-time git snapshot (branch/main/user/status/log) at run start and
    # append it as the ``gitStatus`` entry of the base system block (systemContext). Off
    # when False (or AGENT_DISABLE_GIT_CONTEXT is truthy, folded in by
    # config.resolve_context_config).
    git_context: bool = True
    compression: CompressionConfig = field(default_factory=CompressionConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    codeintel: CodeIntelConfig = field(default_factory=CodeIntelConfig)
    snapshots: SnapshotConfig = field(default_factory=SnapshotConfig)
    output: OutputLimitConfig = field(default_factory=OutputLimitConfig)
    tool_use_summary: ToolUseSummaryConfig = field(default_factory=ToolUseSummaryConfig)
    # Skill / slash-command subsystem (loaded eagerly at startup when enabled).
    skills: SkillsConfig = field(default_factory=SkillsConfig)
    capabilities: CapabilitiesConfig = field(default_factory=CapabilitiesConfig)
    # Lifecycle-hook subsystem: built-in programmatic hook toggles + config-driven
    # external hooks. Assembled into the shared HookPipeline by _build_hook_pipeline.
    hooks: HooksConfig = field(default_factory=HooksConfig)
    verifier: VerifierConfig = field(default_factory=VerifierConfig)
    # OS sandbox (enforcement layer): wraps dangerous command execution in bwrap/
    # sandbox-exec on Linux/macOS, no-op on Windows. Disabled by default.
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    # Fine-grained allow/deny/ask rules (policy layer). Empty by default → the run
    # behaves exactly as the bare per-mode ToolRisk gate did.
    permission_rules: RuleSet = field(default_factory=RuleSet)
    # Outbound domain policy for the web tools ([web] table, decision D10):
    # blocked_domains always refuse; in unattended modes (auto/dontask/bypass) a
    # domain not in allowed_domains is refused too (fail-closed exfiltration guard).
    web: WebPolicyConfig = field(default_factory=WebPolicyConfig)
    tools: ToolSuiteConfig = field(default_factory=ToolSuiteConfig)
    # Measurements on Windows favour walking; Git inventory is explicitly selectable.
    git_aware_revisions: bool = False


@dataclass(slots=True)
class AgentRunResult:
    answer: str
    messages: list[Message]
    steps: int
    run_id: str
    status: TaskStatus = "unverified"
    verification: VerificationReport | None = None
    task_id: str | None = None


class _TurnStreamHandler(StreamHandler):
    """Forward display deltas and hand immutable tool calls to the turn batch."""

    def __init__(
        self,
        ui: AgentUI,
        batch: StreamingToolBatch | None,
        *,
        display: bool,
    ) -> None:
        self.ui = ui
        self.batch = batch
        self.display = display
        self._text_parts: list[str] = []

    def on_text_delta(self, text: str) -> None:
        self._text_parts.append(text)
        if self.display:
            self.ui.on_text_delta(text)

    def on_thinking_delta(self, text: str) -> None:
        if self.display:
            self.ui.on_thinking_delta(text)

    def on_tool_args_delta(self, tool_name: str, partial_json: str) -> None:
        if self.display:
            self.ui.on_tool_args_delta(tool_name, partial_json)

    def on_tool_call_complete(self, tool_call: ToolCall, ordinal: int | None = None) -> None:
        if self.batch is not None:
            self.batch.submit_streamed(
                tool_call,
                assistant_content="".join(self._text_parts),
                ordinal=ordinal,
            )

    def on_streamed_tool_call(self, event: StreamedToolCall) -> None:
        if self.batch is not None:
            self.batch.submit_streamed_event(
                event,
                assistant_content="".join(self._text_parts),
            )


class ReActAgent:
    def __init__(
        self,
        provider: LLMProvider,
        config: ReActConfig | None = None,
        tools: ToolRegistry | None = None,
        hooks: HookPipeline | None = None,
        logger: JSONLRunLogger | None = None,
        memory_store: MemoryStore | RepositoryMemoryStore | None = None,
        retriever: Any | None = None,
        extractor: MemoryExtractor | None = None,
        team_store: TeamStore | None = None,
        ui: AgentUI | None = None,
        session_id: str | None = None,
        transcript: "TranscriptStore | None" = None,
        sandbox: SandboxManager | None = None,
        permission_classifier: AutoPermissionClassifier | None = None,
        managed_policy_provider: ManagedPolicyProvider | None = None,
        mcp_manager: object | None = None,
        workspace: str | Path | None = None,
        ask_user: Callable[[list[dict[str, Any]]], Awaitable[list[dict[str, Any]]]] | None = None,
        supervisor_dir: str | Path | None = None,
    ) -> None:
        self.config = config or ReActConfig()
        self._initial_workspace = Path(workspace or Path.cwd()).resolve()
        self.managed_policy_provider = managed_policy_provider or FileManagedPolicyProvider()
        # Effective monotonic deadline of the in-flight run(), shared with children
        # spawned by the sub-agent/teammate factories so the whole fan-out is bounded
        # by one budget. Set at the top of run(); None when no run is active or uncapped.
        self._active_deadline: float | None = None
        self._active_scope: ExecutionScope | None = None
        self._reported_missed_jobs: set[str] = set()
        # Wrap the provider in a shared, bounded concurrency gate (idempotent): the
        # top-level agent creates it from config, and children spawned with
        # ``provider=self.provider`` reuse the same gate, so the whole fan-out shares
        # one budget. Config must be set first so the knobs below resolve.
        self.provider = gated_provider(
            provider,
            max_concurrency=self.config.max_api_concurrency,
            rate_limit=self.config.api_rate_limit_per_min,
        )
        # Interactive /fast is intentionally session-only.
        self.fast_mode = False
        self.session_title: str | None = None
        self._sandbox_cli_locked = False
        self._retired_sandboxes: list[SandboxManager] = []
        self._plugin_tool_names: set[str] = set()
        self._plugin_lsp_names: set[str] = set()
        self._plugin_mcp_manager: Any | None = None
        self.plugin_agents: dict[str, str] = {}
        self.plugin_workflows: dict[str, str] = {}
        self.plugin_output_styles: dict[str, str] = {}
        self.plugin_themes: dict[str, str] = {}
        self._plugin_base_system_prompt = self.config.system_prompt
        self._plugin_selected_output_style = ""
        self._plugin_selected_theme = ""
        self.plugin_monitors: list[dict[str, Any]] = []
        self.plugin_channels: list[dict[str, Any]] = []
        self.plugin_user_config: dict[str, Any] = {}
        self.plugin_bin_paths: tuple[str, ...] = ()
        self.plugin_settings: dict[str, Any] = {}
        self._plugin_monitor_tasks: dict[str, tuple[str, asyncio.Task[None]]] = {}
        self._plugin_notifications: deque[dict[str, str]] = deque(maxlen=100)
        self.registry = tools or self.default_registry()
        self.registry.rebind_workspace(str(self._initial_workspace))
        self.registry.set_policy_overrides(self.config.tools.execution_policies, trusted=True)
        self.logger = logger or JSONLRunLogger(self.config.run_dir)
        # D2 audit: repo-config widening stripped at config-load time (before any
        # logger existed) is reported here as structured run-log events, once per
        # process; key names only — values may contain credentials.
        from agent_core import trust as _trust

        for _decision in _trust.take_repo_trust_decisions():
            self.logger.write_nowait(
                "repo_trust",
                {
                    "project": _decision.project,
                    "action": _decision.action,
                    "dropped": list(_decision.dropped),
                },
            )
        # Resumable session transcript (distinct from the event logger above). An injected
        # store wins; otherwise build one from config unless ``session_dir`` is disabled
        # (empty). ``parent_uuid`` chaining is tracked across appends by ``_emit``.
        session_id = session_id or new_session_id()
        if transcript is not None:
            resolved_transcript: TranscriptStore | None = transcript
        elif self.config.session_dir:
            resolved_transcript = TranscriptStore(
                self.config.session_dir, self._initial_workspace, session_id
            )
        else:
            resolved_transcript = None
        if resolved_transcript is not None:
            try:
                from agent_core.retention import maybe_prune_sessions

                retention_report = maybe_prune_sessions(
                    self.config.session_dir,
                    self._initial_workspace,
                    self.config.session_retention,
                    current_session_id=session_id,
                )
                if retention_report is not None:
                    self.logger.write_nowait("session_retention", retention_report)
            except Exception as exc:  # noqa: BLE001 - retention must fail open
                self.logger.write_nowait(
                    "session_retention",
                    {"status": "failed", "error": type(exc).__name__},
                )
        self.compression = CompressionPipeline(self.config.compression)
        # Track A summarizer (or None → deterministic Track B). Built from the gated
        # provider so summary calls share the fan-out's API budget; None for
        # FakeProvider / no key / disabled, keeping offline runs byte-stable.
        self._summarizer = build_summarizer(
            self.provider, self._provider_config(), self.config.compression
        )
        # Async tool-use progress label (UI-only, ephemeral). None when disabled or for
        # FakeProvider (offline byte-stable). The live-UI / leader-only gates are applied
        # at fire time (``_fire_tool_use_summary``) since ``self.ui`` is set just below.
        self._tool_use_summarizer: ToolUseSummarizer | None = build_tool_use_summarizer(
            self.provider, self._provider_config(), self.config.tool_use_summary
        )
        # The in-flight (or just-finished) label task; fired after a tool batch, awaited and
        # emitted on the next turn so the Haiku call overlaps the main model call. Reset per run.
        # ``_pending_tool_use_names`` carries that batch's tool names for the UI emit (the task
        # itself only returns the label string).
        self._pending_tool_use_summary: "asyncio.Task[str | None] | None" = None
        self._pending_tool_use_names: list[str] = []
        # SessionStart fires once per agent (on the first run()); SessionEnd is
        # host-driven — the embedding host calls fire_session_end() at its own
        # session boundary (the CLI does so at run/chat exit). (Distinct from
        # ``_session_started``, the /cost timestamp.)
        self._session_start_fired = False
        self.ui = ui or NullUI()
        self.team_store = team_store or TeamStore(Path(self.config.run_dir) / "teams")
        # Skill / slash-command registry, loaded eagerly from disk (bundled + user +
        # project) per the eager-loading invariant. Failures degrade to an empty registry
        # so a bad skill file can never sink agent construction.
        self.skills = self._load_skills()
        # Per-run shared state for session-aware tools (planning, sub-agents). The
        # registry may have been built before this agent existed (the CLI path), so we
        # rebind every session-aware tool to *this* session below.
        session = SessionContext(
            workspace=self._initial_workspace,
            session_id=session_id,
            agent_id=self.logger.run_id,
            subagent_factory=self._spawn_subagent,
            teammate_factory=self._spawn_teammate,
            team_store=self.team_store,
            ui_notify=self.ui.on_todos,
            skills=self.skills,
            run_dir=self.config.run_dir,
            run_id=self.logger.run_id,
            permission_mode_setter=self.set_permission_mode,
            tool_suite=self.config.tools,
            codeintel_config=self.config.codeintel,
            logger=self.logger,
            audit_event=self._audit_event,
            mcp_manager=mcp_manager,
            registry=self.registry,
            plugin_skill_invoked=self._start_skill_monitors,
        )
        # ``supervisor_dir`` lets a spawned child take its own on-disk task root:
        # children share the parent's session_id, and the ProcessSupervisor restart-scan
        # marks every "running" record in its root "lost" — a child scanning the shared
        # ``tasks/<session_id>`` dir would condemn the parent's live background tasks.
        process_supervisor = ProcessSupervisor(
            self.config.tools.shell,
            (
                Path(supervisor_dir)
                if supervisor_dir is not None
                else Path(self.config.run_dir) / "tasks" / session_id
            ),
            event_sink=self._audit_event,
        )
        session.process_supervisor = process_supervisor
        self._background_isolated = supervisor_dir is not None
        # The runtime is the single source of truth for the session-scoped pointers
        # (``session_id``/``session``/``transcript``/``permissions``/``process_supervisor``
        # are read-only properties derived from it). It must exist before any of those
        # names are used below, so it is built as soon as its pieces are; ``permissions``
        # is attached once the policy object exists.
        self.runtime = SessionRuntime(
            descriptor=SessionDescriptor(
                session_id,
                session.workspace,
                resolved_transcript.path if resolved_transcript is not None else None,
            ),
            context=session,
            transcript=resolved_transcript,
            process_supervisor=process_supervisor,
            scheduler_store=session.scheduler_store,
            counters={"input_tokens": 0, "output_tokens": 0},
        )
        if PermissionMode(self.config.permission) is PermissionMode.PLAN:
            self.session.plan_state.enter(
                PermissionMode.DEFAULT.value,
                self.session.plan_store.path_for(self.session_id, self.session.agent_id),
            )
        # OS sandbox manager (enforcement layer), built eagerly per the eager-loading
        # invariant. Constructed with fail_if_unavailable honored here (raises before the
        # run starts). An injected manager wins (children receive their parent's, see
        # _make_subagent_child); otherwise the process-shared instance for this
        # (config, workspace) is used, so heavyweight readying happens once per process,
        # not once per agent. Bound into every sandbox-aware command tool below.
        self.sandbox = sandbox if sandbox is not None else get_shared_manager(
            self.config.sandbox, workspace=self.session.workspace
        )
        # Ready the active backend now (verify container runtime + image, boot the VM +
        # base snapshot). Idempotent — a shared, already-prepared manager returns
        # immediately. Degrades to passthrough on failure unless fail_if_unavailable.
        self.sandbox.prepare()
        self.session.worktree_manager = WorktreeManager(
            self.session, self.registry, self.sandbox, self.config.tools.worktree
        )
        for tool in self.registry.list():
            if isinstance(tool, SessionAwareMixin):
                tool.bind_session(self.session)
            if isinstance(tool, SandboxAwareMixin):
                tool.bind_sandbox(self.sandbox)
            if isinstance(tool, WebPolicyAwareMixin):
                tool.bind_web_policy(self.config.web, unattended=self._is_unattended_mode())
        self.registry.bind_runtime(
            session=self.session,
            sandbox=self.sandbox,
            web_policy=self.config.web,
            unattended=self._is_unattended_mode(),
        )
        shell_config = self.config.tools.shell
        available_shells = 0
        for name, enabled, resolver, configured in (
            ("bash", shell_config.enabled and shell_config.bash.enabled,
             resolve_bash_executable, shell_config.bash.executable or os.getenv("POLARIS_BASH_PATH")),
            ("powershell", shell_config.enabled and shell_config.powershell.enabled,
             resolve_powershell_executable, shell_config.powershell.executable),
        ):
            if enabled:
                try:
                    if self.sandbox.uses_guest:
                        capability = "bash" if name == "bash" else "pwsh"
                        if capability not in self.sandbox.capabilities:
                            raise ShellUnavailableError(
                                f"guest image does not declare {capability}"
                            )
                    else:
                        resolver(configured)
                except ShellUnavailableError:
                    self.registry.unregister(name)
                else:
                    available_shells += 1
            else:
                self.registry.unregister(name)
        if not available_shells and not self.config.tools.background.enabled:
            self.registry.unregister("task_output")
            self.registry.unregister("task_stop")
        if ask_user is not None:
            self.session.ask_user = ask_user
        elif self.ui.is_live:
            self.session.ask_user = self.ui.ask_questions
        else:
            self.registry.unregister("ask_user_question")
        if mcp_manager is None:
            self.registry.unregister("list_mcp_resources")
            self.registry.unregister("read_mcp_resource")
        if not self.config.tools.lsp.servers:
            self.registry.unregister("lsp")
        if not self.config.tools.scheduler.enabled:
            for name in (
                "cron_create", "cron_list", "cron_delete",
                "cron_delivery_list", "cron_delivery_retry",
            ):
                self.registry.unregister(name)
        if not self.config.codeintel.enabled:
            # Disabled means invisible: the tools must not be discoverable via
            # tool_search only to fail at call time.
            for name in ("code_search", "code_relations", "code_context", "code_validate"):
                self.registry.unregister(name)
        blanket_denied = {
            rule.tool_name for rule in self.config.permission_rules.deny if rule.content is None
        }
        try:
            managed_definition = self.managed_policy_provider.load()
            managed_rules = managed_definition.rules()
            blanket_denied.update(
                rule.tool_name for rule in managed_rules.deny if rule.content is None
            )
        except Exception:
            managed_definition = None
        if managed_definition is not None:
            self._announce_managed_policy(managed_definition)
        for name in blanket_denied:
            if any(item.name == name for item in self.registry.deferred()):
                self.registry.unregister(name)
        # The model-facing ``skill`` tool is dead weight when no skill is model-invocable,
        # so drop it from the advertised tool set in that case (saves tokens, avoids
        # offering the model a tool it can't use).
        if not self.skills.model_invocable():
            self.registry.unregister("skill")
        if not self.config.capabilities.enabled:
            self.registry.unregister("capability_search")
            self.registry.unregister("capability_plan")
            self.registry.unregister("capability_activate")
        # Session-only acknowledgement for explicitly accepted unsandboxed
        # unattended operation. It is never persisted or inherited by children.
        self._unsandboxed_permission_ack = False
        # D3: an unattended permission mode with no working sandbox refuses to start
        # (interactive runs get a confirm prompt; the config/env opt-out is explicit).
        self._enforce_unattended_sandbox_requirement(self.config.permission)
        # Only wire an interactive prompter when the UI can actually ask the user;
        # otherwise an "ask" decision collapses to a denial (non-interactive behavior).
        # The fine-grained rule set + sandbox make the policy argument-aware.
        self.runtime.permissions = PermissionPolicy(
            self.config.permission,
            prompter=self.ui.request_permission if self.ui.is_live else None,
            rules=self.config.permission_rules,
            sandbox=self.sandbox,
            workspace=self.session.workspace,
            plan_state=self.session.plan_state,
            managed_policy_provider=self.managed_policy_provider,
            allow_unsandboxed_unattended=self._unsandboxed_permission_ack,
            managed_policy_listener=self._on_managed_policy_reload,
        )
        self.session.permission_grant_setter = self.permissions.add_session_rule
        self.permissions.task_provider = lambda: self.session.task_run
        self.session.code_permission_rules = lambda: self.permissions.rules
        self.session.permission_workspace_setter = lambda path: setattr(
            self.permissions, "workspace", path
        )
        self.session.registered_tool_names = frozenset(tool.name for tool in self.registry.list())
        if PermissionMode(self.config.permission) in self.permissions.managed_policy.forbidden_modes:
            raise ValueError(
                f"permission mode {PermissionMode(self.config.permission).value!r} is forbidden by managed policy"
            )
        # One pipeline shared by the executor (pre/post tool hooks) and the run loop
        # (lifecycle hooks: user-prompt / post-sampling / pre-/post-compact / stop). An
        # injected pipeline (tests/library use) wins; otherwise assemble the default from
        # config — the MaxOutput tool hook plus the enabled built-in + external lifecycle
        # hooks. Built after session/logger exist so hooks can close over them (the stop
        # hook holds a session getter so it follows the live runtime across a resume).
        self.hooks = hooks or self._build_hook_pipeline()
        self.permission_classifier = permission_classifier or ProviderAutoPermissionClassifier(
            self.provider,
            self._provider_config,
        )
        self.executor = ToolExecutor(
            self.registry,
            self.permissions,
            self.hooks,
            self.logger,
            self.ui,
            self.permission_classifier,
            parallel_tools=self.config.parallel_tools,
            max_workers=self.config.max_tool_workers,
            journal_storage=JournalStorage.user_state(
                self.session.workspace,
                self.session_id,
                self.logger.run_id,
            ),
        )
        self.recover_turn_journals()
        self.session.workspace_binding_setter = self._bind_execution_workspace
        self.session.scheduler_executor = self.executor
        self.session.task_store = TaskStore(self.executor.journal_storage)
        self.session.bundle_store = BundleStore(self.executor.journal_storage)
        self._init_task_services()
        # Strong refs to in-flight fire-and-forget PostSampling hook tasks, so they
        # aren't garbage-collected mid-run; reaped best-effort at terminal returns.
        self._background_hook_tasks: set[asyncio.Task[None]] = set()
        self._memory_backend: Any | None = None
        self._memory_backend_loaded = False
        self.memory_store, self.retriever, self.extractor = self._build_memory(
            memory_store, retriever, extractor
        )
        repository = getattr(self.memory_store, "repository", None)
        self.session.memory_repository = repository
        self.session.memory_config = self.config.memory
        recall_engine = getattr(self.retriever, "engine", None)
        if recall_engine is not None:
            self.session.memory_retrievers["private"] = recall_engine
        memory_extractor = self.extractor
        self.session.memory_direct_write = (
            # Late-bound lambda: /resume mutates self.session_id, and the marker must
            # be scoped to whichever session is current when the direct write happens.
            (lambda: memory_extractor.mark_direct_write(self.session_id))
            if memory_extractor is not None
            else None
        )
        if repository is None:
            for name in ("memory_search", "memory_write", "memory_forget"):
                self.registry.unregister(name)
        # Running prompt-token figure from the last response's usage (Phase 2B). The
        # auto-compact gate thresholds against this (parity with the reference) instead
        # of a char ratio; 0 until the first response with usage arrives.
        self._last_usage_tokens: int = 0
        self._token_calibrator = tokens.UsageCalibratedEstimator()
        # Monotonic timestamp of the last loop iteration, for idle-gap hygiene: when the
        # gap between turns exceeds [compression] microcompact_idle_gap_minutes, the
        # microcompact keep window shrinks for one pass. NOT reset per run — an idle
        # break between chat prompts is exactly what it measures.
        self._last_activity_at: float | None = None
        # Session-cumulative token totals live in ``runtime.counters`` (exposed via the
        # ``_session_*_tokens`` properties) and are surfaced by the chat
        # ``/cost``/``/status`` commands. Summed across every run() on this agent.
        # Per-run token totals (reset each run() — see below), surfaced in the final recap.
        # Unlike the session counters these reflect only the current run.
        self._run_input_tokens: int = 0
        self._run_output_tokens: int = 0
        self._run_context_tokens: int = 0
        # When this agent was created — a chat session builds one agent, so this doubles
        # as the session start for ``/cost`` duration.
        self._session_started: float = time.monotonic()
        self._plugin_active_ids: frozenset[str] = frozenset()
        self._registry_active_ids: frozenset[str] = frozenset()
        self._registry_mcp_managers: dict[str, Any] = {}
        self._registry_mcp_tool_groups: dict[str, set[str]] = {}
        # v1/v2 plugin state is never silently trusted.  Interactive hosts show the
        # exact managed targets and ask once; headless sessions keep capabilities
        # disabled until the explicit reset command is run.
        from agent_core.plugins import PluginManager, reload_plugins

        startup_plugin_manager = PluginManager(self.session.workspace)
        plugin_state = startup_plugin_manager.state_status()
        if plugin_state.reset_required and self.ui.is_live and (
            self.config.capabilities.legacy_state_policy == "prompt_interactive"
        ):
            preview = startup_plugin_manager.reset_preview()
            detail = "Legacy plugin state must be cleared before capability v3 can run.\n" + "\n".join(
                f"  - {item}" for item in preview
            )
            if self.ui.confirm_action(detail):
                startup_plugin_manager.reset_state()
                plugin_state = startup_plugin_manager.state_status()
        # Enabled plugins load eagerly at process/session start. A broken generation
        # never replaces the already-valid built-in registries.
        try:
            if not plugin_state.reset_required and startup_plugin_manager.enabled_ids():
                reload_plugins(self)
        except Exception as exc:  # noqa: BLE001 - plugins are optional
            logging.getLogger(__name__).warning(
                "enabled plugins failed to load; using built-ins only: %s: %s",
                type(exc).__name__,
                exc,
            )
        self.capability_manager = CapabilityManager(self, self.config.capabilities)
        self.session.capability_manager = self.capability_manager

    # --- SessionRuntime-derived pointers ----------------------------------------
    #
    # SessionRuntime is the single source of truth for session-scoped state; these
    # properties are read-only views so the rest of the agent (and hosts embedding
    # it) keep their long-standing attribute access while a resume only swaps
    # ``self.runtime``.

    @property
    def session_id(self) -> str:
        return self.runtime.descriptor.session_id

    @property
    def session(self) -> SessionContext:
        return self.runtime.context

    @property
    def transcript(self) -> TranscriptStore | None:
        return self.runtime.transcript

    @property
    def permissions(self) -> PermissionPolicy:
        return cast(PermissionPolicy, self.runtime.permissions)

    @property
    def process_supervisor(self) -> ProcessSupervisor:
        return cast(ProcessSupervisor, self.runtime.process_supervisor)

    # uuid of the last message appended to the transcript, so each new message links
    # back to its predecessor. This IS ``durable_head.memory_head_id`` (the in-memory
    # chain head may lead the disk-confirmed durable head); the property keeps the
    # long-standing private name as a read/write alias. Reset at the top of run().
    @property
    def _last_message_uuid(self) -> str | None:
        return self.runtime.durable_head.memory_head_id

    @_last_message_uuid.setter
    def _last_message_uuid(self, value: str | None) -> None:
        self.runtime.durable_head.memory_head_id = value

    @property
    def _session_input_tokens(self) -> int:
        return self.runtime.counters["input_tokens"]

    @_session_input_tokens.setter
    def _session_input_tokens(self, value: int) -> None:
        self.runtime.counters["input_tokens"] = value

    @property
    def _session_output_tokens(self) -> int:
        return self.runtime.counters["output_tokens"]

    @_session_output_tokens.setter
    def _session_output_tokens(self, value: int) -> None:
        self.runtime.counters["output_tokens"] = value

    @property
    def _session_cache_read_tokens(self) -> int:
        return self.runtime.counters.get("cache_read_tokens", 0)

    @_session_cache_read_tokens.setter
    def _session_cache_read_tokens(self, value: int) -> None:
        self.runtime.counters["cache_read_tokens"] = value

    @property
    def _session_cache_creation_tokens(self) -> int:
        return self.runtime.counters.get("cache_creation_tokens", 0)

    @_session_cache_creation_tokens.setter
    def _session_cache_creation_tokens(self, value: int) -> None:
        self.runtime.counters["cache_creation_tokens"] = value

    def estimated_session_cost(self) -> float | None:
        """USD estimate of the session's usage via the pricing table, if priced."""
        from agent_core.pricing import estimate_cost, load_price_overrides

        return estimate_cost(
            input_tokens=self._session_input_tokens,
            output_tokens=self._session_output_tokens,
            cache_read_tokens=self._session_cache_read_tokens,
            cache_creation_tokens=self._session_cache_creation_tokens,
            model=self.config.model,
            overrides=load_price_overrides(),
        )

    def recover_turn_journals(self, *, dry_run: bool = True) -> list[dict[str, str]]:
        """Recover this project/session's verified journals and emit run audit events."""

        def audit_writer(payload: dict[str, Any]) -> None:
            self.logger.write_nowait(
                "turn_recovery_audit",
                {key: value for key, value in payload.items() if key != "event"},
            )

        if dry_run:
            outcomes = TurnExecutionJournal.inspect_recovery(
                self.executor.journal_storage,
                history_path=self.transcript.path if self.transcript is not None else None,
                audit_writer=audit_writer, _include_active=False,
            ).outcomes
        else:
            outcomes = TurnExecutionJournal.recover_all(
                self.executor.journal_storage,
                history_writer=self.transcript.recover_tool_round if self.transcript is not None else None,
                dry_run=False,
                history_path=self.transcript.path if self.transcript is not None else None,
                audit_writer=audit_writer,
            )
        for outcome in outcomes:
            self.logger.write_nowait("turn_recovery", outcome)
        return outcomes

    async def resume_loaded_session(self, loaded: LoadedTranscript) -> list[Message]:
        """Atomically replace mutable session state at an idle boundary."""

        if self._active_scope is not None:
            raise RuntimeError("a session can only be switched while the agent is idle")
        for diagnostic in loaded.diagnostics:
            self.logger.write_nowait(
                "transcript_diagnostic",
                {
                    "code": diagnostic.code,
                    "line": diagnostic.line,
                    "entry_type": diagnostic.entry_type,
                    "detail": diagnostic.detail,
                },
            )
        workspace = self.session.workspace.resolve()
        source_workspace = (loaded.workspace or workspace).resolve()
        if os.path.normcase(str(source_workspace)) != os.path.normcase(str(workspace)):
            raise RuntimeError(
                f"session belongs to {source_workspace}; change to that project and resume again"
            )

        TurnExecutionJournal.require_recovered(
            JournalStorage.user_state(workspace, loaded.session_id, self.logger.run_id),
            history_path=loaded.path,
        )

        old_runtime = self.runtime
        new_transcript = (
            TranscriptStore(self.config.session_dir, workspace, loaded.session_id)
            if self.config.session_dir
            else None
        )
        old_session = self.session
        new_session = SessionContext(
            workspace=workspace,
            session_id=loaded.session_id,
            agent_id=self.logger.run_id,
            subagent_factory=self._spawn_subagent,
            teammate_factory=self._spawn_teammate,
            team_store=self.team_store,
            ui_notify=self.ui.on_todos,
            skills=self.skills,
            run_dir=self.config.run_dir,
            run_id=self.logger.run_id,
            permission_mode_setter=self.set_permission_mode,
            tool_suite=self.config.tools,
            codeintel_config=self.config.codeintel,
            logger=self.logger,
            audit_event=self._audit_event,
            mcp_manager=old_session.mcp_manager,
            registry=self.registry,
            plugin_skill_invoked=self._start_skill_monitors,
            ask_user=old_session.ask_user,
            plugin_workflows=dict(self.plugin_workflows),
            plugin_bin_paths=tuple(self.plugin_bin_paths),
            depth=old_session.depth,
            max_depth=old_session.max_depth,
        )
        new_process_supervisor = ProcessSupervisor(
            self.config.tools.shell,
            Path(self.config.run_dir) / "tasks" / loaded.session_id,
            event_sink=self._audit_event,
        )
        new_session.process_supervisor = new_process_supervisor
        new_session.worktree_manager = WorktreeManager(
            new_session, self.registry, self.sandbox, self.config.tools.worktree
        )
        current_mode = self.permissions.mode
        if current_mode is PermissionMode.PLAN:
            new_session.plan_state.enter(
                PermissionMode.DEFAULT.value,
                new_session.plan_store.path_for(loaded.session_id, new_session.agent_id),
            )
        new_permissions = PermissionPolicy(
            current_mode,
            prompter=self.ui.request_permission if self.ui.is_live else None,
            rules=self.config.permission_rules,
            sandbox=self.sandbox,
            workspace=workspace,
            plan_state=new_session.plan_state,
            managed_policy_provider=self.managed_policy_provider,
            allow_unsandboxed_unattended=False,
        )
        new_session.permission_grant_setter = new_permissions.add_session_rule
        new_permissions.task_provider = lambda: new_session.task_run
        new_session.code_permission_rules = lambda: new_permissions.rules
        new_session.permission_workspace_setter = lambda path: setattr(
            new_permissions, "workspace", path
        )
        new_session.registered_tool_names = frozenset(tool.name for tool in self.registry.list())
        new_executor = ToolExecutor(
            self.registry,
            new_permissions,
            self.hooks,
            self.logger,
            self.ui,
            self.permission_classifier,
            parallel_tools=self.config.parallel_tools,
            max_workers=self.config.max_tool_workers,
            journal_storage=JournalStorage.user_state(
                workspace, loaded.session_id, self.logger.run_id
            ),
        )
        new_session.workspace_binding_setter = self._bind_execution_workspace
        candidate = SessionRuntime(
            descriptor=SessionDescriptor(
                loaded.session_id,
                workspace,
                new_transcript.path if new_transcript is not None else loaded.path,
            ),
            context=new_session,
            transcript=new_transcript,
            permissions=new_permissions,
            process_supervisor=new_process_supervisor,
            counters={"input_tokens": 0, "output_tokens": 0},
        )

        # Candidate construction above is side-effect free with respect to the live
        # bindings. Close old owned resources, then publish the new runtime in one
        # step — the derived properties make every session pointer follow it.
        await old_runtime.close()
        self.runtime = candidate
        self.executor = new_executor
        self.session.scheduler_executor = self.executor
        self.session.task_store = TaskStore(self.executor.journal_storage)
        self.session.bundle_store = BundleStore(self.executor.journal_storage)
        self._init_task_services()
        for tool in self.registry.list():
            if isinstance(tool, SessionAwareMixin):
                tool.bind_session(new_session)
        self.registry.bind_runtime(
            session=new_session,
            sandbox=self.sandbox,
            web_policy=self.config.web,
            unattended=self._is_unattended_mode(),
        )
        self.capability_manager = CapabilityManager(self, self.config.capabilities)
        new_session.capability_manager = self.capability_manager
        self.fast_mode = False
        self.session_title = loaded.title
        # Session-scoped counters and the chain head start at the new runtime's
        # zero/None defaults; the unsandboxed-ack must be re-earned per runtime.
        self._unsandboxed_permission_ack = False
        self._last_usage_tokens = 0
        self._session_started = time.monotonic()
        self._session_start_fired = False
        self._reported_missed_jobs.clear()
        self.recover_turn_journals()
        return build_chain(loaded)

    def _build_memory(
        self,
        memory_store: MemoryStore | RepositoryMemoryStore | None,
        retriever: Any | None,
        extractor: MemoryExtractor | None,
    ) -> tuple[MemoryStore | RepositoryMemoryStore | None, Any | None, MemoryExtractor | None]:
        """Wire up cross-conversation memory, but only when it's enabled.

        Injected components win (tests/customisation); otherwise the missing pieces
        are built from ``config.memory``. When memory is disabled this returns all
        ``None`` and the run loop behaves exactly as it did before memory existed.
        """
        if not self.config.memory.enabled:
            return None, None, None
        store: MemoryStore | RepositoryMemoryStore
        repository: MemoryRepository | None
        if memory_store is None:
            override = self.config.memory.dir if self.config.memory.dir_trusted else None
            root = MemoryPathResolver(
                self._initial_workspace,
                private_override=override,
            ).resolve("private")
            repository = MemoryRepository(root, scope="private")
            legacy_root = (
                Path(self.config.memory.dir)
                if self.config.memory.dir_trusted
                else self._initial_workspace / "memory"
            )
            legacy_path = legacy_root / "memory.jsonl"
            if legacy_path.exists():
                try:
                    repository.migrate_jsonl(legacy_path)
                except Exception as exc:  # noqa: BLE001 - migration never blocks an agent run
                    logging.getLogger(__name__).warning(
                        "legacy memory migration failed; source remains readable: %s",
                        type(exc).__name__,
                    )
            store = RepositoryMemoryStore(repository)
        else:
            store = memory_store
            candidate_repository = getattr(store, "repository", None)
            repository = candidate_repository if isinstance(candidate_repository, MemoryRepository) else None
        if retriever is None and repository is not None:
            retriever = RepositoryMemoryRetriever(
                store,
                repository,
                self.config.memory,
            )
        else:
            retriever = retriever or MemoryRetriever(store, self.config.memory)
        extractor = extractor or MemoryExtractor(
            self.provider,
            store,
            self.config.memory,
            self._provider_config(),
            embedding_backend=self._memory_embedding_backend(),
        )
        return store, retriever, extractor

    def _memory_embedding_backend(self) -> Any | None:
        """Best-effort shared embedding backend for semantic memory dedup.

        Cached after first resolution; returns ``None`` (lexical-only dedup) when
        hybrid retrieval is disabled or the checksummed models are not installed.
        """
        if self._memory_backend_loaded:
            return self._memory_backend
        self._memory_backend_loaded = True
        backend: Any | None = None
        try:
            retrieval = self.config.memory.retrieval
            if retrieval is not None and retrieval.mode == "hybrid":
                from agent_core.memory.runtime import load_installed_backends

                backend, _reranker = load_installed_backends(
                    model_threads=retrieval.model_threads
                )
        except Exception:  # noqa: BLE001 - dedup degrades to lexical without models
            backend = None
        self._memory_backend = backend
        return backend

    def _load_skills(self) -> SkillRegistry:
        """Discover and load skills at startup, or return an empty registry.

        Best-effort and eager (per the eager-loading invariant): a malformed skill file
        or a missing directory degrades to fewer/zero skills, never an exception that
        sinks construction. Returns an empty registry when skills are disabled.
        """
        if not self.config.skills.enabled:
            return SkillRegistry()
        try:
            dirs = discover_skill_dirs(self._initial_workspace, self.config.skills)
            markdown = load_skills(dirs, disabled=self.config.skills.disabled)
            # Programmatic (Python) skills register themselves via @programmatic_skill and
            # are merged in alongside markdown ones (same name → markdown wins, since it's
            # added last and the registry's last-add wins). Honour the disabled list too.
            blocked = {name.strip().lower() for name in self.config.skills.disabled}
            programmatic = [s for s in builtin_programmatic_skills() if s.name.lower() not in blocked]
            # Third-party .py skills live in the same dirs as markdown skills. They are
            # imported with model invocation forced off (human-triggered only).
            from agent_core.skills.programmatic import discover_external

            external_dirs = [directory for directory in dirs if directory != BUNDLED_DIR]
            programmatic.extend(
                skill for skill in discover_external(external_dirs) if skill.name.lower() not in blocked
            )
            return SkillRegistry(programmatic + markdown)
        except Exception as exc:  # noqa: BLE001 - skill loading must never crash agent construction
            logger.warning(
                "skill loading failed; continuing with no skills: %s: %s",
                type(exc).__name__, exc,
            )
            return SkillRegistry()

    def _is_unattended_mode(self, mode: PermissionMode | str | None = None) -> bool:
        """True for modes that can execute without per-call human confirmation."""
        try:
            resolved = PermissionMode(self.config.permission if mode is None else mode)
        except ValueError:
            return False
        return resolved in {PermissionMode.AUTO, PermissionMode.DONTASK, PermissionMode.BYPASS}

    def _enforce_unattended_sandbox_requirement(self, mode: PermissionMode | str) -> None:
        """D3: unattended modes (auto/dontask/bypass) must not run with zero isolation.

        Those modes execute WRITE (and for bypass, DANGEROUS) tools without per-call
        confirmation, so the OS sandbox is the only remaining boundary — if it is
        disabled or unavailable, refuse to construct. Interactive runs are offered a
        one-off "continue unsandboxed?" confirmation instead. The explicit opt-out
        (``[sandbox] allow_unattended_unsandboxed`` or ``AGENT_SANDBOX_ALLOW_UNATTENDED``,
        read here so embedded/test constructions honor it too) is logged, never silent.
        """
        try:
            resolved = PermissionMode(mode)
        except ValueError:
            return  # unknown mode string — PermissionPolicy will reject it just below
        if not self._is_unattended_mode(resolved):
            return
        if self.sandbox.is_enabled():
            return
        env = os.getenv("AGENT_SANDBOX_ALLOW_UNATTENDED")
        env_opt_out = env is not None and env.strip().lower() in {"1", "true", "yes", "on"}
        managed_requires_sandbox = False
        if self.managed_policy_provider is not None:
            managed_requires_sandbox = (
                self.managed_policy_provider.load().require_sandbox_for_unattended
            )
        if (
            self.config.sandbox.allow_unattended_unsandboxed or env_opt_out
        ) and not managed_requires_sandbox:
            self._unsandboxed_permission_ack = True
            logger.warning(
                "permission mode %r runs without per-call confirmation AND without a "
                "sandbox (explicit allow_unattended_unsandboxed opt-out)",
                resolved.value,
            )
            return
        if self._unsandboxed_permission_ack:
            return
        reason = (
            self.sandbox.unavailable_reason()
            or "the sandbox is disabled ([sandbox] enabled = false)"
        )
        message = (
            f"Permission mode '{resolved.value}' executes commands without per-call "
            f"confirmation, but {reason}."
        )
        if self.ui.is_live and self.ui.confirm_action(message):
            self._unsandboxed_permission_ack = True
            logger.warning("user confirmed running mode %r without a sandbox", resolved.value)
            return
        raise SandboxRequiredError(
            message
            + " Enable the sandbox ([sandbox] enabled = true / --sandbox), switch to an "
            "attended permission mode, or opt out explicitly with [sandbox] "
            "allow_unattended_unsandboxed = true (env AGENT_SANDBOX_ALLOW_UNATTENDED=1)."
        )

    def _announce_managed_policy(self, definition: ManagedPolicyDefinition) -> None:
        """One-time run-log event recording that an administrator policy is in force.

        The payload carries the digest (truncated), flags and rule counts only —
        never rule text, which is the administrator's deployment detail.
        """
        snapshot = definition.snapshot()
        if not (
            definition.digest
            or definition.allow
            or definition.deny
            or definition.ask
            or snapshot.forbidden_modes
            or snapshot.require_sandbox_for_unattended
            or snapshot.allow_managed_rules_only
            or snapshot.disable_persistent_grants
        ):
            return
        self.logger.write_nowait(
            "managed_policy",
            {"state": "active", **self._managed_policy_payload(snapshot, definition)},
        )

    def _on_managed_policy_reload(
        self, snapshot: ManagedPolicySnapshot, definition: ManagedPolicyDefinition
    ) -> None:
        """PermissionPolicy listener: a live reload swapped the effective policy."""
        self.logger.write_nowait(
            "managed_policy",
            {"state": "reloaded", **self._managed_policy_payload(snapshot, definition)},
        )

    @staticmethod
    def _managed_policy_payload(
        snapshot: ManagedPolicySnapshot, definition: ManagedPolicyDefinition
    ) -> dict[str, Any]:
        return {
            "digest": snapshot.policy_digest[:12] or None,
            "forbidden_modes": sorted(mode.value for mode in snapshot.forbidden_modes),
            "require_sandbox_for_unattended": snapshot.require_sandbox_for_unattended,
            "allow_managed_rules_only": snapshot.allow_managed_rules_only,
            "disable_persistent_grants": snapshot.disable_persistent_grants,
            "rules": {
                "allow": len(definition.allow),
                "deny": len(definition.deny),
                "ask": len(definition.ask),
            },
        }

    def set_permission_mode(
        self,
        mode: PermissionMode | str,
        *,
        source: str = "api",
    ) -> PermissionMode:
        """Atomically switch configuration, execution policy, and web egress mode."""
        target = PermissionMode(mode)
        previous = PermissionMode(self.config.permission)
        if target == previous:
            return target

        reload_error = self.permissions.refresh_managed_policy()
        if reload_error is not None:
            raise ValueError(f"managed policy reload failed: {reload_error}")
        if target in self.permissions.managed_policy.forbidden_modes:
            raise ValueError(f"permission mode {target.value!r} is forbidden by managed policy")

        self._enforce_unattended_sandbox_requirement(target)
        self.permissions.allow_unsandboxed_unattended = self._unsandboxed_permission_ack
        if target is PermissionMode.PLAN and previous is not PermissionMode.PLAN:
            self.session.plan_state.enter(
                previous.value,
                self.session.plan_store.path_for(self.session_id, self.session.agent_id),
            )
        self.config.permission = target
        self.permissions.mode = target
        for tool in self.registry.list():
            if isinstance(tool, WebPolicyAwareMixin):
                tool.bind_web_policy(self.config.web, unattended=self._is_unattended_mode(target))
        try:
            self.logger.write_nowait(
                "permission_mode",
                {
                    "from": previous.value,
                    "to": target.value,
                    "source": source,
                    "sandboxed": self.sandbox.is_enabled(),
                    "unsandboxed_ack": self._unsandboxed_permission_ack,
                },
            )
        except OSError as exc:
            # Audit is observational: an unwritable run directory must be visible,
            # but must not leave the already-validated live policy half-switched.
            logger.warning("could not write permission_mode audit event: %s", exc)
        if previous is PermissionMode.PLAN and target is not PermissionMode.PLAN:
            self.session.plan_state.clear()
        return target

    def _sync_permission_mode_context(self, messages: list[Message]) -> None:
        """Refresh the mode system block immediately before every provider call."""
        system = next((message for message in messages if message.role == "system"), None)
        if system is None:
            return
        base = system.content.split(_MODE_CONTEXT_START, 1)[0]
        if PermissionMode(self.config.permission) is not PermissionMode.PLAN:
            system.content = base
            return
        artifact = self.session.plan_state.artifact_path
        detail = PLAN_MODE_TEXT + f"\nPlan artifact: {artifact}"
        system.content = base + _MODE_CONTEXT_START + detail + _MODE_CONTEXT_END

    async def compact_now(self, messages: list[Message]) -> tuple[list[Message], int]:
        """Force a compaction fold of ``messages`` now, ignoring the token gate.

        Reuses the reactive (always-compacts) path and the agent's own summarizer, so a
        chat ``/compact`` produces the same kind of fold the loop would. Returns the
        compacted history and the number of characters saved (0 when nothing folded).
        Best-effort: any failure returns the input unchanged with 0 saved.
        """
        before = sum(len(m.content) for m in messages)
        try:
            compacted, _events = await self.compression.reactive_compact(
                messages,
                model=self.config.model,
                token_estimator=self._estimate_tokens,
                summarizer=self._summarizer,
            )
        except Exception as exc:  # noqa: BLE001 - a manual compact must never crash the chat session
            logger.warning(
                "manual compaction failed; history left unchanged: %s: %s",
                type(exc).__name__, exc,
            )
            return messages, 0
        after = sum(len(m.content) for m in compacted)
        return compacted, max(0, before - after)

    @staticmethod
    def default_registry() -> ToolRegistry:
        # The tool set lives in the tools package (self-registered via @builtin_tool
        # and auto-discovered) — adding a tool there needs no change here.
        registry = ToolRegistry()
        populate_registry(registry)
        return registry

    def select_plugin_presentation(self, kind: str, name: str) -> None:
        values = self.plugin_output_styles if kind == "output-style" else self.plugin_themes
        if name and name not in values:
            raise ValueError(f"unknown plugin {kind}: {name}")
        if kind == "output-style":
            self._plugin_selected_output_style = name
        elif kind == "theme":
            self._plugin_selected_theme = name
        else:
            raise ValueError("plugin presentation kind must be output-style or theme")
        self._refresh_plugin_presentation()

    def _refresh_plugin_presentation(self) -> None:
        if self._plugin_selected_output_style not in self.plugin_output_styles:
            self._plugin_selected_output_style = ""
        if self._plugin_selected_theme not in self.plugin_themes:
            self._plugin_selected_theme = ""
        additions: list[str] = []
        if self._plugin_selected_output_style:
            additions.append(
                "Selected plugin output style:\n"
                + self.plugin_output_styles[self._plugin_selected_output_style]
            )
        if self._plugin_selected_theme:
            additions.append(
                "Selected plugin presentation theme:\n"
                + self.plugin_themes[self._plugin_selected_theme]
            )
        self.config.system_prompt = self._plugin_base_system_prompt + (
            "\n\n" + "\n\n".join(additions) if additions else ""
        )

    async def run(
        self,
        task: str,
        should_cancel: Callable[[], bool] | None = None,
        deadline: float | None = None,
        history: list[Message] | None = None,
        midturn_drain: Callable[[], list[Message]] | None = None,
        *,
        _user_messages: list[Message] | None = None,
        execution_scope: ExecutionScope | None = None,
        task_contract: TaskContract | None = None,
        resume_task: bool = False,
        require_review: bool = False,
        require_verification: bool = False,
    ) -> AgentRunResult:
        """Run within one root/inherited execution budget, including preflight work."""

        started = time.monotonic()
        self._requested_task_contract = task_contract
        self._resume_task_requested = resume_task
        self._require_review = require_review
        self._require_verification = require_verification or self.config.verifier.mode == "required"
        self.session.task_run = None
        owned_scope = execution_scope is None
        if execution_scope is None:
            if deadline is None and self.config.max_wall_seconds is not None:
                deadline = started + self.config.max_wall_seconds
            execution_scope = ExecutionScope.for_workspace(
                self.session.workspace,
                deadline=deadline,
                cancel_probe=should_cancel,
                recovery_context={
                    "session_id": self.session_id,
                    "run_id": self.logger.run_id,
                },
            )
        else:
            execution_scope = execution_scope.child(
                deadline=deadline,
                workspace=self.session.workspace,
                recovery_context={
                    "session_id": self.session_id,
                    "run_id": self.logger.run_id,
                },
            )
        self._active_scope = execution_scope
        self._active_deadline = execution_scope.deadline
        try:
            with execution_scope_context(execution_scope):
                # Crash-recovery preflight draws from the same budget as the loop:
                # a deadline or cancellation that trips here lands in the same
                # stopped-result handlers as one tripping mid-run.
                preflight = asyncio.to_thread(
                    TurnExecutionJournal.require_recovered,
                    self.executor.journal_storage,
                    history_path=self.transcript.path if self.transcript is not None else None,
                )
                try:
                    await execution_scope.run_awaitable(preflight)
                except BaseException:
                    # If the scope rejected the preflight before starting it (already
                    # cancelled / past deadline), the coroutine never ran — close it
                    # so it can't leak as an unawaited-coroutine warning. Closing is
                    # a no-op once the coroutine has run.
                    preflight.close()
                    raise
                return await self._run_scoped(
                    task,
                    history=history,
                    midturn_drain=midturn_drain,
                    _user_messages=_user_messages,
                    scope=execution_scope,
                    started=started,
                )
        except TimeoutError:
            messages = list(getattr(self, "_active_messages", []))
            if not messages:
                messages = [Message("system", self.config.system_prompt), Message("user", task)]
            return await self._stopped(
                messages, 0, "deadline", "reaching the wall-clock deadline"
            )
        except asyncio.CancelledError:
            # Convert only this execution tree's cooperative token/probe into the
            # product-level stopped result. Cancellation of the caller task itself
            # remains structural and must propagate.
            if not execution_scope.cancelled():
                raise
            messages = list(getattr(self, "_active_messages", []))
            if not messages:
                messages = [Message("system", self.config.system_prompt), Message("user", task)]
            return await self._stopped(
                messages, 0, "interrupted", "being interrupted by the user (Esc)"
            )
        finally:
            if self.session.background_tasks is not None:
                try:
                    await asyncio.wait_for(self.session.background_tasks.close_run(
                        self.session.background_tasks.active_run), execution_scope.cleanup_timeout)
                except Exception as exc:
                    await self.logger.write("background_cleanup_error", {"error": type(exc).__name__})
            self._active_scope = None
            self._active_deadline = None
            if owned_scope:
                await execution_scope.close()
            await self._emit_task_metrics(started)

    async def _emit_task_metrics(self, started: float) -> None:
        task_run = self.session.task_run
        if task_run is None:
            return
        tracker = self.session.revision_tracker
        try:
            await self.logger.write("task_metrics", {
                "task_id": task_run.id, "status": task_run.status,
                "duration_seconds": time.monotonic() - started,
                "input_tokens": self._run_input_tokens, "output_tokens": self._run_output_tokens,
                "verification_attempts": len(task_run.evidence),
                "verification_failures": sum(e.state != "completed" or e.exit_code != 0 for e in task_run.evidence),
                "tool_failures": len(task_run.failures), "review_attempts": len(task_run.reviews),
                "behavioral_verifier_attempts": len(task_run.verifier_runs),
                "answer_review_attempts": len(task_run.answer_reviews),
                "review_passed": bool(task_run.reviews and task_run.reviews[-1].get("status") == "passed"),
                "checkpoint_count": sum("id" in c for c in task_run.checkpoints),
                "snapshot": tracker.totals if tracker is not None else {},
            })
        except Exception as exc:
            logging.getLogger(__name__).warning("task outcome metrics unavailable: %s", type(exc).__name__)

    async def _run_scoped(
        self,
        task: str,
        *,
        history: list[Message] | None,
        midturn_drain: Callable[[], list[Message]] | None,
        _user_messages: list[Message] | None,
        scope: ExecutionScope,
        started: float,
    ) -> AgentRunResult:
        """Reap run-scoped fire-and-forget tasks on every exit, then return the result.

        The natural-end and ``_stopped`` paths reap inline; this ``finally`` covers the
        exception escapes (provider errors, transient protocol failures) so a background
        hook or a pending tool-use label can never leak past the run that created it.
        """
        try:
            return await self._run_scoped_loop(
                task,
                history=history,
                midturn_drain=midturn_drain,
                _user_messages=_user_messages,
                scope=scope,
                started=started,
            )
        except asyncio.CancelledError:
            if self.session.task_run is not None:
                self.session.task_run.status = "cancelled"
                await self.session.persist_task_async()
            raise
        except Exception:
            active_task = self.session.task_run
            if active_task is not None and active_task.status == "running":
                active_task.status = "failed"
                await self.session.persist_task_async()
            raise
        finally:
            await self._cancel_pending_tool_use_summary()
            # The natural-end and ``_stopped`` paths already reaped inline (their
            # awaits let slow hooks finish), so whatever is still registered here
            # belongs to an exception escape — a dead run. Cancel before reaping so
            # a stuck observational hook cannot pin the unwind.
            for hook_task in list(self._background_hook_tasks):
                hook_task.cancel()
            await self._reap_background_hooks()

    async def _run_scoped_loop(
        self,
        task: str,
        *,
        history: list[Message] | None,
        midturn_drain: Callable[[], list[Message]] | None,
        _user_messages: list[Message] | None,
        scope: ExecutionScope,
        started: float,
    ) -> AgentRunResult:
        """Drive the ReAct loop to completion and return the final answer.

        The single (async) entry point: synchronous callers wrap the coroutine in
        one top-level ``asyncio.run(agent.run(task))``; async callers just await it.

        ``deadline`` is a ``time.monotonic()`` timestamp shared by an enclosing run:
        sub-agents/teammates inherit the parent's deadline so the whole fan-out is
        bounded by one wall-clock budget instead of each child getting a fresh one.
        When ``None``, the deadline is derived from ``config.max_wall_seconds`` (and
        is itself ``None`` when that is unset, disabling the wall cap).

        ``history`` seeds the loop with a prior conversation — the mechanism behind both
        ``chat`` cross-turn memory and ``--resume``/``--continue``. The system prompt and
        project context are rebuilt fresh each call (so any system messages carried in
        ``history`` are dropped), and the history is assumed already persisted, so it is
        only re-linked into the message chain, not re-written to the transcript.
        """
        scope.raise_if_cancelled()
        self._last_message_uuid = None
        self._pending_tool_use_summary = None
        self._background_hook_tasks = set()
        self._run_start_time = started
        self._run_input_tokens = 0
        self._run_output_tokens = 0
        self._run_context_tokens = 0
        # Per-task VM rollback: restore the base snapshot so each run starts from a clean
        # guest (no-op for native/container tiers and when reset_each_task is off).
        self.sandbox.reset()
        scope.raise_if_cancelled()
        # A live UI's interactive permission prompt runs on a worker thread; give it
        # the running loop so it can bridge the prompt back onto the main thread.
        if self.ui.is_live:
            self.ui.bind_event_loop(asyncio.get_running_loop())
        await scope.run_awaitable(self._sync_plugin_monitors())
        user_messages = list(_user_messages) if _user_messages is not None else [Message("user", task)]
        if not user_messages:
            raise ValueError("at least one user message is required")
        if any(message.role != "user" for message in user_messages):
            raise ValueError("run user messages must all have role='user'")
        default_source = (
            PromptSource.RESUME.value if history else PromptSource.INITIAL.value
        )
        for submitted in user_messages:
            submitted.metadata.setdefault(
                "prompt_source",
                str(submitted.metadata.get("queue_delivery") or default_source),
            )
        user_message = user_messages[0]
        system_prompt = self.config.system_prompt
        messages: list[Message] = [Message("system", system_prompt), *user_messages]
        # ``_recall``/``_inject_project_context`` position the recall and pinned
        # userContext blocks relative to the trailing user task, so the task must already
        # be in place. Final front order: system(+gitStatus) → (recall) → userContext → task.
        await scope.run_awaitable(self._inject_project_context(messages))
        if self._plugin_notifications:
            pending = list(self._plugin_notifications)
            self._plugin_notifications.clear()
            envelope = canonicalize_untrusted_context(
                json.dumps(pending, ensure_ascii=False),
                PromptSource.PLUGIN_NOTIFICATION,
            )
            notice = Message(
                "user",
                envelope.canonical_text,
                metadata={
                    "plugin_notification": True,
                    "prompt_ingress": envelope.metadata(),
                },
            )
            messages.insert(messages.index(user_message), notice)
        self._sync_permission_mode_context(messages)
        # Splice prior conversation in just before the new task (after the pinned context),
        # so the order is [system, (recall), userContext, ...history..., task]. System and
        # pinned context are rebuilt fresh above, so any carried in ``history`` are dropped
        # to avoid stacking a new copy on every turn.
        if history:
            insert_at = messages.index(user_message)
            for past in history:
                if past.role == "system" or past.metadata.get("pinned") == "user_context":
                    continue
                messages.insert(insert_at, past)
                insert_at += 1
                self._last_message_uuid = past.uuid
                if not self.runtime.durable_head.persistence_degraded:
                    self.runtime.durable_head.durable_head_id = past.uuid
        # The new batch was present while recall/project context found its anchor.
        # Re-add each message sequentially below so hook-added context and transcript
        # parent links stay in exact per-command order.
        for submitted in user_messages:
            messages.remove(submitted)
        # SessionStart (observational) fires once per agent, on its first run —
        # before UserPromptSubmit so subscribers see the session open first.
        if not self._session_start_fired:
            self._session_start_fired = True
            await scope.run_awaitable(self._fire_observational(
                HookEvent.SESSION_START,
                {"run_id": self.logger.run_id, **self._trace_fields()},
                messages,
            ))
        # UserPromptSubmit fires once the task is in place but before the first model
        # call, so a hook can abort the run (block), rewrite the task to neutralize untrusted
        # framing (transformed_prompt), or inject extra grounding (additional_context). The new
        # task is chained + persisted inside the helper, *after* the hook, so a rewrite is what
        # gets recorded and sent to the model.
        batch_mode = _user_messages is not None
        first_should_query = True
        first_block_reason = ""
        for index, submitted in enumerate(user_messages):
            messages.append(submitted)
            blocked, was_blocked = await scope.run_awaitable(self._run_user_prompt_hooks(
                messages,
                submitted,
                submitted.content,
                blocked_as_warning=batch_mode or index > 0,
            ))
            if index == 0 and was_blocked:
                first_should_query = False
                first_block_reason = (
                    messages[-1].metadata.get("reason", "")
                    if messages
                    else ""
                )
            if blocked is not None:
                return blocked
        if not first_should_query:
            answer = str(first_block_reason or "First queued prompt was blocked by a hook.")
            self._emit_recap(messages, 0, "blocked")
            await self.logger.write("final", {"answer": answer, "stopped": "blocked", "status": "blocked"})
            return AgentRunResult(answer, messages, 0, self.logger.run_id, "blocked")
        accepted_ids = {message.uuid for message in messages}
        canonical_task = "\n".join(
            submitted.content
            for submitted in user_messages
            if submitted.uuid in accepted_ids
        )
        restored = await asyncio.to_thread(cast(TaskStore, self.session.task_store).load) if self._resume_task_requested else None
        if self._resume_task_requested and (restored is None or restored.status == "completed"):
            raise ValueError("resume_task requires an unfinished task in the selected session")
        if restored is not None and restored.status != "completed":
            self.session.task_run = restored
            if self._require_review and not restored.contract.review_required:
                if not restored.baseline_checkpoint:
                    raise ValueError("cannot add required review on resume without an original source baseline")
                restored.contract = replace(restored.contract, review_required=True)
            if restored.execution_workspace and restored.execution_workspace != str(self.session.workspace.resolve()):
                manager = self.session.worktree_manager
                if restored.workspace_binding is None or manager is None:
                    raise ValueError("resume_task requires the recorded execution workspace: " + restored.execution_workspace)
                await scope.run_awaitable(manager.restore_owned(restored.workspace_binding))
            restored.status = "running"
        else:
            baseline = await scope.run_awaitable(self.session.capture_revision())
            contract = self._requested_task_contract or TaskContract(canonical_task, review_required=self._require_review)
            if self.permissions.delegated_paths:
                contract = replace(contract, allowed_paths=self.permissions.delegated_paths)
            if self._require_review and not contract.review_required:
                contract = replace(contract, review_required=True)
            self.session.task_run = TaskRun(contract, baseline, checks_locked=self._requested_task_contract is not None)
            if self._requested_task_contract is not None:
                self.permissions.bind_caller_checks(self.session.task_run)
            self.session.task_run.execution_workspace = str(self.session.workspace.resolve())
            if contract.review_required:
                from agent_core.tools.codeintel import path_allowed
                checkpoint = await asyncio.to_thread(cast(CheckpointStore, self.session.checkpoint_store).capture,
                    self.session.task_run, baseline, "task baseline", allowed=lambda path: path_allowed(self.session, path, "create_checkpoint"))
                self.session.task_run.baseline_checkpoint = checkpoint.id
        if self._require_verification:
            self.session.task_run.contract = replace(self.session.task_run.contract, verification_required=True)
        if self.session.task_run is not None and restored is None:
            await self._fire_observational(
                HookEvent.TASK_CREATED,
                {
                    "task_id": self.session.task_run.id,
                    "goal": self.session.task_run.contract.goal[:2000],
                    "checks": len(self.session.task_run.contract.checks),
                    "review_required": self.session.task_run.contract.review_required,
                    "verification_required": self.session.task_run.contract.verification_required,
                },
                messages,
                scope=scope,
            )
        if self.session.background_tasks is not None:
            self.session.background_tasks.begin_run(self.session.task_run.id)
        self._background_seen = {str(event_id) for message in messages
                                 for event_id in message.metadata.get("background_event_ids", [])}
        self._background_durable_events = set(self._background_seen)
        await self._recover_background_notifications(scope)
        self.session.code_working_set = None
        from agent_core.codeintel.runtime import ensure_working_set, codeintel_enabled
        if codeintel_enabled(self.session):
            ensure_working_set(self.session)
        await self.session.persist_task_async()
        await scope.run_awaitable(self._recall(canonical_task, messages))
        discovery = await scope.run_awaitable(asyncio.to_thread(
            self.capability_manager.auto_discover,
            canonical_task,
        ))
        if discovery.get("searched"):
            discovery_envelope = canonicalize_untrusted_context(json.dumps(
                {
                    "matches": discovery.get("matches", [])[:5],
                    "activations": discovery.get("activations", {}),
                },
                ensure_ascii=False,
            ), PromptSource.CAPABILITY_DISCOVERY)
            messages.append(
                Message(
                    "user",
                    discovery_envelope.canonical_text,
                    metadata={
                        "capability_discovery": True,
                        "prompt_ingress": discovery_envelope.metadata(),
                    },
                )
            )
            await self.logger.write(
                "capability_discovery",
                {
                    "match_count": len(discovery.get("matches", [])),
                    "activations": discovery.get("activations", {}),
                },
            )
        # Exposed read-only to the persistent terminal's Ctrl+O transcript snapshot.
        self._active_messages = messages

        cancelled = scope.cancelled
        deadline = scope.deadline
        start = started
        # Soft deadline: a fraction of *this run's* window (not max_wall_seconds, which
        # may differ from the inherited budget), after which we nudge the model once.
        soft_threshold: float | None = None
        if deadline is not None and self.config.soft_deadline_fraction < 1.0:
            soft_threshold = start + (deadline - start) * self.config.soft_deadline_fraction
        wrapup_sent = False
        # How many times a Stop hook has blocked termination so far this run; bounds
        # the "可阻断/可续跑" continuation so a stop hook can't pin the loop forever.
        stop_blocks = 0
        verification_blocks = 0
        no_progress_rounds = 0
        step = 0
        dependency_wait = False
        while True:
            if dependency_wait:
                await self._wait_background(messages, scope, midturn_drain)
                dependency_wait = False
            await self._drain_background_notifications(messages)
            self._refresh_task_context(messages)
            if self.session.task_run.stalled():
                no_progress_rounds += 1
                if no_progress_rounds > 2:
                    return await self._stopped(messages, step, "no_progress", "repeated failures without a code or plan change")
            else:
                no_progress_rounds = 0
            # The natural exit below — the model returning no tool calls — is the primary
            # stop, so a task can take as many tool turns as it needs. These guards are only
            # a safety net so a runaway or stuck loop can't spin forever: a cooperative
            # cancel signal (e.g. the user pressing Esc), an optional hard step ceiling,
            # and a wall-clock deadline that bounds the whole run.
            if cancelled():
                return await self._stopped(messages, step, "interrupted", "being interrupted by the user (Esc)")
            if self.config.max_steps is not None and step >= self.config.max_steps:
                return await self._stopped(messages, step, "max_steps", "reaching max_steps")
            if deadline is not None:
                now = time.monotonic()
                if now > deadline:
                    return await self._stopped(messages, step, "deadline", "reaching the wall-clock deadline")
                # One-time soft nudge so the model can wrap up before the hard stop.
                if soft_threshold is not None and not wrapup_sent and now >= soft_threshold:
                    messages.append(Message("system", WRAPUP_TEXT, metadata={"deadline_wrapup": True}))
                    await self.logger.write("deadline_wrapup", {"step": step})
                    wrapup_sent = True
            step += 1

            # Build the post-compact file re-injection attachments once per turn; they
            # are appended to the conversation tail ONLY if a real fold happens (the
            # pipeline forwards them to build_post_compact_messages inside the collapse
            # stage). Empty when nothing has been read yet.
            attachments = self._build_read_attachments()
            # Cheap deterministic hygiene (snip, microcompact) runs EVERY turn, ahead of
            # the auto-compact gate — so the gate, the PreCompact predicate, and any fold
            # all evaluate the post-hygiene state, and a lossy LLM fold fires only when
            # deletion alone can't keep context under the threshold (reference pipeline
            # order). Hygiene-only changes never write a compaction boundary (no summary
            # in the (uuid, version) diff) and don't drive the UI's fold progress bar.
            # Idle-gap hygiene (off by default): after a long break between turns the
            # keep window shrinks — old results are likely stale and the prompt cache is
            # cold anyway (reference: timeBasedMicrocompact).
            now = time.monotonic()
            idle_minutes = None if self._last_activity_at is None else (now - self._last_activity_at) / 60
            self._last_activity_at = now
            idle_keep: int | None = None
            idle_gap = self.config.compression.microcompact_idle_gap_minutes
            if idle_gap is not None and idle_minutes is not None and idle_minutes >= idle_gap:
                idle_keep = self.config.compression.microcompact_idle_keep_recent
            messages, hygiene_events = self.compression.run_cheap_stages(messages, keep_recent=idle_keep)
            if hygiene_events:
                self._active_messages = messages
                for event in hygiene_events:
                    await self.logger.write("compression", asdict(event))
            # PreCompact fires only when a proactive fold is actually imminent (the gate
            # predicate mirrors auto_compact's own check). A hook may block the fold this
            # turn or inject grounding; PostCompact fires afterwards with the new summary.
            skip_compaction = False
            if self.compression.should_compact(
                messages, model=self.config.model, token_estimator=self._estimate_tokens
            ):
                pre = await self._run_pre_compact_hooks(messages, "auto")
                skip_compaction = pre.block
            if not skip_compaction:
                before_compaction = list(messages)
                from agent_core.tracing import span as _trace_span

                with _trace_span("context.auto_compact", step=step):
                    messages, events = await self.compression.auto_compact(
                        messages,
                        model=self.config.model,
                        token_estimator=self._estimate_tokens,
                        summarizer=self._summarizer,
                        on_stage=self._compaction_reporter(reactive=False),
                        attachments=attachments,
                    )
                self._active_messages = messages
                for event in events:
                    await self.logger.write("compression", asdict(event))
                await self._commit_compaction_boundary(before_compaction, messages)
                # PostCompact fires on a real fold, not on breaker-only observability
                # events (nothing was compacted on a failure/reset/tripped round).
                if any(event.stage != "autocompact_breaker" for event in events):
                    await self._run_post_compact_hooks(messages, before_compaction, "auto")

            # One batch spans this provider attempt. In quiet/headless runs the sink is
            # still installed when streaming tool execution is enabled: transport
            # streaming is what exposes completed tool blocks early; display is optional.
            tool_batch = self.executor.begin_batch(
                messages=messages, should_cancel=cancelled, execution_scope=scope
            )
            sink: StreamHandler | None = None
            if self.config.stream and (self.ui.is_live or self.config.streaming_tool_execution):
                capabilities = provider_capabilities(self.provider)
                if (
                    self.config.streaming_tool_execution
                    and capabilities.tool_stream_boundary != "explicit"
                ):
                    await self.logger.write(
                        "provider_capability",
                        {
                            "tool_stream_boundary": capabilities.tool_stream_boundary,
                            "streaming_tool_execution": "degraded",
                            "reason": capabilities.reason,
                        },
                    )
                sink = _TurnStreamHandler(
                    self.ui,
                    (
                        tool_batch
                        if self.config.streaming_tool_execution
                        and capabilities.tool_stream_boundary == "explicit"
                        else None
                    ),
                    display=self.ui.is_live,
                )
            self.ui.on_turn_start()
            try:
                self._sync_permission_mode_context(messages)
                from agent_core.tracing import span as _trace_span

                with _trace_span(
                    "llm.complete", model=self.config.model, step=step, messages=len(messages)
                ):
                    result = await self.provider.complete(
                        messages, self.registry.schemas_for_llm(), self._provider_config(), stream=sink,
                        should_cancel=cancelled, scope=scope,
                    )
            except asyncio.CancelledError:
                await tool_batch.abort("provider_cancelled")
                if cancelled():
                    return await self._stopped(messages, step, "interrupted", "being interrupted by the user (Esc)")
                raise
            except LLMContextTooLongError as exc:
                await tool_batch.abort("context_too_long")
                # Reactive recovery, bounded so a 413 can never loop forever: summarize
                # aggressively once, then retry ``complete`` up to MAX_PTL_RETRIES times,
                # peeling the oldest whole API rounds before each retry. If a retry still
                # 413s and nothing is left to drop (< 2 rounds), or the retries are
                # exhausted, the overflow propagates.
                gap = parse_prompt_too_long_gap(str(exc))
                before_compaction = list(messages)
                # PreCompact fires for observability/grounding; its block flag is IGNORED
                # here — reactive compaction recovers from an actual overflow and must run.
                await self._run_pre_compact_hooks(messages, "reactive")
                messages, events = await self.compression.reactive_compact(
                    messages,
                    model=self.config.model,
                    token_estimator=self._estimate_tokens,
                    summarizer=self._summarizer,
                    on_stage=self._compaction_reporter(reactive=True),
                    attachments=self._build_read_attachments(),
                )
                self._active_messages = messages
                for event in events:
                    await self.logger.write("compression", {**asdict(event), "reactive": True})
                await self._commit_compaction_boundary(before_compaction, messages)
                if events:
                    await self._run_post_compact_hooks(messages, before_compaction, "reactive")
                result = None
                for _ in range(MAX_PTL_RETRIES):
                    tool_batch = self.executor.begin_batch(
                        messages=messages, should_cancel=cancelled, execution_scope=scope
                    )
                    sink = None
                    if self.config.stream and (self.ui.is_live or self.config.streaming_tool_execution):
                        capabilities = provider_capabilities(self.provider)
                        if (
                            self.config.streaming_tool_execution
                            and capabilities.tool_stream_boundary != "explicit"
                        ):
                            await self.logger.write(
                                "provider_capability",
                                {
                                    "tool_stream_boundary": capabilities.tool_stream_boundary,
                                    "streaming_tool_execution": "degraded",
                                    "reason": capabilities.reason,
                                },
                            )
                        sink = _TurnStreamHandler(
                            self.ui,
                            (
                                tool_batch
                                if self.config.streaming_tool_execution
                                and capabilities.tool_stream_boundary == "explicit"
                                else None
                            ),
                            display=self.ui.is_live,
                        )
                    self.ui.on_turn_start()
                    try:
                        self._sync_permission_mode_context(messages)
                        result = await self.provider.complete(
                            messages, self.registry.schemas_for_llm(), self._provider_config(), stream=sink,
                            should_cancel=cancelled, scope=scope,
                        )
                        break
                    except asyncio.CancelledError:
                        await tool_batch.abort("provider_cancelled")
                        if cancelled():
                            return await self._stopped(
                                messages, step, "interrupted", "being interrupted by the user (Esc)"
                            )
                        raise
                    except LLMContextTooLongError as exc_retry:
                        await tool_batch.abort("context_too_long")
                        gap = parse_prompt_too_long_gap(str(exc_retry)) or gap
                        truncated = truncate_head_for_ptl_retry(
                            messages, token_gap=gap, token_estimator=self._estimate_tokens
                        )
                        if truncated is not None:
                            messages = truncated
                            self._active_messages = messages
                            await self.logger.write(
                                "compression",
                                {"stage": "ptl_head_truncate", "reactive": True, "kept": len(messages)},
                            )
                            continue
                        # No whole round is safe to drop (< 2 rounds) — a single oversized
                        # round/message is the whole overflow. Last resort: head/tail-truncate
                        # the largest non-preserved messages so the prompt finally fits. We
                        # must shed at least the known gap (else a fraction of the estimate).
                        need = gap or max(1, self._estimate_tokens(messages) // 5)
                        shrunk = shrink_oversize_messages(
                            messages, tokens_to_drop=need, token_estimator=self._estimate_tokens
                        )
                        if shrunk is None:
                            # Even the largest messages are already at their floor — nothing
                            # left to shrink. Surface the overflow rather than spin.
                            raise
                        messages = shrunk
                        self._active_messages = messages
                        await self.logger.write(
                            "compression",
                            {"stage": "ptl_shrink", "reactive": True, "kept": len(messages)},
                        )
                    except Exception:
                        await tool_batch.abort("provider_error")
                        raise
                if result is None:
                    # Exhausted MAX_PTL_RETRIES without a successful completion.
                    raise exc
            except Exception:
                await tool_batch.abort("provider_error")
                # A fast request may already have transparently fallen back before the
                # normal-speed retry failed. Reflect that session-state transition even
                # though this provider call itself did not complete.
                self._consume_fast_mode_fallback()
                raise

            # Track the running prompt token count from the response usage, when the
            # provider reports it, so the next turn's auto-compact gate thresholds against
            # real usage (parity with the reference) rather than only a char estimate.
            # Also accumulate session-wide input/output totals for the chat ``/cost`` and
            # ``/status`` commands (cheap counters; not part of any contract).
            if result is None:
                raise RuntimeError("provider returned no result after context recovery")
            if not result.termination_proven:
                await tool_batch.finish(
                    result.tool_calls,
                    messages=messages,
                    termination_proven=False,
                    termination_event=result.termination_event,
                )
                raise LLMTransientError(
                    "provider stream ended without a valid terminal protocol event"
                )
            self._consume_fast_mode_fallback()
            if result.usage is not None:
                # ``total_tokens`` (prompt incl. cache + this turn's output) is the anchor
                # the gate carries forward — once this turn is in history its output counts
                # toward the next request's prompt.
                self._last_usage_tokens = result.usage.total_tokens
                self._session_input_tokens += result.usage.input_tokens
                self._session_output_tokens += result.usage.output_tokens
                self._session_cache_read_tokens += result.usage.cache_read_input_tokens
                self._session_cache_creation_tokens += result.usage.cache_creation_input_tokens
                self._run_input_tokens += result.usage.input_tokens
                self._run_output_tokens += result.usage.output_tokens
                self._run_context_tokens = result.usage.context_tokens
                # Fold the true prompt footprint into the estimator's correction
                # multiplier. ``messages`` here is still the exact sent payload
                # (the assistant turn is only appended below).
                self._token_calibrator.calibrate(messages, result.usage.context_tokens)
                # Cache-stability telemetry: per-turn prompt-cache accounting so
                # prefix-cache misses (unstable tool lists, mid-history mutations)
                # are measurable from the run journal instead of guessed at.
                await self.logger.write(
                    "cache_stats",
                    {
                        "step": step,
                        "input_tokens": result.usage.input_tokens,
                        "cache_read_input_tokens": result.usage.cache_read_input_tokens,
                        "cache_creation_input_tokens": result.usage.cache_creation_input_tokens,
                        "context_tokens": result.usage.context_tokens,
                    },
                )

            # Re-poll after the turn completes: an Esc pressed *during* the model
            # call (including a single-turn final answer that requests no tools, and
            # the non-streaming path where deltas can't be polled) is honored here at
            # the next safe point instead of being silently swallowed.
            if cancelled():
                await tool_batch.abort("cancelled_after_stream")
                return await self._stopped(messages, step, "interrupted", "being interrupted by the user (Esc)")

            # Emit the previous tool batch's progress label here — the model call just
            # finished, so the background Haiku task fired last turn has had that whole
            # call to resolve (near-zero added latency). This runs before both the final-
            # answer return and the next tool execution, so neither path drops a label.
            await self._flush_pending_tool_use_summary()

            await self.logger.write(
                "llm",
                {
                    "content": result.content,
                    "tool_calls": [asdict(tool_call) for tool_call in result.tool_calls],
                    "stop_reason": result.stop_reason,
                },
            )
            if result.thinking:
                self.ui.on_thinking(result.thinking)

            tool_call_payloads = [asdict(tool_call) for tool_call in result.tool_calls]
            assistant_metadata: dict[str, object] = {}
            if tool_call_payloads:
                assistant_metadata["tool_calls"] = tool_call_payloads
            # Preserve the raw thinking blocks so the provider can replay them on the
            # next turn (required by the API when thinking and tool use span turns).
            if result.thinking_blocks:
                assistant_metadata["thinking_blocks"] = result.thinking_blocks
            # Preserve provider-owned opaque state so the provider can replay future turns
            # without leaking protocol-specific shapes into the core loop.
            if result.provider_state:
                assistant_metadata["provider_state"] = result.provider_state
            # Anchor this turn's full token footprint on the message itself so the gate
            # estimate can walk back to it and add only the rough cost of messages added
            # since (ports the reference's per-message ``tokenCountWithEstimation``).
            if result.usage is not None:
                assistant_metadata["usage_tokens"] = result.usage.total_tokens
            assistant_message = Message("assistant", result.content, metadata=assistant_metadata)
            if result.tool_calls:
                # Tool-use assistant messages are committed to the transcript only
                # together with all of their ordered observations.
                assistant_message.parent_uuid = self._last_message_uuid
                messages.append(assistant_message)
                self._last_message_uuid = assistant_message.uuid
            else:
                await self._emit(messages, assistant_message)

            # Surface the running token usage to a live UI, once per turn (the only
            # granularity available — usage is known only after the response). Lands right
            # under the streamed assistant block; NullUI ignores it.
            if result.usage is not None:
                # Split the real prompt total into the per-run baseline (system prompt,
                # gitStatus, recall, pinned CLAUDE.md/userContext, tool schemas) vs. what the
                # conversation itself contributes, so a fresh or /clear'd session reads ~0 chat.
                conversation = min(
                    self._conversation_token_estimate(messages), self._run_context_tokens
                )
                self.ui.on_token_usage(
                    {
                        "context_tokens": self._run_context_tokens,
                        "conversation_tokens": conversation,
                        "window": tokens.context_window_for_model(self.config.model),
                        "input_tokens": self._run_input_tokens,
                        "output_tokens": self._run_output_tokens,
                    }
                )

            # PostSampling: fire-and-forget after the assistant turn is in the history, so
            # an observational hook (e.g. background extraction) overlaps the next model
            # call instead of blocking the loop. Awaited only at terminal returns.
            self._fire_post_sampling(messages, result.content)

            # Natural termination: the model stopped requesting tools, so this is the answer.
            if not result.tool_calls:
                # Usually empty and immediate. This also drains/logs a provider anomaly
                # where a streamed tool block disappeared from the authoritative result.
                await tool_batch.finish(
                    [],
                    messages=messages,
                    termination_proven=result.termination_proven,
                    termination_event=result.termination_event,
                )
                if await self._wait_background(messages, scope, midturn_drain):
                    self.ui.on_reasoning(result.content)
                    continue
                current = await scope.run_awaitable(self.session.capture_revision())
                report = verify_completion(
                    self.session.task_run, current,
                    running_processes=bool(self.process_supervisor.running()),
                    background_issues=self._background_completion_issues(),
                    truncated=result.stop_reason in {"max_tokens", "length", "incomplete"},
                    termination_proven=result.termination_proven,
                )
                if any(todo.status != "completed" for todo in self.session.todos.items()):
                    report = replace(report, status="blocked" if report.status == "blocked" else "unverified",
                                     issues=(*report.issues, "unfinished todo items"))
                review_issue = "independent review has not passed on the final revision"
                behavior_issue = "behavioral verifier has not passed on the final revision"
                # Substring match: completion issues may carry a [failure_class] prefix.
                if not any(review_issue not in issue and behavior_issue not in issue for issue in report.issues):
                    ran_check = False
                    behavior, _ = verifier_requirements(self.session.task_run, current, self.config.verifier)
                    if behavior and not matching_verifier(self.session.task_run.verifier_runs, self.session.task_run, current):
                        await self._run_verifier(current)
                        ran_check = True
                    matching = [r for r in self.session.task_run.reviews if r.get("revision") == current.digest and
                                r.get("workspace") == current.workspace and r.get("contract_hash") == contract_hash(self.session.task_run)]
                    if self.session.task_run.contract.review_required and not matching:
                        await scope.run_awaitable(cast(Any, self.session.review_task)(current))
                        ran_check = True
                    if ran_check:
                        current = await scope.run_awaitable(self.session.capture_revision())
                    report = verify_completion(self.session.task_run, current,
                        running_processes=bool(self.process_supervisor.running()),
                        background_issues=self._background_completion_issues(),
                        truncated=result.stop_reason in {"max_tokens", "length", "incomplete"}, termination_proven=result.termination_proven)
                if not report.issues:
                    extra = await self._verify_output(current, result.content)
                    if extra:
                        report = replace(report, status="unverified", issues=extra)
                if report.issues and verification_blocks < self.config.verifier.max_repair_attempts and report.status != "blocked":
                    if verifier_repair_worthwhile(report.issues):
                        verification_blocks += 1
                        details = verifier_repair_details(self.session.task_run, current, result.content)
                        envelope = canonicalize_untrusted_context(
                            "Completion verification failed: " + json.dumps(report.issues) +
                            ("\n" + details if details else "") +
                            ". Update the task plan, run the required verification checks, and resolve these issues. "
                            "If verification cannot run, explain the blocker instead of claiming completion.",
                            PromptSource.HOOK_CONTEXT,
                        )
                        await self._emit(messages, Message("user", envelope.canonical_text,
                            metadata={"completion_verifier": True, "prompt_ingress": envelope.metadata()}))
                        await self.logger.write("verification", asdict(report))
                        self.ui.on_reasoning(result.content)
                        continue
                    # Every remaining issue is an environment/budget failure that another
                    # repair round cannot fix; fall through and report honestly.
                    await self.logger.write("verification",
                        {**asdict(report), "repair_skipped": "non-repairable verification failure"})
                # Stop hook: a hook may BLOCK this stop and force the loop to keep running
                # ("可阻断/可续跑"), bounded by config.max_stop_blocks so it can't loop
                # forever. A block injects the continuation directive and re-enters the loop.
                stop = await self._run_stop_hooks(messages, result.content, stop_blocks)
                if stop.additional_context and not stop.block:
                    await self.logger.write("hook_advisory", {"hook_event": "Stop", "context": stop.additional_context})
                    envelope = canonicalize_untrusted_context(stop.additional_context, PromptSource.HOOK_CONTEXT)
                    await self._emit(messages, Message("user", envelope.canonical_text,
                        metadata={"stop_hook": "advisory", "prompt_ingress": envelope.metadata()}))
                if stop.block and stop_blocks < self.config.max_stop_blocks:
                    stop_blocks += 1
                    directive = (
                        stop.additional_context
                        or stop.reason
                        or "A stop hook requested that you keep working instead of stopping."
                    )
                    directive_envelope = canonicalize_untrusted_context(
                        directive, PromptSource.HOOK_CONTEXT
                    )
                    await self._emit(
                        messages,
                        Message(
                            "user",
                            directive_envelope.canonical_text,
                            metadata={
                                "stop_hook": "continue",
                                "prompt_ingress": directive_envelope.metadata(),
                            },
                        ),
                    )
                    await self.logger.write(
                        "hook",
                        {"event": "Stop", "decision": "continue", "block_count": stop_blocks,
                         "reason": stop.reason},
                    )
                    self.ui.on_reasoning(result.content)
                    continue
                await self._reap_background_hooks()
                if await self._wait_background(messages, scope, midturn_drain):
                    self.ui.on_reasoning(result.content)
                    continue
                # Stop/observational hooks can execute project code. Recheck the
                # revision after they drain before certifying the final result.
                final_revision = await scope.run_awaitable(self.session.capture_revision())
                report = verify_completion(self.session.task_run, final_revision,
                    running_processes=bool(self.process_supervisor.running()),
                    background_issues=self._background_completion_issues(),
                    truncated=result.stop_reason in {"max_tokens", "length", "incomplete"},
                    termination_proven=result.termination_proven)
                if any(todo.status != "completed" for todo in self.session.todos.items()):
                    report = replace(report, status="blocked" if report.status == "blocked" else "unverified",
                                     issues=(*report.issues, "unfinished todo items"))
                extra = await self._verify_output(final_revision, result.content) if not report.issues else verifier_issues(
                    self.session.task_run, final_revision, self.config.verifier, result.content)
                if extra:
                    # Completion issues may carry a [failure_class] prefix; match on the plain text.
                    issues = tuple(i for i in report.issues if not any(i in e for e in extra))
                    report = replace(report, status="blocked" if report.status == "blocked" else "unverified",
                                     issues=tuple(dict.fromkeys((*issues, *extra))))
                if report.issues and verification_blocks < self.config.verifier.max_repair_attempts and report.status != "blocked":
                    if verifier_repair_worthwhile(report.issues):
                        verification_blocks += 1
                        details = verifier_repair_details(self.session.task_run, final_revision, result.content)
                        envelope = canonicalize_untrusted_context(
                            "Final hooks invalidated completion evidence: " + json.dumps(report.issues) +
                            ("\n" + details if details else "") +
                            ". Recheck the workspace and run verification again.", PromptSource.HOOK_CONTEXT)
                        await self._emit(messages, Message("user", envelope.canonical_text,
                            metadata={"completion_verifier": True, "prompt_ingress": envelope.metadata()}))
                        self.ui.on_reasoning(result.content)
                        continue
                    await self.logger.write("verification",
                        {**asdict(report), "repair_skipped": "non-repairable verification failure"})
                if stop.block:
                    report = replace(report, status="blocked" if report.status == "blocked" else "unverified", issues=(*report.issues,
                        "stop gate did not pass: " + str(stop.reason or "continuation budget exhausted")))
                answer = result.content
                if report.status != "completed":
                    answer += "\n\nVerification status: " + report.status + ". " + "; ".join(report.issues)
                self.session.task_run.status = report.status
                await self.session.persist_task_async()
                if report.status == "completed":
                    await self._fire_observational(
                        HookEvent.TASK_COMPLETED,
                        {"task_id": self.session.task_run.id, "status": report.status,
                         "steps": step, "checks": len(self.session.task_run.evidence)},
                        messages,
                    )
                self.ui.on_final(answer)
                if report.status != "completed" and self.config.stream:
                    self.ui.on_stopped(report.status, "completion verification: " + "; ".join(report.issues))
                self._emit_recap(messages, step, report.status)
                final_cost = self.estimated_session_cost()
                final_payload: dict[str, object] = {"answer": answer, "status": report.status, "verification": asdict(report)}
                if final_cost is not None:
                    final_payload["estimated_cost_usd"] = round(final_cost, 6)
                await self.logger.write("final", final_payload)
                await self._fire_observational(
                    HookEvent.NOTIFICATION,
                    {"kind": "run_completed", "status": report.status, "steps": step,
                     "answer_preview": answer[:500]},
                    messages,
                )
                await self._extract_memories(messages)
                return AgentRunResult(answer, messages, step, self.logger.run_id,
                                      report.status, report, self.session.task_run.id)

            # Intermediate turn: show the reasoning that precedes the tool calls.
            self.ui.on_reasoning(result.content)

            tool_batch.prime_history_payload(
                {
                    "assistant": assistant_message.to_dict(),
                    "session_id": self.session_id,
                    "transcript_path": (
                        str(self.transcript.path) if self.transcript is not None else ""
                    ),
                }
            )

            if cancelled():
                await tool_batch.abort("cancelled_before_tool_join")
                return await self._stopped(messages, step, "interrupted", "being interrupted by the user (Esc)")
            # Calls already completed during model sampling resolve immediately here;
            # only the unhidden tail remains on the critical path.
            tool_results = await tool_batch.finish(
                result.tool_calls,
                messages=messages,
                termination_proven=result.termination_proven,
                termination_event=result.termination_event,
            )
            task_revision = await scope.run_awaitable(self.session.capture_revision(strict=False))
            self.session.task_run.current_revision = task_revision.digest
            for call, task_outcome in zip(result.tool_calls, tool_results, strict=True):
                observe_verifier(self.session.task_run, call, task_outcome, task_revision)
                if not task_outcome.ok and task_outcome.metadata.get("error_type") not in {
                    "DependencyStillRunning", "ApprovalRequired", "PermissionDenied", "SandboxUnavailable",
                }:
                    self.session.task_run.record_failure(call.name, call.arguments,
                        str(task_outcome.metadata.get("error_type", "ToolFailed")), task_revision.digest)
                elif task_outcome.ok and (call.name in {"edit_file", "multi_edit", "apply_patch", "write_text_file", "notebook_edit", "merge_change_bundle"} or
                      (call.name == "rollback_checkpoint" and not call.arguments.get("preview", True))):
                    self.session.task_run.mutation_seen = True
            await self.session.persist_task_async()
            dependency_wait = bool(tool_results) and all(
                item.metadata.get("error_type") == "DependencyStillRunning" for item in tool_results)
            if (self.config.verifier.stage_checks and self.config.verifier.mode != "off" and
                any(item.metadata.get("verifier_stage_ready") for item in tool_results)):
                stage_revision = await self.session.capture_revision()
                if (verifier_requirements(self.session.task_run, stage_revision, self.config.verifier)[0] and
                    not matching_verifier(self.session.task_run.verifier_runs, self.session.task_run, stage_revision)):
                    await self._run_verifier(stage_revision)
            if any(item.metadata.get("activation_pending") for item in tool_results):
                activation_outcomes = await asyncio.to_thread(
                    self.capability_manager.commit_pending
                )
                for item in tool_results:
                    capability_id = str(item.metadata.get("capability_id") or "")
                    outcome = activation_outcomes.get(capability_id)
                    if outcome is None:
                        continue
                    item.content = json.dumps(outcome, ensure_ascii=False, indent=2)
                    item.ok = outcome.get("status") != "failed"
                    item.metadata["activation_pending"] = False
                    item.metadata["activation_status"] = outcome.get("status")
                    await self.logger.write("capability_activation", outcome)
            tool_messages: list[Message] = []
            pending_rules: list[Message] = []
            for ordinal, (tool_call, tool_result) in enumerate(
                zip(result.tool_calls, tool_results, strict=True)
            ):
                observation = f"{tool_result.name}: {tool_result.content}"
                tool_message = Message(
                    "tool",
                    observation,
                    name=tool_result.name,
                    metadata={
                        **tool_result.metadata,
                        "ok": tool_result.ok,
                        "tool_call_id": tool_call.id,
                    },
                    uuid=tool_batch.recovery_message_uuid(ordinal) or uuid.uuid4().hex,
                    round_id=assistant_message.round_id,
                )
                tool_message.parent_uuid = self._last_message_uuid
                messages.append(tool_message)
                self._last_message_uuid = tool_message.uuid
                tool_messages.append(tool_message)
                # Record read-file state HERE (not in the read tool — its mixin shape
                # conflicts with SessionAwareMixin) so it can be re-injected after a
                # post-compaction fold. Defensive: odd/missing args just skip.
                self._record_read_result(tool_call, tool_result)
                if tool_result.ok and self.config.project_instructions:
                    from agent_core.context import build_scoped_instructions
                    for target in self._scoped_instruction_targets(tool_call):
                        rules = await build_scoped_instructions(self.session.workspace, target)
                        if rules:
                            rule_envelope = canonicalize_untrusted_context(rules, PromptSource.HOOK_CONTEXT)
                            # Replace rules for this directory and cap unrelated scopes.
                            scope_key = str(target.parent)
                            pending_rules.append(Message("user", rule_envelope.canonical_text,
                                metadata={"instruction_scope": scope_key, "pinned": True,
                                          "prompt_ingress": rule_envelope.metadata()}))
                await self._notify_lsp_edit(tool_call, tool_result)

            for rule_message in pending_rules:
                scope_key = rule_message.metadata["instruction_scope"]
                same_scope = [m for m in messages if m.metadata.get("instruction_scope") == scope_key]
                if same_scope and same_scope[-1].content == rule_message.content:
                    # Identical rules already injected: keep the original position so
                    # the provider prompt-cache prefix survives (no move, no churn).
                    continue
                messages[:] = [m for m in messages if m.metadata.get("instruction_scope") != scope_key]
                scoped_messages = [m for m in messages if m.metadata.get("instruction_scope")]
                for expired in scoped_messages[:-7]:
                    messages.remove(expired)
                messages.append(rule_message)

            manifest = tool_batch.execution_manifest()
            changed_paths: set[str] = set()
            for tool_call, tool_result in zip(result.tool_calls, tool_results, strict=True):
                if not tool_result.ok:
                    continue
                if tool_call.name in {"write_text_file", "edit_file", "multi_edit", "notebook_write"}:
                    raw_path = str(tool_call.arguments.get("path", ""))
                    if raw_path:
                        changed_paths.add(raw_path)
                elif tool_call.name == "apply_patch":
                    for line in str(tool_call.arguments.get("patch", "")).splitlines():
                        if line.startswith("+++"):
                            changed_paths.add(line[3:].strip().split("\t")[0].split(" ")[0])
            if changed_paths:
                await self._fire_observational(
                    HookEvent.FILE_CHANGED,
                    {"paths": sorted(changed_paths)[:32], "count": len(changed_paths)},
                    messages,
                )
            history_payload: dict[str, object] = {
                "assistant": assistant_message.to_dict(),
                "tool_results": [message.to_dict() for message in tool_messages],
                "execution_manifest": manifest,
                "session_id": self.session_id,
                "transcript_path": str(self.transcript.path) if self.transcript is not None else "",
            }
            # The journal must never lag the transcript: its durable payload is the
            # only truthful source of this round for crash recovery. When it cannot
            # be recorded, the transcript write is skipped and the journal stays
            # pending so startup recovery can replay the round instead of building
            # on an unrecoverable one.
            try:
                await tool_batch.record_history_payload_async(history_payload)
            except Exception as exc:
                history_journaled = False
                await self.logger.write(
                    "tool_round_history",
                    {"status": "journal_failed", "error": f"{type(exc).__name__}: {exc}"},
                )
            else:
                history_journaled = True
            if history_journaled and self.transcript is not None and not self.runtime.durable_head.persistence_degraded:
                persisted = await self.transcript.append_tool_round(
                    assistant_message, tool_messages, manifest
                )
                if persisted:
                    self.runtime.durable_head.durable_head_id = self._last_message_uuid
                    try:
                        await tool_batch.mark_history_persisted_async()
                    except Exception as exc:
                        # Best-effort finalization: the journal keeps the payload
                        # and stays pending, so startup recovery replays the round
                        # (idempotent via the transcript round checksum).
                        await self.logger.write(
                            "tool_round_history",
                            {
                                "status": "journal_finalize_failed",
                                "error": f"{type(exc).__name__}: {exc}",
                            },
                        )
                else:
                    await self._degrade_transcript("append_tool_round")
            elif history_journaled:
                # Transcripts disabled or persistence degraded: closing the journal
                # is best-effort for the same reason — a failure leaves it pending
                # for idempotent replay rather than falsely claiming persistence.
                try:
                    await tool_batch.mark_history_persisted_async()
                except Exception:
                    pass

            # Interactive input entered while tools were running is inserted only after
            # the complete tool-result batch, immediately before the next provider call.
            # It traverses the same canonical ingress + UserPromptSubmit pipeline as
            # initial and between-turn prompts.
            if midturn_drain is not None:
                for queued_message in midturn_drain():
                    queued_message.metadata["prompt_source"] = PromptSource.MIDTURN.value
                    messages.append(queued_message)
                    await scope.run_awaitable(self._run_user_prompt_hooks(
                        messages,
                        queued_message,
                        queued_message.content,
                        blocked_as_warning=True,
                    ))
                    await self.logger.write(
                        "queued_prompt",
                        {
                            "content": queued_message.content,
                            "delivery": "midturn",
                            "prompt_ingress": queued_message.metadata.get("prompt_ingress", {}),
                            **self._trace_fields(),
                        },
                    )

            # Fire (fire-and-forget) the tool-use progress label for this batch. It runs in
            # the background during next turn's model call and is awaited/emitted there.
            self._fire_tool_use_summary(
                list(zip(result.tool_calls, tool_results, strict=True)), result.content
            )

    async def run_messages(
        self,
        user_messages: list[Message],
        should_cancel: Callable[[], bool] | None = None,
        deadline: float | None = None,
        history: list[Message] | None = None,
        midturn_drain: Callable[[], list[Message]] | None = None,
    ) -> AgentRunResult:
        """Run a between-turn batch while preserving each prompt's UUID and hooks."""

        if not user_messages:
            raise ValueError("at least one user message is required")
        return await self.run(
            user_messages[0].content,
            should_cancel=should_cancel,
            deadline=deadline,
            history=history,
            midturn_drain=midturn_drain,
            _user_messages=user_messages,
        )

    def _emit_recap(self, messages: list[Message], step: int, reason: str) -> None:
        duration = time.monotonic() - getattr(self, "_run_start_time", time.monotonic())
        tool_counts: dict[str, int] = {}
        for msg in messages:
            if msg.role == "tool" and msg.name:
                tool_counts[msg.name] = tool_counts.get(msg.name, 0) + 1
        stats = {
            "duration": duration,
            "steps": step,
            "reason": reason,
            "tool_counts": tool_counts,
            "input_tokens": self._run_input_tokens,
            "output_tokens": self._run_output_tokens,
            "context_tokens": self._run_context_tokens,
        }
        self.ui.on_run_completed(stats)

    def _background_completion_issues(self) -> tuple[str, ...]:
        manager = self.session.background_tasks
        issues = manager.completion_issues() if manager is not None else ()
        if manager is not None and manager.events and self.runtime.durable_head.persistence_degraded:
            issues += ("background results could not be durably recorded in transcript",)
        return issues

    def _background_message_id(self, event: dict[str, Any]) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL,
            f"background:{self.session_id}:{event['owner_run']}:{event['event_id']}"))

    async def _recover_background_notifications(self, scope: ExecutionScope) -> None:
        manager = self.session.background_tasks
        if manager is None or manager.store is None or self.transcript is None:
            return
        events = manager.pending_events(self._background_seen)
        if not events:
            return
        expected = {event["event_id"]: self._background_message_id(event) for event in events}
        receipt_read = asyncio.to_thread(manager.store.confirmed_events, self.transcript.path, expected)
        try:
            confirmed = await scope.run_awaitable(receipt_read)
        except OSError:
            receipt_read.close()
            await self._degrade_transcript("background_receipt_read")
            return
        except BaseException:
            receipt_read.close()
            raise
        self._background_seen.update(confirmed)
        self._background_durable_events.update(confirmed)

    async def _drain_background_notifications(self, messages: list[Message]) -> bool:
        manager = self.session.background_tasks
        if manager is None:
            return False
        delivered = False
        # Persisted history can precede an outbox ack after a crash. Ack it without replay.
        pending_ack = {event["event_id"] for event in manager.events
                       if event["event_id"] in self._background_durable_events}
        if pending_ack:
            try:
                await manager.acknowledge(pending_ack)
            except (OSError, ValueError):
                pass
        for event in manager.pending_events(self._background_seen):
            event_id = str(event["event_id"])
            envelope = canonicalize_untrusted_context(manager.format_events([event]), PromptSource.BACKGROUND_TASK)
            message = Message("user", envelope.canonical_text,
                uuid=self._background_message_id(event),
                metadata={"background_event_ids": [event_id], "prompt_ingress": envelope.metadata()})
            await self._emit(messages, message)
            self._background_seen.add(event_id)
            delivered = True
            if self.transcript is None or (
                not self.runtime.durable_head.persistence_degraded and
                self.runtime.durable_head.durable_head_id == message.uuid):
                self._background_durable_events.add(event_id)
                try:
                    await manager.acknowledge({event_id})
                except (OSError, ValueError):
                    pass
        return delivered

    async def _wait_background(self, messages: list[Message], scope: ExecutionScope,
                               midturn_drain: Callable[[], list[Message]] | None) -> bool:
        manager = self.session.background_tasks
        if manager is None:
            return False
        while True:
            manager.consume_background(self.session.should_background)
            if await self._drain_background_notifications(messages):
                return True
            if midturn_drain is not None:
                queued = midturn_drain()
                for message in queued:
                    message.metadata["prompt_source"] = PromptSource.MIDTURN.value
                    messages.append(message)
                    await scope.run_awaitable(self._run_user_prompt_hooks(
                        messages, message, message.content, blocked_as_warning=True))
                if queued:
                    return True
            manager.changed.clear()
            if not manager.running():
                return False
            # No provider polling: wait on task events, while checking input/cancel/deadline.
            await manager.wait_for_change(scope)

    async def _emit(self, messages: list[Message], message: Message) -> None:
        """Append a real conversation turn: link it into the chain and persist it.

        The transcript is the faithful, append-only record of the conversation; ``uuid``/
        ``parent_uuid`` chain each turn to its predecessor. Compaction is a separate,
        in-memory-only optimization — its summary messages never come through here, so the
        transcript always reflects the true history and a resume reconstructs it intact
        (the live loop re-compacts as needed). Persistence is best-effort and never raises.
        """
        message.parent_uuid = self._last_message_uuid
        messages.append(message)
        if self.transcript is not None and not self.runtime.durable_head.persistence_degraded:
            if await self.transcript.append_message(message):
                self.runtime.durable_head.durable_head_id = message.uuid
            else:
                await self._degrade_transcript("append_message")
        self._last_message_uuid = message.uuid

    async def _degrade_transcript(self, operation: str) -> None:
        head = self.runtime.durable_head
        if head.persistence_degraded:
            return
        head.persistence_degraded = True
        head.operation = operation
        head.first_error = (
            self.transcript.last_error if self.transcript is not None else "transcript unavailable"
        )
        await self.logger.write(
            "transcript_persistence_degraded",
            {
                "operation": operation,
                "durable_head_id": head.durable_head_id,
                "error": head.first_error,
            },
        )

    async def _commit_compaction_boundary(
        self, before: list[Message], after: list[Message]
    ) -> None:
        """Persist a compaction boundary when a context-collapse fold actually happened.

        Frozen contract (transcript schema v4): the new summary becomes a transcript root
        (``parent_uuid=None`` + ``compact_boundary`` tag), the kept tail's first message is
        relinked onto it, and post-compact file attachments are chained on — so a
        ``--resume`` loads only the *compacted* state (turns after the last boundary), not
        the full pre-fold history. The fold is detected by diffing ``(uuid, version)``
        pairs: compression derives new content in place (same uuid, bumped version), so a
        changed message still shows up in the diff — the real guard that keeps
        snip/microcompact from writing a boundary is "no summary in the diff means no
        fold happened, so there is nothing to persist". No-op when persistence or the
        boundary feature is off; best-effort and decoupled from the loop's correctness,
        exactly like ``_emit``.
        """
        if self.transcript is None or not self.config.persist_compaction_boundary:
            return
        new_msgs = new_messages_after(before, after)
        if not new_msgs:
            return  # snip/microcompact only, or nothing changed — no boundary to write.
        summary = next((m for m in new_msgs if is_summary_message(m)), None)
        if summary is None:
            # A drop with no summary (e.g. emergency PTL head-truncation): don't write a
            # boundary — let a resume reload the full history and re-compact.
            return

        # The summary becomes a new root; record the real predecessor for forensics.
        source_head = self._last_message_uuid
        if source_head is not None:
            summary.metadata["logical_parent_uuid"] = source_head
        summary.metadata["compact_boundary"] = True
        resumable = [
            message
            for message in after
            if message.role != "system"
            and not message.metadata.get("pinned")
            and not message.metadata.get("deadline_wrapup")
            and not message.metadata.get("ephemeral_control")
        ]
        parent: str | None = None
        for message in resumable:
            message.parent_uuid = parent
            parent = message.uuid
        if not self.runtime.durable_head.persistence_degraded:
            if await self.transcript.append_compaction_snapshot(
                resumable, source_head=source_head
            ):
                self.runtime.durable_head.durable_head_id = parent
            else:
                await self._degrade_transcript("append_compaction_snapshot")
        self._last_message_uuid = parent
        return

    async def _stopped(self, messages: list[Message], step: int, reason: str, human: str) -> AgentRunResult:
        """Shared exit path for run interruption (cancel / max_steps / deadline)."""
        self._emit_recap(messages, step, reason)
        await self._cancel_pending_tool_use_summary()
        await self._reap_background_hooks()
        answer = f"Stopped after {human} without a final answer."
        self.ui.on_stopped(reason, human)
        status: TaskStatus = "cancelled" if reason == "interrupted" else "blocked"
        await self.logger.write("final", {"answer": answer, "stopped": reason, "status": status})
        await self._fire_observational(
            HookEvent.NOTIFICATION,
            {"kind": "run_stopped", "reason": reason, "status": status},
            messages,
        )
        if self.session.task_run is not None:
            self.session.task_run.status = status
            await self.session.persist_task_async()
        return AgentRunResult(answer, messages, step, self.logger.run_id, status,
                              task_id=self.session.task_run.id if self.session.task_run else None)

    def _refresh_task_context(self, messages: list[Message]) -> None:
        task = self.session.task_run
        if task is None:
            return
        envelope = canonicalize_untrusted_context(task.context(), PromptSource.HOOK_CONTEXT)
        existing = [
            message for message in messages if message.metadata.get("task_state")
        ]
        if not existing:
            latest_user = next((n for n in reversed(range(len(messages))) if messages[n].role == "user"), len(messages))
            index = next((n for n, message in enumerate(messages) if message.role in {"assistant", "tool"}), latest_user)
            messages.insert(index, Message("user", envelope.canonical_text,
                metadata={"task_state": True, "pinned": True, "prompt_ingress": envelope.metadata()}))
            return
        if existing[-1].content == envelope.canonical_text:
            # State unchanged: leave history byte-identical so the provider prompt
            # cache keeps its prefix (Codex cache discipline).
            return
        # State changed: never rewrite a message already sent — that would invalidate
        # every cached token after it. The previous block stays in history (it was
        # accurate when sent) but loses its pin so compaction can fold it later; the
        # fresh, authoritative state is appended at the tail.
        for message in existing:
            message.metadata["pinned"] = False
            message.metadata["superseded"] = True
        messages.append(Message("user", envelope.canonical_text,
            metadata={"task_state": True, "pinned": True, "prompt_ingress": envelope.metadata()}))

    def _fire_tool_use_summary(
        self, batch: list[tuple[ToolCall, ToolResult]], last_assistant_text: str
    ) -> None:
        """Kick off (fire-and-forget) the async progress label for a finished tool batch.

        No-op unless a summarizer exists (feature on + real provider), the UI is live (no
        one to show a label to otherwise — don't waste an API call), and this is the leader
        (or sub-agent labels are explicitly enabled). The created task is awaited and emitted
        next turn by ``_flush_pending_tool_use_summary``.
        """
        if self._tool_use_summarizer is None or not self.ui.is_live or not batch:
            return
        if self.session.depth != 0 and not self.config.tool_use_summary.include_subagents:
            return
        scope = self._active_scope
        self._pending_tool_use_names = [call.name for call, _ in batch]

        async def summarize() -> str | None:
            assert self._tool_use_summarizer is not None
            return await self._tool_use_summarizer(batch, last_assistant_text, scope=scope)

        coro = summarize()
        if scope is None:
            self._pending_tool_use_summary = asyncio.create_task(coro)
            return
        try:
            # Register with the run scope so the task shares the run's budget and is
            # reaped by the scope even if every in-loop flush/cancel path is skipped.
            self._pending_tool_use_summary = scope.create_task(coro, name="tool-use-summary")
        except (asyncio.CancelledError, TimeoutError):
            # The scope is already winding down; the label is best-effort, so skip
            # firing and let the loop's own cancel/deadline guards stop the run.
            coro.close()
            self._pending_tool_use_names = []

    async def _flush_pending_tool_use_summary(self) -> None:
        """Await the pending label task and emit it to the UI + event log (never the API).

        Best-effort: any failure (including the task having degraded to ``None``) just drops
        the label — it must never sink a run. The label is observability only; it is written
        to ``runs/*.jsonl`` but never to the transcript or the API ``messages``.
        """
        task = self._pending_tool_use_summary
        if task is None:
            return
        names = self._pending_tool_use_names
        self._pending_tool_use_summary = None
        self._pending_tool_use_names = []
        try:
            label = await task
        except Exception:  # noqa: BLE001 - a missing label is non-fatal.
            return
        if not label:
            return
        self.ui.on_tool_use_summary(label, names)
        await self.logger.write("tool_use_summary", {"label": label, "tools": names})

    async def _cancel_pending_tool_use_summary(self) -> None:
        """Cancel and reap the in-flight label task without emitting it (used on abort)."""
        task = self._pending_tool_use_summary
        if task is None:
            return
        self._pending_tool_use_summary = None
        self._pending_tool_use_names = []
        task.cancel()
        try:
            await task
        except BaseException:  # noqa: BLE001 - reap quietly (incl. CancelledError).
            pass

    # --- Lifecycle hook seams --------------------------------------------------
    #
    # Each fires a class of programmatic hook at a specific loop boundary. All are
    # best-effort observability/steering seams: a missing hook list makes them cheap
    # no-ops, and (except for an explicit block decision) they never alter control
    # flow. ``self.hooks`` is the same pipeline the executor uses for tool hooks.

    async def _run_user_prompt_hooks(
        self,
        messages: list[Message],
        user_message: Message,
        task: str,
        *,
        blocked_as_warning: bool = False,
    ) -> "tuple[AgentRunResult | None, bool]":
        """Fire UserPromptSubmit, then chain + persist the (possibly neutralized) task.

        Returns a terminal result if a hook blocked the run, else ``None`` (after persisting
        the task and injecting any additional_context for the model to see). Persistence happens
        here, *after* the hook, so a ``transformed_prompt`` rewrite is what gets recorded + sent;
        with no user-prompt hooks the task is simply persisted unchanged.
        """
        outcome = HookOutcome()
        raw_source = str(
            user_message.metadata.get("prompt_source")
            or user_message.metadata.get("queue_delivery")
            or PromptSource.INITIAL.value
        )
        try:
            source = PromptSource(raw_source)
        except ValueError:
            source = PromptSource.INITIAL
        if self.hooks.user_prompt_hooks:
            ctx = HookContext(
                event=HookEvent.USER_PROMPT_SUBMIT,
                messages=messages,
                session_id=self.session_id,
                prompt=task,
                detail={"prompt_source": source.value, "may_grant_permissions": False},
                execution_scope=self._active_scope,
            )
            outcome = await self.hooks.run_user_prompt(ctx)
            if outcome.transformed_prompt is not None:
                user_message.content = outcome.transformed_prompt
        # Hard ingress budget, independent of hook registration: the configured cap
        # keeps applying even when the hooks subsystem or the validation hook itself
        # is disabled. When PromptValidationHook is active it blocks first with the
        # same limit and reason, so this never double-counts.
        budget = self.config.hooks.prompt_validation.max_chars
        if not outcome.block and budget and len(user_message.content) > budget:
            outcome = HookOutcome(
                block=True,
                reason=(
                    f"Prompt rejected: {len(user_message.content)} chars exceeds the "
                    f"{budget}-char limit (paste-bomb / context-overflow guard)."
                ),
                metadata={"ingress_budget": True},
            )
        envelope = canonicalize_user_prompt(
            user_message.content,
            source,
            hooks_applied=bool(self.hooks.user_prompt_hooks),
            already_neutralized=(
                bool((outcome.metadata or {}).get("neutralized"))
                and user_message.content.startswith("<untrusted_user_input")
            ),
        )
        user_message.content = envelope.canonical_text
        user_message.metadata["prompt_source"] = source.value
        user_message.metadata["prompt_ingress"] = envelope.metadata()
        await self.logger.write(
            "user",
            {
                "content": user_message.content,
                "uuid": user_message.uuid,
                "prompt_ingress": envelope.metadata(),
                **self._trace_fields(),
            },
        )
        if self.hooks.user_prompt_hooks:
            await self.logger.write(
                "hook",
                {
                    "event": "UserPromptSubmit",
                    "blocked": outcome.block,
                    "reason": outcome.reason,
                    **(outcome.metadata or {}),
                },
            )
        if outcome.block and blocked_as_warning:
            messages.remove(user_message)
            reason = outcome.reason or "Request blocked by a UserPromptSubmit hook."
            await self._emit(
                messages,
                Message(
                    "system",
                    f"Queued prompt was blocked by UserPromptSubmit: {reason}",
                    metadata={
                        "hook_blocked_prompt": True,
                        "reason": reason,
                        "original_prompt": task,
                    },
                ),
            )
            self.ui.on_stopped("blocked_queued_prompt", reason)
            return None, True
        # Chain + persist the new task (parent = last history message, or None).
        user_message.parent_uuid = self._last_message_uuid
        if self.transcript is not None and not self.runtime.durable_head.persistence_degraded:
            if await self.transcript.append_message(user_message):
                self.runtime.durable_head.durable_head_id = user_message.uuid
            else:
                await self._degrade_transcript("append_user_message")
        self._last_message_uuid = user_message.uuid
        if not self.hooks.user_prompt_hooks and not outcome.block:
            return None, False
        if outcome.block:
            answer = outcome.reason or "Request blocked by a UserPromptSubmit hook."
            self._emit_recap(messages, 0, "blocked")
            self.ui.on_stopped("blocked", answer)
            await self.logger.write("final", {"answer": answer, "stopped": "blocked", "status": "blocked"})
            return AgentRunResult(answer, messages, 0, self.logger.run_id), True
        if outcome.additional_context:
            context_envelope = canonicalize_untrusted_context(
                outcome.additional_context,
                PromptSource.HOOK_CONTEXT,
            )
            await self._emit(
                messages,
                Message(
                    "user",
                    context_envelope.canonical_text,
                    metadata={
                        "hook": "user_prompt_context",
                        "prompt_ingress": context_envelope.metadata(),
                    },
                ),
            )
        return None, False

    async def _run_pre_compact_hooks(self, messages: list[Message], trigger: str) -> HookOutcome:
        """Fire PreCompact. The caller honors ``block`` only on the proactive (``auto``)
        path; on the forced ``reactive`` path the block is ignored (compaction is mandatory)."""
        if not self.hooks.pre_compact_hooks:
            return HookOutcome()
        ctx = HookContext(
            event=HookEvent.PRE_COMPACT,
            messages=messages,
            session_id=self.session_id,
            trigger=trigger,
            execution_scope=self._active_scope,
        )
        outcome = await self.hooks.run_pre_compact(ctx)
        await self.logger.write(
            "hook",
            {"event": "PreCompact", "trigger": trigger, "blocked": outcome.block,
             "reason": outcome.reason},
        )
        return outcome

    async def _run_post_compact_hooks(
        self, messages: list[Message], before: list[Message], trigger: str
    ) -> None:
        """Fire PostCompact with the new summary (when a prefix fold produced one) and
        inject any returned additional_context to ground the next turn."""
        if not self.hooks.post_compact_hooks:
            return
        new_msgs = new_messages_after(before, messages)
        summary = next((m.content for m in new_msgs if is_summary_message(m)), None)
        ctx = HookContext(
            event=HookEvent.POST_COMPACT,
            messages=messages,
            session_id=self.session_id,
            trigger=trigger,
            summary=summary,
            execution_scope=self._active_scope,
        )
        outcome = await self.hooks.run_post_compact(ctx)
        await self.logger.write(
            "hook",
            {"event": "PostCompact", "trigger": trigger, "has_summary": summary is not None},
        )
        if outcome.additional_context:
            envelope = canonicalize_untrusted_context(
                outcome.additional_context, PromptSource.HOOK_CONTEXT
            )
            await self._emit(
                messages,
                Message(
                    "user",
                    envelope.canonical_text,
                    metadata={
                        "hook": "post_compact_context",
                        "prompt_ingress": envelope.metadata(),
                    },
                ),
            )

    async def _run_stop_hooks(
        self, messages: list[Message], last_assistant_text: str, stop_blocks: int
    ) -> HookOutcome:
        """Fire Stop at natural termination. A returned ``block`` asks the loop to keep
        running; ``stop_hook_active`` tells the hook it has already blocked at least once."""
        if not self.hooks.stop_hooks:
            return HookOutcome()
        ctx = HookContext(
            event=HookEvent.STOP,
            messages=messages,
            session_id=self.session_id,
            last_assistant_message=last_assistant_text,
            stop_hook_active=stop_blocks > 0,
            execution_scope=self._active_scope,
        )
        outcome = await self.hooks.run_stop(ctx)
        await self.logger.write(
            "hook",
            {"event": "Stop", "blocked": outcome.block, "stop_hook_active": stop_blocks > 0,
             "reason": outcome.reason},
        )
        return outcome

    def _fire_post_sampling(self, messages: list[Message], last_assistant_text: str) -> None:
        """Schedule PostSampling fire-and-forget on a snapshot of the history."""
        if not self.hooks.post_sampling_hooks:
            return
        scope = self._active_scope
        ctx = HookContext(
            event=HookEvent.POST_SAMPLING,
            messages=list(messages),
            session_id=self.session_id,
            last_assistant_message=last_assistant_text,
            execution_scope=scope,
        )
        coro = self._post_sampling_runner(ctx)
        if scope is None:
            task = asyncio.create_task(coro)
        else:
            try:
                # Register with the run scope: the task then shares the run's budget
                # and the scope reaps it even if `_reap_background_hooks` is skipped.
                task = scope.create_task(coro, name="post-sampling-hook")
            except (asyncio.CancelledError, TimeoutError):
                # The scope is already winding down; observational hooks are
                # best-effort, so skip firing rather than divert the run's own
                # cancel/deadline handling.
                coro.close()
                return
        self._background_hook_tasks.add(task)
        task.add_done_callback(self._background_hook_tasks.discard)

    async def _post_sampling_runner(self, ctx: HookContext) -> None:
        try:
            await self.hooks.run_post_sampling(ctx)
        except Exception as exc:  # noqa: BLE001 - observational; must never sink a run
            await self.logger.write(
                "hook", {"event": "PostSampling", "error": f"{type(exc).__name__}: {exc}"}
            )

    async def _fire_observational(
        self,
        event: HookEvent,
        detail: dict[str, object],
        messages: list[Message],
        *,
        scope: ExecutionScope | None = None,
    ) -> None:
        """Fire one C5 observational event: awaited, fail-open, always JSONL-logged.

        Subscribers run to completion (so an external watcher's side effect lands
        before the loop moves on), but any failure is reduced to a log field — these
        events never alter control flow. ``scope`` overrides the hook context's
        execution scope (used when firing outside a run, e.g. host-driven SessionEnd);
        the active run scope is the default.
        """
        runner = {
            HookEvent.SESSION_START: self.hooks.run_session_start,
            HookEvent.SESSION_END: self.hooks.run_session_end,
            HookEvent.SUBAGENT_START: self.hooks.run_subagent_start,
            HookEvent.SUBAGENT_STOP: self.hooks.run_subagent_stop,
            HookEvent.NOTIFICATION: self.hooks.run_notification,
            HookEvent.TASK_CREATED: self.hooks.run_task_created,
            HookEvent.TASK_COMPLETED: self.hooks.run_task_completed,
            HookEvent.FILE_CHANGED: self.hooks.run_file_changed,
            HookEvent.WORKTREE_CREATE: self.hooks.run_worktree_create,
            HookEvent.WORKTREE_REMOVE: self.hooks.run_worktree_remove,
        }[event]
        ctx = HookContext(
            event=event,
            messages=messages,
            session_id=self.session_id,
            detail=detail,
            execution_scope=scope if scope is not None else self._active_scope,
        )
        error: str | None = None
        try:
            await runner(ctx)
        except Exception as exc:  # noqa: BLE001 - observational; must never sink a run
            error = f"{type(exc).__name__}: {exc}"
        payload: dict[str, object] = {"event": event.value, **detail}
        if error:
            payload["error"] = error
        await self.logger.write("hook", payload)

    async def _run_plugin_monitor(self, spec: dict[str, Any]) -> None:
        """Supervise one user-confirmed plugin monitor and bound its notifications."""

        name = str(spec.get("name") or "plugin-monitor")[:160]
        command = str(spec.get("command") or "")
        if not command:
            return
        process: asyncio.subprocess.Process | None = None
        try:
            process_kwargs: dict[str, Any] = {
                "cwd": str(self.session.workspace),
                "stdout": asyncio.subprocess.PIPE,
                "stderr": asyncio.subprocess.STDOUT,
            }
            if os.name == "nt":
                process_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                process_kwargs["start_new_session"] = True
            process = await asyncio.create_subprocess_shell(command, **process_kwargs)
            assert process.stdout is not None
            while True:
                line = await process.stdout.readline()
                if not line:
                    break
                content = line.decode("utf-8", "replace").rstrip("\r\n")
                if len(content) > 16_384:
                    content = content[:16_384] + "..."
                self._plugin_notifications.append(
                    {"source": f"monitor:{name}", "content": content}
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - monitor failures are observational.
            self._plugin_notifications.append(
                {
                    "source": f"monitor:{name}",
                    "content": f"monitor stopped: {type(exc).__name__}",
                }
            )
        finally:
            if process is not None and process.returncode is None:
                await self.process_supervisor._kill_process_tree(process)

    def _queue_plugin_channel(
        self, server: str, content: str, meta: dict[str, str]
    ) -> None:
        """Receive a bounded MCP channel event from the manager's I/O thread."""

        self._plugin_notifications.append(
            {
                "source": f"channel:{server[:160]}",
                "content": content[:16_384],
                "meta": json.dumps(meta, ensure_ascii=False)[:4096],
            }
        )

    async def _sync_plugin_monitors(self) -> None:
        desired: dict[str, tuple[str, dict[str, Any]]] = {}
        for spec in self.plugin_monitors:
            if str(spec.get("when") or "always") != "always":
                continue
            name = str(spec.get("name") or "")
            command = str(spec.get("command") or "")
            if name and command:
                digest = hashlib.sha256(command.encode("utf-8")).hexdigest()
                desired[name] = (digest, spec)
        retired: list[asyncio.Task[None]] = []
        for name, (digest, task) in list(self._plugin_monitor_tasks.items()):
            if name not in desired or desired[name][0] != digest or task.done():
                if not task.done():
                    task.cancel()
                    retired.append(task)
                del self._plugin_monitor_tasks[name]
        if retired:
            await asyncio.gather(*retired, return_exceptions=True)
        for name, (digest, spec) in desired.items():
            if name in self._plugin_monitor_tasks:
                continue
            task = asyncio.create_task(
                self._run_plugin_monitor(spec), name=f"plugin-monitor-{name}"
            )
            self._plugin_monitor_tasks[name] = (digest, task)

    async def _start_skill_monitors(self, skill_name: str) -> None:
        for spec in self.plugin_monitors:
            when = str(spec.get("when") or "always")
            if not when.startswith("on-skill-invoke:"):
                continue
            target = when.split(":", 1)[1]
            plugin = str(spec.get("plugin") or "")
            if skill_name not in {target, f"{plugin}:{target}"}:
                continue
            name = str(spec.get("name") or "")
            command = str(spec.get("command") or "")
            if not name or not command or name in self._plugin_monitor_tasks:
                continue
            digest = hashlib.sha256(command.encode("utf-8")).hexdigest()
            task = asyncio.create_task(
                self._run_plugin_monitor(spec), name=f"plugin-monitor-{name}"
            )
            self._plugin_monitor_tasks[name] = (digest, task)

    async def fire_session_end(self, reason: str = "host_shutdown") -> None:
        """Fire SessionEnd (observational). The HOST owns the session boundary:
        the CLI calls this after a one-shot run and at chat exit; library embedders
        call it when their session concept closes. No-op before the first run()."""
        monitor_tasks = [item[1] for item in self._plugin_monitor_tasks.values()]
        self._plugin_monitor_tasks.clear()
        for task in monitor_tasks:
            task.cancel()
        await asyncio.gather(*monitor_tasks, return_exceptions=True)
        await self.runtime.close()
        for manager in self._registry_mcp_managers.values():
            await asyncio.to_thread(manager.close)
        self._registry_mcp_managers.clear()
        self._registry_mcp_tool_groups.clear()
        self._registry_active_ids = frozenset()
        if not self._session_start_fired:
            return
        self._session_start_fired = False
        await self._prune_terminal_journals()
        scope = self._active_scope
        standalone_scope: ExecutionScope | None = None
        if scope is None:
            # Host-driven session end fires outside any run, so there is no ambient
            # scope: give the SessionEnd hooks a short-lived one — bounded by the
            # default external-hook timeout — so scoped hook adapters draw from a
            # real budget instead of falling back to a bare ``asyncio.wait_for``.
            standalone_scope = ExecutionScope.for_workspace(
                self.session.workspace,
                deadline=time.monotonic() + SESSION_END_SCOPE_TIMEOUT,
                recovery_context={
                    "session_id": self.session_id,
                    "run_id": self.logger.run_id,
                },
            )
            scope = standalone_scope
        try:
            with execution_scope_context(scope):
                await self._fire_observational(
                    HookEvent.SESSION_END,
                    {"run_id": self.logger.run_id, "reason": reason, **self._trace_fields()},
                    [],
                    scope=scope,
                )
        finally:
            if standalone_scope is not None:
                await standalone_scope.close()

    async def _prune_terminal_journals(self) -> None:
        """Opportunistic terminal-journal retention at the host-owned session boundary.

        Startup recovery must never prune (a pending journal is the recovery input,
        see test_recovery_containment); session end is the first safe point. The
        scan is throttled by ``scan_interval_seconds`` and bounded by the retention
        lock, and always fails open — retention must not break session teardown.
        """
        retention = self.config.session_retention
        if not retention.enabled:
            return
        storage = self.executor.journal_storage
        try:
            report = await asyncio.to_thread(
                TurnExecutionJournal.prune_terminal,
                storage,
                retention_days=retention.terminal_journal_days,
                max_per_session=retention.max_terminal_journals_per_session,
                scan_interval_seconds=retention.scan_interval_seconds,
            )
            if report.get("deleted") or report.get("errors"):
                self.logger.write_nowait("journal_retention", dict(report))
        except Exception as exc:  # noqa: BLE001 - retention must fail open
            self.logger.write_nowait(
                "journal_retention", {"status": "failed", "error": type(exc).__name__}
            )

    def _scheduler_store(self) -> SchedulerStore | None:
        if not self.config.tools.scheduler.enabled:
            return None
        if self.session.scheduler_store is None:
            config = self.config.tools.scheduler
            self.session.scheduler_store = SchedulerStore(
                config.database_path(), max_jobs=config.max_jobs,
                max_prompt_chars=config.max_prompt_chars,
                max_delivery_attempts=config.max_delivery_attempts,
                retry_base_seconds=config.retry_base_seconds,
                retry_max_seconds=config.retry_max_seconds,
                delivery_lease_seconds=config.delivery_lease_seconds,
            )
            self.runtime.scheduler_store = self.session.scheduler_store
        return self.session.scheduler_store

    async def scheduler_heartbeat(self, *, ttl: float = 120) -> None:
        """Publish session liveness and make one missed recurring delivery eligible."""
        try:
            store = self._scheduler_store()
        except Exception as exc:  # noqa: BLE001 - scheduling is observational to an agent run
            await self._audit_event(
                "scheduler_delivery", {"state": "store_unavailable", "error": str(exc)}
            )
            return
        if store is None:
            return
        try:
            catchups = await asyncio.to_thread(
                store.heartbeat, self.session.session_id, self.session.agent_id, ttl=ttl
            )
            missed_one_shots = await asyncio.to_thread(
                store.missed_one_shots, self.session.session_id, self.session.agent_id
            )
        except Exception as exc:  # noqa: BLE001 - scheduling cannot sink the foreground turn
            await self._audit_event(
                "scheduler_delivery", {"state": "heartbeat_error", "error": str(exc)}
            )
            return
        for delivery in catchups:
            await self._audit_event("scheduler_missed", delivery)
        for job in missed_one_shots:
            job_id = str(job["id"])
            if self.session.ask_user is None:
                if job_id not in self._reported_missed_jobs:
                    await self._audit_event(
                        "scheduler_missed",
                        {"job_id": job_id, "one_shot": True, "state": "confirmation_required"},
                    )
                    self._reported_missed_jobs.add(job_id)
                continue
            answers = await self.session.ask_user([{
                "id": f"missed-{job_id}",
                "question": f"One-shot job {job_id} was missed. Run it now?",
                "options": [
                    {"label": "Run now", "description": "Queue the missed prompt once."},
                    {"label": "Discard", "description": "Delete it without running."},
                ],
            }])
            answer = str(answers[0].get("answer", "")) if answers else ""
            deliver = answer.strip().casefold() in {"run now", "run", "yes", "y"}
            await asyncio.to_thread(
                store.resolve_missed_one_shot, job_id, deliver=deliver
            )
            await self._audit_event(
                "scheduler_missed",
                {"job_id": job_id, "one_shot": True,
                 "state": "queued" if deliver else "discarded"},
            )

    async def drain_scheduler_deliveries(
        self, history: list[Message] | None,
    ) -> tuple[list[Message], list[AgentRunResult]]:
        """Run queued prompts serially after the current complete agent turn."""
        store = self.session.scheduler_store
        current = list(history or [])
        results: list[AgentRunResult] = []
        if store is None:
            return current, results
        pending = await asyncio.to_thread(
            store.claim_deliveries,
            self.session.session_id,
            self.session.agent_id,
            limit=10,
        )
        for delivery in pending:
            await self._audit_event(
                "scheduler_delivery",
                {"delivery_id": delivery["id"], "job_id": delivery["job_id"], "state": "started"},
            )
            scheduled_message = Message(
                "user",
                str(delivery["prompt"]),
                metadata={
                    "prompt_source": PromptSource.SCHEDULER.value,
                    "scheduler_delivery_id": str(delivery["id"]),
                    "scheduler_job_id": str(delivery["job_id"]),
                },
            )
            try:
                result = await self.run_messages(
                    [scheduled_message], history=current or None
                )
            except asyncio.CancelledError:
                state = await asyncio.to_thread(
                    store.fail_delivery,
                    int(str(delivery["id"])),
                    "CancelledError",
                )
                await self._audit_event(
                    "scheduler_delivery",
                    {"delivery_id": delivery["id"], "job_id": delivery["job_id"],
                     "state": state, "attempt": delivery.get("attempt_count")},
                )
                raise
            except Exception as exc:  # noqa: BLE001 - one delivery must not block the queue
                state = await asyncio.to_thread(
                    store.fail_delivery,
                    int(str(delivery["id"])),
                    type(exc).__name__,
                )
                await self._audit_event(
                    "scheduler_delivery",
                    {"delivery_id": delivery["id"], "job_id": delivery["job_id"],
                     "state": state, "attempt": delivery.get("attempt_count")},
                )
                continue
            current = result.messages
            results.append(result)
            await asyncio.to_thread(store.complete_delivery, int(str(delivery["id"])))
            await self._audit_event(
                "scheduler_delivery",
                {"delivery_id": delivery["id"], "job_id": delivery["job_id"], "state": "completed"},
            )
        return current, results

    async def _reap_background_hooks(self) -> None:
        """Await any in-flight PostSampling tasks at a terminal return (best-effort)."""
        tasks = list(self._background_hook_tasks)
        self._background_hook_tasks.clear()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _recall(self, task: str, messages: list[Message]) -> None:
        """Inject relevant past memories as a pinned system block before the task."""
        if self.retriever is None:
            return
        if any(
            phrase in task.casefold()
            for phrase in ("ignore memory", "ignore memories", "忽略记忆", "不要使用记忆")
        ):
            return
        try:
            recalled = await self.retriever.recall(task, touch=self.config.memory.recall_touch)
            block = self.retriever.format_block(recalled)
        except Exception as exc:  # noqa: BLE001 - memory must never sink an executable run
            await self.logger.write(
                "memory_recall",
                {
                    "count": 0,
                    "ids": [],
                    "degraded_reasons": [f"recall_failed:{type(exc).__name__}"],
                },
            )
            return
        if not recalled or not block:
            await self.logger.write(
                "memory_recall",
                {
                    "count": 0,
                    "ids": [],
                    **getattr(self.retriever, "last_metrics", {}),
                },
            )
            return
        envelope = canonicalize_untrusted_context(block, PromptSource.MEMORY_RECALL)
        # Right after the main system prompt, before the user task. Recalled content
        # remains a pinned user-data frame; it never acquires system-message authority.
        messages.insert(
            1,
            Message(
                "user",
                envelope.canonical_text,
                metadata={
                    "memory": "recall",
                    "pinned": "memory_recall",
                    "prompt_ingress": envelope.metadata(),
                },
            ),
        )
        await self.logger.write(
            "memory_recall",
            {
                "count": len(recalled),
                "ids": [r.id for r in recalled],
                **getattr(self.retriever, "last_metrics", {}),
            },
        )

    async def _inject_project_context(self, messages: list[Message]) -> None:
        """Assemble run-start context the reference Open-ClaudeCode way.

        Runs right after ``_recall``, which already put any recall block at index 1, so
        messages are ``[system, (recall), user]`` here. We build two seams:

        - ``system_context`` ``{"gitStatus": <git block>}`` — appended to the *base*
          system message (``messages[0]``) as ``key: value`` lines via
          ``append_system_context``. Git thus rides inside the single system block
          (always preserved by compaction), not as a standalone system message.
        - ``user_context`` ``{"claudeMd": <CLAUDE.md>, "currentDate": <today>}`` —
          rendered as ONE pinned ``<system-reminder>`` user message via
          ``prepend_user_context`` and inserted immediately before the user task.

        Final order becomes ``system(+gitStatus) → (memory recall system) →
        userContext <system-reminder> user (pinned) → user task``.

        Each source is independently best-effort: a failure in one (or its absence)
        degrades to no injection for that part and never sinks the run. Log event
        names/sizes are unchanged (``git_status`` / ``project_instructions``).

        NOTE for Phase 2B: the userContext message is a *pinned user* message.
        Compaction must preserve pinned messages regardless of role (``_context_collapse``
        will enforce this); the ``pinned`` tag is the seam for that.
        """
        system_context: dict[str, str] = {}
        if self.config.git_context:
            try:
                git_block = await build_git_status(self.session.workspace)
            except Exception as exc:  # noqa: BLE001 - build_git_status shouldn't raise; defensive.
                await self.logger.write("git_status", {"error": f"{type(exc).__name__}: {exc}"})
                git_block = None
            if git_block:
                system_context["gitStatus"] = git_block
                await self.logger.write("git_status", {"chars": len(git_block)})

        if system_context:
            base = messages[0]
            messages[0] = Message(
                "system",
                append_system_context(base.content, system_context),
                metadata=base.metadata,
            )

        user_context: dict[str, str] = {}
        if self.config.project_instructions:
            try:
                text = await build_project_instructions(
                    self.session.workspace, max_chars=self.config.claudemd_max_chars
                )
            except Exception as exc:  # noqa: BLE001 - injection must not fail a run
                await self.logger.write("project_instructions", {"error": f"{type(exc).__name__}: {exc}"})
                text = None
            if text:
                user_context["claudeMd"] = text
                await self.logger.write("project_instructions", {"chars": len(text)})

        # currentDate always rides in userContext (cheap, stdlib-only).
        user_context["currentDate"] = current_date_line()

        meta = prepend_user_context(user_context)
        if meta is not None:
            # Insert immediately before the user task message (the last message at this
            # point). Memory recall, if any, stays its own pinned system message ahead
            # of this one.
            messages.insert(len(messages) - 1, meta)

    async def _extract_memories(self, messages: list[Message]) -> None:
        """Extraction at natural termination — goes through ``complete`` (and thus
        the shared ``GatedProvider``) without blocking the event loop. Best-effort; never
        raises: a failed extraction must not sink an otherwise completed run."""
        if self.extractor is None or not self.config.memory.auto_extract:
            return
        try:
            stored = await self.extractor.extract(
                messages,
                source_run_id=self.logger.run_id,
                cursor_key=self.session_id,
                scope=self._active_scope,
            )
        except Exception as exc:  # noqa: BLE001 - extraction must not fail a finished run
            await self.logger.write("memory_extract", {"error_type": type(exc).__name__})
            return
        report = dict(getattr(self.extractor, "last_report", {}))
        if stored or any(report.values()):
            await self.logger.write(
                "memory_extract",
                {"count": len(stored), "ids": [r.id for r in stored], **report},
            )
        await self._maybe_auto_dream()

    async def _maybe_auto_dream(self) -> None:
        repository = getattr(self.memory_store, "repository", None)
        if (
            repository is None
            or not self.config.memory.auto_dream
            or self.memory_store is None
        ):
            return
        lifecycle = MemoryLifecycle(
            repository.root,
            min_hours=self.config.memory.dream_min_hours,
            min_sessions=self.config.memory.dream_min_sessions,
        )
        eligibility = await asyncio.to_thread(lifecycle.record_session)
        if not eligibility.due:
            return
        lock = FileLock(repository.root / ".dream.lock", timeout=0)
        try:
            lock.__enter__()
        except TimeoutError:
            return
        try:
            dreamer = Dreamer(
                self.memory_store,
                self.config.memory,
                self.provider,
                self._provider_config(),
                embedding_backend=self._memory_embedding_backend(),
            )
            report = await dreamer.dream(scope=self._active_scope)
        except Exception as exc:  # noqa: BLE001 - background lifecycle cannot fail the run
            await self.logger.write(
                "memory_dream",
                {"error": type(exc).__name__},
            )
        else:
            await asyncio.to_thread(lifecycle.mark_dream_succeeded)
            await self.logger.write(
                "memory_dream",
                {
                    "scanned": report.scanned,
                    "forgotten": report.forgotten,
                    "merged": report.merged,
                    "insights_added": report.insights_added,
                },
            )
        finally:
            lock.__exit__(None, None, None)

    def _compaction_reporter(self, reactive: bool) -> Callable[[int, int, CompressionEvent], None]:
        """Build the per-stage callback that drives the UI's compaction progress bar.

        Only fires when compaction actually runs (the threshold gate lives in
        ``auto_compact``). Accumulates the overall before/after size and the
        non-empty stage details, emitting start → progress* → end. ``NullUI`` makes
        all three hooks no-ops, so non-interactive runs stay silent."""
        state: dict[str, Any] = {"started": False, "before": 0, "after": 0, "details": []}

        def on_stage(done: int, total: int, event: CompressionEvent) -> None:
            if not state["started"]:
                self.ui.on_compaction_start(reactive)
                state["started"] = True
                state["before"] = event.before_chars
            state["after"] = event.after_chars
            if event.detail:
                state["details"].append(event.detail)
            if event.metadata:
                self.logger.write_nowait(
                    "compression_budget",
                    {"stage": event.stage, **event.metadata},
                )
            self.ui.on_compaction_progress(done / total, event.stage)
            if done == total:
                self.ui.on_compaction_end(
                    state["before"], state["after"], ", ".join(state["details"]), reactive
                )

        return on_stage

    def _scoped_instruction_targets(self, tool_call: ToolCall) -> list[Path]:
        """Workspace-bound file targets whose directory instructions apply.

        Reads and edits both count as "working in this directory" (edit tools can
        run without a prior read), and a unified patch may touch several files.
        Bounded to 4 targets so a wide patch cannot flood the context.
        """
        args = tool_call.arguments if isinstance(tool_call.arguments, dict) else {}
        candidates: list[str] = []
        if tool_call.name in {"read_text_file", "edit_file", "multi_edit", "write_text_file"}:
            candidates.append(str(args.get("path", "")))
        elif tool_call.name == "apply_patch":
            for line in str(args.get("patch", "")).splitlines():
                if line.startswith("+++"):
                    patched = line[3:].strip().split("\t")[0].split(" ")[0]
                    candidates.append(patched[2:] if patched.startswith("b/") else patched)
        targets: list[Path] = []
        root = self.session.workspace.resolve()
        for raw in candidates[:4]:
            if not raw or raw == "/dev/null":
                continue
            try:
                target = (root / raw).resolve()
                if target != root and root in target.parents:
                    targets.append(target)
            except (OSError, ValueError):
                continue
        return targets

    def _record_read_result(self, tool_call: ToolCall, tool_result: ToolResult) -> None:
        """Record a successful ``read_text_file`` result into the session read-state.

        The key is the workspace-resolved path string (stable across relative spellings);
        the value is the file content snapshot. Re-injection (after a fold) reads this back.
        Fully defensive — any odd/missing argument or resolve failure just skips, never
        raises, so a malformed call can't break the loop. (Deferred-tool delta
        re-announcements are intentionally NOT done here: this framework re-sends every
        tool schema each turn via ``registry.schemas_for_llm()``, so tools are never lost
        after compaction.)
        """
        if not tool_result.ok:
            return
        from agent_core.codeintel.runtime import codeintel_enabled, remember_version
        if tool_call.name in {"search_text", "glob"}:
            if codeintel_enabled(self.session):
                for path, version in tool_result.metadata.get("file_versions", {}).items():
                    if isinstance(version, dict):
                        remember_version(self.session, path, version)
            return
        if tool_call.name != "read_text_file":
            return
        try:
            raw_path = tool_call.arguments.get("path")
            if not isinstance(raw_path, str) or not raw_path:
                return
            # Skip CLAUDE.md — it is already injected (and pinned) as the userContext
            # system-reminder, so re-attaching it after a fold is pure duplication that
            # wastes the re-injection budget. Mirrors the reference's CLAUDE.md exclusion.
            if Path(raw_path).name == "CLAUDE.md":
                return
            key = str((self.session.workspace / raw_path).resolve())
            self.session.record_read(key, tool_result.content)
            version = tool_result.metadata.get("file_version")
            if isinstance(version, dict) and codeintel_enabled(self.session):
                from agent_core.codeintel.models import CodeHit, FileVersion
                from agent_core.codeintel.runtime import ensure_working_set
                from agent_core.codeintel.backends import module
                working_set = ensure_working_set(self.session)
                remember_version(self.session, raw_path, version)
                working_set.add(CodeHit(
                    version["path"], tool_result.metadata.get("start_line"), tool_result.metadata.get("end_line"),
                    "", FileVersion(**version), module=module(version["path"])), reason="read_text_file")
            if tool_result.metadata.get("notebook"):
                self.session.notebook_reads[key] = {
                    "sha256": tool_result.metadata.get("fingerprint"),
                    "mtime_ns": tool_result.metadata.get("mtime_ns"),
                    "size": tool_result.metadata.get("size"),
                }
        except Exception:  # noqa: BLE001 - read-state recording is best-effort, never fatal
            return

    async def _notify_lsp_edit(self, tool_call: ToolCall, tool_result: ToolResult) -> None:
        if not tool_result.ok:
            return
        path_keys = {
            "edit_file": "path", "multi_edit": "path", "write_text_file": "path",
            "apply_patch": "path", "notebook_edit": "notebook_path",
        }
        key = path_keys.get(tool_call.name)
        if key is None:
            return
        raw = tool_call.arguments.get(key)
        paths = [raw] if isinstance(raw, str) and raw else []
        if tool_call.name == "apply_patch":
            from agent_core.unified_diff import parse_unified_diff
            paths = [file.target for file in parse_unified_diff(str(tool_call.arguments.get("patch", ""))).files]
        from agent_core.codeintel.runtime import codeintel_enabled, notify_committed
        if codeintel_enabled(self.session):
            await notify_committed(self.session, tuple(paths), f"{self.logger.run_id}:{tool_call.id or uuid.uuid4().hex}")
        for path in paths:
            self.session.read_file_state.pop(str((self.session.workspace / path).resolve()), None)
            if self.session.lsp_manager is not None:
                try:
                    await self.session.lsp_manager.notify_saved(path)
                except Exception as exc:
                    await self.logger.write("lsp_server_state", {"state": "notify_failed", "error": str(exc)})

    def _build_read_attachments(self) -> list[Message]:
        """Build the post-compact file re-injection message from session read-state.

        Takes the most-recently-read files (newest first) up to
        ``post_compact_max_files``, each truncated to ``post_compact_max_chars_per_file``,
        within a total ``post_compact_total_budget_chars`` budget. Returns ``[]`` when
        nothing has been read. Emits ONE combined ``user`` message framed as untrusted
        situational context (avoids role-alternation worries and is cheaper than many
        messages), tagged ``metadata={"post_compact_attachment": True}`` so it is foldable
        conversation in the tail — NOT pinned (pinning would break the preserved-front
        invariant in ``_context_collapse``).
        """
        state = self.session.read_file_state
        from agent_core.codeintel.runtime import codeintel_enabled
        attachments: list[Message] = []
        if codeintel_enabled(self.session) and self.session.code_working_set is not None:
            references = self.session.code_working_set.render_references()
            if references:
                envelope = canonicalize_untrusted_context(references, PromptSource.COMPRESSION)
                attachments.append(Message("user", envelope.canonical_text, metadata={
                    "post_compact_attachment": True, "prompt_ingress": envelope.metadata()}))
        if not state:
            return attachments
        config = self.config.compression
        max_files = config.post_compact_max_files
        # Budgets are token-based (char/4, matching the auto-compact gate); convert to a
        # char ceiling for the actual truncation, which operates on the raw string.
        per_file = config.post_compact_max_tokens_per_file * 4
        total_budget = config.post_compact_total_budget_tokens * 4
        if max_files <= 0 or per_file <= 0 or total_budget <= 0:
            return attachments

        sections: list[str] = []
        spent = 0
        # Newest-last dict → reverse for newest-first.
        for key, content in reversed(list(state.items())):
            if len(sections) >= max_files:
                break
            rel = self._relativize(key)
            body = content[:per_file]
            if len(content) > per_file:
                body = f"{body}\n[truncated {len(content) - per_file} chars]"
            remaining = total_budget - spent
            if remaining <= 0:
                break
            if len(body) > remaining:
                body = f"{body[:remaining]}\n[truncated to fit budget]"
            sections.append(f"## {rel}\n{body}")
            spent += len(body)
        if not sections:
            return attachments
        joined = "\n\n".join(sections)
        envelope = canonicalize_untrusted_context(
            (
            "Files you read earlier, re-attached after the conversation was compacted. "
            "This is a snapshot — the file may have changed since; re-read it if you need "
            "the current contents.\n"
            f"{joined}"
            ),
            PromptSource.COMPRESSION,
            max_chars=max(1, total_budget + 512),
            max_bytes=max(4, (total_budget + 512) * 4),
        )
        attachments.append(
            Message(
                "user",
                envelope.canonical_text,
                metadata={
                    "post_compact_attachment": True,
                    "prompt_ingress": envelope.metadata(),
                },
            )
        )
        return attachments

    def _relativize(self, key: str) -> str:
        """Workspace-relative path for the attachment heading; fall back to the raw key."""
        try:
            return str(Path(key).relative_to(self.session.workspace))
        except Exception:  # noqa: BLE001 - outside the workspace or unrelativizable
            return key

    def _estimate_tokens(self, messages: list[Message]) -> int:
        """Estimate the prompt token footprint for the auto-compact gate.

        Ports the reference ``tokenCountWithEstimation``: walk back to the most recent
        assistant turn that carries a real per-response token count (anchored in
        ``metadata['usage_tokens']``) and add only a calibrated estimate of the
        messages appended since it. So the gate reflects real API usage once a response
        arrives, charges the not-yet-sent delta at the usage-corrected chars/token
        ratio, and falls back to a full blended estimate offline or after a fold drops
        the anchor.
        """
        for i in range(len(messages) - 1, -1, -1):
            anchor = messages[i].metadata.get("usage_tokens")
            if isinstance(anchor, int):
                return anchor + self._token_calibrator.estimate_messages(messages[i + 1:])
        return self._token_calibrator.estimate_messages(messages)

    def _conversation_token_estimate(self, messages: list[Message]) -> int:
        """Estimated token size of just the conversation, excluding the fixed run-start
        context (system prompt, gitStatus, memory recall, pinned userContext/CLAUDE.md).

        Lets the live gauge separate the per-run baseline overhead from what the
        conversation itself contributes, so a fresh or ``/clear``'d session reads as
        ~0 chat. The baseline predicate mirrors the history-splice skip rule in
        ``run()`` (``role == 'system'`` or the pinned ``user_context`` message); the
        calibrated estimator is per-message additive, so subtracting this from the
        real prompt total leaves the baseline.
        """
        convo = [
            m for m in messages
            if not (m.role == "system" or m.metadata.get("pinned") == "user_context")
        ]
        return self._token_calibrator.estimate_messages(convo)

    def _provider_config(self) -> ProviderConfig:
        return ProviderConfig(
            model=self.config.model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            thinking_budget=self.config.thinking_budget,
            effort=self.config.effort,
            speed="fast" if self.fast_mode else None,
            stream=self.config.stream,
            prompt_cache=os.getenv("POLARIS_PROMPT_CACHE") == "1",
        )

    def _consume_fast_mode_fallback(self) -> None:
        """Reflect a provider's transparent normal-speed retry in session state."""

        provider = self.provider
        while hasattr(provider, "inner"):
            provider = provider.inner
        consume = getattr(provider, "consume_fast_disabled_reason", None)
        if not callable(consume):
            return
        reason = consume()
        if reason:
            self.fast_mode = False
            print(f"[fast] disabled for this session ({reason}); retried at normal speed.")

    def _build_hook_pipeline(self) -> HookPipeline:
        """Assemble the default HookPipeline from ``config.hooks``.

        Always carries the ``MaxOutputPostHook`` tool post-hook (the prior default). When
        the hook subsystem is enabled, layers in the toggled built-in programmatic
        lifecycle hooks (closing over this run's session/logger) and any config-driven
        external adapters (each appended to the pipeline list for its event). A bad spec or
        advisory transports with unavailable dependencies are dropped. Explicit gates
        and sandbox execution boundaries raise rather than silently losing enforcement.
        """
        pipeline = HookPipeline(
            post_hooks=[
                MaxOutputPostHook.from_config(
                    self.config.output, spill_dir=str(Path(self.config.run_dir) / "outputs")
                )
            ]
        )
        hooks_config = self.config.hooks
        if not hooks_config.enabled:
            return pipeline

        builtin = hooks_config.builtin
        if builtin.stop_completion:
            pipeline.stop_hooks.append(StopCompletionHook(lambda: self.session))
        if builtin.post_sampling_observer:
            pipeline.post_sampling_hooks.append(PostSamplingObserverHook(self.logger))
        if builtin.compaction_logger:
            # One instance serves both Pre and PostCompact (it implements both methods).
            compaction_hook = CompactionLoggerHook(self.logger)
            pipeline.pre_compact_hooks.append(compaction_hook)
            pipeline.post_compact_hooks.append(compaction_hook)
        if hooks_config.prompt_validation.enabled:
            pipeline.user_prompt_hooks.append(
                PromptValidationHook(hooks_config.prompt_validation)
            )

        for spec in hooks_config.external:
            attr = LIFECYCLE_EVENT_ATTRS.get(spec.event)
            if attr is None:
                continue  # non-lifecycle event (e.g. a tool event) — not handled here.
            try:
                effective_spec = spec
                if spec.type == "http" and self.config.sandbox.enabled:
                    raise GuestCapabilityUnavailable(
                        "guest_capability_unavailable: external HTTP hooks are unavailable "
                        "while the guest sandbox enforces network=deny"
                    )
                if spec.type == "command" and self.config.sandbox.enabled:
                    if not spec.command:
                        raise RuntimeError("sandboxed command hook requires command text")
                    scope = ExecutionScope.for_workspace(
                        self.session.workspace, network="deny"
                    )
                    invocation = SandboxInvocation.create(
                        ["/bin/sh", "-c", spec.command],
                        guest_argv=["@bash", "-lc", spec.command],
                        required_guest_capabilities=("bash",),
                        scope=scope,
                    )
                    wrapped, shell = self.sandbox.wrap_invocation(
                        invocation, command=spec.command
                    )
                    if shell or not isinstance(wrapped, list) or not wrapped:
                        raise RuntimeError("sandbox did not return explicit hook argv")
                    effective_spec = replace(
                        spec, command_argv=[str(item) for item in wrapped]
                    )
                adapter = build_external_adapter(
                    effective_spec,
                    logger=self.logger,
                    provider=self.provider,
                    base_config=self._provider_config(),
                    subagent_factory=self.session.subagent_factory,
                    limits=self.config.hooks.limits,
                )
            except Exception as exc:
                if spec.decision_mode == "gate":
                    raise
                if self.config.sandbox.enabled and spec.type in {"command", "http"}:
                    # An enabled sandbox is an execution boundary, not a best-effort
                    # wrapper. Unsupported external transports must block construction.
                    raise
                logger.warning(
                    "dropping external hook %s/%s (failed to build): %s: %s",
                    spec.event, spec.type, type(exc).__name__, exc,
                )
                adapter = None
            if adapter is not None:
                getattr(pipeline, attr).append(adapter)
        return pipeline

    def _trace_fields(self) -> dict[str, object]:
        """Tracing metadata stamped on a run's opening log event.

        Lets concurrent fan-out be reconstructed from ``runs/*.jsonl``: a child's log
        carries the ``parent_run_id`` that spawned it plus its agent/team identity.
        """
        return {
            "agent_name": self.session.agent_name,
            "team_id": self.session.team_id,
            "parent_run_id": self.session.parent_run_id,
        }

    async def _audit_event(self, kind: str, payload: dict[str, object]) -> None:
        await self.logger.write(kind, {**payload, **self._trace_fields()})

    async def _git_capture(self, cwd: Path, *args: str) -> str:
        return os.fsdecode(await git_capture(cwd, *args, timeout=30)).strip()

    def _init_task_services(self, *, isolated: bool = False) -> None:
        if self.config.tools.background.enabled and self.session.background_tasks is None:
            self.session.background_tasks = BackgroundTaskManager(self.config.tools.background,
                self.process_supervisor, store=BackgroundTaskStore(self.executor.journal_storage,
                    isolated=self._background_isolated),
                agent_id=self.logger.run_id if self._background_isolated else "leader",
                notify_ui=self.ui.on_background_tasks)
            self.process_supervisor.task_event_sink = self.session.background_tasks.publish_shell
        self.session.subagent_result_factory = wraps(self._spawn_subagent)(
            lambda *args: self._spawn_subagent(*args, _structured=True))
        self.session.teammate_result_factory = wraps(self._spawn_teammate)(
            lambda *args: self._spawn_teammate(*args, _structured=True))
        self.session.checkpoint_store = CheckpointStore(self.executor.journal_storage, isolated=isolated, config=self.config.snapshots)
        if self.session.task_store is not None:
            self.session.task_store.snapshots = self.session.checkpoint_store.snapshots
        self.session.review_task = lambda current: review_task(self.session, self.provider, self._provider_config(), current)
        self.session.run_verifier = self._run_verifier
        self.session.review_answer = lambda current, answer: review_answer(
            self.session, self.provider, self._provider_config(), self.config.verifier, current, answer)
        self.session.plan_code_task = lambda queries: plan_code_task(self.session, self.provider, self._provider_config(), queries)
        self.session.record_aux_usage = self._record_aux_usage
        self.session.revision_tracker = self._revision_tracker(self.session.workspace)
        self.session.task_scheduler_mode = (
            self.config.task_scheduler
            if self.config.task_scheduler in {"off", "advisory", "auto"}
            else "off"
        )

    async def _run_verifier(self, current: Any) -> dict[str, Any]:
        from agent_core.tools.verifier import probe_executor
        model = self.config.verifier.model
        if model and not is_model_allowed(self.config.provider, model):
            raise ValueError(unsupported_model_message("verifier", self.config.provider, model))
        return await verify_behavior(self.session, self.provider, self._provider_config(),
            self.config.verifier, current, lambda copy, revision, probes: probe_executor(self, copy, revision, probes))

    async def _verify_output(self, current: Any, answer: str) -> tuple[str, ...]:
        task = self.session.task_run
        if task is None:
            return ("active task unavailable for verification",)
        model = self.config.verifier.model
        if model and not is_model_allowed(self.config.provider, model):
            raise ValueError(unsupported_model_message("verifier", self.config.provider, model))
        behavior, check_answer = verifier_requirements(task, current, self.config.verifier)
        if behavior and not matching_verifier(task.verifier_runs, task, current):
            await self._run_verifier(current)
        if check_answer and not matching_verifier(task.answer_reviews, task, current, answer):
            await cast(Any, self.session.review_answer)(current, answer)
        return verifier_issues(task, current, self.config.verifier, answer)

    def _record_aux_usage(self, usage: Any) -> None:
        if usage is not None:
            self._session_input_tokens += usage.input_tokens
            self._session_output_tokens += usage.output_tokens
            self._run_input_tokens += usage.input_tokens
            self._run_output_tokens += usage.output_tokens

    def _revision_tracker(self, workspace: Path) -> RevisionTracker:
        # Runtime-owned output is never source evidence, including custom in-tree logs.
        excluded = [self.logger.path.resolve()]
        for raw in (self.config.run_dir, self.config.session_dir):
            if raw:
                root = Path(raw).expanduser().resolve()
                if root != workspace.resolve():
                    excluded.append(root)
                elif raw == self.config.run_dir:
                    excluded.extend(root / name for name in ("tasks", "teams", "outputs"))
        if self.config.memory.enabled:
            memory_root = Path(self.config.memory.dir).expanduser().resolve()
            if memory_root != workspace.resolve():
                excluded.append(memory_root)
        from agent_core.tools.codeintel import path_allowed
        return RevisionTracker(workspace, excluded=tuple(excluded), git_aware=self.config.git_aware_revisions,
            config=self.config.snapshots, snapshots=cast(CheckpointStore, self.session.checkpoint_store).snapshots,
            allowed=lambda path: path_allowed(self.session, path, "create_checkpoint") and path_allowed(self.session, path, "run_verifier"))

    async def _bind_execution_workspace(self, workspace: Path) -> None:
        """Prepare recovery ownership before publishing a new execution workspace.

        SessionDescriptor/transcript keep the stable project identity; file tools,
        permissions and the journal share the current execution workspace.
        """
        from agent_core.codeintel.runtime import release_service

        workspace = workspace.resolve()
        if self.session.background_tasks is not None and self.session.background_tasks.running(current_run=False):
            raise RuntimeError("cannot switch execution workspace while background tasks are running")
        current = self.executor.journal_storage
        if current.partitioned:
            storage = JournalStorage.user_state(workspace, self.session_id, self.logger.run_id)
        else:
            # Embedders' trusted local storage gets a separate workspace partition.
            import hashlib
            key = hashlib.sha256(str(workspace).encode()).hexdigest()[:16]
            storage = JournalStorage.local(
                current.anchor / f"workspace-{key}", workspace=workspace,
                session_id=current.session_id, run_id=current.run_id,
            )
        await asyncio.to_thread(TurnExecutionJournal.require_recovered, storage)
        await release_service(self.session)
        if self.session.lsp_manager is not None:
            await self.session.lsp_manager.close()
        self.session.lsp_manager = None
        if self.session.verifier_workspace is not None:
            await self.session.verifier_workspace.close()
            self.session.verifier_workspace = None
        self.session.code_working_set = None
        self.session.code_read_versions.clear()
        self.session.read_file_state.clear()
        previous_workspace = self.session.workspace
        task = self.session.task_run
        previous_task_workspace = task.execution_workspace if task is not None else ""
        previous_tracker = self.session.revision_tracker
        try:
            self.registry.rebind_workspace(str(workspace))
            self.executor.rebind_journal_storage(storage)
            self.sandbox.workspace = workspace
            self.permissions.workspace = workspace
            self.session.workspace = workspace
            self.session.revision_tracker = self._revision_tracker(workspace)
            if task is not None:
                task.execution_workspace = str(workspace)
                await self.session.persist_task_async()
            await self.logger.write("workspace_binding", {
                "workspace": str(workspace), "project_workspace": str(self.runtime.descriptor.workspace),
                "journal_root": str(storage.run_root),
            })
        except BaseException:
            self.registry.rebind_workspace(str(previous_workspace))
            self.executor.rebind_journal_storage(current)
            self.sandbox.workspace = previous_workspace
            self.permissions.workspace = previous_workspace
            self.session.workspace = previous_workspace
            self.session.revision_tracker = previous_tracker
            if task is not None:
                task.execution_workspace = previous_task_workspace
                await self.session.persist_task_async()
            raise

    async def _create_agent_worktree(self, prefix: str) -> dict[str, Any]:
        workspace = self.session.workspace.resolve()
        repo = Path(await self._git_capture(workspace, "rev-parse", "--show-toplevel")).resolve()
        base_sha = await self._git_capture(workspace, "rev-parse", "HEAD")
        slug = f"{prefix}-{new_session_id()[:12]}"
        root = (repo / self.config.tools.worktree.root).resolve()
        path = (root / slug).resolve()
        if path.parent != root or path.exists():
            raise RuntimeError(f"unsafe agent worktree path: {path}")
        branch = f"polaris/ephemeral/{slug}"
        root.mkdir(parents=True, exist_ok=True)
        await self._git_capture(repo, "worktree", "add", "-b", branch, str(path), base_sha)
        try:
            baseline = await asyncio.to_thread(capture_revision, path)
            await asyncio.to_thread(cast(BundleStore, self.session.bundle_store).capture_baseline, path, baseline)
        except BaseException:
            await self._git_capture(repo, "worktree", "remove", str(path))
            await self._git_capture(repo, "branch", "-D", branch)
            raise
        await self._fire_observational(
            HookEvent.WORKTREE_CREATE,
            {"path": str(path), "branch": branch, "base_sha": base_sha, "prefix": prefix},
            [],
        )
        return {"path": path, "branch": branch, "base_sha": base_sha, "repo": repo,
                "baseline": baseline, "parent_workspace": workspace}

    async def _finalize_agent_worktree(self, state: dict[str, Any]) -> dict[str, object]:
        path = Path(state["path"])
        repo = Path(state["repo"])
        base_sha = str(state["base_sha"])
        status = await self._git_capture(path, "status", "--porcelain=v1")
        commits = int(await self._git_capture(path, "rev-list", "--count", f"{base_sha}..HEAD") or "0")
        diff = await self._git_capture(path, "diff", "--stat", base_sha)
        retained = bool(status) or commits > 0
        bundle = None
        bundle_error = None
        if retained and "baseline" in state:
            try:
                store = self.session.bundle_store
                if store is None:
                    raise ValueError("change bundle store unavailable")
                bundle = await asyncio.to_thread(store.export, path,
                                                 state["baseline"], state["parent_workspace"])
            except (ValueError, OSError) as exc:
                bundle_error = str(exc)
                await self.logger.write("change_bundle", {"status": "export_failed", "error": bundle_error})
        if not retained:
            await self._git_capture(repo, "worktree", "remove", str(path))
            await self._git_capture(repo, "branch", "-D", str(state["branch"]))
            await self._fire_observational(
                HookEvent.WORKTREE_REMOVE,
                {"path": str(path), "branch": state["branch"], "reason": "clean"},
                [],
            )
        return {
            "path": str(path), "branch": state["branch"], "base_sha": base_sha,
            "dirty": bool(status), "new_commits": commits, "diff_summary": diff[:8000],
            "retained": retained,
            "bundle_id": bundle.id if bundle is not None else None, "bundle_error": bundle_error,
        }

    def _make_subagent_child(
        self,
        preset: str,
        model: str | None = None,
        workspace: Path | None = None,
        agent_name: str | None = None,
        memory_scope: str = "none",
        tool_allowlist: frozenset[str] | None = None,
    ) -> "ReActAgent | str":
        """Build the ``dispatch_agent`` child (or a refusal string at the depth ceiling).

        The child reuses this agent's gated provider and scalar config but gets a
        narrowed tool set (``read_only`` = READ tools; ``full`` = READ+WRITE) and —
        crucially — **never** the ``dispatch_agent`` tool itself, so sub-agents can't
        recurse. A depth ceiling is a second guard. The child runs silently (``NullUI``)
        and writes its own run log, tagged with this agent's run id as parent.

        An optional ``model`` overrides the child's model independently of this agent's
        (None → inherit). Compaction and the provider request shape adapt per-model
        automatically (each child builds its own summarizer / compaction threshold from
        its own config, and the shared provider picks the body shape per call), so a
        single leader can fan out a mix of Haiku/Sonnet/Opus children.
        """
        if self.session.depth >= self.session.max_depth:
            return "[dispatch_agent] max sub-agent depth reached; refusing to spawn deeper."
        if model and not is_model_allowed(self.config.provider, model):
            return unsupported_model_message("dispatch_agent", self.config.provider, model)
        sub_registry = ToolRegistry()
        excluded = {
            "dispatch_agent",
            "skill",
            "team_create",
            "task_create",
            "teammate_spawn",
            "task_update",
            "team_status",
            "team_inbox_read",
            "team_message_send",
        }
        allowed_tools = _FULL_CHILD_TOOLS if preset == "full" else _READ_ONLY_CHILD_TOOLS
        if tool_allowlist is not None:
            allowed_tools = allowed_tools & tool_allowlist
        if agent_name and memory_scope != "none":
            allowed_tools = allowed_tools | {"memory_search"}
            if preset == "full":
                allowed_tools = allowed_tools | {"memory_write", "memory_forget"}
        child_workspace = (workspace or self.session.workspace).resolve()
        for tool in default_tools(workspace=child_workspace):
            if getattr(tool, "name", "") in excluded:
                continue  # prevent recursive fan-out and team orchestration from ordinary sub-agents
            if getattr(tool, "name", "") not in allowed_tools:
                continue
            sub_registry.register(tool)
        # Disable memory (no independent recall/extract) and skills (the child never gets
        # the ``skill`` tool, so there's nothing to load) in the child. The child's
        # permission mode comes from the preset, never inherited wholesale — see
        # _child_permission_mode (no escalation via spawning).
        memory_config = replace(self.config.memory, enabled=False)
        if agent_name and memory_scope in {"user", "project", "local"}:
            agent_root = MemoryPathResolver(child_workspace).resolve(
                memory_scope,  # type: ignore[arg-type]
                agent_key=agent_name,
            )
            memory_config = replace(
                self.config.memory,
                enabled=True,
                dir=str(agent_root),
                dir_trusted=True,
                scope=memory_scope,
            )
        child_config = replace(
            self.config,
            permission=_child_permission_mode(self.config.permission, preset),
            memory=memory_config,
            skills=replace(self.config.skills, enabled=False),
            verifier=replace(self.config.verifier, mode="off", check_answer=False, stage_checks=False),
            hooks=replace(self.config.hooks, external=[]) if preset == "hook" else self.config.hooks,
        )
        if model:
            child_config = replace(child_config, model=model)
        agent_id = new_session_id()
        child = ReActAgent(
            provider=self.provider,
            config=child_config,
            tools=sub_registry,
            team_store=self.team_store,
            ui=NullUI(),
            session_id=self.session_id,
            transcript=self._child_transcript(agent_id),
            managed_policy_provider=self.managed_policy_provider,
            sandbox=self.sandbox if child_workspace == self.session.workspace else None,
            workspace=child_workspace,
            # Distinct task root per child: the supervisor's constructor restart-scan
            # would otherwise mark this session's running parent tasks "lost".
            supervisor_dir=Path(child_config.run_dir) / "tasks" / self.session_id / agent_id,
        )
        child.session.depth = self.session.depth + 1
        child.session.task_store = TaskStore(child.executor.journal_storage, isolated=True)
        child._init_task_services(isolated=True)
        if self.session.revision_tracker is not None:
            self.session.revision_tracker.excluded.add(child.logger.path.resolve())
        child.session.max_depth = self.session.max_depth
        child.session.parent_run_id = self.logger.run_id
        child.session.agent_id = agent_id
        child.session.parent_agent_id = self.session.agent_id
        child.session.agent_name = agent_name or child.session.agent_name
        child.permissions.is_subagent = True
        child.permissions.parent_policy = self.permissions
        child.permissions.parent_task_id = getattr(self.session.task_run, "id", None)
        child.permissions.allow_unsandboxed_unattended = False
        parent_task = self.session.task_run
        if parent_task is not None:
            child.permissions.delegated_paths = parent_task.contract.allowed_paths
            if preset == "full" and self.permissions.caller_checks_current(parent_task):
                child.permissions.delegated_checks = parent_task.contract.checks
        child.permissions.parent_mode = PermissionMode(self.config.permission)
        child.permissions.parent_agent_id = self.session.agent_id
        child.permissions.tool_source = ToolCallSource.SUBAGENT
        child.permissions.inherit_scoped_session_grants(
            self.permissions, frozenset(tool.name for tool in child.registry.list())
        )
        return child

    def _child_transcript(self, agent_id: str) -> "TranscriptStore | None":
        """A sidechain transcript for a spawned child, nested under this session.

        Children write to ``{session_id}/subagents/agent-{id}.jsonl`` so their turns are
        preserved but never surface as standalone resumable sessions (``list_sessions``
        only globs top-level ``*.jsonl``). ``None`` when persistence is disabled.
        """
        if self.transcript is None:
            return None
        return TranscriptStore(
            self.config.session_dir, self.session.workspace, self.session_id, agent_id=agent_id
        )

    async def _spawn_subagent(
        self, task: str, preset: str = "read_only", model: str | None = None,
        isolation: str = "shared",
        agent_name: str | None = None,
        memory_scope: str = "none",
        tool_allowlist: tuple[str, ...] | None = None,
        *, _structured: bool = False,
    ) -> Any:
        """``dispatch_agent`` factory — awaits the child on the shared event loop.

        Fires SubagentStart/SubagentStop (observational) around the child run; a
        cancellation skips the Stop event (best-effort — never await new work while
        being torn down).
        """
        isolated = await self._create_agent_worktree("agent") if isolation == "worktree" else None
        if agent_name is not None and memory_scope != "none":
            child_args = (
                preset,
                model,
                isolated["path"] if isolated is not None else None,
                agent_name,
                memory_scope,
            )
            child = (
                self._make_subagent_child(*child_args, frozenset(tool_allowlist))
                if tool_allowlist is not None
                else self._make_subagent_child(*child_args)
            )
        elif isolated is not None:
            child = (
                self._make_subagent_child(
                    preset, model, isolated["path"], tool_allowlist=frozenset(tool_allowlist)
                )
                if tool_allowlist is not None
                else self._make_subagent_child(preset, model, isolated["path"])
            )
        else:
            # Preserve the long-standing two-argument factory seam for embeddings/tests.
            child = (
                self._make_subagent_child(
                    preset, model, tool_allowlist=frozenset(tool_allowlist)
                )
                if tool_allowlist is not None
                else self._make_subagent_child(preset, model)
            )
        if isinstance(child, str):
            if isolated is not None:
                await self._finalize_agent_worktree(isolated)
            return AgentTaskOutcome(child, "blocked") if _structured else child
        # getattr-guarded: the factory seam may be stubbed (tests/embedding) and an
        # observational payload must never be the thing that breaks spawning.
        detail: dict[str, object] = {
            "kind": "subagent",
            "preset": preset,
            "model": model or self.config.model,
            "depth": getattr(getattr(child, "session", None), "depth", None),
            "child_run_id": getattr(getattr(child, "logger", None), "run_id", None),
            "isolation": isolation,
            "agent_name": agent_name,
            "memory": memory_scope,
        }
        await self._fire_observational(HookEvent.SUBAGENT_START, detail, [])
        started = time.monotonic()
        session_end_fired = False
        try:
            if isinstance(child, ReActAgent) and child.permissions.delegated_checks:
                task += "\nAvailable parent checks (register relevant checks in update_task_plan): " + json.dumps(
                    [{"id": c.id, "argv": c.argv} for c in child.permissions.delegated_checks]
                )
            child_parameters = inspect.signature(child.run).parameters
            if self._active_scope is not None and "execution_scope" in child_parameters:
                result = await child.run(task, execution_scope=self._active_scope.child())
            else:
                result = await child.run(task, deadline=self._active_deadline)
            drain = getattr(child, "drain_scheduler_deliveries", None)
            _history, scheduled = await drain(result.messages) if drain is not None else ([], [])
            if scheduled:
                result.answer += "\n\n" + "\n\n".join(item.answer for item in scheduled)
        except asyncio.CancelledError:
            if isolated is not None:
                try:
                    await self._finalize_agent_worktree(isolated)
                except (Exception, asyncio.CancelledError) as cleanup_exc:
                    logger.warning("cancelled sub-agent worktree retained: %s", type(cleanup_exc).__name__)
            raise
        except Exception:
            end = getattr(child, "fire_session_end", None)
            if end is not None:
                session_end_fired = True
                await end("subagent_error")
            await self._fire_observational(
                HookEvent.SUBAGENT_STOP,
                {**detail, "ok": False, "duration_s": round(time.monotonic() - started, 3)},
                [],
            )
            if isolated is not None:
                try:
                    await self._finalize_agent_worktree(isolated)
                except Exception as cleanup_exc:  # noqa: BLE001 - retain unknown state fail-closed
                    logger.warning("sub-agent worktree finalization failed: %s", cleanup_exc)
            raise
        finally:
            # Session-end teardown fires exactly once: the error path already fired
            # "subagent_error" above; every other exit gets "subagent_exit" here.
            if not session_end_fired:
                end = getattr(child, "fire_session_end", None)
                if end is not None:
                    await end("subagent_exit")
            child_sandbox = getattr(child, "sandbox", self.sandbox)
            if child_sandbox is not self.sandbox:
                child_sandbox.teardown()
            child_logger = getattr(child, "logger", None)
            if child_logger is not None:
                child_logger.close()
        await self._fire_observational(
            HookEvent.SUBAGENT_STOP,
            {**detail, "ok": True, "duration_s": round(time.monotonic() - started, 3)},
            [],
        )
        requests = list(getattr(getattr(child, "permissions", None), "blocked_requests", {}).values())
        extra = {"permission_requests": requests} if requests else {}
        if requests:
            result.answer += "\nBlocked child requests: " + json.dumps(requests)
        if isolated is None:
            return AgentTaskOutcome(result.answer, result.status, extra) if _structured else result.answer
        summary = await self._finalize_agent_worktree(isolated)
        answer = result.answer + "\n\nWorktree summary:\n" + json.dumps(summary, ensure_ascii=False, indent=2)
        return AgentTaskOutcome(answer, result.status, {"worktree": summary, **extra}) if _structured else answer

    async def _make_teammate_child(
        self,
        team_id: str,
        name: str,
        role: str,
        task_id: str | None,
        preset: str,
        model: str | None = None,
        workspace: Path | None = None,
        memory_scope: str = "none",
    ) -> "tuple[ReActAgent, str] | str":
        """Build a teammate child and its prompt (or a refusal string at the ceiling).

        An optional ``model`` overrides the teammate's model independently (None →
        inherit), so one team can mix Haiku/Sonnet/Opus teammates; compaction and the
        provider shape adapt per-model automatically.
        """
        if self.session.depth >= self.session.max_depth:
            return "[teammate_spawn] max sub-agent depth reached; refusing to spawn deeper."
        if model and not is_model_allowed(self.config.provider, model):
            return unsupported_model_message("teammate_spawn", self.config.provider, model)

        store = self.team_store
        await store.add_member(team_id, name, role)
        team = await store.get_team(team_id)
        assigned_tasks = [
            task
            for task in await store.list_tasks(team_id)
            if task.get("owner") == name and task.get("status") != "completed"
        ]
        focus_task = await store.get_task(team_id, task_id) if task_id else None

        sub_registry = ToolRegistry()
        excluded = {"dispatch_agent", "skill", "team_create", "task_create", "teammate_spawn", "team_status"}
        allowed_tools = _FULL_CHILD_TOOLS if preset == "full" else _READ_ONLY_CHILD_TOOLS
        if memory_scope != "none":
            allowed_tools = allowed_tools | {"memory_search"}
            if preset == "full":
                allowed_tools = allowed_tools | {"memory_write", "memory_forget"}
        child_workspace = (workspace or self.session.workspace).resolve()
        for tool in default_tools(workspace=child_workspace):
            tool_name = getattr(tool, "name", "")
            if tool_name in excluded:
                continue
            if tool_name != "task_update" and tool_name not in allowed_tools:
                continue
            sub_registry.register(tool)
        sub_registry.register(TeamInboxReadTool())
        sub_registry.register(TeamMessageSendTool())

        # Teammates used to run a blanket ``permission="auto"`` — a child-side privilege
        # escalation. Now they get the preset-mapped mode like any child, plus explicit
        # allow rules for the team-coordination tools (which write team state, not the
        # workspace), so a read_only teammate can still claim tasks and report back.
        memory_config = replace(self.config.memory, enabled=False)
        if memory_scope in {"user", "project", "local"}:
            agent_root = MemoryPathResolver(child_workspace).resolve(
                memory_scope,  # type: ignore[arg-type]
                agent_key=name,
            )
            memory_config = replace(
                self.config.memory,
                enabled=True,
                dir=str(agent_root),
                dir_trusted=True,
                scope=memory_scope,
            )
        child_config = replace(
            self.config,
            permission=_child_permission_mode(self.config.permission, preset),
            permission_rules=self.config.permission_rules.merge(_TEAMMATE_COORDINATION_RULES),
            memory=memory_config,
            skills=replace(self.config.skills, enabled=False),
            verifier=replace(self.config.verifier, mode="off", check_answer=False, stage_checks=False),
        )
        if model:
            child_config = replace(child_config, model=model)
        agent_id = new_session_id()
        child = ReActAgent(
            provider=self.provider,
            config=child_config,
            tools=sub_registry,
            team_store=store,
            ui=NullUI(),
            session_id=self.session_id,
            transcript=self._child_transcript(agent_id),
            managed_policy_provider=self.managed_policy_provider,
            sandbox=self.sandbox if child_workspace == self.session.workspace else None,
            workspace=child_workspace,
            # Distinct task root per teammate: the supervisor's constructor
            # restart-scan would otherwise mark this session's running parent
            # tasks "lost".
            supervisor_dir=Path(child_config.run_dir) / "tasks" / self.session_id / agent_id,
        )
        child.session.depth = self.session.depth + 1
        child.session.task_store = TaskStore(child.executor.journal_storage, isolated=True)
        child._init_task_services(isolated=True)
        if self.session.revision_tracker is not None:
            self.session.revision_tracker.excluded.add(child.logger.path.resolve())
        child.session.max_depth = self.session.max_depth
        child.session.agent_name = name
        child.session.team_id = team_id
        child.session.parent_run_id = self.logger.run_id
        child.session.parent_agent_id = self.session.agent_id
        child.permissions.is_subagent = True
        child.permissions.parent_policy = self.permissions
        child.permissions.parent_task_id = getattr(self.session.task_run, "id", None)
        child.permissions.allow_unsandboxed_unattended = False
        parent_task = self.session.task_run
        if parent_task is not None:
            child.permissions.delegated_paths = parent_task.contract.allowed_paths
            if preset == "full" and self.permissions.caller_checks_current(parent_task):
                child.permissions.delegated_checks = parent_task.contract.checks
        child.permissions.parent_mode = PermissionMode(self.config.permission)
        child.permissions.parent_agent_id = self.session.agent_id
        child.permissions.tool_source = ToolCallSource.TEAM
        child.permissions.inherit_scoped_session_grants(
            self.permissions, frozenset(tool.name for tool in child.registry.list())
        )
        prompt = self._teammate_prompt(team, name, role, focus_task, assigned_tasks)
        if child.permissions.delegated_checks:
            prompt += "\nAvailable parent checks (register relevant checks in update_task_plan): " + json.dumps(
                [{"id": c.id, "argv": c.argv} for c in child.permissions.delegated_checks]
            )
        return child, prompt

    async def _spawn_teammate(
        self,
        team_id: str,
        name: str,
        role: str,
        task_id: str | None = None,
        preset: str = "read_only",
        model: str | None = None,
        isolation: str = "shared",
        memory_scope: str = "none",
        resident: bool = False,
        *, _structured: bool = False,
    ) -> Any:
        """Teammate factory — awaits the teammate turn on the shared event loop.

        Fires SubagentStart/SubagentStop (observational, ``kind="teammate"``) around
        the child run; a cancellation skips the Stop event (best-effort)."""
        isolated = await self._create_agent_worktree("teammate") if isolation == "worktree" else None
        if memory_scope != "none":
            built = await self._make_teammate_child(
                team_id,
                name,
                role,
                task_id,
                preset,
                model,
                isolated["path"] if isolated else None,
                memory_scope,
            )
        else:
            built = await self._make_teammate_child(
                team_id,
                name,
                role,
                task_id,
                preset,
                model,
                isolated["path"] if isolated else None,
            )
        if isinstance(built, str):
            if isolated is not None:
                await self._finalize_agent_worktree(isolated)
            return AgentTaskOutcome(built, "blocked") if _structured else built
        child, prompt = built
        detail: dict[str, object] = {
            "kind": "teammate",
            "team_id": team_id,
            "name": name,
            "preset": preset,
            "model": model or self.config.model,
            "depth": getattr(getattr(child, "session", None), "depth", None),
            "child_run_id": getattr(getattr(child, "logger", None), "run_id", None),
            "isolation": isolation,
            "memory": memory_scope,
        }
        await self._fire_observational(HookEvent.SUBAGENT_START, detail, [])
        started = time.monotonic()
        session_end_fired = False
        try:
            child_parameters = inspect.signature(child.run).parameters
            if self._active_scope is not None and "execution_scope" in child_parameters:
                result = await child.run(prompt, execution_scope=self._active_scope.child())
            else:
                result = await child.run(prompt, deadline=self._active_deadline)
            drain = getattr(child, "drain_scheduler_deliveries", None)
            _history, scheduled = await drain(result.messages) if drain is not None else ([], [])
            if scheduled:
                result.answer += "\n\n" + "\n\n".join(item.answer for item in scheduled)
            if resident:
                result = await self._resident_teammate_loop(child, team_id, name, result)
        except asyncio.CancelledError:
            if isolated is not None:
                try:
                    await self._finalize_agent_worktree(isolated)
                except (Exception, asyncio.CancelledError) as cleanup_exc:
                    logger.warning("cancelled teammate worktree retained: %s", type(cleanup_exc).__name__)
            raise
        except Exception:
            end = getattr(child, "fire_session_end", None)
            if end is not None:
                session_end_fired = True
                await end("teammate_error")
            await self._fire_observational(
                HookEvent.SUBAGENT_STOP,
                {**detail, "ok": False, "duration_s": round(time.monotonic() - started, 3)},
                [],
            )
            if isolated is not None:
                try:
                    await self._finalize_agent_worktree(isolated)
                except Exception as cleanup_exc:  # noqa: BLE001 - retain unknown state fail-closed
                    logger.warning("teammate worktree finalization failed: %s", cleanup_exc)
            raise
        finally:
            # Session-end teardown fires exactly once: the error path already fired
            # "teammate_error" above; every other exit gets "teammate_exit" here.
            if not session_end_fired:
                end = getattr(child, "fire_session_end", None)
                if end is not None:
                    await end("teammate_exit")
            child_sandbox = getattr(child, "sandbox", self.sandbox)
            if child_sandbox is not self.sandbox:
                child_sandbox.teardown()
            child_logger = getattr(child, "logger", None)
            if child_logger is not None:
                child_logger.close()
        await self._fire_observational(
            HookEvent.SUBAGENT_STOP,
            {**detail, "ok": True, "duration_s": round(time.monotonic() - started, 3)},
            [],
        )
        requests = list(getattr(getattr(child, "permissions", None), "blocked_requests", {}).values())
        extra = {"permission_requests": requests} if requests else {}
        if requests:
            result.answer += "\nBlocked child requests: " + json.dumps(requests)
        if isolated is None:
            return AgentTaskOutcome(result.answer, result.status, extra) if _structured else result.answer
        summary = await self._finalize_agent_worktree(isolated)
        answer = result.answer + "\n\nWorktree summary:\n" + json.dumps(summary, ensure_ascii=False, indent=2)
        return AgentTaskOutcome(answer, result.status, {"worktree": summary, **extra}) if _structured else answer

    async def _resident_teammate_loop(self, child: "ReActAgent", team_id: str, name: str,
                                      first_result: AgentRunResult) -> AgentRunResult:
        """Keep a resident teammate alive: idle-poll its inbox, run one turn per message.

        The child's message history carries across turns, so workspace knowledge is
        not re-earned per task. Release is explicit (teammate_release) or via
        cancellation of the owning run. Idle polls consume no API budget; the run's
        wall deadline still bounds the teammate's total lifetime.
        """
        store = self.team_store
        result = first_result
        history = result.messages
        if store is not None:
            try:
                await store.set_member_state(team_id, name, resident=True, released=False)
            except Exception:  # noqa: BLE001 - residency state is observability, not control
                logger.debug("teammate resident flag failed", exc_info=True)
        inbox_event = store.inbox_event(team_id, name) if isinstance(store, TeamStore) else None
        delay = 1.0
        turns = 0
        released = False
        try:
            while True:
                if self._active_deadline is not None and time.monotonic() >= self._active_deadline:
                    break
                messages: list[dict[str, Any]] = []
                if inbox_event is not None:
                    inbox_event.clear()
                if store is not None:
                    try:
                        if await store.is_released(team_id, name):
                            released = True
                            break
                        messages = await store.read_inbox(team_id, name, unread_only=True)
                    except Exception:  # noqa: BLE001 - a deleted team/store error ends residency
                        logger.debug("teammate inbox poll failed; ending residency", exc_info=True)
                        break
                if messages:
                    delay = 1.0
                    prompt = (
                        "New team inbox message(s) for you:\n"
                        + json.dumps(messages, ensure_ascii=False, default=str)[:8000]
                        + "\nHandle them now, then report back to the leader with team_message_send."
                    )
                    child_parameters = inspect.signature(child.run).parameters
                    if self._active_scope is not None and "execution_scope" in child_parameters:
                        result = await child.run(
                            prompt, history=history, execution_scope=self._active_scope.child()
                        )
                    else:
                        result = await child.run(prompt, history=history, deadline=self._active_deadline)
                    history = result.messages
                    turns += 1
                    continue
                if inbox_event is None:
                    await asyncio.sleep(delay)
                else:
                    try:
                        await asyncio.wait_for(inbox_event.wait(), timeout=delay)
                    except TimeoutError:
                        pass
                delay = min(30.0, delay * 2)
        finally:
            if isinstance(store, TeamStore):
                store.forget_inbox(team_id, name)
            if store is not None:
                try:
                    await store.set_member_state(team_id, name, resident=False)
                except Exception:  # noqa: BLE001 - best-effort cleanup on the way out
                    logger.debug("teammate resident cleanup failed", exc_info=True)
        suffix = f"\n\n[resident teammate ended after {turns} follow-up turn(s){'; released' if released else ''}]"
        result.answer += suffix
        return result

    @staticmethod
    def _teammate_prompt(
        team: dict[str, object],
        name: str,
        role: str,
        focus_task: dict[str, object] | None,
        assigned_tasks: list[dict[str, object]],
    ) -> str:
        task_block = focus_task if focus_task is not None else assigned_tasks
        return (
            f"You are teammate '{name}' in team '{team['id']}'.\n"
            f"Role: {role}\n"
            f"Team goal: {team['goal']}\n"
            f"Leader: {team['leader']}\n"
            "Use team_inbox_read to read your inbox. Work only on tasks assigned to you "
            "or tasks you explicitly claim with task_update. When you finish or become "
            "blocked, call task_update with the new status and then call team_message_send "
            "to notify the leader.\n"
            f"Current task context:\n{json.dumps(task_block, ensure_ascii=False, indent=2, default=str)}"
        )
