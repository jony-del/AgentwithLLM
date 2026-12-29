from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

from agent_core.models import Message, ToolCall, ToolResult
from agent_core.execution import ExecutionScope


@dataclass(slots=True)
class OutputLimitConfig:
    """Limits for :class:`MaxOutputPostHook`, configurable via the ``[output]`` toml table."""

    # Coding-agent sized: ordinary source/doc files (up to ~2000 lines, like Claude
    # Code's Read) return in full; only genuinely huge output spills to disk. Set
    # too low and the model loses the file content it just read.
    max_lines: int = 2000
    max_chars: int = 50000
    head_lines: int = 20
    tail_lines: int = 20
    spill: bool = True
    # When ``pointer`` is on (default), an oversized result is replaced in live context by
    # a structured preview pointer (head ``preview_chars`` + an on-disk path the model can
    # page back with ``read_text_file``) instead of the legacy head+tail truncation.
    # Set ``pointer=False`` to keep the byte-for-byte legacy behavior.
    preview_chars: int = 4000
    pointer: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "OutputLimitConfig":
        from agent_core.config import overlay_dataclass

        return overlay_dataclass(cls(), data)


# --- Hooks configuration (the ``[hooks]`` toml table) --------------------------
#
# Two sources feed the lifecycle ``HookPipeline`` (assembled in ``ReActAgent``):
#   * ``BuiltinHooksConfig`` toggles a handful of always-available in-process hooks
#     (``builtin_hooks.py``) — observation/steering that needs live objects.
#   * ``ExternalHookSpec`` declares a config-driven external hook (subprocess / HTTP /
#     re-prompt / verifier agent), wrapped by an adapter in ``hook_adapters.py`` so it
#     implements the same Protocols and folds in the same pipeline.


@dataclass(slots=True)
class BuiltinHooksConfig:
    """Per-hook on/off switches for the built-in programmatic lifecycle hooks.

    All three default on; they are observation/control only. Prompt-input validation is
    configured separately under :class:`PromptValidationConfig` (it carries thresholds, not
    just a toggle).
    """

    stop_completion: bool = True
    post_sampling_observer: bool = True
    compaction_logger: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "BuiltinHooksConfig":
        from agent_core.config import overlay_dataclass

        return overlay_dataclass(cls(), data)


@dataclass(slots=True)
class PromptValidationConfig:
    """Settings for the ``UserPromptSubmit`` prompt-input firewall (``PromptValidationHook``).

    A production input-validation seam at the prompt boundary, on by default. The firewall is
    provenance-based: framing tags are *trusted* only because they come from the framework's own
    injection path (``context.py``); the same tags appearing inside a user task are DATA. The
    deterministic rules in priority order:

    - empty / whitespace-only prompt → block.
    - prompt longer than ``max_chars`` → block (paste-bomb / context-overflow / cost guard;
      ``0`` disables the cap).
    - disallowed control chars (NUL / C0 except tab/newline/CR) → block, when
      ``reject_control_chars`` (corrupt/binary input).
    - reserved framing tags present → when ``neutralize_framing``, *neutralize rather than
      reject*: escape the tags, wrap the task in an untrusted-data envelope, and prepend a guard
      preamble. Never blocks (legitimate prompts — e.g. working on this repo — contain them).
    """

    enabled: bool = True
    max_chars: int = 100_000
    reject_control_chars: bool = True
    neutralize_framing: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "PromptValidationConfig":
        from agent_core.config import overlay_dataclass

        return overlay_dataclass(cls(), data)


@dataclass(slots=True)
class HookLimitsConfig:
    """Byte and shape limits applied at every external-hook boundary."""

    total_bytes: int = 256 * 1024
    output_bytes: int = 256 * 1024
    string_bytes: int = 64 * 1024
    max_depth: int = 12
    max_items: int = 100
    max_messages: int = 20
    message_chars: int = 2000

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "HookLimitsConfig":
        from agent_core.config import overlay_dataclass

        config = overlay_dataclass(cls(), data)
        config.total_bytes = max(1024, int(config.total_bytes))
        config.output_bytes = max(1024, int(config.output_bytes))
        config.string_bytes = max(64, min(int(config.string_bytes), config.total_bytes))
        config.max_depth = max(1, min(64, int(config.max_depth)))
        config.max_items = max(1, min(10_000, int(config.max_items)))
        config.max_messages = max(0, min(1000, int(config.max_messages)))
        config.message_chars = max(1, int(config.message_chars))
        return config


@dataclass(slots=True)
class ExternalHookSpec:
    """One config-driven external hook entry from ``[[hooks.external]]``.

    ``event`` names the :class:`HookEvent` it attaches to; ``type`` is one of
    ``command`` / ``http`` / ``prompt`` / ``agent``. ``matcher`` only applies to the
    compaction events (matched against the ``trigger``: ``auto`` / ``reactive``). The
    remaining fields are type-specific; an adapter reads what it needs and ignores the
    rest. Unparseable/incomplete advisory specs are dropped at load time; explicit
    gates raise a configuration error so a required check cannot silently disappear.

    ``fail_mode`` decides what happens when the hook ITSELF fails (timeout, crash,
    network error): ``"open"`` (default) degrades to allow — right for observational
    hooks; ``"closed"`` treats the failure as a block decision — required when the hook
    is a security gate, so a crashed gate does not silently swing open. Legacy prompt/
    agent hooks stay advisory. ``decision_mode="gate"`` requires structured decisions
    and always fails closed on invalid/missing results, regardless of fail_mode.
    """

    event: str
    type: str
    matcher: str | None = None
    # JSON hook metadata calls this field ``if``.  The loader maps it to this
    # Python-safe name and evaluates it with the existing permission-rule parser.
    condition: str | None = None
    command: str | None = None
    # Framework-produced argv for sandboxed plugin hooks. Repo/user TOML does not
    # populate this field; it avoids re-parsing a wrapped command through a host shell.
    command_argv: list[str] | None = None
    url: str | None = None
    prompt: str | None = None
    model: str | None = None
    headers: dict[str, str] | None = None
    env: dict[str, str] | None = None
    timeout: float = 30.0
    fail_mode: str = "open"
    decision_mode: str = "advisory"

    def __post_init__(self) -> None:
        if self.decision_mode not in {"advisory", "gate"}:
            raise ValueError("hook decision_mode must be advisory or gate")
        if self.decision_mode == "gate" and self.event not in {
            "Stop", "UserPromptSubmit", "PreCompact", "PreToolUse", "PostToolUse"
        }:
            raise ValueError("gate hooks require a supported control event")
        if self.decision_mode == "gate" and self.type in {"prompt", "agent"} and not self.prompt:
            raise ValueError("gate hook requires prompt")


@dataclass(slots=True)
class HooksConfig:
    """Resolved ``[hooks]`` table: master switch + builtin toggles + external specs."""

    enabled: bool = True
    builtin: BuiltinHooksConfig = field(default_factory=BuiltinHooksConfig)
    prompt_validation: PromptValidationConfig = field(default_factory=PromptValidationConfig)
    limits: HookLimitsConfig = field(default_factory=HookLimitsConfig)
    external: list[ExternalHookSpec] = field(default_factory=list)


@dataclass(slots=True)
class HookResult:
    allowed: bool = True
    reason: str | None = None
    tool_call: ToolCall | None = None
    metadata: dict[str, object] = field(default_factory=dict)


class PreToolHook(Protocol):
    def before_tool(self, tool_call: ToolCall) -> HookResult:
        ...


class PostToolHook(Protocol):
    def after_tool(self, tool_call: ToolCall, result: ToolResult) -> ToolResult:
        ...


# --- Lifecycle (non-tool) hooks ------------------------------------------------
#
# The two Protocols above gate a single tool call inside the executor and run
# *synchronously* there (the executor offloads blocking tool work to threads, so
# the hooks stay sync). The lifecycle hooks below fire at loop-level boundaries in
# ``ReActAgent.run`` and are therefore ``async`` — they may do real work (call a
# model, run a verifier) without blocking the loop's thread. This mirrors the
# reference's richer hook surface (UserPromptSubmit / PostSampling / PreCompact /
# PostCompact / Stop) while staying programmatic (constructor-injected callables)
# rather than the reference's settings.json external-process machinery.


class HookEvent(str, Enum):
    USER_PROMPT_SUBMIT = "UserPromptSubmit"
    PRE_TOOL_USE = "PreToolUse"
    POST_TOOL_USE = "PostToolUse"
    POST_SAMPLING = "PostSampling"
    PRE_COMPACT = "PreCompact"
    POST_COMPACT = "PostCompact"
    STOP = "Stop"
    # Observational events (C5): awaited but fail-open, never alter control flow.
    SESSION_START = "SessionStart"
    SESSION_END = "SessionEnd"
    SUBAGENT_START = "SubagentStart"
    SUBAGENT_STOP = "SubagentStop"
    POST_TOOL_USE_FAILURE = "PostToolUseFailure"
    # Control-path event (R1): programmatic approval of an "ask" permission decision.
    PERMISSION_REQUEST = "PermissionRequest"
    # Additional observational events (wired in v2): awaited, fail-open.
    NOTIFICATION = "Notification"
    TASK_CREATED = "TaskCreated"
    TASK_COMPLETED = "TaskCompleted"
    FILE_CHANGED = "FileChanged"
    WORKTREE_CREATE = "WorktreeCreate"
    WORKTREE_REMOVE = "WorktreeRemove"


@dataclass(slots=True)
class HookContext:
    """Input handed to a lifecycle hook.

    One context shape with optional, event-specific fields (mirroring the
    reference's per-event input objects without a class explosion). ``messages`` is
    the live conversation at the firing point; hooks must treat it as read-only —
    the loop owns mutation. Event-specific payload:

    - ``prompt`` — UserPromptSubmit: the submitted task text.
    - ``trigger`` — Pre/PostCompact: ``"auto"`` (proactive gate) or ``"reactive"``
      (post-overflow 413 recovery).
    - ``summary`` — PostCompact: the new summary text, when a prefix fold produced one.
    - ``last_assistant_message`` — PostSampling / Stop: the latest assistant text.
    - ``stop_hook_active`` — Stop: True once a stop hook has already blocked the stop
      at least once this run, so a hook can avoid blocking forever (parity with the
      reference's ``stop_hook_active``).
    - ``detail`` — the observational events' payload, keys per event:
      SessionStart/SessionEnd carry run/agent identity (``run_id``, ``agent_name``,
      ``parent_run_id``, and ``reason`` on End); SubagentStart/SubagentStop carry the
      spawn shape (``kind``, ``preset``, ``model``, ``depth``, plus ``ok``/``duration``
      on Stop); PostToolUseFailure carries ``tool``, ``error_type`` and a truncated
      ``content``.
    """

    event: HookEvent
    messages: list[Message]
    session_id: str | None = None
    prompt: str | None = None
    trigger: str | None = None
    summary: str | None = None
    last_assistant_message: str | None = None
    stop_hook_active: bool = False
    detail: dict[str, object] | None = None
    execution_scope: ExecutionScope | None = None


@dataclass(slots=True)
class HookOutcome:
    """Result of a lifecycle hook.

    ``block`` is the single decision flag; its meaning is event-specific (parity with
    the reference, where ``decision: 'block'`` / ``continue: false`` mean different
    things per event):

    - UserPromptSubmit: block the prompt — abort the run before the first model call.
    - PreCompact: block compaction — skip the fold this turn (ignored on the forced
      ``reactive`` recovery path, where compaction is mandatory).
    - Stop: block the *stop* — force the loop to keep running instead of returning the
      final answer (the "可阻断/可续跑" continuation behavior). Bounded by
      ``config.max_stop_blocks`` so it can't loop forever.

    ``additional_context`` is text injected into the conversation (as a framed
    ``<system-reminder>``) so a hook can steer the next turn — the continuation
    directive for a blocked Stop, or extra grounding for a submitted prompt. ``reason``
    is the human-readable explanation surfaced in logs and the injected message.

    ``transformed_prompt`` is UserPromptSubmit-only: when set (and the prompt is not
    blocked), it replaces the model-facing task text. The loop persists and sends the
    transformed version, so a hook can neutralize untrusted framing in the user's input
    before the first model call. Ignored on every other event.

    ``decision`` is PermissionRequest-only: ``"allow"`` approves the asked-about tool
    call, ``"deny"`` refuses it, ``None`` expresses no opinion (the normal ask path —
    interactive prompt, or headless denial — proceeds). Any deny among the fired hooks
    wins over any allow (fail-closed folding). Ignored on every other event.
    """

    block: bool = False
    additional_context: str | None = None
    reason: str | None = None
    transformed_prompt: str | None = None
    decision: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)


class UserPromptSubmitHook(Protocol):
    async def on_user_prompt(self, ctx: HookContext) -> HookOutcome:
        ...


class PostSamplingHook(Protocol):
    async def after_sampling(self, ctx: HookContext) -> None:
        ...


class PreCompactHook(Protocol):
    async def before_compact(self, ctx: HookContext) -> HookOutcome:
        ...


class PostCompactHook(Protocol):
    async def after_compact(self, ctx: HookContext) -> HookOutcome:
        ...


class StopHook(Protocol):
    async def on_stop(self, ctx: HookContext) -> HookOutcome:
        ...


# Observational protocols (C5): return nothing, may not block. The host decides the
# session boundary — ``ReActAgent`` fires SessionStart on its first run() and exposes
# ``fire_session_end()`` for the embedding host (the CLI calls it at run/chat exit).


class SessionStartHook(Protocol):
    async def on_session_start(self, ctx: HookContext) -> None:
        ...


class SessionEndHook(Protocol):
    async def on_session_end(self, ctx: HookContext) -> None:
        ...


class SubagentStartHook(Protocol):
    async def on_subagent_start(self, ctx: HookContext) -> None:
        ...


class SubagentStopHook(Protocol):
    async def on_subagent_stop(self, ctx: HookContext) -> None:
        ...


class NotificationHook(Protocol):
    async def on_notification(self, ctx: HookContext) -> None:
        ...


class TaskCreatedHook(Protocol):
    async def on_task_created(self, ctx: HookContext) -> None:
        ...


class TaskCompletedHook(Protocol):
    async def on_task_completed(self, ctx: HookContext) -> None:
        ...


class FileChangedHook(Protocol):
    async def on_file_changed(self, ctx: HookContext) -> None:
        ...


class WorktreeCreateHook(Protocol):
    async def on_worktree_create(self, ctx: HookContext) -> None:
        ...


class WorktreeRemoveHook(Protocol):
    async def on_worktree_remove(self, ctx: HookContext) -> None:
        ...


class PostToolUseFailureHook(Protocol):
    async def on_tool_failure(self, ctx: HookContext) -> None:
        ...


class PermissionRequestHook(Protocol):
    """Programmatic approval seam (R1): fires when the pipeline reached an *ask*.

    The headless outlet for ask decisions — without it, unattended asks collapse to
    denial. ``ctx.detail`` carries ``tool``/``risk`` plus a bounded ``arguments``
    projection. Control path: the runner folds fail-closed (any deny wins), and a
    hook that cannot run must not open the gate (external command/http adapters on
    this event default to ``fail_mode = "closed"``).
    """

    async def on_permission_request(self, ctx: HookContext) -> HookOutcome:
        ...


class HookPipeline:
    def __init__(
        self,
        pre_hooks: list[PreToolHook] | None = None,
        post_hooks: list[PostToolHook] | None = None,
        *,
        user_prompt_hooks: list[UserPromptSubmitHook] | None = None,
        post_sampling_hooks: list[PostSamplingHook] | None = None,
        pre_compact_hooks: list[PreCompactHook] | None = None,
        post_compact_hooks: list[PostCompactHook] | None = None,
        stop_hooks: list[StopHook] | None = None,
        session_start_hooks: list[SessionStartHook] | None = None,
        session_end_hooks: list[SessionEndHook] | None = None,
        subagent_start_hooks: list[SubagentStartHook] | None = None,
        subagent_stop_hooks: list[SubagentStopHook] | None = None,
        tool_failure_hooks: list[PostToolUseFailureHook] | None = None,
        permission_request_hooks: list[PermissionRequestHook] | None = None,
        notification_hooks: list[NotificationHook] | None = None,
        task_created_hooks: list[TaskCreatedHook] | None = None,
        task_completed_hooks: list[TaskCompletedHook] | None = None,
        file_changed_hooks: list[FileChangedHook] | None = None,
        worktree_create_hooks: list[WorktreeCreateHook] | None = None,
        worktree_remove_hooks: list[WorktreeRemoveHook] | None = None,
        external_pre_tool_hooks: list[Any] | None = None,
        external_post_tool_hooks: list[Any] | None = None,
        unhandled_hooks: list[Any] | None = None,
    ) -> None:
        self.pre_hooks = pre_hooks or []
        self.post_hooks = post_hooks or []
        self.user_prompt_hooks = user_prompt_hooks or []
        self.post_sampling_hooks = post_sampling_hooks or []
        self.pre_compact_hooks = pre_compact_hooks or []
        self.post_compact_hooks = post_compact_hooks or []
        self.stop_hooks = stop_hooks or []
        self.session_start_hooks = session_start_hooks or []
        self.session_end_hooks = session_end_hooks or []
        self.subagent_start_hooks = subagent_start_hooks or []
        self.subagent_stop_hooks = subagent_stop_hooks or []
        self.tool_failure_hooks = tool_failure_hooks or []
        self.permission_request_hooks = permission_request_hooks or []
        self.notification_hooks = notification_hooks or []
        self.task_created_hooks = task_created_hooks or []
        self.task_completed_hooks = task_completed_hooks or []
        self.file_changed_hooks = file_changed_hooks or []
        self.worktree_create_hooks = worktree_create_hooks or []
        self.worktree_remove_hooks = worktree_remove_hooks or []
        self.external_pre_tool_hooks = external_pre_tool_hooks or []
        self.external_post_tool_hooks = external_post_tool_hooks or []
        self.unhandled_hooks = unhandled_hooks or []

    def run_pre(self, tool_call: ToolCall) -> tuple[ToolCall, list[HookResult]]:
        current = tool_call
        results: list[HookResult] = []
        for hook in self.pre_hooks:
            result = hook.before_tool(current)
            results.append(result)
            if not result.allowed:
                return current, results
            if result.tool_call:
                current = result.tool_call
        return current, results

    def run_post(self, tool_call: ToolCall, result: ToolResult) -> ToolResult:
        current = result
        for hook in self.post_hooks:
            current = hook.after_tool(tool_call, current)
        return current

    async def run_external_pre_tool(self, ctx: HookContext) -> HookOutcome:
        seen: list[HookOutcome] = []
        for hook in self.external_pre_tool_hooks:
            outcome = await hook.on_pre_tool(ctx)
            if outcome is None:
                continue
            seen.append(outcome)
            if outcome.block or outcome.decision == "deny":
                return self._fold(seen, outcome)
        return self._fold(seen, None)

    async def run_external_post_tool(self, ctx: HookContext) -> HookOutcome:
        seen: list[HookOutcome] = []
        for hook in self.external_post_tool_hooks:
            outcome = await hook.on_post_tool(ctx)
            if outcome is not None:
                seen.append(outcome)
        return self._fold(seen, None)

    # --- Lifecycle runners -----------------------------------------------------
    #
    # Each "decision" runner (user-prompt, compact, stop) folds the hooks in order:
    # it accumulates every hook's ``additional_context`` and short-circuits on the
    # first ``block=True`` (returning that hook's reason plus the context gathered so
    # far). The post-sampling runner is fire-each, return-nothing (observational).

    @staticmethod
    def _fold(outcomes: list[HookOutcome], blocked: HookOutcome | None) -> HookOutcome:
        contexts = [o.additional_context for o in outcomes if o.additional_context]
        joined = "\n".join(contexts) if contexts else None
        # Last hook to rewrite the prompt wins (UserPromptSubmit only); carried on both paths.
        transformed = next(
            (o.transformed_prompt for o in reversed(outcomes) if o.transformed_prompt is not None),
            None,
        )
        if blocked is not None:
            return HookOutcome(
                block=True,
                additional_context=blocked.additional_context or joined,
                reason=blocked.reason,
                transformed_prompt=transformed,
                metadata=blocked.metadata,
            )
        merged_meta: dict[str, object] = {}
        for o in outcomes:
            if o.metadata:
                merged_meta.update(o.metadata)
        return HookOutcome(
            block=False,
            additional_context=joined,
            transformed_prompt=transformed,
            metadata=merged_meta,
        )

    async def run_user_prompt(self, ctx: HookContext) -> HookOutcome:
        seen: list[HookOutcome] = []
        for hook in self.user_prompt_hooks:
            outcome = await hook.on_user_prompt(ctx)
            if outcome is None:
                continue
            seen.append(outcome)
            if outcome.transformed_prompt is not None:
                # Every later hook inspects the canonical output of the earlier hook,
                # never the raw pre-firewall submission.
                ctx.prompt = outcome.transformed_prompt
            if outcome.block:
                return self._fold(seen, outcome)
        return self._fold(seen, None)

    async def run_pre_compact(self, ctx: HookContext) -> HookOutcome:
        seen: list[HookOutcome] = []
        for hook in self.pre_compact_hooks:
            outcome = await hook.before_compact(ctx)
            if outcome is None:
                continue
            seen.append(outcome)
            if outcome.block:
                return self._fold(seen, outcome)
        return self._fold(seen, None)

    async def run_post_compact(self, ctx: HookContext) -> HookOutcome:
        seen: list[HookOutcome] = []
        for hook in self.post_compact_hooks:
            outcome = await hook.after_compact(ctx)
            if outcome is None:
                continue
            seen.append(outcome)
        return self._fold(seen, None)

    async def run_stop(self, ctx: HookContext) -> HookOutcome:
        seen: list[HookOutcome] = []
        for hook in self.stop_hooks:
            outcome = await hook.on_stop(ctx)
            if outcome is None:
                continue
            seen.append(outcome)
            if outcome.block:
                return self._fold(seen, outcome)
        return self._fold(seen, None)

    async def run_post_sampling(self, ctx: HookContext) -> None:
        for hook in self.post_sampling_hooks:
            await hook.after_sampling(ctx)

    # Observational runners: fire each hook in order, return nothing. Callers wrap
    # them fail-open (an observer crash is logged, never surfaced as control flow).

    async def run_session_start(self, ctx: HookContext) -> None:
        for hook in self.session_start_hooks:
            await hook.on_session_start(ctx)

    async def run_session_end(self, ctx: HookContext) -> None:
        for hook in self.session_end_hooks:
            await hook.on_session_end(ctx)

    async def run_subagent_start(self, ctx: HookContext) -> None:
        for hook in self.subagent_start_hooks:
            await hook.on_subagent_start(ctx)

    async def run_subagent_stop(self, ctx: HookContext) -> None:
        for hook in self.subagent_stop_hooks:
            await hook.on_subagent_stop(ctx)

    async def run_notification(self, ctx: HookContext) -> None:
        for hook in self.notification_hooks:
            await hook.on_notification(ctx)

    async def run_task_created(self, ctx: HookContext) -> None:
        for hook in self.task_created_hooks:
            await hook.on_task_created(ctx)

    async def run_task_completed(self, ctx: HookContext) -> None:
        for hook in self.task_completed_hooks:
            await hook.on_task_completed(ctx)

    async def run_file_changed(self, ctx: HookContext) -> None:
        for hook in self.file_changed_hooks:
            await hook.on_file_changed(ctx)

    async def run_worktree_create(self, ctx: HookContext) -> None:
        for hook in self.worktree_create_hooks:
            await hook.on_worktree_create(ctx)

    async def run_worktree_remove(self, ctx: HookContext) -> None:
        for hook in self.worktree_remove_hooks:
            await hook.on_worktree_remove(ctx)

    async def run_tool_failure(self, ctx: HookContext) -> None:
        for hook in self.tool_failure_hooks:
            await hook.on_tool_failure(ctx)

    async def run_permission_request(self, ctx: HookContext) -> HookOutcome:
        """Fold PermissionRequest hooks fail-closed: any deny wins immediately;
        otherwise the first allow wins; otherwise no opinion (empty outcome)."""
        allow: HookOutcome | None = None
        for hook in self.permission_request_hooks:
            outcome = await hook.on_permission_request(ctx)
            if outcome is None:
                continue
            if outcome.decision == "deny" or outcome.block:
                return HookOutcome(
                    block=True, decision="deny", reason=outcome.reason, metadata=outcome.metadata
                )
            if outcome.decision == "allow" and allow is None:
                allow = outcome
        return allow or HookOutcome()


class MaxOutputPostHook:
    """Truncate oversized tool output, spilling the full text to disk.

    A single tool call (e.g. a noisy shell command) can emit thousands of lines.
    Feeding all of that back to the model wastes context and money, so when the
    output exceeds a **line** budget (or, as a fallback for pathological single-line
    output, a **char** budget) the full, untouched text is written to a file and the
    live-context result is shrunk.

    Two shrink modes:

    - ``pointer=True`` (default): replace the result with a structured ``<tool_output_ref>``
      preview — the head ``preview_chars`` of the output plus the on-disk path and an
      explicit instruction to page the rest back with ``read_text_file``. This is the
      Open-ClaudeCode ``toolResultStorage`` shape: a small, machine-recognizable pointer
      (metadata ``tool_result_ref``/``spilled``) instead of a wall of truncated text.
    - ``pointer=False``: the legacy behavior — keep head+tail, note how much was dropped,
      and append the spill path. Kept as a byte-for-byte regression escape hatch.

    The decision is frozen at execution time: this hook runs once per tool result (in the
    executor's ``run_post``) *before* the result becomes a ``Message``, and the compaction
    pipeline never re-runs it — so a spilled result is not rewritten on later turns and the
    prompt-cache prefix stays stable. The ``spilled`` metadata guard makes that idempotence
    explicit against accidental double-invocation.
    """

    #: Tools whose output is never spilled/pointer-ised. ``read_text_file`` is the
    #: designated pager, so truncating its result into a pointer that points back at
    #: itself would be circular — exempt it so paging always returns real content.
    DEFAULT_EXEMPT_TOOLS = frozenset({"read_text_file"})

    def __init__(
        self,
        max_lines: int = 2000,
        max_chars: int = 50000,
        head_lines: int | None = None,
        tail_lines: int | None = None,
        spill_dir: str | Path = "runs/outputs",
        spill: bool = True,
        preview_chars: int = 4000,
        pointer: bool = True,
        exempt_tools: frozenset[str] | None = None,
    ) -> None:
        self.max_lines = max_lines
        self.max_chars = max_chars
        # Keep head+tail comfortably below the threshold so crossing it is a real
        # reduction, not a near-no-op at the boundary.
        self.head_lines = head_lines if head_lines is not None else max(1, max_lines // 5)
        self.tail_lines = tail_lines if tail_lines is not None else max(1, max_lines // 5)
        self.spill_dir = Path(spill_dir)
        self.spill = spill
        self.preview_chars = preview_chars
        self.pointer = pointer
        self.exempt_tools = self.DEFAULT_EXEMPT_TOOLS if exempt_tools is None else exempt_tools

    @classmethod
    def from_config(cls, config: OutputLimitConfig, spill_dir: str | Path) -> "MaxOutputPostHook":
        return cls(
            max_lines=config.max_lines,
            max_chars=config.max_chars,
            head_lines=config.head_lines,
            tail_lines=config.tail_lines,
            spill_dir=spill_dir,
            spill=config.spill,
            preview_chars=config.preview_chars,
            pointer=config.pointer,
        )

    def after_tool(self, tool_call: ToolCall, result: ToolResult) -> ToolResult:
        # Freeze guard: an already-spilled result is never reprocessed (idempotent),
        # so re-invocation can't churn a frozen message and break the cache prefix.
        if result.metadata.get("spilled"):
            return result
        # The dedicated pager self-limits and supports offset/limit; never spill it,
        # or paging a large file would just hand back another pointer (circular).
        if tool_call.name in self.exempt_tools:
            return result

        content = result.content
        lines = content.splitlines()
        over_lines = len(lines) > self.max_lines
        over_chars = len(content) > self.max_chars
        if not (over_lines or over_chars):
            return result

        spill_path = self._spill(tool_call, content) if self.spill else None

        metadata: dict[str, object] = {
            **result.metadata,
            "post_hook": "max_output",
            "original_lines": len(lines),
            "original_chars": len(content),
            "full_output_path": str(spill_path) if spill_path is not None else None,
        }

        if self.pointer:
            body = self._build_pointer(spill_path, content, len(lines))
            metadata["spilled"] = True
            metadata["preview_chars"] = self.preview_chars
            metadata["tool_result_ref"] = str(spill_path) if spill_path is not None else None
        else:
            body = self._truncate_lines(lines) if over_lines else content
            body = self._truncate_chars(body)
            if spill_path is not None:
                body = (
                    f"{body}\n[full output saved to {spill_path} — "
                    f"{len(lines)} lines, {len(content)} chars]"
                )

        return ToolResult(name=result.name, ok=result.ok, content=body, metadata=metadata)

    def _build_pointer(self, spill_path: Path | None, content: str, original_lines: int) -> str:
        """Render the structured preview pointer that replaces an oversized result.

        The preview is the **head** of the output (``preview_chars``); the tail is not
        kept inline — the model pages it back from ``spill_path`` via ``read_text_file``
        when it needs it. Framed in ``<tool_output_ref>`` delimiters so preview text that
        looks like instructions can't hijack the turn.
        """
        original_chars = len(content)
        preview = content[: self.preview_chars]
        omitted = original_chars - len(preview)
        out = ["<tool_output_ref>"]
        if spill_path is not None:
            out.append(
                f"[truncated tool output — {original_lines} lines / {original_chars} chars; "
                f"full output at {spill_path}]"
            )
        else:
            out.append(
                f"[truncated tool output — {original_lines} lines / {original_chars} chars; "
                "full output not saved (spill disabled)]"
            )
        out.append(f"Preview (first ~{self.preview_chars} chars):")
        out.append(preview)
        if omitted > 0:
            out.append(f"…[omitted {omitted} chars]")
        if spill_path is not None:
            out.append(
                "To read the full output (including the tail), use "
                f'read_text_file("{spill_path}") with offset/limit to page through it.'
            )
        out.append("</tool_output_ref>")
        return "\n".join(out)

    def _truncate_lines(self, lines: list[str]) -> str:
        omitted = len(lines) - self.head_lines - self.tail_lines
        if omitted <= 0:
            return "\n".join(lines)
        head = lines[: self.head_lines]
        tail = lines[len(lines) - self.tail_lines :]
        return "\n".join([*head, f"[... omitted {omitted} lines ...]", *tail])

    def _truncate_chars(self, text: str) -> str:
        if len(text) <= self.max_chars:
            return text
        half = self.max_chars // 2
        omitted = len(text) - 2 * half
        return f"{text[:half]}\n[... omitted {omitted} characters ...]\n{text[-half:]}"

    def _spill(self, tool_call: ToolCall, content: str) -> Path:
        self.spill_dir.mkdir(parents=True, exist_ok=True)
        raw_name = getattr(tool_call, "name", "") or "tool"
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in raw_name)[:40]
        path = self.spill_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{safe}-{uuid.uuid4().hex[:8]}.txt"
        path.write_text(content, encoding="utf-8")
        return path

