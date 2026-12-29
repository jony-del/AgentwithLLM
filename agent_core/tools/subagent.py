"""Sub-agent dispatch — the Task/Explore-style fan-out tool.

``dispatch_agent`` hands a self-contained sub-task to a fresh ``ReActAgent`` with a clean
context and a narrowed tool set, returning only its final answer. This keeps the main
agent's context lean while still letting it delegate open-ended investigations.

The actual child is built by ``SessionContext.subagent_factory`` (injected by
``ReActAgent`` as a closure), so this tool never imports the agent class — no import
cycle. Recursion is prevented two ways: the child never receives this tool, and a depth
ceiling on the session is enforced by the factory.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from typing import Any, cast

from agent_core.models import ToolRisk, ToolResult
from agent_core.background_tasks import AgentTaskOutcome
from agent_core.permission_types import (
    DecisionSource,
    PermissionContext,
    PermissionMode,
    PermissionResult,
)
from agent_core.session import SessionAwareMixin
from agent_core.tools.base import ConcurrencySpec, LockMode, ResourceLock, Tool
from agent_core.tools.catalog import builtin_tool

_PRESETS = {"read_only", "full"}


@builtin_tool
class DispatchAgentTool(SessionAwareMixin, Tool):
    name = "dispatch_agent"
    description = (
        "Delegate a self-contained sub-task to a fresh sub-agent that has its own clean "
        "context and returns a concise result. Ideal for open-ended investigation (e.g. "
        "'find everywhere X is configured and summarise') so the main context stays focused. "
        "tool_preset 'read_only' (default) gives the child read/search tools only; 'full' also "
        "allows file writes. The child cannot itself dispatch sub-agents."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "task": {"type": "string", "description": "A complete, standalone description of the sub-task."},
            "run_in_background": {"type": "boolean", "description": "Return a handle immediately; completion is notified automatically."},
            "tool_preset": {
                "type": "string",
                "enum": ["read_only", "full"],
                "description": "Capability level for the child (default read_only).",
            },
            "model": {
                "type": "string",
                "description": (
                    "Optional model for the child (e.g. claude-haiku-4-5-..., "
                    "claude-sonnet-4-6, claude-opus-4-8). Omit to inherit the parent's "
                    "model. Each dispatch chooses independently, so cheaper sub-tasks can "
                    "run a smaller model."
                ),
            },
            "isolation": {
                "type": "string", "enum": ["shared", "worktree"],
                "description": "shared uses the current workspace; worktree creates an isolated Git worktree.",
            },
            "agent_name": {
                "type": "string",
                "description": "Stable safe name for an agent that is allowed independent memory.",
            },
            "memory": {
                "type": "string",
                "enum": ["none", "user", "project", "local"],
                "description": "Named-agent memory scope. Anonymous dispatch must use none.",
            },
        },
        "required": ["task"],
    }
    risk = ToolRisk.WRITE

    async def check_permissions(
        self, arguments: dict[str, Any], context: PermissionContext
    ) -> PermissionResult:
        preset = str(arguments.get("tool_preset", "read_only"))
        if context.mode is PermissionMode.PLAN and preset == "full":
            return PermissionResult.deny(
                "plan mode cannot spawn a child with workspace write capability",
                decision_source=DecisionSource.CENTRAL_SAFETY,
            )
        allow_rule = context.rules.allow_match(self.name, arguments) if context.rules is not None else None
        if allow_rule is not None:
            return PermissionResult.allow(
                "sub-agent dispatch allowed by rule",
                decision_source=DecisionSource.RULE,
                matched_rule=allow_rule,
            )
        if self.name in context.session_authorizations.tool_names:
            return PermissionResult.allow("sub-agent dispatch allowed for this session", decision_source=DecisionSource.RULE)
        if context.mode is PermissionMode.BYPASS:
            return PermissionResult.passthrough("dispatch may be resolved by bypass mode")
        return PermissionResult.ask(
            "sub-agent dispatch consumes external model capacity and needs review",
            classifier_approvable=context.mode is not PermissionMode.PLAN,
            metadata={"preset": preset},
        )

    def concurrency_spec(self, arguments: dict[str, object]) -> ConcurrencySpec:
        preset = str(arguments.get("tool_preset", "read_only"))
        if preset not in _PRESETS:
            preset = "read_only"
        mode: LockMode = "write" if preset == "full" and arguments.get("isolation") != "worktree" else "read"
        return ConcurrencySpec((ResourceLock("fs", str(self.session.workspace.resolve()), mode, subtree=True),))

    async def run(self, arguments: dict[str, object]) -> ToolResult:
        """Spawn the child on the current event loop so siblings' API calls overlap."""
        task = str(arguments.get("task", "")).strip()
        if not task:
            return ToolResult(self.name, "task must not be empty", ok=False, metadata={"error_type": "BadArgs"})
        preset = str(arguments.get("tool_preset", "read_only"))
        if preset not in _PRESETS:
            preset = "read_only"
        model = str(arguments.get("model", "")).strip() or None
        isolation = str(arguments.get("isolation", "shared"))
        if isolation not in {"shared", "worktree"}:
            isolation = "shared"
        agent_name = str(arguments.get("agent_name", "")).strip() or None
        memory = str(arguments.get("memory", "none"))
        if memory not in {"none", "user", "project", "local"}:
            memory = "none"
        if agent_name is None:
            memory = "none"

        factory = self.session.subagent_factory
        if factory is None:
            return ToolResult(
                self.name,
                "Sub-agents are not available in this context.",
                ok=False,
                metadata={"error_type": "Unavailable"},
            )
        try:
            parameters = inspect.signature(factory).parameters
            factory_call = cast(Callable[..., Awaitable[str]], factory)
            args = ((task, preset, model, isolation, agent_name, memory) if len(parameters) >= 6
                    else (task, preset, model, isolation) if len(parameters) >= 4 else (task, preset, model))
            manager = self.session.background_tasks
            if manager is not None and manager.config.enabled:
                async def operation() -> AgentTaskOutcome | str:
                    structured = self.session.subagent_result_factory
                    if structured is not None and getattr(structured, "__wrapped__", factory) != factory:
                        structured = None  # Respect an embedder's replacement legacy factory.
                    return await (structured(*args) if structured is not None else factory_call(*args))

                record = await manager.start_agent("agent", task, operation,
                    background=bool(arguments.get("run_in_background", False)),
                    metadata={"preset": preset, "model": model, "isolation": isolation,
                              "agent_name": agent_name, "memory": memory,
                              "spawn_args": [task, preset, model, isolation, agent_name, memory]})
                released = await manager.await_agent(record, self.session.should_background)
                return ToolResult(self.name, f"Background agent {record.id} is running; completion will be notified."
                    if released else record.result, ok=released or record.state == "completed",
                    metadata={**record.metadata, "background_task_id": record.id, "state": record.state})
            answer = await factory_call(*args)
        except Exception as exc:  # noqa: BLE001 - a child failure must not crash the parent run
            return ToolResult(self.name, f"Sub-agent error: {type(exc).__name__}: {exc}", ok=False)
        return ToolResult(
            self.name,
            answer,
            metadata={
                "preset": preset,
                "model": model,
                "isolation": isolation,
                "agent_name": agent_name,
                "memory": memory,
            },
        )
