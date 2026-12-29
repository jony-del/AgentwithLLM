"""Background task inspection and crash-recovery resume."""

from __future__ import annotations

import json
from typing import Any

from agent_core.models import ToolResult, ToolRisk
from agent_core.permission_types import PermissionContext, PermissionMode, PermissionResult
from agent_core.session import SessionAwareMixin
from agent_core.tools.base import ConcurrencySpec, ResourceLock, Tool
from agent_core.tools.catalog import builtin_tool


@builtin_tool
class BackgroundResumeTool(SessionAwareMixin, Tool):
    name = "background_resume"
    description = (
        "Resume a lost background agent/teammate task after a host crash, re-running it "
        "with its recorded spawn arguments. Only records marked resumable can be resumed."
    )
    input_schema = {"type": "object", "properties": {"task_id": {"type": "string"}}, "required": ["task_id"]}
    risk = ToolRisk.WRITE

    def concurrency_spec(self, arguments: dict[str, object]) -> ConcurrencySpec:
        return ConcurrencySpec((ResourceLock("session", "background_registry", "write"),))

    async def check_permissions(self, arguments: dict[str, Any], context: PermissionContext) -> PermissionResult:
        if context.mode is PermissionMode.PLAN:
            return PermissionResult.deny("plan mode cannot resume background agents")
        if context.mode is PermissionMode.BYPASS:
            return PermissionResult.passthrough("resume may be resolved by bypass mode")
        return PermissionResult.ask(
            "resuming a lost background agent consumes external model capacity",
            classifier_approvable=True,
        )

    async def run(self, arguments: dict[str, object]) -> ToolResult:
        manager = self.session.background_tasks
        if manager is None:
            return ToolResult(self.name, "Background tasks are not available in this context.",
                              ok=False, metadata={"error_type": "Unavailable"})
        task_id = str(arguments.get("task_id", ""))
        try:
            old = manager.get(task_id)
        except KeyError:
            return ToolResult(self.name, f"Unknown background task: {task_id}", ok=False,
                              metadata={"error_type": "BadArgs"})
        factory = (
            self.session.subagent_result_factory
            if old.kind == "agent"
            else self.session.teammate_result_factory
        )
        if factory is None:
            return ToolResult(self.name, f"No spawn factory for {old.kind} tasks in this context.",
                              ok=False, metadata={"error_type": "Unavailable"})
        note = (
            "[recovery] The previous attempt at this task was interrupted by a host crash. "
            "Partial progress may exist in your transcript and workspace; verify current "
            "state before redoing or undoing anything.\n\n"
        )
        if old.kind == "teammate":
            store = self.session.team_store
            team_id = old.metadata.get("team_id")
            name = old.metadata.get("teammate")
            if store is not None and team_id and name:
                try:
                    await store.send_message(str(team_id), "leader", str(name),
                                             note + "Continue your assigned work.", kind="recovery")
                except Exception:  # noqa: BLE001 - the respawn itself is the recovery
                    pass
        try:
            record = await manager.resume_lost(
                task_id, factory, note_prefix=note if old.kind == "agent" else ""
            )
        except (KeyError, ValueError, RuntimeError) as exc:
            return ToolResult(self.name, str(exc), ok=False, metadata={"error_type": "BadArgs"})
        return ToolResult(self.name, f"Resumed lost task {task_id} as {record.id}.",
                          metadata={"resumed_from": task_id, "background_task_id": record.id,
                                    "state": record.state})



@builtin_tool
class BackgroundTasksTool(SessionAwareMixin, Tool):
    name = "background_tasks"
    description = "List background shell/agent/teammate handles, states and result metadata."
    input_schema = {"type": "object", "properties": {}}
    risk = ToolRisk.READ

    def concurrency_spec(self, arguments: dict[str, object]) -> ConcurrencySpec:
        return ConcurrencySpec(())

    async def run(self, arguments: dict[str, object]) -> ToolResult:
        manager = self.session.background_tasks
        records = manager.snapshots() if manager is not None else []
        for record in records:
            record.pop("result", None)
        return ToolResult(self.name, json.dumps(records, ensure_ascii=False))
