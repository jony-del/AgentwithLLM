"""Background agent/teammate crash recovery: lost -> resumable -> resumed."""

from __future__ import annotations

import asyncio
from pathlib import Path

from agent_core.background_store import BackgroundTaskStore
from agent_core.background_tasks import AgentTaskOutcome, BackgroundTaskManager
from agent_core.execution import ExecutionScope, execution_scope_context
from agent_core.process_supervisor import ProcessSupervisor
from agent_core.session import SessionContext
from agent_core.tool_config import BackgroundTaskConfig, ShellToolConfig
from agent_core.tools.background import BackgroundResumeTool
from agent_core.tools.transaction import JournalStorage


def _setup(tmp_path: Path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    scope = ExecutionScope.for_workspace(workspace)
    supervisor = ProcessSupervisor(ShellToolConfig(stall_watchdog_enabled=False), tmp_path / "processes")
    store = BackgroundTaskStore(JournalStorage.local(tmp_path / "state", workspace=workspace))
    manager = BackgroundTaskManager(BackgroundTaskConfig(), supervisor, store=store)
    return scope, manager, supervisor, store


async def _never_finishes() -> None:
    await asyncio.Event().wait()


async def test_lost_agent_task_is_resumable_and_restarts(tmp_path: Path) -> None:
    scope, manager, _supervisor, store = _setup(tmp_path)
    with execution_scope_context(scope):
        record = await manager.start_agent(
            "agent",
            "investigate flaky test",
            _never_finishes,
            background=True,
            metadata={"spawn_args": ["investigate flaky test", "read_only", None, "shared", None, "none"]},
        )
        assert record.state == "running"

    # Simulate a host crash: a fresh manager rebuilt from the durable store.
    scope2 = ExecutionScope.for_workspace(scope.workspace)
    manager2 = BackgroundTaskManager(BackgroundTaskConfig(), manager.supervisor, store=store)
    restored = manager2.get(record.id)
    assert restored.state == "lost"
    assert restored.metadata["resumable"] is True

    calls: list[str] = []

    async def spawn(task, preset, model, isolation, agent_name, memory):
        calls.append(task)
        return AgentTaskOutcome("done", status="completed")

    with execution_scope_context(scope2):
        resumed = await manager2.resume_lost(record.id, spawn, note_prefix="[recovery] ")
        await resumed.worker
    assert resumed.state == "completed"
    assert restored.metadata["resumed_by"] == resumed.id
    assert calls == ["[recovery] investigate flaky test"]
    await scope.close()
    await scope2.close()


async def test_resume_rejects_non_lost_or_unresumable(tmp_path: Path) -> None:
    scope, manager, _supervisor, store = _setup(tmp_path)

    async def quick():
        return AgentTaskOutcome("ok", status="completed")

    with execution_scope_context(scope):
        # No spawn_args recorded -> not resumable even once lost.
        record = await manager.start_agent("agent", "quick task", quick, background=True)
        await record.worker
    manager2 = BackgroundTaskManager(BackgroundTaskConfig(), manager.supervisor, store=store)

    async def spawn(*args):
        return AgentTaskOutcome("x", status="completed")

    # Completed tasks cannot be resumed.
    try:
        await manager2.resume_lost(record.id, spawn)
        raise AssertionError("resume of a completed task must fail")
    except ValueError:
        pass
    await scope.close()


async def test_background_resume_tool_end_to_end(tmp_path: Path) -> None:
    scope, manager, _supervisor, store = _setup(tmp_path)
    with execution_scope_context(scope):
        record = await manager.start_agent(
            "agent",
            "stuck task",
            _never_finishes,
            background=True,
            metadata={"spawn_args": ["stuck task", "full", None, "shared", None, "none"]},
        )
    manager2 = BackgroundTaskManager(BackgroundTaskConfig(), manager.supervisor, store=store)
    calls: list[tuple] = []

    async def spawn(*args):
        calls.append(args)
        return AgentTaskOutcome("ok", status="completed")

    session = SessionContext(
        workspace=scope.workspace, background_tasks=manager2, subagent_result_factory=spawn
    )
    scope2 = ExecutionScope.for_workspace(scope.workspace)
    with execution_scope_context(scope2):
        result = await BackgroundResumeTool(session).run({"task_id": record.id})
        assert result.ok
        new_id = result.metadata["background_task_id"]
        await manager2.get(new_id).worker
    assert manager2.get(new_id).state == "completed"
    assert calls[0][0].startswith("[recovery]")

    # A completed task is not resumable; unknown ids are rejected.
    again = await BackgroundResumeTool(session).run({"task_id": new_id})
    assert not again.ok
    unknown = await BackgroundResumeTool(session).run({"task_id": "nope"})
    assert not unknown.ok
    await scope.close()
    await scope2.close()
