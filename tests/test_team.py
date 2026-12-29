from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from agent_core.agents.team import FileLock, TeamPermissionError, TeamStore
from agent_core.models import LLMResult, ToolCall, ToolRisk
from agent_core.permission_classifier import AutoPermissionVerdict
from agent_core.permissions import PermissionMode, PermissionPolicy
from agent_core.providers import FakeProvider
from agent_core.providers.base import LLMProvider, StreamHandler
from agent_core.react import ReActAgent, ReActConfig
from agent_core.session import SessionContext
from agent_core.tools.catalog import default_tools
from agent_core.tools.executor import ToolExecutor
from agent_core.tools.registry import ToolRegistry
from agent_core.tools.team import (
    TaskCreateTool,
    TaskUpdateTool,
    TeamCreateTool,
    TeamInboxReadTool,
    TeamMessageSendTool,
    TeammateSpawnTool,
)


class _AllowClassifier:
    async def classify(self, tool, tool_call, messages, should_cancel=None):
        return AutoPermissionVerdict(True, "test setup")


async def test_team_create_builds_config_tasks_and_leader_inbox(tmp_path: Path) -> None:
    store = TeamStore(tmp_path)
    team = await store.create_team("alpha", "ship the feature", "lead")

    team_dir = tmp_path / team["id"]
    assert (team_dir / "team.json").exists()
    assert (team_dir / "tasks.json").exists()
    assert (team_dir / "inbox" / "lead.jsonl").exists()
    assert await store.list_tasks(team["id"]) == []
    assert (await store.get_team(team["id"]))["leader"] == "lead"


async def test_inbox_writes_are_file_locked_under_concurrency(tmp_path: Path) -> None:
    store = TeamStore(tmp_path)
    team = await store.create_team("alpha", "coordinate")
    team_id = team["id"]
    await store.add_member(team_id, "worker", "researcher")

    # 50 concurrent sends: each offloads to a worker thread inside the store, so
    # the sidecar FileLock is what keeps appends atomic.
    await asyncio.gather(
        *(store.send_message(team_id, "leader", "worker", f"message {index}") for index in range(50))
    )

    messages = await store.read_inbox(team_id, "worker", unread_only=False)
    assert len(messages) == 50
    assert len({message["id"] for message in messages}) == 50
    assert all(message["to"] == "worker" for message in messages)


async def test_event_reads_are_file_locked_against_writers(tmp_path: Path) -> None:
    store = TeamStore(tmp_path)
    team = await store.create_team("alpha", "coordinate")
    team_id = team["id"]
    events = store._events_file(team_id)

    # Exercises the blocking internal directly: the FileLock held here must make a
    # concurrent reader (on its own thread) wait until the lock is released.
    with ThreadPoolExecutor(max_workers=1) as pool:
        with FileLock(store._lock_file(events)):
            future = pool.submit(store._read_events_sync, team_id)
            time.sleep(0.05)
            assert not future.done()
        records = future.result(timeout=1)

    assert records[-1]["event"] == "team_created"


async def test_task_update_enforces_owner_permissions_and_claiming(tmp_path: Path) -> None:
    store = TeamStore(tmp_path)
    team = await store.create_team("alpha", "coordinate")
    team_id = team["id"]
    await store.add_member(team_id, "alice", "researcher")
    await store.add_member(team_id, "bob", "reviewer")
    task = await store.create_task(team_id, "inspect", "inspect code")

    updated, assigned_to = await store.update_task(team_id, task["id"], "leader", owner="alice")
    assert assigned_to == "alice"
    assert updated["owner"] == "alice"
    assert updated["status"] == "assigned"

    with pytest.raises(TeamPermissionError):
        await store.update_task(team_id, task["id"], "bob", status="completed")

    updated, _ = await store.update_task(team_id, task["id"], "alice", status="completed", result="done")
    assert updated["status"] == "completed"
    assert updated["result"] == "done"

    unowned = await store.create_task(team_id, "claim me", "unowned task")
    claimed, _ = await store.update_task(team_id, unowned["id"], "bob", status="in_progress")
    assert claimed["owner"] == "bob"
    assert claimed["status"] == "in_progress"


async def test_inbox_unread_cursor_advances(tmp_path: Path) -> None:
    store = TeamStore(tmp_path)
    team = await store.create_team("alpha", "coordinate")
    team_id = team["id"]
    await store.add_member(team_id, "worker", "researcher")
    await store.send_message(team_id, "leader", "worker", "first")
    await store.send_message(team_id, "leader", "worker", "second")

    assert len(await store.read_inbox(team_id, "worker")) == 2
    assert await store.read_inbox(team_id, "worker") == []
    assert len(await store.read_inbox(team_id, "worker", unread_only=False)) == 2


async def test_team_tools_create_tasks_assign_and_message(tmp_path: Path) -> None:
    session = SessionContext(team_store=TeamStore(tmp_path))
    created = await TeamCreateTool(session).run({"name": "alpha", "goal": "coordinate", "leader_name": "lead"})
    assert created.ok
    team_id = created.metadata["team_id"]
    assert session.team_id == team_id
    assert session.agent_name == "lead"

    await session.team_store.add_member(team_id, "worker", "researcher")
    task = await TaskCreateTool(session).run(
        {"team_id": team_id, "title": "inspect", "description": "inspect code"}
    )
    assert task.ok
    task_id = task.metadata["task_id"]

    assigned = await TaskUpdateTool(session).run({"team_id": team_id, "task_id": task_id, "owner": "worker"})
    assert assigned.ok
    messages = await session.team_store.read_inbox(team_id, "worker")
    assert messages[0]["kind"] == "assignment"
    assert "Task assigned" in messages[0]["content"]


async def test_teammate_spawn_tool_uses_session_factory() -> None:
    calls: list[tuple[str, str, str, str | None, str, str | None]] = []

    async def factory(
        team_id: str, name: str, role: str, task_id: str | None, preset: str, model: str | None = None
    ) -> str:
        calls.append((team_id, name, role, task_id, preset, model))
        return "spawned"

    session = SessionContext(teammate_factory=factory)
    result = await TeammateSpawnTool(session).run(
        {"team_id": "team_abc", "name": "worker", "role": "researcher", "task_id": "task_1", "tool_preset": "full"}
    )
    assert result.ok
    assert result.content == "spawned"
    # No model given → None forwarded (inherit the parent's model).
    assert calls == [("team_abc", "worker", "researcher", "task_1", "full", None)]


async def test_teammate_spawn_forwards_model_override() -> None:
    seen: list = []

    async def factory(
        team_id: str, name: str, role: str, task_id: str | None, preset: str, model: str | None = None
    ) -> str:
        seen.append(model)
        return "spawned"

    result = await TeammateSpawnTool(SessionContext(teammate_factory=factory)).run(
        {"team_id": "t", "name": "w", "role": "r", "model": "claude-sonnet-4-6"}
    )
    assert result.metadata["model"] == "claude-sonnet-4-6"
    assert seen == ["claude-sonnet-4-6"]


async def test_teammate_spawn_different_tasks_can_run_concurrently(tmp_path: Path) -> None:
    async def factory(
        team_id: str, name: str, role: str, task_id: str | None, preset: str, model: str | None = None
    ) -> str:
        await asyncio.sleep(0.15)
        return f"{name}:{task_id}"

    registry = ToolRegistry()
    registry.register(TeammateSpawnTool(SessionContext(workspace=tmp_path, teammate_factory=factory)))
    executor = ToolExecutor(
        registry,
        PermissionPolicy(PermissionMode.AUTO),
        permission_classifier=_AllowClassifier(),
        max_workers=2,
    )

    start = time.perf_counter()
    results = await executor.execute_many(
        [
            ToolCall("teammate_spawn", {"team_id": "team_a", "name": "alice", "role": "r", "task_id": "task_1"}),
            ToolCall("teammate_spawn", {"team_id": "team_a", "name": "bob", "role": "r", "task_id": "task_2"}),
        ]
    )
    elapsed = time.perf_counter() - start

    assert elapsed < 0.28
    assert [result.content for result in results] == ["alice:task_1", "bob:task_2"]


async def test_teammate_spawn_same_task_is_serial(tmp_path: Path) -> None:
    async def factory(
        team_id: str, name: str, role: str, task_id: str | None, preset: str, model: str | None = None
    ) -> str:
        await asyncio.sleep(0.15)
        return f"{name}:{task_id}"

    registry = ToolRegistry()
    registry.register(TeammateSpawnTool(SessionContext(workspace=tmp_path, teammate_factory=factory)))
    executor = ToolExecutor(
        registry,
        PermissionPolicy(PermissionMode.AUTO),
        permission_classifier=_AllowClassifier(),
        max_workers=2,
    )

    start = time.perf_counter()
    await executor.execute_many(
        [
            ToolCall("teammate_spawn", {"team_id": "team_a", "name": "alice", "role": "r", "task_id": "task_1"}),
            ToolCall("teammate_spawn", {"team_id": "team_a", "name": "bob", "role": "r", "task_id": "task_1"}),
        ]
    )
    elapsed = time.perf_counter() - start

    assert elapsed >= 0.28


def test_teammate_only_tools_are_not_in_default_tool_set() -> None:
    names = {tool.name for tool in default_tools()}
    assert {"team_create", "task_create", "teammate_spawn", "task_update", "team_status"} <= names
    assert "team_inbox_read" not in names
    assert "team_message_send" not in names
    assert TeamInboxReadTool().risk is ToolRisk.READ
    assert TeamMessageSendTool().risk is ToolRisk.WRITE


class _CompletingTeamProvider(LLMProvider):
    def __init__(self, team_id: str, task_id: str) -> None:
        self.team_id = team_id
        self.task_id = task_id
        self.calls = 0

    async def complete(
        self,
        messages,
        tools: list[dict[str, Any]],
        config: dict[str, Any],
        stream: StreamHandler | None = None,
        should_cancel=None,
    ) -> LLMResult:
        self.calls += 1
        if self.calls == 1:
            return LLMResult(
                content="working",
                tool_calls=[
                    ToolCall("team_inbox_read", {"team_id": self.team_id}),
                    ToolCall(
                        "task_update",
                        {
                            "team_id": self.team_id,
                            "task_id": self.task_id,
                            "status": "completed",
                            "result": "done",
                        },
                    ),
                    ToolCall(
                        "team_message_send",
                        {
                            "team_id": self.team_id,
                            "to": "leader",
                            "content": "done",
                            "task_id": self.task_id,
                            "kind": "completion",
                        },
                    ),
                ],
                stop_reason="tool_use",
            )
        return LLMResult(content="worker final", stop_reason="end")


async def test_react_spawn_teammate_can_update_task_and_message_leader(tmp_path: Path) -> None:
    store = TeamStore(tmp_path / "teams")
    team = await store.create_team("alpha", "coordinate")
    team_id = team["id"]
    await store.add_member(team_id, "worker", "researcher")
    task = await store.create_task(team_id, "inspect", "inspect code", owner="worker")
    provider = _CompletingTeamProvider(team_id, task["id"])
    agent = ReActAgent(
        provider,
        ReActConfig(run_dir=str(tmp_path / "runs"), permission="auto"),
        team_store=store,
    )

    answer = await agent._spawn_teammate(team_id, "worker", "researcher", task["id"])

    assert answer == "worker final"
    assert (await store.get_task(team_id, task["id"]))["status"] == "completed"
    leader_messages = await store.read_inbox(team_id, "leader")
    assert leader_messages[-1]["kind"] == "completion"
    assert leader_messages[-1]["content"] == "done"


async def test_teammate_no_longer_runs_blanket_auto(tmp_path: Path) -> None:
    # Teammates used to be forced permission="auto" (a child-side escalation). Now they
    # run the preset-mapped mode with explicit allow rules for the coordination tools.
    store = TeamStore(tmp_path / "teams")
    team = await store.create_team("alpha", "coordinate")
    agent = ReActAgent(
        FakeProvider(),
        ReActConfig(run_dir=str(tmp_path / "runs"), permission="auto"),
        team_store=store,
    )

    built = await agent._make_teammate_child(team["id"], "worker", "researcher", None, "read_only")
    assert not isinstance(built, str)
    child, _prompt = built
    assert child.config.permission == PermissionMode.DEFAULT
    # Coordination tools are allow-ruled so a read_only teammate can still report back.
    assert child.config.permission_rules.allow_matches("task_update", {})
    assert child.config.permission_rules.allow_matches("team_message_send", {})


# --- per-teammate model override (heterogeneous team) ------------------------


async def test_teammate_child_uses_model_override(tmp_path: Path) -> None:
    store = TeamStore(tmp_path / "teams")
    team = await store.create_team("alpha", "coordinate")
    agent = ReActAgent(
        FakeProvider(),
        ReActConfig(run_dir=str(tmp_path / "runs"), permission="auto", model="claude-opus-4-8"),
        team_store=store,
    )

    built = await agent._make_teammate_child(
        team["id"], "worker", "researcher", None, "read_only", "claude-haiku-4-5-20251001"
    )
    assert not isinstance(built, str)
    child, _prompt = built
    assert child.config.model == "claude-haiku-4-5-20251001"  # teammate override
    assert agent.config.model == "claude-opus-4-8"  # leader unchanged


async def test_teammate_child_inherits_parent_model_by_default(tmp_path: Path) -> None:
    store = TeamStore(tmp_path / "teams")
    team = await store.create_team("alpha", "coordinate")
    agent = ReActAgent(
        FakeProvider(),
        ReActConfig(run_dir=str(tmp_path / "runs"), permission="auto", model="claude-opus-4-8"),
        team_store=store,
    )

    built = await agent._make_teammate_child(team["id"], "worker", "researcher", None, "read_only")
    assert not isinstance(built, str)
    child, _prompt = built
    assert child.config.model == "claude-opus-4-8"  # back-compat: no override


async def test_teammate_unknown_model_refused(tmp_path: Path) -> None:
    store = TeamStore(tmp_path / "teams")
    team = await store.create_team("alpha", "coordinate")
    agent = ReActAgent(
        FakeProvider(),
        ReActConfig(run_dir=str(tmp_path / "runs"), permission="auto"),
        team_store=store,
    )

    answer = await agent._spawn_teammate(team["id"], "worker", "researcher", None, "read_only", "gpt-4")
    assert "unsupported model" in answer


async def test_teammate_supervisor_dir_is_scoped_per_teammate(tmp_path: Path) -> None:
    # A teammate shares the leader's session_id; its ProcessSupervisor must still get a
    # distinct task root so its constructor restart-scan can't mark leader tasks "lost".
    store = TeamStore(tmp_path / "teams")
    team = await store.create_team("alpha", "coordinate")
    agent = ReActAgent(
        FakeProvider(),
        ReActConfig(run_dir=str(tmp_path / "runs"), permission="auto"),
        team_store=store,
    )

    built = await agent._make_teammate_child(team["id"], "worker", "researcher", None, "read_only")
    assert not isinstance(built, str)
    child, _prompt = built
    parent_root = agent.session.process_supervisor.root
    child_root = child.session.process_supervisor.root
    assert child_root != parent_root
    assert child_root.parent == parent_root


async def test_member_state_residency_roundtrip(tmp_path: Path) -> None:
    store = TeamStore(tmp_path)
    team = await store.create_team("alpha", "ship it")
    team_id = team["id"]
    await store.add_member(team_id, "worker", "researcher")

    assert await store.is_released(team_id, "worker") is False
    await store.set_member_state(team_id, "worker", resident=True)
    state = await store.member_state(team_id, "worker")
    assert state["resident"] is True
    await store.set_member_state(team_id, "worker", released=True)
    assert await store.is_released(team_id, "worker") is True

    # Unknown fields and unknown members are rejected.
    with pytest.raises(Exception):
        await store.set_member_state(team_id, "worker", admin=True)
    with pytest.raises(Exception):
        await store.set_member_state(team_id, "ghost", resident=True)


async def test_teammate_release_tool_marks_released(tmp_path: Path) -> None:
    from agent_core.tools.team import TeammateReleaseTool

    store = TeamStore(tmp_path)
    team = await store.create_team("alpha", "ship it")
    session = SessionContext(team_store=store, team_id=team["id"])
    await store.add_member(team["id"], "worker", "researcher")

    result = await TeammateReleaseTool(session).run({"name": "worker"})
    assert result.ok
    assert await store.is_released(team["id"], "worker") is True


async def test_teammate_spawn_forwards_resident_flag() -> None:
    seen: list = []

    async def factory(
        team_id: str, name: str, role: str, task_id: str | None, preset: str,
        model: str | None, isolation: str, memory: str, resident: bool,
    ) -> str:
        seen.append(resident)
        return "spawned"

    result = await TeammateSpawnTool(SessionContext(teammate_factory=factory)).run(
        {"team_id": "t", "name": "w", "role": "r", "resident": True}
    )
    assert result.ok
    assert seen == [True]
    assert result.metadata["resident"] is True


async def test_resident_teammate_loop_processes_inbox_until_released(tmp_path: Path) -> None:
    from agent_core.models import Message
    from agent_core.react import AgentRunResult

    store = TeamStore(tmp_path / "teams")
    team = await store.create_team("alpha", "ship it")
    team_id = team["id"]
    await store.add_member(team_id, "worker", "researcher")

    agent = ReActAgent(FakeProvider(), ReActConfig(run_dir=str(tmp_path)))
    agent.team_store = store

    class _Child:
        def __init__(self) -> None:
            self.calls: list[tuple[str, list | None]] = []

        async def run(self, prompt, history=None, deadline=None):
            self.calls.append((prompt, history))
            history = list(history or []) + [Message("user", prompt)]
            return AgentRunResult(answer=f"turn {len(self.calls)}", messages=history, steps=1, run_id="r")

    child = _Child()
    first = AgentRunResult(answer="first", messages=[Message("user", "seed")], steps=1, run_id="r0")

    loop = asyncio.create_task(agent._resident_teammate_loop(child, team_id, "worker", first))
    await asyncio.sleep(0.1)
    await store.send_message(team_id, "leader", "worker", "please review PR 12")
    for _ in range(200):
        if len(child.calls) >= 1:
            break
        await asyncio.sleep(0.05)
    assert len(child.calls) == 1
    assert "please review PR 12" in child.calls[0][0]
    # History continuity: the follow-up turn received the first turn's messages.
    assert child.calls[0][1] == first.messages

    await store.set_member_state(team_id, "worker", released=True)
    result = await asyncio.wait_for(loop, 15)
    assert "released" in result.answer
    # Cleanup marker: no longer resident after exit.
    assert (await store.member_state(team_id, "worker"))["resident"] is False
