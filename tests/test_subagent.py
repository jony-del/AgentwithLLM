import asyncio
import json
import threading
import time
from pathlib import Path

import pytest

from agent_core.agents.multi import MultiAgentCoordinator
from agent_core.memory import MemoryConfig
from agent_core.models import LLMResult, ToolCall, ToolResult, ToolRisk
from agent_core.permission_classifier import AutoPermissionVerdict
from agent_core.permissions import PermissionMode, PermissionPolicy
from agent_core.providers import FakeProvider
from agent_core.react import AgentRunResult, ReActAgent, ReActConfig
from agent_core.session import SessionContext
from agent_core.tools.base import ConcurrencySpec, Tool, WorkspacePathMixin
from agent_core.tools.executor import ToolExecutor
from agent_core.tools.registry import ToolRegistry
from agent_core.tools.subagent import DispatchAgentTool


class _AllowClassifier:
    async def classify(self, tool, tool_call, messages, should_cancel=None):
        return AutoPermissionVerdict(True, "test setup")


# --- DispatchAgentTool (unit, with a stub factory) ---------------------------


async def test_dispatch_passes_task_and_preset_to_factory() -> None:
    calls: list = []

    async def factory(task: str, preset: str, model: str | None = None) -> str:
        calls.append((task, preset, model))
        return f"done: {task}"

    tool = DispatchAgentTool(SessionContext(subagent_factory=factory))
    result = await tool.run({"task": "research X", "tool_preset": "full"})
    assert result.ok
    assert result.content == "done: research X"
    assert result.metadata["preset"] == "full"
    # No model given → None forwarded (inherit the parent's model).
    assert calls == [("research X", "full", None)]


async def test_dispatch_forwards_model_override() -> None:
    seen: list = []

    async def factory(task: str, preset: str, model: str | None = None) -> str:
        seen.append(model)
        return "ok"

    tool = DispatchAgentTool(SessionContext(subagent_factory=factory))
    result = await tool.run({"task": "t", "model": "claude-haiku-4-5-20251001"})
    assert result.metadata["model"] == "claude-haiku-4-5-20251001"
    assert seen == ["claude-haiku-4-5-20251001"]


async def test_dispatch_blank_model_is_none() -> None:
    seen: list = []

    async def factory(task: str, preset: str, model: str | None = None) -> str:
        seen.append(model)
        return "ok"

    tool = DispatchAgentTool(SessionContext(subagent_factory=factory))
    await tool.run({"task": "t", "model": "   "})
    assert seen == [None]


async def test_dispatch_defaults_to_read_only() -> None:
    seen: list = []

    async def factory(task: str, preset: str, model: str | None = None) -> str:
        seen.append(preset)
        return "ok"

    tool = DispatchAgentTool(SessionContext(subagent_factory=factory))
    await tool.run({"task": "do a thing"})
    assert seen == ["read_only"]


async def test_dispatch_rejects_empty_task() -> None:
    async def factory(task: str, preset: str, model: str | None = None) -> str:
        return "x"

    tool = DispatchAgentTool(SessionContext(subagent_factory=factory))
    result = await tool.run({"task": "   "})
    assert not result.ok
    assert result.metadata["error_type"] == "BadArgs"


async def test_dispatch_unavailable_without_factory() -> None:
    result = await DispatchAgentTool(SessionContext()).run({"task": "anything"})
    assert not result.ok
    assert result.metadata["error_type"] == "Unavailable"


async def test_dispatch_captures_child_error() -> None:
    async def boom(task: str, preset: str, model: str | None = None) -> str:
        raise RuntimeError("kaboom")

    result = await DispatchAgentTool(SessionContext(subagent_factory=boom)).run({"task": "t"})
    assert not result.ok
    assert "kaboom" in result.content


def test_dispatch_is_write_risk() -> None:
    assert DispatchAgentTool().risk is ToolRisk.WRITE


class WorkspaceWriteSleepTool(WorkspacePathMixin, Tool):
    name = "workspace_write_sleep"
    description = "Sleep while declaring a workspace file write."
    input_schema = {"type": "object", "properties": {}}
    risk = ToolRisk.WRITE

    def concurrency_spec(self, arguments: dict) -> ConcurrencySpec:
        return ConcurrencySpec((self.workspace_lock(arguments["path"], "write"),))

    def _invoke(self, arguments: dict) -> ToolResult:
        time.sleep(float(arguments.get("delay", 0.15)))
        return ToolResult(self.name, "wrote")


async def test_dispatch_read_only_calls_can_run_concurrently(tmp_path) -> None:
    async def factory(task: str, preset: str, model: str | None = None) -> str:
        await asyncio.sleep(0.15)
        return f"{preset}:{task}"

    registry = ToolRegistry()
    registry.register(DispatchAgentTool(SessionContext(workspace=tmp_path, subagent_factory=factory)))
    executor = ToolExecutor(
        registry,
        PermissionPolicy(PermissionMode.AUTO),
        permission_classifier=_AllowClassifier(),
        max_workers=2,
    )

    start = time.perf_counter()
    results = await executor.execute_many(
        [
            ToolCall("dispatch_agent", {"task": "a"}),
            ToolCall("dispatch_agent", {"task": "b"}),
        ]
    )
    elapsed = time.perf_counter() - start

    assert elapsed < 0.28
    assert [result.content for result in results] == ["read_only:a", "read_only:b"]


async def test_dispatch_full_conflicts_with_workspace_write(tmp_path) -> None:
    async def factory(task: str, preset: str, model: str | None = None) -> str:
        await asyncio.sleep(0.15)
        return f"{preset}:{task}"

    registry = ToolRegistry()
    registry.register(DispatchAgentTool(SessionContext(workspace=tmp_path, subagent_factory=factory)))
    registry.register(WorkspaceWriteSleepTool(tmp_path))
    executor = ToolExecutor(
        registry,
        PermissionPolicy(PermissionMode.AUTO),
        permission_classifier=_AllowClassifier(),
        max_workers=2,
    )

    start = time.perf_counter()
    await executor.execute_many(
        [
            ToolCall("dispatch_agent", {"task": "a", "tool_preset": "full"}),
            ToolCall("workspace_write_sleep", {"path": "nested/file.txt", "delay": 0.15}),
        ]
    )
    elapsed = time.perf_counter() - start

    assert elapsed >= 0.28


async def test_parallel_subagents_overlap_shared_provider_access(tmp_path) -> None:
    """Two children dispatched in one turn now overlap their API calls.

    The shared provider gate bounds concurrency (default cap 8) rather than
    serializing on a mutex, so ``max_active`` exceeds 1 (real parallelism) while
    staying within the cap.
    """

    child_calls = threading.Barrier(2, timeout=2)

    class TrackingProvider:
        def __init__(self) -> None:
            self._lock = threading.Lock()
            self.active = 0
            self.max_active = 0

        async def complete(self, messages, tools, config, stream=None, should_cancel=None) -> LLMResult:
            return await asyncio.to_thread(self._complete_sync, messages, tools, config, stream)

        def _complete_sync(self, messages, tools, config, stream=None) -> LLMResult:
            with self._lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            try:
                last = messages[-1]
                if last.role == "user" and last.content == "parent task":
                    return LLMResult(
                        "dispatching",
                        tool_calls=[
                            ToolCall("dispatch_agent", {"task": "child a"}),
                            ToolCall("dispatch_agent", {"task": "child b"}),
                        ],
                        stop_reason="tool_use",
                    )
                if last.role == "tool":
                    return LLMResult("parent done", stop_reason="end")
                if last.role == "user" and last.content.startswith("child "):
                    # Wait for actual overlap, rather than assuming both children's
                    # filesystem/security preflight finishes within a 50ms window.
                    # Serialized provider access still breaks the barrier and fails.
                    child_calls.wait()
                    return LLMResult(f"answer: {last.content}", stop_reason="end")
                return LLMResult("done", stop_reason="end")
            finally:
                with self._lock:
                    self.active -= 1

    provider = TrackingProvider()
    agent = ReActAgent(
        provider=provider,
        config=ReActConfig(
            run_dir=str(tmp_path / "runs"), session_dir="",
            permission="auto",
            memory=MemoryConfig(enabled=False),
            max_tool_workers=2,
        ),
        permission_classifier=_AllowClassifier(),
        workspace=tmp_path,
    )

    result = await agent.run("parent task")

    assert result.answer == "parent done"
    assert 1 < provider.max_active <= agent.config.max_api_concurrency


# --- end-to-end through a real (fake-provider) agent -------------------------


async def test_agent_spawns_subagent_with_deterministic_answer(tmp_path) -> None:
    agent = ReActAgent(provider=FakeProvider(), config=ReActConfig(run_dir=str(tmp_path)))
    # FakeProvider answers a plain task with "Final answer: <task>".
    answer = await agent._spawn_subagent("explore the repo", "read_only")
    assert answer == "Final answer: explore the repo"


def test_child_permission_never_escalates(tmp_path) -> None:
    # A broad parent grant (auto/bypass) must not launder into the child: children run
    # the preset-mapped mode — default for read_only, acceptedits for full — never
    # auto/dontask/bypass.
    agent = ReActAgent(
        provider=FakeProvider(),
        config=ReActConfig(run_dir=str(tmp_path), permission="bypass"),
    )
    read_only_child = agent._make_subagent_child("read_only")
    full_child = agent._make_subagent_child("full")
    assert not isinstance(read_only_child, str) and not isinstance(full_child, str)
    assert read_only_child.config.permission == PermissionMode.DEFAULT
    assert full_child.config.permission == PermissionMode.ACCEPTEDITS

    default_parent = ReActAgent(
        provider=FakeProvider(),
        config=ReActConfig(run_dir=str(tmp_path / "default"), permission="default"),
    )
    default_full = default_parent._make_subagent_child("full")
    assert not isinstance(default_full, str)
    assert default_full.config.permission == PermissionMode.DEFAULT


def test_child_shares_parent_sandbox_manager(tmp_path) -> None:
    # §5.6: a spawned child must reuse the parent's (already prepared) SandboxManager,
    # never construct and re-prepare its own.
    agent = ReActAgent(provider=FakeProvider(), config=ReActConfig(run_dir=str(tmp_path)))
    child = agent._make_subagent_child("read_only")
    assert not isinstance(child, str)
    assert child.sandbox is agent.sandbox


def test_child_inherits_only_scoped_session_grants(tmp_path) -> None:
    agent = ReActAgent(provider=FakeProvider(), config=ReActConfig(run_dir=str(tmp_path)))
    agent.permissions.add_session_rule("edit_file(src/app.py)")
    agent.permissions.add_session_rule("web_fetch(domain:example.com)")

    child = agent._make_subagent_child("full")

    assert not isinstance(child, str)
    assert child.permissions.rules.allow_matches("edit_file", {"path": "src/app.py"})
    assert not child.permissions.rules.allow_matches(
        "web_fetch", {"url": "https://example.com"}
    )


def test_subagent_registry_excludes_dispatch_and_dangerous_read_only(tmp_path) -> None:
    agent = ReActAgent(provider=FakeProvider(),
                       config=ReActConfig(run_dir=str(tmp_path / "runs"), session_dir=""), workspace=tmp_path)
    # Re-derive what the read_only child would receive by replicating the filter the
    # factory uses, then assert the guarantees hold.
    from agent_core.tools.catalog import default_tools

    names_read_only = {
        t.name
        for t in default_tools(workspace=agent.session.workspace)
        if t.name != "dispatch_agent" and t.risk is ToolRisk.READ
    }
    assert "dispatch_agent" not in names_read_only  # no recursion
    assert "bash" not in names_read_only  # no arbitrary exec
    assert "glob" in names_read_only and "search_text" in names_read_only


async def test_dispatch_depth_ceiling_refuses(tmp_path) -> None:
    agent = ReActAgent(provider=FakeProvider(),
                       config=ReActConfig(run_dir=str(tmp_path / "runs"), session_dir=""), workspace=tmp_path)
    agent.session.depth = agent.session.max_depth  # already at the limit
    answer = await agent._spawn_subagent("go deeper", "read_only")
    assert "max sub-agent depth" in answer


# --- per-child model override (heterogeneous fan-out) ------------------------


def test_subagent_child_inherits_parent_model_by_default(tmp_path) -> None:
    agent = ReActAgent(
        provider=FakeProvider(),
        config=ReActConfig(run_dir=str(tmp_path), model="claude-opus-4-8"),
    )
    child = agent._make_subagent_child("read_only")
    assert not isinstance(child, str)
    assert child.config.model == "claude-opus-4-8"  # back-compat: no override


def test_subagent_child_uses_model_override(tmp_path) -> None:
    agent = ReActAgent(
        provider=FakeProvider(),
        config=ReActConfig(run_dir=str(tmp_path), model="claude-opus-4-8"),
    )
    child = agent._make_subagent_child("read_only", "claude-haiku-4-5-20251001")
    assert not isinstance(child, str)
    assert child.config.model == "claude-haiku-4-5-20251001"


def test_subagent_heterogeneous_compaction_threshold(tmp_path) -> None:
    """A Haiku child gets Haiku's 200k window; the Opus leader keeps its 1M window."""
    from agent_core import tokens

    agent = ReActAgent(
        provider=FakeProvider(),
        config=ReActConfig(run_dir=str(tmp_path), model="claude-opus-4-8"),
    )
    child = agent._make_subagent_child("read_only", "claude-haiku-4-5-20251001")
    assert not isinstance(child, str)

    leader_threshold = tokens.auto_compact_threshold(agent.config.model)
    child_threshold = tokens.auto_compact_threshold(child.config.model)
    # The Haiku child compacts far earlier than the 1M-window Opus leader.
    assert child_threshold < leader_threshold
    assert child_threshold < tokens.MODEL_CONTEXT_WINDOW_DEFAULT


def test_subagent_multiple_heterogeneous_children(tmp_path) -> None:
    """One Opus leader fans out children on different models, independently."""
    agent = ReActAgent(
        provider=FakeProvider(),
        config=ReActConfig(run_dir=str(tmp_path), model="claude-opus-4-8"),
    )
    models = ["claude-haiku-4-5-20251001", "claude-sonnet-4-6", "claude-opus-4-8"]
    children = [agent._make_subagent_child("read_only", m) for m in models]
    assert [c.config.model for c in children] == models
    assert agent.config.model == "claude-opus-4-8"  # leader unchanged


async def test_subagent_unknown_model_refused(tmp_path) -> None:
    agent = ReActAgent(provider=FakeProvider(), config=ReActConfig(run_dir=str(tmp_path)))
    answer = await agent._spawn_subagent("t", "read_only", "gpt-4")
    assert "unsupported model" in answer
    # Refusal is a string, not a constructed child.
    assert isinstance(agent._make_subagent_child("read_only", "gpt-4"), str)


async def test_subagent_openai_provider_accepts_custom_model(tmp_path) -> None:
    agent = ReActAgent(
        provider=FakeProvider(),
        config=ReActConfig(provider="openai", run_dir=str(tmp_path), model="gpt-4.1-mini"),
    )
    child = agent._make_subagent_child("read_only", "custom-openai-model")
    assert not isinstance(child, str)
    assert child.config.provider == "openai"
    assert child.config.model == "custom-openai-model"


# --- MultiAgentCoordinator ---------------------------------------------------


async def test_coordinator_runs_all_and_isolates_failure() -> None:
    class Ok:
        name = "ok"

        async def run(self, task: str) -> str:
            return f"ok:{task}"

    class Bad:
        name = "bad"

        async def run(self, task: str) -> str:
            raise ValueError("nope")

    results = await MultiAgentCoordinator([Ok(), Bad()]).run_all("go")
    assert results["ok"] == "ok:go"
    assert "nope" in results["bad"]


async def test_coordinator_overlaps_agents_and_keeps_declared_order() -> None:
    class Slow:
        name = "slow"

        async def run(self, task: str) -> str:
            await asyncio.sleep(0.05)
            return f"slow:{task}"

    class Fast:
        name = "fast"

        async def run(self, task: str) -> str:
            return f"fast:{task}"

    start = time.perf_counter()
    results = await MultiAgentCoordinator([Slow(), Fast()]).run_all("go")
    elapsed = time.perf_counter() - start
    # Answers keep the agents' declared order regardless of completion order.
    assert list(results) == ["slow", "fast"]
    assert results == {"slow": "slow:go", "fast": "fast:go"}
    assert elapsed < 0.5  # ran concurrently, not back to back


async def test_coordinator_empty() -> None:
    assert await MultiAgentCoordinator([]).run_all("x") == {}


# --- spawn lifecycle: single teardown, per-child supervisor dir (phase 3) -----


def _spawn_stub_config(tmp_path: Path) -> ReActConfig:
    return ReActConfig(
        run_dir=str(tmp_path),
        session_dir="",
        memory=MemoryConfig(enabled=False),
        project_instructions=False,
        git_context=False,
    )


async def test_subagent_error_path_fires_session_end_exactly_once(tmp_path: Path) -> None:
    agent = ReActAgent(FakeProvider(), _spawn_stub_config(tmp_path))
    ends: list[str] = []

    class FailingChild:
        async def run(self, task: str, should_cancel=None, deadline=None) -> AgentRunResult:
            raise RuntimeError("child exploded")

        async def fire_session_end(self, reason: str = "host_shutdown") -> None:
            ends.append(reason)

    agent._make_subagent_child = lambda preset, model=None: FailingChild()  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="child exploded"):
        await agent._spawn_subagent("subtask", "read_only")
    # Exactly one teardown, carrying the error reason (no trailing "subagent_exit").
    assert ends == ["subagent_error"]


async def test_subagent_success_path_fires_session_end_exit_once(tmp_path: Path) -> None:
    agent = ReActAgent(FakeProvider(), _spawn_stub_config(tmp_path))
    ends: list[str] = []

    class OkChild:
        async def run(self, task: str, should_cancel=None, deadline=None) -> AgentRunResult:
            return AgentRunResult("child done", [], 0, "run-x")

        async def fire_session_end(self, reason: str = "host_shutdown") -> None:
            ends.append(reason)

    agent._make_subagent_child = lambda preset, model=None: OkChild()  # type: ignore[assignment]
    assert await agent._spawn_subagent("subtask", "read_only") == "child done"
    assert ends == ["subagent_exit"]


async def test_teammate_error_path_fires_session_end_exactly_once(tmp_path: Path) -> None:
    agent = ReActAgent(FakeProvider(), _spawn_stub_config(tmp_path))
    ends: list[str] = []

    class FailingChild:
        async def run(self, task: str, should_cancel=None, deadline=None) -> AgentRunResult:
            raise RuntimeError("teammate exploded")

        async def fire_session_end(self, reason: str = "host_shutdown") -> None:
            ends.append(reason)

    async def fake_make_child(*args, **kwargs):
        return FailingChild(), "prompt"

    agent._make_teammate_child = fake_make_child  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="teammate exploded"):
        await agent._spawn_teammate("team-1", "worker", "researcher")
    assert ends == ["teammate_error"]


def test_child_supervisor_dir_is_scoped_per_child(tmp_path: Path) -> None:
    agent = ReActAgent(FakeProvider(), _spawn_stub_config(tmp_path))
    parent_root = agent.session.process_supervisor.root
    parent_root.mkdir(parents=True, exist_ok=True)
    # A still-running parent task record, per the lost-state fixture pattern: any
    # supervisor constructed over the same root marks it "lost" at scan time.
    record = parent_root / "parent-task.json"
    record.write_text(
        json.dumps({
            "task_id": "parent-task", "state": "running", "exit_code": None,
            "output_path": str(parent_root / "parent-task.log"),
        }),
        encoding="utf-8",
    )

    child = agent._make_subagent_child("read_only")
    assert not isinstance(child, str)

    child_root = child.session.process_supervisor.root
    assert child_root != parent_root
    assert child_root.parent == parent_root
    # The child's constructor restart-scan must not condemn the parent's live task.
    assert child.session.process_supervisor.recovered_lost_count == 0
    assert json.loads(record.read_text(encoding="utf-8"))["state"] == "running"


def test_read_only_child_has_no_scheduler_mutations():
    from agent_core.react import _READ_ONLY_CHILD_TOOLS
    assert not _READ_ONLY_CHILD_TOOLS.intersection({"cron_create", "cron_delete", "cron_delivery_retry"})


def test_worktree_does_not_inherit_parent_session_grant(tmp_path):
    from agent_core.permissions import PermissionPolicy
    parent = PermissionPolicy(workspace=tmp_path)
    parent.add_session_rule("edit_file(src/app.py)")
    child = PermissionPolicy(workspace=tmp_path / "worktree")
    child.inherit_scoped_session_grants(parent, frozenset({"edit_file"}))
    assert not child.rules.allow_matches("edit_file", {"path": "src/app.py"})
