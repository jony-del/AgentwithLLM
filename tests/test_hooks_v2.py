"""v2 observational hook events: Notification/TaskCreated/TaskCompleted/FileChanged/Worktree*."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_core.hook_adapters import LIFECYCLE_EVENT_ATTRS
from agent_core.hooks import HookContext, HookEvent, HookPipeline
from agent_core.models import LLMResult, ToolCall
from agent_core.providers.fake import FakeProvider
from agent_core.react import ReActAgent, ReActConfig
from agent_core.storage import JSONLRunLogger


class _Recorder:
    def __init__(self) -> None:
        self.seen: list[tuple[HookEvent, dict]] = []

    async def _record(self, ctx: HookContext) -> None:
        self.seen.append((ctx.event, dict(ctx.detail or {})))

    async def on_notification(self, ctx: HookContext) -> None:
        await self._record(ctx)

    async def on_task_created(self, ctx: HookContext) -> None:
        await self._record(ctx)

    async def on_task_completed(self, ctx: HookContext) -> None:
        await self._record(ctx)

    async def on_file_changed(self, ctx: HookContext) -> None:
        await self._record(ctx)

    async def on_worktree_create(self, ctx: HookContext) -> None:
        await self._record(ctx)

    async def on_worktree_remove(self, ctx: HookContext) -> None:
        await self._record(ctx)


def _config(tmp_path: Path, **overrides) -> ReActConfig:
    (tmp_path / "ws").mkdir(exist_ok=True)
    base = dict(
        run_dir=str(tmp_path),
        project_instructions=False,
        git_context=False,
        session_dir="",
        permission="bypass",
    )
    base.update(overrides)
    return ReActConfig(**base)


def test_pipeline_maps_all_six_v2_events() -> None:
    pipeline = HookPipeline()
    for event in ("Notification", "TaskCreated", "TaskCompleted",
                  "FileChanged", "WorktreeCreate", "WorktreeRemove"):
        attr = LIFECYCLE_EVENT_ATTRS.get(event)
        assert attr is not None and attr != "unhandled_hooks", event
        assert hasattr(pipeline, attr), attr


async def test_pipeline_runners_invoke_v2_subscribers() -> None:
    recorder = _Recorder()
    pipeline = HookPipeline(
        notification_hooks=[recorder], task_created_hooks=[recorder],
        task_completed_hooks=[recorder], file_changed_hooks=[recorder],
        worktree_create_hooks=[recorder], worktree_remove_hooks=[recorder],
    )
    for event, runner in (
        (HookEvent.NOTIFICATION, pipeline.run_notification),
        (HookEvent.TASK_CREATED, pipeline.run_task_created),
        (HookEvent.TASK_COMPLETED, pipeline.run_task_completed),
        (HookEvent.FILE_CHANGED, pipeline.run_file_changed),
        (HookEvent.WORKTREE_CREATE, pipeline.run_worktree_create),
        (HookEvent.WORKTREE_REMOVE, pipeline.run_worktree_remove),
    ):
        await runner(HookContext(event=event, messages=[], session_id="s", detail={"k": "v"}))
    assert [event for event, _ in recorder.seen] == [
        HookEvent.NOTIFICATION, HookEvent.TASK_CREATED, HookEvent.TASK_COMPLETED,
        HookEvent.FILE_CHANGED, HookEvent.WORKTREE_CREATE, HookEvent.WORKTREE_REMOVE,
    ]
    assert all(detail.get("k") == "v" for _, detail in recorder.seen)


async def test_notification_and_task_created_fire_on_run(tmp_path: Path) -> None:
    recorder = _Recorder()
    agent = ReActAgent(
        FakeProvider(), _config(tmp_path), workspace=tmp_path / "ws",
        hooks=HookPipeline(notification_hooks=[recorder], task_created_hooks=[recorder]),
        logger=JSONLRunLogger(tmp_path / "runs"),
    )
    result = await agent.run("hello")
    events = [event for event, _ in recorder.seen]
    assert HookEvent.TASK_CREATED in events
    assert HookEvent.NOTIFICATION in events
    notification = next(d for e, d in recorder.seen if e is HookEvent.NOTIFICATION)
    assert notification["kind"] == "run_completed"
    if result.status == "completed":
        # TaskCompleted is wired through the completion gate; see dedicated test below.
        pass


async def test_task_completed_fires_with_completion(tmp_path: Path) -> None:
    recorder = _Recorder()
    agent = ReActAgent(
        FakeProvider(), _config(tmp_path), workspace=tmp_path / "ws",
        hooks=HookPipeline(task_completed_hooks=[recorder]),
        logger=JSONLRunLogger(tmp_path / "runs"),
    )
    result = await agent.run("hello")
    completed = [d for e, d in recorder.seen if e is HookEvent.TASK_COMPLETED]
    # Fired exactly when the completion gate judged the run complete.
    assert bool(completed) == (result.status == "completed")


async def test_file_changed_fires_on_write_tools(tmp_path: Path) -> None:
    class Provider(FakeProvider):
        def __init__(self) -> None:
            super().__init__()
            self._calls = 0

        async def complete(self, messages, tools, config, stream=None, **kwargs):
            self._calls += 1
            if self._calls == 1:
                return LLMResult(
                    "writing",
                    tool_calls=[ToolCall("write_text_file", {"path": "a.txt", "content": "x"}, id="w1")],
                    stop_reason="tool_use",
                )
            return await super().complete(messages, tools, config, stream, **kwargs)

    recorder = _Recorder()
    agent = ReActAgent(
        Provider(), _config(tmp_path), workspace=tmp_path / "ws",
        hooks=HookPipeline(file_changed_hooks=[recorder]),
        logger=JSONLRunLogger(tmp_path / "runs"),
    )
    await agent.run("create a file")
    changed = [d for e, d in recorder.seen if e is HookEvent.FILE_CHANGED]
    assert changed, "expected a FileChanged event"
    assert "a.txt" in changed[0]["paths"]


@pytest.mark.skipif(__import__("shutil").which("git") is None, reason="git required")
async def test_worktree_create_and_remove_fire(tmp_path: Path) -> None:
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "f.txt").write_text("seed", encoding="utf-8")
    for argv in (["git", "init"], ["git", "add", "."], ["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-m", "init"]):
        subprocess.run(argv, cwd=repo, check=True, capture_output=True)

    recorder = _Recorder()
    agent = ReActAgent(
        FakeProvider(), _config(tmp_path),
        hooks=HookPipeline(worktree_create_hooks=[recorder], worktree_remove_hooks=[recorder]),
        logger=JSONLRunLogger(tmp_path / "runs"),
        workspace=repo,
    )
    state = await agent._create_agent_worktree("probe")
    assert any(e is HookEvent.WORKTREE_CREATE for e, _ in recorder.seen)
    # Clean worktree: finalize removes it and fires WorktreeRemove.
    await agent._finalize_agent_worktree(state)
    assert any(e is HookEvent.WORKTREE_REMOVE for e, _ in recorder.seen)
