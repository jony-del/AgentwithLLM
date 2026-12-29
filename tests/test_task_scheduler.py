"""Plan scheduler: topological waves, parallel batching, merge outcomes."""

from __future__ import annotations

from agent_core.background_tasks import AgentTaskOutcome
from agent_core.task_runtime import PlanStep, TaskContract, TaskRun, WorkspaceRevision
from agent_core.task_scheduler import (
    execute_plan,
    paths_overlap,
    ready_steps,
    select_parallel_batch,
)


def _task(steps: list[PlanStep]) -> TaskRun:
    task = TaskRun(
        contract=TaskContract(goal="build the feature"),
        baseline=WorkspaceRevision(workspace="ws", digest="d0", files={}),
    )
    task.replace_plan(steps)
    return task


def test_ready_steps_respects_dependencies() -> None:
    task = _task([
        PlanStep("a", "first", paths=("pkg/a.py",)),
        PlanStep("b", "second", depends_on=("a",), paths=("pkg/b.py",)),
    ])
    assert [step.id for step in ready_steps(task.plan)] == ["a"]


def test_paths_overlap_rules() -> None:
    assert paths_overlap(("pkg",), ("pkg/sub/x.py",))
    assert paths_overlap(("pkg/a.py",), ("pkg/a.py",))
    assert not paths_overlap(("pkg/a.py",), ("pkg/b.py",))
    assert paths_overlap((), ("pkg/a.py",))  # undeclared paths serialize
    assert paths_overlap(("pkg/a.py",), ())


def test_select_parallel_batch_groups_disjoint_steps() -> None:
    ready = [
        PlanStep("a", "a", paths=("pkg/a.py",)),
        PlanStep("b", "b", paths=("pkg/b.py",)),
        PlanStep("c", "c", paths=("pkg/a.py",)),
        PlanStep("d", "d"),
    ]
    batch = select_parallel_batch(ready, 3)
    assert [step.id for step in batch] == ["a", "b"]
    batch = select_parallel_batch(ready, 1)
    assert [step.id for step in batch] == ["a"]


def _outcome(step_id: str) -> AgentTaskOutcome:
    return AgentTaskOutcome(
        answer=f"done {step_id}",
        status="completed",
        metadata={"worktree": {"bundle_id": f"bundle-{step_id}", "retained": True}},
    )


async def test_execute_plan_drives_dag_in_parallel_waves() -> None:
    task = _task([
        PlanStep("a", "base", paths=("pkg/a.py",)),
        PlanStep("b", "sibling", paths=("pkg/b.py",)),
        PlanStep("c", "dependent", depends_on=("a",), paths=("pkg/c.py",)),
        PlanStep("d", "undeclared"),
    ])
    waves_log: list[list[str]] = []
    merged: list[str] = []

    async def spawn(prompt, preset, model, isolation):
        step_id = prompt.split("Step ", 1)[1].split(":", 1)[0]
        waves_log.append([step_id])
        return _outcome(step_id)

    def apply_bundle(bundle_id: str):
        merged.append(bundle_id)
        return True, []

    report = await execute_plan(task, spawn=spawn, apply_bundle=apply_bundle, max_parallel=2)
    assert report["remaining_ready"] == []
    assert report["remaining_pending"] == []
    assert sorted(report["completed"]) == ["a", "b", "c", "d"]
    # Three waves: [a,b] parallel, then [c], then the undeclared-path step alone.
    assert [wave["wave_started"] for wave in report["waves"]] == [["a", "b"], ["c"], ["d"]]
    assert len(merged) == 4


async def test_merge_conflict_blocks_step_with_evidence() -> None:
    task = _task([PlanStep("a", "base", paths=("pkg/a.py",))])

    async def spawn(prompt, preset, model, isolation):
        return _outcome("a")

    def apply_bundle(bundle_id: str):
        return False, ["pkg/a.py"]

    report = await execute_plan(task, spawn=spawn, apply_bundle=apply_bundle)
    assert report["blocked"] == ["a"]
    assert report["waves"][0]["blocked"][0]["reason"] == "merge_conflict"
    assert report["waves"][0]["conflicts"] == ["pkg/a.py"]
    assert task.plan[0].status == "blocked"


async def test_subagent_error_blocks_step() -> None:
    task = _task([PlanStep("a", "base", paths=("pkg/a.py",))])

    async def spawn(prompt, preset, model, isolation):
        raise RuntimeError("child crashed")

    report = await execute_plan(task, spawn=spawn, apply_bundle=lambda bid: (True, []))
    assert report["blocked"] == ["a"]
    assert "subagent_error" in report["waves"][0]["blocked"][0]["reason"]


async def test_missing_bundle_blocks_conservatively() -> None:
    task = _task([PlanStep("a", "base", paths=("pkg/a.py",))])

    async def spawn(prompt, preset, model, isolation):
        return AgentTaskOutcome(answer="nothing changed", status="completed", metadata={"worktree": {"retained": False}})

    report = await execute_plan(task, spawn=spawn, apply_bundle=lambda bid: (True, []))
    assert report["blocked"] == ["a"]
    assert report["waves"][0]["blocked"][0]["reason"] == "no_changes_produced"


async def test_incomplete_child_cannot_merge_even_with_bundle():
    task = _task([PlanStep("a", "base")])

    async def spawn(*args):
        outcome = _outcome("a")
        outcome.status = "unverified"
        return outcome

    async def forbidden(bundle_id):
        raise AssertionError("unverified merge")

    report = await execute_plan(task, spawn=spawn, apply_bundle=forbidden, max_parallel=1)
    assert report["waves"][0]["blocked"][0]["reason"] == "subagent_incomplete"
