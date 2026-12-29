"""Topological executor for durable task plans (the ``execute_plan`` tool).

The plan's ``depends_on`` edges were already validated by ``TaskRun.replace_plan``;
this module turns them into *execution*: ready steps (dependencies completed) are
grouped into non-overlapping parallel waves, each step runs in a worktree-isolated
sub-agent, and the resulting change bundles are merged back sequentially with a
checkpoint beforehand. The model stays free to drive steps one turn at a time —
the scheduler is an opt-in batch mode (``[task] scheduler_mode``), never a
replacement for the turn loop.
"""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import replace
from typing import Any, Awaitable, Callable

from agent_core.task_runtime import PlanStep, TaskRun

MAX_WAVES = 32


def ready_steps(plan: list[PlanStep]) -> list[PlanStep]:
    """Pending steps whose dependencies are all completed, in plan order."""
    by_id = {step.id: step for step in plan}
    return [
        step
        for step in plan
        if step.status == "pending"
        and all(by_id[dependency].status == "completed" for dependency in step.depends_on)
    ]


def _path_groups(paths: tuple[str, ...]) -> set[str]:
    return {normalized for raw in paths if (normalized := raw.replace("\\", "/").strip("/"))}


def paths_overlap(left: tuple[str, ...], right: tuple[str, ...]) -> bool:
    """True when two declared path sets may touch the same file.

    Empty path sets are treated as potentially overlapping (conservative): an
    undeclared step could write anywhere and must serialize.
    """
    if not left or not right:
        return True
    for a in _path_groups(left):
        for b in _path_groups(right):
            if a == b or a.startswith(b + "/") or b.startswith(a + "/"):
                return True
    return False


def select_parallel_batch(ready: list[PlanStep], limit: int) -> list[PlanStep]:
    """Greedily pick a non-overlapping batch, preserving plan order."""
    batch: list[PlanStep] = []
    for step in ready:
        if len(batch) >= max(1, limit):
            break
        if all(not paths_overlap(step.paths, other.paths) for other in batch):
            batch.append(step)
    return batch


def set_step_status(task: TaskRun, updates: dict[str, str]) -> None:
    """Set step statuses through the dependency-checked replace_plan."""
    task.replace_plan(
        [replace(step, status=updates.get(step.id, step.status)) for step in task.plan]
    )


def _step_prompt(task: TaskRun, step: PlanStep) -> str:
    paths = "\n".join(f"- {path}" for path in step.paths[:16]) or "- (no declared paths)"
    return (
        "You are executing one step of a larger task.\n"
        f"Overall goal: {task.contract.goal[:2000]}\n"
        f"Step {step.id}: {step.description}\n"
        f"Files this step may touch (do not modify anything else):\n{paths}\n"
        "Implement the step completely. Other steps are handled separately; "
        "register and run relevant delegated checks before reporting success."
    )


async def run_wave(
    task: TaskRun,
    *,
    spawn: Callable[..., Awaitable[Any]],
    apply_bundle: Callable[[str], tuple[bool, list[str]] | Awaitable[tuple[bool, list[str]]]],
    max_parallel: int,
    checkpoint: Callable[[], Awaitable[None]] | None = None,
) -> dict[str, Any]:
    """Drive one parallel wave of the ready batch; merge results sequentially."""
    ready = ready_steps(task.plan)
    batch = select_parallel_batch(ready, max_parallel)
    report: dict[str, Any] = {
        "wave_started": [step.id for step in batch],
        "completed": [],
        "blocked": [],
        "merges": [],
        "conflicts": [],
        "skipped_conflicting": [step.id for step in ready if step not in batch],
    }
    if not batch:
        return report
    set_step_status(task, {step.id: "in_progress" for step in batch})

    async def drive(step: PlanStep) -> tuple[PlanStep, Any]:
        outcome = await spawn(_step_prompt(task, step), "full", None, "worktree")
        return step, outcome

    outcomes = await asyncio.gather(*(drive(step) for step in batch), return_exceptions=True)

    merge_inputs: list[tuple[PlanStep, str]] = []
    for step, item in zip(batch, outcomes):
        if isinstance(item, BaseException):
            report["blocked"].append({"id": step.id, "reason": f"subagent_error:{type(item).__name__}"})
            set_step_status(task, {step.id: "blocked"})
            continue
        _driven_step, outcome = item
        if getattr(outcome, "status", None) != "completed":
            report["blocked"].append({"id": step.id, "reason": "subagent_incomplete"})
            set_step_status(task, {step.id: "blocked"})
            continue
        structured = getattr(outcome, "metadata", None)
        summary = structured.get("worktree") if isinstance(structured, dict) else None
        bundle_id = (summary or {}).get("bundle_id")
        if bundle_id is None:
            # Conservative: an unverifiable step never auto-completes.
            report["blocked"].append({"id": step.id, "reason": "no_changes_produced"})
            set_step_status(task, {step.id: "blocked"})
            continue
        merge_inputs.append((step, str(bundle_id)))
    if merge_inputs:
        if checkpoint is not None:
            try:
                await checkpoint()
            except Exception:  # noqa: BLE001 - hash-checked merge is the real guard
                pass
        for step, bundle_id in merge_inputs:
            pending = apply_bundle(bundle_id)
            ok, conflicts = await pending if inspect.isawaitable(pending) else pending
            if ok:
                task.evidence.clear()
                task.mutation_seen = True
                report["completed"].append(step.id)
                report["merges"].append({"step": step.id, "bundle_id": bundle_id})
                set_step_status(task, {step.id: "completed"})
            else:
                # Merge conflicts hand the step back to the model with evidence.
                report["blocked"].append({"id": step.id, "reason": "merge_conflict", "paths": conflicts})
                report["conflicts"].extend(conflicts)
                set_step_status(task, {step.id: "blocked"})
    return report


async def execute_plan(
    task: TaskRun,
    *,
    spawn: Callable[..., Awaitable[Any]],
    apply_bundle: Callable[[str], tuple[bool, list[str]] | Awaitable[tuple[bool, list[str]]]],
    max_parallel: int = 3,
    max_waves: int = MAX_WAVES,
    checkpoint: Callable[[], Awaitable[None]] | None = None,
) -> dict[str, Any]:
    """Drive waves until nothing is ready. Returns the aggregate report."""
    waves: list[dict[str, Any]] = []
    for _ in range(max_waves):
        report = await run_wave(
            task,
            spawn=spawn,
            apply_bundle=apply_bundle,
            max_parallel=max_parallel,
            checkpoint=checkpoint,
        )
        if not report["wave_started"]:
            break
        waves.append(report)
    return {
        "waves": waves,
        "remaining_ready": [step.id for step in ready_steps(task.plan)],
        "remaining_pending": [step.id for step in task.plan if step.status == "pending"],
        "blocked": [step.id for step in task.plan if step.status == "blocked"],
        "completed": [step.id for step in task.plan if step.status == "completed"],
    }
