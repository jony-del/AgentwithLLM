"""Private, revision-bound source trees for offline checks."""
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, AsyncIterator

from agent_core.permission_safety import is_protected_path, is_secret_path
from agent_core.task_runtime import WorkspaceRevision


def _materialize(session: Any, current: WorkspaceRevision, root: Path) -> WorkspaceRevision:
    from agent_core.tools.codeintel import path_allowed
    from agent_core.verifier import _copy_source

    if Path(current.workspace).resolve() != session.workspace.resolve():
        raise ValueError("verification workspace changed")
    visible = {}
    for path, digest in current.files.items():
        if is_protected_path(path) or is_secret_path(path):
            continue
        if not path_allowed(session, path, "run_verification"):
            raise PermissionError("source restricted by read policy")
        visible[path] = digest
    # A stored snapshot refers to the unfiltered manifest.
    filtered = replace(current, files=visible, snapshot_id="")
    _copy_source(session, filtered, root)
    return filtered


@asynccontextmanager
async def check_workspace(session: Any, sandbox: Any,
                          revision: WorkspaceRevision | None = None) -> AsyncIterator[Path]:
    if getattr(sandbox.config, "isolated_checks", False) is not True:
        yield session.workspace
        return
    if not sandbox.isolated_checks_ready:
        raise RuntimeError("isolated checks require a prepared container without extra mounts")
    from agent_core.verifier import bounded_thread, source_unchanged

    current = revision or await session.capture_revision()
    with TemporaryDirectory(prefix="polaris-check-") as tmp:
        copy = Path(tmp).resolve()
        if copy.is_relative_to(session.workspace.resolve()):
            raise ValueError("private check directory must be outside the workspace")
        filtered = await bounded_thread(_materialize, session, current, copy)
        if not sandbox.isolated_checks_ready:
            raise RuntimeError("container policy changed during preparation")
        yield copy
        if not await bounded_thread(source_unchanged, filtered, copy):
            raise ValueError("check modified copied source files")
