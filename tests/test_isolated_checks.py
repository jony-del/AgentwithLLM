from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_core.task_runtime import capture_revision


@pytest.mark.asyncio
async def test_copy_hides_protected_inputs_and_detects_mutation(tmp_path):
    from agent_core.isolated_checks import check_workspace

    source = tmp_path / "main.py"
    source.write_text("original")
    (tmp_path / "agent.local.toml").write_text("private")
    (tmp_path / ".env").write_text("private")
    session = SimpleNamespace(workspace=tmp_path, code_permission_rules=None)
    sandbox = SimpleNamespace(config=SimpleNamespace(isolated_checks=True), isolated_checks_ready=True)
    with pytest.raises(ValueError, match="modified"):
        async with check_workspace(session, sandbox, capture_revision(tmp_path)) as copy:
            assert copy != tmp_path
            assert not (copy / "agent.local.toml").exists()
            assert not (copy / ".env").exists()
            (copy / "main.py").write_text("modified")
    assert source.read_text() == "original"
    assert not copy.exists()


@pytest.mark.asyncio
async def test_isolation_failure_never_runs_host(tmp_path):
    from agent_core.isolated_checks import check_workspace

    sandbox = SimpleNamespace(config=SimpleNamespace(isolated_checks=True), isolated_checks_ready=False)
    with pytest.raises(RuntimeError, match="container"):
        async with check_workspace(SimpleNamespace(workspace=Path(tmp_path)), sandbox):
            pytest.fail("host fallback")
