"""Windows native sandbox: backend selection, wrap shape, winjob containment."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from agent_core.sandbox.backends.native import NativeBackend
from agent_core.sandbox.backends.windows_native import WindowsNativeBackend
from agent_core.sandbox.config import SandboxConfig

win32_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows-only")


def test_windows_native_selected_only_with_job_opt_in() -> None:
    if sys.platform == "win32":
        assert NativeBackend().strategy_name == "noop"
        native = NativeBackend(SandboxConfig(native_backend="job"))
        assert isinstance(native.strategy, WindowsNativeBackend)
        assert native.isolates() is True


def test_config_parses_native_backend_flags() -> None:
    config = SandboxConfig.from_dict({"native_backend": "job", "windows_low_integrity": True})
    assert config.native_backend == "job"
    assert config.windows_low_integrity is True
    assert SandboxConfig().native_backend == "auto"
    assert SandboxConfig().windows_low_integrity is False


@win32_only
def test_wrap_prefixes_with_winjob() -> None:
    backend = WindowsNativeBackend()
    argv, shell = backend.wrap(
        ["cmd.exe", "/c", "echo hi"], False, config=SandboxConfig(), workspace=Path.cwd()
    )
    assert shell is False
    assert argv[:3] == [sys.executable, "-m", "agent_core.sandbox.winjob"]
    assert argv[-3:] == ["cmd.exe", "/c", "echo hi"]
    argv_shell, _ = backend.wrap(
        "echo hi", True, config=SandboxConfig(windows_low_integrity=True), workspace=Path.cwd()
    )
    assert "--low-integrity" in argv_shell
    assert "/c" in argv_shell


@win32_only
def test_winjob_exit_code_propagates() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "agent_core.sandbox.winjob", "--processes", "0", "--",
         sys.executable, "-c", "import sys; sys.exit(7)"],
        capture_output=True,
    )
    assert result.returncode == 7


@win32_only
def test_winjob_process_limit_blocks_grandchild() -> None:
    code = (
        "import subprocess, sys\n"
        "try:\n"
        "    subprocess.run([sys.executable, '-c', 'pass'], check=True)\n"
        "    print('spawned')\n"
        "except Exception:\n"
        "    print('blocked')\n"
    )
    result = subprocess.run(
        [sys.executable, "-m", "agent_core.sandbox.winjob", "--processes", "1", "--",
         sys.executable, "-c", code],
        capture_output=True,
        text=True,
    )
    # The grandchild spawn must fail (quota). The venv trampoline may itself
    # report the failure on stderr with a non-zero exit.
    assert "blocked" in result.stdout or result.returncode != 0


@win32_only
def test_winjob_low_integrity_write_isolation(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    workspace = tmp_path / "ws"
    workspace.mkdir()
    code = (
        "from pathlib import Path\n"
        f"ws = Path({str(workspace)!r})\n"
        f"out = Path({str(outside)!r})\n"
        "ok_ws = True\n"
        "try:\n"
        "    ws.joinpath('in.txt').write_text('x')\n"
        "except OSError:\n"
        "    ok_ws = False\n"
        "ok_out = True\n"
        "try:\n"
        "    out.write_text('x')\n"
        "except OSError:\n"
        "    ok_out = False\n"
        "print(ok_ws, ok_out)\n"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-m", "agent_core.sandbox.winjob", "--low-integrity",
             "--cwd", str(workspace), "--", sys.executable, "-c", code],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert "True False" in result.stdout
        assert not outside.exists()
    finally:
        from agent_core.sandbox.winjob import clear_integrity_label

        clear_integrity_label(workspace)
