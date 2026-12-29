"""Windows native tier: Job Object containment via the winjob launcher.

Selected explicitly with ``[sandbox] native_backend = "job"`` on Windows (the
default ``auto`` keeps the honest no-op). Commands run through
``python -m agent_core.sandbox.winjob``, which applies a kill-on-close Job Object
(process-count/memory limits, guaranteed tree teardown) and, when
``[sandbox] windows_low_integrity`` is set, drops the child to Low integrity so
writes outside the labeled workspace are denied.

Honest boundary: this is real process/resource containment, not AppContainer-grade
filesystem+network isolation (phase 2). The container tier (Podman/WSL2) remains
the stronger boundary when available.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from agent_core.sandbox.backends.base import SandboxBackend, SandboxTier
from agent_core.sandbox.config import SandboxConfig


class WindowsNativeBackend(SandboxBackend):
    """Job Object containment for Windows via the in-repo winjob launcher."""

    name = "windows-native"
    tier = SandboxTier.NATIVE

    def available(self) -> bool:
        return sys.platform == "win32"

    def isolates(self) -> bool:
        # Job containment (resource limits + tree teardown) is real isolation;
        # filesystem write restriction applies only with windows_low_integrity.
        return True

    def wrap(
        self, spec, shell: bool, *, config: SandboxConfig, workspace: Path
    ) -> tuple[object, bool]:
        argv = [sys.executable, "-m", "agent_core.sandbox.winjob"]
        if getattr(config, "windows_low_integrity", False):
            argv.append("--low-integrity")
        argv += ["--cwd", str(workspace), "--"]
        if shell:
            comspec = os.environ.get("COMSPEC", "cmd.exe")
            argv += [comspec, "/c", spec if isinstance(spec, str) else " ".join(map(str, spec))]
        else:
            argv += [str(part) for part in spec]
        return argv, False
