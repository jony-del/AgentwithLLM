"""Windows Job Object launcher — real process containment with stdlib ctypes only.

Used as ``python -m agent_core.sandbox.winjob [options] -- argv...``: creates a Job
Object, spawns the child suspended via raw ``CreateProcessW`` (so assignment never
races user code), assigns it to the job, resumes, waits, and exits with the
child's exit code. ``KILL_ON_JOB_CLOSE`` guarantees the whole process tree dies
with the job no matter how the wrapper exits (crash, kill, Ctrl-C).

Phase 1 of the Windows native sandbox: process-count/memory limits and guaranteed
process-tree teardown. With ``--low-integrity`` the child additionally runs at Low
integrity level: writes to medium-integrity objects (user profile, system areas)
are denied, while the workspace (labeled Low with inheritable no-write-up policy)
stays writable. Network restriction is NOT included here — the permission layer's
domain checks cover it; AppContainer parity with Codex is phase 2.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import sys

# ---------------------------------------------------------------------------
# Job Object plumbing
# ---------------------------------------------------------------------------

JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _kernel32() -> ctypes.WinDLL:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # Without these, HANDLE returns truncate to 32-bit ints on Win64.
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.GetStdHandle.restype = wintypes.HANDLE
    kernel32.CreateProcessW.restype = wintypes.BOOL
    kernel32.ResumeThread.restype = wintypes.DWORD
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    return kernel32


def _advapi32() -> ctypes.WinDLL:
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)
    ]
    advapi32.DuplicateTokenEx.restype = wintypes.BOOL
    advapi32.DuplicateTokenEx.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi32.ConvertStringSidToSidW.restype = wintypes.BOOL
    advapi32.ConvertStringSidToSidW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p)]
    advapi32.SetTokenInformation.restype = wintypes.BOOL
    advapi32.SetTokenInformation.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD
    ]
    advapi32.CreateProcessAsUserW.restype = wintypes.BOOL
    return advapi32


def _check(ok: int | None, what: str) -> None:
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error(), what)


def create_job(*, max_processes: int = 64, memory_mb: int = 0) -> int:
    """Create a kill-on-close Job Object with optional process/memory limits."""
    kernel32 = _kernel32()
    handle = kernel32.CreateJobObjectW(None, None)
    _check(handle, "CreateJobObjectW")
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if max_processes > 0:
        info.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        info.BasicLimitInformation.ActiveProcessLimit = max_processes
    if memory_mb > 0:
        info.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY
        info.ProcessMemoryLimit = memory_mb * 1024 * 1024
    _check(
        kernel32.SetInformationJobObject(
            handle, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info), ctypes.sizeof(info),
        ),
        "SetInformationJobObject",
    )
    return int(handle)


# ---------------------------------------------------------------------------
# Low integrity level (opt-in write isolation)
# ---------------------------------------------------------------------------

_TOKEN_DUPLICATE = 0x0002
_TOKEN_QUERY = 0x0008
_TOKEN_ASSIGN_PRIMARY = 0x0001
_TOKEN_ADJUST_DEFAULT = 0x0080
_SECURITY_IMPERSONATION = 2
_TOKEN_PRIMARY = 1
_TOKEN_INTEGRITY_LEVEL = 25
_SE_GROUP_INTEGRITY = 0x20
_LOW_INTEGRITY_SDDL_SID = "S-1-16-4096"


class TOKEN_MANDATORY_LABEL(ctypes.Structure):
    _fields_ = [("Label", ctypes.c_void_p), ("Attributes", wintypes.DWORD)]


def set_low_integrity_label(path: Path) -> None:
    """Label ``path`` (and, by inheritance, children) Low integrity. Reversible.

    Uses ``icacls /setintegritylevel`` — the supported user-mode path; raw SACL
    writes via SetNamedSecurityInfo need privileges a normal developer lacks.
    """
    import subprocess

    result = subprocess.run(
        ["icacls", str(path), "/setintegritylevel", "(OI)(CI)Low"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise OSError(f"icacls /setintegritylevel failed: {result.stderr or result.stdout}")


def clear_integrity_label(path: Path) -> None:
    """Restore the default (Medium) integrity on ``path`` — revert of set_low_integrity_label."""
    import subprocess

    result = subprocess.run(
        ["icacls", str(path), "/setintegritylevel", "Medium"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise OSError(f"icacls integrity revert failed: {result.stderr or result.stdout}")


def _low_integrity_token() -> int:
    """Duplicate the current token with its integrity level dropped to Low."""
    kernel32 = _kernel32()
    advapi32 = _advapi32()
    current = wintypes.HANDLE()
    _check(
        advapi32.OpenProcessToken(
            kernel32.GetCurrentProcess(), _TOKEN_DUPLICATE | _TOKEN_QUERY, ctypes.byref(current)
        ),
        "OpenProcessToken",
    )
    duplicated = wintypes.HANDLE()
    _check(
        advapi32.DuplicateTokenEx(
            current,
            _TOKEN_ASSIGN_PRIMARY | _TOKEN_ADJUST_DEFAULT | _TOKEN_QUERY,
            None,
            _SECURITY_IMPERSONATION,
            _TOKEN_PRIMARY,
            ctypes.byref(duplicated),
        ),
        "DuplicateTokenEx",
    )
    kernel32.CloseHandle(current)
    sid = ctypes.c_void_p()
    _check(
        advapi32.ConvertStringSidToSidW(_LOW_INTEGRITY_SDDL_SID, ctypes.byref(sid)),
        "ConvertStringSidToSidW",
    )
    try:
        label = TOKEN_MANDATORY_LABEL(sid, _SE_GROUP_INTEGRITY)
        _check(
            advapi32.SetTokenInformation(
                duplicated, _TOKEN_INTEGRITY_LEVEL, ctypes.byref(label), ctypes.sizeof(label)
            ),
            "SetTokenInformation(TokenIntegrityLevel=Low)",
        )
    finally:
        advapi32.FreeSid(sid)
    if duplicated.value is None:
        raise ctypes.WinError(5, "DuplicateTokenEx returned no token")
    return int(duplicated.value)


# ---------------------------------------------------------------------------
# Suspended launch + job assignment + wait
# ---------------------------------------------------------------------------

_CREATE_SUSPENDED = 0x0000004
_CREATE_UNICODE_ENVIRONMENT = 0x00000400
_STARTF_USESTDHANDLES = 0x00000100
_STD_INPUT_HANDLE = 0xFFFFFFF6  # -10
_STD_OUTPUT_HANDLE = 0xFFFFFFF5  # -11
_STD_ERROR_HANDLE = 0xFFFFFFF4  # -12
_INFINITE = 0xFFFFFFFF


class STARTUPINFOW(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("lpReserved", wintypes.LPWSTR),
        ("lpDesktop", wintypes.LPWSTR),
        ("lpTitle", wintypes.LPWSTR),
        ("dwX", wintypes.DWORD),
        ("dwY", wintypes.DWORD),
        ("dwXSize", wintypes.DWORD),
        ("dwYSize", wintypes.DWORD),
        ("dwXCountChars", wintypes.DWORD),
        ("dwYCountChars", wintypes.DWORD),
        ("dwFillAttribute", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("wShowWindow", wintypes.WORD),
        ("cbReserved2", wintypes.WORD),
        ("lpReserved2", ctypes.POINTER(ctypes.c_byte)),
        ("hStdInput", wintypes.HANDLE),
        ("hStdOutput", wintypes.HANDLE),
        ("hStdError", wintypes.HANDLE),
    ]


class PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("hProcess", wintypes.HANDLE),
        ("hThread", wintypes.HANDLE),
        ("dwProcessId", wintypes.DWORD),
        ("dwThreadId", wintypes.DWORD),
    ]


def _command_line(argv: list[str]) -> str:
    # Windows takes one command line; subprocess.list2cmdline quotes correctly.
    import subprocess

    return subprocess.list2cmdline(list(argv))


def _resolve_executable(argv: list[str], cwd: str | None) -> list[str]:
    """Resolve argv[0] for CreateProcessW: forward slashes in a relative path fail.

    shutil.which finds the executable on PATH (or relative to ``cwd``), then
    normpath gives the backslash spelling CreateProcess expects.
    """
    if not argv:
        return argv
    import shutil

    found = shutil.which(argv[0], path=None if cwd is None else None)
    if found is None and cwd is not None:
        candidate = os.path.join(cwd, argv[0])
        if os.path.exists(candidate):
            found = candidate
    if found is None:
        return argv
    return [os.path.normpath(found), *argv[1:]]


def run_in_job(
    argv: list[str],
    *,
    cwd: str | None,
    job: int,
    low_integrity: bool = False,
    low_temp: str | None = None,
) -> int:
    """Spawn ``argv`` suspended, assign to ``job``, resume, wait; return exit code."""
    kernel32 = _kernel32()
    advapi32 = _advapi32()
    argv = _resolve_executable(argv, cwd)
    startup = STARTUPINFOW()
    startup.cb = ctypes.sizeof(STARTUPINFOW)
    startup.dwFlags = _STARTF_USESTDHANDLES
    startup.hStdInput = kernel32.GetStdHandle(_STD_INPUT_HANDLE)
    startup.hStdOutput = kernel32.GetStdHandle(_STD_OUTPUT_HANDLE)
    startup.hStdError = kernel32.GetStdHandle(_STD_ERROR_HANDLE)
    info = PROCESS_INFORMATION()

    env = None
    if low_integrity and low_temp:
        # Low-IL processes cannot write the user's medium-IL temp dir.
        env = dict(os.environ, TEMP=low_temp, TMP=low_temp)

    env_buffer = None
    if env is not None:
        # Build the environment block (double-NUL-terminated Unicode strings).
        pairs = "".join(f"{key}={value}\0" for key, value in env.items()) + "\0"
        env_buffer = ctypes.create_unicode_buffer(pairs)

    flags = _CREATE_SUSPENDED | (_CREATE_UNICODE_ENVIRONMENT if env_buffer is not None else 0)
    token = None
    try:
        if low_integrity:
            token = _low_integrity_token()
            create = advapi32.CreateProcessAsUserW
            create_args: tuple = (
                wintypes.HANDLE(token),
                None,
                _command_line(argv),
                None,
                None,
                True,  # inherit std handles (winjob's captured pipes)
                flags,
                env_buffer,
                cwd,
                ctypes.byref(startup),
                ctypes.byref(info),
            )
        else:
            create = kernel32.CreateProcessW
            create_args = (
                None,
                _command_line(argv),
                None,
                None,
                True,
                flags,
                env_buffer,
                cwd,
                ctypes.byref(startup),
                ctypes.byref(info),
            )
        _check(create(*create_args), "CreateProcess")
        _check(kernel32.AssignProcessToJobObject(job, info.hProcess), "AssignProcessToJobObject")
        _check(kernel32.ResumeThread(info.hThread) != -1, "ResumeThread")
        kernel32.WaitForSingleObject(info.hProcess, _INFINITE)
        code = wintypes.DWORD()
        _check(kernel32.GetExitCodeProcess(info.hProcess, ctypes.byref(code)), "GetExitCodeProcess")
        return int(code.value)
    finally:
        if info.hThread:
            kernel32.CloseHandle(info.hThread)
        if info.hProcess:
            kernel32.CloseHandle(info.hProcess)
        if token:
            kernel32.CloseHandle(token)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="winjob", description="Run a command inside a Windows Job Object")
    parser.add_argument("--processes", type=int, default=64, help="Active process limit (0 = unlimited)")
    parser.add_argument("--memory-mb", type=int, default=0, help="Per-process memory limit in MiB (0 = none)")
    parser.add_argument("--low-integrity", action="store_true",
                        help="Run the child at Low integrity (no writes outside labeled dirs)")
    parser.add_argument("--cwd", default=None, help="Working directory for the child")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("no command after --")
    if sys.platform != "win32":
        print("winjob only runs on Windows", file=sys.stderr)
        return 2
    job = create_job(max_processes=max(0, args.processes), memory_mb=max(0, args.memory_mb))
    low_temp = None
    if args.low_integrity:
        if args.cwd:
            set_low_integrity_label(Path(args.cwd))
        low_temp = str(Path(os.environ.get("LOCALAPPDATA", ".")) / "Temp" / "Low")
        Path(low_temp).mkdir(parents=True, exist_ok=True)
        set_low_integrity_label(Path(low_temp))
    return run_in_job(
        command,
        cwd=args.cwd,
        job=job,
        low_integrity=bool(args.low_integrity),
        low_temp=low_temp,
    )


if __name__ == "__main__":
    sys.exit(main())
