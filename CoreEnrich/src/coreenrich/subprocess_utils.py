"""Helpers to run subprocesses in a headless/windowless manner.

Use the wrappers exported here instead of calling :mod:`subprocess` directly
when launching external programs from the application. On Windows this sets
the appropriate flags/startupinfo to avoid creating visible console windows.
"""
from __future__ import annotations

import subprocess
import sys
import os
import signal
import time
from typing import Any, Dict, Iterable


def _headless_kwargs() -> Dict[str, Any]:
    """Return platform-appropriate kwargs to keep child processes headless.

    This currently sets `creationflags` / `startupinfo` on Windows. Callers
    may still pass explicit `stdout`/`stderr`/`stdin`/`timeout` etc — these
    values are preserved when provided.
    """
    kwargs: Dict[str, Any] = {}
    if sys.platform == "win32":
        # Prevent a new console window from being shown for subprocesses on
        # Windows. Prefer the symbolic constant if available, otherwise fall
        # back to 0 which has no effect.
        kwargs.setdefault("creationflags", getattr(subprocess, "CREATE_NO_WINDOW", 0))

        # Use STARTF_USESHOWWINDOW to ensure the child process does not
        # attempt to show a window. This is complementary to
        # CREATE_NO_WINDOW and is accepted by Popen/run/check_call.
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        kwargs.setdefault("startupinfo", si)
    return kwargs


def run_headless(cmd: Iterable[str] | str, **kwargs) -> subprocess.CompletedProcess:
    merged = _headless_kwargs()
    merged.update(kwargs)
    return subprocess.run(cmd, **merged)


def popen_headless(cmd: Iterable[str] | str, **kwargs) -> subprocess.Popen:
    """Create a headless Popen and register it for later cleanup.

    This function ensures spawned processes are started in a new process
    group/session so they can be terminated as a group cross-platform.
    It also records the Popen object so callers can request a global
    teardown via `kill_all_headless_processes()`.
    """
    merged = _headless_kwargs()
    # Ensure new process group / session for easier group termination.
    # On Windows, include CREATE_NEW_PROCESS_GROUP in creationflags.
    # On POSIX, set start_new_session=True (equivalent to setsid).
    if sys.platform == "win32":
        flags = merged.get("creationflags", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        merged["creationflags"] = flags
    else:
        merged.setdefault("start_new_session", True)

    merged.update(kwargs)
    proc = subprocess.Popen(cmd, **merged)
    try:
        _ACTIVE_POPEN.add(proc)
    except Exception:
        pass
    return proc


# Track active Popen objects created via popen_headless so we can attempt
# a best-effort, cross-platform cleanup at program termination.
_ACTIVE_POPEN = set()


def kill_all_headless_processes(timeout: float = 3.0) -> None:
    """Best-effort termination of child processes started via popen_headless.

    Attempts a graceful shutdown of each registered process. On POSIX we
    target the process group (SIGTERM -> SIGKILL). On Windows we attempt
    to send CTRL_BREAK_EVENT to the process group when possible, and
    fall back to terminate/kill.
    """
    procs = list(_ACTIVE_POPEN)
    for p in procs:
        try:
            # Skip already-exited processes
            if p.poll() is not None:
                try:
                    _ACTIVE_POPEN.discard(p)
                except Exception:
                    pass
                continue

            if sys.platform == "win32":
                # Try to send CTRL_BREAK_EVENT to the process group first.
                try:
                    p.send_signal(signal.CTRL_BREAK_EVENT)
                    try:
                        p.wait(timeout=timeout)
                    except Exception:
                        p.kill()
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
            else:
                # POSIX: kill the whole process group, then fallback to kill.
                try:
                    pgid = os.getpgid(p.pid)
                    os.killpg(pgid, signal.SIGTERM)
                    try:
                        p.wait(timeout=timeout)
                    except Exception:
                        try:
                            os.killpg(pgid, signal.SIGKILL)
                        except Exception:
                            try:
                                p.kill()
                            except Exception:
                                pass
                except Exception:
                    try:
                        p.terminate()
                        try:
                            p.wait(timeout=timeout)
                        except Exception:
                            p.kill()
                    except Exception:
                        try:
                            p.kill()
                        except Exception:
                            pass
        finally:
            try:
                _ACTIVE_POPEN.discard(p)
            except Exception:
                pass


def check_call_headless(cmd: Iterable[str] | str, **kwargs) -> int:
    merged = _headless_kwargs()
    merged.update(kwargs)
    return subprocess.check_call(cmd, **merged)


def check_output_headless(cmd: Iterable[str] | str, **kwargs):
    merged = _headless_kwargs()
    merged.update(kwargs)
    return subprocess.check_output(cmd, **merged)
