"""Phase and progress events for analysis runs.

Timestamps are UTC ``YYYY-MM-DDTHH:MM:SSZ``. Percentage fields are emitted
only when the caller supplies a real completed/total pair.
"""

from __future__ import annotations

import itertools
import threading
import time
from typing import Any

from coreenrich.lea_io import diag

_HEARTBEAT_SECONDS = 30.0
_PROGRESS_MIN_INTERVAL = 1.0
_lock = threading.Lock()
_stack: list[dict[str, Any]] = []
_ids = itertools.count(1)
_heartbeat_started = False
_stop_heartbeat = threading.Event()


def fail_open_phases() -> None:
    """Mark every still-open phase failed. Used when a run aborts."""
    with _lock:
        frames = list(_stack)
        _stack.clear()
    for frame in reversed(frames):
        _emit(frame, "failed", elapsed=time.monotonic() - float(frame["t0"]))


def reset_run_progress() -> None:
    """Drop open phases. Used by tests and process teardown."""
    with _lock:
        _stack.clear()


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _emit(frame: dict[str, Any], status: str, *, elapsed: float | None = None) -> None:
    elapsed_s = (
        float(elapsed)
        if elapsed is not None
        else time.monotonic() - float(frame["t0"])
    )
    name = str(frame["name"])
    operation = str(frame.get("operation") or "")
    completed = frame.get("completed")
    total = frame.get("total")
    timestamp = _utc_now()
    if status == "start":
        text = f"{timestamp} phase start: {name}"
        if operation:
            text += f" — {operation}"
    elif status == "completed":
        text = f"{timestamp} phase completed: {name} ({elapsed_s:.1f}s)"
    elif status == "failed":
        text = f"{timestamp} phase failed: {name} ({elapsed_s:.1f}s)"
    elif status == "heartbeat":
        text = f"{timestamp} phase activity: {name}"
        if operation:
            text += f" — {operation}"
        text += " (still running)"
    else:
        text = f"{timestamp} phase progress: {name}"
        if operation:
            text += f" — {operation}"
        if completed is not None and total:
            text += f" ({completed}/{total})"
    diag(text)
    try:
        from coreenrich.workflow import workflow_control_marker

        diag(
            workflow_control_marker(
                "progress",
                phase=name,
                operation=operation,
                status=status,
                completed=completed,
                total=total,
                elapsed_s=round(elapsed_s, 3),
            )
        )
    except Exception as exc:
        diag(f"{timestamp} phase marker failed: {exc}")


def _ensure_heartbeat() -> None:
    global _heartbeat_started
    if _heartbeat_started:
        return
    _heartbeat_started = True

    def _loop() -> None:
        while not _stop_heartbeat.wait(_HEARTBEAT_SECONDS):
            with _lock:
                if not _stack:
                    continue
                frame = _stack[-1]
                now = time.monotonic()
                if now - float(frame["t0"]) < _HEARTBEAT_SECONDS:
                    continue
                if now - float(frame.get("last_emit") or 0) < _HEARTBEAT_SECONDS:
                    continue
                frame["last_emit"] = now
                snapshot = dict(frame)
            _emit(snapshot, "heartbeat")

    threading.Thread(target=_loop, name="run-progress-heartbeat", daemon=True).start()


class Phase:
    """One analysis phase. ``succeed`` and ``fail`` are safe to call once."""

    def __init__(self, name: str, operation: str = "") -> None:
        _ensure_heartbeat()
        now = time.monotonic()
        self._id = next(_ids)
        self._closed = False
        frame = {
            "id": self._id,
            "name": name,
            "operation": operation,
            "t0": now,
            "completed": None,
            "total": None,
            "last_emit": 0.0,
        }
        with _lock:
            _stack.append(frame)
            snapshot = dict(frame)
        _emit(snapshot, "start")

    def succeed(self) -> None:
        self._close("completed")

    def fail(self) -> None:
        self._close("failed")

    def _close(self, status: str) -> None:
        if self._closed:
            return
        self._closed = True
        with _lock:
            index = next(
                (pos for pos, frame in enumerate(_stack) if frame["id"] == self._id),
                None,
            )
            if index is None:
                return
            closing = []
            while len(_stack) - 1 > index:
                closing.append(_stack.pop())
            frame = _stack.pop()
        for inner in reversed(closing):
            _emit(inner, "failed", elapsed=time.monotonic() - float(inner["t0"]))
        _emit(frame, status, elapsed=time.monotonic() - float(frame["t0"]))


def open_phase(name: str, operation: str = "") -> Phase:
    return Phase(name, operation)


def progress_tick(
    operation: str,
    *,
    completed: int | None = None,
    total: int | None = None,
) -> None:
    """Record measurable progress for the innermost open phase."""
    now = time.monotonic()
    with _lock:
        if not _stack:
            return
        frame = _stack[-1]
        frame["operation"] = operation
        frame["completed"] = completed
        frame["total"] = total
        finished = (
            completed is not None and total is not None and total > 0 and completed >= total
        )
        if not finished and now - float(frame.get("last_emit") or 0) < _PROGRESS_MIN_INTERVAL:
            return
        frame["last_emit"] = now
        snapshot = dict(frame)
    _emit(snapshot, "progress")
