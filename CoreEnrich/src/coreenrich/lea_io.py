"""Split console streams for GUI runs: model-facing text vs infrastructure diagnostics.

``transcript`` → stdout (Live Analysis / Annotate panes). ``diag`` → stderr (backend log).
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, TextIO

RUN_LOG_FILENAME = "run.log"

_run_log_path: Path | None = None


def safe_output_stem(name: str) -> str:
    """Sanitize ``name`` for filenames and append a stable short hash.

    Distinct inputs that collapse to the same sanitized stem (for example
    ``A/B`` and ``A B``) therefore still produce unique report names.
    """
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("._")
    if not safe:
        safe = "set"
    digest = hashlib.sha256(str(name).encode("utf-8")).hexdigest()[:32]
    return f"{safe}_{digest}"


def str_to_bool(value: str) -> bool:
    """Convert a string representation of truth to a boolean."""
    true_values = {"true", "1"}
    false_values = {"false", "0"}

    if value is None:
        raise ValueError("Invalid boolean string: None")
    if str(value).lower() in true_values:
        return True
    if str(value).lower() in false_values:
        return False
    raise ValueError(f"Invalid boolean string: {value}")


def _try_reconfigure_stream_utf8(stream: TextIO | None) -> None:
    if stream is None:
        return
    reconf = getattr(stream, "reconfigure", None)
    if reconf is None:
        return
    try:
        reconf(encoding="utf-8", errors="replace")
    except (OSError, ValueError, TypeError):
        pass


def _configure_stdio_utf8() -> None:
    """Avoid UnicodeEncodeError on Windows (cp1252) when model text includes Greek, math, etc."""
    for stream in (sys.stdout, sys.stderr):
        _try_reconfigure_stream_utf8(stream)


_configure_stdio_utf8()


def _format_stream_text(
    *values: Any, sep: str = " ", end: str = "\n"
) -> str:
    return sep.join(str(v) for v in values) + end


def append_run_log_at(log_path: str | Path, text: str) -> None:
    """Append to a run.log file (best-effort). GUI uses this to mirror backend-log UI text."""
    try:
        with open(log_path, "a", encoding="utf-8") as log_file:
            log_file.write(text)
            log_file.flush()
    except Exception:
        pass


def _append_run_log(text: str) -> None:
    if _run_log_path is None:
        return
    append_run_log_at(_run_log_path, text)


def begin_run_log(output_dir: str | Path, *, append: bool = False) -> Path:
    """Create or resume ``run.log`` and tee future output to it."""
    global _run_log_path
    path = Path(output_dir) / RUN_LOG_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    resuming = append and path.is_file()
    with open(path, "a" if resuming else "w", encoding="utf-8") as log_file:
        if resuming:
            log_file.write("\nCoreEnrich resumed run log\n")
            log_file.write("==========================\n")
        else:
            log_file.write("CoreEnrich run log\n")
            log_file.write("================\n")
    _run_log_path = path
    return path


def clear_run_log() -> None:
    global _run_log_path
    _run_log_path = None


def ensure_stdio_streams() -> None:
    """Reconnect stdout/stderr when a frozen noconsole process left them None."""
    for name, fd in (("stdout", 1), ("stderr", 2)):
        stream = getattr(sys, name, None)
        if stream is not None:
            continue
        replacement = None
        try:
            replacement = os.fdopen(fd, "w", encoding="utf-8", errors="replace", closefd=False)
        except Exception:
            replacement = io.StringIO()
        setattr(sys, name, replacement)


def _print_stream(
    stream: TextIO | None,
    *values: Any,
    sep: str = " ",
    end: str = "\n",
    flush: bool = True,
) -> None:
    text = _format_stream_text(*values, sep=sep, end=end)
    if stream is not None:
        try:
            stream.write(text)
        except UnicodeEncodeError:
            enc = getattr(stream, "encoding", None) or "utf-8"
            stream.write(text.encode(enc, errors="replace").decode(enc))
        except Exception:
            pass
        else:
            if flush:
                try:
                    stream.flush()
                except Exception:
                    pass
    _append_run_log(text)


def diag(*values: Any, sep: str = " ", end: str = "\n", flush: bool = True) -> None:
    _print_stream(sys.stderr, *values, sep=sep, end=end, flush=flush)


def transcript(
    *values: Any, sep: str = " ", end: str = "\n", flush: bool = True
) -> None:
    _print_stream(sys.stdout, *values, sep=sep, end=end, flush=flush)


def log_timestamp(step_description: str) -> None:
    """Log a UTC timestamped step to the active run log and stderr.

    Timestamps use ``YYYY-MM-DDTHH:MM:SSZ``.
    """
    current_time = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    diag(f"{current_time} {step_description}")
