"""Split console streams for GUI runs: model-facing text vs infrastructure diagnostics.

``transcript`` → stdout (Live Analysis / Annotate panes). ``diag`` → stderr (backend log).
"""

from __future__ import annotations

import sys
import time
from typing import Any, TextIO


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


def _print_stream(
    stream: TextIO | None,
    *values: Any,
    sep: str = " ",
    end: str = "\n",
    flush: bool = True,
) -> None:
    if stream is None:
        return
    text = sep.join(str(v) for v in values) + end
    try:
        stream.write(text)
    except UnicodeEncodeError:
        enc = getattr(stream, "encoding", None) or "utf-8"
        stream.write(text.encode(enc, errors="replace").decode(enc))
    if flush:
        stream.flush()


def diag(*values: Any, sep: str = " ", end: str = "\n", flush: bool = True) -> None:
    _print_stream(sys.stderr, *values, sep=sep, end=end, flush=flush)


def transcript(
    *values: Any, sep: str = " ", end: str = "\n", flush: bool = True
) -> None:
    _print_stream(sys.stdout, *values, sep=sep, end=end, flush=flush)


def log_timestamp(log_file_path: str, step_description: str) -> None:
    """Log a timestamped step description to the specified log file and emit via `diag`.

    This helper centralizes the small pattern used by the CLI for simple run timing.
    """
    current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    try:
        with open(log_file_path, "a") as log_file:
            log_file.write(f"{current_time} - {step_description}\n")
    except Exception:
        pass
    diag(f"{current_time} - {step_description}")
