"""Child-process entry point for one Model Manager download.

The parent passes the job in ``COREENRICH_DOWNLOAD_JOB`` and the Hugging Face
token only in ``COREENRICH_HF_TOKEN``. Progress is one JSON object per line
on stdout. A ``cancel`` line on stdin sets the cooperative cancel event.
"""

from __future__ import annotations

import json
import os
import sys
import threading


def _ensure_worker_stdio() -> None:
    from coreenrich.lea_io import ensure_stdio_streams

    ensure_stdio_streams()


def _emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def _watch_cancel(cancel_event: threading.Event) -> None:
    try:
        for line in sys.stdin:
            if line.strip() == "cancel":
                cancel_event.set()
                return
    except Exception:
        return


def protocol_smoke_main() -> int:
    """Exercise the real worker JSON protocol without network or model access."""
    _ensure_worker_stdio()
    _emit(
        {
            "event": "smoke",
            "protocol": 1,
            "marker": "DOWNLOAD_WORKER_STDOUT_OK=1",
        }
    )
    sys.stderr.write("DOWNLOAD_WORKER_STDERR_OK=1\n")
    sys.stderr.flush()
    return 0


def main() -> int:
    _ensure_worker_stdio()
    raw = os.environ.get("COREENRICH_DOWNLOAD_JOB") or ""
    try:
        job = json.loads(raw)
    except json.JSONDecodeError as exc:
        _emit({"event": "err", "message": f"Download job was not valid JSON: {exc}"})
        return 1
    if not isinstance(job, dict):
        _emit({"event": "err", "message": "Download job must be an object."})
        return 1

    from coreenrich.gguf_utils import ensure_model_available
    from coreenrich.option_specs import HF_TOKEN_ENV

    cancel_event = threading.Event()
    threading.Thread(target=_watch_cancel, args=(cancel_event,), daemon=True).start()
    token = os.environ.get(HF_TOKEN_ENV) or None

    def on_progress(done: int, total: int | None) -> None:
        part_total = int(total or 0)
        _emit(
            {
                "event": "progress",
                "done": int(done),
                "total": part_total,
                "part_done": int(done),
                "part_total": part_total,
                "phase": "Downloading",
            }
        )

    def on_event(_event: str, message: str) -> None:
        _emit({"event": "log", "line": message})

    try:
        local_path = ensure_model_available(
            str(job.get("repo_id") or ""),
            str(job.get("filename") or ""),
            token=token,
            cache_dir=str(job.get("cache_dir") or "") or None,
            on_event=on_event,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )
    except Exception as exc:
        _emit({"event": "err", "message": str(exc)})
        return 1
    _emit({"event": "ok", "path": str(local_path)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
