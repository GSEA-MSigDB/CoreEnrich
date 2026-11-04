"""GUI run-session helpers that do not depend on Qt.

MainWindow uses these to keep one active analysis, bind reports to that
run's output directory, copy credentials from the initiating tab, and
escalate stop/close from terminate to kill.
"""

from __future__ import annotations

import json
import secrets
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Literal

from coreenrich.lea_io import RUN_LOG_FILENAME
from coreenrich.lea_paths import METHOD_REPORT_PATTERNS
from coreenrich.workflow import ERROR_MARKER_PREFIX, PARTIAL_EXIT_CODE

RunKind = Literal["coreenrich", "annotate", "self_assess"]
CredentialSource = Literal["core", "annotate"]
CloseDecision = Literal["accept", "defer", "ignore"]
RunOutcome = Literal["success", "partial", "failed", "missing_report"]

OUTPUT_DIR_MARKER = " output directory: "
STOP_TERMINATE_WAIT_MS = 8000
ANNOTATE_REPORT_MANIFEST = "annotate-reports.json"
SELF_ASSESS_REPORT_BASENAME = "Self_Assessment"


@dataclass
class SharedCredentials:
    openai_key: str = ""
    hf_token: str = ""
    save_model_to_cache: bool = True
    remember_tokens: bool = False
    self_assess: bool = False


@dataclass
class ActiveRun:
    kind: RunKind
    method: str
    output_dir: Path | None = None
    log_path: Path | None = None
    temp_gmt_path: str | None = None
    stopping: bool = False
    control_token: str = field(default_factory=lambda: secrets.token_hex(32))

    def bind_output_dir(self, output_dir: str | Path) -> bool:
        from coreenrich.lea_paths import get_output_dir

        path = Path(output_dir).expanduser().resolve()
        root = get_output_dir(self.method).resolve()
        if not _path_inside_folder(path, root):
            return False
        if self.output_dir is not None and self.output_dir.resolve() != path:
            return False
        self.output_dir = path
        self.log_path = path / RUN_LOG_FILENAME
        return True


class RunArbiter:
    """Allow at most one CoreEnrich, Annotate, or self-assess worker at a time."""

    def __init__(self) -> None:
        self.active: ActiveRun | None = None

    def busy(self) -> bool:
        return self.active is not None

    def try_begin(self, run: ActiveRun) -> ActiveRun | None:
        if self.active is not None:
            return None
        self.active = run
        return run

    def finish(self, kind: RunKind | None = None) -> ActiveRun | None:
        current = self.active
        if current is None:
            return None
        if kind is not None and current.kind != kind:
            return None
        self.active = None
        return current


class CloseCoordinator:
    """Async close: defer while work is live, then accept once idle."""

    def __init__(self) -> None:
        self.state: Literal["open", "cancelling", "ready"] = "open"

    def request_close(self, *, busy: bool) -> CloseDecision:
        if self.state == "ready" or not busy:
            self.state = "ready"
            return "accept"
        if self.state == "open":
            self.state = "cancelling"
            return "defer"
        return "ignore"

    def mark_idle(self) -> bool:
        """Return True when a deferred close should now proceed."""
        if self.state == "cancelling":
            self.state = "ready"
            return True
        return False


def credentials_from_source(
    core: SharedCredentials, annotate: SharedCredentials, source: CredentialSource
) -> SharedCredentials:
    chosen = annotate if source == "annotate" else core
    return replace(chosen)


def _control_messages(text: str, expected_token: str | None) -> Iterable[dict]:
    prefix = f"{ERROR_MARKER_PREFIX}|"
    for line in (text or "").splitlines():
        if not line.startswith(prefix):
            continue
        parts = line.split("|", 2)
        if len(parts) != 3:
            continue
        token = parts[1]
        if expected_token is not None and token != expected_token:
            continue
        try:
            payload = json.loads(parts[2])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            yield payload


def parse_output_directory_marker(
    text: str, *, expected_token: str | None = None
) -> str | None:
    for payload in _control_messages(text, expected_token):
        if payload.get("type") != "output_dir":
            continue
        output_dir = str(payload.get("path") or "").strip()
        if output_dir and not any(ord(char) < 32 for char in output_dir):
            return output_dir
    return None


# Qt progress bars store the range in a signed 32-bit int. Byte totals for
# multi-gigabyte models do not fit. Counts below this stay exact.
_QT_PROGRESS_LIMIT = 1_000_000_000


def progress_bar_counts(completed: int, total: int) -> tuple[int, int, str]:
    """Return ``(maximum, value, format)`` that fit in a Qt progress bar.

    Small counts stay exact. Larger totals, such as a multi-gigabyte
    download, are scaled to a percentage computed from those counts.
    """
    if total <= 0:
        return 0, 0, ""
    done = min(int(total), max(0, int(completed)))
    whole = int(total)
    if whole <= _QT_PROGRESS_LIMIT and done <= _QT_PROGRESS_LIMIT:
        return whole, done, f"{done}/{whole}"
    percent = min(100, max(0, int(100 * done / whole)))
    return 100, percent, f"{percent}%"


def format_elapsed_seconds(elapsed_s: object) -> str:
    """Compact duration for the analysis progress line. Empty under one second."""
    if isinstance(elapsed_s, bool) or not isinstance(elapsed_s, (int, float)):
        return ""
    seconds = float(elapsed_s)
    if seconds < 1:
        return ""
    if seconds < 10:
        return f"{seconds:.1f}s"
    whole = int(round(seconds))
    if whole < 60:
        return f"{whole}s"
    minutes, secs = divmod(whole, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{minutes}m {secs:02d}s"


def format_count_detail(completed: object, total: object) -> str:
    """Human count for the progress line, or a percent when the total is huge."""
    if (
        isinstance(completed, bool)
        or isinstance(total, bool)
        or not isinstance(completed, int)
        or not isinstance(total, int)
        or total <= 0
    ):
        return ""
    _maximum, _value, label = progress_bar_counts(completed, total)
    if not label:
        return ""
    if label.endswith("%"):
        return label
    done = min(total, max(0, completed))
    percent = min(100, max(0, int(100 * done / total)))
    if 0 < percent < 100:
        return f"{done} of {total} ({percent}%)"
    return f"{done} of {total}"


def _operation_includes_count(operation: str, completed: object, total: object) -> bool:
    """True when the operation text already states this completed/total pair."""
    if not operation:
        return False
    if (
        isinstance(completed, int)
        and not isinstance(completed, bool)
        and isinstance(total, int)
        and not isinstance(total, bool)
        and f"{completed}/{total}" in operation.replace(" ", "")
    ):
        return True
    return (
        "/" in operation
        and "%" in operation
        and any(unit in operation for unit in ("KB", "MB", "GB"))
    )


def format_run_progress_text(
    phase: str,
    operation: str = "",
    *,
    status: str = "",
    completed: object = None,
    total: object = None,
    elapsed_s: object = None,
) -> str:
    """One-line analysis status shown beside the progress bar.

    The line always starts with ``Analysis Progress``. Counts, percent, and
    elapsed time are included when the progress event actually has them.
    """
    phase_text = " ".join((phase or "Analysis").split()) or "Analysis"
    operation_text = " ".join((operation or "").split())
    parts = [phase_text]
    if operation_text and operation_text.casefold() != phase_text.casefold():
        parts.append(operation_text)
    extras: list[str] = []
    count = ""
    if not _operation_includes_count(operation_text, completed, total):
        count = format_count_detail(completed, total)
    if count:
        extras.append(count)
    elapsed = format_elapsed_seconds(elapsed_s)
    if (
        not elapsed
        and status in {"completed", "failed"}
        and isinstance(elapsed_s, (int, float))
        and not isinstance(elapsed_s, bool)
        and elapsed_s >= 0
    ):
        elapsed = f"{float(elapsed_s):.1f}s"
    if elapsed:
        extras.append(elapsed)
    if status == "heartbeat" and not count:
        extras.append("still running")
    body = " — ".join(parts)
    if extras:
        body = f"{body} · " + " · ".join(extras)
    return f"Analysis Progress: {body}"


def parse_progress_marker(
    text: str, *, expected_token: str | None = None
) -> dict | None:
    """Return the last structured progress event in a stderr chunk."""
    result = None
    for payload in _control_messages(text, expected_token):
        if payload.get("type") != "progress":
            continue
        completed = payload.get("completed")
        total = payload.get("total")
        result = {
            "phase": str(payload.get("phase") or "").strip(),
            "operation": str(payload.get("operation") or "").strip(),
            "status": str(payload.get("status") or "").strip(),
            "completed": completed if isinstance(completed, int) else None,
            "total": total if isinstance(total, int) and not isinstance(total, bool) else None,
            "elapsed_s": payload.get("elapsed_s"),
        }
    return result


def parse_workflow_error_marker(
    text: str, *, expected_token: str | None = None
) -> dict | None:
    """Return the last structured worker error found in a stderr chunk/log."""
    result = None
    for payload in _control_messages(text, expected_token):
        if payload.get("type") != "error":
            continue
        exit_code_value = payload.get("exit_code")
        if isinstance(exit_code_value, bool) or not isinstance(
            exit_code_value, (int, str)
        ):
            continue
        try:
            exit_code = int(exit_code_value)
        except (TypeError, ValueError):
            continue
        result = {
            "kind": str(payload.get("kind") or "workflow").strip(),
            "exit_code": exit_code,
            "message": str(payload.get("message") or "").strip(),
        }
    return result


def visible_worker_stderr(framed: str) -> str:
    """Return complete stderr lines that are not control frames.

    Callers keep a trailing partial line out of ``framed``. Filtering only
    complete lines keeps a control token split across reads out of the log.
    """
    return "".join(
        line
        for line in str(framed or "").splitlines(keepends=True)
        if "COREENRICH_CONTROL|" not in line
    )


def _path_inside_folder(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
        return True
    except (OSError, ValueError):
        return False


def find_reports_in_output_dir(method: str, output_dir: str | Path) -> list[Path]:
    """Return one preferred report per result stem inside a single run."""
    folder = Path(output_dir)
    if not folder.is_dir():
        return []

    if (method or "").lower().strip() == "annotate":
        manifest_path = folder / ANNOTATE_REPORT_MANIFEST
        if manifest_path.is_file():
            try:
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
                if (
                    not isinstance(payload, dict)
                    or payload.get("schema_version") != 1
                    or payload.get("run_status") not in {"complete", "partial"}
                    or not isinstance(payload.get("reports"), list)
                    or not isinstance(payload.get("expected_reports"), int)
                ):
                    return []
                reports = payload["reports"]
                expected_reports = payload["expected_reports"]
                if (
                    expected_reports < len(reports)
                    or (
                        payload["run_status"] == "complete"
                        and expected_reports != len(reports)
                    )
                ):
                    return []
                ordered: list[Path] = []
                for entry in reports:
                    if not isinstance(entry, dict):
                        return []
                    html_path = folder / str(entry.get("html") or "")
                    json_path = folder / str(entry.get("json") or "")
                    if (
                        not html_path.is_file()
                        or not json_path.is_file()
                        or not _path_inside_folder(html_path, folder)
                        or not _path_inside_folder(json_path, folder)
                        or html_path.with_suffix(".json").resolve()
                        != json_path.resolve()
                        or entry.get("status") not in {"complete", "partial"}
                        or _report_run_status(json_path) != entry.get("status")
                        or html_path in ordered
                    ):
                        return []
                    ordered.append(html_path)
                return ordered
            except (OSError, json.JSONDecodeError):
                return []

    patterns = METHOD_REPORT_PATTERNS.get((method or "").lower().strip(), [])
    candidates: set[Path] = set()
    for pattern in patterns:
        candidates.update(
            path
            for path in folder.glob(pattern)
            if path.is_file() and _path_inside_folder(path, folder)
        )

    by_stem: dict[str, Path] = {}
    for candidate in sorted(candidates, key=lambda path: path.name.lower()):
        stem_key = str(candidate.with_suffix(""))
        selected = by_stem.get(stem_key)
        if selected is None or (
            candidate.suffix.lower() == ".html"
            and selected.suffix.lower() != ".html"
        ):
            by_stem[stem_key] = candidate
    return sorted(by_stem.values(), key=lambda path: path.name.lower())


def find_report_in_output_dir(method: str, output_dir: str | Path) -> Path | None:
    """Return the newest report inside one run folder, not across all runs."""
    candidates = find_reports_in_output_dir(method, output_dir)
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def run_completed_successfully(
    *,
    exit_code: int,
    crashed: bool,
    report_path: str | Path | None,
) -> bool:
    """True only for a normal zero exit that produced the current-run report."""
    return (
        classify_run_outcome(
            exit_code=exit_code,
            crashed=crashed,
            report_path=report_path,
        )
        == "success"
    )


def _report_run_status(report_path: str | Path | None) -> str | None:
    if report_path is None:
        return None
    path = Path(report_path)
    json_path = path if path.suffix.lower() == ".json" else path.with_suffix(".json")
    if not json_path.is_file():
        return None
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    status = payload.get("run_status") if isinstance(payload, dict) else None
    return status if status in {"complete", "partial"} else None


def classify_run_outcome(
    *,
    exit_code: int,
    crashed: bool,
    report_path: str | Path | Iterable[str | Path] | None,
) -> RunOutcome:
    """Classify a worker result without treating a partial report as success."""
    if crashed:
        return "failed"
    code = int(exit_code)
    if report_path is None or isinstance(report_path, (str, Path)):
        reports = [] if report_path is None else [Path(report_path)]
    else:
        reports = [Path(path) for path in report_path]
    existing_reports = [path for path in reports if path.is_file()]
    report_exists = bool(existing_reports)
    if code == PARTIAL_EXIT_CODE:
        return "partial"
    if code != 0:
        return "failed"
    if not report_exists:
        return "missing_report"
    annotate_manifests = {
        path.parent / ANNOTATE_REPORT_MANIFEST for path in existing_reports
    }
    for manifest_path in annotate_manifests:
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return "missing_report"
        if isinstance(manifest, dict) and manifest.get("run_status") == "partial":
            return "partial"
    if any(_report_run_status(path) == "partial" for path in existing_reports):
        return "partial"
    return "success"


def cooperative_stop_outcome(wait_succeeded: bool) -> str:
    """Terminate first; kill only if the wait did not finish."""
    return "terminated" if wait_succeeded else "killed"
