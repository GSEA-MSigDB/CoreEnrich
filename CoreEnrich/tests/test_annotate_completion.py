"""Annotate completion uses the same dialog and footer presenter as other runs."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QMessageBox

from coreenrich.lea_gui import (
    MainWindow,
    _ANNOTATE_RUN_COPY,
    _ANALYSIS_RUN_COPY,
)


class _Host:
    def __init__(self, workflow_error=None):
        self._last_workflow_error = workflow_error
        self.logs: list[str] = []
        self.terminal: list[tuple[str, str]] = []
        self.toasts: list[tuple[str, str]] = []
        self.reports = 0

    def _append_app_log(self, text: str, mirror_to_run_log: bool = True) -> None:
        self.logs.append(text)

    def _show_run_terminal_state(self, state: str, detail: str = "") -> None:
        self.terminal.append((state, detail))

    def _show_os_toast(self, title: str, message: str, timeout_ms: int = 6000) -> None:
        self.toasts.append((title, message))

    def _load_report(self) -> None:
        self.reports += 1


def _dialogs(monkeypatch):
    shown: list[tuple] = []

    def _record(kind):
        def _call(*args, **kwargs):
            shown.append((kind, args[1], args[2]))
            return None

        return staticmethod(_call)

    monkeypatch.setattr(QMessageBox, "information", _record("information"))
    monkeypatch.setattr(QMessageBox, "warning", _record("warning"))
    monkeypatch.setattr(QMessageBox, "critical", _record("critical"))
    return shown


def test_annotate_success_sets_the_footer_and_loads_the_report(monkeypatch):
    shown = _dialogs(monkeypatch)
    host = _Host()
    MainWindow._present_run_outcome(
        host,
        "success",
        exit_code=0,
        spec=_ANNOTATE_RUN_COPY,
        on_reports=host._load_report,
    )
    assert host.reports == 1
    assert host.terminal == [("completed", "Annotate run completed.")]
    assert shown == []
    assert host.toasts[0][1] == "Annotate run completed successfully."


def test_annotate_partial_sets_the_footer_and_warns(monkeypatch):
    shown = _dialogs(monkeypatch)
    host = _Host()
    MainWindow._present_run_outcome(
        host,
        "partial",
        exit_code=2,
        spec=_ANNOTATE_RUN_COPY,
        on_reports=host._load_report,
    )
    assert host.reports == 1
    assert host.terminal[0] == ("completed", "Annotate completed with a partial report.")
    assert shown == [
        (
            "warning",
            "Partial annotation",
            _ANNOTATE_RUN_COPY.partial_dialog[1],
        )
    ]


def test_annotate_missing_report_shows_the_incomplete_run_dialog(monkeypatch):
    shown = _dialogs(monkeypatch)
    host = _Host()
    MainWindow._present_run_outcome(
        host,
        "missing_report",
        exit_code=0,
        spec=_ANNOTATE_RUN_COPY,
    )
    assert host.terminal == [
        ("failed", "The worker exited normally but no report was found for this run.")
    ]
    assert shown[0][0] == "warning"
    assert shown[0][1:] == _ANALYSIS_RUN_COPY.missing_dialog


def test_annotate_failure_uses_the_workflow_error_or_the_log_hint(monkeypatch):
    shown = _dialogs(monkeypatch)
    host = _Host({"message": "The model rejected the prompt."})
    MainWindow._present_run_outcome(
        host,
        "failed",
        exit_code=1,
        spec=_ANNOTATE_RUN_COPY,
        status_label="normal",
    )
    assert host.terminal == [("failed", "The model rejected the prompt.")]
    assert shown == [
        ("critical", "Annotation failed", "The model rejected the prompt.")
    ]

    shown.clear()
    quiet = _Host()
    MainWindow._present_run_outcome(
        quiet,
        "failed",
        exit_code=7,
        spec=_ANNOTATE_RUN_COPY,
        status_label="crashed",
    )
    assert shown == [
        ("critical", "Annotation failed", "See Live run output and Backend log")
    ]
    assert "exit_code=7" in quiet.logs[0]
    assert quiet.terminal[0][0] == "failed"
