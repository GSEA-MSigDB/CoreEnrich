"""Model Manager downloads run in a process the UI can stop."""

from __future__ import annotations

import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt, QProcess, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

from coreenrich.gui_model_manager import install_download_close_guard
from coreenrich.lea_gui import ModelDownloadProcess
from coreenrich.model_download_worker import main as download_worker_main


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _wait_until(predicate, timeout: float = 5.0) -> bool:
    app = _app()
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


def test_worker_rejects_a_bad_job(monkeypatch):
    monkeypatch.setenv("COREENRICH_DOWNLOAD_JOB", "{")
    assert download_worker_main() == 1


def test_cancel_stops_a_child_that_emits_no_progress(tmp_path):
    _app()
    worker = ModelDownloadProcess(
        canonical="local",
        repo_id="owner/model",
        filename="model.gguf",
        token=None,
        cache_dir=str(tmp_path),
    )
    worker._kill_after_ms = 200
    worker._program = sys.executable
    worker._arguments = ["-c", "import time; time.sleep(30)"]
    worker.start()
    assert _wait_until(worker.isRunning)
    worker.cancel()
    assert _wait_until(lambda: not worker.isRunning(), timeout=5.0)


def test_failed_worker_launch_is_reported_from_a_timer(monkeypatch):
    dialogs: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        staticmethod(lambda *_args, **_kwargs: dialogs.append(_args[2])),
    )
    _app()
    process = QProcess()
    process.setProgram("coreenrich-missing-worker")
    host = SimpleNamespace(
        _worker_start_attempt=None,
        _worker_start_timeout_ms=50,
        _close_coordinator=SimpleNamespace(state="open"),
        logs=[],
        finished=[],
    )
    host._worker_start_timer = QTimer()
    host._worker_start_timer.setSingleShot(True)

    def _log(text, mirror_to_run_log=True):
        host.logs.append(text)

    def _finish(kind):
        host.finished.append(kind)

    host._append_app_log = _log
    host._finish_active_run = _finish
    from coreenrich.lea_gui import MainWindow

    host._worker_start_timer.timeout.connect(
        lambda: MainWindow._report_worker_start_failure(host)
    )

    started = time.time()
    MainWindow._begin_worker_process(
        host,
        process,
        kind="coreenrich",
        failure_log="Failed to start the analysis process.\n",
        failure_message="Failed to start the analysis process.",
    )
    assert _wait_until(lambda: bool(dialogs), timeout=2.0)
    assert time.time() - started < 2.0
    assert host.finished == ["coreenrich"]
    assert dialogs == ["Failed to start the analysis process."]
    assert any("Failed to start the analysis process." in line for line in host.logs)


def test_download_process_reports_a_failed_start():
    _app()
    errors: list[str] = []
    finished: list[bool] = []
    worker = ModelDownloadProcess(
        canonical="local",
        repo_id="owner/model",
        filename="model.gguf",
        token=None,
        cache_dir=".",
    )
    worker._program = "coreenrich-missing-download-worker"
    worker._arguments = []
    worker.finished_err.connect(lambda _name, message: errors.append(message))
    worker.finished.connect(lambda: finished.append(True))
    worker.start()
    assert _wait_until(lambda: bool(finished), timeout=3.0)
    assert errors == ["Failed to start the download process."]
    assert not worker.isRunning()
    assert worker._settled is True


def test_escape_does_not_close_the_dialog_during_a_download():
    app = _app()
    running = {"value": True}
    dlg = QDialog()
    dlg.setWindowTitle("Model Manager")
    install_download_close_guard(dlg, lambda: running["value"], lambda: None)
    dlg.show()
    app.processEvents()
    QTest.keyClick(dlg, Qt.Key.Key_Escape)
    app.processEvents()
    assert dlg.isVisible()
    running["value"] = False
    QTest.keyClick(dlg, Qt.Key.Key_Escape)
    app.processEvents()
    assert not dlg.isVisible()
