"""CoreEnrich GUI. Prefer ./run_gui.sh. Direct launch re-execs into the project venv (LEA_VENV or ./.venv). Opt out: LEA_NO_VENV_REEXEC=1."""

import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import coreenrich.lea_paths as lea_paths
import coreenrich.lea_io as lea_io
import coreenrich.model_catalog as model_catalog
import coreenrich.option_specs as option_specs
from coreenrich.secret_store import (
    SecretStoreError,
    clear_token_state,
    load_token_state,
    save_token_state,
    secure_storage_backend,
)
from coreenrich.gguf_utils import (
    configure_huggingface_hub_env,
    remove_cached_model_artifacts,
)
from coreenrich.gui_run import (
    ActiveRun,
    CloseCoordinator,
    RunArbiter,
    SharedCredentials,
    STOP_TERMINATE_WAIT_MS,
    classify_run_outcome,
    credentials_from_source,
    find_report_in_output_dir,
    find_reports_in_output_dir,
    visible_worker_stderr,
    format_run_progress_text,
    parse_output_directory_marker,
    parse_progress_marker,
    parse_workflow_error_marker,
    progress_bar_counts,
)
from coreenrich.model_download import (
    FAILED,
    INTERRUPTED,
    INVALID,
    READY,
    format_transfer,
    inspect_model_status,
)
from coreenrich.gsea_parse import (
    count_by_nes_sign,
    filter_gsea_results,
    load_gsea_results_table,
)
from coreenrich.html_safety import (
    is_safe_external_url,
    neutralize_local_report_resources,
)
from coreenrich.workflow import CONTROL_TOKEN_ENV
from coreenrich.resource_limits import CANCEL_REQUEST_FILENAME
from PySide6.QtCore import (
    QByteArray,
    QEvent,
    QObject,
    QProcess,
    QProcessEnvironment,
    QSettings,
    QSignalBlocker,
    QSize,
    Qt,
    QThread,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QDesktopServices,
    QFont,
    QFontMetrics,
    QIcon,
    QPainter,
    QPalette,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStyle,
    QSystemTrayIcon,
    QTabWidget,
    QTextBrowser,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from coreenrich.gui_model_manager import ModelManagerMixin
from coreenrich.gui_report import (
    _json_results_to_html_document,
    _result_plain_text_document,
)
from coreenrich.gui_style import (
    apply_app_stylesheet,
    install_app_theme,
)

from coreenrich.version import __version__ as COREENRICH_VERSION

_WORKER_START_TIMEOUT_MS = 5000

_ICON_SEARCH_LIMIT = 7


def _preferred_icon_names() -> tuple[str, ...]:
    if sys.platform == "win32":
        return ("coreenrich.ico", "coreenrich.png", "coreenrich.icns")
    if sys.platform == "darwin":
        return ("coreenrich.icns", "coreenrich.png", "coreenrich.ico")
    return ("coreenrich.png", "coreenrich.ico", "coreenrich.icns")


def _icon_roots() -> list[Path]:
    roots: list[Path] = []
    if lea_paths.is_pyinstaller_bundle():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            roots.append(Path(meipass).resolve())
        exe_parent = Path(sys.executable).resolve().parent
        roots.append(exe_parent)
        roots.append(exe_parent / "_internal")
    else:
        start = Path(__file__).resolve().parent
        roots.extend((start, *list(start.parents)[:_ICON_SEARCH_LIMIT]))
        roots.append(Path.cwd().resolve())
    unique: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = str(root)
        if key in seen:
            continue
        seen.add(key)
        unique.append(root)
    return unique


@lru_cache(maxsize=1)
def _load_app_icon() -> QIcon:
    for root in _icon_roots():
        for name in _preferred_icon_names():
            for candidate in (root / "assets" / name, root / name):
                if not candidate.is_file():
                    continue
                icon = QIcon(str(candidate))
                if not icon.isNull():
                    return icon
    return QIcon()


def maybe_reexec_under_project_venv():
    """Re-exec under LEA_VENV or a project .venv above this file."""
    if lea_paths.is_pyinstaller_bundle():
        return
    if os.environ.get("LEA_NO_VENV_REEXEC", "").strip().lower() in ("1", "true", "yes"):
        return
    env_dir = (os.environ.get("LEA_VENV") or "").strip()
    base = Path(env_dir) if env_dir else None
    if base is None:
        start = Path(__file__).resolve().parent
        for parent in (start, *list(start.parents)[:6]):
            candidate = parent / ".venv"
            if (candidate / "pyvenv.cfg").is_file():
                base = candidate
                break
    if base is None:
        return
    if sys.platform == "win32":
        cand = base / "Scripts" / "python.exe"
        vpy = str(cand) if cand.is_file() else None
    else:
        vpy = None
        for name in ("python", "python3"):
            p = base / "bin" / name
            if p.is_file():
                vpy = str(p)
                break
    if not vpy:
        return
    try:
        if os.path.samefile(sys.executable, vpy):
            return
    except OSError:
        if os.path.normcase(os.path.realpath(sys.executable)) == os.path.normcase(
            os.path.realpath(vpy)
        ):
            return
    os.execv(vpy, [vpy] + sys.argv)


def _bootstrap_llama_runtime_env():
    """Set GPU DLL paths + LLAMA_CPP_LIB without importing ``runtime`` (avoids pandas/sklearn/… at GUI startup)."""
    import coreenrich.llama_env as llama_env

    llama_env.prepare_llama_cpp_environment()


def _qprocess_environment_for_children() -> QProcessEnvironment:
    """Child processes inherit CUDA/Vulkan linker paths and avoid ~/.local shadowing the project venv."""
    env = QProcessEnvironment.systemEnvironment()
    for key in (
        "VULKAN_SDK",
        "LLAMA_CPP_LIB",
        "PATH",
        "LD_LIBRARY_PATH",
        "CMAKE_ARGS",
    ):
        val = os.environ.get(key)
        if val:
            env.insert(key, val)
    env.insert("PYTHONNOUSERSITE", "1")
    mpl = os.environ.get("MPLCONFIGDIR")
    if mpl:
        env.insert("MPLCONFIGDIR", mpl)
    env.insert("MPLBACKEND", "Agg")
    env.insert("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    env.insert("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from coreenrich.lea_paths import NETWORK_SESSION_ENV, begin_network_session

    env.insert(NETWORK_SESSION_ENV, begin_network_session())
    return env


def _insert_secret_env(
    env: QProcessEnvironment, openai_key: str, hf_token: str
) -> None:
    if openai_key.strip():
        env.insert(option_specs.OPENAI_KEY_ENV, openai_key.strip())
    if hf_token.strip():
        env.insert(option_specs.HF_TOKEN_ENV, hf_token.strip())


_BACKEND_LOG_ANSI_RE = re.compile(r"(?:\x1b[@-Z\\-_]|\x1b\[[0-?]*[ -/]*[@-~])")
_BACKEND_LOG_TEXT_SUBS = str.maketrans(
    {
        "\u2192": "->",
        "\u2026": "...",
        "\u2014": "--",
        "\u2013": "-",
        "\u00a0": " ",
    }
)


def _sanitize_backend_log_text(s: str) -> str:
    """Strip terminal escapes and odd Unicode so the Backend log reads as plain text (Windows/Qt)."""
    if not s:
        return s
    s = _BACKEND_LOG_ANSI_RE.sub("", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = s.translate(_BACKEND_LOG_TEXT_SUBS)
    return s


class GseaLoadThread(QThread):
    """Load a GSEA results.edb table off the UI thread."""

    finished_ok = Signal(object, str)
    finished_err = Signal(str, str)

    def __init__(self, zip_or_dir: str, parent=None):
        super().__init__(parent)
        self.zip_or_dir = zip_or_dir

    def run(self):
        path = self.zip_or_dir
        if self.isInterruptionRequested():
            return
        try:
            df = load_gsea_results_table(path)
            if self.isInterruptionRequested():
                return
            self.finished_ok.emit(df, path)
        except Exception as e:
            if self.isInterruptionRequested():
                return
            self.finished_err.emit(str(e), path)


class ModelDownloadProcess(QObject):
    """Download one model in a child process the UI can terminate."""

    finished_ok = Signal(str, str)
    finished_err = Signal(str, str)
    progress = Signal(object, object, object, object, str)
    log_line = Signal(str)
    finished = Signal()

    def __init__(
        self,
        canonical: str,
        repo_id: str,
        filename: str,
        token: str | None,
        cache_dir: str,
    ):
        super().__init__()
        self._canonical = canonical
        self._repo_id = repo_id
        self._filename = filename
        self._token = token
        self._cache_dir = cache_dir
        self._reported = False
        self._settled = False
        self._cancel_requested = False
        self._kill_after_ms = STOP_TERMINATE_WAIT_MS
        self._stdout = ""
        self._program: str | None = None
        self._arguments: list[str] | None = None
        self._process = QProcess(self)
        if sys.platform == "win32":
            set_modifier = getattr(
                self._process, "setCreateProcessArgumentsModifier", None
            )
            if callable(set_modifier):
                create_no_window = int(
                    getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                )
                set_modifier(
                    lambda args, _flag=create_no_window: setattr(
                        args, "flags", args.flags | _flag
                    )
                )
        self._process.setProcessChannelMode(QProcess.SeparateChannels)
        self._process.readyReadStandardOutput.connect(self._read_stdout)
        self._process.readyReadStandardError.connect(self._read_stderr)
        self._process.errorOccurred.connect(self._on_process_error)
        self._process.finished.connect(self._on_finished)
        self._kill_timer = QTimer(self)
        self._kill_timer.setSingleShot(True)
        self._kill_timer.timeout.connect(self._kill_if_running)

    def isRunning(self) -> bool:
        return self._process.state() != QProcess.NotRunning

    def _command(self) -> tuple[str, list[str]]:
        if self._program is not None and self._arguments is not None:
            return self._program, list(self._arguments)
        if lea_paths.is_pyinstaller_bundle():
            return str(lea_paths.frozen_runtime_executable()), ["--lea-download-model"]
        return sys.executable, ["-u", "-m", "coreenrich.model_download_worker"]

    def start(self) -> None:
        from coreenrich.option_specs import HF_TOKEN_ENV

        job = json.dumps(
            {
                "repo_id": self._repo_id,
                "filename": self._filename,
                "cache_dir": self._cache_dir,
            }
        )
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("COREENRICH_DOWNLOAD_JOB", job)
        if self._token:
            env.insert(HF_TOKEN_ENV, self._token)
        elif env.contains(HF_TOKEN_ENV):
            env.remove(HF_TOKEN_ENV)
        self._process.setProcessEnvironment(env)
        program, arguments = self._command()
        self._process.start(program, arguments)

    def cancel(self) -> None:
        if not self.isRunning():
            return
        self._cancel_requested = True
        self._process.write(b"cancel\n")
        self._process.terminate()
        if not self._kill_timer.isActive():
            self._kill_timer.start(self._kill_after_ms)

    def _kill_if_running(self) -> None:
        if self.isRunning():
            self._process.kill()

    def _read_stdout(self) -> None:
        self._stdout += bytes(self._process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        while "\n" in self._stdout:
            line, self._stdout = self._stdout.split("\n", 1)
            self._handle_line(line.strip())

    def _read_stderr(self) -> None:
        text = bytes(self._process.readAllStandardError()).decode(
            "utf-8", errors="replace"
        )
        if text:
            self.log_line.emit(text if text.endswith("\n") else text + "\n")

    def _handle_line(self, line: str) -> None:
        if not line:
            return
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            self.log_line.emit(line + "\n")
            return
        event = str(payload.get("event") or "")
        if event == "progress":
            self.progress.emit(
                payload.get("done"),
                payload.get("total"),
                payload.get("part_done"),
                payload.get("part_total"),
                str(payload.get("phase") or "Downloading"),
            )
            return
        if event == "log":
            text = str(payload.get("line") or "")
            self.log_line.emit(text if text.endswith("\n") else text + "\n")
            return
        if event == "ok":
            self._reported = True
            self.finished_ok.emit(self._canonical, str(payload.get("path") or ""))
            return
        if event == "err":
            self._reported = True
            self.finished_err.emit(self._canonical, str(payload.get("message") or ""))

    def _on_process_error(self, error) -> None:
        # FailedToStart does not emit finished(). Crashes do, so leave those
        # to _on_finished and avoid a second completion signal.
        if error == QProcess.ProcessError.FailedToStart:
            self._on_finished(-1, QProcess.ExitStatus.NormalExit)

    def _on_finished(self, exit_code: int, _status) -> None:
        if self._settled:
            return
        self._settled = True
        self._read_stdout()
        self._read_stderr()
        self._kill_timer.stop()
        if not self._reported:
            from coreenrich.model_download import (
                DownloadCancelled,
                user_message_for_error,
            )

            if self._cancel_requested:
                message = user_message_for_error(
                    DownloadCancelled("Download cancelled.")
                )
            elif exit_code < 0:
                message = "Failed to start the download process."
            else:
                message = f"Download process exited {exit_code}."
            self._reported = True
            self.finished_err.emit(self._canonical, message)
        self.finished.emit()


_GET_MODELS_LABEL = "Get Models"
_GET_MODELS_BUSY_LABEL = "Getting Models..."
_GET_MODELS_TOOLTIP = (
    "Add this account's current OpenAI chat models to the model list."
)


_DETACHED_QTHREADS: list[QThread] = []


def _detach_qthread(thread: QThread) -> None:
    """Keep a running thread alive after the window drops its reference."""
    if not thread.isRunning():
        thread.deleteLater()
        return
    _DETACHED_QTHREADS.append(thread)

    def _release() -> None:
        try:
            _DETACHED_QTHREADS.remove(thread)
        except ValueError:
            pass

    thread.finished.connect(_release)


class OpenAiModelsThread(QThread):
    """Fetch OpenAI chat model ids without blocking the GUI thread."""

    finished_ok = Signal(list)
    finished_err = Signal(str)

    def __init__(self, api_key: str):
        super().__init__()
        self._api_key = api_key

    def run(self):
        try:
            self.finished_ok.emit(
                model_catalog.fetch_openai_model_ids(self._api_key)
            )
        except Exception as exc:
            self.finished_err.emit(str(exc))


class HfListRepoFilesThread(QThread):
    finished_ok = Signal(list)
    finished_err = Signal(str)

    def __init__(self, repo_id: str):
        super().__init__()
        self._repo_id = repo_id

    def run(self):
        try:
            configure_huggingface_hub_env()
            from huggingface_hub import HfApi

            self.finished_ok.emit(HfApi().list_repo_files(self._repo_id))
        except Exception as exc:
            self.finished_err.emit(str(exc))


_REPORT_VIEWER_BASE_PT = 10  # ~14px; use pt (not CSS px) so QTextBrowser zoomIn scales body text
_RESULT_FILE_MAX_BYTES = 64 * 1024 * 1024

_RESULT_VIEW_EMPTY_PROP = "lea_rv_empty"
_RESULT_VIEW_ZOOM_PROP = "lea_rv_zoom_steps"
_RESULT_VIEW_PATH_PROP = "lea_rv_path"
_RESULT_VIEW_ABOUT_BLANK = QUrl("about:blank")


def _configure_result_text_browser(browser: QTextBrowser) -> None:
    font = browser.font()
    font.setPointSize(_REPORT_VIEWER_BASE_PT)
    browser.setFont(font)


def _set_result_widget_empty_state(widget, is_empty: bool) -> None:
    widget.setProperty(_RESULT_VIEW_EMPTY_PROP, bool(is_empty))


def _set_result_widget_html(
    widget,
    html_doc: str,
    base_url: QUrl | None = None,
    report_dir: Path | None = None,
) -> None:
    html_doc = neutralize_local_report_resources(html_doc, report_dir=report_dir)
    if isinstance(widget, QTextBrowser):
        if base_url is not None:
            widget.document().setBaseUrl(base_url)
        widget.setHtml(html_doc)


def _set_result_widget_text(widget, text: str) -> None:
    if isinstance(widget, QTextBrowser):
        widget.setPlainText(text)


def _read_result_text(path: str | Path) -> str:
    """Read one UTF-8 result without allowing an unbounded GUI allocation."""
    target = Path(path)
    with target.open("rb") as handle:
        data = handle.read(_RESULT_FILE_MAX_BYTES + 1)
    if len(data) > _RESULT_FILE_MAX_BYTES:
        raise ValueError(
            f"Result file exceeds the {_RESULT_FILE_MAX_BYTES} byte display limit."
        )
    return data.decode("utf-8")


def _saved_html_report_path(path: Path) -> Path | None:
    """Return the on-disk HTML report for this result, if one exists."""
    suffix = path.suffix.lower()
    if suffix in {".html", ".htm"}:
        return path if path.is_file() else None
    for html_suffix in (".html", ".htm"):
        candidate = path.with_suffix(html_suffix)
        if candidate.is_file():
            return candidate
    return None


def _load_path_into_result_view(result_widget, file_path: str) -> bool:
    """Load a result file into the Results tab (QTextBrowser). Returns True on success."""
    path = str(Path(file_path).expanduser().absolute())
    if not isinstance(result_widget, QTextBrowser):
        return False
    try:
        saved_html = _saved_html_report_path(Path(path))
        if saved_html is not None:
            _set_result_widget_html(
                result_widget,
                _read_result_text(saved_html),
                _RESULT_VIEW_ABOUT_BLANK,
                report_dir=saved_html.parent,
            )
            _set_result_widget_empty_state(result_widget, False)
            result_widget.setProperty(_RESULT_VIEW_PATH_PROP, path)
            return True
        if path.lower().endswith(".json"):
            data = json.loads(_read_result_text(path))
            if isinstance(data, dict) and (
                "analysis" in data or "themes" in data or "themes_reasoning" in data
            ):
                doc = _json_results_to_html_document(data, path)
                base = _RESULT_VIEW_ABOUT_BLANK
            else:
                doc = _result_plain_text_document(json.dumps(data, indent=2))
                base = None
            _set_result_widget_html(
                result_widget,
                doc,
                base,
                report_dir=Path(path).parent,
            )
            _set_result_widget_empty_state(result_widget, False)
            result_widget.setProperty(_RESULT_VIEW_PATH_PROP, path)
            return True
        raw = _read_result_text(path)
        _set_result_widget_text(result_widget, raw)
        _set_result_widget_empty_state(result_widget, False)
        result_widget.setProperty(_RESULT_VIEW_PATH_PROP, path)
        return True
    except Exception as e:
        msg = f"Failed to load file: {e}"
        _set_result_widget_text(result_widget, msg)
        _set_result_widget_empty_state(result_widget, False)
        result_widget.setProperty(_RESULT_VIEW_PATH_PROP, "")
        return False


class ResultsViewer(QWidget):
    """Holds a tab for each open result; new analyses open a new tab."""

    _EMPTY_TAB_PLACEHOLDER_TEXT = (
        "No results loaded. Run an analysis, or browse a previous report; "
        "each completed run opens a new tab automatically."
    )
    _ZOOM_MIN = 50
    _ZOOM_MAX = 200
    _ZOOM_STEP = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self._zoom_pct = 100
        self._layout = QVBoxLayout(self)
        self._tab_widget = QTabWidget(self)
        self._tab_widget.setTabsClosable(True)
        self._tab_widget.setMovable(True)
        self._tab_widget.setDocumentMode(True)
        self._tab_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._tab_widget.tabCloseRequested.connect(
            self._on_tab_close_requested)
        self._tab_widget.currentChanged.connect(self._on_tab_changed)
        self._next_tab_id = 1
        self._placeholder_tab_index: int | None = None
        self._layout.addWidget(self._tab_widget, 1)

        zoom_row = QHBoxLayout()
        zoom_row.setContentsMargins(4, 4, 8, 4)
        self._open_in_browser_btn = QPushButton("Open in Browser", self)
        self._open_in_browser_btn.setToolTip(
            "Open the current report in your default web browser."
        )
        self._open_in_browser_btn.clicked.connect(
            self._open_current_result_in_browser
        )
        zoom_row.addWidget(self._open_in_browser_btn)
        zoom_row.addStretch()
        zoom_row.addWidget(QLabel("Font size:", self))
        self._zoom_down_btn = QPushButton("−", self)
        self._zoom_down_btn.setFixedSize(28, 24)
        self._zoom_down_btn.setToolTip("Decrease font size")
        self._zoom_down_btn.clicked.connect(self._zoom_out)
        zoom_row.addWidget(self._zoom_down_btn)
        self._zoom_pct_label = QLabel("100%", self)
        self._zoom_pct_label.setMinimumWidth(44)
        self._zoom_pct_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        zoom_row.addWidget(self._zoom_pct_label)
        self._zoom_up_btn = QPushButton("+", self)
        self._zoom_up_btn.setFixedSize(28, 24)
        self._zoom_up_btn.setToolTip("Increase font size")
        self._zoom_up_btn.clicked.connect(self._zoom_in)
        zoom_row.addWidget(self._zoom_up_btn)
        self._layout.addLayout(zoom_row)
        self._refresh_zoom_controls()

        self._add_placeholder_tab(mak_current=True)
        self._refresh_open_in_browser_button()

    def refresh_theme(self) -> None:
        """Reload open reports so in-app HTML follows the current palette."""
        for i in range(self._tab_widget.count()):
            widget = self._tab_widget.widget(i)
            if widget is None:
                continue
            path = widget.property(_RESULT_VIEW_PATH_PROP)
            if path:
                _load_path_into_result_view(widget, str(path))
                self._sync_browser_zoom(widget)
            elif self._result_view_shows_empty_placeholder(widget):
                self._reset_result_tab_to_placeholder(widget)
        self._refresh_open_in_browser_button()

    def _refresh_zoom_controls(self) -> None:
        self._zoom_pct_label.setText(f"{self._zoom_pct}%")
        self._zoom_down_btn.setEnabled(self._zoom_pct > self._ZOOM_MIN)
        self._zoom_up_btn.setEnabled(self._zoom_pct < self._ZOOM_MAX)

    @staticmethod
    def _browser_zoom_steps(widget) -> int:
        stored = widget.property(_RESULT_VIEW_ZOOM_PROP)
        return 0 if stored is None else int(stored)

    def _zoom_steps_for_pct(self, pct: int) -> int:
        return (pct - 100) // self._ZOOM_STEP

    def _sync_browser_zoom(self, widget) -> None:
        if widget is None:
            return
        target_steps = self._zoom_steps_for_pct(self._zoom_pct)
        current_steps = self._browser_zoom_steps(widget)
        if current_steps == target_steps:
            return
        diff = target_steps - current_steps
        if isinstance(widget, QTextBrowser):
            if diff > 0:
                widget.zoomIn(diff)
            else:
                widget.zoomOut(-diff)
        widget.setProperty(_RESULT_VIEW_ZOOM_PROP, target_steps)

    def _apply_zoom_all_tabs(self) -> None:
        for i in range(self._tab_widget.count()):
            self._sync_browser_zoom(self._tab_widget.widget(i))
        self._refresh_zoom_controls()

    def _zoom_in(self) -> None:
        if self._zoom_pct >= self._ZOOM_MAX:
            return
        self._zoom_pct = min(self._ZOOM_MAX, self._zoom_pct + self._ZOOM_STEP)
        self._apply_zoom_all_tabs()

    def _zoom_out(self) -> None:
        if self._zoom_pct <= self._ZOOM_MIN:
            return
        self._zoom_pct = max(self._ZOOM_MIN, self._zoom_pct - self._ZOOM_STEP)
        self._apply_zoom_all_tabs()

    def _on_tab_changed(self, _index: int) -> None:
        self._sync_browser_zoom(self._tab_widget.currentWidget())
        self._refresh_open_in_browser_button()

    def _active_result_path(self) -> Path | None:
        widget = self._tab_widget.currentWidget()
        if widget is None:
            return None
        path = widget.property(_RESULT_VIEW_PATH_PROP)
        if not path:
            return None
        return Path(str(path))

    def _active_result_html_path(self) -> Path | None:
        path = self._active_result_path()
        if path is None:
            return None
        return _saved_html_report_path(path)

    def _refresh_open_in_browser_button(self) -> None:
        self._open_in_browser_btn.setEnabled(self._active_result_html_path() is not None)

    def _open_current_result_in_browser(self) -> None:
        html_path = self._active_result_html_path()
        if html_path is None:
            QMessageBox.warning(
                self,
                "No HTML report",
                "No HTML report file is available for the selected tab.",
            )
            self._refresh_open_in_browser_button()
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(html_path))):
            QMessageBox.warning(
                self,
                "Open failed",
                "CoreEnrich could not open this report in a web browser.",
            )
        self._refresh_open_in_browser_button()

    @staticmethod
    def _result_view_shows_empty_placeholder(w) -> bool:
        p = w.property(_RESULT_VIEW_EMPTY_PROP)
        if p is not None:
            return bool(p)
        return isinstance(w, QTextBrowser) and not w.toPlainText().strip()

    def _reset_result_tab_to_placeholder(self, w) -> None:
        if isinstance(w, QTextBrowser):
            w.clear()
            w.setPlaceholderText(self._EMPTY_TAB_PLACEHOLDER_TEXT)
        _set_result_widget_empty_state(w, True)
        w.setProperty(_RESULT_VIEW_PATH_PROP, "")

    def _make_result_browser(self):
        br = QTextBrowser(self)
        br.setReadOnly(True)
        br.setOpenExternalLinks(False)
        br.setOpenLinks(False)
        br.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        br.setLineWrapMode(QTextBrowser.LineWrapMode.WidgetWidth)
        br.anchorClicked.connect(
            lambda url, browser=br: self._open_safe_result_link(browser, url)
        )
        br.setPlaceholderText("No file loaded in this tab.")
        _configure_result_text_browser(br)
        br.setProperty(_RESULT_VIEW_ZOOM_PROP, 0)
        _set_result_widget_empty_state(br, True)
        return br

    def _open_safe_result_link(self, browser: QTextBrowser, url: QUrl) -> None:
        if not url.scheme() and url.fragment():
            browser.scrollToAnchor(url.fragment())
            return
        target = url.toString()
        if is_safe_external_url(target):
            QDesktopServices.openUrl(url)
            return
        QMessageBox.warning(
            self,
            "Blocked Link",
            "CoreEnrich blocked a non-HTTP(S) link in this report.",
        )

    def _default_tab_label(self) -> str:
        n = self._next_tab_id
        self._next_tab_id += 1
        return f"Result {n}"

    def _resync_sole_empty_tab_title(self) -> str:
        self._next_tab_id = 2
        return "Result 1"

    def _on_tab_close_requested(self, index: int):
        if self._tab_widget.count() == 1:
            w = self._tab_widget.widget(0)
            if isinstance(w, QTextBrowser):
                self._reset_result_tab_to_placeholder(w)
                self._tab_widget.setTabText(
                    0, self._resync_sole_empty_tab_title())
                self._placeholder_tab_index = 0
                self._refresh_open_in_browser_button()
                return
        if self._placeholder_tab_index is not None:
            if index < self._placeholder_tab_index:
                self._placeholder_tab_index -= 1
            elif index == self._placeholder_tab_index:
                self._placeholder_tab_index = None
        self._tab_widget.removeTab(index)
        if self._tab_widget.count() == 0:
            with QSignalBlocker(self._tab_widget):
                self._add_placeholder_tab(
                    mak_current=True, resync_first_result_id=True)
        self._refresh_open_in_browser_button()

    def _add_placeholder_tab(
        self, mak_current: bool, *, resync_first_result_id: bool = False
    ) -> int:
        browser = self._make_result_browser()
        self._reset_result_tab_to_placeholder(browser)
        if resync_first_result_id:
            label = self._resync_sole_empty_tab_title()
        else:
            label = self._default_tab_label()
        idx = self._tab_widget.addTab(browser, label)
        self._placeholder_tab_index = idx
        self._sync_browser_zoom(browser)
        if mak_current:
            self._tab_widget.setCurrentIndex(idx)
        return idx

    @staticmethod
    def _uniquify_tab_title(tab_widget: QTabWidget, base: str) -> str:
        existing = {tab_widget.tabText(i) for i in range(tab_widget.count())}
        if base not in existing:
            return base
        n = 2
        while f"{base} ({n})" in existing:
            n += 1
        return f"{base} ({n})"

    def add_result_tab(
        self,
        file_path: str | None,
        title: str | None = None,
        make_current: bool = True,
        replace_if_placeholder: bool = True,
    ) -> int:
        """
        If file_path is set, show that result in a new tab (or replace a single
        welcome placeholder tab when replace_if_placeholder and it is still empty).
        If file_path is None, add a new blank result tab.
        """
        if file_path is None:
            idx = self._add_placeholder_tab(mak_current=make_current)
            self._refresh_open_in_browser_button()
            return idx

        path = str(Path(file_path).expanduser().absolute())
        tab_base = title or os.path.basename(path) or "Result"
        if replace_if_placeholder and self._placeholder_tab_index is not None:
            idx = self._placeholder_tab_index
            w = self._tab_widget.widget(idx)
            if self._result_view_shows_empty_placeholder(w):
                _load_path_into_result_view(w, path)
                self._sync_browser_zoom(w)
                self._tab_widget.setTabText(
                    idx, self._uniquify_tab_title(self._tab_widget, tab_base)
                )
                self._placeholder_tab_index = None
                if make_current:
                    self._tab_widget.setCurrentIndex(idx)
                self._refresh_open_in_browser_button()
                return idx

        browser = self._make_result_browser()
        _load_path_into_result_view(browser, path)
        tab_title = self._uniquify_tab_title(self._tab_widget, tab_base)
        idx = self._tab_widget.addTab(browser, tab_title)
        self._sync_browser_zoom(browser)
        if make_current:
            self._tab_widget.setCurrentIndex(idx)
        self._refresh_open_in_browser_button()
        return idx


class CoreEnrichTab(QWidget):
    _FILTER_PREVIEW_EMPTY = (
        "Select a GSEA results ZIP or folder to preview set counts."
    )

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self._gsea_results_df = None
        self._gsea_load_path = ""
        self._gsea_load_thread: GseaLoadThread | None = None
        self._gsea_load_threads: list[GseaLoadThread] = []
        self._gsea_load_generation = 0
        self._experimental_enabled = False
        self._filter_preview_timer = QTimer(self)
        self._filter_preview_timer.setSingleShot(True)
        self._filter_preview_timer.setInterval(150)
        self._filter_preview_timer.timeout.connect(self._update_filter_preview)
        self._path_load_timer = QTimer(self)
        self._path_load_timer.setSingleShot(True)
        self._path_load_timer.setInterval(400)
        self._path_load_timer.timeout.connect(self._load_gsea_results_for_path)

        param_layout = QVBoxLayout(self)
        param_layout.setContentsMargins(12, 12, 12, 12)
        param_layout.setSpacing(14)

        files_group, self._core_files_form = MainWindow._make_group_form(
            "Input files")
        self.zip_path = QLineEdit(self)
        self._zip_picker_row = MainWindow._make_picker_row(
            self.zip_path,
            "Browse…",
            controller.browse_zip,
            placeholder=option_specs.CORE_ZIP_PICKER_PLACEHOLDER,
            button_tooltip="Choose a GSEA results ZIP or extracted folder.",
        )
        MainWindow._add_labeled_row(
            self._core_files_form,
            option_specs.ZIP_INPUT_LABEL,
            self._zip_picker_row,
            option_specs.ZIP_INPUT_HELP,
        )
        self.zip_path.textChanged.connect(self._on_zip_path_changed)
        self.zip_path.editingFinished.connect(self._load_gsea_results_for_path)

        self.gct_path = QLineEdit(self)
        self._gct_picker_row = MainWindow._make_picker_row(
            self.gct_path,
            "Browse…",
            controller.browse_gct,
            placeholder=option_specs.CORE_GCT_PICKER_PLACEHOLDER,
            button_tooltip="Choose a GCT file (required for LERA).",
        )
        MainWindow._add_labeled_row(
            self._core_files_form,
            option_specs.GCT_INPUT_LABEL,
            self._gct_picker_row,
            option_specs.GCT_INPUT_HELP,
        )
        param_layout.addWidget(files_group)

        analysis_group, self._core_analysis_form = MainWindow._make_group_form(
            "Analysis settings"
        )
        self.method = QComboBox(self)
        MainWindow._configure_choice_widget(
            self.method, option_specs.CORE_METHOD_SPEC)
        self.method.currentTextChanged.connect(
            controller._update_coreenrich_method_state)
        MainWindow._add_labeled_row(
            self._core_analysis_form,
            option_specs.CORE_METHOD_SPEC.label,
            self.method,
            option_specs.CORE_METHOD_SPEC.help,
        )

        self.geneinfo = QComboBox(self)
        MainWindow._configure_choice_widget(
            self.geneinfo, option_specs.GENEINFO_SPEC)
        MainWindow._add_labeled_row(
            self._core_analysis_form,
            option_specs.GENEINFO_SPEC.label,
            self.geneinfo,
            option_specs.GENEINFO_SPEC.help,
        )

        self.organism = QComboBox(self)
        MainWindow._configure_choice_widget(
            self.organism, option_specs.ORGANISM_SPEC)
        MainWindow._add_labeled_row(
            self._core_analysis_form,
            option_specs.ORGANISM_SPEC.label,
            self.organism,
            option_specs.ORGANISM_SPEC.help,
        )

        self.nes_mode = QComboBox(self)
        MainWindow._configure_choice_widget(
            self.nes_mode, option_specs.NES_FILTER_MODE_SPEC
        )
        MainWindow._add_labeled_row(
            self._core_analysis_form,
            option_specs.NES_FILTER_MODE_SPEC.label,
            self.nes_mode,
            option_specs.NES_FILTER_MODE_SPEC.help,
        )
        self.nes_mode.currentTextChanged.connect(self._update_nes_filter_mode_state)
        self.nes_mode.currentTextChanged.connect(self._schedule_filter_preview)

        self.nes_percentile = QSpinBox(self)
        MainWindow._configure_numeric_widget(
            self.nes_percentile, option_specs.NES_PERCENTILE_SPEC
        )
        MainWindow._add_labeled_row(
            self._core_analysis_form,
            option_specs.NES_PERCENTILE_SPEC.label,
            self.nes_percentile,
            option_specs.NES_PERCENTILE_SPEC.help,
        )

        self.nes = QDoubleSpinBox(self)
        MainWindow._configure_numeric_widget(self.nes, option_specs.NES_SPEC)
        MainWindow._add_labeled_row(
            self._core_analysis_form,
            option_specs.NES_SPEC.label,
            self.nes,
            option_specs.NES_SPEC.help,
        )

        self.pval = QDoubleSpinBox(self)
        MainWindow._configure_numeric_widget(self.pval, option_specs.PVAL_SPEC)
        MainWindow._add_labeled_row(
            self._core_analysis_form,
            option_specs.PVAL_SPEC.label,
            self.pval,
            option_specs.PVAL_SPEC.help,
        )

        self.fdr = QDoubleSpinBox(self)
        MainWindow._configure_numeric_widget(self.fdr, option_specs.FDR_SPEC)
        MainWindow._add_labeled_row(
            self._core_analysis_form,
            option_specs.FDR_SPEC.label,
            self.fdr,
            option_specs.FDR_SPEC.help,
        )

        self.filter_preview = QLabel(self._FILTER_PREVIEW_EMPTY, self)
        self.filter_preview.setObjectName("formNote")
        self.filter_preview.setWordWrap(True)
        MainWindow._add_widget_row(
            self._core_analysis_form,
            self.filter_preview,
            option_specs.FILTER_PREVIEW_HELP,
            accessible_name="Selected gene-set counts",
        )
        self.nes_percentile.valueChanged.connect(self._schedule_filter_preview)
        self.nes.valueChanged.connect(self._schedule_filter_preview)
        self.pval.valueChanged.connect(self._schedule_filter_preview)
        self.fdr.valueChanged.connect(self._schedule_filter_preview)
        self._update_nes_filter_mode_state()

        self.cluster_max = QSpinBox(self)
        MainWindow._configure_numeric_widget(
            self.cluster_max, option_specs.CLUSTER_MAX_SPEC
        )
        MainWindow._add_labeled_row(
            self._core_analysis_form,
            option_specs.CLUSTER_MAX_SPEC.label,
            self.cluster_max,
            option_specs.CLUSTER_MAX_SPEC.help,
        )

        self.cluster_method = QComboBox(self)
        MainWindow._configure_choice_widget(
            self.cluster_method, option_specs.CLUSTER_METHOD_SPEC
        )
        self.cluster_method.currentTextChanged.connect(
            controller._update_coreenrich_method_state
        )
        MainWindow._add_labeled_row(
            self._core_analysis_form,
            option_specs.CLUSTER_METHOD_SPEC.label,
            self.cluster_method,
            option_specs.CLUSTER_METHOD_SPEC.help,
        )

        self.lea_core = QComboBox(self)
        MainWindow._configure_choice_widget(
            self.lea_core, option_specs.LEA_CORE_SPEC)
        MainWindow._add_labeled_row(
            self._core_analysis_form,
            option_specs.LEA_CORE_SPEC.label,
            self.lea_core,
            option_specs.LEA_CORE_SPEC.help,
        )
        param_layout.addWidget(analysis_group)

        runtime_group, self._core_runtime_form = MainWindow._make_group_form(
            "Model and runtime"
        )
        self.model = MainWindow._make_model_combo(self)
        MainWindow._add_labeled_row(
            self._core_runtime_form,
            option_specs.MODEL_LABEL,
            self.model,
            option_specs.MODEL_GUI_HELP,
        )

        (
            self.key,
            self.hf_token,
            self.remember_tokens,
            self.clear_saved_tokens_btn,
            self.get_models_btn,
        ) = MainWindow._add_credential_block(
            self._core_runtime_form,
            self,
            on_get_models=controller.fetch_openai_models,
        )
        self.remember_tokens.toggled.connect(
            lambda checked: controller.on_shared_remember_toggled(checked, "core")
        )
        self.clear_saved_tokens_btn.clicked.connect(
            lambda _checked=False: controller.clear_saved_tokens()
        )
        param_layout.addWidget(runtime_group)

        advanced_section, self._core_advanced_form = MainWindow._make_collapsible_section(
            "Advanced"
        )
        self._advanced_section = advanced_section
        self.self_assess = QCheckBox("Run self-assessment", self)
        self.self_assess.setChecked(option_specs.SELF_ASSESS_SPEC.gui_default)
        self.self_assess.toggled.connect(controller.on_self_assess_toggled)
        MainWindow._add_widget_row(
            self._core_advanced_form,
            self.self_assess,
            option_specs.SELF_ASSESS_SPEC.help,
        )

        self.save_model_to_cache = QCheckBox("Save model to cache", self)
        self.save_model_to_cache.setChecked(
            option_specs.SAVE_MODEL_TO_CACHE_SPEC.gui_default)
        self.save_model_to_cache.toggled.connect(
            controller.on_save_model_to_cache_toggled
        )
        MainWindow._add_widget_row(
            self._core_advanced_form,
            self.save_model_to_cache,
            option_specs.SAVE_MODEL_TO_CACHE_SPEC.help,
        )

        self.seed = QSpinBox(self)
        MainWindow._configure_numeric_widget(self.seed, option_specs.SEED_SPEC)
        MainWindow._add_labeled_row(
            self._core_advanced_form,
            option_specs.SEED_SPEC.label,
            self.seed,
            option_specs.SEED_SPEC.help,
        )

        self.temp = QDoubleSpinBox(self)
        MainWindow._configure_numeric_widget(self.temp, option_specs.TEMP_SPEC)
        MainWindow._add_labeled_row(
            self._core_advanced_form,
            option_specs.TEMP_SPEC.label,
            self.temp,
            option_specs.TEMP_SPEC.help,
        )

        self.pos_phen = QLineEdit(self)
        MainWindow._add_labeled_row(
            self._core_advanced_form,
            option_specs.POS_PHEN_LABEL,
            self.pos_phen,
            option_specs.POS_PHEN_HELP,
        )

        self.neg_phen = QLineEdit(self)
        MainWindow._add_labeled_row(
            self._core_advanced_form,
            option_specs.NEG_PHEN_LABEL,
            self.neg_phen,
            option_specs.NEG_PHEN_HELP,
        )
        param_layout.addWidget(advanced_section)
        param_layout.addStretch(1)
        self._advanced_toggle = advanced_section.findChild(QToolButton)

        self._run_label = "Run Analysis"
        self.run_btn = QPushButton(self._run_label, self)
        self.run_btn.clicked.connect(controller.toggle_coreenrich_run)
        self.action_bar = MainWindow._make_action_bar(self.run_btn)
        self.set_experimental_enabled(False)

    def experimental_enabled(self) -> bool:
        return self._experimental_enabled

    def set_experimental_enabled(self, enabled: bool) -> None:
        """Show LERA method/GCT controls only when View > Experimental is on."""
        enabled = bool(enabled)
        self._experimental_enabled = enabled
        MainWindow._set_form_field_visible(
            self._core_analysis_form, self.method, enabled
        )
        MainWindow._set_form_field_visible(
            self._core_files_form, self._gct_picker_row, enabled
        )
        if not enabled:
            default_method = option_specs.CORE_METHOD_SPEC.gui_default
            if self.method.currentText() != default_method:
                self.method.setCurrentText(default_method)

    def current_method(self) -> str:
        if not self._experimental_enabled:
            return option_specs.CORE_METHOD_SPEC.gui_default
        return self.method.currentText()

    def _update_nes_filter_mode_state(self, *_args) -> None:
        use_percentile = self.nes_mode.currentText() == "percentile"
        MainWindow._set_form_field_enabled(
            self._core_analysis_form,
            self.nes_percentile,
            use_percentile,
            disabled_reason="Disabled while NES filter mode is value.",
        )
        MainWindow._set_form_field_enabled(
            self._core_analysis_form,
            self.nes,
            not use_percentile,
            disabled_reason="Disabled while NES filter mode is percentile.",
        )

    def _on_zip_path_changed(self, _text: str = "") -> None:
        path = self.zip_path.text().strip()
        if path != self._gsea_load_path:
            # Invalidate in-flight loads for the previous path.
            self._gsea_load_generation += 1
            self._gsea_results_df = None
            self._gsea_load_path = ""
            if path:
                self.filter_preview.setText("Loading GSEA results…")
            else:
                self.filter_preview.setText(self._FILTER_PREVIEW_EMPTY)
        self._path_load_timer.start()

    def _schedule_filter_preview(self, *_args) -> None:
        self._filter_preview_timer.start()

    def _clear_gsea_cache(self, message: str | None = None) -> None:
        self._gsea_results_df = None
        self._gsea_load_path = ""
        self.filter_preview.setText(
            self._FILTER_PREVIEW_EMPTY if message is None else message
        )

    def _on_gsea_load_finished(self) -> None:
        thread = self.sender()
        if thread is self._gsea_load_thread:
            self._gsea_load_thread = None
        if isinstance(thread, GseaLoadThread):
            if thread in self._gsea_load_threads:
                self._gsea_load_threads.remove(thread)
            thread.deleteLater()

    def has_background_loads(self) -> bool:
        return any(thread.isRunning() for thread in self._gsea_load_threads)

    def stop_background_loads(self, wait_ms: int = 1500) -> bool:
        idle = True
        for thread in list(self._gsea_load_threads):
            thread.requestInterruption()
            if thread.isRunning() and not thread.wait(wait_ms):
                idle = False
        return idle

    def _load_gsea_results_for_path(self) -> None:
        self._path_load_timer.stop()
        path = self.zip_path.text().strip()
        if not path:
            self._clear_gsea_cache()
            return
        if self._gsea_results_df is not None and self._gsea_load_path == path:
            self._update_filter_preview()
            return
        if (
            self._gsea_load_thread is not None
            and self._gsea_load_thread.isRunning()
            and self._gsea_load_thread.zip_or_dir == path
        ):
            return
        if not os.path.exists(path):
            self._clear_gsea_cache(
                "GSEA path not found — choose a valid ZIP or folder."
            )
            return

        old = self._gsea_load_thread
        if old is not None and old.isRunning() and old.zip_or_dir != path:
            old.requestInterruption()

        self._gsea_load_generation += 1
        generation = self._gsea_load_generation
        self.filter_preview.setText("Loading GSEA results…")

        thread = GseaLoadThread(path, parent=self)
        self._gsea_load_threads.append(thread)
        self._gsea_load_thread = thread

        def _on_ok(df, loaded_path: str, gen: int = generation) -> None:
            if gen != self._gsea_load_generation:
                return
            if self.zip_path.text().strip() != loaded_path:
                return
            self._gsea_results_df = df
            self._gsea_load_path = loaded_path
            self._update_filter_preview()

        def _on_err(message: str, loaded_path: str, gen: int = generation) -> None:
            if gen != self._gsea_load_generation:
                return
            if self.zip_path.text().strip() != loaded_path:
                return
            self._clear_gsea_cache(f"Could not load GSEA results: {message}")

        thread.finished_ok.connect(_on_ok)
        thread.finished_err.connect(_on_err)
        thread.finished.connect(self._on_gsea_load_finished)
        thread.start()

    def _update_filter_preview(self) -> None:
        df = self._gsea_results_df
        if df is None:
            if not self.zip_path.text().strip():
                self._clear_gsea_cache()
            return

        filtered = filter_gsea_results(
            df,
            self.pval.value(),
            self.fdr.value(),
            nes_mode=self.nes_mode.currentText(),
            nes=self.nes.value(),
            nes_percentile=self.nes_percentile.value(),
        )
        pos_n, neg_n = count_by_nes_sign(filtered)
        total = pos_n + neg_n
        if total == 0:
            self.filter_preview.setText(
                "Selected sets: +0 / -0 (total 0) — no gene sets pass "
                "the current thresholds."
            )
        else:
            self.filter_preview.setText(
                f"Selected sets: +{pos_n} / -{neg_n} (total {total})"
            )

    def build_cli_args(self) -> list[str]:
        cli_args: list[str] = []
        if self.zip_path.text():
            cli_args += ["--zip", self.zip_path.text()]
        if self._experimental_enabled and self.gct_path.text():
            cli_args += ["--gct", self.gct_path.text()]
        cli_args += ["--nes-mode", self.nes_mode.currentText()]
        cli_args += ["--nes_percentile", str(self.nes_percentile.value())]
        cli_args += ["--nes", str(self.nes.value())]
        cli_args += ["--pval", str(self.pval.value())]
        cli_args += ["--fdr", str(self.fdr.value())]
        cli_args += ["--cluster_max", str(self.cluster_max.value())]
        cli_args += ["--method", self.current_method()]
        cli_args += ["--model", self.model.currentText()]
        cli_args += ["--geneinfo", self.geneinfo.currentText()]
        cli_args += ["--organism", self.organism.currentText()]
        cli_args += ["--cluster_method", self.cluster_method.currentText()]
        cli_args += ["--lea_core", self.lea_core.currentText()]
        cli_args += ["--self_assess", str(self.self_assess.isChecked())]
        cli_args += ["--save_model_to_cache",
                     str(self.save_model_to_cache.isChecked())]
        cli_args += ["--seed", str(self.seed.value())]
        cli_args += ["--temperature", str(self.temp.value())]
        if self.pos_phen.text():
            cli_args += ["--pos_phen", self.pos_phen.text()]
        if self.neg_phen.text():
            cli_args += ["--neg_phen", self.neg_phen.text()]
        return cli_args


class ResultsTab(QWidget):
    def __init__(self, controller, parent=None):
        super().__init__(parent)
        results_layout = QVBoxLayout(self)
        results_layout.setContentsMargins(12, 12, 12, 12)
        results_layout.setSpacing(12)

        controls_group, controls_form = MainWindow._make_group_form(
            "Saved reports")
        self.results_file = QLineEdit(self)
        self._results_picker_row = MainWindow._make_picker_row(
            self.results_file,
            "Browse…",
            controller.browse_results,
            placeholder=option_specs.RESULTS_FILE_PLACEHOLDER,
            button_tooltip="Choose a saved CoreEnrich .json or .html report.",
        )
        MainWindow._add_labeled_row(
            controls_form,
            option_specs.RESULTS_FILE_LABEL,
            self._results_picker_row,
            option_specs.RESULTS_FILE_HELP,
        )

        self.load_results_btn = QPushButton("Load results", self)
        self.load_results_btn.setToolTip(
            "Load the selected results file into the Results tab."
        )
        self.load_results_btn.clicked.connect(controller.load_results)
        MainWindow._add_widget_row(
            controls_form,
            self.load_results_btn,
            self.load_results_btn.toolTip(),
        )
        results_layout.addWidget(controls_group)

        assess_section, assess_form = MainWindow._make_collapsible_section(
            "Self-assessment"
        )
        self._assess_section = assess_section
        self.assess_model = MainWindow._make_model_combo(self)
        MainWindow._add_labeled_row(
            assess_form,
            option_specs.MODEL_LABEL,
            self.assess_model,
            option_specs.SELF_ASSESS_MODEL_HELP,
        )

        (
            self.assess_key,
            self.assess_hf_token,
            self.assess_remember_tokens,
            self.assess_clear_saved_tokens_btn,
            self.get_models_btn,
        ) = MainWindow._add_credential_block(
            assess_form,
            self,
            on_get_models=controller.fetch_openai_models,
        )
        self.assess_remember_tokens.toggled.connect(
            lambda checked: controller.on_shared_remember_toggled(checked, "assess")
        )
        self.assess_clear_saved_tokens_btn.clicked.connect(
            lambda _checked=False: controller.clear_saved_tokens()
        )

        self.assess_save_model_to_cache = QCheckBox("Save model to cache", self)
        self.assess_save_model_to_cache.setChecked(
            option_specs.SAVE_MODEL_TO_CACHE_SPEC.gui_default
        )
        self.assess_save_model_to_cache.toggled.connect(
            controller.on_assess_save_model_to_cache_toggled
        )
        MainWindow._add_widget_row(
            assess_form,
            self.assess_save_model_to_cache,
            option_specs.SAVE_MODEL_TO_CACHE_SPEC.help,
        )

        self.assess_seed = QSpinBox(self)
        MainWindow._configure_numeric_widget(
            self.assess_seed, option_specs.SEED_SPEC
        )
        MainWindow._add_labeled_row(
            assess_form,
            option_specs.SEED_SPEC.label,
            self.assess_seed,
            option_specs.SEED_SPEC.help,
        )

        self.assess_temp = QDoubleSpinBox(self)
        MainWindow._configure_numeric_widget(
            self.assess_temp, option_specs.TEMP_SPEC
        )
        MainWindow._add_labeled_row(
            assess_form,
            option_specs.TEMP_SPEC.label,
            self.assess_temp,
            option_specs.TEMP_SPEC.help,
        )

        self.self_assess_btn = QPushButton(
            option_specs.SELF_ASSESS_RESULTS_BUTTON_LABEL, self
        )
        self.self_assess_btn.setToolTip(option_specs.SELF_ASSESS_RESULTS_BUTTON_HELP)
        self.self_assess_btn.clicked.connect(controller.toggle_self_assess_run)
        MainWindow._add_widget_row(
            assess_form,
            self.self_assess_btn,
            self.self_assess_btn.toolTip(),
        )
        results_layout.addWidget(assess_section)
        self._assess_section_toggle = assess_section.findChild(QToolButton)

        self.results_viewer = ResultsViewer(self)
        self.results_viewer.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding
        )
        results_layout.addWidget(self.results_viewer, 1)

    def set_run_configuration_enabled(self, enabled: bool) -> None:
        """Lock self-assessment inputs while that run is active.

        The run button stays enabled so Stop remains available, and the
        report viewer stays usable.
        """
        self._results_picker_row.setEnabled(enabled)
        self.load_results_btn.setEnabled(enabled)
        for widget in (
            self.assess_model,
            self.assess_key,
            self.assess_hf_token,
            self.assess_remember_tokens,
            self.assess_clear_saved_tokens_btn,
            self.assess_save_model_to_cache,
            self.assess_seed,
            self.assess_temp,
        ):
            widget.setEnabled(enabled)
        fetching = getattr(self.window(), "_openai_models_thread", None) is not None
        self.get_models_btn.setEnabled(enabled and not fetching)


class AnnotateTab(QWidget):
    def __init__(self, controller, parent=None):
        super().__init__(parent)
        annotate_layout = QVBoxLayout(self)
        annotate_layout.setContentsMargins(12, 12, 12, 12)
        annotate_layout.setSpacing(14)

        source_group, source_form = MainWindow._make_group_form("Input set")
        self.annotate_gmt_path = QLineEdit(self)
        self._annotate_gmt_picker_row = MainWindow._make_picker_row(
            self.annotate_gmt_path,
            "Browse…",
            controller.browse_annotate_gmt,
            placeholder=option_specs.ANNOTATE_GMT_PLACEHOLDER,
            button_tooltip="Choose a GMT file instead of pasting genes.",
        )
        MainWindow._add_labeled_row(
            source_form,
            option_specs.ANNOTATE_GMT_LABEL,
            self._annotate_gmt_picker_row,
            option_specs.ANNOTATE_GMT_HELP,
        )

        self.annotate_genes = QPlainTextEdit(self)
        self.annotate_genes.setPlaceholderText(
            option_specs.ANNOTATE_GENES_PLACEHOLDER)
        self.annotate_genes.setMinimumHeight(160)
        MainWindow._add_labeled_row(
            source_form,
            option_specs.ANNOTATE_GENES_LABEL,
            self.annotate_genes,
            option_specs.ANNOTATE_GENES_HELP,
        )

        self.annotate_set_name = QLineEdit(self)
        self.annotate_set_name.setPlaceholderText(
            option_specs.ANNOTATE_SET_NAME_PLACEHOLDER)
        MainWindow._add_labeled_row(
            source_form,
            option_specs.ANNOTATE_SET_NAME_LABEL,
            self.annotate_set_name,
            option_specs.ANNOTATE_SET_NAME_HELP,
        )
        annotate_layout.addWidget(source_group)

        annotate_runtime_group, annotate_runtime_form = MainWindow._make_group_form(
            "Model and runtime"
        )
        self.annotate_model = MainWindow._make_model_combo(self)
        MainWindow._add_labeled_row(
            annotate_runtime_form,
            option_specs.MODEL_LABEL,
            self.annotate_model,
            option_specs.MODEL_GUI_HELP,
        )

        (
            self.annotate_key,
            self.annotate_hf_token,
            self.annotate_remember_tokens,
            self.annotate_clear_saved_tokens_btn,
            self.get_models_btn,
        ) = MainWindow._add_credential_block(
            annotate_runtime_form,
            self,
            on_get_models=controller.fetch_openai_models,
        )
        self.annotate_remember_tokens.toggled.connect(
            lambda checked: controller.on_shared_remember_toggled(
                checked, "annotate"
            )
        )
        self.annotate_clear_saved_tokens_btn.clicked.connect(
            lambda _checked=False: controller.clear_saved_tokens()
        )

        self.annotate_geneinfo = QComboBox(self)
        MainWindow._configure_choice_widget(
            self.annotate_geneinfo, option_specs.GENEINFO_SPEC
        )
        MainWindow._add_labeled_row(
            annotate_runtime_form,
            option_specs.GENEINFO_SPEC.label,
            self.annotate_geneinfo,
            option_specs.GENEINFO_SPEC.help,
        )

        self.annotate_organism = QComboBox(self)
        MainWindow._configure_choice_widget(
            self.annotate_organism, option_specs.ORGANISM_SPEC
        )
        MainWindow._add_labeled_row(
            annotate_runtime_form,
            option_specs.ORGANISM_SPEC.label,
            self.annotate_organism,
            option_specs.ORGANISM_SPEC.help,
        )
        annotate_layout.addWidget(annotate_runtime_group)

        annotate_advanced, annotate_advanced_form = MainWindow._make_collapsible_section(
            "Advanced"
        )
        self._annotate_advanced_section = annotate_advanced
        self.annotate_seed = QSpinBox(self)
        MainWindow._configure_numeric_widget(
            self.annotate_seed, option_specs.SEED_SPEC)
        MainWindow._add_labeled_row(
            annotate_advanced_form,
            option_specs.SEED_SPEC.label,
            self.annotate_seed,
            option_specs.SEED_SPEC.help,
        )

        self.annotate_temp = QDoubleSpinBox(self)
        MainWindow._configure_numeric_widget(
            self.annotate_temp, option_specs.TEMP_SPEC)
        MainWindow._add_labeled_row(
            annotate_advanced_form,
            option_specs.TEMP_SPEC.label,
            self.annotate_temp,
            option_specs.TEMP_SPEC.help,
        )

        self.annotate_self_assess = QCheckBox("Run self-assessment", self)
        self.annotate_self_assess.setChecked(
            option_specs.SELF_ASSESS_SPEC.gui_default)
        self.annotate_self_assess.toggled.connect(
            controller.on_annotate_self_assess_toggled
        )
        MainWindow._add_widget_row(
            annotate_advanced_form,
            self.annotate_self_assess,
            option_specs.SELF_ASSESS_SPEC.help,
        )

        self.annotate_save_model_to_cache = QCheckBox(
            "Save model to cache", self)
        self.annotate_save_model_to_cache.setChecked(
            option_specs.SAVE_MODEL_TO_CACHE_SPEC.gui_default
        )
        self.annotate_save_model_to_cache.toggled.connect(
            controller.on_annotate_save_model_to_cache_toggled
        )
        MainWindow._add_widget_row(
            annotate_advanced_form,
            self.annotate_save_model_to_cache,
            option_specs.SAVE_MODEL_TO_CACHE_SPEC.help,
        )
        annotate_layout.addWidget(annotate_advanced)
        annotate_layout.addStretch(1)
        self._annotate_advanced_toggle = annotate_advanced.findChild(QToolButton)

        self._run_label = "Annotate set"
        self.run_btn = QPushButton(self._run_label, self)
        self.run_btn.clicked.connect(controller.toggle_annotate_run)
        self.action_bar = MainWindow._make_action_bar(self.run_btn)

    def selected_model(self) -> str:
        return self.annotate_model.currentText()

    def input_description(self) -> str:
        if self.annotate_gmt_path.text().strip():
            return f"GMT file {self.annotate_gmt_path.text().strip()}"
        return (
            "pasted genes (set name: "
            f"{self.annotate_set_name.text().strip() or 'input_genes'})"
        )

    def build_cli_args(self, gmt_path: str) -> list[str]:
        cli_args = ["--method", "annotate", "--zip", gmt_path]
        cli_args += ["--model", self.annotate_model.currentText()]
        cli_args += ["--geneinfo", self.annotate_geneinfo.currentText()]
        cli_args += ["--organism", self.annotate_organism.currentText()]
        cli_args += ["--self_assess",
                     str(self.annotate_self_assess.isChecked())]
        cli_args += [
            "--save_model_to_cache",
            str(self.annotate_save_model_to_cache.isChecked()),
        ]
        cli_args += ["--seed", str(self.annotate_seed.value())]
        cli_args += ["--temperature", str(self.annotate_temp.value())]
        return cli_args


class _ElidingLabel(QLabel):
    """One-line label that ellipsizes instead of widening or wrapping the footer."""

    def __init__(
        self,
        text: str = "",
        parent: QWidget | None = None,
        *,
        max_hint: int = 240,
    ) -> None:
        super().__init__(text, parent)
        self._max_hint = max(0, int(max_hint))
        self.setWordWrap(False)
        self.setMinimumWidth(0)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

    def minimumSizeHint(self) -> QSize:
        return QSize(0, self.fontMetrics().height())

    def sizeHint(self) -> QSize:
        metrics = self.fontMetrics()
        width = min(metrics.horizontalAdvance(self.text()) + 2, self._max_hint)
        return QSize(width, metrics.height())

    def paintEvent(self, event) -> None:
        _ = event
        painter = QPainter(self)
        try:
            painter.setFont(self.font())
            group = (
                QPalette.ColorGroup.Disabled
                if not self.isEnabled()
                else QPalette.ColorGroup.Active
            )
            painter.setPen(self.palette().color(group, QPalette.ColorRole.WindowText))
            metrics = QFontMetrics(self.font())
            text = metrics.elidedText(
                self.text(),
                Qt.TextElideMode.ElideRight,
                max(0, self.width()),
            )
            horizontal = self.alignment() & Qt.AlignmentFlag.AlignHorizontal_Mask
            if not int(horizontal):
                horizontal = Qt.AlignmentFlag.AlignLeft
            painter.drawText(
                self.rect(),
                int(Qt.AlignmentFlag.AlignVCenter | horizontal),
                text,
            )
        finally:
            painter.end()


class _FooterButtonTipFilter(QObject):
    """The footer is at the screen edge, where a tooltip popup covers the click."""

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            return True
        return super().eventFilter(watched, event)


class _SecretLineEdit(QLineEdit):
    """Masked text field with a show/hide control inside the edit itself."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setEchoMode(QLineEdit.Password)
        self.setMinimumWidth(80)
        self._reveal = QToolButton(self)
        self._reveal.setObjectName("secretReveal")
        self._reveal.setText("Show")
        self._reveal.setCheckable(True)
        self._reveal.setChecked(False)
        self._reveal.setAutoRaise(True)
        self._reveal.setCursor(Qt.CursorShape.ArrowCursor)
        self._reveal.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._reveal.setAccessibleName("Show secret")
        self._reveal.setToolTip("Show the hidden value.")
        self._reveal.toggled.connect(self._on_reveal_toggled)
        self._place_reveal()

    def _on_reveal_toggled(self, checked: bool) -> None:
        self.setEchoMode(QLineEdit.Normal if checked else QLineEdit.Password)
        self._reveal.setText("Hide" if checked else "Show")
        self._reveal.setAccessibleName("Hide secret" if checked else "Show secret")
        self._reveal.setToolTip(
            "Hide the value." if checked else "Show the hidden value."
        )
        self._place_reveal()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._place_reveal()

    def _place_reveal(self) -> None:
        button = self._reveal
        hint = button.sizeHint()
        style = self.style()
        frame = (
            style.pixelMetric(QStyle.PixelMetric.PM_DefaultFrameWidth)
            if style is not None
            else 0
        )
        button.resize(hint)
        button.move(
            max(0, self.rect().right() - hint.width() - frame),
            max(0, (self.height() - hint.height()) // 2),
        )
        needed = hint.width() + frame + 2
        margins = self.textMargins()
        if margins.right() != needed:
            self.setTextMargins(margins.left(), margins.top(), needed, margins.bottom())
        # Keep a few characters visible beside Show/Hide at the narrowest width.
        floor = needed + 64
        if self.minimumWidth() < floor:
            self.setMinimumWidth(floor)


@dataclass(frozen=True)
class _FinishedRunCopy:
    """Dialog, toast, and footer text for one finished worker."""

    success_log: str | None
    success_footer: str
    success_dialog: tuple[str, str] | None
    success_toast: str
    partial_log: str
    partial_footer: str
    partial_dialog: tuple[str, str]
    partial_toast: str
    missing_log: str
    missing_footer: str
    missing_dialog: tuple[str, str]
    missing_toast: str
    failure_log: str | None
    failure_title: str
    failure_intro: str | None
    failure_fallback: str
    failure_toast: str


_ANALYSIS_RUN_COPY = _FinishedRunCopy(
    success_log=None,
    success_footer="Analysis completed.",
    success_dialog=(
        "Success",
        "Analysis completed successfully.\nCheck the output directory for results.",
    ),
    success_toast="Analysis run completed successfully.",
    partial_log=(
        "\nAnalysis completed with one or more empty or truncated model responses. "
        "The report is marked partial and must be reviewed before use.\n"
    ),
    partial_footer="Analysis completed with a partial report.",
    partial_dialog=(
        "Partial analysis",
        "The run produced a partial report because one or more model responses "
        "were empty or truncated. Review the warning in the report before use.",
    ),
    partial_toast="Analysis completed with a partial report.",
    missing_log=(
        "Analysis finished with exit code 0, but the expected report file was not found "
        "in this run's output folder.\n"
    ),
    missing_footer="The worker exited normally but no report was found for this run.",
    missing_dialog=(
        "Incomplete run",
        "The worker exited normally but no report was found for this run.",
    ),
    missing_toast="Analysis finished without a report.",
    failure_log=None,
    failure_title="Error",
    failure_intro="Analysis failed (exit_code={exit_code}).",
    failure_fallback="See Live run output and Backend log for diagnostics.",
    failure_toast="Analysis run finished with errors (exit_code={exit_code}).",
)

_SELF_ASSESS_RUN_COPY = _FinishedRunCopy(
    success_log=None,
    success_footer="Self-assessment completed.",
    success_dialog=(
        "Success",
        "Self-assessment completed successfully.\n"
        "A new report was written; the original was left unchanged.",
    ),
    success_toast="Self-assessment completed successfully.",
    partial_log=(
        "\nSelf-assessment completed with one or more empty or truncated "
        "model responses. The report is marked partial.\n"
    ),
    partial_footer="Self-assessment completed with a partial report.",
    partial_dialog=(
        "Partial self-assessment",
        "The run produced a partial report because one or more model "
        "responses were empty or truncated.",
    ),
    partial_toast="Self-assessment completed with a partial report.",
    missing_log=(
        "Self-assessment finished with exit code 0, but the expected "
        "report file was not found in this run's output folder.\n"
    ),
    missing_footer="The worker exited normally but no self-assessment report was found.",
    missing_dialog=(
        "Incomplete run",
        "The worker exited normally but no self-assessment report was found.",
    ),
    missing_toast="Self-assessment finished without a report.",
    failure_log=None,
    failure_title="Error",
    failure_intro="Self-assessment failed (exit_code={exit_code}).",
    failure_fallback="See Live run output and Backend log for diagnostics.",
    failure_toast="Self-assessment finished with errors (exit_code={exit_code}).",
)

_ANNOTATE_RUN_COPY = _FinishedRunCopy(
    success_log="\nAnnotate run completed successfully.\n",
    success_footer="Annotate run completed.",
    success_dialog=None,
    success_toast="Annotate run completed successfully.",
    partial_log=(
        "\nAnnotate completed with one or more empty or truncated model responses. "
        "The generated report is marked partial.\n"
    ),
    partial_footer="Annotate completed with a partial report.",
    partial_dialog=(
        "Partial annotation",
        "Annotate produced a partial report because one or more model responses "
        "were empty or truncated. Review the report before use.",
    ),
    partial_toast="Annotate completed with a partial report.",
    missing_log="\nAnnotate worker exited 0 but no report was found for this run.\n",
    missing_footer="The worker exited normally but no report was found for this run.",
    missing_dialog=(
        "Incomplete run",
        "The worker exited normally but no report was found for this run.",
    ),
    missing_toast="Annotate finished without a report.",
    failure_log="\nAnnotate run failed (exit_code={exit_code}, status={status}).\n",
    failure_title="Annotation failed",
    failure_intro=None,
    failure_fallback="See Live run output and Backend log",
    failure_toast="Annotate run finished with errors (exit_code={exit_code}).",
)


def _failure_detail(error, fallback: str) -> str:
    if isinstance(error, dict):
        message = error.get("message")
        if message:
            return str(message)
    return fallback


class MainWindow(ModelManagerMixin, QMainWindow):
    _SCREEN_MARGIN = 48
    _DEFAULT_WINDOW = QSize(1024, 820)
    _MIN_WINDOW = QSize(640, 560)
    _DOCK_MIN_HEIGHT = 64

    @staticmethod
    def _make_scrollable_tab(content: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        scroll.setWidget(content)
        return scroll

    @staticmethod
    def _make_scrollable_tab_with_actions(
        content: QWidget, action_bar: QWidget
    ) -> QWidget:
        wrap = QWidget()
        layout = QVBoxLayout(wrap)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(MainWindow._make_scrollable_tab(content), 1)
        action_bar.setParent(wrap)
        layout.addWidget(action_bar, 0)
        return wrap

    @staticmethod
    def _make_action_bar(run_btn: QPushButton) -> QWidget:
        bar = QWidget()
        bar.setObjectName("actionBar")
        bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.addStretch(1)
        MainWindow._style_run_button(run_btn, running=False)
        run_btn.setDefault(True)
        run_btn.setAutoDefault(True)
        layout.addWidget(run_btn)
        return bar

    @staticmethod
    def _style_run_button(button: QPushButton, *, running: bool) -> None:
        button.setObjectName("dangerAction" if running else "primaryAction")
        style = button.style()
        if style is not None:
            style.unpolish(button)
            style.polish(button)
        button.update()

    @staticmethod
    def _make_collapsible_section(
        title: str, *, start_open: bool = False
    ) -> tuple[QWidget, QFormLayout]:
        section = QWidget()
        section.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        outer = QVBoxLayout(section)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)

        toggle = QToolButton(section)
        toggle.setObjectName("sectionToggle")
        toggle.setCheckable(True)
        toggle.setChecked(start_open)
        toggle.setText(title)
        toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toggle.setArrowType(
            Qt.ArrowType.DownArrow if start_open else Qt.ArrowType.RightArrow
        )
        toggle.setAutoRaise(True)
        toggle.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        section.setProperty("lea_section_toggle", toggle)

        body = QWidget(section)
        body.setObjectName("collapsibleBody")
        form = QFormLayout(body)
        form.setContentsMargins(8, 4, 8, 8)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        form.setLabelAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        form.setFormAlignment(Qt.AlignmentFlag.AlignTop)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        form.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        body.setVisible(start_open)

        def _on_toggled(checked: bool) -> None:
            body.setVisible(checked)
            toggle.setArrowType(
                Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow
            )

        toggle.toggled.connect(_on_toggled)
        outer.addWidget(toggle)
        outer.addWidget(body)
        return section, form

    def _restore_window_geometry(self) -> bool:
        settings = QSettings("MSigDB", "CoreEnrich")
        geometry = settings.value("mainWindow/geometry", QByteArray())
        state = settings.value("mainWindow/state", QByteArray())
        restored = False
        if isinstance(geometry, QByteArray) and not geometry.isEmpty():
            restored = self.restoreGeometry(geometry)
        if isinstance(state, QByteArray) and not state.isEmpty():
            self.restoreState(state)
        if restored:
            self._clamp_widget_to_screen()
        return restored

    @staticmethod
    def _preferred_window_size(available: QSize) -> QSize:
        """Default size for a 1080p desktop, capped to the current screen."""
        avail_w = max(0, available.width())
        avail_h = max(0, available.height())
        margin = MainWindow._SCREEN_MARGIN
        max_w = avail_w - margin if avail_w > margin else avail_w
        max_h = avail_h - margin if avail_h > margin else avail_h
        width = min(MainWindow._DEFAULT_WINDOW.width(), max_w)
        height = min(MainWindow._DEFAULT_WINDOW.height(), max_h)
        min_w = min(
            MainWindow._MIN_WINDOW.width(),
            avail_w or MainWindow._MIN_WINDOW.width(),
        )
        min_h = min(
            MainWindow._MIN_WINDOW.height(),
            avail_h or MainWindow._MIN_WINDOW.height(),
        )
        return QSize(max(width, min_w), max(height, min_h))

    @staticmethod
    def _default_dock_heights(window_height: int) -> tuple[int, int]:
        total = min(160, max(128, int(max(0, window_height) * 0.20)))
        live = max(MainWindow._DOCK_MIN_HEIGHT, int(total * 0.55))
        backend = max(MainWindow._DOCK_MIN_HEIGHT, total - live)
        return live, backend

    def _apply_initial_window_size(self) -> None:
        screen = self.screen() or QApplication.primaryScreen()
        if not screen:
            self.resize(self._DEFAULT_WINDOW)
            self._apply_default_dock_sizes()
            return

        geo = screen.availableGeometry()
        target = self._preferred_window_size(geo.size())
        self.resize(target)
        x = geo.x() + max(0, (geo.width() - target.width()) // 2)
        y = geo.y() + max(0, (geo.height() - target.height()) // 2)
        self.move(x, y)
        self._apply_default_dock_sizes()

    def _clamp_widget_to_screen(self) -> None:
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        frame = self.frameGeometry()
        deco_w = max(0, frame.width() - self.width())
        deco_h = max(0, frame.height() - self.height())
        max_client_w = max(1, avail.width() - deco_w)
        max_client_h = max(1, avail.height() - deco_h)
        new_w = min(self.width(), max_client_w)
        new_h = min(self.height(), max_client_h)
        if new_w != self.width() or new_h != self.height():
            self.resize(new_w, new_h)
            frame = self.frameGeometry()
        x = frame.x()
        y = frame.y()
        if frame.right() > avail.right():
            x -= frame.right() - avail.right()
        if frame.bottom() > avail.bottom():
            y -= frame.bottom() - avail.bottom()
        if x < avail.x():
            x = avail.x()
        if y < avail.y():
            y = avail.y()
        if x != self.x() or y != self.y():
            self.move(x, y)

    def _apply_default_dock_sizes(self) -> None:
        live = getattr(self, "_dock_analysis_output", None)
        backend = getattr(self, "_dock_backend_log", None)
        if live is None or backend is None:
            return
        live_h, backend_h = self._default_dock_heights(self.height())
        docks: list[QDockWidget] = []
        sizes: list[int] = []
        if live.isVisible() and not live.isFloating():
            docks.append(live)
            sizes.append(live_h)
        if backend.isVisible() and not backend.isFloating():
            docks.append(backend)
            sizes.append(backend_h)
        if docks:
            self.resizeDocks(docks, sizes, Qt.Orientation.Vertical)

    def _ensure_usable_layout(self) -> None:
        """Keep the form readable on 1080p: clamp to the screen and shrink oversized docks."""
        self._clamp_widget_to_screen()
        dock_h = 0
        for dock in (
            getattr(self, "_dock_analysis_output", None),
            getattr(self, "_dock_backend_log", None),
        ):
            if dock is not None and dock.isVisible() and not dock.isFloating():
                dock_h += dock.height()
        tabs_h = self.tabs.height() if getattr(self, "tabs", None) is not None else 0
        if tabs_h < 360 or dock_h > int(max(1, self.height()) * 0.40):
            self._apply_default_dock_sizes()

    @staticmethod
    def _make_group_form(title: str) -> tuple[QGroupBox, QFormLayout]:
        group = QGroupBox(title)
        group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        form = QFormLayout(group)
        form.setContentsMargins(12, 16, 12, 12)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        form.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft |
                               Qt.AlignmentFlag.AlignTop)
        form.setFormAlignment(Qt.AlignmentFlag.AlignTop)
        return group, form

    @staticmethod
    def _configure_form_field(field: QWidget) -> None:
        """Let labeled fields fill extra width and shrink instead of clipping."""
        if isinstance(field, QComboBox):
            field.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            field.setMinimumContentsLength(12)
            field.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            view = field.view()
            if view is not None:
                view.setTextElideMode(Qt.TextElideMode.ElideMiddle)
            return
        if isinstance(field, (QLineEdit, QSpinBox, QDoubleSpinBox)):
            field.setMinimumWidth(max(80, field.minimumWidth()))
            field.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            return
        if isinstance(field, QPlainTextEdit):
            field.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            return
        field.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

    @staticmethod
    def _set_form_field_visible(
        form: QFormLayout,
        field: QWidget,
        visible: bool,
    ) -> None:
        form.setRowVisible(field, visible)

    @staticmethod
    def _set_widget_help(
        widget: QWidget,
        help_text: str,
        *,
        accessible_name: str | None = None,
    ) -> None:
        if accessible_name:
            try:
                widget.setAccessibleName(accessible_name)
            except Exception:
                pass
        if not help_text:
            return
        for setter_name in ("setToolTip", "setStatusTip", "setAccessibleDescription"):
            setter = getattr(widget, setter_name, None)
            if callable(setter):
                try:
                    setter(help_text)
                except Exception:
                    pass

    @staticmethod
    def _add_labeled_row(
        form: QFormLayout,
        label_text: str,
        field: QWidget,
        help_text: str = "",
    ) -> None:
        form.addRow(f"{label_text}:", field)
        MainWindow._configure_form_field(field)
        focus_target = field.focusProxy() or field
        MainWindow._set_widget_help(
            field, help_text, accessible_name=label_text)
        if focus_target is not field:
            MainWindow._set_widget_help(
                focus_target, help_text, accessible_name=label_text
            )
        label = form.labelForField(field)
        if label is not None:
            try:
                label.setBuddy(focus_target)
            except Exception:
                pass
            if isinstance(label, QLabel):
                label.setWordWrap(True)
                label.setMinimumWidth(132)
            MainWindow._set_widget_help(
                label, help_text, accessible_name=label_text)

    @staticmethod
    def _add_widget_row(
        form: QFormLayout,
        field: QWidget,
        help_text: str = "",
        *,
        accessible_name: str | None = None,
    ) -> None:
        form.addRow(field)
        if accessible_name is None:
            text_getter = getattr(field, "text", None)
            if callable(text_getter):
                try:
                    accessible_name = str(text_getter()) or None
                except Exception:
                    accessible_name = None
        MainWindow._set_widget_help(
            field,
            help_text,
            accessible_name=accessible_name,
        )

    _CREDENTIAL_STORAGE_HELP = (
        "Persist credentials for future sessions using Windows DPAPI or "
        "the macOS Keychain. Plaintext persistence is not used."
    )

    @staticmethod
    def _make_secret_field(parent: QWidget) -> QLineEdit:
        """Masked field. Show and Hide sit inside the edit so columns stay aligned."""
        return _SecretLineEdit(parent)

    @staticmethod
    def _add_credential_block(
        form: QFormLayout,
        parent: QWidget,
        on_get_models=None,
    ) -> tuple[QLineEdit, QLineEdit, QCheckBox, QPushButton, QPushButton | None]:
        """Hugging Face token, OpenAI key, remember checkbox, and clear button.

        ``on_get_models`` places Get Models beside the OpenAI key. The Model
        Manager omits it.
        """
        token = MainWindow._make_secret_field(parent)
        MainWindow._add_labeled_row(
            form,
            option_specs.HF_TOKEN_LABEL,
            token,
            option_specs.HF_TOKEN_HELP,
        )
        key = MainWindow._make_secret_field(parent)
        MainWindow._configure_form_field(key)
        get_models_btn = None
        key_field: QWidget = key
        if on_get_models is not None:
            get_models_btn = QPushButton(_GET_MODELS_LABEL, parent)
            get_models_btn.setToolTip(_GET_MODELS_TOOLTIP)
            get_models_btn.clicked.connect(on_get_models)
            key_field = MainWindow._make_field_button_row(key, get_models_btn)
        MainWindow._add_labeled_row(
            form,
            option_specs.OPENAI_KEY_LABEL,
            key_field,
            option_specs.OPENAI_KEY_HELP,
        )
        remember = QCheckBox("Remember API keys/tokens", parent)
        remember.setChecked(False)
        clear_button = QPushButton("Clear saved keys/tokens", parent)
        MainWindow._add_widget_row(
            form,
            MainWindow._make_inline_row(remember, clear_button),
            MainWindow._CREDENTIAL_STORAGE_HELP,
            accessible_name="Remember API keys/tokens",
        )
        MainWindow._set_widget_help(
            clear_button,
            "Delete API credentials from secure OS-backed storage.",
            accessible_name="Clear saved keys/tokens",
        )
        return key, token, remember, clear_button, get_models_btn

    @staticmethod
    def _ask_clear_saved_keys(parent: QWidget) -> bool:
        answer = QMessageBox.question(
            parent,
            "Clear saved keys",
            "Delete the saved API key and Hugging Face token from secure storage?\n\n"
            "The key fields will also be cleared.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    @staticmethod
    def _make_field_button_row(field: QWidget, button: QWidget) -> QWidget:
        field.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        button.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        row = QWidget()
        row.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        layout.addWidget(field, 1)
        layout.addWidget(button)
        row.setFocusProxy(field)
        return row

    @staticmethod
    def _make_model_combo(parent: QWidget) -> QComboBox:
        combo = QComboBox(parent)
        MainWindow._configure_form_field(combo)
        return combo

    @staticmethod
    def _make_inline_row(*widgets: QWidget) -> QWidget:
        row = QWidget()
        row.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        for widget in widgets:
            layout.addWidget(widget)
        layout.addStretch(1)
        if widgets:
            row.setFocusProxy(widgets[0])
        return row

    @staticmethod
    def _configure_choice_widget(
        widget: QComboBox,
        spec: option_specs.ChoiceOptionSpec,
    ) -> None:
        widget.addItems(list(spec.choices))
        widget.setCurrentText(spec.gui_default)
        MainWindow._set_widget_help(
            widget, spec.help, accessible_name=spec.label)

    @staticmethod
    def _configure_numeric_widget(
        widget: QSpinBox | QDoubleSpinBox,
        spec: option_specs.NumericOptionSpec,
    ) -> None:
        widget.setRange(spec.minimum, spec.maximum)
        if spec.step is not None:
            widget.setSingleStep(spec.step)
        if spec.decimals is not None and hasattr(widget, "setDecimals"):
            widget.setDecimals(spec.decimals)
        widget.setValue(spec.gui_default)
        MainWindow._set_widget_help(
            widget, spec.help, accessible_name=spec.label)

    @staticmethod
    def _make_picker_row(
        line_edit: QLineEdit,
        button_text: str,
        callback,
        *,
        placeholder: str | None = None,
        button_tooltip: str | None = None,
    ) -> QWidget:
        if placeholder:
            line_edit.setPlaceholderText(placeholder)
        line_edit.setMinimumWidth(80)
        line_edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        button = QPushButton(button_text)
        button.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        style = QApplication.style()
        if style is not None:
            button.setIcon(style.standardIcon(QStyle.StandardPixmap.SP_DirOpenIcon))
        if button_tooltip:
            button.setToolTip(button_tooltip)
        button.clicked.connect(callback)
        row = QWidget()
        row.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        row.setFocusProxy(line_edit)
        layout.addWidget(line_edit, 1)
        layout.addWidget(button)
        return row

    @staticmethod
    def _set_form_field_enabled(
        form: QFormLayout,
        field: QWidget,
        enabled: bool,
        *,
        disabled_reason: str = "",
    ) -> None:
        field.setEnabled(enabled)
        tooltip = "" if enabled else disabled_reason
        field.setToolTip(tooltip)
        label = form.labelForField(field)
        if label is not None:
            label.setEnabled(enabled)
            label.setToolTip(tooltip)

    def _init_window_shell(self) -> None:
        self.setWindowTitle(f"MSigDB CoreEnrich v{COREENRICH_VERSION}")
        self._app_icon = _load_app_icon()
        if not self._app_icon.isNull():
            self.setWindowIcon(self._app_icon)
        self.central = QWidget(self)
        self.setCentralWidget(self.central)
        self.setDockNestingEnabled(True)
        main_layout = QVBoxLayout(self.central)

        self._act_backend_log = None
        self._act_analysis_output = None
        self._models_menu = None
        self._help_menu = None
        self._act_manage_model_cache = None
        self._act_about = None

        self.tabs = QTabWidget(self)
        self.tabs.setDocumentMode(True)
        self.tabs.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.addWidget(self.tabs, 1)

        self.analysis_process = QProcess(self)
        if sys.platform == "win32":
            set_modifier = getattr(
                self.analysis_process, "setCreateProcessArgumentsModifier", None
            )
            if callable(set_modifier):
                create_no_window = int(
                    getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                )
                set_modifier(
                    lambda args, _flag=create_no_window: setattr(
                        args, "flags", args.flags | _flag
                    )
                )
        self.analysis_process.readyReadStandardOutput.connect(
            self._on_analysis_stdout)
        self.analysis_process.readyReadStandardError.connect(
            self._on_analysis_stderr)
        self.analysis_process.finished.connect(self._on_analysis_finished)
        self.analysis_process.errorOccurred.connect(
            self._on_analysis_process_error)

        self.annotate_process = QProcess(self)
        if sys.platform == "win32":
            set_modifier = getattr(
                self.annotate_process, "setCreateProcessArgumentsModifier", None
            )
            if callable(set_modifier):
                create_no_window = int(
                    getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                )
                set_modifier(
                    lambda args, _flag=create_no_window: setattr(
                        args, "flags", args.flags | _flag
                    )
                )
        self.annotate_process.readyReadStandardOutput.connect(
            self._on_annotate_stdout)
        self.annotate_process.readyReadStandardError.connect(
            self._on_annotate_stderr)
        self.annotate_process.finished.connect(self.on_annotate_finished)
        self.annotate_process.errorOccurred.connect(
            self.on_annotate_process_error)

        self.self_assess_process = QProcess(self)
        if sys.platform == "win32":
            set_modifier = getattr(
                self.self_assess_process, "setCreateProcessArgumentsModifier", None
            )
            if callable(set_modifier):
                create_no_window = int(
                    getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                )
                set_modifier(
                    lambda args, _flag=create_no_window: setattr(
                        args, "flags", args.flags | _flag
                    )
                )
        self.self_assess_process.readyReadStandardOutput.connect(
            self._on_self_assess_stdout)
        self.self_assess_process.readyReadStandardError.connect(
            self._on_self_assess_stderr)
        self.self_assess_process.finished.connect(self._on_self_assess_finished)
        self.self_assess_process.errorOccurred.connect(
            self._on_self_assess_process_error)
        self.analysis_process.started.connect(self._note_worker_started)
        self.annotate_process.started.connect(self._note_worker_started)
        self.self_assess_process.started.connect(self._note_worker_started)
        self._worker_start_timer = QTimer(self)
        self._worker_start_timer.setSingleShot(True)
        self._worker_start_timer.timeout.connect(self._report_worker_start_failure)
        self._worker_start_attempt = None
        self._worker_start_reported_failure = False
        self._worker_start_timeout_ms = _WORKER_START_TIMEOUT_MS

        self.annotate_temp_gmt_path = None
        self._active_run_log_path: Path | None = None
        self._pending_run_log_mirror: list[str] = []
        self._last_workflow_error: dict | None = None
        self._stderr_control_buffers = {
            "coreenrich": "",
            "annotate": "",
            "self_assess": "",
        }
        self._run_arbiter = RunArbiter()
        self._close_coordinator = CloseCoordinator()
        self._stop_escalate_timer = QTimer(self)
        self._stop_escalate_timer.setSingleShot(True)
        self._stop_escalate_timer.timeout.connect(self._escalate_process_kill)
        self._close_poll_timer = QTimer(self)
        self._close_poll_timer.setInterval(200)
        self._close_poll_timer.timeout.connect(self._poll_graceful_close)

        self._ui_append_pending: dict[QPlainTextEdit, list[str]] = {}
        self._ui_append_timer = QTimer(self)
        self._ui_append_timer.setSingleShot(True)
        self._ui_append_timer.timeout.connect(self._flush_ui_append_buffers)
        self._ui_append_chunk_chars = 32768
        self._tray_icon = None
        if QSystemTrayIcon.isSystemTrayAvailable():
            self._tray_icon = QSystemTrayIcon(self)
            if not self._app_icon.isNull():
                self._tray_icon.setIcon(self._app_icon)
            else:
                self._tray_icon.setIcon(
                    self.style().standardIcon(QStyle.StandardPixmap.SP_ComputerIcon)
                )
            self._tray_icon.setToolTip("MSigDB CoreEnrich")
            self._tray_icon.show()

    def _setup_menus(self) -> None:
        self._view_menu = self.menuBar().addMenu("&View")
        self._act_experimental = self._view_menu.addAction("&Experimental")
        self._act_experimental.setCheckable(True)
        self._act_experimental.setChecked(False)
        self._act_experimental.setToolTip(
            "Show experimental options, including LERA method and GCT input."
        )
        self._act_experimental.setStatusTip(
            "Show experimental options, including LERA method and GCT input."
        )
        self._act_experimental.toggled.connect(self._on_experimental_toggled)
        self._models_menu = self.menuBar().addMenu("&Model Manager")
        self._help_menu = self.menuBar().addMenu("&Help")
        self._act_manage_model_cache = self._models_menu.addAction(
            "Manage Cached Models…"
        )
        self._act_manage_model_cache.triggered.connect(
            self.open_model_cache_manager)

    def _setup_coreenrich_tab(self) -> None:
        self.coreenrich_tab = CoreEnrichTab(self, self)
        self.tabs.addTab(self._make_scrollable_tab_with_actions(
            self.coreenrich_tab, self.coreenrich_tab.action_bar
        ), "CoreEnrich")

    def _setup_results_tab(self) -> None:
        self.results_tab = ResultsTab(self, self)
        self.tabs.addTab(self.results_tab, "Results")

    def _setup_annotate_tab(self) -> None:
        self.annotate_tab = AnnotateTab(self, self)
        self.tabs.addTab(self._make_scrollable_tab_with_actions(
            self.annotate_tab, self.annotate_tab.action_bar
        ), "Annotate")

    @staticmethod
    def _style_backend_log_button(button: QToolButton, *, expanded: bool) -> None:
        button.setObjectName("backendLogToggle")
        button.setAccessibleName("Backend log")
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        button.setAutoRaise(True)
        button.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )
        # A popup here covers this button. The label and accessible text carry the meaning.
        button.setToolTip("")
        button.setStatusTip("")
        button.setAccessibleDescription(
            "Hide the backend log." if expanded else "Show the backend log."
        )
        if not button.property("leaNoFooterToolTip"):
            button.installEventFilter(_FooterButtonTipFilter(button))
            button.setProperty("leaNoFooterToolTip", True)

    @staticmethod
    def _make_run_progress_footer() -> tuple[
        QWidget, _ElidingLabel, QProgressBar, QToolButton
    ]:
        """Single-row status: log on the left, analysis progress beside the bar."""
        log_button = QToolButton()
        log_button.setText("Log")
        log_button.setCheckable(True)
        log_button.setChecked(False)
        log_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        MainWindow._style_backend_log_button(log_button, expanded=False)
        status = _ElidingLabel("Analysis Progress: Idle", max_hint=1200)
        status.setObjectName("runProgressPhase")
        status.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        status.setAccessibleName(status.text())
        status.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        bar = QProgressBar()
        bar.setObjectName("runProgressBar")
        bar.setAccessibleName("Run progress")
        bar.setTextVisible(False)
        bar.setRange(0, 100)
        bar.setValue(0)
        bar.setFormat("")
        bar.setFixedHeight(14)
        bar.setFixedWidth(200)
        bar.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        footer = QWidget()
        footer.setObjectName("runProgressFooter")
        footer.setAccessibleName("Run progress")
        footer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        layout = QHBoxLayout(footer)
        layout.setContentsMargins(2, 0, 2, 0)
        layout.setSpacing(10)
        layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(log_button, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addStretch(1)
        layout.addWidget(status, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(bar, 0, Qt.AlignmentFlag.AlignVCenter)
        return footer, status, bar, log_button

    def _install_run_progress_footer(self) -> None:
        footer, status, bar, log_button = self._make_run_progress_footer()
        self._run_status_label = status
        self._analysis_progress_text = status.text()
        self._run_progress = bar
        self._btn_backend_log = log_button
        self._backend_log_updating = False
        status_bar = self.statusBar()
        status_bar.setSizeGripEnabled(True)
        status_bar.addWidget(footer, 1)

    def _setup_output_docks(self) -> None:
        self._install_run_progress_footer()

        # --- Live run output (CoreEnrich + Annotate stdout): dock above Backend log (vertical stack at bottom)
        # QPlainTextEdit matches Backend log so the dock resizes and scrolls like a log view.
        self.analysis_output = QPlainTextEdit()
        self.analysis_output.setReadOnly(True)
        self.analysis_output.setPlaceholderText(
            "Model text from CoreEnrich / Annotate runs (stdout); diagnostics → Backend log…"
        )
        self.analysis_output.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.analysis_output.setMinimumHeight(0)
        _af = QFont()
        _af.setStyleHint(QFont.StyleHint.Monospace)
        self.analysis_output.setFont(_af)
        analysis_toolbar = QHBoxLayout()
        _btn_clear_analysis = QPushButton("Clear")
        _btn_clear_analysis.clicked.connect(self.analysis_output.clear)
        self._btn_pop_analysis = QPushButton("Pop out")
        self._btn_pop_analysis.setToolTip("Float and focus this panel.")
        self._btn_pop_analysis.clicked.connect(
            self._toggle_analysis_output_dock)
        analysis_toolbar.addWidget(_btn_clear_analysis)
        analysis_toolbar.addWidget(self._btn_pop_analysis)
        analysis_toolbar.addStretch(1)
        analysis_wrap = QWidget()
        analysis_wrap.setMinimumHeight(0)
        _analysis_lay = QVBoxLayout(analysis_wrap)
        _analysis_lay.setContentsMargins(4, 2, 4, 2)
        _analysis_lay.setSpacing(2)
        _analysis_lay.addLayout(analysis_toolbar)
        _analysis_lay.addWidget(self.analysis_output, 1)

        self._dock_analysis_output = QDockWidget("Live run output", self)
        self._dock_analysis_output.setObjectName("live_run_output")
        self._dock_analysis_output.setWidget(analysis_wrap)
        self._dock_analysis_output.setFeatures(
            QDockWidget.DockWidgetMovable
            | QDockWidget.DockWidgetFloatable
            | QDockWidget.DockWidgetClosable
        )
        self._dock_analysis_output.setAllowedAreas(
            Qt.DockWidgetArea.AllDockWidgetAreas)
        self.addDockWidget(Qt.BottomDockWidgetArea, self._dock_analysis_output)
        self._dock_analysis_output.setMinimumHeight(self._DOCK_MIN_HEIGHT)
        self._dock_analysis_output.topLevelChanged.connect(
            self._on_analysis_output_floating_changed
        )

        # --- Backend log: collapsed panel directly above the footer. Not a window.
        self.app_log = QPlainTextEdit()
        self.app_log.setReadOnly(True)
        self.app_log.setPlaceholderText("Backend checks and diagnostics…")
        self.app_log.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.app_log.setMinimumHeight(0)
        _lf = QFont()
        _lf.setStyleHint(QFont.StyleHint.Monospace)
        self.app_log.setFont(_lf)
        log_toolbar = QHBoxLayout()
        _log_title = QLabel("Backend log")
        _log_title.setObjectName("runProgressPhase")
        _btn_clear_log = QPushButton("Clear")
        _btn_clear_log.clicked.connect(self.app_log.clear)
        log_toolbar.addWidget(_log_title)
        log_toolbar.addStretch(1)
        log_toolbar.addWidget(_btn_clear_log)
        log_wrap = QWidget()
        log_wrap.setMinimumHeight(0)
        _log_lay = QVBoxLayout(log_wrap)
        _log_lay.setContentsMargins(4, 2, 4, 2)
        _log_lay.setSpacing(2)
        _log_lay.addLayout(log_toolbar)
        _log_lay.addWidget(self.app_log, 1)

        self._dock_backend_log = QDockWidget("Backend log", self)
        self._dock_backend_log.setObjectName("backend_log")
        self._dock_backend_log.setWidget(log_wrap)
        self.splitDockWidget(
            self._dock_analysis_output,
            self._dock_backend_log,
            Qt.Orientation.Vertical,
        )
        self._dock_backend_log.setMinimumHeight(self._DOCK_MIN_HEIGHT)
        self._configure_backend_log_dock()
        self.resizeDocks(
            [self._dock_analysis_output, self._dock_backend_log],
            list(self._default_dock_heights(self._DEFAULT_WINDOW.height())),
            Qt.Orientation.Vertical,
        )

        self._view_menu.addSeparator()
        # toggleViewAction() mirrors Qt's dock close button (show/close), unlike
        # a manual QAction wired to setVisible via triggered.
        self._act_analysis_output = (
            self._dock_analysis_output.toggleViewAction())
        self._act_analysis_output.setText("Live run &output")
        self._view_menu.addAction(self._act_analysis_output)
        # Same checkable action as the footer button. The dock has no close
        # or float chrome, so this action is the only visibility control.
        self._act_backend_log = QAction("Backend &log", self)
        self._act_backend_log.setCheckable(True)
        self._act_backend_log.setIconText("Log")
        self._act_backend_log.setChecked(False)
        self._act_backend_log.toggled.connect(self._set_backend_log_expanded)
        self._btn_backend_log.setDefaultAction(self._act_backend_log)
        self._style_backend_log_button(self._btn_backend_log, expanded=False)
        self._view_menu.addAction(self._act_backend_log)
        self._dock_backend_log.hide()

        self._act_about = self._help_menu.addAction("&About")
        self._act_about.triggered.connect(self._show_about_dialog)

    def _restore_saved_token_state(self) -> None:
        try:
            payload = load_token_state()
            if isinstance(payload, dict):
                creds = SharedCredentials(
                    openai_key=str(payload.get("openai_key") or ""),
                    hf_token=str(payload.get("hf_token") or ""),
                    save_model_to_cache=self.coreenrich_tab.save_model_to_cache.isChecked(),
                    remember_tokens=bool(payload.get("remember_tokens", False)),
                    self_assess=self.coreenrich_tab.self_assess.isChecked(),
                )
                self._apply_credentials_to_tabs(creds)
                if creds.remember_tokens:
                    self._append_app_log(
                        "Restored API credentials from "
                        f"{secure_storage_backend()} secure storage.\n"
                    )
        except SecretStoreError as e:
            QMessageBox.warning(
                self,
                "Secure Credential Storage",
                str(e),
            )
            self._append_app_log(f"Failed to load secure credentials: {e}\n")
        except Exception as e:
            try:
                self._append_app_log(f"Failed to load token cache: {e}\n")
            except Exception:
                pass

    def _restore_experimental_setting(self) -> None:
        settings = QSettings("MSigDB", "CoreEnrich")
        enabled = bool(settings.value("view/experimental", False, type=bool))
        with QSignalBlocker(self._act_experimental):
            self._act_experimental.setChecked(enabled)
        self.coreenrich_tab.set_experimental_enabled(enabled)

    def _on_experimental_toggled(self, checked: bool) -> None:
        self.coreenrich_tab.set_experimental_enabled(checked)
        self._update_coreenrich_method_state()
        QSettings("MSigDB", "CoreEnrich").setValue("view/experimental", checked)

    def _update_coreenrich_method_state(self, *_args) -> None:
        method = self.coreenrich_tab.current_method().strip().lower()
        cluster_method = self.coreenrich_tab.cluster_method.currentText().strip().lower()

        is_lea = method == "lea"
        is_lera = method == "lera"

        self._set_form_field_enabled(
            self.coreenrich_tab._core_files_form,
            self.coreenrich_tab._gct_picker_row,
            is_lera,
            disabled_reason="Only LERA consumes a GCT input file.",
        )

        cluster_reason = "Only LEA chooses a clustering strategy for leading-edge clusters."
        lea_core_reason = "LEA Core only applies to LEA runs using jaccard clustering."

        self._set_form_field_enabled(
            self.coreenrich_tab._core_analysis_form,
            self.coreenrich_tab.cluster_method,
            is_lea,
            disabled_reason=cluster_reason,
        )
        self._set_form_field_enabled(
            self.coreenrich_tab._core_analysis_form,
            self.coreenrich_tab.lea_core,
            is_lea and cluster_method == "jaccard",
            disabled_reason=lea_core_reason,
        )

        self.coreenrich_tab._run_label = "Run LEA" if is_lea else "Run LERA"
        if not self._is_coreenrich_running():
            self._set_coreenrich_run_button(running=False)

    def _finalize_initial_ui_state(self) -> None:
        self._refresh_model_dropdowns()
        self._restore_saved_token_state()
        self._wire_shared_credential_fields()
        self._restore_experimental_setting()
        self._update_coreenrich_method_state()
        restored = self._restore_window_geometry()
        # Saved dock state predates the footer toggle and would otherwise
        # force this panel open. The explicit preference wins.
        self._apply_backend_log_preference()
        if not restored:
            self._apply_initial_window_size()
            QTimer.singleShot(0, self._apply_default_dock_sizes)
        else:
            QTimer.singleShot(0, self._ensure_usable_layout)

    def _on_palette_changed(self, *_args) -> None:
        apply_app_stylesheet()
        self.results_tab.results_viewer.refresh_theme()

    def __init__(self):
        super().__init__()
        from coreenrich.lea_paths import begin_network_session

        begin_network_session()
        self._openai_model_ids: list[str] = []
        self._openai_models_thread: OpenAiModelsThread | None = None
        self._init_window_shell()
        self._setup_menus()
        self._setup_coreenrich_tab()
        self._setup_annotate_tab()
        self._setup_results_tab()
        self._setup_output_docks()
        self._finalize_initial_ui_state()
        app = QApplication.instance()
        if app is not None:
            app.paletteChanged.connect(self._on_palette_changed)

    def _is_any_run_active(self) -> bool:
        return (
            self._run_arbiter.busy()
            or self._is_coreenrich_running()
            or self._is_annotate_running()
            or self._is_self_assess_running()
        )

    def _has_background_workers(self) -> bool:
        return self.coreenrich_tab.has_background_loads()

    def showEvent(self, event):
        super().showEvent(event)
        # Showing the window reveals dock widgets hidden earlier. Re-apply the
        # footer toggle after that show settles.
        QTimer.singleShot(0, self._sync_backend_log_after_show)

    def _sync_backend_log_after_show(self) -> None:
        dock = getattr(self, "_dock_backend_log", None)
        action = getattr(self, "_act_backend_log", None)
        if dock is None or action is None or self._backend_log_updating:
            return
        expanded = bool(action.isChecked())
        if dock.isVisible() == expanded:
            return
        self._configure_backend_log_dock()
        dock.setVisible(expanded)
        if expanded:
            height = self._default_dock_heights(self.height())[1]
            self.resizeDocks([dock], [height], Qt.Orientation.Vertical)
        self._style_backend_log_button(self._btn_backend_log, expanded=expanded)

    def closeEvent(self, event):
        busy = self._is_any_run_active() or self._has_background_workers()
        decision = self._close_coordinator.request_close(busy=busy)
        if decision == "defer":
            event.ignore()
            self._begin_graceful_close()
            return
        if decision == "ignore":
            event.ignore()
            return
        self._finalize_close_resources()
        super().closeEvent(event)

    def _begin_graceful_close(self) -> None:
        self._append_app_log("Closing: stopping active work…\n")
        self.coreenrich_tab.run_btn.setEnabled(False)
        self.annotate_tab.run_btn.setEnabled(False)
        self._request_stop_active_run()
        self.coreenrich_tab.stop_background_loads(wait_ms=0)
        if not self._close_poll_timer.isActive():
            self._close_poll_timer.start()

    def _poll_graceful_close(self) -> None:
        if self._is_any_run_active() or self._has_background_workers():
            return
        self._close_poll_timer.stop()
        if self._stop_escalate_timer.isActive():
            self._stop_escalate_timer.stop()
        if self._close_coordinator.mark_idle():
            self.close()

    def _finalize_close_resources(self) -> None:
        self._drop_openai_models_fetch()
        self._close_poll_timer.stop()
        self._stop_escalate_timer.stop()
        self.coreenrich_tab.stop_background_loads()
        self._cleanup_annotate_temp_file()
        if self._ui_append_timer.isActive():
            self._flush_ui_append_buffers()
        settings = QSettings("MSigDB", "CoreEnrich")
        settings.setValue("mainWindow/geometry", self.saveGeometry())
        settings.setValue("mainWindow/state", self.saveState())
        settings.setValue(
            "view/experimental", self._act_experimental.isChecked()
        )
        settings.setValue(
            "view/backendLogExpanded", self._dock_backend_log.isVisible()
        )
        self._persist_remembered_credentials()

    def _toggle_dock_float(self, dock: QDockWidget) -> None:
        """Toggle a dock between floating and last docked position (any side or tab)."""
        if dock.isFloating():
            dock.setFloating(False)
        else:
            dock.setFloating(True)
        dock.setVisible(True)
        dock.raise_()

    def _configure_backend_log_dock(self) -> None:
        """Keep the log pinned above the footer, without its own window chrome."""
        dock = self._dock_backend_log
        dock.setFeatures(QDockWidget.NoDockWidgetFeatures)
        dock.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea)
        title = dock.titleBarWidget()
        if title is None or title.objectName() != "backendLogTitleBar":
            title = QWidget()
            title.setObjectName("backendLogTitleBar")
            title.setFixedHeight(0)
            dock.setTitleBarWidget(title)
        if dock.isFloating():
            dock.setFloating(False)
        bottom = Qt.DockWidgetArea.BottomDockWidgetArea
        analysis = self._dock_analysis_output
        if self.dockWidgetArea(analysis) == bottom:
            self.splitDockWidget(analysis, dock, Qt.Orientation.Vertical)
        elif self.dockWidgetArea(dock) != bottom:
            self.addDockWidget(bottom, dock)

    def _apply_backend_log_preference(self) -> None:
        settings = QSettings("MSigDB", "CoreEnrich")
        expanded = bool(settings.value("view/backendLogExpanded", False, type=bool))
        if self._act_backend_log.isChecked() != expanded:
            self._act_backend_log.setChecked(expanded)
        else:
            self._set_backend_log_expanded(expanded)

    def _set_backend_log_expanded(self, expanded: bool) -> None:
        if self._backend_log_updating:
            return
        expanded = bool(expanded)
        self._backend_log_updating = True
        try:
            dock = self._dock_backend_log
            self._configure_backend_log_dock()
            if dock.isVisible() != expanded:
                dock.setVisible(expanded)
            if expanded:
                height = self._default_dock_heights(self.height())[1]
                self.resizeDocks([dock], [height], Qt.Orientation.Vertical)
            if self._act_backend_log.isChecked() != expanded:
                self._act_backend_log.setChecked(expanded)
            self._style_backend_log_button(self._btn_backend_log, expanded=expanded)
            QSettings("MSigDB", "CoreEnrich").setValue(
                "view/backendLogExpanded", expanded
            )
        finally:
            self._backend_log_updating = False

    def _toggle_analysis_output_dock(self):
        self._toggle_dock_float(self._dock_analysis_output)
        self._update_pop_analysis_button()

    def _on_analysis_output_floating_changed(self, floating):
        _ = floating
        self._update_pop_analysis_button()

    def _update_pop_analysis_button(self):
        if self._dock_analysis_output.isFloating():
            self._btn_pop_analysis.setText("Pop in")
            self._btn_pop_analysis.setToolTip(
                "Dock the live run output to its previous position."
            )
        else:
            self._btn_pop_analysis.setText("Pop out")
            self._btn_pop_analysis.setToolTip(
                "Float the live run output window.")

    def _refresh_model_dropdowns(self):
        model_catalog.reload_model_catalog()
        offered = model_catalog.offered_model_names(self._openai_model_ids)
        pickers = (
            self.coreenrich_tab.model,
            self.annotate_tab.annotate_model,
            self.results_tab.assess_model,
        )
        previous = [combo.currentText() for combo in pickers]
        for combo, selected in zip(pickers, previous):
            combo.clear()
            combo.addItems(offered)
            if selected and selected in offered:
                combo.setCurrentText(selected)
            elif option_specs.MODEL_DEFAULT in offered:
                combo.setCurrentText(option_specs.MODEL_DEFAULT)

    def _openai_key_from_fields(self) -> str:
        for field in (
            self.coreenrich_tab.key,
            self.annotate_tab.annotate_key,
            self.results_tab.assess_key,
        ):
            text = field.text().strip()
            if text:
                return text
        return ""

    def _model_picker_pairs(self):
        return (
            (self.coreenrich_tab.model, self.coreenrich_tab.get_models_btn),
            (self.annotate_tab.annotate_model, self.annotate_tab.get_models_btn),
            (self.results_tab.assess_model, self.results_tab.get_models_btn),
        )

    def _set_get_models_busy(self, busy: bool) -> None:
        label = _GET_MODELS_BUSY_LABEL if busy else _GET_MODELS_LABEL
        for combo, button in self._model_picker_pairs():
            button.setText(label)
            button.setEnabled((not busy) and combo.isEnabled())

    def _drop_openai_models_fetch(self) -> None:
        thread = self._openai_models_thread
        self._openai_models_thread = None
        if thread is None:
            return
        for signal, slot in (
            (thread.finished_ok, self._on_openai_models),
            (thread.finished_err, self._on_openai_models_err),
        ):
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        _detach_qthread(thread)

    def fetch_openai_models(self) -> None:
        if self._openai_models_thread is not None:
            return
        key = self._openai_key_from_fields()
        if not key:
            QMessageBox.information(
                self,
                _GET_MODELS_LABEL,
                "Enter an OpenAI API key, then click Get Models.",
            )
            return
        self._set_get_models_busy(True)
        worker = OpenAiModelsThread(key)
        worker.finished_ok.connect(self._on_openai_models)
        worker.finished_err.connect(self._on_openai_models_err)
        worker.finished.connect(worker.deleteLater)
        self._openai_models_thread = worker
        worker.start()

    def _on_openai_models(self, model_ids: list) -> None:
        if self._openai_models_thread is None:
            return
        self._openai_models_thread = None
        self._set_get_models_busy(False)
        self._openai_model_ids = list(model_ids)
        self._refresh_model_dropdowns()
        if self._openai_model_ids:
            self._append_app_log(
                f"Added {len(self._openai_model_ids)} OpenAI chat models "
                "to the model list.\n"
            )
            return
        QMessageBox.information(
            self,
            _GET_MODELS_LABEL,
            "OpenAI returned no current chat models for this API key.",
        )

    def _on_openai_models_err(self, message: str) -> None:
        if self._openai_models_thread is None:
            return
        self._openai_models_thread = None
        self._set_get_models_busy(False)
        self._append_app_log(f"Could not list OpenAI models: {message}\n")
        QMessageBox.warning(
            self,
            _GET_MODELS_LABEL,
            f"Could not list OpenAI models:\n{message}",
        )

    def _credentials_from_tab(self, source: str) -> SharedCredentials:
        if source == "annotate":
            tab = self.annotate_tab
            return SharedCredentials(
                openai_key=tab.annotate_key.text(),
                hf_token=tab.annotate_hf_token.text(),
                save_model_to_cache=tab.annotate_save_model_to_cache.isChecked(),
                remember_tokens=tab.annotate_remember_tokens.isChecked(),
                self_assess=tab.annotate_self_assess.isChecked(),
            )
        tab = self.coreenrich_tab
        return SharedCredentials(
            openai_key=tab.key.text(),
            hf_token=tab.hf_token.text(),
            save_model_to_cache=tab.save_model_to_cache.isChecked(),
            remember_tokens=tab.remember_tokens.isChecked(),
            self_assess=tab.self_assess.isChecked(),
        )

    def _apply_credentials_to_tabs(self, creds: SharedCredentials) -> None:
        core = self.coreenrich_tab
        ann = self.annotate_tab
        res = self.results_tab
        _blockers = (
            QSignalBlocker(core.key),
            QSignalBlocker(core.hf_token),
            QSignalBlocker(core.save_model_to_cache),
            QSignalBlocker(core.remember_tokens),
            QSignalBlocker(core.self_assess),
            QSignalBlocker(ann.annotate_key),
            QSignalBlocker(ann.annotate_hf_token),
            QSignalBlocker(ann.annotate_save_model_to_cache),
            QSignalBlocker(ann.annotate_remember_tokens),
            QSignalBlocker(ann.annotate_self_assess),
            QSignalBlocker(res.assess_key),
            QSignalBlocker(res.assess_hf_token),
            QSignalBlocker(res.assess_save_model_to_cache),
            QSignalBlocker(res.assess_remember_tokens),
        )
        core.key.setText(creds.openai_key)
        core.hf_token.setText(creds.hf_token)
        core.save_model_to_cache.setChecked(creds.save_model_to_cache)
        core.remember_tokens.setChecked(creds.remember_tokens)
        core.self_assess.setChecked(creds.self_assess)
        ann.annotate_key.setText(creds.openai_key)
        ann.annotate_hf_token.setText(creds.hf_token)
        ann.annotate_save_model_to_cache.setChecked(creds.save_model_to_cache)
        ann.annotate_remember_tokens.setChecked(creds.remember_tokens)
        ann.annotate_self_assess.setChecked(creds.self_assess)
        res.assess_key.setText(creds.openai_key)
        res.assess_hf_token.setText(creds.hf_token)
        res.assess_save_model_to_cache.setChecked(creds.save_model_to_cache)
        res.assess_remember_tokens.setChecked(creds.remember_tokens)

    def _sync_credentials_from(self, source: str) -> SharedCredentials:
        if source == "assess":
            creds = SharedCredentials(
                openai_key=self.results_tab.assess_key.text(),
                hf_token=self.results_tab.assess_hf_token.text(),
                save_model_to_cache=self.results_tab.assess_save_model_to_cache.isChecked(),
                remember_tokens=self.results_tab.assess_remember_tokens.isChecked(),
                self_assess=self.coreenrich_tab.self_assess.isChecked(),
            )
        else:
            creds = credentials_from_source(
                self._credentials_from_tab("core"),
                self._credentials_from_tab("annotate"),
                source,  # type: ignore[arg-type]
            )
        self._apply_credentials_to_tabs(creds)
        return creds

    def _wire_shared_credential_fields(self) -> None:
        core = self.coreenrich_tab
        ann = self.annotate_tab
        res = self.results_tab

        def _mirror_key(text: str) -> None:
            self._mirror_line_edit(core.key, text)
            self._mirror_line_edit(ann.annotate_key, text)
            self._mirror_line_edit(res.assess_key, text)

        def _mirror_hf(text: str) -> None:
            self._mirror_line_edit(core.hf_token, text)
            self._mirror_line_edit(ann.annotate_hf_token, text)
            self._mirror_line_edit(res.assess_hf_token, text)

        core.key.textChanged.connect(_mirror_key)
        ann.annotate_key.textChanged.connect(_mirror_key)
        res.assess_key.textChanged.connect(_mirror_key)
        core.hf_token.textChanged.connect(_mirror_hf)
        ann.annotate_hf_token.textChanged.connect(_mirror_hf)
        res.assess_hf_token.textChanged.connect(_mirror_hf)
        for field in (
            core.key,
            ann.annotate_key,
            res.assess_key,
            core.hf_token,
            ann.annotate_hf_token,
            res.assess_hf_token,
        ):
            field.editingFinished.connect(self._persist_remembered_credentials)

    @staticmethod
    def _mirror_line_edit(target: QLineEdit, text: str) -> None:
        if target.text() == text:
            return
        with QSignalBlocker(target):
            target.setText(text)

    def _sync_token_fields_from_main(self):
        self._sync_credentials_from("core")

    def _persist_remembered_credentials(self) -> None:
        if self.coreenrich_tab.remember_tokens.isChecked():
            self.save_token_cache()

    def save_token_cache(self):
        try:
            save_token_state(
                openai_key=self.coreenrich_tab.key.text(),
                hf_token=self.coreenrich_tab.hf_token.text(),
                remember_tokens=bool(
                    self.coreenrich_tab.remember_tokens.isChecked()
                ),
            )
        except SecretStoreError as e:
            with QSignalBlocker(
                self.coreenrich_tab.remember_tokens
            ), QSignalBlocker(
                self.annotate_tab.annotate_remember_tokens
            ), QSignalBlocker(self.results_tab.assess_remember_tokens):
                self.coreenrich_tab.remember_tokens.setChecked(False)
                self.annotate_tab.annotate_remember_tokens.setChecked(False)
                self.results_tab.assess_remember_tokens.setChecked(False)
            QMessageBox.warning(
                self,
                "Secure Credential Storage",
                f"Credentials were not persisted: {e}",
            )

    def _show_footer_note(self, message: str) -> None:
        """Brief status in the footer. An active run keeps its progress text."""
        self._append_app_log(f"{message}\n", mirror_to_run_log=False)
        if self._is_any_run_active():
            return
        self._footer_note = message
        self._run_status_label.setText(message)
        self._run_status_label.setToolTip(message)
        self._run_status_label.setAccessibleName(message)
        timer = getattr(self, "_footer_note_timer", None)
        if timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(self._clear_footer_note)
            self._footer_note_timer = timer
        timer.start(6000)

    def _clear_footer_note(self) -> None:
        note = getattr(self, "_footer_note", "")
        self._footer_note = ""
        if (
            note
            and self._run_status_label.text() == note
            and not self._is_any_run_active()
        ):
            restored = (
                getattr(self, "_analysis_progress_text", "")
                or "Analysis Progress: Idle"
            )
            self._run_status_label.setText(restored)
            self._run_status_label.setToolTip(restored)
            self._run_status_label.setAccessibleName(restored)

    def clear_saved_tokens(self, wipe_fields=True, notify=True):
        if notify and not self._ask_clear_saved_keys(
            QApplication.activeWindow() or self
        ):
            return
        try:
            clear_token_state()
        except SecretStoreError as e:
            QMessageBox.warning(
                self, "Secure Credential Storage", f"Failed to clear credentials: {e}"
            )
            return
        if wipe_fields:
            with QSignalBlocker(
                self.coreenrich_tab.remember_tokens
            ), QSignalBlocker(
                self.annotate_tab.annotate_remember_tokens
            ), QSignalBlocker(self.results_tab.assess_remember_tokens):
                self.coreenrich_tab.remember_tokens.setChecked(False)
                self.annotate_tab.annotate_remember_tokens.setChecked(False)
                self.results_tab.assess_remember_tokens.setChecked(False)
            self.coreenrich_tab.key.clear()
            self.coreenrich_tab.hf_token.clear()
            self._sync_token_fields_from_main()
        if notify:
            self._show_footer_note("Saved keys cleared.")

    def on_shared_remember_toggled(self, checked: bool, source: str) -> None:
        boxes = {
            "core": self.coreenrich_tab.remember_tokens,
            "annotate": self.annotate_tab.annotate_remember_tokens,
            "assess": self.results_tab.assess_remember_tokens,
        }
        for name, box in boxes.items():
            if name == source:
                continue
            with QSignalBlocker(box):
                box.setChecked(checked)
        if checked:
            self._sync_credentials_from(source)
            self.save_token_cache()
        else:
            self.clear_saved_tokens(wipe_fields=False, notify=False)

    def on_save_model_to_cache_toggled(self, checked):
        with QSignalBlocker(
            self.annotate_tab.annotate_save_model_to_cache
        ), QSignalBlocker(self.results_tab.assess_save_model_to_cache):
            self.annotate_tab.annotate_save_model_to_cache.setChecked(checked)
            self.results_tab.assess_save_model_to_cache.setChecked(checked)

    def on_annotate_save_model_to_cache_toggled(self, checked):
        with QSignalBlocker(
            self.coreenrich_tab.save_model_to_cache
        ), QSignalBlocker(self.results_tab.assess_save_model_to_cache):
            self.coreenrich_tab.save_model_to_cache.setChecked(checked)
            self.results_tab.assess_save_model_to_cache.setChecked(checked)

    def on_assess_save_model_to_cache_toggled(self, checked):
        with QSignalBlocker(
            self.coreenrich_tab.save_model_to_cache
        ), QSignalBlocker(self.annotate_tab.annotate_save_model_to_cache):
            self.coreenrich_tab.save_model_to_cache.setChecked(checked)
            self.annotate_tab.annotate_save_model_to_cache.setChecked(checked)

    def on_self_assess_toggled(self, checked):
        with QSignalBlocker(self.annotate_tab.annotate_self_assess):
            self.annotate_tab.annotate_self_assess.setChecked(checked)

    def on_annotate_self_assess_toggled(self, checked):
        with QSignalBlocker(self.coreenrich_tab.self_assess):
            self.coreenrich_tab.self_assess.setChecked(checked)

    def _delete_cached_model_files(
        self, canonical_model_name: str
    ) -> tuple[int, list[str]]:
        return remove_cached_model_artifacts(canonical_model_name)

    def _model_cache_status(self, canonical_model_name: str):
        cfg = model_catalog.LLAMACPP_MODELS.get(canonical_model_name) or {}
        repo_id = str(cfg.get("repo_id") or "")
        filename = str(cfg.get("filename") or "")
        if not repo_id or not filename:
            return None
        return inspect_model_status(repo_id, filename)

    def _model_is_in_use(self, canonical_model_name: str) -> bool:
        run = self._run_arbiter.active
        if run is None:
            return False
        if run.kind == "coreenrich":
            selected = self.coreenrich_tab.model.currentText()
        elif run.kind == "annotate":
            selected = self.annotate_tab.annotate_model.currentText()
        else:
            selected = self.results_tab.assess_model.currentText()
        return model_catalog.resolve_model_name(selected) == canonical_model_name

    def _refresh_model_cache_list_widget(self, list_widget: QListWidget) -> None:
        list_widget.clear()

        status_labels = {
            READY: "Ready",
            "not_downloaded": "Not downloaded",
            "queued": "Queued",
            "downloading": "Downloading",
            INTERRUPTED: "Interrupted",
            "verifying": "Verifying",
            FAILED: "Failed",
            INVALID: "Invalid",
        }
        rows = []
        for canonical, meta in model_catalog.LLAMACPP_MODELS.items():
            status = self._model_cache_status(canonical)
            state = status.state if status is not None else "not_downloaded"
            rows.append({
                "canonical": canonical,
                "repo_id": meta.get("repo_id", ""),
                "filename": meta.get("filename", ""),
                "revision": str(meta.get("revision") or "").strip(),
                "state": state,
                "status": status,
            })

        for row in rows:
            status = row["status"]
            state_label = status_labels.get(row["state"], row["state"])
            detail = ""
            if status is not None and status.expected_bytes:
                detail = " · " + format_transfer(
                    status.downloaded_bytes, status.expected_bytes
                )
            elif status is not None and status.detail and row["state"] != READY:
                detail = " · " + status.detail
            if status is not None and status.error_kind == "stall":
                detail += " · stalled"
            pin = f"\n{row['revision']}" if row["revision"] else ""
            label = (
                f"{row['canonical']}\n"
                f"{state_label}{detail} · {row['repo_id']}\n"
                f"{row['filename']}{pin}"
            )

            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, row["canonical"])
            item.setData(Qt.UserRole + 1, row["state"])
            palette = list_widget.palette()
            if row["state"] == READY:
                item.setForeground(palette.color(QPalette.ColorRole.WindowText))
            else:
                item.setForeground(
                    palette.color(
                        QPalette.ColorGroup.Disabled,
                        QPalette.ColorRole.WindowText,
                    )
                )
            list_widget.addItem(item)

    def browse_zip(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select GSEA results (.zip), or cancel to pick a folder",
            "",
            "GSEA Results (*.zip)",
        )
        if file_path:
            self.coreenrich_tab.zip_path.setText(file_path)
            self.coreenrich_tab._load_gsea_results_for_path()
            return
        folder_path = QFileDialog.getExistingDirectory(
            self, "Select GSEA output directory (extracted or folder)", ""
        )
        if folder_path:
            self.coreenrich_tab.zip_path.setText(folder_path)
            self.coreenrich_tab._load_gsea_results_for_path()

    def browse_gct(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select GCT File", "", "GCT Files (*.gct)"
        )
        if path:
            self.coreenrich_tab.gct_path.setText(path)

    def browse_results(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Results File",
            str(lea_paths.app_writable_root()),
            "Results (*.json *.html)",
        )
        if path:
            self.results_tab.results_file.setText(path)

    def browse_annotate_gmt(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select GMT file", "", "GMT Files (*.gmt)"
        )
        if path:
            self.annotate_tab.annotate_gmt_path.setText(path)

    def load_results(self):
        path = self.results_tab.results_file.text()
        if path:
            self.results_tab.results_viewer.add_result_tab(
                path, replace_if_placeholder=True)

    def toggle_self_assess_run(self) -> None:
        active = self._run_arbiter.active
        if self._is_self_assess_running() or (
            active is not None and active.kind == "self_assess"
        ):
            self.stop_self_assess()
        else:
            self.run_self_assess()

    def stop_self_assess(self) -> None:
        run = self._run_arbiter.active
        if run is None or run.kind != "self_assess":
            return
        self._request_stop_active_run()

    def run_self_assess(self) -> None:
        results_path = self.results_tab.results_file.text().strip()
        if not results_path:
            QMessageBox.warning(
                self,
                "Missing results",
                "Select a finished .json or .html report before running self-assessment.",
            )
            return
        if not Path(results_path).is_file():
            QMessageBox.warning(
                self,
                "Missing results",
                f"Results file not found:\n{results_path}",
            )
            return

        tab = self.results_tab
        model_name = tab.assess_model.currentText().strip()
        if not model_name:
            QMessageBox.warning(
                self,
                "Missing model",
                "Select a model for self-assessment on the Results tab.",
            )
            return

        cli_args = [
            "--results",
            results_path,
            "--model",
            model_name,
            "--seed",
            str(tab.assess_seed.value()),
            "--temperature",
            str(tab.assess_temp.value()),
            "--save_model_to_cache",
            str(tab.assess_save_model_to_cache.isChecked()),
        ]

        run = self._run_arbiter.try_begin(
            ActiveRun(kind="self_assess", method="self_assess")
        )
        if run is None:
            self._warn_run_busy()
            return

        self._reset_run_log_mirror()
        self.analysis_output.clear()
        self._append_app_log(
            "Starting post-run self-assessment; "
            "model text → Live run output, diagnostics → this log…\n"
        )
        self._append_analysis_output(
            "Starting self-assessment (model output will appear below)…\n"
        )

        if lea_paths.is_pyinstaller_bundle():
            prog = str(lea_paths.frozen_runtime_executable())
            argv = ["--lea-self-assess"] + cli_args
        else:
            module_path = lea_paths.bundle_root() / "self_assess.py"
            prog = sys.executable
            argv = ["-u", str(module_path)] + cli_args
        self.self_assess_process.setProgram(prog)
        self.self_assess_process.setArguments(argv)
        self.self_assess_process.setWorkingDirectory(
            str(lea_paths.app_writable_root())
        )
        env = _qprocess_environment_for_children()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert(CONTROL_TOKEN_ENV, run.control_token)
        _insert_secret_env(
            env,
            tab.assess_key.text(),
            tab.assess_hf_token.text(),
        )
        self.self_assess_process.setProcessEnvironment(env)

        self._refresh_run_controls()
        self._begin_worker_process(
            self.self_assess_process,
            kind="self_assess",
            failure_log="Failed to start the self-assessment process.\n",
            failure_message="Failed to start the self-assessment process.",
        )

    def _on_self_assess_stdout(self):
        data = bytes(self.self_assess_process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        if data:
            self._append_analysis_output(data)

    def _on_self_assess_stderr(self):
        data = bytes(self.self_assess_process.readAllStandardError()).decode(
            "utf-8", errors="replace"
        )
        self._append_worker_stderr("self_assess", data)

    def _drain_self_assess_process_buffers(self):
        out = bytes(self.self_assess_process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        err = bytes(self.self_assess_process.readAllStandardError()).decode(
            "utf-8", errors="replace"
        )
        if out:
            self._append_analysis_output(out)
        self._append_worker_stderr("self_assess", err, final=True)

    def _present_run_outcome(
        self,
        outcome: str,
        *,
        exit_code: int,
        spec: _FinishedRunCopy,
        status_label: str = "",
        on_reports=None,
        after_failure=None,
    ) -> None:
        """Show the shared completion dialog, toast, and progress footer."""
        if outcome == "success":
            if spec.success_log:
                self._append_app_log(spec.success_log)
            if on_reports is not None:
                on_reports()
            self._show_run_terminal_state("completed", spec.success_footer)
            if spec.success_dialog is not None:
                title, body = spec.success_dialog
                QMessageBox.information(self, title, body)
            self._show_os_toast("CoreEnrich", spec.success_toast)
            return
        if outcome == "partial":
            self._show_run_terminal_state("completed", spec.partial_footer)
            self._append_app_log(spec.partial_log)
            if on_reports is not None:
                on_reports()
            title, body = spec.partial_dialog
            QMessageBox.warning(self, title, body)
            self._show_os_toast("CoreEnrich", spec.partial_toast)
            return
        if outcome == "missing_report":
            self._append_app_log(spec.missing_log)
            self._show_run_terminal_state("failed", spec.missing_footer)
            title, body = spec.missing_dialog
            QMessageBox.warning(self, title, body)
            self._show_os_toast("CoreEnrich", spec.missing_toast)
            return
        if spec.failure_log:
            self._append_app_log(
                spec.failure_log.format(exit_code=exit_code, status=status_label)
            )
        detail = _failure_detail(self._last_workflow_error, spec.failure_fallback)
        self._show_run_terminal_state("failed", detail)
        if spec.failure_intro:
            body = f"{spec.failure_intro.format(exit_code=exit_code)}\n\n{detail}"
        else:
            body = detail
        QMessageBox.critical(self, spec.failure_title, body)
        self._show_os_toast(
            "CoreEnrich", spec.failure_toast.format(exit_code=exit_code)
        )
        if after_failure is not None:
            after_failure()

    def _on_self_assess_finished(self, exit_code, exit_status):
        if self._consume_reported_start_failure():
            self._drain_self_assess_process_buffers()
            self._finish_active_run("self_assess")
            return
        self._drain_self_assess_process_buffers()
        finished_run = self._finish_active_run("self_assess")
        if self._close_coordinator.state in {"cancelling", "ready"}:
            return
        if finished_run is not None and finished_run.stopping:
            self._append_app_log("\nSelf-assessment stopped by user.\n")
            self._show_run_terminal_state("stopped", "Self-assessment stopped by user.")
            return
        normal_exit = exit_status == QProcess.NormalExit
        report = self._resolve_report_for_run(finished_run) if normal_exit else None
        outcome = classify_run_outcome(
            exit_code=exit_code,
            crashed=not normal_exit,
            report_path=report,
        )
        if outcome in {"success", "partial"} and report:
            self.results_tab.results_file.setText(report)
            folder = os.path.basename(os.path.dirname(report))
            tab_title = f"SELF_ASSESS · {folder} · {os.path.basename(report)}"
            self.results_tab.results_viewer.add_result_tab(
                report, title=tab_title, replace_if_placeholder=True
            )
            self.tabs.setCurrentWidget(self.results_tab)
            self._append_app_log(
                f"Loaded self-assessment report into Results: {report}\n"
            )
        self._present_run_outcome(
            outcome,
            exit_code=exit_code,
            spec=_SELF_ASSESS_RUN_COPY,
        )

    def _on_self_assess_process_error(self, process_error):
        self._handle_worker_process_error(
            "self_assess",
            process_error,
            self.self_assess_process,
            self._drain_self_assess_process_buffers,
        )

    def _resolve_report_for_run(self, run: ActiveRun | None) -> str | None:
        if run is not None and run.output_dir is not None:
            latest = find_report_in_output_dir(run.method, run.output_dir)
            return str(latest) if latest is not None else None
        return None

    def _reset_run_log_mirror(self) -> None:
        self._active_run_log_path = None
        self._pending_run_log_mirror = []
        self._last_workflow_error = None
        self._stderr_control_buffers = {
            "coreenrich": "",
            "annotate": "",
            "self_assess": "",
        }

    def _capture_run_log_path_from_stderr(self, kind: str, data: str) -> None:
        run = self._run_arbiter.active
        if run is None or run.kind != kind:
            return
        output_dir = parse_output_directory_marker(
            data, expected_token=run.control_token
        )
        if not output_dir:
            return
        if not run.bind_output_dir(output_dir):
            self._append_app_log(
                "Ignored a conflicting worker output-directory marker.\n",
                mirror_to_run_log=False,
            )
            return
        self._active_run_log_path = run.log_path
        pending = self._pending_run_log_mirror
        self._pending_run_log_mirror = []
        if self._active_run_log_path is not None:
            for chunk in pending:
                lea_io.append_run_log_at(self._active_run_log_path, chunk)

    def _append_worker_stderr(
        self, kind: str, text: str, *, final: bool = False
    ) -> None:
        buffered = self._stderr_control_buffers.get(kind, "") + (text or "")
        lines = buffered.splitlines(keepends=True)
        remainder = ""
        if (
            lines
            and not final
            and not lines[-1].endswith(("\n", "\r", "\u2028", "\u2029"))
        ):
            remainder = lines.pop()
        self._stderr_control_buffers[kind] = "" if final else remainder
        framed = "".join(lines)
        if final and remainder:
            framed += remainder

        run = self._run_arbiter.active
        expected_token = (
            run.control_token if run is not None and run.kind == kind else None
        )
        if framed and expected_token is not None:
            self._capture_run_log_path_from_stderr(kind, framed)
            parsed_error = parse_workflow_error_marker(
                framed, expected_token=expected_token
            )
            if parsed_error:
                self._last_workflow_error = parsed_error
            progress = parse_progress_marker(framed, expected_token=expected_token)
            if progress:
                self._apply_run_progress(progress)
        visible = visible_worker_stderr(framed)
        if visible:
            # The worker already tees stderr into run.log. Hide control frames
            # in the visible log; the progress panel shows their content.
            self._append_app_log(visible, mirror_to_run_log=False)

    def _mirror_app_log_to_file(self, text: str) -> None:
        if not text:
            return
        if self._active_run_log_path is None:
            self._pending_run_log_mirror.append(text)
            return
        lea_io.append_run_log_at(self._active_run_log_path, text)

    def _append_app_log(self, text: str, *, mirror_to_run_log: bool = True):
        sanitized = _sanitize_backend_log_text(text)
        self._queue_text_append(self.app_log, sanitized)
        if mirror_to_run_log:
            self._mirror_app_log_to_file(sanitized)

    def _show_os_toast(self, title: str, message: str, timeout_ms: int = 6000):
        if self._tray_icon is None:
            return
        try:
            self._tray_icon.showMessage(
                title, message, QSystemTrayIcon.Information, timeout_ms
            )
        except Exception:
            pass

    def _show_about_dialog(self) -> None:
        """Show a simple About dialog with version and contact link."""
        try:
            ver = COREENRICH_VERSION
        except Exception:
            ver = "?"

        dlg = QDialog(self)
        dlg.setWindowTitle("About")
        lay = QVBoxLayout(dlg)

        label = QLabel(f"<b>MSigDB CoreEnrich</b><br/>version {ver}", dlg)
        label.setTextFormat(Qt.RichText)
        lay.addWidget(label)

        contact = QLabel(
            '<a href="https://docs.gsea-msigdb.org/#Contact/">Contact Us</a>', dlg
        )
        contact.setTextFormat(Qt.RichText)
        contact.setOpenExternalLinks(False)
        contact.linkActivated.connect(self._open_safe_about_link)
        lay.addWidget(contact)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        close_btn = QPushButton("Close", dlg)
        close_btn.clicked.connect(dlg.accept)
        btn_row.addWidget(close_btn)
        lay.addLayout(btn_row)

        dlg.exec()

    def _open_safe_about_link(self, target: str) -> None:
        if is_safe_external_url(target):
            QDesktopServices.openUrl(QUrl(target))
            return
        QMessageBox.warning(
            self,
            "Blocked Link",
            "CoreEnrich blocked a non-HTTP(S) link.",
        )

    def _append_textedit_plain(self, te: QPlainTextEdit, text: str):
        self._queue_text_append(te, text)

    def _queue_text_append(self, widget: QPlainTextEdit, text: str):
        if not text:
            return
        pending = self._ui_append_pending.setdefault(widget, [])
        pending.append(text)
        if not self._ui_append_timer.isActive():
            self._ui_append_timer.start(10)

    def _flush_ui_append_buffers(self):
        has_more = False
        for widget, chunks in list(self._ui_append_pending.items()):
            if not chunks:
                self._ui_append_pending.pop(widget, None)
                continue
            total = 0
            out_parts: list[str] = []
            while chunks and total < self._ui_append_chunk_chars:
                piece = chunks.pop(0)
                out_parts.append(piece)
                total += len(piece)
            if out_parts:
                cursor = widget.textCursor()
                cursor.movePosition(QTextCursor.MoveOperation.End)
                cursor.insertText("".join(out_parts))
                widget.setTextCursor(cursor)
                widget.ensureCursorVisible()
            if chunks:
                has_more = True
            else:
                self._ui_append_pending.pop(widget, None)
        if has_more:
            self._ui_append_timer.start(10)

    def _show_analysis_progress(self, text: str) -> None:
        self._analysis_progress_text = text
        self._footer_note = ""
        timer = getattr(self, "_footer_note_timer", None)
        if timer is not None and timer.isActive():
            timer.stop()
        self._run_status_label.setText(text)
        self._run_status_label.setToolTip(text)
        self._run_status_label.setAccessibleName(text)
        self._run_progress.setToolTip(text)

    def _set_run_progress_labels(
        self,
        phase: str,
        operation: str,
        *,
        status: str = "",
        completed: object = None,
        total: object = None,
        elapsed_s: object = None,
    ) -> None:
        self._show_analysis_progress(
            format_run_progress_text(
                phase,
                operation,
                status=status,
                completed=completed,
                total=total,
                elapsed_s=elapsed_s,
            )
        )

    def _show_run_meter(
        self,
        *,
        busy: bool = False,
        maximum: int = 100,
        value: int = 0,
        label: str = "",
    ) -> None:
        bar = self._run_progress
        if busy:
            bar.setRange(0, 0)
            bar.setFormat("")
            bar.setTextVisible(False)
            return
        bar.setRange(0, maximum)
        bar.setValue(value)
        bar.setFormat(label)
        bar.setTextVisible(bool(label))

    def _apply_run_progress(self, progress: dict) -> None:
        phase = progress.get("phase") or "Analysis"
        operation = progress.get("operation") or ""
        status = progress.get("status") or ""
        completed = progress.get("completed")
        total = progress.get("total")
        if status == "failed":
            phase_text = f"Failed: {phase}"
        elif status == "completed":
            phase_text = f"Completed: {phase}"
        else:
            phase_text = phase
        self._set_run_progress_labels(
            phase_text,
            operation,
            status=status,
            completed=completed,
            total=total,
            elapsed_s=progress.get("elapsed_s"),
        )
        if (
            isinstance(completed, int)
            and not isinstance(completed, bool)
            and isinstance(total, int)
            and not isinstance(total, bool)
            and total > 0
        ):
            maximum, value, label = progress_bar_counts(completed, total)
            self._show_run_meter(maximum=maximum, value=value, label=label)
        elif status in {"start", "heartbeat", "progress"}:
            self._show_run_meter(busy=True)

    def _show_run_terminal_state(self, state: str, detail: str = "") -> None:
        labels = {
            "completed": "Completed",
            "stopped": "Stopped",
            "failed": "Failed",
        }
        label = labels.get(state, state)
        self._set_run_progress_labels(label, detail, status=state)
        self._show_run_meter(
            maximum=100,
            value=100 if state == "completed" else 0,
            label=label,
        )

    def _append_analysis_output(self, text: str):
        """LEA/LERA child: stdout only (model narrative); stderr goes to the backend log."""
        self._append_textedit_plain(self.analysis_output, text)

    def _on_analysis_stdout(self):
        data = bytes(self.analysis_process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        if data:
            self._append_analysis_output(data)

    def _on_analysis_stderr(self):
        data = bytes(self.analysis_process.readAllStandardError()).decode(
            "utf-8", errors="replace"
        )
        if data:
            self._append_worker_stderr("coreenrich", data)

    @staticmethod
    def _apply_run_stop_button(
        button: QPushButton, run_label: str, *, running: bool
    ) -> None:
        button.setText("Stop" if running else run_label)
        MainWindow._style_run_button(button, running=running)

    def _is_coreenrich_running(self) -> bool:
        return self.analysis_process.state() != QProcess.NotRunning

    def _is_annotate_running(self) -> bool:
        return self.annotate_process.state() != QProcess.NotRunning

    def _is_self_assess_running(self) -> bool:
        return self.self_assess_process.state() != QProcess.NotRunning

    def _refresh_run_controls(self) -> None:
        active = self._run_arbiter.active
        core_busy = active is not None and active.kind == "coreenrich"
        ann_busy = active is not None and active.kind == "annotate"
        assess_busy = active is not None and active.kind == "self_assess"
        stopping = bool(active and active.stopping)
        self._apply_run_stop_button(
            self.coreenrich_tab.run_btn,
            self.coreenrich_tab._run_label,
            running=core_busy,
        )
        self._apply_run_stop_button(
            self.annotate_tab.run_btn,
            self.annotate_tab._run_label,
            running=ann_busy,
        )
        self._apply_run_stop_button(
            self.results_tab.self_assess_btn,
            option_specs.SELF_ASSESS_RESULTS_BUTTON_LABEL,
            running=assess_busy,
        )
        if stopping or self._close_coordinator.state == "cancelling":
            self.coreenrich_tab.run_btn.setEnabled(False)
            self.annotate_tab.run_btn.setEnabled(False)
            self.results_tab.self_assess_btn.setEnabled(False)
            return
        self.coreenrich_tab.run_btn.setEnabled(active is None or core_busy)
        self.annotate_tab.run_btn.setEnabled(active is None or ann_busy)
        self.results_tab.self_assess_btn.setEnabled(active is None or assess_busy)
        self.coreenrich_tab.setEnabled(not core_busy)
        self.annotate_tab.setEnabled(not ann_busy)
        self.results_tab.set_run_configuration_enabled(not assess_busy)

    def _set_coreenrich_run_button(self, *, running: bool) -> None:
        self._refresh_run_controls()

    def _set_annotate_run_button(self, *, running: bool) -> None:
        self._refresh_run_controls()

    def toggle_coreenrich_run(self) -> None:
        active = self._run_arbiter.active
        if self._is_coreenrich_running() or (
            active is not None and active.kind == "coreenrich"
        ):
            self.stop_analysis()
        else:
            self.run_analysis()

    def toggle_annotate_run(self) -> None:
        active = self._run_arbiter.active
        if self._is_annotate_running() or (
            active is not None and active.kind == "annotate"
        ):
            self.stop_annotate_live()
        else:
            self.run_annotate_live()

    def _warn_run_busy(self) -> None:
        QMessageBox.warning(
            self,
            "Busy",
            "A CoreEnrich, Annotate, or self-assessment run is already in progress.",
        )

    def _stop_qprocess_cooperative(self, proc: QProcess) -> None:
        if proc.state() == QProcess.NotRunning:
            return
        proc.terminate()
        if not self._stop_escalate_timer.isActive():
            self._stop_escalate_timer.start(STOP_TERMINATE_WAIT_MS)

    def _begin_worker_process(
        self,
        process: QProcess,
        *,
        kind: str,
        failure_log: str,
        failure_message: str,
        cleanup=None,
    ) -> None:
        """Start a worker and report a failed launch from a timer.

        ``waitForStarted`` would freeze the GUI for the whole timeout. The
        timer leaves the event loop free and raises the same dialog if the
        process has not started.
        """
        self._worker_start_attempt = {
            "process": process,
            "kind": kind,
            "failure_log": failure_log,
            "failure_message": failure_message,
            "cleanup": cleanup,
            "started": False,
        }
        process.start()
        self._worker_start_timer.start(self._worker_start_timeout_ms)

    def _note_worker_started(self) -> None:
        attempt = self._worker_start_attempt
        if attempt is None or self.sender() is not attempt["process"]:
            return
        attempt["started"] = True
        self._worker_start_timer.stop()

    def _report_worker_start_failure(self) -> None:
        attempt = self._worker_start_attempt
        if attempt is None or attempt["started"]:
            return
        process = attempt["process"]
        if process.state() == QProcess.Running:
            return
        self._worker_start_attempt = None
        self._worker_start_reported_failure = True
        if process.state() != QProcess.NotRunning:
            process.kill()
        self._append_app_log(attempt["failure_log"])
        self._finish_active_run(attempt["kind"])
        cleanup = attempt["cleanup"]
        if cleanup is not None:
            cleanup()
        if self._close_coordinator.state in {"cancelling", "ready"}:
            return
        QMessageBox.critical(self, "Error", attempt["failure_message"])

    def _consume_reported_start_failure(self) -> bool:
        if not self._worker_start_reported_failure:
            return False
        self._worker_start_reported_failure = False
        return True

    def _handle_worker_process_error(
        self, kind: str, process_error, proc: QProcess, drain, cleanup=None
    ) -> None:
        """Classify a QProcess error without stealing the finished() signal.

        ``Crashed`` is emitted before ``finished()``. Finishing the run here
        makes a user kill look like a failure. ``FailedToStart`` does not emit
        ``finished()``, so that case still closes the run.
        """
        drain()
        label = {
            "coreenrich": "Analysis",
            "annotate": "Annotate",
        }.get(kind, "Self-assessment")
        run = self._run_arbiter.active
        user_stop = run is not None and run.kind == kind and run.stopping
        if process_error == QProcess.ProcessError.Crashed:
            if not user_stop:
                self._append_app_log(f"\n{label} process error: {process_error}\n")
            return
        self._append_app_log(f"\n{label} process error: {process_error}\n")
        if proc.state() != QProcess.NotRunning:
            return
        finished_run = self._finish_active_run(kind)
        if cleanup is not None:
            cleanup()
        if self._close_coordinator.state in {"cancelling", "ready"}:
            return
        stopped = user_stop or (
            finished_run is not None and finished_run.stopping
        )
        if stopped:
            stopped_text = {
                "coreenrich": "Analysis stopped by user.",
                "annotate": "Annotate run stopped by user.",
            }.get(kind, "Self-assessment stopped by user.")
            self._append_app_log(f"\n{stopped_text}\n")
            self._show_run_terminal_state("stopped", stopped_text)
            return
        self._show_run_terminal_state(
            "failed", f"{label} process error: {process_error}"
        )

    def _escalate_process_kill(self) -> None:
        for proc in (
            self.analysis_process,
            self.annotate_process,
            self.self_assess_process,
        ):
            if proc.state() != QProcess.NotRunning:
                proc.kill()

    def _request_stop_active_run(self) -> None:
        run = self._run_arbiter.active
        if run is None:
            return
        run.stopping = True
        self._refresh_run_controls()
        if run.kind == "coreenrich":
            proc = self.analysis_process
        elif run.kind == "annotate":
            proc = self.annotate_process
        else:
            proc = self.self_assess_process
        if run.output_dir is not None:
            try:
                (run.output_dir / CANCEL_REQUEST_FILENAME).write_text(
                    "cancel\n", encoding="utf-8"
                )
                self._append_app_log(
                    "Cancellation requested; waiting for the worker to stop safely.\n"
                )
                if not self._stop_escalate_timer.isActive():
                    self._stop_escalate_timer.start(STOP_TERMINATE_WAIT_MS)
                return
            except OSError as exc:
                self._append_app_log(
                    f"Could not write the cooperative cancellation request: {exc}\n"
                )
        self._stop_qprocess_cooperative(proc)

    def _finish_active_run(self, kind: str) -> ActiveRun | None:
        if self._stop_escalate_timer.isActive() and not (
            self._is_coreenrich_running()
            or self._is_annotate_running()
            or self._is_self_assess_running()
        ):
            self._stop_escalate_timer.stop()
        finished = self._run_arbiter.finish(kind)
        self._refresh_run_controls()
        if self._close_coordinator.state == "cancelling":
            QTimer.singleShot(0, self._poll_graceful_close)
        return finished

    def _on_analysis_finished(self, exit_code, exit_status):
        if self._consume_reported_start_failure():
            self._drain_analysis_process_buffers()
            self._finish_active_run("coreenrich")
            return
        self._drain_analysis_process_buffers()
        finished_run = self._finish_active_run("coreenrich")
        if self._close_coordinator.state in {"cancelling", "ready"}:
            return
        if finished_run is not None and finished_run.stopping:
            self._append_app_log("\nAnalysis stopped by user.\n")
            self._show_run_terminal_state("stopped", "Analysis stopped by user.")
            return
        normal_exit = exit_status == QProcess.NormalExit
        report = self._resolve_report_for_run(finished_run) if normal_exit else None
        outcome = classify_run_outcome(
            exit_code=exit_code,
            crashed=not normal_exit,
            report_path=report,
        )
        if outcome in {"success", "partial"} and report:
            self.results_tab.results_file.setText(report)
            m = (finished_run.method if finished_run else "").upper() or "RUN"
            folder = os.path.basename(os.path.dirname(report))
            tab_title = f"{m} · {folder} · {os.path.basename(report)}"
            self.results_tab.results_viewer.add_result_tab(
                report, title=tab_title, replace_if_placeholder=True
            )
            self.tabs.setCurrentWidget(self.results_tab)
            self._append_app_log(
                f"Loaded report into Results: {report}\n")
        self._present_run_outcome(
            outcome,
            exit_code=exit_code,
            spec=_ANALYSIS_RUN_COPY,
        )

    def _on_analysis_process_error(self, process_error):
        self._handle_worker_process_error(
            "coreenrich",
            process_error,
            self.analysis_process,
            self._drain_analysis_process_buffers,
        )

    def _drain_analysis_process_buffers(self):
        out = bytes(self.analysis_process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        err = bytes(self.analysis_process.readAllStandardError()).decode(
            "utf-8", errors="replace"
        )
        if out:
            self._append_analysis_output(out)
        self._append_worker_stderr("coreenrich", err, final=True)

    def stop_analysis(self) -> None:
        run = self._run_arbiter.active
        if run is None or run.kind != "coreenrich":
            if self._is_coreenrich_running():
                self._stop_qprocess_cooperative(self.analysis_process)
            return
        if run.stopping:
            return
        self._append_app_log("\nStopping analysis (cooperative)…\n")
        self._request_stop_active_run()

    def run_analysis(self):
        if self._run_arbiter.busy() or self._is_annotate_running():
            self._warn_run_busy()
            return
        if self._is_coreenrich_running():
            QMessageBox.warning(
                self, "Busy", "An analysis run is already in progress.")
            return

        self._sync_credentials_from("core")
        cli_args = self.coreenrich_tab.build_cli_args()
        if self.coreenrich_tab.remember_tokens.isChecked():
            self.save_token_cache()

        run = self._run_arbiter.try_begin(
            ActiveRun(
                kind="coreenrich",
                method=self.coreenrich_tab.current_method(),
            )
        )
        if run is None:
            self._warn_run_busy()
            return
        self._last_analysis_method = run.method
        self._reset_run_log_mirror()
        self.analysis_output.clear()
        self._apply_run_progress(
            {
                "phase": "Starting",
                "operation": "Preparing the analysis",
                "status": "start",
                "completed": None,
                "total": None,
            }
        )
        self._append_app_log(
            "Starting analysis; model text → Live run output, diagnostics → this log…\n"
        )
        self._append_analysis_output(
            "Starting analysis (model output will appear below)…\n"
        )

        if lea_paths.is_pyinstaller_bundle():
            prog = str(lea_paths.frozen_runtime_executable())
            argv = ["--lea-runtime"] + cli_args
        else:
            rt = lea_paths.bundle_root() / "runtime.py"
            prog = sys.executable
            argv = ["-u", str(rt)] + cli_args
        self.analysis_process.setProgram(prog)
        self.analysis_process.setArguments(argv)
        self.analysis_process.setWorkingDirectory(
            str(lea_paths.app_writable_root()))
        env = _qprocess_environment_for_children()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert(CONTROL_TOKEN_ENV, run.control_token)
        _insert_secret_env(
            env,
            self.coreenrich_tab.key.text(),
            self.coreenrich_tab.hf_token.text(),
        )
        self.analysis_process.setProcessEnvironment(env)

        self._refresh_run_controls()
        self._begin_worker_process(
            self.analysis_process,
            kind="coreenrich",
            failure_log="Failed to start the analysis process.\n",
            failure_message="Failed to start the analysis process.",
        )

    def _create_temp_gmt_from_input(self):
        set_name = self.annotate_tab.annotate_set_name.text().strip() or "input_genes"
        if any(char in set_name for char in "\t\r\n"):
            raise ValueError("Gene set name cannot contain tabs or line breaks.")
        raw_genes = self.annotate_tab.annotate_genes.toPlainText().strip()
        if not raw_genes:
            raise ValueError("Please paste at least one gene symbol.")

        normalized = (
            raw_genes.replace(",", " ")
            .replace("\t", " ")
            .replace("\r", " ")
            .replace("\n", " ")
        )
        genes = [token for token in normalized.split(" ") if token]
        if not genes:
            raise ValueError(
                "Could not parse any genes from the pasted input.")

        deduped_genes = []
        seen = set()
        for gene in genes:
            if gene not in seen:
                seen.add(gene)
                deduped_genes.append(gene)

        temp_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".gmt", delete=False, encoding="utf-8"
        )
        with temp_file as f:
            f.write(f"{set_name}\tNA\t" + "\t".join(deduped_genes) + "\n")

        self.annotate_temp_gmt_path = temp_file.name
        return temp_file.name

    def _resolve_annotate_gmt_path(self):
        """Use browse/paste GMT path if set; otherwise build a temp GMT from the gene paste box."""
        self.annotate_temp_gmt_path = None
        gmt_in = self.annotate_tab.annotate_gmt_path.text().strip()
        if gmt_in:
            path = str(Path(gmt_in).expanduser().absolute())
            if not os.path.isfile(path):
                raise ValueError(f"GMT file not found: {path}")
            return path
        return self._create_temp_gmt_from_input()

    def _append_annotate_stdout_chunk(self, text: str):
        if not text:
            return
        self._append_textedit_plain(self.analysis_output, text)

    def _append_annotate_stderr_chunk(self, text: str):
        if not text:
            return
        self._append_worker_stderr("annotate", text)

    def _drain_annotate_process_buffers(self):
        remaining_stdout = bytes(self.annotate_process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        remaining_stderr = bytes(self.annotate_process.readAllStandardError()).decode(
            "utf-8", errors="replace"
        )
        if remaining_stdout:
            self._append_annotate_stdout_chunk(remaining_stdout)
        self._append_worker_stderr("annotate", remaining_stderr, final=True)

    def _cleanup_annotate_temp_file(self):
        if self.annotate_temp_gmt_path and os.path.exists(self.annotate_temp_gmt_path):
            try:
                os.remove(self.annotate_temp_gmt_path)
            except OSError:
                pass
        self.annotate_temp_gmt_path = None

    def run_annotate_live(self):
        if self._run_arbiter.busy() or self._is_coreenrich_running():
            self._warn_run_busy()
            return
        if self._is_annotate_running():
            QMessageBox.warning(
                self, "Annotate Running", "An annotate run is already in progress."
            )
            return

        try:
            gmt_path = self._resolve_annotate_gmt_path()
        except ValueError as e:
            QMessageBox.critical(self, "Invalid Input", str(e))
            return
        except Exception as e:
            QMessageBox.critical(
                self, "Error", f"Failed to prepare gene set input: {e}"
            )
            return

        self._sync_credentials_from("annotate")
        self._reset_run_log_mirror()
        self.analysis_output.clear()
        self._append_app_log("Starting annotate run...\n")
        self._append_app_log(
            f"Input: {self.annotate_tab.input_description()}\n")

        model_name = self.annotate_tab.selected_model()
        self._append_app_log(f"\n=== Annotate: {model_name} ===\n")

        cli_args = self.annotate_tab.build_cli_args(gmt_path)
        if self.annotate_tab.annotate_remember_tokens.isChecked():
            self.save_token_cache()

        self._append_app_log(
            f"Annotate process starting (model={self.annotate_tab.selected_model()}); "
            "model text → Live run output (stdout); diagnostics → this log (stderr).\n"
        )

        run = self._run_arbiter.try_begin(
            ActiveRun(
                kind="annotate",
                method="annotate",
                temp_gmt_path=self.annotate_temp_gmt_path,
            )
        )
        if run is None:
            self._cleanup_annotate_temp_file()
            self._warn_run_busy()
            return
        self._last_analysis_method = "annotate"

        if lea_paths.is_pyinstaller_bundle():
            prog = str(lea_paths.frozen_runtime_executable())
            argv = ["--lea-runtime"] + cli_args
        else:
            rt = lea_paths.bundle_root() / "runtime.py"
            prog = sys.executable
            argv = ["-u", str(rt)] + cli_args
        self.annotate_process.setProgram(prog)
        self.annotate_process.setArguments(argv)
        self.annotate_process.setWorkingDirectory(
            str(lea_paths.app_writable_root()))
        process_env = _qprocess_environment_for_children()
        process_env.insert("PYTHONUNBUFFERED", "1")
        process_env.insert("PYTHONFAULTHANDLER", "1")
        process_env.insert(CONTROL_TOKEN_ENV, run.control_token)
        _insert_secret_env(
            process_env,
            self.annotate_tab.annotate_key.text(),
            self.annotate_tab.annotate_hf_token.text(),
        )
        self.annotate_process.setProcessEnvironment(process_env)

        self._refresh_run_controls()
        self._begin_worker_process(
            self.annotate_process,
            kind="annotate",
            failure_log="Failed to start the annotate process.\n",
            failure_message="Failed to start the annotate process.",
            cleanup=self._cleanup_annotate_temp_file,
        )

    def _on_annotate_stdout(self):
        data = bytes(self.annotate_process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        if data:
            self._append_annotate_stdout_chunk(data)

    def _on_annotate_stderr(self):
        data = bytes(self.annotate_process.readAllStandardError()).decode(
            "utf-8", errors="replace"
        )
        if data:
            self._append_annotate_stderr_chunk(data)

    def stop_annotate_live(self):
        run = self._run_arbiter.active
        if run is None or run.kind != "annotate":
            if self._is_annotate_running():
                self._stop_qprocess_cooperative(self.annotate_process)
            return
        if run.stopping:
            return
        self._append_app_log("\nStopping annotate (cooperative)…\n")
        self._request_stop_active_run()

    def on_annotate_finished(self, exit_code, exit_status):
        if self._consume_reported_start_failure():
            self._drain_annotate_process_buffers()
            self._finish_active_run("annotate")
            self._cleanup_annotate_temp_file()
            return
        self._drain_annotate_process_buffers()
        finished_run = self._finish_active_run("annotate")
        closing = self._close_coordinator.state in {"cancelling", "ready"}
        if closing:
            self._cleanup_annotate_temp_file()
            return
        if finished_run is not None and finished_run.stopping:
            self._append_app_log("\nAnnotate run stopped by user.\n")
            self._show_run_terminal_state("stopped", "Annotate run stopped by user.")
            self._cleanup_annotate_temp_file()
            return
        status_label = "normal" if exit_status == QProcess.NormalExit else "crashed"
        reports = []
        if finished_run is not None and finished_run.output_dir is not None:
            reports = find_reports_in_output_dir("annotate", finished_run.output_dir)
        outcome = classify_run_outcome(
            exit_code=exit_code,
            crashed=exit_status != QProcess.NormalExit,
            report_path=reports,
        )
        def _load_reports() -> None:
            if outcome == "success" or reports:
                self._load_annotate_report_into_results_viewer(finished_run)

        def _log_native_failure() -> None:
            if exit_code in (11, 139):
                self._append_app_log(
                    "Detected process crash (signal 11/segfault). This is usually from a native backend "
                    "(often llama-cpp). Try a non-llama model (e.g., gpt-5.5), or check llama-cpp setup.\n"
                )
            elif exit_code == 134:
                self._append_app_log(
                    "Detected process abort (signal 6/SIGABRT). This is also usually from a native backend "
                    "(often llama-cpp / runtime mismatch). Try a non-llama model (e.g., gpt-5.5) to confirm, "
                    "then reinstall llama-cpp-python for your environment.\n"
                )
            elif exit_status != QProcess.NormalExit:
                self._append_app_log(
                    "Detected abnormal process termination. If using a local llama-cpp model, this commonly means "
                    "a backend/runtime mismatch. Try a hosted model first, then re-check local backend setup.\n"
                    "Check run.log in the run output folder for captured diagnostics.\n"
                )

        self._present_run_outcome(
            outcome,
            exit_code=exit_code,
            spec=_ANNOTATE_RUN_COPY,
            status_label=status_label,
            on_reports=_load_reports if outcome in {"success", "partial"} else None,
            after_failure=_log_native_failure,
        )
        self._cleanup_annotate_temp_file()

    def on_annotate_process_error(self, process_error):
        self._handle_worker_process_error(
            "annotate",
            process_error,
            self.annotate_process,
            self._drain_annotate_process_buffers,
            cleanup=self._cleanup_annotate_temp_file,
        )

    def _load_annotate_report_into_results_viewer(self, run: ActiveRun | None = None):
        report_paths = []
        if run is not None and run.output_dir is not None:
            report_paths = find_reports_in_output_dir("annotate", run.output_dir)
        if not report_paths:
            self._append_app_log(
                "No annotate report file found to load into Results.\n"
            )
            return

        first_report = str(report_paths[0])
        self.results_tab.results_file.setText(first_report)
        for index, report_path in enumerate(report_paths):
            report = str(report_path)
            folder = os.path.basename(os.path.dirname(report))
            tab_title = f"Annotate · {folder} · {os.path.basename(report)}"
            self.results_tab.results_viewer.add_result_tab(
                report,
                title=tab_title,
                replace_if_placeholder=index == 0,
                make_current=index == 0,
            )
        self.tabs.setCurrentWidget(self.results_tab)
        self._append_app_log(
            f"Loaded {len(report_paths)} annotate report(s) into Results.\n"
        )


def main():
    maybe_reexec_under_project_venv()
    try:
        _bootstrap_llama_runtime_env()
    except Exception:
        pass
    app = QApplication(sys.argv)
    app_icon = _load_app_icon()
    if not app_icon.isNull():
        app.setWindowIcon(app_icon)
    install_app_theme(app)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
