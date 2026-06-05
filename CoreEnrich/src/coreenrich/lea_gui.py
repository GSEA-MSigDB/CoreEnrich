"""CoreEnrich GUI. Prefer ./run_gui.sh. Direct launch re-execs into the project venv (LEA_VENV or ./.venv). Opt out: LEA_NO_VENV_REEXEC=1."""

import glob
import html as html_module
import importlib
import json
import os
import platform
import re
import sys
import tempfile
import time
from pathlib import Path

import coreenrich.lea_paths as lea_paths
import coreenrich.model_catalog as model_catalog
import coreenrich.option_specs as option_specs
from coreenrich.gguf_utils import ensure_model_available
from PySide6.QtCore import (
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
from PySide6.QtGui import QFont, QTextCursor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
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
    QSystemTrayIcon,
    QTabWidget,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from coreenrich.version import __version__ as COREENRICH_VERSION

_QWEB_RESULT_VIEW: type | None = None
_ReportQWebPage = None


def _default_enable_qtwebengine() -> bool:
    # macOS Intel systems are prone to SKL iGPU kernel panics in Chromium-backed views.
    if sys.platform == "darwin" and platform.machine().lower() in ("x86_64", "amd64", "i386"):
        return False
    return True


if _default_enable_qtwebengine():
    try:  # noqa: S112 — optional Chromium-based viewer for HTML5 (collapsible <details>, etc.)
        qtwebengine_core = importlib.import_module("PySide6.QtWebEngineCore")
        qtwebengine_widgets = importlib.import_module(
            "PySide6.QtWebEngineWidgets")
        QWebEnginePage = getattr(qtwebengine_core, "QWebEnginePage")
        QWebEngineView = getattr(qtwebengine_widgets, "QWebEngineView")

        _QWEB_RESULT_VIEW = QWebEngineView

        class _ReportQWebPage(QWebEnginePage):
            """Allow only local navigation inside the results viewer."""

            def __init__(self, view) -> None:
                super().__init__(view)
                # Embedded Chromium on Windows can leave a native <select> list open after a choice; blur closes it.
                self.loadFinished.connect(
                    self._on_load_finished_blur_sticky_select)

            def _on_load_finished_blur_sticky_select(self, ok: bool) -> None:
                if not ok:
                    return
                self.runJavaScript(
                    "document.addEventListener('change',function(e){"
                    "if(e.target&&e.target.tagName==='SELECT'&&e.target.blur)e.target.blur();"
                    "},true);"
                )

            def acceptNavigationRequest(self, url, nav_type, isMainFrame):
                if url.isValid() and url.scheme() not in ("file", "about"):
                    return False
                return super().acceptNavigationRequest(url, nav_type, isMainFrame)

    except Exception:
        pass


class PlainTextTextEdit(QTextEdit):
    """QTextEdit that forces pasted content to plain text (drops formatting)."""

    def insertFromMimeData(self, source):
        try:
            if source and source.hasText():
                self.insertPlainText(source.text())
            else:
                super().insertFromMimeData(source)
        except Exception:
            super().insertFromMimeData(source)



def maybe_reexec_under_project_venv():
    """Re-exec under LEA_VENV or ./.venv if the current interpreter is not that venv (same rules as run_gui.sh)."""
    if lea_paths.is_pyinstaller_bundle():
        return
    if os.environ.get("LEA_NO_VENV_REEXEC", "").strip().lower() in ("1", "true", "yes"):
        return
    root = Path(__file__).resolve().parent
    env_dir = (os.environ.get("LEA_VENV") or "").strip()
    base = Path(env_dir) if env_dir else (root / ".venv")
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
    return env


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


class ModelDownloadThread(QThread):
    """Download one Hugging Face model file off the UI thread with progress reporting."""

    finished_ok = Signal(str, str)
    finished_err = Signal(str, str)
    # overall_done, overall_total, part_done, part_total, phase label
    # Use object for numeric args to avoid C int (4-byte) overflow on large files
    progress = Signal(object, object, object, object, str)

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

    def run(self):
        try:
            # Windowed app builds can have sys.stderr/sys.stdout=None; disable Hugging Face console tqdm.
            os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
            from huggingface_hub import (
                get_hf_file_metadata,
                hf_hub_url,
            )

            try:
                from huggingface_hub.utils import disable_progress_bars

                disable_progress_bars()
            except Exception:
                pass

            authoritative_size: int | None = None
            try:
                meta_url = hf_hub_url(
                    repo_id=self._repo_id, filename=self._filename, repo_type="model"
                )
                meta = get_hf_file_metadata(
                    meta_url, token=self._token, timeout=60.0)
                if meta.size is not None and int(meta.size) > 0:
                    authoritative_size = int(meta.size)
            except Exception:
                pass

            worker = self
            progress_state: dict[str, int] = {
                "base": 0, "last_n": 0, "part": 0}

            class _HfQtProgress:
                """tqdm-compatible bar; Hugging Face http_get total can be wrong for 206 w/o Content-Range."""

                def __init__(self, **kwargs: object) -> None:
                    t = kwargs.get("total")
                    self._http_total: int | None = int(
                        t) if t is not None else None
                    init = kwargs.get("initial", 0)
                    self._initial: int = int(init) if init is not None else 0
                    self._n: int = self._initial
                    self._authoritative = authoritative_size
                    progress_state["base"] += max(0,
                                                  int(progress_state["last_n"]))
                    progress_state["last_n"] = 0
                    progress_state["part"] += 1
                    self._part_no: int = int(progress_state["part"])

                def _emit(self) -> None:
                    progress_state["last_n"] = max(
                        int(progress_state["last_n"]), self._n
                    )
                    part_total = self._effective_total()
                    overall_done = int(progress_state["base"]) + self._n
                    overall_total = 0
                    if self._authoritative and self._authoritative > 0:
                        overall_total = int(self._authoritative)
                    elif part_total > 0:
                        overall_total = int(
                            progress_state["base"]) + part_total
                    worker.progress.emit(
                        overall_done,
                        overall_total,
                        self._n,
                        part_total,
                        f"Part {self._part_no}",
                    )

                def _effective_total(self) -> int:
                    if self._authoritative and self._authoritative > 0:
                        return self._authoritative
                    ht = self._http_total or 0
                    if ht <= 0:
                        return 0
                    # Resume without Content-Range: Content-Length is often only this segment.
                    if self._initial > 0 and ht < self._initial:
                        return max(self._initial + ht, self._n)
                    if self._n > ht:
                        return self._n
                    return ht

                def __enter__(self) -> "_HfQtProgress":
                    self._emit()
                    return self

                def __exit__(self, *_args: object) -> None:
                    self._emit()
                    return None

                def update(self, n: int = 1) -> None:
                    self._n += int(n)
                    self._emit()

                def close(self) -> None:
                    pass

            cache = Path(self._cache_dir).expanduser().resolve()
            cache.mkdir(parents=True, exist_ok=True)
            cache_dir = str(cache.expanduser().absolute())

            local_path = ensure_model_available(
                self._repo_id,
                self._filename,
                token=self._token,
                cache_dir=cache_dir,
                tqdm_class=_HfQtProgress,
            )
            self.finished_ok.emit(self._canonical, str(local_path))
        except Exception as exc:
            self.finished_err.emit(self._canonical, str(exc))


_REPORT_VIEWER_STYLES = """
<style>
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  line-height: 1.55; color: #1a1a1a; background: #eef1f4; margin: 0; padding: 16px 20px 40px; font-size: 14px; }
.wrap { max-width: 960px; margin: 0 auto; }
h1 { font-size: 1.4rem; font-weight: 650; margin: 0 0 8px; color: #0d47a1; }
h2 { font-size: 1.18rem; margin: 22px 0 10px; padding-bottom: 6px; border-bottom: 2px solid #1976d2; color: #1565c0; }
h3 { font-size: 1.03rem; margin: 14px 0 8px; color: #37474f; }
.card { background: #fff; border-radius: 10px; padding: 14px 18px; margin-bottom: 14px;
  box-shadow: 0 1px 3px rgba(0,0,0,.08); border: 1px solid #e0e0e0; }
.cluster h2 { border-color: #7b1fa2; color: #6a1b9a; }
.meta { color: #546e7a; font-size: 0.92rem; margin: 6px 0; }
.md p { margin: 0.65em 0; }
.md ul, .md ol { margin: 0.5em 0 0.5em 1.2em; }
.md h1, .md h2, .md h3 { border: none; margin-top: 1em; }
.md pre { background: #263238; color: #eceff1; padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 0.84rem; }
.md code { background: #eceff1; padding: 2px 6px; border-radius: 4px; font-size: 0.9em; }
.md pre code { background: transparent; padding: 0; color: inherit; }
.md table { border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 0.92rem; }
.md th, .md td { border: 1px solid #cfd8dc; padding: 8px 10px; text-align: left; vertical-align: top; }
.md th { background: #eceff1; }
details { margin: 10px 0; border: 1px solid #e0e0e0; border-radius: 8px; background: #fafafa; }
details.sub { margin-left: 6px; background: #fff; }
details.genes-block { background: #fff; }
summary { padding: 10px 12px; cursor: pointer; font-weight: 600; background: linear-gradient(180deg,#f5f5f5,#eee);
  border-radius: 7px 7px 0 0; list-style: none; }
details[open] > summary { border-bottom: 1px solid #e0e0e0; border-radius: 7px 7px 0 0; }
.details-body { padding: 12px 14px 14px; }
.chips { margin: 8px 0; }
.chip { display: inline-block; background: #e3f2fd; color: #0d47a1; padding: 4px 11px; border-radius: 999px;
  font-size: 0.82rem; margin: 2px 6px 2px 0; border: 1px solid #bbdefb; }
dl.genes dt { font-weight: 600; color: #37474f; margin-top: 10px; }
dl.genes dd { margin: 4px 0 8px 1rem; color: #455a64; font-size: 0.88rem; line-height: 1.45; }
.proposed { font-size: 1.06rem; font-weight: 600; color: #2e7d32; margin: 10px 0; padding: 8px 12px;
  background: #e8f5e9; border-radius: 8px; border: 1px solid #c8e6c9; }
figure { margin: 14px 0; text-align: center; }
figure img { max-width: 100%; height: auto; border-radius: 8px; border: 1px solid #cfd8dc; box-shadow: 0 1px 4px rgba(0,0,0,.1); }
</style>
"""


def _md_to_html(text: str | None) -> str:
    if not text or not str(text).strip():
        return ""
    raw = str(text)
    try:
        import markdown2

        return markdown2.markdown(
            raw,
            extras=["fenced-code-blocks", "tables", "break-on-newline"],
        )
    except Exception:
        paras = raw.split("\n\n")
        return "\n".join(
            f"<p>{html_module.escape(p).replace(chr(10), '<br/>')}</p>"
            for p in paras
            if p.strip()
        )


def _truncate_plain(s: str, n: int) -> str:
    s = s or ""
    if len(s) <= n:
        return html_module.escape(s)
    return html_module.escape(s[:n]) + "…"


def _render_core_genes_html(core_genes: dict, max_show: int = 45) -> str:
    if not isinstance(core_genes, dict) or not core_genes:
        return ""
    items = list(core_genes.items())
    total = len(items)
    shown = items[:max_show]
    lines = [
        f'<details class="genes-block"><summary>Core genes ({total})</summary><div class="details-body"><dl class="genes">'
    ]
    for g, desc in shown:
        lines.append(
            f"<dt>{html_module.escape(str(g))}</dt><dd>{_truncate_plain(str(desc), 720)}</dd>"
        )
    lines.append("</dl>")
    if total > max_show:
        lines.append(
            f'<p class="meta">Showing {max_show} of {total} genes — full descriptions remain in the JSON file.</p>'
        )
    lines.append("</div></details>")
    return "\n".join(lines)


def _string_field_sections(block: dict, *, skip: set[str] | None = None) -> str:
    skip = skip or set()
    out: list[str] = []
    order = [
        ("proposed_name", "Proposed name"),
        ("summary", "Summary"),
        ("response", "Response"),
        ("reasoning", "Reasoning"),
        ("summary_reasoning", "Summary reasoning"),
        ("prompt", "Prompt"),
    ]
    collapse_if_long = {"summary_reasoning", "reasoning", "prompt"}
    for key, label in order:
        if key in skip:
            continue
        val = block.get(key)
        if not isinstance(val, str) or not val.strip():
            continue
        if key == "proposed_name":
            out.append(
                f'<p class="proposed">{html_module.escape(val.strip())}</p>')
            continue
        body = _md_to_html(val)
        if key in collapse_if_long and len(val) > 900:
            out.append(
                f"<details><summary>{html_module.escape(label)}</summary>"
                f'<div class="md details-body">{body}</div></details>'
            )
        else:
            out.append(
                f'<h3>{html_module.escape(label)}</h3><div class="md">{body}</div>'
            )
    return "\n".join(out)


def _network_image_html(path_val: str | None) -> str:
    if not path_val or not str(path_val).strip():
        return ""
    p = str(Path(str(path_val).strip()).expanduser().absolute())
    if not os.path.isfile(p):
        return f'<p class="meta">Network image path not found: {html_module.escape(path_val)}</p>'
    uri = Path(p).as_uri()
    return (
        f'<figure><img src="{html_module.escape(uri)}" alt="Network figure" /></figure>'
    )


def _self_assessment_html(block: dict) -> str:
    sa = block.get("self_assessment")
    if not isinstance(sa, dict):
        return ""
    r = sa.get("response")
    if not isinstance(r, str) or not r.strip():
        return ""
    return (
        "<details><summary>Self assessment</summary>"
        f'<div class="md details-body">{_md_to_html(r)}</div></details>'
    )


def _subclusters_html(subs: dict) -> str:
    if not isinstance(subs, dict) or not subs:
        return ""
    parts = ["<h3>Subclusters</h3>"]
    for sk in sorted(subs.keys(), key=lambda x: str(x)):
        sub = subs[sk]
        if not isinstance(sub, dict):
            continue
        parts.append(
            f'<details class="sub"><summary>{html_module.escape(str(sk))}</summary><div class="details-body">'
        )
        parts.append(_string_field_sections(sub))
        parts.append("</div></details>")
    return "\n".join(parts)


def _analysis_cluster_html(cluster_key: str, block: object) -> str:
    if not isinstance(block, dict):
        return (
            f'<details class="card cluster"><summary>{html_module.escape(str(cluster_key))}</summary>'
            f'<div class="details-body"><p>{html_module.escape(str(block))}</p></div></details>'
        )
    parts = [
        f'<details class="card cluster" open><summary>{html_module.escape(str(cluster_key))}</summary><div class="details-body">'
    ]
    skip_fields = {
        "core_genes",
        "subclusters",
        "gene_sets",
        "gene_count",
        "network_image_path",
        "self_assessment",
    }
    gs = block.get("gene_sets")
    if isinstance(gs, list) and gs:
        chips = "".join(
            f'<span class="chip">{html_module.escape(str(x))}</span>' for x in gs
        )
        parts.append(f'<div class="chips">{chips}</div>')
    if isinstance(block.get("gene_count"), int):
        parts.append(f'<p class="meta">Gene count: {block["gene_count"]}</p>')
    parts.append(_render_core_genes_html(block.get("core_genes") or {}))
    parts.append(_network_image_html(block.get("network_image_path")))
    parts.append(_string_field_sections(block, skip=skip_fields))
    parts.append(_self_assessment_html(block))
    parts.append(_subclusters_html(block.get("subclusters") or {}))
    parts.append("</div></details>")
    return "\n".join(parts)


def _json_results_to_html_document(data: dict, source_path: str) -> str:
    body_parts = ['<div class="wrap">']
    body_parts.append(f"<h1>{html_module.escape(Path(source_path).name)}</h1>")
    body_parts.append(
        '<p class="meta">Structured view of analysis JSON (themes, clusters, summaries). '
        "For the exact file contents, open the file in an editor.</p>"
    )
    themes = data.get("themes")
    if isinstance(themes, str) and themes.strip():
        body_parts.append(
            '<details class="card" open><summary><strong>Integrated themes</strong></summary>'
            '<div class="md details-body">' +
            _md_to_html(themes) + "</div></details>"
        )
    tr = data.get("themes_reasoning")
    if isinstance(tr, str) and tr.strip():
        body_parts.append(
            '<details class="card"><summary><strong>Themes reasoning</strong></summary>'
            '<div class="md details-body">' +
            _md_to_html(tr) + "</div></details>"
        )
    for ph in ("pos_phen", "neg_phen"):
        v = data.get(ph)
        if v:
            body_parts.append(
                f'<p class="meta"><strong>{html_module.escape(ph)}:</strong> {html_module.escape(str(v))}</p>'
            )
    analysis = data.get("analysis")
    if isinstance(analysis, dict) and analysis:
        n = len(analysis)
        body_parts.append(
            f"<details open><summary><strong>Clusters / gene sets ({n})</strong></summary>"
            '<div class="details-body" style="padding-top:4px">'
        )
        for ck in sorted(analysis.keys(), key=lambda x: str(x)):
            body_parts.append(_analysis_cluster_html(ck, analysis[ck]))
        body_parts.append("</div></details>")
    elif isinstance(analysis, dict):
        body_parts.append(
            '<p class="meta">No entries under <code>analysis</code>.</p>')
    body_parts.append("</div>")
    body = "\n".join(body_parts)
    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8">'
        + _REPORT_VIEWER_STYLES
        + "</head><body>"
        + body
        + "</body></html>"
    )


def _result_view_empty_html(message: str) -> str:
    t = html_module.escape(message)
    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8">'
        "<style>body{font:14px -apple-system,Segoe UI,Roboto,sans-serif;}"
        "body{line-height:1.55;background:#eef1f4;margin:0;padding:20px 24px 40px;color:#607d8b;}"
        f"</style></head><body><p>{t}</p></body></html>"
    )


_RESULT_VIEW_EMPTY_PROP = "lea_rv_empty"
_RESULT_VIEW_ABOUT_BLANK = QUrl("about:blank")


def _result_plain_text_document(text: str) -> str:
    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8">'
        + _REPORT_VIEWER_STYLES
        + '</head><body><div class="wrap"><pre class="md">'
        + html_module.escape(text)
        + "</pre></div></body></html>"
    )


def _set_result_widget_empty_state(widget, is_empty: bool) -> None:
    widget.setProperty(_RESULT_VIEW_EMPTY_PROP, bool(is_empty))


def _set_result_widget_html(
    widget, html_doc: str, base_url: QUrl | None = None
) -> None:
    if _QWEB_RESULT_VIEW and isinstance(widget, _QWEB_RESULT_VIEW):
        widget.setHtml(html_doc, base_url or _RESULT_VIEW_ABOUT_BLANK)
    elif isinstance(widget, QTextBrowser):
        if base_url is not None:
            widget.document().setBaseUrl(base_url)
        widget.setHtml(html_doc)


def _set_result_widget_text(widget, text: str) -> None:
    if _QWEB_RESULT_VIEW and isinstance(widget, _QWEB_RESULT_VIEW):
        _set_result_widget_html(widget, _result_plain_text_document(text))
    elif isinstance(widget, QTextBrowser):
        widget.setPlainText(text)


def _load_path_into_result_view(result_widget, file_path: str) -> bool:
    """
    Load a result file into the Results tab (QWebEngineView when available, else QTextBrowser).
    Returns True on success.
    QWebEngineView is required for HTML5 (e.g. <details>/<summary>); QTextBrowser is a limited subset.
    """
    path = str(Path(file_path).expanduser().absolute())
    is_web = bool(_QWEB_RESULT_VIEW and isinstance(
        result_widget, _QWEB_RESULT_VIEW))
    is_text = isinstance(result_widget, QTextBrowser)
    if not (is_web or is_text):
        return False
    try:
        if path.lower().endswith((".html", ".htm")):
            if is_web:
                result_widget.load(QUrl.fromLocalFile(path))
            else:
                with open(path, "r", encoding="utf-8") as f:
                    doc = f.read()
                _set_result_widget_html(
                    result_widget,
                    doc,
                    QUrl.fromLocalFile(
                        str(Path(path).resolve().parent) + os.sep),
                )
            _set_result_widget_empty_state(result_widget, False)
            return True
        if path.lower().endswith(".json"):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and (
                "analysis" in data or "themes" in data or "themes_reasoning" in data
            ):
                doc = _json_results_to_html_document(data, path)
                base = QUrl.fromLocalFile(
                    str(Path(path).resolve().parent) + os.sep)
            else:
                doc = _result_plain_text_document(json.dumps(data, indent=2))
                base = None
            _set_result_widget_html(result_widget, doc, base)
            _set_result_widget_empty_state(result_widget, False)
            return True
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()
        _set_result_widget_text(result_widget, raw)
        _set_result_widget_empty_state(result_widget, False)
        return True
    except Exception as e:
        msg = f"Failed to load file: {e}"
        _set_result_widget_text(result_widget, msg)
        _set_result_widget_empty_state(result_widget, False)
        return False


class ResultsViewer(QWidget):
    """Holds a tab for each open result; new analyses open a new tab."""

    _EMPTY_TAB_PLACEHOLDER_TEXT = (
        "No result in this tab yet. Run an analysis, use Load, or use Browse; "
        "each completed run opens a new tab automatically."
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._tab_widget = QTabWidget(self)
        self._tab_widget.setTabsClosable(True)
        self._tab_widget.setMovable(True)
        self._tab_widget.setDocumentMode(True)
        self._tab_widget.tabCloseRequested.connect(
            self._on_tab_close_requested)
        self._next_tab_id = 1
        self._placeholder_tab_index: int | None = None
        self._layout.addWidget(self._tab_widget)
        self._add_placeholder_tab(mak_current=True)

    @staticmethod
    def _result_view_shows_empty_placeholder(w) -> bool:
        p = w.property(_RESULT_VIEW_EMPTY_PROP)
        if p is not None:
            return bool(p)
        return isinstance(w, QTextBrowser) and not w.toPlainText().strip()

    def _reset_result_tab_to_placeholder(self, w) -> None:
        if _QWEB_RESULT_VIEW and isinstance(w, _QWEB_RESULT_VIEW):
            _set_result_widget_html(
                w, _result_view_empty_html(self._EMPTY_TAB_PLACEHOLDER_TEXT)
            )
        elif isinstance(w, QTextBrowser):
            w.clear()
            w.setPlaceholderText(self._EMPTY_TAB_PLACEHOLDER_TEXT)
        _set_result_widget_empty_state(w, True)

    def _make_result_browser(self):
        if _QWEB_RESULT_VIEW and _ReportQWebPage:
            wv = _QWEB_RESULT_VIEW(self)
            wv.setPage(_ReportQWebPage(wv))
            _set_result_widget_html(
                wv, _result_view_empty_html("No file loaded in this tab.")
            )
            _set_result_widget_empty_state(wv, True)
            return wv
        br = QTextBrowser(self)
        br.setReadOnly(True)
        br.setOpenExternalLinks(True)
        br.setPlaceholderText("No file loaded in this tab.")
        _set_result_widget_empty_state(br, True)
        return br

    def _default_tab_label(self) -> str:
        n = self._next_tab_id
        self._next_tab_id += 1
        return f"Result {n}"

    def _resync_sole_empty_tab_title(self) -> str:
        self._next_tab_id = 2
        return "Result 1"

    def _on_tab_close_requested(self, index: int):
        # One tab: clear in place (avoids remove+add + duplicate tabCloseRequested on some systems).
        # Do not use _default_tab_label() here — that would make Result 2, 3, … on each manual close
        # of the blank default tab.
        if self._tab_widget.count() == 1:
            w = self._tab_widget.widget(0)
            if (_QWEB_RESULT_VIEW and isinstance(w, _QWEB_RESULT_VIEW)) or isinstance(w, QTextBrowser):
                self._reset_result_tab_to_placeholder(w)
                self._tab_widget.setTabText(
                    0, self._resync_sole_empty_tab_title())
                self._placeholder_tab_index = 0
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
            return idx

        path = str(Path(file_path).expanduser().absolute())
        tab_base = title or os.path.basename(path) or "Result"
        if replace_if_placeholder and self._placeholder_tab_index is not None:
            idx = self._placeholder_tab_index
            w = self._tab_widget.widget(idx)
            if self._result_view_shows_empty_placeholder(w):
                _load_path_into_result_view(w, path)
                self._tab_widget.setTabText(
                    idx, self._uniquify_tab_title(self._tab_widget, tab_base)
                )
                self._placeholder_tab_index = None
                if make_current:
                    self._tab_widget.setCurrentIndex(idx)
                return idx

        browser = self._make_result_browser()
        _load_path_into_result_view(browser, path)
        tab_title = self._uniquify_tab_title(self._tab_widget, tab_base)
        idx = self._tab_widget.addTab(browser, tab_title)
        if make_current:
            self._tab_widget.setCurrentIndex(idx)
        return idx


class CoreEnrichTab(QWidget):
    def __init__(self, controller, parent=None):
        super().__init__(parent)
        param_layout = QVBoxLayout(self)
        param_layout.setContentsMargins(8, 8, 8, 8)
        param_layout.setSpacing(12)

        files_group, self._core_files_form = MainWindow._make_group_form(
            "Input Files")
        self.zip_path = QLineEdit(self)
        self._zip_picker_row = MainWindow._make_picker_row(
            self.zip_path,
            "Browse .zip / folder / .gmt",
            controller.browse_zip,
            placeholder=option_specs.CORE_ZIP_PICKER_PLACEHOLDER,
        )
        MainWindow._add_labeled_row(
            self._core_files_form,
            option_specs.ZIP_INPUT_LABEL,
            self._zip_picker_row,
            option_specs.ZIP_INPUT_HELP,
        )

        self.gct_path = QLineEdit(self)
        self._gct_picker_row = MainWindow._make_picker_row(
            self.gct_path,
            "Browse .gct",
            controller.browse_gct,
            placeholder=option_specs.CORE_GCT_PICKER_PLACEHOLDER,
        )
        MainWindow._add_labeled_row(
            self._core_files_form,
            option_specs.GCT_INPUT_LABEL,
            self._gct_picker_row,
            option_specs.GCT_INPUT_HELP,
        )
        param_layout.addWidget(files_group)

        analysis_group, self._core_analysis_form = MainWindow._make_group_form(
            "Analysis Settings"
        )
        self.method = QComboBox(self)
        MainWindow._configure_choice_widget(
            self.method, option_specs.METHOD_SPEC)
        self.method.currentTextChanged.connect(
            controller._update_coreenrich_method_state)
        MainWindow._add_labeled_row(
            self._core_analysis_form,
            option_specs.METHOD_SPEC.label,
            self.method,
            option_specs.METHOD_SPEC.help,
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
            "Model And Runtime"
        )
        self.model = QComboBox(self)
        MainWindow._set_widget_help(
            self.model,
            option_specs.MODEL_HELP,
            accessible_name=option_specs.MODEL_LABEL,
        )
        MainWindow._add_labeled_row(
            self._core_runtime_form,
            option_specs.MODEL_LABEL,
            self.model,
            option_specs.MODEL_HELP,
        )

        self.key = QLineEdit(self)
        self.key.setEchoMode(QLineEdit.Password)
        MainWindow._add_labeled_row(
            self._core_runtime_form,
            option_specs.OPENAI_KEY_LABEL,
            self.key,
            option_specs.OPENAI_KEY_HELP,
        )

        self.hf_token = QLineEdit(self)
        self.hf_token.setEchoMode(QLineEdit.Password)
        MainWindow._add_labeled_row(
            self._core_runtime_form,
            option_specs.HF_TOKEN_LABEL,
            self.hf_token,
            option_specs.HF_TOKEN_HELP,
        )

        self.remember_tokens = QCheckBox("Remember API Keys/Tokens", self)
        self.remember_tokens.setChecked(False)
        self.remember_tokens.toggled.connect(
            controller.on_remember_tokens_toggled)
        MainWindow._add_widget_row(
            self._core_runtime_form,
            self.remember_tokens,
            "Persist the current API key and token fields for future sessions.",
        )

        self.clear_saved_tokens_btn = QPushButton(
            "Clear Saved Keys/Tokens", self)
        self.clear_saved_tokens_btn.clicked.connect(
            controller.clear_saved_tokens)
        MainWindow._add_widget_row(
            self._core_runtime_form,
            self.clear_saved_tokens_btn,
            "Delete any saved API key and token values from the local cache.",
        )

        self.self_assess = QCheckBox("Run self-assessment", self)
        self.self_assess.setChecked(option_specs.SELF_ASSESS_SPEC.gui_default)
        self.self_assess.toggled.connect(controller.on_self_assess_toggled)
        MainWindow._add_widget_row(
            self._core_runtime_form,
            self.self_assess,
            option_specs.SELF_ASSESS_SPEC.help,
        )

        self.save_model_to_cache = QCheckBox("Save Model to Cache", self)
        self.save_model_to_cache.setChecked(
            option_specs.SAVE_MODEL_TO_CACHE_SPEC.gui_default)
        self.save_model_to_cache.toggled.connect(
            controller.on_save_model_to_cache_toggled
        )
        MainWindow._add_widget_row(
            self._core_runtime_form,
            self.save_model_to_cache,
            option_specs.SAVE_MODEL_TO_CACHE_SPEC.help,
        )

        self.seed = QSpinBox(self)
        MainWindow._configure_numeric_widget(self.seed, option_specs.SEED_SPEC)
        MainWindow._add_labeled_row(
            self._core_runtime_form,
            option_specs.SEED_SPEC.label,
            self.seed,
            option_specs.SEED_SPEC.help,
        )

        self.temp = QDoubleSpinBox(self)
        MainWindow._configure_numeric_widget(self.temp, option_specs.TEMP_SPEC)
        MainWindow._add_labeled_row(
            self._core_runtime_form,
            option_specs.TEMP_SPEC.label,
            self.temp,
            option_specs.TEMP_SPEC.help,
        )

        self.pos_phen = QLineEdit(self)
        MainWindow._add_labeled_row(
            self._core_runtime_form,
            option_specs.POS_PHEN_LABEL,
            self.pos_phen,
            option_specs.POS_PHEN_HELP,
        )

        self.neg_phen = QLineEdit(self)
        MainWindow._add_labeled_row(
            self._core_runtime_form,
            option_specs.NEG_PHEN_LABEL,
            self.neg_phen,
            option_specs.NEG_PHEN_HELP,
        )
        param_layout.addWidget(runtime_group)

        action_row = QHBoxLayout()
        action_row.addStretch(1)
        self.run_btn = QPushButton("Run LEA", self)
        self.run_btn.clicked.connect(controller.run_analysis)
        action_row.addWidget(self.run_btn)
        param_layout.addLayout(action_row)
        param_layout.addStretch(1)

    def current_method(self) -> str:
        return self.method.currentText()

    def build_cli_args(self) -> list[str]:
        cli_args: list[str] = []
        if self.zip_path.text():
            cli_args += ["--zip", self.zip_path.text()]
        if self.gct_path.text():
            cli_args += ["--gct", self.gct_path.text()]
        cli_args += ["--nes", str(self.nes.value())]
        cli_args += ["--pval", str(self.pval.value())]
        cli_args += ["--fdr", str(self.fdr.value())]
        cli_args += ["--cluster_max", str(self.cluster_max.value())]
        cli_args += ["--method", self.method.currentText()]
        cli_args += ["--model", self.model.currentText()]
        if self.key.text():
            cli_args += ["--key", self.key.text()]
        if self.hf_token.text():
            cli_args += ["--hf_token", self.hf_token.text()]
        cli_args += ["--geneinfo", self.geneinfo.currentText()]
        cli_args += ["--cluster_method", self.cluster_method.currentText()]
        cli_args += ["--lea_core", self.lea_core.currentText()]
        cli_args += ["--self_assess", str(self.self_assess.isChecked())]
        cli_args += ["--save_model_to_cache",
                     str(self.save_model_to_cache.isChecked())]
        cli_args += ["--seed", str(self.seed.value())]
        if self.temp.value() != option_specs.TEMP_ARGUMENT_OMIT_SENTINEL:
            cli_args += ["--temp", str(self.temp.value())]
        if self.pos_phen.text():
            cli_args += ["--pos_phen", self.pos_phen.text()]
        if self.neg_phen.text():
            cli_args += ["--neg_phen", self.neg_phen.text()]
        return cli_args


class ResultsTab(QWidget):
    def __init__(self, controller, parent=None):
        super().__init__(parent)
        results_layout = QVBoxLayout(self)
        results_layout.setContentsMargins(8, 8, 8, 8)
        results_layout.setSpacing(12)

        controls_group, controls_form = MainWindow._make_group_form(
            "Saved Reports")
        self.results_file = QLineEdit(self)
        self._results_picker_row = MainWindow._make_picker_row(
            self.results_file,
            "Browse Results File",
            controller.browse_results,
            placeholder=option_specs.RESULTS_FILE_PLACEHOLDER,
        )
        MainWindow._add_labeled_row(
            controls_form,
            option_specs.RESULTS_FILE_LABEL,
            self._results_picker_row,
            option_specs.RESULTS_FILE_HELP,
        )

        self.load_results_btn = QPushButton("Load Results", self)
        self.load_results_btn.setToolTip(
            "Load the selected results file into the Results Viewer."
        )
        self.load_results_btn.clicked.connect(controller.load_results)
        MainWindow._add_widget_row(
            controls_form,
            self.load_results_btn,
            self.load_results_btn.toolTip(),
        )
        results_layout.addWidget(controls_group)

        self.results_viewer = ResultsViewer(self)
        self.results_viewer.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding
        )
        results_layout.addWidget(self.results_viewer, 1)


class AnnotateTab(QWidget):
    def __init__(self, controller, parent=None):
        super().__init__(parent)
        annotate_layout = QVBoxLayout(self)
        annotate_layout.setContentsMargins(8, 8, 8, 8)
        annotate_layout.setSpacing(12)

        source_group, source_form = MainWindow._make_group_form("Input Set")
        self.annotate_gmt_path = QLineEdit(self)
        self._annotate_gmt_picker_row = MainWindow._make_picker_row(
            self.annotate_gmt_path,
            "Browse .gmt",
            controller.browse_annotate_gmt,
            placeholder=option_specs.ANNOTATE_GMT_PLACEHOLDER,
        )
        MainWindow._add_labeled_row(
            source_form,
            option_specs.ANNOTATE_GMT_LABEL,
            self._annotate_gmt_picker_row,
            option_specs.ANNOTATE_GMT_HELP,
        )

        self.annotate_genes = PlainTextTextEdit(self)
        try:
            self.annotate_genes.setAcceptRichText(False)
        except Exception:
            pass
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
            "Model And Runtime"
        )
        self.annotate_model = QComboBox(self)
        MainWindow._set_widget_help(
            self.annotate_model,
            option_specs.MODEL_HELP,
            accessible_name=option_specs.MODEL_LABEL,
        )
        MainWindow._add_labeled_row(
            annotate_runtime_form,
            option_specs.MODEL_LABEL,
            self.annotate_model,
            option_specs.MODEL_HELP,
        )

        self.annotate_key = QLineEdit(self)
        self.annotate_key.setEchoMode(QLineEdit.Password)
        MainWindow._add_labeled_row(
            annotate_runtime_form,
            option_specs.OPENAI_KEY_LABEL,
            self.annotate_key,
            option_specs.OPENAI_KEY_HELP,
        )

        self.annotate_hf_token = QLineEdit(self)
        self.annotate_hf_token.setEchoMode(QLineEdit.Password)
        MainWindow._add_labeled_row(
            annotate_runtime_form,
            option_specs.HF_TOKEN_LABEL,
            self.annotate_hf_token,
            option_specs.HF_TOKEN_HELP,
        )

        self.annotate_remember_tokens = QCheckBox(
            "Remember API Keys/Tokens", self
        )
        self.annotate_remember_tokens.setChecked(False)
        self.annotate_remember_tokens.toggled.connect(
            controller.on_annotate_remember_tokens_toggled
        )
        MainWindow._add_widget_row(
            annotate_runtime_form,
            self.annotate_remember_tokens,
            "Persist the current API key and token fields for future sessions.",
        )

        self.annotate_clear_saved_tokens_btn = QPushButton(
            "Clear Saved Keys/Tokens", self
        )
        self.annotate_clear_saved_tokens_btn.clicked.connect(
            controller.clear_saved_tokens
        )
        MainWindow._add_widget_row(
            annotate_runtime_form,
            self.annotate_clear_saved_tokens_btn,
            "Delete any saved API key and token values from the local cache.",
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

        self.annotate_seed = QSpinBox(self)
        MainWindow._configure_numeric_widget(
            self.annotate_seed, option_specs.SEED_SPEC)
        MainWindow._add_labeled_row(
            annotate_runtime_form,
            option_specs.SEED_SPEC.label,
            self.annotate_seed,
            option_specs.SEED_SPEC.help,
        )

        self.annotate_temp = QDoubleSpinBox(self)
        MainWindow._configure_numeric_widget(
            self.annotate_temp, option_specs.TEMP_SPEC)
        MainWindow._add_labeled_row(
            annotate_runtime_form,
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
            annotate_runtime_form,
            self.annotate_self_assess,
            option_specs.SELF_ASSESS_SPEC.help,
        )

        self.annotate_save_model_to_cache = QCheckBox(
            "Save Model to Cache", self)
        self.annotate_save_model_to_cache.setChecked(
            option_specs.SAVE_MODEL_TO_CACHE_SPEC.gui_default
        )
        self.annotate_save_model_to_cache.toggled.connect(
            controller.on_annotate_save_model_to_cache_toggled
        )
        MainWindow._add_widget_row(
            annotate_runtime_form,
            self.annotate_save_model_to_cache,
            option_specs.SAVE_MODEL_TO_CACHE_SPEC.help,
        )
        annotate_layout.addWidget(annotate_runtime_group)

        annotate_btn_row = QHBoxLayout()
        annotate_btn_row.addStretch(1)
        self.run_annotate_btn = QPushButton("Annotate Set", self)
        self.run_annotate_btn.clicked.connect(controller.run_annotate_live)
        self.stop_annotate_btn = QPushButton("Stop", self)
        self.stop_annotate_btn.clicked.connect(controller.stop_annotate_live)
        self.stop_annotate_btn.setEnabled(False)
        annotate_btn_row.addWidget(self.run_annotate_btn)
        annotate_btn_row.addWidget(self.stop_annotate_btn)
        annotate_layout.addLayout(annotate_btn_row)
        annotate_layout.addStretch(1)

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
        cli_args += ["--self_assess",
                     str(self.annotate_self_assess.isChecked())]
        cli_args += [
            "--save_model_to_cache",
            str(self.annotate_save_model_to_cache.isChecked()),
        ]
        cli_args += ["--seed", str(self.annotate_seed.value())]
        if self.annotate_temp.value() != option_specs.TEMP_ARGUMENT_OMIT_SENTINEL:
            cli_args += ["--temp", str(self.annotate_temp.value())]
        if self.annotate_key.text():
            cli_args += ["--key", self.annotate_key.text()]
        if self.annotate_hf_token.text():
            cli_args += ["--hf_token", self.annotate_hf_token.text()]
        return cli_args


class MainWindow(QMainWindow):

    @staticmethod
    def _make_scrollable_tab(content: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        return scroll

    def _restore_window_geometry(self) -> bool:
        settings = QSettings("MSigDB", "CoreEnrich")
        geometry = settings.value("mainWindow/geometry")
        state = settings.value("mainWindow/state")
        restored = False
        if geometry is not None:
            restored = bool(self.restoreGeometry(geometry))
        if state is not None:
            self.restoreState(state)
        return restored

    def _apply_initial_window_size(self) -> None:
        screen = self.screen() or QApplication.primaryScreen()
        if not screen:
            self.resize(600, 900)
            return

        geo = screen.availableGeometry()
        max_size = QSize(max(420, int(geo.width() * 0.55)),
                         max(560, int(geo.height() * 0.92)))
        preferred_size = QSize(min(520, max_size.width()),
                               min(780, max_size.height()))
        target_size = self.sizeHint().expandedTo(preferred_size).boundedTo(max_size)
        self.resize(target_size)

    @staticmethod
    def _make_group_form(title: str) -> tuple[QGroupBox, QFormLayout]:
        group = QGroupBox(title)
        form = QFormLayout(group)
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft |
                               Qt.AlignmentFlag.AlignTop)
        form.setFormAlignment(Qt.AlignmentFlag.AlignTop)
        return group, form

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
    ) -> QWidget:
        if placeholder:
            line_edit.setPlaceholderText(placeholder)
        button = QPushButton(button_text)
        button.clicked.connect(callback)
        row = QWidget()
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
        self.central = QWidget(self)
        self.setCentralWidget(self.central)
        self.setDockNestingEnabled(True)
        main_layout = QVBoxLayout(self.central)

        self._act_backend_log = None
        self._act_analysis_output = None
        self._models_menu = None
        self._act_manage_model_cache = None
        self._act_about = None

        self.tabs = QTabWidget(self)
        self.tabs.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        main_layout.addWidget(self.tabs)

        self.analysis_process = None
        self.annotate_process = None
        self.annotate_temp_gmt_path = None
        self.annotate_raw_output = ""

        self._model_cache_index: dict[str, list[Path]] | None = None
        self._ui_append_pending: dict[QTextEdit |
                                      QPlainTextEdit, list[str]] = {}
        self._ui_append_timer = QTimer(self)
        self._ui_append_timer.setSingleShot(True)
        self._ui_append_timer.timeout.connect(self._flush_ui_append_buffers)
        self._ui_append_chunk_chars = 32768
        self._annotate_raw_output_cap = 500000
        self.token_cache_path = lea_paths.get_token_cache_path()
        self._tray_icon = None

    def _setup_menus(self) -> None:
        self._view_menu = self.menuBar().addMenu("&View")
        self._models_menu = self.menuBar().addMenu("&Model Manager")
        self._act_manage_model_cache = self._models_menu.addAction(
            "Manage Cached Models…"
        )
        self._act_manage_model_cache.triggered.connect(
            self.open_model_cache_manager)

    def _setup_coreenrich_tab(self) -> None:
        self.coreenrich_tab = CoreEnrichTab(self, self)
        self.tabs.addTab(self._make_scrollable_tab(
            self.coreenrich_tab), "CoreEnrich")

    def _setup_results_tab(self) -> None:
        self.results_tab = ResultsTab(self, self)
        self.tabs.addTab(self.results_tab, "Results Viewer")

    def _setup_annotate_tab(self) -> None:
        self.annotate_tab = AnnotateTab(self, self)
        self.tabs.addTab(self._make_scrollable_tab(
            self.annotate_tab), "Annotate")

    def _setup_output_docks(self) -> None:
        # --- Live run output (CoreEnrich + Annotate stdout): dock above Backend log (vertical stack at bottom)
        # QPlainTextEdit matches Backend log so the dock resizes and scrolls like a log view.
        self.analysis_output = QPlainTextEdit()
        self.analysis_output.setReadOnly(True)
        self.analysis_output.setPlaceholderText(
            "Model text from CoreEnrich / Annotate runs (stdout); diagnostics → Backend log…"
        )
        self.analysis_output.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding)
        _af = QFont()
        _af.setStyleHint(QFont.StyleHint.Monospace)
        self.analysis_output.setFont(_af)
        analysis_toolbar = QHBoxLayout()
        _btn_clear_analysis = QPushButton("Clear")
        _btn_clear_analysis.clicked.connect(self.analysis_output.clear)
        self._btn_pop_analysis = QPushButton("Pop out…")
        self._btn_pop_analysis.setToolTip("Float and focus this panel.")
        self._btn_pop_analysis.clicked.connect(
            self._toggle_analysis_output_dock)
        analysis_toolbar.addWidget(_btn_clear_analysis)
        analysis_toolbar.addWidget(self._btn_pop_analysis)
        analysis_toolbar.addStretch(1)
        analysis_wrap = QWidget()
        _analysis_lay = QVBoxLayout(analysis_wrap)
        _analysis_lay.setContentsMargins(4, 4, 4, 4)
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
        self._dock_analysis_output.setMinimumHeight(100)
        self._dock_analysis_output.visibilityChanged.connect(
            self._on_analysis_output_visibility_changed
        )
        self._dock_analysis_output.topLevelChanged.connect(
            self._on_analysis_output_floating_changed
        )

        # --- Backend log: dock at bottom (float / close via title bar; View menu to re-open)
        self.app_log = QPlainTextEdit()
        self.app_log.setReadOnly(True)
        self.app_log.setPlaceholderText("Backend checks and diagnostics…")
        self.app_log.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding)
        _lf = QFont()
        _lf.setStyleHint(QFont.StyleHint.Monospace)
        self.app_log.setFont(_lf)
        log_toolbar = QHBoxLayout()
        _btn_clear_log = QPushButton("Clear log")
        _btn_clear_log.clicked.connect(self.app_log.clear)
        self._btn_pop_log = QPushButton("Pop out…")
        self._btn_pop_log.setToolTip("Float and focus the backend log window.")
        self._btn_pop_log.clicked.connect(self._toggle_backend_log_dock)
        log_toolbar.addWidget(_btn_clear_log)
        log_toolbar.addWidget(self._btn_pop_log)
        log_toolbar.addStretch(1)
        log_wrap = QWidget()
        _log_lay = QVBoxLayout(log_wrap)
        _log_lay.setContentsMargins(4, 4, 4, 4)
        _log_lay.addLayout(log_toolbar)
        _log_lay.addWidget(self.app_log, 1)

        self._dock_backend_log = QDockWidget("Backend log", self)
        self._dock_backend_log.setObjectName("backend_log")
        self._dock_backend_log.setWidget(log_wrap)
        self._dock_backend_log.setFeatures(
            QDockWidget.DockWidgetMovable
            | QDockWidget.DockWidgetFloatable
            | QDockWidget.DockWidgetClosable
        )
        self._dock_backend_log.setAllowedAreas(
            Qt.DockWidgetArea.AllDockWidgetAreas)
        self.splitDockWidget(
            self._dock_analysis_output,
            self._dock_backend_log,
            Qt.Orientation.Vertical,
        )
        self._dock_backend_log.setMinimumHeight(100)
        self._dock_backend_log.visibilityChanged.connect(
            self._on_backend_log_visibility_changed
        )
        self._dock_backend_log.topLevelChanged.connect(
            self._on_backend_log_floating_changed
        )

        self._view_menu.addSeparator()
        self._act_analysis_output = self._view_menu.addAction(
            "Live run &output")
        self._act_analysis_output.setCheckable(True)
        self._act_analysis_output.setChecked(
            self._dock_analysis_output.isVisible())
        self._act_analysis_output.triggered.connect(
            self._dock_analysis_output.setVisible
        )
        self._act_backend_log = self._view_menu.addAction("Backend &log")
        self._act_backend_log.setCheckable(True)
        self._act_backend_log.setChecked(self._dock_backend_log.isVisible())
        self._act_backend_log.triggered.connect(
            self._dock_backend_log.setVisible)

        self._view_menu.addSeparator()
        self._act_about = self._view_menu.addAction("&About")
        self._act_about.triggered.connect(self._show_about_dialog)

    def _restore_saved_token_state(self) -> None:
        try:
            if self.token_cache_path.exists():
                with open(self.token_cache_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                if isinstance(payload, dict):
                    openai = payload.get("openai_key", "") or ""
                    hf = payload.get("hf_token", "") or ""
                    save_cache = bool(payload.get(
                        "save_model_to_cache", False))
                    self_assess_val = bool(payload.get("self_assess", False))
                    remember = bool(payload.get("remember_tokens", False))
                    self.coreenrich_tab.key.setText(openai)
                    self.coreenrich_tab.hf_token.setText(hf)
                    self.coreenrich_tab.save_model_to_cache.setChecked(
                        save_cache)
                    self.coreenrich_tab.self_assess.blockSignals(True)
                    self.coreenrich_tab.self_assess.setChecked(self_assess_val)
                    self.coreenrich_tab.self_assess.blockSignals(False)
                    self.coreenrich_tab.remember_tokens.blockSignals(True)
                    self.coreenrich_tab.remember_tokens.setChecked(remember)
                    self.coreenrich_tab.remember_tokens.blockSignals(False)
                    self._sync_token_fields_from_main()
        except Exception as e:
            try:
                self._append_app_log(f"Failed to load token cache: {e}\n")
            except Exception:
                pass

    def _update_coreenrich_method_state(self, *_args) -> None:
        method = self.coreenrich_tab.method.currentText().strip().lower()
        cluster_method = self.coreenrich_tab.cluster_method.currentText().strip().lower()

        is_lea = method == "lea"
        is_lera = method == "lera"
        is_annotate = method == "annotate"

        self._set_form_field_enabled(
            self.coreenrich_tab._core_files_form,
            self.coreenrich_tab._gct_picker_row,
            is_lera,
            disabled_reason="Only LERA consumes a GCT input file.",
        )

        annotate_reason = "Annotate reads a GMT directly and skips GSEA thresholding and clustering controls."
        cluster_reason = "Only LEA chooses a clustering strategy for leading-edge clusters."
        lea_core_reason = "LEA Core only applies to LEA runs using jaccard clustering."

        for field in (self.coreenrich_tab.nes, self.coreenrich_tab.pval, self.coreenrich_tab.fdr, self.coreenrich_tab.cluster_max):
            self._set_form_field_enabled(
                self.coreenrich_tab._core_analysis_form,
                field,
                not is_annotate,
                disabled_reason=annotate_reason,
            )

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

        if is_lea:
            self.coreenrich_tab.run_btn.setText("Run LEA")
        elif is_lera:
            self.coreenrich_tab.run_btn.setText("Run LERA")
        else:
            self.coreenrich_tab.run_btn.setText("Annotate GMT")
        self.coreenrich_tab.zip_path.setPlaceholderText(
            option_specs.CORE_ZIP_PLACEHOLDER_BY_METHOD.get(
                method, option_specs.CORE_ZIP_PICKER_PLACEHOLDER
            )
        )

    def _finalize_initial_ui_state(self) -> None:
        self._refresh_model_dropdowns()
        self._restore_saved_token_state()
        self._update_coreenrich_method_state()
        if not self._restore_window_geometry():
            self._apply_initial_window_size()

    def __init__(self):
        super().__init__()
        self._init_window_shell()
        self._setup_menus()
        self._setup_coreenrich_tab()
        self._setup_annotate_tab()
        self._setup_results_tab()
        self._setup_output_docks()
        self._finalize_initial_ui_state()

    def closeEvent(self, event):
        settings = QSettings("MSigDB", "CoreEnrich")
        settings.setValue("mainWindow/geometry", self.saveGeometry())
        settings.setValue("mainWindow/state", self.saveState())
        super().closeEvent(event)

    def _toggle_dock_float(self, dock: QDockWidget) -> None:
        """Toggle a dock between floating and last docked position (any side or tab)."""
        if dock.isFloating():
            dock.setFloating(False)
        else:
            dock.setFloating(True)
        dock.setVisible(True)
        dock.raise_()

    def _toggle_backend_log_dock(self):
        self._toggle_dock_float(self._dock_backend_log)
        self._update_pop_log_button()

    def _toggle_analysis_output_dock(self):
        self._toggle_dock_float(self._dock_analysis_output)
        self._update_pop_analysis_button()

    def _on_backend_log_floating_changed(self, floating):
        _ = floating
        self._update_pop_log_button()

    def _on_analysis_output_floating_changed(self, floating):
        _ = floating
        self._update_pop_analysis_button()

    def _update_pop_log_button(self):
        if self._dock_backend_log.isFloating():
            self._btn_pop_log.setText("Pop In")
            self._btn_pop_log.setToolTip(
                "Dock the backend log to its previous position."
            )
        else:
            self._btn_pop_log.setText("Pop out…")
            self._btn_pop_log.setToolTip("Float the backend log window.")

    def _update_pop_analysis_button(self):
        if self._dock_analysis_output.isFloating():
            self._btn_pop_analysis.setText("Pop In")
            self._btn_pop_analysis.setToolTip(
                "Dock the live run output to its previous position."
            )
        else:
            self._btn_pop_analysis.setText("Pop out…")
            self._btn_pop_analysis.setToolTip(
                "Float the live run output window.")

    def _refresh_model_dropdowns(self):
        model_catalog.reload_model_catalog()
        offered = list(model_catalog.OFFERED_MODELS)
        old_main = self.coreenrich_tab.model.currentText()
        old_annot = self.annotate_tab.annotate_model.currentText()
        self.coreenrich_tab.model.clear()
        self.annotate_tab.annotate_model.clear()
        self.coreenrich_tab.model.addItems(offered)
        self.annotate_tab.annotate_model.addItems(offered)
        if old_main and old_main in offered:
            self.coreenrich_tab.model.setCurrentText(old_main)
        elif option_specs.MODEL_DEFAULT in offered:
            self.coreenrich_tab.model.setCurrentText(
                option_specs.MODEL_DEFAULT)
        if old_annot and old_annot in offered:
            self.annotate_tab.annotate_model.setCurrentText(old_annot)
        elif option_specs.MODEL_DEFAULT in offered:
            self.annotate_tab.annotate_model.setCurrentText(
                option_specs.MODEL_DEFAULT)


    def _sync_token_fields_from_main(self):
        self.annotate_tab.annotate_key.setText(self.coreenrich_tab.key.text())
        self.annotate_tab.annotate_hf_token.setText(
            self.coreenrich_tab.hf_token.text())
        self.annotate_tab.annotate_save_model_to_cache.setChecked(
            self.coreenrich_tab.save_model_to_cache.isChecked()
        )
        self.annotate_tab.annotate_self_assess.blockSignals(True)
        self.annotate_tab.annotate_self_assess.setChecked(
            self.coreenrich_tab.self_assess.isChecked())
        self.annotate_tab.annotate_self_assess.blockSignals(False)

    def _sync_token_fields_to_main(self):
        self.coreenrich_tab.key.setText(self.annotate_tab.annotate_key.text())
        self.coreenrich_tab.hf_token.setText(
            self.annotate_tab.annotate_hf_token.text())
        self.coreenrich_tab.save_model_to_cache.setChecked(
            self.annotate_tab.annotate_save_model_to_cache.isChecked()
        )
        self.coreenrich_tab.self_assess.blockSignals(True)
        self.coreenrich_tab.self_assess.setChecked(
            self.annotate_tab.annotate_self_assess.isChecked())
        self.coreenrich_tab.self_assess.blockSignals(False)

    def save_token_cache(self):
        try:
            self.token_cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "openai_key": self.coreenrich_tab.key.text().strip(),
                "hf_token": self.coreenrich_tab.hf_token.text().strip(),
                "save_model_to_cache": bool(self.coreenrich_tab.save_model_to_cache.isChecked()),
                "self_assess": bool(self.coreenrich_tab.self_assess.isChecked()),
                "remember_tokens": bool(self.coreenrich_tab.remember_tokens.isChecked()),
            }
            with open(self.token_cache_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        except Exception as e:
            QMessageBox.warning(self, "Token Cache",
                                f"Failed to save token cache: {e}")

    def clear_saved_tokens(self, wipe_fields=True, notify=True):
        if self.token_cache_path.exists():
            try:
                self.token_cache_path.unlink()
            except Exception as e:
                QMessageBox.warning(
                    self, "Token Cache", f"Failed to clear saved tokens: {e}"
                )
                return
        if wipe_fields:
            self.coreenrich_tab.key.clear()
            self.coreenrich_tab.hf_token.clear()
            self._sync_token_fields_from_main()
        if notify:
            QMessageBox.information(
                self, "Token Cache", "Saved keys/tokens cleared.")

    def on_remember_tokens_toggled(self, checked):
        self.annotate_tab.annotate_remember_tokens.blockSignals(True)
        self.annotate_tab.annotate_remember_tokens.setChecked(checked)
        self.annotate_tab.annotate_remember_tokens.blockSignals(False)
        if checked:
            self._sync_token_fields_to_main()
            self.save_token_cache()
        else:
            self.clear_saved_tokens(wipe_fields=False, notify=False)

    def on_annotate_remember_tokens_toggled(self, checked):
        self.coreenrich_tab.remember_tokens.blockSignals(True)
        self.coreenrich_tab.remember_tokens.setChecked(checked)
        self.coreenrich_tab.remember_tokens.blockSignals(False)
        if checked:
            self._sync_token_fields_to_main()
            self.save_token_cache()
        else:
            self.clear_saved_tokens(wipe_fields=False, notify=False)

    def on_save_model_to_cache_toggled(self, checked):
        self.annotate_tab.annotate_save_model_to_cache.blockSignals(True)
        self.annotate_tab.annotate_save_model_to_cache.setChecked(checked)
        self.annotate_tab.annotate_save_model_to_cache.blockSignals(False)
        if (
            self.coreenrich_tab.remember_tokens.isChecked()
            or self.annotate_tab.annotate_remember_tokens.isChecked()
        ):
            self.save_token_cache()

    def on_annotate_save_model_to_cache_toggled(self, checked):
        self.coreenrich_tab.save_model_to_cache.blockSignals(True)
        self.coreenrich_tab.save_model_to_cache.setChecked(checked)
        self.coreenrich_tab.save_model_to_cache.blockSignals(False)
        if (
            self.coreenrich_tab.remember_tokens.isChecked()
            or self.annotate_tab.annotate_remember_tokens.isChecked()
        ):
            self.save_token_cache()

    def on_self_assess_toggled(self, checked):
        self.annotate_tab.annotate_self_assess.blockSignals(True)
        self.annotate_tab.annotate_self_assess.setChecked(checked)
        self.annotate_tab.annotate_self_assess.blockSignals(False)
        if (
            self.coreenrich_tab.remember_tokens.isChecked()
            or self.annotate_tab.annotate_remember_tokens.isChecked()
        ):
            self.save_token_cache()

    def on_annotate_self_assess_toggled(self, checked):
        self.coreenrich_tab.self_assess.blockSignals(True)
        self.coreenrich_tab.self_assess.setChecked(checked)
        self.coreenrich_tab.self_assess.blockSignals(False)
        if (
            self.coreenrich_tab.remember_tokens.isChecked()
            or self.annotate_tab.annotate_remember_tokens.isChecked()
        ):
            self.save_token_cache()

    def _rebuild_model_cache_index(self) -> dict[str, list[Path]]:
        cache_root = lea_paths.get_model_cache_dir()
        index: dict[str, list[Path]] = {}
        if not cache_root.exists():
            self._model_cache_index = index
            return index
        for p in cache_root.rglob("*"):
            if not p.is_file():
                continue
            key = p.name.lower()
            index.setdefault(key, []).append(p)
        self._model_cache_index = index
        return index

    def _get_model_cache_index(self) -> dict[str, list[Path]]:
        if self._model_cache_index is None:
            return self._rebuild_model_cache_index()
        return self._model_cache_index

    def _invalidate_model_cache_index(self) -> None:
        self._model_cache_index = None

    def _find_cached_files_for_model(self, canonical_model_name: str) -> list[Path]:
        cfg = model_catalog.LLAMACPP_MODELS.get(canonical_model_name) or {}
        filename = cfg.get("filename")
        if not filename:
            return []
        return list(self._get_model_cache_index().get(str(filename).lower(), []))

    def _delete_cached_model_files(
        self, canonical_model_name: str
    ) -> tuple[int, list[str]]:
        files = self._find_cached_files_for_model(canonical_model_name)
        removed = 0
        errors: list[str] = []
        for p in files:
            try:
                p.unlink()
                removed += 1
            except Exception as exc:
                errors.append(f"{p}: {exc}")
        self._invalidate_model_cache_index()
        return removed, errors

    def _build_cached_model_rows(self) -> list[dict]:
        rows: list[dict] = []
        for canonical_name in model_catalog.LLAMACPP_MODELS:
            files = self._find_cached_files_for_model(canonical_name)
            size_bytes = 0
            for p in files:
                try:
                    size_bytes += p.stat().st_size
                except Exception:
                    pass
            rows.append(
                {
                    "canonical": canonical_name,
                    "count": len(files),
                    "size_bytes": size_bytes,
                    "repo_id": (
                        model_catalog.LLAMACPP_MODELS.get(canonical_name) or {}
                    ).get("repo_id", ""),
                    "filename": (
                        model_catalog.LLAMACPP_MODELS.get(canonical_name) or {}
                    ).get("filename", ""),
                }
            )
        return rows

    def _refresh_model_cache_list_widget(self, list_widget: QListWidget) -> None:
        list_widget.clear()

        # Build list rows
        rows = []
        for canonical, meta in model_catalog.LLAMACPP_MODELS.items():
            files = self._find_cached_files_for_model(canonical)
            rows.append({
                "canonical": canonical,
                "repo_id": meta.get("repo_id", ""),
                "filename": meta.get("filename", ""),
                "count": len(files)
            })

        for row in rows:
            status = "Cached" if row["count"] > 0 else "Not Cached"
            label = f"{row['canonical']} ({status})\nRepo: {row['repo_id']}\nFile: {row['filename']}"

            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, row["canonical"])
            list_widget.addItem(item)

    def open_model_cache_manager(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Model Manager")
        dlg.resize(760, 460)
        thread_state: dict = {
            "download": None,
            "download_t0": None,
            "download_display_ctx": "",
        }
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel("API key and token settings:"))

        token_row = QHBoxLayout()
        model_manager_key = QLineEdit(dlg)
        model_manager_key.setEchoMode(QLineEdit.Password)
        model_manager_key.setText(self.coreenrich_tab.key.text())
        token_row.addWidget(QLabel("OpenAI API Key (if needed):"))
        token_row.addWidget(model_manager_key)
        lay.addLayout(token_row)

        hf_row = QHBoxLayout()
        model_manager_hf_token = QLineEdit(dlg)
        model_manager_hf_token.setEchoMode(QLineEdit.Password)
        model_manager_hf_token.setText(self.coreenrich_tab.hf_token.text())
        hf_row.addWidget(QLabel("Hugging Face Token (optional):"))
        hf_row.addWidget(model_manager_hf_token)
        lay.addLayout(hf_row)

        remember_row = QHBoxLayout()
        model_manager_remember_tokens = QCheckBox(
            "Remember API Keys/Tokens", dlg)
        model_manager_remember_tokens.setChecked(
            bool(
                self.coreenrich_tab.remember_tokens.isChecked()
                or self.annotate_tab.annotate_remember_tokens.isChecked()
            )
        )
        model_manager_clear_saved_tokens_btn = QPushButton(
            "Clear Saved Keys/Tokens", dlg
        )
        remember_row.addWidget(model_manager_remember_tokens)
        remember_row.addWidget(model_manager_clear_saved_tokens_btn)
        remember_row.addStretch(1)
        lay.addLayout(remember_row)

        lay.addWidget(
            QLabel(
                "Select one or more cached local models to remove from ./model_cache:"
            )
        )

        list_widget = QListWidget(dlg)
        list_widget.setSelectionMode(QAbstractItemView.SingleSelection)
        lay.addWidget(list_widget)

        # Download progress host
        _download_progress_host = QWidget(dlg)
        _download_progress_host.setMinimumWidth(260)
        _download_progress_host.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed)
        progress_col = QVBoxLayout(_download_progress_host)
        progress_col.setSpacing(2)
        progress_col.setContentsMargins(0, 0, 0, 0)
        download_progress = QProgressBar(_download_progress_host)
        download_progress.setMinimumWidth(220)
        download_progress.setMaximum(100)
        download_progress.setValue(0)
        download_progress.setTextVisible(False)
        download_status_label = QLabel("", _download_progress_host)
        download_status_label.setStyleSheet("color:#555;font-size:11px;")
        download_status_label.setMinimumHeight(16)
        progress_col.addWidget(download_progress)
        progress_col.addWidget(download_status_label)
        lay.addWidget(_download_progress_host)

        btn_row = QHBoxLayout()
        import_btn = QPushButton("Import Hugging Face Model…", dlg)
        remove_custom_btn = QPushButton("Remove Custom", dlg)
        refresh_btn = QPushButton("Refresh", dlg)
        action_btn = QPushButton("Download Model", dlg)
        close_btn = QPushButton("Close", dlg)
        btn_row.addWidget(import_btn)
        btn_row.addWidget(remove_custom_btn)
        btn_row.addWidget(refresh_btn)
        btn_row.addWidget(action_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(close_btn)
        lay.addLayout(btn_row)

        # Helper functions (defined before wiring signals)
        def _set_download_busy(busy: bool):
            refresh_btn.setEnabled(not busy)
            import_btn.setEnabled(not busy)
            close_btn.setEnabled(not busy)
            remove_custom_btn.setEnabled(
                not busy and _is_current_item_custom())
            action_btn.setEnabled(
                not busy and list_widget.currentItem() is not None)
            if busy:
                action_btn.setText("Downloading Model...")
            else:
                _update_action_btn()
                _apply_download_progress_idle()

        def _apply_download_progress_idle() -> None:
            download_progress.setMaximum(100)
            download_progress.setValue(0)
            download_progress.setFormat("")
            download_progress.setTextVisible(False)
            download_status_label.setText("")

        def _is_current_item_custom() -> bool:
            selected = list_widget.currentItem()
            if not selected:
                return False
            canonical = selected.data(Qt.UserRole)
            return canonical in model_catalog.load_custom_llamacpp_models()

        def _on_download_progress(
            overall_done: int,
            overall_total: int,
            part_done: int,
            part_total: int,
            phase: str,
        ) -> None:
            bar = download_progress
            bar.setTextVisible(True)
            if thread_state["download_t0"] is None:
                thread_state["download_t0"] = time.monotonic()
            elapsed = time.monotonic() - thread_state["download_t0"]
            speed_txt = ""
            speed_basis = max(0, int(overall_done))
            if elapsed > 0.25 and speed_basis > 0:
                mib_s = (speed_basis / (1024**2)) / elapsed
                speed_txt = f"  ·  {mib_s:.1f} MiB/s"
            if overall_total > 0:
                bar.setMaximum(100)
                pct = min(100, max(0, int(100.0 * overall_done / overall_total)))
                bar.setValue(pct)
                bar.setFormat(
                    f"{overall_done / (1024**2):.1f} / {overall_total / (1024**2):.1f} MiB ({pct}%){speed_txt}"
                )
            elif part_total > 0:
                bar.setMaximum(100)
                pct = min(100, max(0, int(100.0 * part_done / part_total)))
                bar.setValue(pct)
                bar.setFormat(
                    f"{phase}: {part_done / (1024**2):.1f} / {part_total / (1024**2):.1f} MiB ({pct}%){speed_txt}"
                )
            else:
                bar.setMaximum(0)
                bar.setValue(0)
                bar.setFormat(
                    f"{phase}: {part_done / (1024**2):.1f} MiB …{speed_txt}")

        def _reset_download_progress() -> None:
            thread_state["download_t0"] = None
            thread_state["download_display_ctx"] = ""
            _apply_download_progress_idle()

        def _update_action_btn():
            selected = list_widget.currentItem()
            if not selected:
                action_btn.setText("Download Model")
                action_btn.setEnabled(False)
                remove_custom_btn.setEnabled(False)
                return
            if thread_state["download"] and thread_state["download"].isRunning():
                action_btn.setText("Downloading Model...")
                action_btn.setEnabled(False)
                remove_custom_btn.setEnabled(False)
                return
            canonical = selected.data(Qt.UserRole)
            files = self._find_cached_files_for_model(canonical)
            action_btn.setText(
                "Delete Cached Model" if files else "Download Model")
            action_btn.setEnabled(True)
            remove_custom_btn.setEnabled(_is_current_item_custom())

        def _do_refresh():
            self._refresh_model_dropdowns()
            self._refresh_model_cache_list_widget(list_widget)
            _update_action_btn()

        def _download_selected():
            if thread_state["download"] and thread_state["download"].isRunning():
                return
            selected = list_widget.currentItem()
            if not selected:
                QMessageBox.information(
                    dlg, "Model Manager", "No model selected.")
                return
            canonical = selected.data(Qt.UserRole)
            cfg = model_catalog.LLAMACPP_MODELS.get(canonical) or {}
            repo_id = cfg.get("repo_id")
            filename = cfg.get("filename")
            if not repo_id or not filename:
                QMessageBox.warning(
                    dlg, "Model Manager", f"Missing repo_id or filename for {canonical}"
                )
                return
            token = model_manager_hf_token.text().strip() or None
            cache_dir = str(lea_paths.get_model_cache_dir())
            thread_state["download"] = ModelDownloadThread(
                canonical=str(canonical),
                repo_id=str(repo_id),
                filename=str(filename),
                token=token,
                cache_dir=cache_dir,
            )

            # prepare progress UI
            thread_state["download_t0"] = None
            thread_state["download_display_ctx"] = (
                f"{canonical}  ·  {repo_id}  ·  {filename}"
            )
            download_status_label.setText(thread_state["download_display_ctx"])
            download_progress.setTextVisible(True)
            download_progress.setMaximum(100)
            download_progress.setValue(0)
            download_progress.setFormat("Fetching size…")

            def _on_ok(model_name: str, local_path: str):
                self._append_app_log(
                    f"Model manager: downloaded model '{model_name}' to {local_path}.\n"
                )

                self._invalidate_model_cache_index()
                _do_refresh()
                QMessageBox.information(
                    dlg, "Model Manager", f"Download complete:\n{local_path}"
                )

            def _on_err(model_name: str, message: str):
                _reset_download_progress()
                QMessageBox.warning(
                    dlg,
                    "Model Manager",
                    f"Failed to download model '{model_name}':\n{message}",
                )

            def _on_finished():
                thread_state["download"] = None
                _reset_download_progress()
                _set_download_busy(False)

            thread_state["download"].progress.connect(_on_download_progress)
            thread_state["download"].finished_ok.connect(_on_ok)
            thread_state["download"].finished_err.connect(_on_err)
            thread_state["download"].finished.connect(_on_finished)
            _set_download_busy(True)
            thread_state["download"].start()

        def _delete_selected():
            selected = list_widget.currentItem()
            if not selected:
                QMessageBox.information(
                    dlg, "Model Manager", "No cached model selected."
                )
                return
            canonical = selected.data(Qt.UserRole)
            removed, errors = self._delete_cached_model_files(canonical)
            self._append_app_log(
                f"Model manager: removed {removed} file(s) for model '{canonical}'.\n"
            )
            _do_refresh()
            if errors:
                QMessageBox.warning(
                    dlg,
                    "Model Manager",
                    "Some files could not be removed:\n" +
                    "\n".join(errors[:8]),
                )

        def _action_selected():
            selected = list_widget.currentItem()
            if not selected:
                return
            canonical = selected.data(Qt.UserRole)
            files = self._find_cached_files_for_model(canonical)
            if files:
                _delete_selected()
            else:
                _download_selected()

        def _remove_custom_selected():
            selected = list_widget.currentItem()
            if not selected:
                return
            canonical = selected.data(Qt.UserRole)

            # Remove any physical cached model binaries first
            self._delete_cached_model_files(canonical)
            # Unregister entry from custom_models.json registry
            model_catalog.unregister_custom_llamacpp_model(canonical)

            self._append_app_log(
                f"Model manager: Unregistered custom model '{canonical}'.\n")
            _do_refresh()

        def _sync_model_manager_fields():
            model_manager_key.blockSignals(True)
            model_manager_hf_token.blockSignals(True)
            model_manager_remember_tokens.blockSignals(True)
            model_manager_key.setText(self.coreenrich_tab.key.text())
            model_manager_hf_token.setText(self.coreenrich_tab.hf_token.text())
            model_manager_remember_tokens.setChecked(
                bool(
                    self.coreenrich_tab.remember_tokens.isChecked()
                    or self.annotate_tab.annotate_remember_tokens.isChecked()
                )
            )
            model_manager_key.blockSignals(False)
            model_manager_hf_token.blockSignals(False)
            model_manager_remember_tokens.blockSignals(False)

        def _on_model_manager_key_changed(text: str):
            self.coreenrich_tab.key.setText(text)
            self.annotate_tab.annotate_key.setText(text)
            if (
                self.coreenrich_tab.remember_tokens.isChecked()
                or self.annotate_tab.annotate_remember_tokens.isChecked()
            ):
                self.save_token_cache()

        def _on_model_manager_hf_token_changed(text: str):
            self.coreenrich_tab.hf_token.setText(text)
            self.annotate_tab.annotate_hf_token.setText(text)
            if (
                self.coreenrich_tab.remember_tokens.isChecked()
                or self.annotate_tab.annotate_remember_tokens.isChecked()
            ):
                self.save_token_cache()

        def _on_model_manager_remember_tokens_toggled(checked: bool):
            self.coreenrich_tab.remember_tokens.blockSignals(True)
            self.annotate_tab.annotate_remember_tokens.blockSignals(True)
            self.coreenrich_tab.remember_tokens.setChecked(checked)
            self.annotate_tab.annotate_remember_tokens.setChecked(checked)
            self.coreenrich_tab.remember_tokens.blockSignals(False)
            self.annotate_tab.annotate_remember_tokens.blockSignals(False)
            if checked:
                self.save_token_cache()
            else:
                self.clear_saved_tokens(wipe_fields=False, notify=False)

        def _on_model_manager_clear_saved_tokens():
            self.clear_saved_tokens()
            _sync_model_manager_fields()

        # Wire signals after helpers are defined
        list_widget.currentItemChanged.connect(
            lambda _cur, _prev: _update_action_btn())
        list_widget.itemDoubleClicked.connect(
            lambda item: (
                _download_selected()
                if not self._find_cached_files_for_model(item.data(Qt.UserRole))
                else None
            )
        )
        refresh_btn.clicked.connect(_do_refresh)
        import_btn.clicked.connect(
            lambda: self._show_import_hf_model_dialog(dlg, list_widget)
        )
        remove_custom_btn.clicked.connect(_remove_custom_selected)
        action_btn.clicked.connect(_action_selected)
        close_btn.clicked.connect(dlg.accept)

        model_manager_key.textChanged.connect(_on_model_manager_key_changed)
        model_manager_hf_token.textChanged.connect(
            _on_model_manager_hf_token_changed)
        model_manager_remember_tokens.toggled.connect(
            _on_model_manager_remember_tokens_toggled
        )
        model_manager_clear_saved_tokens_btn.clicked.connect(
            _on_model_manager_clear_saved_tokens
        )

        # initial population
        _do_refresh()
        dlg.exec()

    def _show_import_hf_model_dialog(
        self, parent_dlg: QDialog, list_widget: QListWidget
    ):
        # Import dialog: parse HF repo/URL and optional filename from user input.
        def _parse_hf_input(repo_text: str) -> tuple[str, str | None]:
            s = (repo_text or "").strip()
            if not s:
                return "", None
            try:
                from urllib.parse import unquote, urlparse

                u = urlparse(s)
                if u.scheme and u.netloc:
                    host = u.netloc.lower()
                    if host.endswith("huggingface.co") or host.endswith("hf.co"):
                        parts = [p for p in u.path.split("/") if p]
                        if len(parts) >= 2:
                            repo_id = f"{parts[0]}/{parts[1]}"
                            if "resolve" in parts:
                                idx = parts.index("resolve")
                                if idx + 1 < len(parts):
                                    filename = "/".join(parts[idx + 1:])
                                    return repo_id, unquote(filename)
                            if len(parts) > 2:
                                filename = "/".join(parts[2:])
                                return repo_id, unquote(filename)
                            return repo_id, None
            except Exception:
                pass
            if "/" in s and " " not in s:
                return s, None
            return s, None

        import_dlg = QDialog(parent_dlg)
        import_dlg.setWindowTitle("Import Hugging Face GGUF")
        form = QFormLayout(import_dlg)

        name = QLineEdit(import_dlg)
        repo = QLineEdit(import_dlg)
        filename = QLineEdit(import_dlg)
        form.addRow("Model key:", name)
        form.addRow("HF repo_id:", repo)
        form.addRow("GGUF filename:", filename)
        row = QHBoxLayout()
        detect_btn = QPushButton("Detect File", import_dlg)
        save_btn = QPushButton("Save", import_dlg)
        cancel_btn = QPushButton("Cancel", import_dlg)
        row.addWidget(detect_btn)
        row.addStretch(1)
        row.addWidget(save_btn)
        row.addWidget(cancel_btn)
        form.addRow(row)

        def _detect():
            repo_id, _hint = _parse_hf_input(repo.text().strip())
            if not repo_id:
                QMessageBox.warning(
                    import_dlg, "Detect File", "Enter HF repo (owner/repo or HF URL)."
                )
                return
            try:
                from huggingface_hub import HfApi

                api = HfApi()
                files = api.list_repo_files(repo_id)
            except Exception as exc:
                QMessageBox.warning(
                    import_dlg, "Detect File", f"Failed to list repo files:\n{exc}"
                )
                return
            preferred_exts = [".gguf", ".safetensors",
                              ".bin", ".pth", ".pt", ".ckpt"]
            candidates = [
                f
                for f in files
                if any(f.lower().endswith(ext) for ext in preferred_exts)
            ]
            if not candidates:
                candidates = files
            if not candidates:
                QMessageBox.information(
                    import_dlg, "Detect File", "No files found in the repository."
                )
                return
            if len(candidates) == 1:
                filename.setText(candidates[0])
                QMessageBox.information(
                    import_dlg, "Detect File", f"Detected file: {candidates[0]}"
                )
                return
            try:
                from PySide6.QtWidgets import QInputDialog

                choice, ok = QInputDialog.getItem(
                    import_dlg,
                    "Select model file",
                    "Choose file:",
                    candidates,
                    0,
                    False,
                )
                if ok and choice:
                    filename.setText(choice)
            except Exception as exc:
                QMessageBox.warning(
                    import_dlg,
                    "Detect File",
                    f"Failed to show selection dialog:\n{exc}",
                )

        def _on_repo_changed(text: str) -> None:
            try:
                repo_id, hint = _parse_hf_input(text)
                if hint and not filename.text().strip():
                    filename.setText(hint)
            except Exception:
                pass

        repo.textChanged.connect(_on_repo_changed)

        def _save():
            try:
                repo_id, hint = _parse_hf_input(repo.text().strip())
                fname = filename.text().strip() or (hint or "")
                if not repo_id:
                    QMessageBox.warning(
                        import_dlg, "Import", "HF repo_id is required.")
                    return
                if not fname:
                    QMessageBox.warning(
                        import_dlg, "Import", "GGUF filename is required."
                    )
                    return
                # Register model metadata and refresh the UI.
                canonical = model_catalog.register_custom_llamacpp_model(
                    canonical_name=name.text().strip() or repo_id,
                    repo_id=repo_id,
                    filename=fname,
                    default_temperature=0.01,
                    hf_token=self.coreenrich_tab.hf_token.text().strip(),
                )
                import_dlg.accept()
                # Refresh UI after model is registered
                self._invalidate_model_cache_index()
                self._refresh_model_cache_list_widget(list_widget)
                self._refresh_model_dropdowns()

                # If already cached, inform the user.
                if self._find_cached_files_for_model(canonical):
                    QMessageBox.information(
                        self, "Import", f"Model '{canonical}' is already cached."
                    )
                else:
                    QMessageBox.information(
                        self,
                        "Import Model",
                        f"'{canonical}' added to model selector.",
                    )
                return
            except Exception as exc:
                QMessageBox.warning(
                    import_dlg, "Import", f"Failed to import model:\n{exc}"
                )

        detect_btn.clicked.connect(_detect)
        save_btn.clicked.connect(_save)
        cancel_btn.clicked.connect(import_dlg.reject)
        import_dlg.exec()

    def browse_zip(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select GSEA results (.zip or .gmt), or cancel to pick a folder",
            "",
            "GSEA Results (*.zip *.gmt)",
        )
        if file_path:
            self.coreenrich_tab.zip_path.setText(file_path)
            return
        folder_path = QFileDialog.getExistingDirectory(
            self, "Select GSEA output directory (extracted or folder)", ""
        )
        if folder_path:
            self.coreenrich_tab.zip_path.setText(folder_path)

    def browse_gct(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select GCT File", "", "GCT Files (*.gct)"
        )
        if path:
            self.coreenrich_tab.gct_path.setText(path)

    def browse_results(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Results File", "", "Results (*.json *.html)"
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

    def _resolve_default_report_path_for_last_analysis(self) -> str | None:
        method = (
            (
                getattr(self, "_last_analysis_method", None)
                or (self.coreenrich_tab.method.currentText() or "")
            )
            .lower()
            .strip()
        )
        try:
            d = str(lea_paths.get_output_dir(method))
        except Exception:
            d = str(lea_paths.get_output_dir(method))

        if method == "lea":
            h = str(Path(d) / "LEA_Cluster_Analysis.html")
            j = str(Path(d) / "LEA_Cluster_Analysis.json")
            if os.path.isfile(h):
                return h
            if os.path.isfile(j):
                return j
        elif method == "lera":
            h = str(Path(d) / "LERA_Analysis.html")
            j = str(Path(d) / "LERA_Analysis.json")
            if os.path.isfile(h):
                return h
            if os.path.isfile(j):
                return j
        elif method == "annotate":
            patterns = [
                str(Path(d) / "*.annotate.*.html"),
                str(Path(d) / "*.annotate.*.json"),
            ]
            cands: list[str] = []
            for p in patterns:
                cands.extend(glob.glob(p))
            if not cands:
                return None
            return max(cands, key=os.path.getmtime)
        return None

    def _append_app_log(self, text: str):
        self._queue_text_append(self.app_log, _sanitize_backend_log_text(text))

    def _show_os_toast(self, title: str, message: str, timeout_ms: int = 6000):
        if self._tray_icon is None:
            return
        try:
            self._tray_icon.showMessage(
                title, message, QSystemTrayIcon.Information, timeout_ms
            )
        except Exception:
            pass

    def _on_backend_log_visibility_changed(self, visible):
        if self._act_backend_log:
            self._act_backend_log.blockSignals(True)
            self._act_backend_log.setChecked(bool(visible))
            self._act_backend_log.blockSignals(False)

    def _on_analysis_output_visibility_changed(self, visible):
        if self._act_analysis_output:
            self._act_analysis_output.blockSignals(True)
            self._act_analysis_output.setChecked(bool(visible))
            self._act_analysis_output.blockSignals(False)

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
        contact.setOpenExternalLinks(True)
        lay.addWidget(contact)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        close_btn = QPushButton("Close", dlg)
        close_btn.clicked.connect(dlg.accept)
        btn_row.addWidget(close_btn)
        lay.addLayout(btn_row)

        dlg.exec()

    def _append_textedit_plain(self, te: QTextEdit | QPlainTextEdit, text: str):
        self._queue_text_append(te, text)

    def _queue_text_append(self, widget: QTextEdit | QPlainTextEdit, text: str):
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
                text = "".join(out_parts)
                widget.moveCursor(QTextCursor.End)
                widget.insertPlainText(text)
                widget.moveCursor(QTextCursor.End)
            if chunks:
                has_more = True
            else:
                self._ui_append_pending.pop(widget, None)
        if has_more:
            self._ui_append_timer.start(10)

    def _append_analysis_output(self, text: str):
        """LEA/LERA child: stdout only (model narrative); stderr goes to the backend log."""
        self._append_textedit_plain(self.analysis_output, text)

    def _on_analysis_stdout(self):
        if not self.analysis_process:
            return
        data = bytes(self.analysis_process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        if data:
            self._append_analysis_output(data)

    def _on_analysis_stderr(self):
        if not self.analysis_process:
            return
        data = bytes(self.analysis_process.readAllStandardError()).decode(
            "utf-8", errors="replace"
        )
        if data:
            self._append_app_log(data)

    def _on_analysis_finished(self, exit_code, exit_status):
        self._drain_analysis_process_buffers()
        self.coreenrich_tab.run_btn.setEnabled(True)
        ok = exit_code == 0 and exit_status == QProcess.NormalExit
        if ok:
            report = self._resolve_default_report_path_for_last_analysis()
            if report and os.path.isfile(report):
                self.results_tab.results_file.setText(report)
                m = (
                    getattr(self, "_last_analysis_method", None) or ""
                ).upper() or "RUN"
                tab_title = f"{m} · {os.path.basename(report)}"
                self.results_tab.results_viewer.add_result_tab(
                    report, title=tab_title, replace_if_placeholder=True
                )
                self.tabs.setCurrentWidget(self.results_tab)
                self._append_app_log(
                    f"Loaded report into Results Viewer: {report}\n")
            else:
                self._append_app_log(
                    "Analysis finished, but the expected report file was not found next to the project. "
                    "Check the run output and output folder.\n"
                )
            QMessageBox.information(
                self,
                "Success",
                "Analysis completed successfully.\nCheck the output directory for results.",
            )
            self._show_os_toast(
                "CoreEnrich", "Analysis run completed successfully.")
        else:
            QMessageBox.critical(
                self,
                "Error",
                f"Analysis failed (exit_code={exit_code}). See Live run output (model text) and Backend log (diagnostics).",
            )
            self._show_os_toast(
                "CoreEnrich",
                f"Analysis run finished with errors (exit_code={exit_code}).",
            )
        self.analysis_process = None

    def _drain_analysis_process_buffers(self):
        if not self.analysis_process:
            return
        out = bytes(self.analysis_process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        err = bytes(self.analysis_process.readAllStandardError()).decode(
            "utf-8", errors="replace"
        )
        if out:
            self._append_analysis_output(out)
        if err:
            self._append_app_log(err)

    def run_analysis(self):
        if (
            self.analysis_process
            and self.analysis_process.state() != QProcess.NotRunning
        ):
            QMessageBox.warning(
                self, "Busy", "An analysis run is already in progress.")
            return

        self._sync_token_fields_to_main()
        cli_args = self.coreenrich_tab.build_cli_args()
        if self.coreenrich_tab.remember_tokens.isChecked():
            self.save_token_cache()

        self._last_analysis_method = self.coreenrich_tab.current_method()
        self.analysis_output.clear()
        self._append_app_log(
            "Starting analysis (non-blocking); model text → Live run output, diagnostics → this log…\n"
        )
        self._append_analysis_output(
            "Starting analysis (model output will appear below)…\n"
        )

        if lea_paths.is_pyinstaller_bundle():
            prog = sys.executable
            argv = ["--lea-runtime"] + cli_args
        else:
            rt = lea_paths.bundle_root() / "runtime.py"
            prog = sys.executable
            argv = ["-u", str(rt)] + cli_args
        self.analysis_process = QProcess(self)
        self.analysis_process.setProgram(prog)
        self.analysis_process.setArguments(argv)
        self.analysis_process.setWorkingDirectory(
            str(lea_paths.app_writable_root()))
        env = _qprocess_environment_for_children()
        env.insert("PYTHONUNBUFFERED", "1")
        self.analysis_process.setProcessEnvironment(env)
        self.analysis_process.readyReadStandardOutput.connect(
            self._on_analysis_stdout)
        self.analysis_process.readyReadStandardError.connect(
            self._on_analysis_stderr)
        self.analysis_process.finished.connect(self._on_analysis_finished)

        self.coreenrich_tab.run_btn.setEnabled(False)
        self.analysis_process.start()

    def _create_temp_gmt_from_input(self):
        set_name = self.annotate_tab.annotate_set_name.text().strip() or "input_genes"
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

    def _append_annotate_stdout_chunk(self, text: str, *, capture: bool = True):
        if not text:
            return
        if capture:
            self.annotate_raw_output += text
            if len(self.annotate_raw_output) > self._annotate_raw_output_cap:
                self.annotate_raw_output = self.annotate_raw_output[
                    -self._annotate_raw_output_cap:
                ]
        self._append_textedit_plain(self.analysis_output, text)

    def _append_annotate_stderr_chunk(self, text: str, *, capture: bool = True):
        if not text:
            return
        if capture:
            self.annotate_raw_output += text
            if len(self.annotate_raw_output) > self._annotate_raw_output_cap:
                self.annotate_raw_output = self.annotate_raw_output[
                    -self._annotate_raw_output_cap:
                ]
        self._append_app_log(text)

    def _drain_annotate_process_buffers(self):
        if not self.annotate_process:
            return
        remaining_stdout = bytes(self.annotate_process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        remaining_stderr = bytes(self.annotate_process.readAllStandardError()).decode(
            "utf-8", errors="replace"
        )
        if remaining_stdout:
            self._append_annotate_stdout_chunk(remaining_stdout)
        if remaining_stderr:
            self._append_annotate_stderr_chunk(remaining_stderr)

    def _cleanup_annotate_temp_file(self):
        if self.annotate_temp_gmt_path and os.path.exists(self.annotate_temp_gmt_path):
            try:
                os.remove(self.annotate_temp_gmt_path)
            except OSError:
                pass
        self.annotate_temp_gmt_path = None

    def run_annotate_live(self):
        if (
            self.annotate_process
            and self.annotate_process.state() != QProcess.NotRunning
        ):
            QMessageBox.warning(
                self, "Annotate Running", "An annotate run is already in progress."
            )
            return

        self.analysis_output.clear()
        self.annotate_raw_output = ""
        self._append_app_log("Starting annotate run...\n")
        self._append_app_log(
            f"Input: {self.annotate_tab.input_description()}\n")

        model_name = self.annotate_tab.selected_model()
        self._append_app_log(f"\n=== Annotate: {model_name} ===\n")
        self._begin_annotate(True)
        return

    def _begin_annotate(self, ok: bool):
        if not ok:
            return
        try:
            gmt_path = self._resolve_annotate_gmt_path()
        except ValueError as e:
            QMessageBox.critical(self, "Invalid Input", str(e))
            self.annotate_tab.run_annotate_btn.setEnabled(True)
            self.annotate_tab.stop_annotate_btn.setEnabled(False)
            return
        except Exception as e:
            QMessageBox.critical(
                self, "Error", f"Failed to prepare gene set input: {e}"
            )
            self.annotate_tab.run_annotate_btn.setEnabled(True)
            self.annotate_tab.stop_annotate_btn.setEnabled(False)
            return

        cli_args = self.annotate_tab.build_cli_args(gmt_path)
        if self.annotate_tab.annotate_remember_tokens.isChecked():
            self._sync_token_fields_to_main()
            self.save_token_cache()

        self._append_app_log(
            f"Annotate process starting (model={self.annotate_tab.selected_model()}); "
            "model text → Live run output (stdout); diagnostics → this log (stderr).\n"
        )

        self._last_analysis_method = "annotate"

        if lea_paths.is_pyinstaller_bundle():
            prog = sys.executable
            argv = ["--lea-runtime"] + cli_args
        else:
            rt = lea_paths.bundle_root() / "runtime.py"
            prog = sys.executable
            argv = ["-u", str(rt)] + cli_args
        self.annotate_process = QProcess(self)
        self.annotate_process.setProgram(prog)
        self.annotate_process.setArguments(argv)
        self.annotate_process.setWorkingDirectory(
            str(lea_paths.app_writable_root()))
        process_env = _qprocess_environment_for_children()
        process_env.insert("PYTHONUNBUFFERED", "1")
        process_env.insert("PYTHONFAULTHANDLER", "1")
        self.annotate_process.setProcessEnvironment(process_env)
        self.annotate_process.readyReadStandardOutput.connect(
            self._on_annotate_stdout)
        self.annotate_process.readyReadStandardError.connect(
            self._on_annotate_stderr)
        self.annotate_process.finished.connect(self.on_annotate_finished)
        self.annotate_process.errorOccurred.connect(
            self.on_annotate_process_error)

        self.annotate_tab.run_annotate_btn.setEnabled(False)
        self.annotate_tab.stop_annotate_btn.setEnabled(True)
        self.annotate_process.start()

    def _on_annotate_stdout(self):
        if not self.annotate_process:
            return
        data = bytes(self.annotate_process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        if data:
            self._append_annotate_stdout_chunk(data)

    def _on_annotate_stderr(self):
        if not self.annotate_process:
            return
        data = bytes(self.annotate_process.readAllStandardError()).decode(
            "utf-8", errors="replace"
        )
        if data:
            self._append_annotate_stderr_chunk(data)

    def stop_annotate_live(self):
        if (
            self.annotate_process
            and self.annotate_process.state() != QProcess.NotRunning
        ):
            self.annotate_process.kill()
            self._append_app_log("\nAnnotate run stopped by user.\n")

    def on_annotate_finished(self, exit_code, exit_status):
        self._drain_annotate_process_buffers()
        self.annotate_tab.run_annotate_btn.setEnabled(True)
        self.annotate_tab.stop_annotate_btn.setEnabled(False)
        status_label = "normal" if exit_status == QProcess.NormalExit else "crashed"
        if exit_code == 0:
            self._append_app_log("\nAnnotate run completed successfully.\n")
            self._load_latest_annotate_report_into_results_viewer()
            self._show_os_toast(
                "CoreEnrich", "Annotate run completed successfully.")
        else:
            self._append_app_log(
                f"\nAnnotate run failed (exit_code={exit_code}, status={status_label}).\n"
            )
            self._show_os_toast(
                "CoreEnrich",
                f"Annotate run finished with errors (exit_code={exit_code}).",
            )
            if exit_code in (11, 139):
                self._append_app_log(
                    "Detected process crash (signal 11/segfault). This is usually from a native backend "
                    "(often llama-cpp). Try a non-llama model (e.g., gpt-5.5), or check llama-cpp setup.\n"
                )
            elif exit_code in (6, 134):
                self._append_app_log(
                    "Detected process abort (signal 6/SIGABRT). This is also usually from a native backend "
                    "(often llama-cpp / runtime mismatch). Try a non-llama model (e.g., gpt-5.5) to confirm, "
                    "then reinstall llama-cpp-python for your environment.\n"
                )
            elif exit_status != QProcess.NormalExit:
                self._append_app_log(
                    "Detected abnormal process termination. If using a local llama-cpp model, this commonly means "
                    "a backend/runtime mismatch. Try a hosted model first, then re-check local backend setup.\n"
                )
                if self.annotate_raw_output.strip():
                    trimmed = self.annotate_raw_output
                    if len(trimmed) >= self._annotate_raw_output_cap:
                        trimmed = (
                            "[output truncated to the most recent "
                            f"{self._annotate_raw_output_cap:,} chars]\n" + trimmed
                        )
                    # Write the annotate stream to a timestamped log file instead
                    # of duplicating it in the backend log (it's already visible
                    # in the Live run output). Record the filepath in the backend log.
                    try:
                        logs_dir = lea_paths.get_annotate_logs_dir()
                        logs_dir.mkdir(parents=True, exist_ok=True)
                        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
                        ms = int(time.time() * 1000) % 1000
                        filename = f"annotate_{ts}_{ms:03d}.log"
                        file_path = logs_dir / filename
                        with open(file_path, "w", encoding="utf-8") as _lf:
                            _lf.write(
                                "----- Annotate process stream (copy for log) -----\n")
                            _lf.write(trimmed)
                            _lf.write("\n----- end -----\n")
                        self._append_app_log(
                            f"\nAnnotate process stream written to: {file_path}\n")
                    except Exception as exc:
                        self._append_app_log(
                            f"\nFailed to write annotate process stream to log file: {exc}\n")
                        pass
        self._cleanup_annotate_temp_file()

    def on_annotate_process_error(self, process_error):
        self._drain_annotate_process_buffers()
        self._append_app_log(f"\nAnnotate process error: {process_error}\n")
        self.annotate_tab.run_annotate_btn.setEnabled(True)
        self.annotate_tab.stop_annotate_btn.setEnabled(False)

    def _load_latest_annotate_report_into_results_viewer(self):
        try:
            ar = str(lea_paths.get_output_dir("annotate"))
        except Exception:
            ar = str(lea_paths.get_output_dir("annotate"))

        patterns = [
            str(Path(ar) / "*.annotate.*.html"),
            str(Path(ar) / "*.annotate.*.json"),
        ]
        candidates = []
        for pattern in patterns:
            candidates.extend(glob.glob(pattern))
        if not candidates:
            self._append_app_log(
                "No annotate report file found to load into Results Viewer.\n"
            )
            return

        latest_report = max(candidates, key=os.path.getmtime)
        self.results_tab.results_file.setText(latest_report)
        folder = os.path.basename(os.path.dirname(latest_report))
        tab_title = f"Annotate · {folder} · {os.path.basename(latest_report)}"
        self.results_tab.results_viewer.add_result_tab(
            latest_report, title=tab_title, replace_if_placeholder=True
        )
        self.tabs.setCurrentWidget(self.results_tab)
        self._append_app_log(
            f"Loaded report into Results Viewer: {latest_report}\n")


def main():
    maybe_reexec_under_project_venv()
    try:
        _bootstrap_llama_runtime_env()
    except Exception:
        pass
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
