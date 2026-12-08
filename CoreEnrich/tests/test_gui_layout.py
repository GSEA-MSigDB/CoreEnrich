"""Layout reflow for the CoreEnrich / Annotate / Results tabs."""

from __future__ import annotations

from unittest.mock import MagicMock
from pathlib import Path

import coreenrich.option_specs as option_specs
from PySide6.QtCore import QEvent, QPoint, QSize, Qt
from PySide6.QtGui import QAction, QHelpEvent
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from coreenrich.lea_gui import AnnotateTab, CoreEnrichTab, MainWindow, ResultsTab


def _qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _build_tabs() -> tuple[QWidget, QTabWidget, CoreEnrichTab, AnnotateTab, ResultsTab]:
    controller = MagicMock()
    host = QWidget()
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    tabs = QTabWidget(host)
    core = CoreEnrichTab(controller)
    core.model.addItems(
        [
            "phi4",
            "unsloth/Qwen3.6-27B-GGUF:Qwen3.6-27B-UD-Q4_K_XL.gguf",
        ]
    )
    annotate = AnnotateTab(controller)
    annotate.annotate_model.addItems(
        [
            "phi4",
            "unsloth/Qwen3.6-27B-GGUF:Qwen3.6-27B-UD-Q4_K_XL.gguf",
        ]
    )
    results = ResultsTab(controller)
    results.assess_model.addItems(
        [
            "phi4",
            "unsloth/Qwen3.6-27B-GGUF:Qwen3.6-27B-UD-Q4_K_XL.gguf",
        ]
    )
    tabs.addTab(
        MainWindow._make_scrollable_tab_with_actions(core, core.action_bar),
        "CoreEnrich",
    )
    tabs.addTab(
        MainWindow._make_scrollable_tab_with_actions(
            annotate, annotate.action_bar
        ),
        "Annotate",
    )
    tabs.addTab(results, "Results")
    layout.addWidget(tabs, 1)
    return host, tabs, core, annotate, results


def _same_column_width(left: int, right: int, *, slack: int = 24) -> bool:
    return abs(left - right) <= slack


def test_form_fields_stretch_and_shrink_when_window_resizes():
    app = _qt_app()
    host, tabs, core, annotate, results = _build_tabs()
    core.set_experimental_enabled(True)
    host.show()

    host.resize(1100, 900)
    app.processEvents()
    wide_model = core.model.width()
    wide_key = core.key.parentWidget().width()
    wide_zip = core.zip_path.width()
    wide_method = core.method.width()

    assert wide_model > 400
    assert core.model.width() > 200
    assert wide_zip > 200
    assert _same_column_width(wide_model, wide_key)
    assert _same_column_width(wide_method, wide_key)

    host.resize(520, 720)
    app.processEvents()
    narrow_model = core.model.width()
    narrow_key = core.key.parentWidget().width()
    narrow_zip = core.zip_path.width()

    assert narrow_model < wide_model
    assert narrow_key < wide_key
    assert narrow_zip < wide_zip
    assert narrow_zip >= 80
    assert core.model.width() >= 80
    assert _same_column_width(narrow_model, narrow_key, slack=36)

    tabs.setCurrentIndex(1)
    app.processEvents()
    assert annotate.annotate_model.width() >= 80
    assert annotate.annotate_key.width() >= 80
    assert abs(
        annotate.annotate_model.width()
        - annotate.annotate_key.parentWidget().width()
    ) <= 36

    tabs.setCurrentIndex(2)
    results._assess_section_toggle.setChecked(True)
    host.resize(1100, 900)
    app.processEvents()
    wide_viewer = results.results_viewer.width()
    wide_picker = results._results_picker_row.width()
    wide_assess_model = results.assess_model.width()
    assert wide_viewer > 900
    assert wide_picker > 400
    assert wide_assess_model > 400
    assert abs(
        results.assess_model.width()
        - results.assess_key.parentWidget().width()
    ) <= 36

    host.resize(520, 720)
    app.processEvents()
    assert results.results_viewer.width() < wide_viewer
    assert results._results_picker_row.width() < wide_picker
    assert results.results_file.width() >= 80
    assert results.assess_model.width() < wide_assess_model
    assert results.assess_model.width() >= 80
    assert results.assess_model.currentText() == "phi4"


def test_get_models_buttons_call_the_shared_fetch():
    _qt_app()
    controller = MagicMock()
    core = CoreEnrichTab(controller)
    annotate = AnnotateTab(controller)
    results = ResultsTab(controller)
    assert core.get_models_btn.parentWidget() is core.key.parentWidget()
    assert annotate.get_models_btn.parentWidget() is annotate.annotate_key.parentWidget()
    assert results.get_models_btn.parentWidget() is results.assess_key.parentWidget()
    assert core.model.parentWidget() is not core.get_models_btn.parentWidget()

    def _form_row(widget: QWidget) -> int:
        host = widget.parentWidget()
        while host is not None and not isinstance(host.layout(), QFormLayout):
            host = host.parentWidget()
        assert isinstance(host, QWidget)
        form = host.layout()
        assert isinstance(form, QFormLayout)
        for row in range(form.rowCount()):
            item = form.itemAt(row, QFormLayout.ItemRole.FieldRole)
            field = item.widget() if item is not None else None
            if field is widget or (
                field is not None and field.isAncestorOf(widget)
            ):
                return row
        raise AssertionError("field is not in its form")

    for token, key in (
        (core.hf_token, core.key),
        (annotate.annotate_hf_token, annotate.annotate_key),
        (results.assess_hf_token, results.assess_key),
    ):
        assert _form_row(token) < _form_row(key)
    core.get_models_btn.click()
    annotate.get_models_btn.click()
    results.get_models_btn.click()
    assert controller.fetch_openai_models.call_count == 3
    assert core.get_models_btn.text() == "Get Models"
    results.set_run_configuration_enabled(False)
    assert results.get_models_btn.isEnabled() is False
    assert results.assess_model.isEnabled() is False
    results.set_run_configuration_enabled(True)
    assert results.get_models_btn.isEnabled() is True


def test_results_viewer_open_in_browser_opens_active_html_report(tmp_path, monkeypatch):
    app = _qt_app()
    controller = MagicMock()
    results = ResultsTab(controller)
    viewer = results.results_viewer
    assert viewer._open_in_browser_btn.isEnabled() is False

    html_report = tmp_path / "sample_report.html"
    html_report.write_text("<html><body>ok</body></html>", encoding="utf-8")
    viewer.add_result_tab(str(html_report), replace_if_placeholder=True)
    app.processEvents()
    assert viewer._open_in_browser_btn.isEnabled() is True

    opened: list[str] = []

    def _fake_open_url(url):
        opened.append(url.toLocalFile())
        return True

    monkeypatch.setattr("coreenrich.lea_gui.QDesktopServices.openUrl", _fake_open_url)
    viewer._open_in_browser_btn.click()
    app.processEvents()

    assert [Path(p) for p in opened] == [html_report.resolve()]


def test_run_action_stays_outside_the_scroll_area():
    app = _qt_app()
    host, tabs, core, annotate, _results = _build_tabs()
    host.show()
    app.processEvents()

    core_wrap = tabs.widget(0)
    annotate_wrap = tabs.widget(1)
    assert core.action_bar.parent() is core_wrap
    assert annotate.action_bar.parent() is annotate_wrap
    assert isinstance(core_wrap.layout().itemAt(0).widget(), QScrollArea)
    assert core_wrap.layout().itemAt(1).widget() is core.action_bar
    assert core.run_btn.objectName() == "primaryAction"
    assert annotate.run_btn.objectName() == "primaryAction"


def test_advanced_options_start_collapsed():
    app = _qt_app()
    _host, _tabs, core, annotate, results = _build_tabs()
    assert core._advanced_toggle is not None
    assert core._advanced_toggle.isChecked() is False
    assert annotate._annotate_advanced_toggle is not None
    assert annotate._annotate_advanced_toggle.isChecked() is False
    assert results._assess_section_toggle is not None
    assert results._assess_section_toggle.isChecked() is False
    assert results.assess_seed.value() == option_specs.SEED_SPEC.gui_default
    assert results.assess_temp.value() == option_specs.TEMP_SPEC.gui_default
    assert (
        results.assess_save_model_to_cache.isChecked()
        is option_specs.SAVE_MODEL_TO_CACHE_SPEC.gui_default
    )
    assert core.filter_preview.objectName() == "formNote"


def test_lera_controls_hidden_until_experimental_enabled():
    _qt_app()
    _host, _tabs, core, _annotate, _results = _build_tabs()

    assert core.experimental_enabled() is False
    assert core._core_analysis_form.isRowVisible(core.method) is False
    assert core._core_files_form.isRowVisible(core._gct_picker_row) is False
    assert core.current_method() == option_specs.CORE_METHOD_SPEC.gui_default

    core.gct_path.setText("/tmp/example.gct")
    args = core.build_cli_args()
    assert "--gct" not in args
    assert args[args.index("--method") + 1] == "lea"

    core.set_experimental_enabled(True)
    assert core.experimental_enabled() is True
    assert core._core_analysis_form.isRowVisible(core.method) is True
    assert core._core_files_form.isRowVisible(core._gct_picker_row) is True

    core.method.setCurrentText("lera")
    args = core.build_cli_args()
    assert args[args.index("--method") + 1] == "lera"
    assert args[args.index("--gct") + 1] == "/tmp/example.gct"

    core.set_experimental_enabled(False)
    assert core.experimental_enabled() is False
    assert core.method.currentText() == "lea"
    assert core.current_method() == "lea"
    assert core._core_analysis_form.isRowVisible(core.method) is False
    assert core._core_files_form.isRowVisible(core._gct_picker_row) is False
    args = core.build_cli_args()
    assert "--gct" not in args
    assert args[args.index("--method") + 1] == "lea"


def test_preferred_window_size_fits_1080p_screens():
    full_hd = MainWindow._preferred_window_size(QSize(1920, 1040))
    assert full_hd == QSize(1024, 820)
    assert full_hd.width() <= 1920 - MainWindow._SCREEN_MARGIN
    assert full_hd.height() <= 1040 - MainWindow._SCREEN_MARGIN

    scaled_125 = MainWindow._preferred_window_size(QSize(1536, 824))
    assert scaled_125.width() == 1024
    assert scaled_125.height() <= 824 - MainWindow._SCREEN_MARGIN
    assert scaled_125.height() >= 700

    scaled_150 = MainWindow._preferred_window_size(QSize(1280, 680))
    assert scaled_150.width() <= 1280 - MainWindow._SCREEN_MARGIN
    assert scaled_150.height() <= 680 - MainWindow._SCREEN_MARGIN
    assert scaled_150.height() > 0

    live, backend = MainWindow._default_dock_heights(820)
    assert live >= MainWindow._DOCK_MIN_HEIGHT
    assert backend >= MainWindow._DOCK_MIN_HEIGHT
    assert live + backend <= 160


def test_run_progress_footer_is_a_single_row():
    app = _qt_app()
    host = QWidget()
    layout = QVBoxLayout(host)
    footer, status, bar, log_button = MainWindow._make_run_progress_footer()
    layout.addWidget(footer)
    host.resize(900, 200)
    host.show()
    app.processEvents()

    assert footer.objectName() == "runProgressFooter"
    assert isinstance(footer, QWidget)
    assert not isinstance(footer, QDockWidget)
    assert isinstance(footer.layout(), QHBoxLayout)
    assert status.wordWrap() is False
    assert status.text() == "Analysis Progress: Idle"
    assert status.alignment() & Qt.AlignmentFlag.AlignRight
    assert bar.objectName() == "runProgressBar"
    assert bar.maximumHeight() <= 16
    assert bar.width() <= 200
    assert isinstance(log_button, QToolButton)
    assert log_button.text() == "Log"
    assert log_button.isCheckable() is True
    assert log_button.isChecked() is False
    assert log_button.arrowType() == Qt.ArrowType.RightArrow
    assert log_button.toolTip() == ""
    assert log_button.statusTip() == ""
    assert log_button.accessibleDescription() == "Show the backend log."
    footer_layout = footer.layout()
    assert footer_layout.itemAt(0).widget() is log_button
    assert footer_layout.itemAt(1).spacerItem() is not None
    assert footer_layout.itemAt(2).widget() is status
    assert footer_layout.itemAt(3).widget() is bar
    assert status.x() > log_button.geometry().right()
    assert bar.x() - status.geometry().right() <= 14

    action = QAction("Backend &log")
    action.setCheckable(True)
    action.setIconText("Log")
    log_button.setDefaultAction(action)
    action.setChecked(True)
    app.processEvents()
    tip = QHelpEvent(
        QEvent.Type.ToolTip,
        QPoint(2, 2),
        log_button.mapToGlobal(QPoint(2, 2)),
    )
    assert app.sendEvent(log_button, tip) is True

    status.setText(
        "Analysis Progress: Completed: Clustering genes — Comparing gene sets "
        + ("against the collection " * 20)
    )
    app.processEvents()
    assert footer.height() <= 36
    assert bar.height() <= 16
    assert status.height() <= 36
    assert bar.x() - status.geometry().right() <= 14


def test_form_groups_scroll_instead_of_clipping_when_short():
    app = _qt_app()
    host, tabs, core, _annotate, _results = _build_tabs()
    host.resize(1024, 380)
    host.show()
    app.processEvents()

    for box in core.findChildren(QGroupBox):
        if not box.isVisible():
            continue
        assert box.sizePolicy().verticalPolicy() == QSizePolicy.Policy.Minimum
        form = box.layout()
        if not isinstance(form, QFormLayout):
            continue
        for row in range(form.rowCount()):
            if not form.isRowVisible(row):
                continue
            field_item = form.itemAt(row, QFormLayout.ItemRole.FieldRole)
            field = field_item.widget() if field_item is not None else None
            if field is None or not field.isVisible():
                continue
            bottom = field.mapTo(box, field.rect().bottomRight()).y()
            assert bottom <= box.height() + 4

    scroll = tabs.widget(0).layout().itemAt(0).widget()
    assert isinstance(scroll, QScrollArea)
    assert scroll.verticalScrollBar().maximum() > 0
    assert core.action_bar.isVisible()
    assert core.run_btn.isVisible()
    assert core.run_btn.height() >= 20


def test_secret_field_starts_masked_and_can_be_revealed():
    app = _qt_app()
    host = QWidget()
    field = MainWindow._make_secret_field(host)
    layout = QVBoxLayout(host)
    layout.addWidget(field)
    host.resize(420, 80)
    host.show()
    app.processEvents()

    field.setText("sk-test")
    reveal = field.findChild(QToolButton, "secretReveal")
    assert reveal is not None
    assert reveal.parent() is field
    assert field.minimumWidth() > reveal.width()
    assert field.textMargins().right() >= reveal.width()
    assert field.textMargins().right() < field.minimumWidth()
    assert field.echoMode() == QLineEdit.EchoMode.Password
    assert reveal.text() == "Show"
    assert reveal.isChecked() is False
    reveal.click()
    app.processEvents()
    assert field.echoMode() == QLineEdit.EchoMode.Normal
    assert field.text() == "sk-test"
    assert reveal.text() == "Hide"
    reveal.click()
    app.processEvents()
    assert field.echoMode() == QLineEdit.EchoMode.Password
    assert reveal.text() == "Show"


def test_clear_saved_keys_confirmation_defaults_to_keeping_them(monkeypatch):
    captured: dict = {}

    def fake_question(parent, title, text, buttons, default):
        captured["parent"] = parent
        captured["title"] = title
        captured["text"] = text
        captured["buttons"] = buttons
        captured["default"] = default
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, "question", staticmethod(fake_question))
    parent = QWidget()
    assert MainWindow._ask_clear_saved_keys(parent) is False
    assert captured["title"] == "Clear saved keys"
    assert "secure storage" in captured["text"]
    assert captured["default"] == QMessageBox.StandardButton.No
    assert QMessageBox.StandardButton.Yes in captured["buttons"]
    assert QMessageBox.StandardButton.No in captured["buttons"]


def test_clear_saved_keys_button_does_not_pass_the_click_flag():
    _qt_app()
    controller = MagicMock()
    core = CoreEnrichTab(controller)
    annotate = AnnotateTab(controller)
    results = ResultsTab(controller)
    core.clear_saved_tokens_btn.click()
    annotate.annotate_clear_saved_tokens_btn.click()
    results.assess_clear_saved_tokens_btn.click()
    assert controller.clear_saved_tokens.call_count == 3
    for call in controller.clear_saved_tokens.call_args_list:
        assert call.args == ()
        assert call.kwargs == {}
