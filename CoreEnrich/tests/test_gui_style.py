"""Palette-aware GUI styling stays usable in light and dark themes."""

from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from coreenrich.gui_style import (
    app_stylesheet,
    css_color,
    is_dark_palette,
    report_viewer_styles,
    result_view_empty_html,
)


def _qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _palette(*, window: str, text: str, base: str, highlight: str) -> QPalette:
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(window))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(text))
    pal.setColor(QPalette.ColorRole.Base, QColor(base))
    pal.setColor(QPalette.ColorRole.Text, QColor(text))
    pal.setColor(QPalette.ColorRole.Button, QColor(window))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(text))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(highlight))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(base))
    pal.setColor(QPalette.ColorRole.Mid, QColor("#6b6b6b"))
    pal.setColor(QPalette.ColorRole.Link, QColor(highlight))
    return pal


def test_app_stylesheet_uses_palette_roles_instead_of_fixed_colors():
    qss = app_stylesheet()
    assert "palette(window)" in qss
    assert "palette(highlight)" in qss
    assert "palette(window-text)" in qss
    assert "QWidget#runProgressFooter" in qss
    assert "QProgressBar#runProgressBar" in qss
    assert "QToolButton#backendLogToggle" in qss
    assert "QToolButton#secretReveal" in qss
    assert "QLabel#formNote" in qss
    assert "#eef1f4" not in qss
    assert "#555" not in qss


def test_report_styles_follow_light_and_dark_palettes():
    _qt_app()
    light = _palette(
        window="#f4f6f8", text="#1a1a1a", base="#ffffff", highlight="#1565c0"
    )
    dark = _palette(
        window="#1e1e1e", text="#f2f2f2", base="#2b2b2b", highlight="#82b1ff"
    )
    assert is_dark_palette(light) is False
    assert is_dark_palette(dark) is True

    light_css = report_viewer_styles(light)
    dark_css = report_viewer_styles(dark)
    assert css_color(light.color(QPalette.ColorRole.Window)) in light_css
    assert css_color(dark.color(QPalette.ColorRole.Window)) in dark_css
    assert "#1e1e1e" in dark_css
    assert "#eef1f4" not in dark_css
    assert "#0d47a1" not in dark_css

    empty_dark = result_view_empty_html("No results loaded.", dark)
    assert "#1e1e1e" in empty_dark
    assert "No results loaded." in empty_dark
    assert "#eef1f4" not in empty_dark
