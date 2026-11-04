"""Palette-aware GUI styling. Colors come from the active Qt palette so OS dark/light themes keep working."""

from __future__ import annotations

import html as html_module

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication


def is_dark_palette(palette: QPalette | None = None) -> bool:
    pal = palette if palette is not None else _active_palette()
    return pal.color(QPalette.ColorRole.Window).lightnessF() < 0.5


def css_color(color: QColor) -> str:
    return color.name(QColor.NameFormat.HexRgb)


def _active_palette() -> QPalette:
    app = QApplication.instance()
    if app is not None:
        return app.palette()
    return QPalette()


def _mix(left: QColor, right: QColor, amount: float) -> QColor:
    t = max(0.0, min(1.0, amount))
    return QColor(
        round(left.red() * (1.0 - t) + right.red() * t),
        round(left.green() * (1.0 - t) + right.green() * t),
        round(left.blue() * (1.0 - t) + right.blue() * t),
        round(left.alpha() * (1.0 - t) + right.alpha() * t),
    )


def _muted_text(palette: QPalette) -> QColor:
    return _mix(
        palette.color(QPalette.ColorRole.WindowText),
        palette.color(QPalette.ColorRole.Window),
        0.38,
    )


def app_stylesheet(palette: QPalette | None = None) -> str:
    """Modest chrome using palette() roles so native dark/light themes still apply."""
    _ = palette  # Palette roles are resolved by Qt at paint time.
    return """
QMainWindow, QDialog, QDockWidget {
    background: palette(window);
    color: palette(window-text);
}
QScrollArea {
    border: none;
    background: palette(window);
}
QGroupBox {
    font-weight: 600;
    margin-top: 10px;
    padding: 14px 12px 10px 12px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
}
QTabWidget::pane {
    border: 1px solid palette(mid);
    top: -1px;
}
QTabBar::tab {
    padding: 7px 14px;
    margin-right: 2px;
}
QWidget#actionBar {
    background: palette(window);
    border-top: 1px solid palette(mid);
}
QStatusBar {
    background: palette(window);
    border-top: 1px solid palette(mid);
}
QStatusBar::item {
    border: none;
}
QWidget#runProgressFooter {
    background: transparent;
}
QLabel#runProgressPhase {
    font-weight: 600;
    padding: 0;
    margin: 0;
}
QToolButton#backendLogToggle {
    border: none;
    font-weight: 600;
    padding: 0 4px;
    color: palette(window-text);
    background: transparent;
}
QToolButton#backendLogToggle:hover,
QToolButton#backendLogToggle:checked {
    background: palette(alternate-base);
    border-radius: 3px;
}
QToolButton#secretReveal {
    border: none;
    padding: 0 6px;
    color: palette(window-text);
    background: transparent;
}
QToolButton#secretReveal:hover,
QToolButton#secretReveal:checked {
    background: palette(alternate-base);
    border-radius: 3px;
}
QProgressBar#runProgressBar {
    min-height: 14px;
    max-height: 14px;
    border: 1px solid palette(mid);
    border-radius: 2px;
    background: palette(base);
    text-align: center;
}
QProgressBar#runProgressBar::chunk {
    background: palette(highlight);
    border-radius: 1px;
}
QLabel#statusHint {
    color: palette(window-text);
    background: palette(alternate-base);
    border: 1px solid palette(mid);
    border-radius: 6px;
    padding: 8px 10px;
}
QLabel#formNote {
    color: palette(window-text);
    background: transparent;
    border: none;
    padding: 0;
}
QToolButton#sectionToggle {
    border: none;
    font-weight: 600;
    padding: 4px 2px;
    color: palette(window-text);
    background: transparent;
}
QToolButton#sectionToggle:hover {
    background: palette(alternate-base);
    border-radius: 4px;
}
QPushButton#primaryAction,
QPushButton#dangerAction {
    background: palette(highlight);
    color: palette(highlighted-text);
    font-weight: 600;
    padding: 6px 18px;
    border: none;
    border-radius: 4px;
    min-height: 28px;
    min-width: 112px;
}
QPushButton#primaryAction:hover,
QPushButton#dangerAction:hover {
    background: palette(highlight);
}
QPushButton#primaryAction:disabled,
QPushButton#dangerAction:disabled {
    background: palette(mid);
    color: palette(button-text);
}
QPushButton#dangerAction {
    font-weight: 700;
}
QListWidget#modelCacheList::item {
    padding: 8px 10px;
}
"""


def apply_app_stylesheet(app: QApplication | None = None) -> None:
    target = app or QApplication.instance()
    if target is None:
        return
    target.setStyleSheet(app_stylesheet(target.palette()))


def install_app_theme(app: QApplication) -> None:
    apply_app_stylesheet(app)
    app.paletteChanged.connect(lambda *_args: apply_app_stylesheet(app))


def report_viewer_styles(palette: QPalette | None = None) -> str:
    pal = palette if palette is not None else _active_palette()
    dark = is_dark_palette(pal)
    window = pal.color(QPalette.ColorRole.Window)
    text = pal.color(QPalette.ColorRole.WindowText)
    base = pal.color(QPalette.ColorRole.Base)
    mid = pal.color(QPalette.ColorRole.Mid)
    highlight = pal.color(QPalette.ColorRole.Highlight)
    alt = pal.color(QPalette.ColorRole.AlternateBase)
    link = pal.color(QPalette.ColorRole.Link)
    if not link.isValid() or link.alpha() == 0:
        link = highlight
    muted = _muted_text(pal)
    chip_bg = _mix(highlight, base, 0.78)
    chip_fg = highlight if dark else _mix(highlight, QColor("#000000"), 0.35)
    proposed_accent = QColor("#81c784") if dark else QColor("#2e7d32")
    proposed_bg = _mix(base, proposed_accent, 0.22)
    proposed_fg = QColor("#c8e6c9") if dark else QColor("#1b5e20")
    cluster_accent = QColor("#ce93d8") if dark else QColor("#6a1b9a")
    pre_bg = _mix(base, QColor("#000000"), 0.28 if dark else 0.78)
    pre_fg = QColor("#eceff1") if pre_bg.lightnessF() < 0.5 else QColor("#1a1a1a")
    code_bg = _mix(base, mid, 0.35)
    summary_bg = _mix(alt, base, 0.35)
    return f"""
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  line-height: 1.55; color: {css_color(text)}; background: {css_color(window)}; margin: 0; padding: 16px 20px 40px; }}
.wrap {{ max-width: 960px; margin: 0 auto; }}
h1 {{ font-size: 1.4rem; font-weight: 650; margin: 0 0 8px; color: {css_color(link)}; }}
h2 {{ font-size: 1.18rem; margin: 22px 0 10px; padding-bottom: 6px; border-bottom: 2px solid {css_color(highlight)}; color: {css_color(link)}; }}
h3 {{ font-size: 1.03rem; margin: 14px 0 8px; color: {css_color(text)}; }}
.card {{ background: {css_color(base)}; border-radius: 10px; padding: 14px 18px; margin-bottom: 14px;
  border: 1px solid {css_color(mid)}; }}
.cluster h2 {{ border-color: {css_color(cluster_accent)}; color: {css_color(cluster_accent)}; }}
.meta {{ color: {css_color(muted)}; font-size: 0.92rem; margin: 6px 0; }}
.md p {{ margin: 0.65em 0; }}
.md ul, .md ol {{ margin: 0.5em 0 0.5em 1.2em; }}
.md h1, .md h2, .md h3 {{ border: none; margin-top: 1em; }}
.md pre {{ background: {css_color(pre_bg)}; color: {css_color(pre_fg)}; padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 0.84rem; }}
.md code {{ background: {css_color(code_bg)}; padding: 2px 6px; border-radius: 4px; font-size: 0.9em; }}
.md pre code {{ background: transparent; padding: 0; color: inherit; }}
.md table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 0.92rem; }}
.md th, .md td {{ border: 1px solid {css_color(mid)}; padding: 8px 10px; text-align: left; vertical-align: top; }}
.md th {{ background: {css_color(alt)}; }}
details {{ margin: 10px 0; border: 1px solid {css_color(mid)}; border-radius: 8px; background: {css_color(alt)}; }}
details.sub {{ margin-left: 6px; background: {css_color(base)}; }}
details.genes-block {{ background: {css_color(base)}; }}
summary {{ padding: 10px 12px; cursor: pointer; font-weight: 600; background: {css_color(summary_bg)};
  border-radius: 7px 7px 0 0; list-style: none; }}
details[open] > summary {{ border-bottom: 1px solid {css_color(mid)}; border-radius: 7px 7px 0 0; }}
.details-body {{ padding: 12px 14px 14px; }}
.chips {{ margin: 8px 0; }}
.chip {{ display: inline-block; background: {css_color(chip_bg)}; color: {css_color(chip_fg)}; padding: 4px 11px; border-radius: 999px;
  font-size: 0.82rem; margin: 2px 6px 2px 0; border: 1px solid {css_color(mid)}; }}
dl.genes dt {{ font-weight: 600; color: {css_color(text)}; margin-top: 10px; }}
dl.genes dd {{ margin: 4px 0 8px 1rem; color: {css_color(muted)}; font-size: 0.88rem; line-height: 1.45; }}
.proposed {{ font-size: 1.06rem; font-weight: 600; color: {css_color(proposed_fg)}; margin: 10px 0; padding: 8px 12px;
  background: {css_color(proposed_bg)}; border-radius: 8px; border: 1px solid {css_color(mid)}; }}
figure {{ margin: 14px 0; text-align: center; }}
figure img {{ max-width: 100%; height: auto; border-radius: 8px; border: 1px solid {css_color(mid)}; }}
</style>
"""


def result_view_empty_html(message: str, palette: QPalette | None = None) -> str:
    pal = palette if palette is not None else _active_palette()
    window = pal.color(QPalette.ColorRole.Window)
    muted = _muted_text(pal)
    text = html_module.escape(message)
    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8">'
        "<style>"
        "body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;"
        f"line-height:1.55;background:{css_color(window)};margin:0;"
        f"padding:20px 24px 40px;color:{css_color(muted)};}}"
        f"</style></head><body><p>{text}</p></body></html>"
    )
