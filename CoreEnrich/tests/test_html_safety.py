from pathlib import Path

import pytest

from coreenrich.html_safety import (
    is_safe_external_url,
    neutralize_local_report_resources,
    report_resource_allowed,
    sanitize_markdown_html,
)


def test_external_url_policy_allows_only_explicit_http_s():
    assert is_safe_external_url("https://example.org/report") is True
    assert is_safe_external_url("http://example.org/report") is True
    assert is_safe_external_url("javascript:alert(1)") is False
    assert is_safe_external_url("data:text/html,boom") is False
    assert is_safe_external_url("file:///etc/passwd") is False
    assert is_safe_external_url("//example.org/report") is False
    assert is_safe_external_url("https:\n//example.org") is False
    assert is_safe_external_url("http://127.0.0.1/") is False
    assert is_safe_external_url("http://169.254.169.254/") is False
    assert is_safe_external_url("http://[::1]/") is False
    assert is_safe_external_url("http://10.0.0.1/") is False
    assert is_safe_external_url("http://localhost/report") is False


def test_markdown_html_sanitizer_drops_active_content_and_unsafe_attributes():
    rendered = sanitize_markdown_html(
        '<script>alert("x")</script>'
        '<img src="https://attacker.invalid/pixel">'
        '<a href="javascript:alert(1)" onclick="alert(2)">bad</a>'
        '<p style="background:url(https://attacker.invalid)">safe text</p>'
    )
    assert "<script" not in rendered
    assert "<img" not in rendered
    assert "javascript:" not in rendered
    assert "onclick" not in rendered
    assert "style=" not in rendered
    assert "safe text" in rendered
    assert "<a" not in rendered
    assert "bad" in rendered


def test_markdown_html_sanitizer_keeps_safe_link_and_formatting():
    rendered = sanitize_markdown_html(
        '<h2>Finding</h2><p><strong>Read</strong> '
        '<a href="https://example.org/a?q=1" title="Source">source</a></p>'
    )
    assert "<h2>Finding</h2>" in rendered
    assert "<strong>Read</strong>" in rendered
    assert 'href="https://example.org/a?q=1"' in rendered
    assert 'rel="noopener noreferrer"' in rendered


def test_gui_markdown_path_escapes_raw_html_and_blocks_javascript_links():
    from coreenrich.gui_report import _md_to_html

    rendered = _md_to_html(
        '<img src="https://attacker.invalid/pixel" onerror="alert(1)">\n\n'
        "[unsafe](javascript:alert(1))\n\n"
        "[safe](https://example.org)"
    )
    assert "<img" not in rendered
    assert "javascript:" not in rendered
    assert 'href="https://example.org"' in rendered


def test_saved_report_markdown_blocks_active_resources_and_unsafe_links():
    from coreenrich.reportFormat import format_text

    rendered = str(
        format_text(
            "![tracking](https://attacker.invalid/pixel)\n\n"
            "[unsafe](javascript:alert(1))\n\n"
            "[source](https://example.org/source)"
        )
    )
    assert "<img" not in rendered
    assert "javascript:" not in rendered
    assert 'href="https://example.org/source"' in rendered


def test_gui_report_image_cannot_read_outside_report_directory(tmp_path: Path):
    from coreenrich.gui_report import _network_image_html

    report_root = tmp_path / "report"
    report_root.mkdir()
    outside = tmp_path / "private.png"
    outside.write_bytes(b"not-an-image")

    rendered = _network_image_html(str(outside), report_root)

    assert "blocked" in rendered
    assert "file:" not in rendered
    assert str(outside) not in rendered


def test_gui_result_reader_rejects_oversized_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from coreenrich import lea_gui

    result = tmp_path / "large.json"
    result.write_bytes(b"12345")
    monkeypatch.setattr(lea_gui, "_RESULT_FILE_MAX_BYTES", 4)

    with pytest.raises(ValueError, match="display limit"):
        lea_gui._read_result_text(result)


def _complete_report_html() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Analysis Results</title>
</head>
<body>
    <details class="summary-box" open>
        <summary>Results summary</summary>
        <div class="summary-box-body">
            <h3>Overall Themes</h3>
            <div>immune signaling</div>
        </div>
    </details>
    <details class="cluster">
        <summary>Cluster Cluster_0</summary>
        <div class="content">
            <details><summary>Prompt</summary><div class="content">full prompt</div></details>
            <details open><summary>Response</summary><div class="content">full response</div></details>
        </div>
    </details>
</body>
</html>
"""


def test_saved_html_report_path_prefers_on_disk_html(tmp_path: Path):
    from coreenrich.lea_gui import _saved_html_report_path

    html_path = tmp_path / "LEA_Cluster_Analysis.html"
    json_path = tmp_path / "LEA_Cluster_Analysis.json"
    html_path.write_text(_complete_report_html(), encoding="utf-8")
    json_path.write_text('{"themes": "from json", "analysis": {}}', encoding="utf-8")

    assert _saved_html_report_path(html_path) == html_path
    assert _saved_html_report_path(json_path) == html_path


def test_result_viewer_shows_complete_html_not_json_reconstruction(tmp_path: Path):
    from PySide6.QtWidgets import QApplication, QTextBrowser

    from coreenrich.lea_gui import _load_path_into_result_view

    app = QApplication.instance()
    if app is None:
        app = QApplication([])

    html_path = tmp_path / "LEA_Cluster_Analysis.html"
    json_path = tmp_path / "LEA_Cluster_Analysis.json"
    html_path.write_text(_complete_report_html(), encoding="utf-8")
    json_path.write_text(
        '{"themes": "json-only theme", "analysis": {"Cluster_0": {"summary": "json summary"}}}',
        encoding="utf-8",
    )

    browser = QTextBrowser()
    assert _load_path_into_result_view(browser, str(html_path)) is True
    shown = browser.toHtml() + browser.toPlainText()
    assert "Results summary" in shown
    assert "full prompt" in shown
    assert "full response" in shown
    assert "Structured view of analysis JSON" not in shown
    assert "json-only theme" not in shown

    json_browser = QTextBrowser()
    assert _load_path_into_result_view(json_browser, str(json_path)) is True
    json_shown = json_browser.toHtml() + json_browser.toPlainText()
    assert "Results summary" in json_shown
    assert "Structured view of analysis JSON" not in json_shown


def test_saved_report_html_drops_local_resource_urls():
    document = """<!DOCTYPE html>
<html><head><style>body{background:url("file:///tmp/secret.png")}</style></head>
<body>
<a href="https://example.org/report">source</a>
<img src="file:///tmp/secret.png">
<img src="https://example.org/plot.png">
<img src="plot.png">
<img src="C:/secret.png">
</body></html>"""
    cleaned = neutralize_local_report_resources(document)
    assert "file:" not in cleaned.lower()
    assert "C:/secret.png" not in cleaned
    assert "https://example.org/report" in cleaned
    assert "https://example.org/plot.png" not in cleaned
    assert "plot.png" not in cleaned
    assert "source" in cleaned
    assert "<style>" in cleaned
    assert "none" in cleaned


def test_report_keeps_file_images_inside_its_directory(tmp_path: Path):
    report_dir = tmp_path / "report"
    report_dir.mkdir()
    image = report_dir / "network.png"
    image.write_bytes(b"\x89PNG\r\n")
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside = outside_dir / "secret.png"
    outside.write_bytes(b"secret")
    document = f'<img src="{image.as_uri()}"><img src="{outside.as_uri()}">'
    cleaned = neutralize_local_report_resources(document, report_dir=report_dir)
    assert "network.png" in cleaned
    assert "secret.png" not in cleaned


def test_report_viewer_strips_active_markup_and_encoded_file_urls():
    encoded = "&#102;ile:///C:/Windows/win.ini"
    document = (
        "<div onerror=\"alert(1)\">visible</div>"
        "<script>alert(1)</script>"
        f"<style>body{{background:url({encoded})}}</style>"
        f'<img src="{encoded}">'
        "<p>after</p>"
    )
    cleaned = neutralize_local_report_resources(document)
    assert "onerror" not in cleaned.lower()
    assert "<script" not in cleaned.lower()
    assert "alert" not in cleaned.lower()
    assert "file:" not in cleaned.lower()
    assert "win.ini" not in cleaned.lower()
    assert "visible" in cleaned
    assert "after" in cleaned
    assert report_resource_allowed(encoded) is False
    nested = neutralize_local_report_resources(
        "<script></div>alert(1)</script><p>kept</p>"
    )
    assert "alert" not in nested.lower()
    assert "kept" in nested


def test_report_style_keeps_child_combinators():
    cleaned = neutralize_local_report_resources(
        "<style>details.summary-box > summary { color: #222; }</style>"
        "<p>visible</p>"
    )
    assert "details.summary-box > summary" in cleaned
    assert "&gt;" not in cleaned
    assert "visible" in cleaned


def test_report_sanitizer_escapes_when_parsing_fails(monkeypatch):
    monkeypatch.setattr(
        "coreenrich.html_safety.HTMLParser.feed",
        lambda self, data: (_ for _ in ()).throw(ValueError("parser failed")),
    )
    cleaned = neutralize_local_report_resources("<script>alert(1)</script>")
    assert "<script" not in cleaned
    assert "&lt;script&gt;" in cleaned
