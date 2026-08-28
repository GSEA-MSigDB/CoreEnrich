from pathlib import Path

import pytest

from coreenrich.html_safety import is_safe_external_url, sanitize_markdown_html


def test_external_url_policy_allows_only_explicit_http_s():
    assert is_safe_external_url("https://example.org/report") is True
    assert is_safe_external_url("http://example.org/report") is True
    assert is_safe_external_url("javascript:alert(1)") is False
    assert is_safe_external_url("data:text/html,boom") is False
    assert is_safe_external_url("file:///etc/passwd") is False
    assert is_safe_external_url("//example.org/report") is False
    assert is_safe_external_url("https:\n//example.org") is False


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
    from coreenrich.lea_gui import _md_to_html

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
    from coreenrich.lea_gui import _network_image_html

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
