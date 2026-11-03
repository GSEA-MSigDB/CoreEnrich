"""Small allow-list sanitizer for model-generated Markdown fragments."""

from __future__ import annotations

import html
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

_ALLOWED_TAGS = frozenset(
    {
        "a",
        "b",
        "blockquote",
        "br",
        "code",
        "del",
        "div",
        "em",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "hr",
        "i",
        "li",
        "ol",
        "p",
        "pre",
        "span",
        "strong",
        "sub",
        "sup",
        "table",
        "tbody",
        "td",
        "th",
        "thead",
        "tr",
        "ul",
    }
)
_VOID_TAGS = frozenset({"br", "hr"})
_SAFE_CLASS_RE = re.compile(r"^(?:codehilite|language-[A-Za-z0-9_+.-]+)$")
_CONTROL_RE = re.compile(r"[\x00-\x20\x7f]")


def is_safe_external_url(value: str) -> bool:
    """Allow only explicit HTTP(S) links; reject local and executable schemes."""
    candidate = str(value or "").strip()
    if not candidate or _CONTROL_RE.search(candidate):
        return False
    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return False
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def _safe_fragment_href(value: str) -> str | None:
    candidate = str(value or "").strip()
    if candidate.startswith("#") and not _CONTROL_RE.search(candidate):
        return candidate
    if is_safe_external_url(candidate):
        return candidate
    return None


class _MarkdownSanitizer(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.output: list[str] = []
        self._skip_end: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag not in _ALLOWED_TAGS:
            return
        clean_attrs: list[tuple[str, str]] = []
        attr_map = {str(key).lower(): value or "" for key, value in attrs}
        if tag == "a":
            href = _safe_fragment_href(attr_map.get("href", ""))
            if not href:
                self._skip_end.append("a")
                return
            clean_attrs.append(("href", href))
            if is_safe_external_url(href):
                clean_attrs.append(("rel", "noopener noreferrer"))
            title = attr_map.get("title", "")
            if title:
                clean_attrs.append(("title", title[:500]))
        elif tag in {"code", "div", "span"}:
            class_name = attr_map.get("class", "")
            if _SAFE_CLASS_RE.fullmatch(class_name):
                clean_attrs.append(("class", class_name))
        elif tag in {"td", "th"}:
            for key in ("colspan", "rowspan"):
                value = attr_map.get(key, "")
                if value.isdigit() and 1 <= int(value) <= 100:
                    clean_attrs.append((key, value))
        rendered_attrs = "".join(
            f' {key}="{html.escape(value, quote=True)}"'
            for key, value in clean_attrs
        )
        self.output.append(f"<{tag}{rendered_attrs}>")

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self._skip_end and self._skip_end[-1] == tag:
            self._skip_end.pop()
            return
        if tag in _ALLOWED_TAGS and tag not in _VOID_TAGS:
            self.output.append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        self.output.append(html.escape(data, quote=False))

    def handle_entityref(self, name: str) -> None:
        self.output.append(f"&amp;{html.escape(name)};")

    def handle_charref(self, name: str) -> None:
        self.output.append(f"&amp;#{html.escape(name)};")


def sanitize_markdown_html(fragment: str) -> str:
    """Strip executable markup, active resources, and unsafe links."""
    parser = _MarkdownSanitizer()
    try:
        parser.feed(str(fragment or ""))
        parser.close()
    except Exception:
        return html.escape(str(fragment or ""))
    return "".join(parser.output)


_RESOURCE_ATTRS = frozenset(
    {"src", "srcset", "poster", "background", "action", "formaction", "href"}
)
_CSS_URL_RE = re.compile(
    r"url\(\s*(?P<quote>['\"]?)(?P<target>.*?)(?P=quote)\s*\)",
    re.IGNORECASE | re.DOTALL,
)
_CSS_IMPORT_RE = re.compile(
    r"""@import\s+(?:url\(\s*)?(['"])(?P<target>.*?)\1""",
    re.IGNORECASE | re.DOTALL,
)


def _path_inside_directory(path: Path, directory: Path) -> bool:
    try:
        resolved = path.resolve(strict=True)
        resolved.relative_to(directory.resolve(strict=True))
    except (OSError, ValueError):
        return False
    return resolved.is_file()


def _file_url_path(candidate: str) -> Path | None:
    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return None
    if parsed.scheme.lower() != "file":
        return None
    path_text = url2pathname(parsed.path)
    if parsed.netloc and path_text.startswith("\\"):
        path_text = f"\\\\{parsed.netloc}{path_text}"
    return Path(path_text)


def report_resource_allowed(value: str, report_dir: Path | None = None) -> bool:
    """Allow http(s), fragments, relative resources, and in-report files.

    QTextBrowser fetches absolute ``file:`` images even when the document
    base is ``about:blank``. Those URLs are kept only when they resolve to a
    regular file inside ``report_dir``.
    """
    candidate = str(value or "").strip()
    if not candidate or _CONTROL_RE.search(candidate):
        return False
    if candidate.startswith("#"):
        return True
    local_path: Path | None = None
    if candidate.startswith(("//", "/", "\\")):
        local_path = Path(candidate)
    elif len(candidate) >= 3 and candidate[0].isalpha() and candidate[1] == ":":
        local_path = Path(candidate)
    else:
        try:
            parsed = urlsplit(candidate)
        except ValueError:
            return False
        if parsed.scheme:
            if parsed.scheme.lower() == "file":
                local_path = _file_url_path(candidate)
            else:
                return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)
        else:
            return ".." not in Path(candidate).parts
    if report_dir is None or local_path is None:
        return False
    return _path_inside_directory(local_path, report_dir)


def _srcset_allowed(value: str, report_dir: Path | None = None) -> bool:
    for part in str(value or "").split(","):
        token = part.strip()
        if not token:
            continue
        if not report_resource_allowed(token.split()[0], report_dir):
            return False
    return True


def _neutralize_css_urls(css: str, report_dir: Path | None = None) -> str:
    def replace_url(match: re.Match[str]) -> str:
        if report_resource_allowed(match.group("target"), report_dir):
            return match.group(0)
        return "none"

    def replace_import(match: re.Match[str]) -> str:
        if report_resource_allowed(match.group("target"), report_dir):
            return match.group(0)
        return "/* import removed */"

    return _CSS_IMPORT_RE.sub(replace_import, _CSS_URL_RE.sub(replace_url, css))


class _ReportResourceNeutralizer(HTMLParser):
    """Drop local resource URLs while keeping the report document intact."""

    def __init__(self, report_dir: Path | None = None) -> None:
        super().__init__(convert_charrefs=False)
        self.output: list[str] = []
        self._style_depth = 0
        self._report_dir = report_dir

    def handle_decl(self, decl: str) -> None:
        self.output.append(f"<!{decl}>")

    def handle_comment(self, data: str) -> None:
        self.output.append(f"<!--{data}-->")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "style":
            self._style_depth += 1
        self.output.append(self._render(tag, attrs, empty=False))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.output.append(self._render(tag, attrs, empty=True))

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "style" and self._style_depth:
            self._style_depth -= 1
        self.output.append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        if self._style_depth:
            data = _neutralize_css_urls(data, self._report_dir)
        self.output.append(data)

    def handle_entityref(self, name: str) -> None:
        self.output.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self.output.append(f"&#{name};")

    def _render(
        self, tag: str, attrs: list[tuple[str, str | None]], *, empty: bool
    ) -> str:
        pieces = [f"<{tag}"]
        for key, value in attrs:
            if value is None:
                pieces.append(f" {key}")
                continue
            name = key.lower()
            rendered = (
                _neutralize_css_urls(value, self._report_dir)
                if name == "style"
                else value
            )
            if name in _RESOURCE_ATTRS:
                allowed = (
                    _srcset_allowed(rendered, self._report_dir)
                    if name == "srcset"
                    else report_resource_allowed(rendered, self._report_dir)
                )
                if not allowed:
                    continue
            pieces.append(f' {key}="{html.escape(rendered, quote=True)}"')
        pieces.append(" />" if empty else ">")
        return "".join(pieces)


def neutralize_local_report_resources(
    document: str, report_dir: Path | None = None
) -> str:
    """Remove resource URLs that are not safe to load with the report."""
    parser = _ReportResourceNeutralizer(report_dir)
    try:
        parser.feed(str(document or ""))
        parser.close()
    except Exception:
        return _CSS_URL_RE.sub(
            "none",
            re.sub(r"(?i)\b(?:src|href|data)\s*=\s*['\"]file:[^'\"]*['\"]", "", document or ""),
        )
    return "".join(parser.output)
