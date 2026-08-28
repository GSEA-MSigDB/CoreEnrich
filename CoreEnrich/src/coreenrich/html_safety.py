"""Small allow-list sanitizer for model-generated Markdown fragments."""

from __future__ import annotations

import html
import re
from html.parser import HTMLParser
from urllib.parse import urlsplit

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
