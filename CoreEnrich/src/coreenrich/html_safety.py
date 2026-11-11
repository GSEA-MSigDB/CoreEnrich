"""Small allow-list sanitizer for model-generated Markdown fragments."""

from __future__ import annotations

import html
import ipaddress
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


def _public_http_host(netloc: str) -> bool:
    """Reject loopback, link-local, and private addresses in report links."""
    host = str(netloc or "").rsplit("@", 1)[-1].strip().lower()
    if host.startswith("["):
        end = host.find("]")
        host = host[1:end] if end > 1 else ""
    else:
        host = host.split(":", 1)[0]
    if not host or host == "localhost" or host.endswith(".localhost"):
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return True
    return bool(address.is_global)


def is_safe_external_url(value: str) -> bool:
    """Allow only public HTTP(S) links; reject local and executable schemes."""
    candidate = str(value or "").strip()
    if not candidate or _CONTROL_RE.search(candidate):
        return False
    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return False
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return False
    return _public_http_host(parsed.netloc)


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


def _resource_candidate(value: str) -> str:
    """Decode entities before a resource decision.

    HTMLParser splits character references out of raw text when they are not
    converted first, so ``&#102;ile:`` must be decoded before the scheme check.
    """
    return html.unescape(str(value or "")).strip()


def report_resource_allowed(value: str, report_dir: Path | None = None) -> bool:
    """Allow http(s), fragments, relative resources, and in-report files.

    QTextBrowser fetches absolute ``file:`` images even when the document
    base is ``about:blank``. Those URLs are kept only when they resolve to a
    regular file inside ``report_dir``.
    """
    candidate = _resource_candidate(value)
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


def report_link_allowed(value: str) -> bool:
    """Allow in-page fragments and explicit http(s) links."""
    candidate = _resource_candidate(value)
    if not candidate or _CONTROL_RE.search(candidate):
        return False
    if candidate.startswith("#"):
        return True
    return is_safe_external_url(candidate)


def report_image_allowed(value: str, report_dir: Path | None = None) -> bool:
    """Allow an image only when it is a real file inside ``report_dir``."""
    candidate = _resource_candidate(value)
    if report_dir is None or not candidate or _CONTROL_RE.search(candidate):
        return False
    if is_safe_external_url(candidate) or candidate.startswith("#"):
        return False
    local: Path | None
    if candidate.startswith(("//", "/", "\\")) or (
        len(candidate) >= 3 and candidate[0].isalpha() and candidate[1] == ":"
    ):
        local = Path(candidate)
    else:
        try:
            parsed = urlsplit(candidate)
        except ValueError:
            return False
        if parsed.scheme:
            if parsed.scheme.lower() != "file":
                return False
            local = _file_url_path(candidate)
        else:
            if ".." in Path(candidate).parts:
                return False
            local = Path(report_dir) / candidate
    if local is None:
        return False
    return _path_inside_directory(local, report_dir)


def _neutralize_css_urls(css: str, report_dir: Path | None = None) -> str:
    def replace_url(match: re.Match[str]) -> str:
        if report_image_allowed(match.group("target"), report_dir):
            return match.group(0)
        return "none"

    def replace_import(match: re.Match[str]) -> str:
        if report_image_allowed(match.group("target"), report_dir):
            return match.group(0)
        return "/* import removed */"

    cleaned = _CSS_IMPORT_RE.sub(replace_import, _CSS_URL_RE.sub(replace_url, css))
    cleaned = re.sub(r"(?i)expression\s*\(", "blocked(", cleaned)
    cleaned = re.sub(r"(?i)(?:javascript|vbscript)\s*:", "blocked:", cleaned)
    return cleaned


def _escape_style_text(data: str) -> str:
    """Escape style text without changing child selectors.

    A style element is raw text, so ``>`` must stay a child combinator.
    ``<`` is escaped so the serialized style cannot be closed early.
    """
    return data.replace("<", "&lt;")


_REPORT_TAGS = frozenset(
    {
        "a",
        "b",
        "blockquote",
        "body",
        "br",
        "code",
        "dd",
        "details",
        "div",
        "dl",
        "dt",
        "em",
        "figcaption",
        "figure",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "head",
        "hr",
        "html",
        "i",
        "img",
        "li",
        "ol",
        "p",
        "pre",
        "span",
        "strong",
        "style",
        "sub",
        "summary",
        "sup",
        "table",
        "tbody",
        "td",
        "th",
        "thead",
        "title",
        "tr",
        "ul",
    }
)
_SKIP_WITH_CONTENT = frozenset(
    {
        "applet",
        "audio",
        "button",
        "embed",
        "form",
        "frame",
        "frameset",
        "iframe",
        "math",
        "noembed",
        "noscript",
        "object",
        "script",
        "select",
        "svg",
        "template",
        "textarea",
        "video",
    }
)
_DROP_VOID = frozenset({"base", "input", "link", "meta", "param", "source", "track"})
_CLASS_TOKEN_RE = re.compile(r"^[A-Za-z0-9_+.-]+$")
_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]*$")
_ROLE_RE = re.compile(r"^[a-z][a-z-]*$")


class _ReportDocumentSanitizer(HTMLParser):
    """Keep report structure and drop active markup and remote images."""

    def __init__(self, report_dir: Path | None = None) -> None:
        super().__init__(convert_charrefs=True)
        self.output: list[str] = []
        self._style_depth = 0
        self._skip_stack: list[str] = []
        self._report_dir = report_dir

    def handle_decl(self, decl: str) -> None:
        if self._skip_stack:
            return
        if decl.lower().startswith("doctype"):
            self.output.append(f"<!{decl}>")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._start(tag, attrs, empty=False)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._start(tag, attrs, empty=True)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self._skip_stack:
            if tag == self._skip_stack[-1]:
                self._skip_stack.pop()
            return
        if tag == "style" and self._style_depth:
            self._style_depth -= 1
            self.output.append("</style>")
            return
        if (
            tag in _REPORT_TAGS
            and tag not in _VOID_TAGS
            and tag not in _DROP_VOID
            and tag != "img"
        ):
            self.output.append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        if self._skip_stack:
            return
        if self._style_depth:
            self.output.append(
                _escape_style_text(_neutralize_css_urls(data, self._report_dir))
            )
            return
        self.output.append(html.escape(data, quote=False))

    def _start(
        self, tag: str, attrs: list[tuple[str, str | None]], *, empty: bool
    ) -> None:
        tag = tag.lower()
        if self._skip_stack:
            return
        if tag in _SKIP_WITH_CONTENT and not empty:
            self._skip_stack.append(tag)
            return
        if tag in _SKIP_WITH_CONTENT or tag in _DROP_VOID or tag not in _REPORT_TAGS:
            return
        rendered = self._render(
            tag, attrs, empty=empty or tag in _VOID_TAGS or tag == "img"
        )
        if rendered is None:
            return
        if tag == "style":
            self._style_depth += 1
        self.output.append(rendered)

    def _render(
        self, tag: str, attrs: list[tuple[str, str | None]], *, empty: bool
    ) -> str | None:
        attr_map = {str(key).lower(): value for key, value in attrs}
        if tag == "img" and not report_image_allowed(
            attr_map.get("src") or "", self._report_dir
        ):
            return None
        pieces = [f"<{tag}"]
        for key, value in attrs:
            name = str(key).lower()
            if name.startswith("on") or (
                name in _RESOURCE_ATTRS and name not in {"href", "src"}
            ):
                continue
            rendered = self._clean_attr(tag, name, value)
            if rendered is None:
                continue
            if rendered == "":
                pieces.append(f" {name}")
                continue
            pieces.append(f' {name}="{html.escape(rendered, quote=True)}"')
        pieces.append(" />" if empty else ">")
        return "".join(pieces)

    def _clean_attr(self, tag: str, name: str, value: str | None) -> str | None:
        if name in {"open"} and tag == "details":
            return ""
        if value is None:
            return None
        if name == "class":
            tokens = [
                token
                for token in value.split()
                if _CLASS_TOKEN_RE.fullmatch(token) and ".." not in token
            ]
            if tokens:
                return " ".join(tokens)
            return None
        if name == "id" and _ID_RE.fullmatch(value):
            return value
        if name == "role" and _ROLE_RE.fullmatch(value):
            return value
        if name == "title":
            return value[:500]
        if name == "alt" and tag == "img":
            return value[:500]
        if name == "href" and tag == "a" and report_link_allowed(value):
            return _resource_candidate(value)
        if name == "src" and tag == "img" and report_image_allowed(
            value, self._report_dir
        ):
            return _resource_candidate(value)
        if tag in {"td", "th"} and name in {"colspan", "rowspan"}:
            if value.isdigit() and 1 <= int(value) <= 100:
                return value
        if name == "style":
            return _neutralize_css_urls(value, self._report_dir)
        return None


def neutralize_local_report_resources(
    document: str, report_dir: Path | None = None
) -> str:
    """Sanitize a report document before the results viewer displays it.

    Structural report tags are kept. Script, event handlers, and images that
    are not files inside ``report_dir`` are removed. Character references are
    decoded before those checks.
    """
    parser = _ReportDocumentSanitizer(report_dir)
    try:
        parser.feed(str(document or ""))
        parser.close()
    except Exception:
        return html.escape(str(document or ""), quote=False)
    return "".join(parser.output)
