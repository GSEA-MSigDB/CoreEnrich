"""HTML rendering for analysis reports shown in the results viewer."""

from __future__ import annotations

import html as html_module
from pathlib import Path

from PySide6.QtGui import QImageReader

from coreenrich.gui_style import report_viewer_styles, result_view_empty_html
from coreenrich.html_safety import sanitize_markdown_html

_RESULT_IMAGE_MAX_BYTES = 20 * 1024 * 1024
_RESULT_IMAGE_MAX_PIXELS = 40_000_000


def _report_viewer_styles() -> str:
    return report_viewer_styles()


def _md_to_html(text: str | None) -> str:
    if not text or not str(text).strip():
        return ""
    raw = str(text)
    try:
        import markdown2

        rendered = markdown2.markdown(
            html_module.escape(raw, quote=False),
            extras=["fenced-code-blocks", "tables", "break-on-newline"],
        )
        return sanitize_markdown_html(rendered)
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


def _network_image_html(path_val: str | None, report_root: Path) -> str:
    if not path_val or not str(path_val).strip():
        return ""
    blocked = (
        '<p class="meta">Network image was blocked because it is unavailable, '
        "unsafe, or outside the report directory.</p>"
    )
    try:
        root = Path(report_root).resolve(strict=True)
        supplied = Path(str(path_val).strip()).expanduser()
        candidate = supplied if supplied.is_absolute() else root / supplied
        image = candidate.resolve(strict=True)
        image.relative_to(root)
        if (
            not image.is_file()
            or image.suffix.lower() != ".png"
            or image.stat().st_size > _RESULT_IMAGE_MAX_BYTES
        ):
            return blocked
        reader = QImageReader(str(image))
        reader.setDecideFormatFromContent(True)
        size = reader.size()
        if (
            not size.isValid()
            or size.width() <= 0
            or size.height() <= 0
            or size.width() * size.height() > _RESULT_IMAGE_MAX_PIXELS
        ):
            return blocked
    except (OSError, ValueError):
        return blocked
    uri = image.as_uri()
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


def _analysis_cluster_html(
    cluster_key: str, block: object, *, report_root: Path
) -> str:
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
    parts.append(
        _network_image_html(block.get("network_image_path"), report_root)
    )
    parts.append(_string_field_sections(block, skip=skip_fields))
    parts.append(_self_assessment_html(block))
    parts.append(_subclusters_html(block.get("subclusters") or {}))
    parts.append("</div></details>")
    return "\n".join(parts)


def _json_results_to_html_document(data: dict, source_path: str) -> str:
    report_root = Path(source_path).resolve().parent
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
            body_parts.append(
                _analysis_cluster_html(
                    ck, analysis[ck], report_root=report_root
                )
            )
        body_parts.append("</div></details>")
    elif isinstance(analysis, dict):
        body_parts.append(
            '<p class="meta">No entries under <code>analysis</code>.</p>')
    body_parts.append("</div>")
    body = "\n".join(body_parts)
    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8">'
        + _report_viewer_styles()
        + "</head><body>"
        + body
        + "</body></html>"
    )


def _result_view_empty_html(message: str) -> str:
    return result_view_empty_html(message)


def _result_plain_text_document(text: str) -> str:
    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8">'
        + _report_viewer_styles()
        + '</head><body><div class="wrap"><pre class="md">'
        + html_module.escape(text)
        + "</pre></div></body></html>"
    )
