"""Report rendering helpers: convert analysis output into HTML using Jinja2.

Contains a cached Jinja2 environment, Markdown formatting, and an HTML
template used to generate the final report pages.
"""

import html as html_lib
import re

try:
    import markdown2
except ImportError:
    markdown2 = None
try:
    from jinja2 import Environment, select_autoescape
    from markupsafe import Markup
except ImportError:
    Environment = None
    select_autoescape = None
    Markup = None

from coreenrich.html_safety import sanitize_markdown_html

# Pre-compiled regex patterns for performance
_LIST_PATTERN = re.compile(r"(\d+\.\s+[^\n]+)\n\n(?=\d+\.\s+)")

# HTML template for report generation
_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    {% if data.generation_id %}
    <meta name="coreenrich-generation-id" content="{{ data.generation_id }}">
    {% endif %}
    <title>Analysis Results</title>
    <style>
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            margin: 20px;
            line-height: 1.6;
            color: #333;
            background: #fafafa;
        }
        .boxed {
            border: 1px solid #333;
            padding: 8px 12px;
            margin: 5px 0;
            display: inline-block;
            background: #f5f5f5;
            border-radius: 4px;
        }
        .cluster {
            border: 1px solid #ddd;
            padding: 15px;
            margin-bottom: 20px;
            border-radius: 6px;
            background: white;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
        }
        /* Top-level "Results summary" uses <details> so the overview can be collapsed */
        details.summary-box {
            background: linear-gradient(135deg, #f9f9f9 0%, #fff 100%);
            border: 2px solid #444;
            margin-bottom: 30px;
            border-radius: 6px;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
            list-style: none;
        }
        details.summary-box > summary {
            padding: 16px 20px 12px;
            cursor: pointer;
            color: #222;
            font-size: 1.2rem;
            font-weight: 600;
            user-select: none;
        }
        details.summary-box[open] > summary {
            border-bottom: 1px solid #e0e0e0;
        }
        .summary-box-body {
            padding: 0 20px 20px 20px;
        }
        .summary-box-body h3 {
            color: #444;
            border-bottom: 2px solid #ddd;
            padding-bottom: 8px;
        }
        details {
            margin: 10px 0;
            border: 1px solid #eee;
            border-radius: 4px;
            background: white;
        }
        details[open] {
            background: #fafafa;
        }
        summary {
            padding: 12px;
            cursor: pointer;
            background: #f1f1f1;
            font-weight: 600;
            user-select: none;
        }
        summary:hover {
            background: #e8e8e8;
        }
        .content {
            padding: 15px;
            line-height: 1.7;
        }
        .subcluster {
            margin-left: 20px;
            border-left: 3px solid #ccc;
            padding-left: 10px;
            margin-bottom: 15px;
        }
        .subcluster strong {
            color: #555;
        }
        h4 {
            margin: 0 0 10px 0;
            color: #333;
        }
        .run-status-banner {
            border: 2px solid #9a6700;
            background: #fff8c5;
            color: #5d3a00;
            padding: 14px 18px;
            margin-bottom: 20px;
            border-radius: 6px;
        }
        .run-status-banner h2 {
            margin: 0 0 6px 0;
            font-size: 1.1rem;
        }
        .run-status-banner p {
            margin: 0;
        }
        .provenance {
            margin-bottom: 20px;
        }
        .provenance dl {
            display: grid;
            grid-template-columns: minmax(150px, 220px) 1fr;
            gap: 6px 14px;
        }
        .provenance dt {
            font-weight: 600;
        }
        .provenance dd {
            margin: 0;
            overflow-wrap: anywhere;
        }
        .provenance code {
            font-size: 0.85rem;
        }
    </style>
</head>
<body>
    {% if data.run_status == "partial" %}
    <div class="run-status-banner" role="alert">
        <h2>Partial analysis — review before use</h2>
        <p>One or more model responses were empty or truncated. This report was preserved for diagnosis, but it is not a complete successful result.</p>
    </div>
    {% endif %}
    {% if data.provenance %}
    <details class="provenance">
        <summary>Run provenance</summary>
        <div class="content">
            <dl>
                <dt>CoreEnrich</dt>
                <dd>{{ data.provenance.coreenrich_version }}</dd>
                <dt>Python / platform</dt>
                <dd>{{ data.provenance.python }} / {{ data.provenance.platform }}</dd>
                <dt>Method</dt>
                <dd>{{ data.provenance.method }}</dd>
                <dt>Resolved organism</dt>
                <dd>{{ data.provenance.resolved_organism }}</dd>
                <dt>Run parameters SHA-256</dt>
                <dd><code>{{ data.provenance.run_params_sha256 or "legacy run" }}</code></dd>
                <dt>LLM calls</dt>
                <dd>{{ data.provenance.llm_calls }}</dd>
            </dl>
            {% if data.provenance.model_identity %}
            <h4>Model identity</h4>
            <dl>
                <dt>Backend</dt>
                <dd>{{ data.provenance.model_identity.backend }}</dd>
                <dt>Requested / exact</dt>
                <dd>{{ data.provenance.model_identity.requested }} / {{ data.provenance.model_identity.exact_model }}</dd>
                {% if data.provenance.model_identity.repo_id %}
                <dt>Repository</dt>
                <dd>{{ data.provenance.model_identity.repo_id }}</dd>
                <dt>Revision</dt>
                <dd><code>{{ data.provenance.model_identity.revision }}</code></dd>
                <dt>Model SHA-256</dt>
                <dd><code>{{ data.provenance.model_identity.sha256 }}</code></dd>
                {% endif %}
            </dl>
            {% endif %}
            {% if data.provenance.inputs %}
            <h4>Input identities</h4>
            <ul>
                {% for input in data.provenance.inputs %}
                <li><strong>{{ input.role }}</strong>: {{ input.path }} · {{ input.kind }} · {{ input.size }} bytes · <code>{{ input.sha256 }}</code></li>
                {% endfor %}
            </ul>
            {% endif %}
            {% if data.provenance.annotation %}
            <h4>External annotation</h4>
            <p>
                {{ data.provenance.annotation.service }}: {{ data.provenance.annotation.status }}
                {% if data.provenance.annotation.status != "skipped" %}
                — {{ data.provenance.annotation.annotated_genes }} gene{% if data.provenance.annotation.annotated_genes != 1 %}s{% endif %} annotated;
                {{ data.provenance.annotation.unavailable_genes }} gene{% if data.provenance.annotation.unavailable_genes != 1 %}s{% endif %} without annotations.
                {% endif %}
            </p>
            {% endif %}
            {% if data.provenance.network %}
            <h4>Gene network</h4>
            <p>
                {{ data.provenance.network.service }}: {{ data.provenance.network.status }}
                {% if data.provenance.network.persistence == "refreshed" %}
                — downloaded {{ data.provenance.network.fetched_at }}
                {% elif data.provenance.network.persistence == "retained" %}
                — previous file kept{% if data.provenance.network.fetched_at %} from {{ data.provenance.network.fetched_at }}{% endif %}
                {% endif %}
                {% if data.provenance.network.reason %}
                — {{ data.provenance.network.reason }}
                {% endif %}
                {% if data.provenance.network.sha256 %}
                — SHA-256 <code>{{ data.provenance.network.sha256 }}</code>
                {% endif %}
            </p>
            {% endif %}
            {% if data.provenance.finish_reasons %}
            <h4>Model completion reasons</h4>
            <p>{{ data.provenance.finish_reasons | join(", ") }}</p>
            {% endif %}
        </div>
    </details>
    {% endif %}
    <details class="summary-box" open>
        <summary>Results summary</summary>
        <div class="summary-box-body">
            <h3>Overall Themes</h3>
            <div>{{ data.themes | fmt }}</div>

            <h3>Cluster Summaries</h3>
            {% for key, cluster in data.analysis.items() %}
                <div style="margin-bottom: 15px;">
                    <h4>{{ key }}</h4>
                    {% if cluster.proposed_name %}
                        <p><strong>Name:</strong> {{ cluster.proposed_name }}</p>
                    {% endif %}
                    <div>{{ cluster.summary | fmt }}</div>
                </div>
            {% endfor %}
        </div>
    </details>

    {% for key, cluster in data.analysis.items() %}
        <details class="cluster">
            <summary>Cluster {{ key }}</summary>
            <div class="content">
                {% if cluster.subcluster_analyses %}
                <details>
                    <summary>Subcluster Analyses ({{ cluster.subcluster_analyses|length }})</summary>
                    <div class="content">
                        {% for sc_id, sc in cluster.subcluster_analyses.items() %}
                            <div class="subcluster">
                                <strong>{{ sc_id }} ({{ sc.gene_count }} genes)</strong>
                                <details><summary>Prompt</summary><div class="content">{{ sc.prompt | fmt }}</div></details>
                                <details><summary>Response</summary><div class="content">{{ sc.response | fmt }}</div></details>
                            </div>
                        {% endfor %}
                    </div>
                </details>
                {% endif %}

                {% set prompt_text = cluster.integration_prompt if cluster.integration_prompt else cluster.prompt %}
                {% set response_text = cluster.integration_response if cluster.integration_response else cluster.response %}

                <details>
                    <summary>Prompt</summary>
                    <div class="content">{{ prompt_text | fmt }}</div>
                </details>

                <details open>
                    <summary>Response</summary>
                    <div class="content">{{ response_text | fmt }}</div>
                </details>

                {% if cluster.self_assessment %}
                <details>
                    <summary>Self-Assessment</summary>
                    <div class="content">
                        <p><strong>Prompt:</strong></p>
                        <div>{{ cluster.self_assessment.prompt | fmt }}</div>
                        <p><strong>Response:</strong></p>
                        <div>{{ cluster.self_assessment.response | fmt }}</div>
                    </div>
                </details>
                {% endif %}
            </div>
        </details>
    {% endfor %}
</body>
</html>"""

# Cached Jinja2 environment for report generation
_JINJA_ENV = None


def _balanced_boxed_spans(text: str) -> list[tuple[int, int, str]]:
    """Return ``\\boxed{...}`` spans, including braces nested inside the box."""
    needle = r"\boxed{"
    spans: list[tuple[int, int, str]] = []
    start = 0
    while True:
        idx = text.find(needle, start)
        if idx < 0:
            break
        brace = idx + len(needle) - 1
        depth = 0
        end = None
        for pos in range(brace, len(text)):
            char = text[pos]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end = pos
                    break
        if end is None:
            break
        spans.append((idx, end + 1, text[brace + 1 : end]))
        start = end + 1
    return spans


def _plain_format_text(text: str) -> str:
    """Escape report text when Markdown libraries are not installed."""
    return html_lib.escape(str(text)).replace("\n", "<br>\n")


def format_text(text):
    """Formats Markdown and handles the special \\boxed{} case."""
    if not text:
        return ""
    if markdown2 is None:
        escaped = _plain_format_text(text)
        return Markup(escaped) if Markup is not None else escaped
    if Markup is None:
        return _plain_format_text(text)

    text = str(text)
    boxed_parts: list[str] = []
    pieces: list[str] = []
    cursor = 0
    for start, end, inner in _balanced_boxed_spans(text):
        pieces.append(text[cursor:start])
        boxed_parts.append(html_lib.escape(inner))
        pieces.append(f"@@COREBOXED{len(boxed_parts) - 1}@@")
        cursor = end
    pieces.append(text[cursor:])
    text = "".join(pieces)
    text = _LIST_PATTERN.sub(r"\1\n", text)

    html_output = markdown2.markdown(
        text,
        extras=["fenced-code-blocks", "tables", "strike", "tasklist"],
        safe_mode="escape",
    )
    for index, inner in enumerate(boxed_parts):
        html_output = html_output.replace(
            f"@@COREBOXED{index}@@", f'<div class="boxed">{inner}</div>'
        )

    return Markup(sanitize_markdown_html(html_output))


def get_jinja_environment():
    """Get or create the cached Jinja2 environment for report generation."""
    global _JINJA_ENV
    if _JINJA_ENV is None:
        _JINJA_ENV = Environment(autoescape=select_autoescape(["html", "xml"]))
        _JINJA_ENV.filters["fmt"] = format_text
    return _JINJA_ENV


def _plain_report(combined_data) -> str:
    """Readable HTML report that uses only the Python standard library."""
    data = combined_data or {}
    parts = [
        "<!DOCTYPE html>",
        "<html lang=\"en\"><head><meta charset=\"utf-8\">",
        "<title>Analysis Results</title></head><body>",
        "<h1>Results summary</h1>",
        "<h2>Overall themes</h2>",
        f"<div>{_plain_format_text(data.get('themes') or '')}</div>",
        "<h2>Cluster summaries</h2>",
    ]
    analysis = data.get("analysis") or {}
    if isinstance(analysis, dict):
        for key, cluster in analysis.items():
            cluster = cluster if isinstance(cluster, dict) else {}
            parts.append(f"<h3>{html_lib.escape(str(key))}</h3>")
            proposed = cluster.get("proposed_name") or ""
            if proposed:
                parts.append(f"<p><strong>Name:</strong> {html_lib.escape(str(proposed))}</p>")
            parts.append(f"<div>{_plain_format_text(cluster.get('summary') or '')}</div>")
            response = cluster.get("integration_response") or cluster.get("response") or ""
            parts.append("<h4>Response</h4>")
            parts.append(f"<div>{_plain_format_text(response)}</div>")
    parts.append("</body></html>")
    return "\n".join(parts)


def generate_report(combined_data):
    """
    Generate an HTML report from analysis results.

    Args:
        combined_data (dict): Dictionary containing analysis results with keys:
            - themes: Overall analysis themes
            - analysis: Dictionary of cluster analyses
            - pos_phen: Positive phenotype description
            - neg_phen: Negative phenotype description

    Returns:
        str: HTML report content
    """
    if Environment is None:
        return _plain_report(combined_data)
    env = get_jinja_environment()
    template = env.from_string(_HTML_TEMPLATE)
    return template.render(data=combined_data)
