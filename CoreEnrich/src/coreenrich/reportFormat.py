"""Report rendering helpers: convert analysis output into HTML using Jinja2.

Contains a cached Jinja2 environment, Markdown formatting, and an HTML
template used to generate the final report pages.
"""

import re

import markdown2
from jinja2 import Environment, select_autoescape
from markupsafe import Markup

# Pre-compiled regex patterns for performance
_BOXED_PATTERN = re.compile(r"\\boxed{(.*?)}", flags=re.DOTALL)
_LIST_PATTERN = re.compile(r"(\d+\.\s+[^\n]+)\n\n(?=\d+\.\s+)")

# HTML template for report generation
_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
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
    </style>
</head>
<body>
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


def format_text(text):
    """Formats Markdown and handles the special \\boxed{} case."""
    if not text:
        return ""

    # Handle boxed content
    text = _BOXED_PATTERN.sub(r'<div class="boxed">\1</div>', text)
    # Fix list spacing
    text = _LIST_PATTERN.sub(r"\1<br>\n", text)

    # Render Markdown
    html_output = markdown2.markdown(
        text, extras=["fenced-code-blocks", "tables", "strike", "tasklist"]
    )

    return Markup(html_output)


def get_jinja_environment():
    """Get or create the cached Jinja2 environment for report generation."""
    global _JINJA_ENV
    if _JINJA_ENV is None:
        _JINJA_ENV = Environment(autoescape=select_autoescape(["html", "xml"]))
        _JINJA_ENV.filters["fmt"] = format_text
    return _JINJA_ENV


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
    env = get_jinja_environment()
    template = env.from_string(_HTML_TEMPLATE)
    return template.render(data=combined_data)
