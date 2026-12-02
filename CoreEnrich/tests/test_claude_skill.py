"""Claude skill session: Claude writes interpretations, CoreEnrich renders them."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from coreenrich.claude_skill import (
    ensure_session_available,
    environment_adjustments,
    prepare_session,
    refresh_session,
    start_session,
    submit_session,
    write_gmt_file,
)
from coreenrich.reportFormat import _plain_format_text, _plain_report
from coreenrich.gsea_parse import parse_gmt_file
from coreenrich.promptTemplates import (
    generate_cluster_annotation_prompt,
    generate_cluster_prompt,
)
from coreenrich.workflow import InputValidationError

REPO = Path(__file__).resolve().parents[2]
PKG = Path(__file__).resolve().parents[1]
SRC = PKG / "src"
SKILL = REPO / ".claude" / "skills" / "coreenrich"
SCRIPT = SKILL / "scripts" / "coreenrich_skill.py"


def _params(tmp_path: Path, **overrides):
    zip_path = tmp_path / "input.zip"
    if not zip_path.exists():
        zip_path.write_bytes(b"placeholder")
    values = {
        "method": "lea",
        "model": "claude",
        "geneinfo": "none",
        "organism": "human",
        "self_assess": False,
        "pos_phen": "treated",
        "neg_phen": "control",
        "zip": str(zip_path),
        "gct": "",
        "seed": 42,
        "temp": 0.01,
        "nes_mode": "percentile",
        "nes_percentile": 15,
        "nes": 0.5,
        "pval": 0.05,
        "fdr": 0.25,
        "cluster_max": 100,
        "cluster_method": "jaccard",
        "lea_core": "intersection",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _lea_clusters():
    return {
        "Cluster_0": {
            "gene_sets": ["HALLMARK_A"],
            "gene_count": 2,
            "core_genes": {"TP53": "tumor suppressor", "MDM2": "regulates TP53"},
            "direction": 1,
        },
        "Cluster_1": {
            "gene_sets": ["HALLMARK_B"],
            "gene_count": 1,
            "core_genes": {"EGFR": "receptor tyrosine kinase"},
            "direction": -1,
        },
        "Cluster_2": {
            "gene_sets": [],
            "gene_count": 0,
            "core_genes": {},
            "direction": 0,
        },
    }


def _answer(session: dict, text: str) -> None:
    path = Path(session["output_dir"]) / "skill_task" / "response.md"
    path.write_text(text + "\n", encoding="utf-8")


def _submit(session: dict, text: str) -> dict:
    _answer(session, text)
    return submit_session(session["output_dir"])


def test_runtime_imports_summary_parsers_instead_of_redefining_them():
    source = (SRC / "coreenrich" / "runtime.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    defined = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "coreenrich.response_utils":
            imported.update(alias.name for alias in node.names)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defined.add(node.name)
    for name in ("extract_summary_from_response", "extract_proposed_name"):
        assert name in imported
        assert name not in defined


def test_skill_module_source_does_not_import_the_model_stack():
    source = (SRC / "coreenrich" / "claude_skill.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    banned = ("coreenrich.runtime", "llama_cpp", "PySide6", "coreenrich.lea_gui")
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not any(node.module == name or node.module.startswith(name + ".") for name in banned)
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not any(alias.name == name or alias.name.startswith(name + ".") for name in banned)


def test_importing_the_skill_module_does_not_load_a_model(tmp_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    env["MPLBACKEND"] = "Agg"
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, coreenrich.claude_skill; "
                "assert 'coreenrich.runtime' not in sys.modules; "
                "assert 'llama_cpp' not in sys.modules; "
                "assert 'PySide6' not in sys.modules"
            ),
        ],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_environment_adjustments_avoid_unavailable_services():
    params = SimpleNamespace(geneinfo="full", cluster_method="network", method="lea")
    notes = environment_adjustments(params, have_requests=False, have_igraph=False)
    assert params.geneinfo == "none"
    assert params.cluster_method == "jaccard"
    assert notes
    untouched = SimpleNamespace(geneinfo="full", cluster_method="network", method="lea")
    assert environment_adjustments(untouched, have_requests=True, have_igraph=True) == []
    assert untouched.geneinfo == "full"
    assert untouched.cluster_method == "network"


def test_plain_report_escapes_markup_without_jinja():
    html = _plain_report(
        {"themes": "THEME <script>alert(1)</script>", "analysis": {"Cluster_0": {"summary": "ok"}}}
    )
    assert "THEME" in html
    assert "<script>" not in html
    assert "&lt;script&gt;" in _plain_format_text("<script>")


def test_skill_bootstrap_splits_required_and_optional_packages():
    import importlib.util

    spec = importlib.util.spec_from_file_location("coreenrich_skill_launcher", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    prepare_modules = module.modules_for_command(["coreenrich_skill.py", "prepare"])
    assert "pandas" in prepare_modules
    assert "igraph" in prepare_modules
    assert "igraph" not in module.modules_for_command(["coreenrich_skill.py", "write-gmt"])
    assert module.modules_for_command(["coreenrich_skill.py", "--help"]) == ()
    requirements = (SCRIPT.parent / "requirements.txt").read_text(encoding="utf-8")
    assert "python-igraph" in requirements
    assert "--hash=sha256:" in requirements
    assert "llama" not in requirements.lower()
    assert "pyside" not in requirements.lower()
    source = SCRIPT.read_text(encoding="utf-8")
    assert "--require-hashes" in source
    assert '--only-binary",' in source or "--only-binary" in source
    assert ":all:" in source
    assert "shutil.which" in source
    assert (SCRIPT.parent / "requirements.in").is_file()


def test_skill_manifest_matches_the_directory_and_spec():
    text = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    assert text.startswith("---\n")
    header, body = text.split("\n---\n", 1)
    assert len(body.splitlines()) < 500
    name = re.search(r"^name:\s*(\S+)\s*$", header, re.M)
    description = re.search(r"^description:\s*(.+)\s*$", header, re.M)
    compatibility = re.search(r"^compatibility:\s*(.+)\s*$", header, re.M)
    assert name and description and compatibility
    assert name.group(1) == SKILL.name
    assert re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name.group(1))
    assert "claude" not in name.group(1)
    assert "anthropic" not in name.group(1)
    assert 1 <= len(description.group(1)) <= 1024
    assert not description.group(1).startswith(("I ", "You "))
    assert len(compatibility.group(1)) <= 500
    assert "hash-locked" in compatibility.group(1).lower() or "hash-locked" in body.lower()
    assert "3.11" in compatibility.group(1)
    assert "3.12" in compatibility.group(1)
    assert "CPython 3.11" in compatibility.group(1) or "requires CPython 3.11" in compatibility.group(1)
    assert "references/methods.md" in body
    assert "reference/methods.md" not in body
    assert (SKILL / "references" / "methods.md").is_file()
    assert (SKILL / "LICENSE").is_file()
    assert "${CLAUDE_SKILL_DIR}/scripts/coreenrich_skill.py" in body
    assert SCRIPT.is_file()


def test_prepare_rejects_a_missing_input(tmp_path):
    params = SimpleNamespace(
        method="lea",
        zip=str(tmp_path / "missing.zip"),
        output_dir=str(tmp_path / "session"),
    )
    with pytest.raises(InputValidationError, match="does not exist"):
        prepare_session(params)


def test_existing_session_requires_force(tmp_path):
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    (session_dir / "skill_session.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(InputValidationError, match="already exists"):
        ensure_session_available(session_dir, False)
    ensure_session_available(session_dir, True)


def test_start_session_clears_stale_response_for_reused_task_ids(tmp_path):
    params = _params(tmp_path)
    session_dir = tmp_path / "session"
    first = start_session(session_dir, params, _lea_clusters())
    task_id = first["queue"][0]["id"]
    response = Path(session_dir) / "skill_task" / "response.md"
    response.write_text("STALE_RESPONSE_FROM_PRIOR_RUN\n", encoding="utf-8")
    (Path(session_dir) / "skill_task" / "task_id.txt").write_text(
        task_id + "\n", encoding="utf-8"
    )
    second = start_session(session_dir, params, _lea_clusters())
    assert second["queue"][0]["id"] == task_id
    assert response.read_text(encoding="utf-8").strip() == ""


def test_lea_session_chains_prompts_and_renders_a_report(tmp_path):
    params = _params(tmp_path)
    session = start_session(tmp_path / "session", params, _lea_clusters())
    task = session["queue"][0]
    expected = generate_cluster_prompt(
        gene_sets=["HALLMARK_A"],
        gene_count=2,
        core_genes={"TP53": "tumor suppressor", "MDM2": "regulates TP53"},
        direction=1,
    )
    assert task["kind"] == "cluster_analysis"
    assert task["user_prompt"] == expected["prompt"]
    assert task["system_prompt"] == expected["system_prompt"]
    user_file = Path(session["output_dir"]) / "skill_task" / "user.md"
    assert user_file.read_text(encoding="utf-8").rstrip("\n") == expected["prompt"].rstrip("\n")
    assert len(session["queue"]) == 2

    session = _submit(session, "ANALYSIS_UP_TOKEN")
    session = _submit(session, "ANALYSIS_DOWN_TOKEN")
    assert session["queue"][0]["kind"] == "cluster_summary"
    assert "ANALYSIS_UP_TOKEN" in session["queue"][0]["user_prompt"]
    session = _submit(session, "SUMMARYUPUNIQUE")
    assert "ANALYSIS_DOWN_TOKEN" in session["queue"][0]["user_prompt"]
    session = _submit(session, "SUMMARYDOWNUNIQUE")
    themes = session["queue"][0]
    assert themes["kind"] == "themes"
    up, down = themes["user_prompt"].split("Downregulated Cluster Summaries", 1)
    assert "SUMMARYUPUNIQUE" in up
    assert "SUMMARYDOWNUNIQUE" in down
    assert "SUMMARYUPUNIQUE" not in down
    assert "Clusters Without a Clear Direction" in down
    assert "treated" in themes["user_prompt"]
    assert "control" in themes["user_prompt"]

    session = _submit(session, "THEME_UNIQUE <script>alert(1)</script>")
    assert session["stage"] == "complete"
    assert not (Path(session["output_dir"]) / "skill_task" / "user.md").exists()
    status = (Path(session["output_dir"]) / "skill_status.txt").read_text(encoding="utf-8")
    assert status.startswith("COREENRICH_SKILL_STATUS\n")
    assert "status: complete" in status
    html_path = Path(session["reports"][0])
    assert html_path.name == "LEA_Cluster_Analysis.html"
    assert f"report: {html_path}" in status
    html = html_path.read_text(encoding="utf-8")
    assert "THEME_UNIQUE" in html
    assert "SUMMARYUPUNIQUE" in html
    assert "SUMMARYDOWNUNIQUE" in html
    assert "<script>" not in html
    payload = json.loads(html_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert payload["provenance"]["model"] == "claude"
    assert payload["provenance"]["model_identity"]["backend"] == "claude"
    assert payload["run_status"] == "complete"
    assert (Path(session["output_dir"]) / "Cluster_Data.json").is_file()


def test_self_assessment_sits_between_analysis_and_summary(tmp_path):
    params = _params(tmp_path, self_assess=True)
    clusters = {"Cluster_0": _lea_clusters()["Cluster_0"]}
    session = start_session(tmp_path / "session", params, clusters)
    session = _submit(session, "ANALYSIS_UP_TOKEN")
    assert session["queue"][0]["kind"] == "self_assessment"
    assert "ANALYSIS_UP_TOKEN" in session["queue"][0]["user_prompt"]
    session = _submit(session, "SELF_ASSESS_TOKEN")
    assert session["queue"][0]["kind"] == "cluster_summary"
    assert session["analysis"]["Cluster_0"]["self_assessment"]["response"] == "SELF_ASSESS_TOKEN"


def test_next_keeps_an_in_progress_response(tmp_path):
    session = start_session(tmp_path / "session", _params(tmp_path), _lea_clusters())
    draft = Path(session["output_dir"]) / "skill_task" / "response.md"
    draft.write_text("DRAFT_TOKEN", encoding="utf-8")
    refresh_session(session["output_dir"])
    assert "DRAFT_TOKEN" in draft.read_text(encoding="utf-8")


def test_submit_rejects_an_empty_or_copied_prompt(tmp_path):
    session = start_session(tmp_path / "session", _params(tmp_path), _lea_clusters())
    with pytest.raises(InputValidationError, match="empty"):
        _submit(session, "   ")
    with pytest.raises(InputValidationError, match="untrusted_data"):
        _submit(session, "copied <untrusted_data> block")
    task_id = Path(session["output_dir"]) / "skill_task" / "task_id.txt"
    task_id.write_text("t9999\n", encoding="utf-8")
    with pytest.raises(InputValidationError, match="does not match"):
        _submit(session, "AN_ANSWER")
    reloaded = json.loads(
        (Path(session["output_dir"]) / "skill_session.json").read_text(encoding="utf-8")
    )
    assert reloaded["stage"] == "analysis"
    assert reloaded["queue"][0]["id"] == session["queue"][0]["id"]


def test_lera_themes_follow_residual_direction(tmp_path):
    params = _params(tmp_path, method="lera")
    clusters = {
        "Upregulated_Cluster_1": {
            "gene_count": 1,
            "core_genes": {"TP53": "tumor suppressor"},
        },
        "Downregulated_Cluster_2": {
            "gene_count": 1,
            "core_genes": {"EGFR": "receptor tyrosine kinase"},
        },
    }
    session = start_session(tmp_path / "session", params, clusters)
    assert session["queue"][0]["kind"] == "cluster_analysis"
    assert "upregulated" in session["queue"][0]["user_prompt"].lower()
    session = _submit(session, "LERA_UP_ANALYSIS")
    session = _submit(session, "LERA_DOWN_ANALYSIS")
    session = _submit(session, "LERA_UP_SUMMARY")
    session = _submit(session, "LERA_DOWN_SUMMARY")
    themes = session["queue"][0]["user_prompt"]
    up, down = themes.split("Downregulated Cluster Summaries", 1)
    assert "LERA_UP_SUMMARY" in up
    assert "LERA_DOWN_SUMMARY" in down
    session = _submit(session, "LERA_THEME")
    assert Path(session["reports"][0]).name == "LERA_Analysis.html"


def test_annotate_session_integrates_subclusters(tmp_path):
    params = _params(tmp_path, method="annotate")
    clusters = {
        "SET_A": {
            "gene_sets": ["SET_A"],
            "description": "Curated DNA repair set",
            "gene_count": 2,
            "core_genes": {"TP53": "tumor suppressor", "MDM2": "regulates TP53"},
        }
    }
    subclusters = {
        "SET_A": {
            "SET_A_SC1": {"genes": {"TP53": "tumor suppressor"}, "gene_count": 1},
            "SET_A_SC2": {"genes": {"MDM2": "regulates TP53"}, "gene_count": 1},
        }
    }
    session = start_session(
        tmp_path / "session",
        params,
        clusters,
        subclusters_by_set=subclusters,
    )
    first = session["queue"][0]
    expected = generate_cluster_annotation_prompt(
        gene_sets=["SET_A"],
        gene_count=1,
        core_genes={"TP53": "tumor suppressor"},
        direction=0,
    )
    assert first["kind"] == "subcluster_analysis"
    assert first["subcluster_id"] == "SET_A_SC1"
    assert first["user_prompt"] == expected["prompt"]
    session = _submit(session, "SUBCLUSTER_ONE_TOKEN")
    session = _submit(session, "SUBCLUSTER_TWO_TOKEN")
    assert session["queue"][0]["kind"] == "set_integration"
    assert "SUBCLUSTER_ONE_TOKEN" in session["queue"][0]["user_prompt"]
    assert "SUBCLUSTER_TWO_TOKEN" in session["queue"][0]["user_prompt"]
    session = _submit(
        session,
        "SET_A Summary:\nRepair signaling is coordinated through TP53.\n"
        "Proposed Name: DNA_REPAIR_UNIQUE",
    )
    assert session["stage"] == "complete"
    html_path = Path(session["reports"][0])
    assert html_path.name.endswith(".annotate.html")
    html = html_path.read_text(encoding="utf-8")
    assert "DNA_REPAIR_UNIQUE" in html
    assert "Repair signaling is coordinated through TP53." in html
    assert session["analysis"]["SET_A"]["proposed_name"] == "DNA_REPAIR_UNIQUE"
    report_json = json.loads(html_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert report_json["set_name"] == "SET_A"
    assert report_json["set_description"] == "Curated DNA repair set"


def test_write_gmt_round_trip(tmp_path):
    genes = tmp_path / "genes.txt"
    genes.write_text("TP53, TP53; MDM2\nEGFR", encoding="utf-8")
    out = tmp_path / "set.gmt"
    write_gmt_file(out, "input_genes", genes.read_text(encoding="utf-8"))
    rows = parse_gmt_file(str(out))
    assert rows == [("input_genes", "input_genes", ["TP53", "MDM2", "EGFR"])]

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "write-gmt",
            "--name",
            "pasted",
            "--genes-file",
            str(genes),
            "--out",
            str(tmp_path / "from-script.gmt"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "gmt:" in completed.stdout
    script_rows = parse_gmt_file(str(tmp_path / "from-script.gmt"))
    assert script_rows[0][0] == "pasted"
    assert script_rows[0][2] == ["TP53", "MDM2", "EGFR"]
