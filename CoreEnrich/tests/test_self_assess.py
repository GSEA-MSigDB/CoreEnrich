"""Tests for post-run self-assessment helpers."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from coreenrich.self_assess import (
    analysis_response_text,
    apply_self_assessments,
    detect_source_method,
    has_usable_self_assessment,
    load_gene_context,
    rebuild_annotate_cluster_data_from_gmt,
    resolve_report_json,
    select_clusters_for_assessment,
)
from coreenrich.utils import ANNOTATION_UNAVAILABLE
from coreenrich.workflow import InputValidationError


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_resolve_report_json_accepts_html_sibling(tmp_path: Path):
    report = tmp_path / "LEA_Cluster_Analysis.json"
    html = tmp_path / "LEA_Cluster_Analysis.html"
    _write_json(report, {"analysis": {}})
    html.write_text("<html></html>", encoding="utf-8")
    assert resolve_report_json(html) == report.resolve()
    assert resolve_report_json(report) == report.resolve()


def test_detect_source_method_from_filename_and_params(tmp_path: Path):
    lea = tmp_path / "LEA_Cluster_Analysis.json"
    _write_json(lea, {"analysis": {}})
    assert detect_source_method(lea, {}, tmp_path) == "lea"

    annotate = tmp_path / "SET1.annotate.json"
    _write_json(annotate, {"analysis": {}})
    assert detect_source_method(annotate, {}, tmp_path) == "annotate"

    custom = tmp_path / "custom_report.json"
    _write_json(custom, {"analysis": {}})
    _write_json(tmp_path / "params.json", {"method": "lera"})
    assert detect_source_method(custom, {}, tmp_path) == "lera"


def test_analysis_response_prefers_integration_response():
    cluster = {
        "response": "primary",
        "integration_response": "integrated",
    }
    assert analysis_response_text(cluster) == "integrated"
    assert analysis_response_text({"response": "only"}) == "only"
    assert analysis_response_text({"response": ""}) == ""


def test_select_clusters_skip_vs_force():
    analysis = {
        "c1": {
            "response": "analysis text",
            "self_assessment": {"response": "already done"},
        },
        "c2": {"response": "needs assess"},
        "empty": {
            "response": "Analysis skipped: This cluster contained no shared genes."
        },
        "na": {
            "analysis_status": "not_applicable",
            "response": "x",
        },
    }
    genes = {
        "c1": {"gene_count": 2, "core_genes": {"A": "", "B": ""}},
        "c2": {"gene_count": 1, "core_genes": {"C": ""}},
        "empty": {"gene_count": 0, "core_genes": {}},
        "na": {"gene_count": 1, "core_genes": {"D": ""}},
    }
    selected = select_clusters_for_assessment(analysis, genes, force=False)
    assert [key for key, *_ in selected] == ["c2"]

    forced = select_clusters_for_assessment(analysis, genes, force=True)
    assert [key for key, *_ in forced] == ["c1", "c2"]


def test_has_usable_self_assessment():
    assert has_usable_self_assessment({"self_assessment": {"response": "ok"}})
    assert not has_usable_self_assessment(
        {"self_assessment": {"status": "not_applicable"}}
    )
    assert not has_usable_self_assessment({"self_assessment": {"response": "  "}})
    assert not has_usable_self_assessment(
        {"self_assessment": {"response": "cut off", "incomplete": True}}
    )


def test_load_gene_context_lea_lera_annotate(tmp_path: Path):
    lea_dir = tmp_path / "lea"
    lea_dir.mkdir()
    _write_json(
        lea_dir / "Cluster_Data.json",
        {"0": {"gene_count": 2, "core_genes": {"TP53": "tumor", "MDM2": "reg"}}},
    )
    lea_ctx = load_gene_context("lea", lea_dir)
    assert lea_ctx["0"]["gene_count"] == 2

    lera_dir = tmp_path / "lera"
    lera_dir.mkdir()
    _write_json(
        lera_dir / "Residual_Positive_Cluster_Data.json",
        {"1": {"gene_count": 1, "core_genes": {"EGFR": ""}}},
    )
    _write_json(
        lera_dir / "Residual_Negative_Cluster_Data.json",
        {"2": {"gene_count": 1, "core_genes": {"PTEN": ""}}},
    )
    lera_ctx = load_gene_context("lera", lera_dir)
    assert "Upregulated_Cluster_1" in lera_ctx
    assert "Downregulated_Cluster_2" in lera_ctx

    ann_dir = tmp_path / "ann"
    ann_dir.mkdir()
    _write_json(
        ann_dir / "Cluster_Data.json",
        {"SET": {"gene_count": 1, "core_genes": {"BRCA1": ""}, "gene_sets": ["SET"]}},
    )
    ann_ctx = load_gene_context("annotate", ann_dir)
    assert ann_ctx["SET"]["gene_count"] == 1


def test_apply_self_assessments_does_not_mutate_source(tmp_path: Path):
    source = tmp_path / "LEA_Cluster_Analysis.json"
    payload = {
        "themes": "t",
        "provenance": {
            "method": "lea",
            "model_identity": {"exact_model": "source-model"},
        },
        "analysis": {
            "0": {"response": "analysis"},
            "1": {"response": "other", "self_assessment": {"response": "prior"}},
        },
    }
    _write_json(source, payload)
    original = copy.deepcopy(payload)
    updated = apply_self_assessments(
        payload,
        {"0": {"prompt": "p", "response": "assessed"}},
        source_report=source,
        source_method="lea",
        assessment_provenance={
            "method": "self_assess",
            "model_identity": {"exact_model": "assessment-model"},
        },
    )
    assert payload == original
    assert updated["analysis"]["0"]["self_assessment"]["response"] == "assessed"
    assert updated["analysis"]["1"]["self_assessment"]["response"] == "prior"
    assert updated["provenance"]["self_assess_source"]["method"] == "lea"
    assert updated["provenance"]["self_assess_source"]["tool"] == "self_assess"
    assert updated["provenance"]["method"] == "self_assess"
    assert (
        updated["provenance"]["model_identity"]["exact_model"]
        == "assessment-model"
    )
    assert updated["source_provenance"]["method"] == "lea"
    assert (
        updated["source_provenance"]["model_identity"]["exact_model"]
        == "source-model"
    )
    reloaded = json.loads(source.read_text(encoding="utf-8"))
    assert "self_assessment" not in reloaded["analysis"]["0"]


def test_load_gene_context_missing_raises(tmp_path: Path):
    with pytest.raises(InputValidationError):
        load_gene_context("lea", tmp_path)


def test_rebuilt_gmt_context_marks_missing_descriptions(tmp_path: Path):
    gmt = tmp_path / "sets.gmt"
    gmt.write_text("SET\tna\tTP53\tBAX\n", encoding="utf-8")
    source = tmp_path / "run"
    source.mkdir()
    (source / "params.json").write_text(
        json.dumps({"zip": str(gmt)}), encoding="utf-8"
    )
    rebuilt = rebuild_annotate_cluster_data_from_gmt(source)
    assert rebuilt["SET"]["description"] == "na"
    assert rebuilt["SET"]["core_genes"]["TP53"] == ANNOTATION_UNAVAILABLE
