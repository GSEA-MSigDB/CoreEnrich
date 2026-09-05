"""Regression tests for partial LLM result propagation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from coreenrich import runtime
from coreenrich.workflow import (
    PARTIAL_EXIT_CODE,
    analysis_has_incomplete,
    analysis_run_status,
)


def _results(*, incomplete: bool) -> dict:
    cluster = {
        "prompt": "prompt",
        "response": "usable but truncated" if incomplete else "complete answer",
        "reasoning": "ordinary reasoning metadata",
        "summary": "summary",
        "summary_reasoning": "",
    }
    if incomplete:
        cluster["incomplete"] = True
    return {
        "themes_reasoning": "",
        "themes": "themes",
        "analysis": {"Cluster_0": cluster},
        "pos_phen": "",
        "neg_phen": "",
    }


def test_completion_uses_explicit_incomplete_flags_only():
    complete = {
        "analysis": {
            "Cluster_0": {
                "response": "answer",
                "reasoning": "This reasoning discusses incomplete evidence.",
            }
        }
    }
    partial = {
        "analysis": {
            "Cluster_0": {
                "response": "answer",
                "self_assessment": {"response": "partial", "incomplete": True},
            }
        }
    }

    assert analysis_has_incomplete(complete) is False
    assert analysis_run_status(complete) == "complete"
    assert analysis_has_incomplete(partial) is True
    assert analysis_run_status(partial) == "partial"


def test_save_analysis_results_marks_json_and_html_partial(tmp_path: Path):
    status = runtime.save_analysis_results(
        str(tmp_path), "analysis", _results(incomplete=True)
    )

    payload = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))
    html = (tmp_path / "analysis.html").read_text(encoding="utf-8")
    assert status == "partial"
    assert payload["run_status"] == "partial"
    assert payload["incomplete"] is True
    assert "Partial analysis" in html
    assert "not a complete successful result" in html


def test_save_analysis_results_keeps_complete_report_unflagged(tmp_path: Path):
    status = runtime.save_analysis_results(
        str(tmp_path), "analysis", _results(incomplete=False)
    )

    payload = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))
    html = (tmp_path / "analysis.html").read_text(encoding="utf-8")
    assert status == "complete"
    assert payload["run_status"] == "complete"
    assert "incomplete" not in payload
    assert "Partial analysis" not in html


def test_partial_annotations_are_coverage_note_not_partial_run(tmp_path: Path):
    results = _results(incomplete=False)
    results["provenance"] = {
        "annotation": {
            "service": "MyGene.info",
            "status": "partial",
            "requested_genes": 5,
            "annotated_genes": 4,
            "unavailable_genes": 1,
        }
    }

    status = runtime.save_analysis_results(str(tmp_path), "analysis", results)

    payload = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))
    html = (tmp_path / "analysis.html").read_text(encoding="utf-8")
    assert status == "complete"
    assert payload["run_status"] == "complete"
    assert "incomplete" not in payload
    assert "4 genes annotated" in html
    assert "1 gene without annotations" in html
    assert "Partial analysis" not in html


def test_run_with_cleanup_uses_partial_exit_code(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(runtime, "main", lambda: PARTIAL_EXIT_CODE)
    monkeypatch.setattr(runtime, "clear_run_budget", lambda: None)
    monkeypatch.setattr(runtime, "_LAST_RUN_SAVE_MODEL_TO_CACHE", True)
    monkeypatch.setattr(
        "coreenrich.utils.GSEA_STAGING_REMOVAL_PATH",
        None,
    )

    with pytest.raises(SystemExit) as exc_info:
        runtime.run_with_cleanup()

    assert exc_info.value.code == PARTIAL_EXIT_CODE


def test_ephemeral_cleanup_skips_models_that_were_already_cached(
    monkeypatch: pytest.MonkeyPatch,
):
    from coreenrich import runtime

    called = []
    monkeypatch.setattr(runtime, "_LAST_RUN_SAVE_MODEL_TO_CACHE", False)
    monkeypatch.setattr(runtime, "_LAST_RUN_DOWNLOADED_MODEL", False)
    monkeypatch.setattr(runtime, "_LAST_RUN_MODEL", "gemma4-e4b")
    monkeypatch.setattr(
        runtime,
        "remove_cached_model_artifacts",
        lambda model: called.append(model) or (1, []),
    )
    runtime._discard_ephemeral_model_cache()
    assert called == []


def test_ephemeral_cleanup_removes_model_this_run_downloaded(
    monkeypatch: pytest.MonkeyPatch,
):
    from coreenrich import runtime

    called = []
    monkeypatch.setattr(runtime, "_LAST_RUN_SAVE_MODEL_TO_CACHE", False)
    monkeypatch.setattr(runtime, "_LAST_RUN_DOWNLOADED_MODEL", True)
    monkeypatch.setattr(runtime, "_LAST_RUN_MODEL", "gemma4-e4b")
    monkeypatch.setattr(
        runtime,
        "remove_cached_model_artifacts",
        lambda model: called.append(model) or (2, []),
    )
    monkeypatch.setattr(runtime, "diag", lambda *_args, **_kwargs: None)
    runtime._discard_ephemeral_model_cache()
    assert called == ["gemma4-e4b"]
