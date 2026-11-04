import json
from pathlib import Path

import pytest

from coreenrich.gui_run import (
    ActiveRun,
    CloseCoordinator,
    RunArbiter,
    SharedCredentials,
    classify_run_outcome,
    cooperative_stop_outcome,
    credentials_from_source,
    find_report_in_output_dir,
    find_reports_in_output_dir,
    parse_output_directory_marker,
    visible_worker_stderr,
    format_run_progress_text,
    parse_workflow_error_marker,
    progress_bar_counts,
    run_completed_successfully,
)


def test_run_arbiter_rejects_second_run():
    arbiter = RunArbiter()
    first = arbiter.try_begin(ActiveRun(kind="coreenrich", method="lea"))
    assert first is not None
    assert arbiter.busy() is True
    assert arbiter.try_begin(ActiveRun(kind="annotate", method="annotate")) is None
    assert arbiter.try_begin(ActiveRun(kind="self_assess", method="self_assess")) is None
    assert arbiter.active is first


def test_run_arbiter_allows_self_assess_when_idle():
    arbiter = RunArbiter()
    run = arbiter.try_begin(ActiveRun(kind="self_assess", method="self_assess"))
    assert run is not None
    assert arbiter.busy() is True
    assert arbiter.finish("self_assess") is run
    assert arbiter.busy() is False


def test_run_arbiter_finish_only_clears_matching_kind():
    arbiter = RunArbiter()
    arbiter.try_begin(ActiveRun(kind="annotate", method="annotate"))
    still = arbiter.finish("coreenrich")
    assert still is None
    assert arbiter.busy() is True
    cleared = arbiter.finish("annotate")
    assert cleared is not None
    assert arbiter.busy() is False
    assert arbiter.finish() is None


def test_credentials_launch_uses_initiating_tab():
    core = SharedCredentials(openai_key="core-key", hf_token="core-hf", self_assess=True)
    annotate = SharedCredentials(
        openai_key="ann-key", hf_token="ann-hf", remember_tokens=True
    )
    from_core = credentials_from_source(core, annotate, "core")
    from_ann = credentials_from_source(core, annotate, "annotate")
    assert from_core.openai_key == "core-key"
    assert from_core.hf_token == "core-hf"
    assert from_ann.openai_key == "ann-key"
    assert from_ann.remember_tokens is True
    from_core.openai_key = "mutated"
    assert core.openai_key == "core-key"


def test_parse_output_directory_marker():
    token = "a" * 64
    payload = json.dumps({"type": "output_dir", "path": r"C:\runs\study_1"})
    text = f"info\nCOREENRICH_CONTROL|{token}|{payload}\nmore"
    assert (
        parse_output_directory_marker(text, expected_token=token)
        == r"C:\runs\study_1"
    )
    assert parse_output_directory_marker(text, expected_token="b" * 64) is None
    assert parse_output_directory_marker("no marker") is None


def test_find_report_stays_inside_active_run_dir(tmp_path):
    older = tmp_path / "older_run"
    newer = tmp_path / "this_run"
    older.mkdir()
    newer.mkdir()
    (older / "LEA_Cluster_Analysis.html").write_text("old", encoding="utf-8")
    target = newer / "LEA_Cluster_Analysis.html"
    target.write_text("new", encoding="utf-8")
    found = find_report_in_output_dir("lea", newer)
    assert found == target
    assert find_report_in_output_dir("lea", older) == older / "LEA_Cluster_Analysis.html"


def test_find_reports_uses_annotate_manifest_order_and_all_statuses(tmp_path):
    first = tmp_path / "first.annotate.html"
    second = tmp_path / "second.annotate.html"
    first.write_text("first", encoding="utf-8")
    second.write_text("second", encoding="utf-8")
    (tmp_path / "first.annotate.json").write_text(
        '{"run_status": "complete"}', encoding="utf-8"
    )
    (tmp_path / "second.annotate.json").write_text(
        '{"run_status": "partial"}', encoding="utf-8"
    )
    (tmp_path / "annotate-reports.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_status": "partial",
                "expected_reports": 2,
                "reports": [
                    {
                        "set_name": "second",
                        "html": "second.annotate.html",
                        "json": "second.annotate.json",
                        "status": "partial",
                    },
                    {
                        "set_name": "first",
                        "html": "first.annotate.html",
                        "json": "first.annotate.json",
                        "status": "complete",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    reports = find_reports_in_output_dir("annotate", tmp_path)
    assert reports == [second, first]
    assert (
        classify_run_outcome(
            exit_code=0, crashed=False, report_path=reports
        )
        == "partial"
    )


def test_partial_annotate_manifest_exposes_completed_reports_only(tmp_path):
    report = tmp_path / "first.annotate.html"
    result = tmp_path / "first.annotate.json"
    report.write_text("first", encoding="utf-8")
    result.write_text('{"run_status": "complete"}', encoding="utf-8")
    entry = {
        "set_name": "first",
        "html": report.name,
        "json": result.name,
        "status": "complete",
    }
    manifest_path = tmp_path / "annotate-reports.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_status": "partial",
                "expected_reports": 2,
                "reports": [entry],
            }
        ),
        encoding="utf-8",
    )
    assert find_reports_in_output_dir("annotate", tmp_path) == [report]

    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_status": "complete",
                "expected_reports": 2,
                "reports": [entry],
            }
        ),
        encoding="utf-8",
    )
    assert find_reports_in_output_dir("annotate", tmp_path) == []


def test_parse_workflow_error_marker_uses_last_complete_marker():
    token = "a" * 64
    marker = json.dumps(
        {
            "type": "error",
            "kind": "input",
            "exit_code": 3,
            "message": "Malformed GMT line 2",
        }
    )
    parsed = parse_workflow_error_marker(
        f"noise\nCOREENRICH_CONTROL|{token}|{marker}\n",
        expected_token=token,
    )
    assert parsed == {
        "kind": "input",
        "exit_code": 3,
        "message": "Malformed GMT line 2",
    }


def test_control_markers_reject_spoofed_and_malformed_payloads():
    token = "a" * 64
    spoof = json.dumps(
        {"type": "error", "kind": "model", "exit_code": 5, "message": "spoof"}
    )
    text = (
        "COREENRICH_ERROR|input|3|legacy spoof\n"
        f"COREENRICH_CONTROL|{'b' * 64}|{spoof}\n"
        f"COREENRICH_CONTROL|{token}|not-json\n"
    )
    assert parse_workflow_error_marker(text, expected_token=token) is None


def test_active_run_binds_only_inside_the_method_output_root(tmp_path, monkeypatch):
    root = tmp_path / "lera_results"
    root.mkdir()
    monkeypatch.setattr("coreenrich.lea_paths.get_output_dir", lambda method: root)
    run_dir = root / "run1"
    run_dir.mkdir()
    run = ActiveRun(kind="coreenrich", method="lera")
    assert run.bind_output_dir(run_dir) is True
    assert run.output_dir == run_dir
    assert run.log_path == run_dir / "run.log"
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    other = ActiveRun(kind="coreenrich", method="lera")
    assert other.bind_output_dir(outside) is False
    assert other.output_dir is None


def test_report_discovery_ignores_links_outside_the_run_folder(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "LEA_Cluster_Analysis.html"
    secret.write_text("<html>outside</html>", encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    (run / "LEA_Cluster_Analysis.json").write_text("{}", encoding="utf-8")
    link = run / "LEA_Cluster_Analysis.html"
    try:
        link.symlink_to(secret)
    except OSError:
        pytest.skip("symlinks are not available")
    reports = find_reports_in_output_dir("lea", run)
    assert secret.resolve() not in {path.resolve() for path in reports}
    assert any(path.name.endswith(".json") for path in reports)


def test_visible_worker_stderr_hides_a_completed_control_line():
    framed = "hello\nCOREENRICH_CONTROL|abcdef|payload\nworld\n"
    assert visible_worker_stderr(framed) == "hello\nworld\n"
    assert visible_worker_stderr("COREENRICH_CONTROL|partial") == ""


def test_close_coordinator_defers_until_idle():
    close = CloseCoordinator()
    assert close.request_close(busy=True) == "defer"
    assert close.request_close(busy=True) == "ignore"
    assert close.mark_idle() is True
    assert close.request_close(busy=False) == "accept"


def test_close_coordinator_accepts_when_idle():
    close = CloseCoordinator()
    assert close.request_close(busy=False) == "accept"


def test_cooperative_stop_escalates_only_after_wait_fails():
    assert cooperative_stop_outcome(True) == "terminated"
    assert cooperative_stop_outcome(False) == "killed"


def test_partial_exit_is_not_success_even_with_report(tmp_path):
    report = tmp_path / "LEA_Cluster_Analysis.html"
    report.write_text("partial", encoding="utf-8")
    assert (
        classify_run_outcome(exit_code=2, crashed=False, report_path=report)
        == "partial"
    )
    assert (
        run_completed_successfully(
            exit_code=2, crashed=False, report_path=report
        )
        is False
    )


def test_json_partial_status_blocks_legacy_zero_exit_success(tmp_path):
    report = tmp_path / "LEA_Cluster_Analysis.html"
    report.write_text("partial", encoding="utf-8")
    report.with_suffix(".json").write_text(
        '{"run_status": "partial"}', encoding="utf-8"
    )
    assert (
        classify_run_outcome(exit_code=0, crashed=False, report_path=report)
        == "partial"
    )


def test_progress_bar_counts_stay_exact_for_small_totals():
    assert progress_bar_counts(3, 12) == (12, 3, "3/12")


def test_analysis_progress_text_is_prefixed_and_includes_counts():
    assert format_run_progress_text("Idle") == "Analysis Progress: Idle"
    assert (
        format_run_progress_text(
            "Cluster annotation",
            "BRCA_UP",
            status="progress",
            completed=4,
            total=18,
            elapsed_s=125,
        )
        == "Analysis Progress: Cluster annotation — BRCA_UP · 4 of 18 (22%) · 2m 05s"
    )
    assert (
        format_run_progress_text(
            "Starting",
            "Preparing the analysis",
            status="start",
            elapsed_s=0.2,
        )
        == "Analysis Progress: Starting — Preparing the analysis"
    )
    assert (
        format_run_progress_text(
            "Completed: Output generation",
            "",
            status="completed",
            elapsed_s=3.2,
        )
        == "Analysis Progress: Completed: Output generation · 3.2s"
    )
    assert (
        format_run_progress_text(
            "Completed: Input validation",
            "checking files and settings",
            status="completed",
            elapsed_s=0.4,
        )
        == "Analysis Progress: Completed: Input validation — checking files and settings · 0.4s"
    )


def test_analysis_progress_text_keeps_download_detail_without_raw_bytes():
    assert (
        format_run_progress_text(
            "Model availability",
            "1.2 GB / 6.0 GB (20%)",
            status="progress",
            completed=1_200_000_000,
            total=6_000_000_000,
            elapsed_s=12.2,
        )
        == "Analysis Progress: Model availability — 1.2 GB / 6.0 GB (20%) · 12s"
    )
    assert (
        format_run_progress_text(
            "Model availability",
            "",
            completed=1_200_000_000,
            total=6_000_000_000,
        )
        == "Analysis Progress: Model availability · 20%"
    )


def test_analysis_progress_heartbeat_notes_a_quiet_phase():
    assert (
        format_run_progress_text(
            "Model initialization",
            "llama",
            status="heartbeat",
            elapsed_s=45,
        )
        == "Analysis Progress: Model initialization — llama · 45s · still running"
    )
    assert (
        format_run_progress_text(
            "Cluster annotation",
            "BRCA_UP",
            status="heartbeat",
            completed=4,
            total=18,
            elapsed_s=45,
        )
        == "Analysis Progress: Cluster annotation — BRCA_UP · 4 of 18 (22%) · 45s"
    )


def test_progress_bar_counts_scale_byte_totals_that_overflow_qt():
    done = 1_200_000_000
    total = 6_000_000_000
    maximum, value, label = progress_bar_counts(done, total)
    assert maximum == 100
    assert value == 20
    assert label == "20%"
    assert maximum <= 2_147_483_647


def test_complete_report_with_zero_exit_succeeds(tmp_path):
    report = tmp_path / "LEA_Cluster_Analysis.html"
    report.write_text("complete", encoding="utf-8")
    report.with_suffix(".json").write_text(
        '{"run_status": "complete"}', encoding="utf-8"
    )
    assert (
        classify_run_outcome(exit_code=0, crashed=False, report_path=report)
        == "success"
    )
