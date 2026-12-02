"""Focused staged-inference checkpoint, resume, and partial-output tests."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from coreenrich import runtime, staged_inference
from coreenrich.resource_limits import ResourceLimitError, RunBudget
from coreenrich.staged_inference import (
    CHECKPOINT_FILENAME,
    CHECKPOINT_SCHEMA_VERSION,
    InferenceCheckpoint,
    RUN_LEASE_FILENAME,
    RUN_LEASE_SCHEMA_VERSION,
    RunDirectoryLease,
    verified_complete_response,
)
from coreenrich.workflow import (
    ExternalServiceError,
    InputValidationError,
    RunActiveError,
)


def _params(source: Path) -> argparse.Namespace:
    return argparse.Namespace(
        method="lea",
        zip=str(source),
        gct=None,
        model="phi4",
        model_compute="automatic",
        n_ctx=None,
        n_gpu_layers=None,
        system_reserve_memory_pct=None,
        geneinfo="none",
        organism="human",
        nes_mode="value",
        nes_percentile=15.0,
        nes=0.5,
        pval=0.05,
        fdr=0.25,
        cluster_max=10,
        seed=42,
        temp=0.01,
        cluster_method="jaccard",
        lea_core="intersection",
        self_assess=False,
        pos_phen="",
        neg_phen="",
        output_dir=None,
        run_budget=None,
        model_identity=None,
        external_data_services=[],
        key="test-key",
        hf_token="",
        save_model_to_cache=True,
        resume="",
    )


@pytest.mark.parametrize(
    "result",
    [
        {"response": "cut off", "finish_reason": "length"},
        {"response": "refused", "finish_reason": "stop", "refusal": "no"},
        {"response": "", "finish_reason": "stop"},
        {"response": "failed", "finish_reason": "error"},
        {"response": "cancelled", "finish_reason": "cancelled"},
        {"response": "legacy text"},
        {"response": "flagged", "finish_reason": "stop", "incomplete": True},
        {"finish_reason": "stop"},
    ],
)
def test_verified_completion_rejects_ambiguous_or_incomplete_results(result):
    assert verified_complete_response(result) is False


def test_verified_completion_requires_explicit_success_metadata():
    assert verified_complete_response(
        {"response": "complete", "finish_reason": "stop"}
    )


def test_checkpoint_records_identity_and_skips_only_verified_match(tmp_path: Path):
    source = tmp_path / "study.zip"
    source.write_bytes(b"input")
    params = _params(source)
    checkpoint = InferenceCheckpoint.create(tmp_path / "run", params)

    payload = json.loads(
        (tmp_path / "run" / CHECKPOINT_FILENAME).read_text(encoding="utf-8")
    )
    assert payload["schema_version"] == CHECKPOINT_SCHEMA_VERSION
    assert payload["method"] == "lea"
    assert payload["inputs"][0]["path"] == str(source.resolve())
    assert len(payload["inputs"][0]["sha256"]) == 64
    assert len(payload["inputs_sha256"]) == 64

    checkpoint.record_result(
        "analysis",
        "Cluster_0",
        system_prompt="system",
        user_prompt="prompt",
        result={"response": "answer", "finish_reason": "stop"},
    )
    assert checkpoint.completed_result(
        "analysis",
        "Cluster_0",
        system_prompt="system",
        user_prompt="prompt",
    ) == {"response": "answer", "finish_reason": "stop"}
    assert (
        checkpoint.completed_result(
            "analysis",
            "Cluster_0",
            system_prompt="system",
            user_prompt="changed prompt",
        )
        is None
    )


def test_checkpoint_regenerates_truncated_refused_and_legacy_items(tmp_path: Path):
    source = tmp_path / "study.zip"
    source.write_bytes(b"input")
    checkpoint = InferenceCheckpoint.create(tmp_path / "run", _params(source))

    for result in (
        {"response": "partial", "finish_reason": "length"},
        {
            "response": "cannot",
            "finish_reason": "stop",
            "refusal": "Policy refusal",
        },
    ):
        checkpoint.record_result(
            "analysis",
            "Cluster_0",
            system_prompt="s",
            user_prompt="p",
            result=result,
        )
        assert (
            checkpoint.completed_result(
                "analysis",
                "Cluster_0",
                system_prompt="s",
                user_prompt="p",
            )
            is None
        )

    item = next(iter(checkpoint.payload["items"].values()))
    item.pop("completion")
    checkpoint._write()
    assert (
        checkpoint.completed_result(
            "analysis",
            "Cluster_0",
            system_prompt="s",
            user_prompt="p",
        )
        is None
    )


def test_resume_rejects_schema_identity_and_scientific_parameter_changes(
    tmp_path: Path,
):
    source = tmp_path / "study.zip"
    source.write_bytes(b"input")
    params = _params(source)
    run_dir = tmp_path / "run"
    InferenceCheckpoint.create(run_dir, params)

    changed = _params(source)
    changed.fdr = 0.1
    with pytest.raises(InputValidationError, match="scientific parameters"):
        InferenceCheckpoint.resume(run_dir, changed)

    source.write_bytes(b"changed")
    with pytest.raises(InputValidationError, match="input identities"):
        InferenceCheckpoint.resume(run_dir, params)

    payload_path = run_dir / CHECKPOINT_FILENAME
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    payload["schema_version"] = 0
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(InputValidationError, match="schema"):
        InferenceCheckpoint.resume(run_dir, params)


def test_checkpointed_request_resume_skips_completed_producer(tmp_path: Path):
    source = tmp_path / "study.zip"
    source.write_bytes(b"input")
    params = _params(source)
    checkpoint = InferenceCheckpoint.create(tmp_path / "run", params)
    checkpoint.record_result(
        "analysis",
        "Cluster_0",
        system_prompt="s",
        user_prompt="p",
        result={"response": "cached", "finish_reason": "stop"},
    )

    result = runtime._run_checkpointed_response(
        checkpoint,
        params,
        stage="analysis",
        item_key="Cluster_0",
        system_prompt_text="s",
        user_prompt_text="p",
        producer=lambda: pytest.fail("completed response must be skipped"),
    )
    assert result["response"] == "cached"


def test_cli_resume_restores_original_parameters_without_new_input_flags(
    tmp_path: Path,
):
    source = tmp_path / "study.zip"
    source.write_bytes(b"input")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    original = _params(source)
    original.output_dir = str(run_dir)
    runtime.save_run_params(str(run_dir), original)

    parsed = runtime.build_argument_parser().parse_args(
        ["--resume", str(run_dir)]
    )
    restored = runtime.restore_resume_params(parsed)

    assert restored == run_dir.resolve()
    assert parsed.method == "lea"
    assert parsed.zip == str(source)
    assert parsed.fdr == original.fdr
    assert parsed.output_dir == str(run_dir.resolve())


def test_run_directory_lease_rejects_second_active_writer(tmp_path: Path):
    run_dir = tmp_path / "run"
    first = RunDirectoryLease.acquire(run_dir, resume=False)
    try:
        with pytest.raises(
            RunActiveError,
            match=r"already active.*PID|already active",
        ):
            RunDirectoryLease.acquire(run_dir, resume=True)
    finally:
        first.release()


def test_run_directory_lease_rejects_active_cross_process_writer(
    tmp_path: Path,
):
    run_dir = tmp_path / "run"
    ready = tmp_path / "ready"
    stop = tmp_path / "stop"
    code = """
import sys
import time
from pathlib import Path
from coreenrich.staged_inference import RunDirectoryLease

run_dir, ready, stop = map(Path, sys.argv[1:4])
lease = RunDirectoryLease.acquire(run_dir, resume=False)
ready.write_text("ready", encoding="utf-8")
try:
    while not stop.exists():
        time.sleep(0.05)
finally:
    lease.release()
"""
    env = dict(os.environ)
    src = Path(__file__).resolve().parents[1] / "src"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(src), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            code,
            str(run_dir),
            str(ready),
            str(stop),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        for _attempt in range(100):
            if ready.is_file() or process.poll() is not None:
                break
            time.sleep(0.05)
        if not ready.is_file():
            stdout, stderr = process.communicate(timeout=5)
            pytest.fail(
                f"lease holder did not start: stdout={stdout!r}, stderr={stderr!r}"
            )
        with pytest.raises(RunActiveError, match="already active"):
            RunDirectoryLease.acquire(run_dir, resume=True)
    finally:
        stop.write_text("stop", encoding="utf-8")
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
    assert process.returncode == 0


def test_run_directory_lease_reclaims_only_proven_dead_owner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    stale_pid = 2_000_000_000
    (run_dir / RUN_LEASE_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": RUN_LEASE_SCHEMA_VERSION,
                "status": "active",
                "pid": stale_pid,
                "process_create_time": 1.0,
                "host": socket.gethostname().strip().casefold(),
                "token": "a" * 32,
            }
        ),
        encoding="utf-8",
    )
    real_process = staged_inference.psutil.Process

    def process_for_pid(pid=None):
        if pid == stale_pid:
            raise psutil.NoSuchProcess(stale_pid)
        return real_process(pid)

    monkeypatch.setattr(staged_inference.psutil, "Process", process_for_pid)
    lease = RunDirectoryLease.acquire(run_dir, resume=True)
    try:
        payload = json.loads(
            (run_dir / RUN_LEASE_FILENAME).read_text(encoding="utf-8")
        )
        assert payload["status"] == "active"
        assert payload["pid"] == os.getpid()
        assert payload["reclaimed_from"]["pid"] == stale_pid
    finally:
        lease.release()


def test_run_directory_lease_uses_process_creation_identity_for_pid_reuse(
    tmp_path: Path,
):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    actual_created = psutil.Process(os.getpid()).create_time()
    (run_dir / RUN_LEASE_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": RUN_LEASE_SCHEMA_VERSION,
                "status": "active",
                "pid": os.getpid(),
                "process_create_time": actual_created - 60.0,
                "host": socket.gethostname().strip().casefold(),
                "token": "b" * 32,
            }
        ),
        encoding="utf-8",
    )

    lease = RunDirectoryLease.acquire(run_dir, resume=True)
    try:
        payload = json.loads(
            (run_dir / RUN_LEASE_FILENAME).read_text(encoding="utf-8")
        )
        assert payload["reclaimed_from"]["token"] == "b" * 32
    finally:
        lease.release()


def test_runtime_cleanup_releases_run_directory_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    run_dir = tmp_path / "run"

    def fake_main():
        runtime.claim_run_directory_lease(run_dir, resume=False)
        return 0

    monkeypatch.setattr(runtime, "main", fake_main)
    monkeypatch.setattr(runtime, "_discard_ephemeral_model_cache", lambda: None)
    monkeypatch.setattr(
        "coreenrich.utils.GSEA_STAGING_REMOVAL_PATH",
        None,
    )
    runtime.run_with_cleanup()

    payload = json.loads(
        (run_dir / RUN_LEASE_FILENAME).read_text(encoding="utf-8")
    )
    assert payload["status"] == "released"
    again = RunDirectoryLease.acquire(run_dir, resume=True)
    again.release()


def test_resume_budget_starts_fresh_session_and_preserves_cumulative_usage(
    tmp_path: Path,
):
    source = tmp_path / "study.zip"
    source.write_bytes(b"input")
    first = RunBudget(
        max_calls=2,
        max_runtime_sec=60,
        max_total_tokens=100,
        calls=2,
        total_tokens=100,
        elapsed_before_sec=10.0,
    )
    checkpoint = InferenceCheckpoint.create(
        tmp_path / "run",
        _params(source),
        budget=first,
    )
    checkpoint.mark_partial(
        stage="summary",
        pending_items=["Cluster_0"],
        message="insufficient remaining capacity",
        budget=first,
    )

    resumed = RunBudget(
        max_calls=2,
        max_runtime_sec=60,
        max_total_tokens=100,
    )
    checkpoint.restore_budget(resumed)

    assert resumed.calls == 0
    assert resumed.total_tokens == 0
    assert resumed.elapsed_before_sec == 0.0
    assert resumed.elapsed_runtime_sec < 1.0
    history = checkpoint.payload["budget_history"]
    assert history[0]["usage"]["calls"] == 2
    assert history[0]["usage"]["total_tokens"] == 100
    assert history[0]["usage"]["elapsed_runtime_sec"] >= 10.0
    cumulative = checkpoint.payload["budget_cumulative"]
    assert cumulative["session_count"] == 2
    assert cumulative["calls"] == 2
    assert cumulative["total_tokens"] == 100

    resumed.calls = 1
    resumed.total_tokens = 25
    resumed.elapsed_before_sec = 3.0
    resumed.started_at = time.monotonic()
    checkpoint.sync_budget(resumed)
    cumulative = checkpoint.payload["budget_cumulative"]
    assert cumulative["calls"] == 3
    assert cumulative["total_tokens"] == 125
    assert cumulative["elapsed_runtime_sec"] >= 13.0


def test_resumed_session_still_rejects_stage_larger_than_fresh_ceiling(
    tmp_path: Path,
):
    source = tmp_path / "study.zip"
    source.write_bytes(b"input")
    exhausted = RunBudget(max_calls=2, calls=2, max_runtime_sec=60)
    checkpoint = InferenceCheckpoint.create(
        tmp_path / "run",
        _params(source),
        budget=exhausted,
    )
    resumed = RunBudget(max_calls=2, max_runtime_sec=60)
    checkpoint.restore_budget(resumed)

    with pytest.raises(
        ResourceLimitError,
        match=r"requires 3 model calls, but only 2 calls remain",
    ):
        resumed.check_stage_capacity("summary", 3)


def test_partial_save_writes_recoverable_report_and_status(tmp_path: Path):
    source = tmp_path / "study.zip"
    source.write_bytes(b"input")
    params = _params(source)
    params.output_dir = str(tmp_path)
    runtime._publish_partial_directional(
        str(tmp_path),
        "LEA_Cluster_Analysis",
        {
            "Cluster_0": {
                "prompt": "p",
                "response": "done",
                "reasoning": "",
                "summary": "done",
                "summary_reasoning": "",
                "finish_reason": "stop",
            }
        },
        params,
        stage="summary",
        pending_items=["Cluster_1"],
        message="provider unavailable",
    )

    report = json.loads(
        (tmp_path / "LEA_Cluster_Analysis.json").read_text(encoding="utf-8")
    )
    html = (tmp_path / "LEA_Cluster_Analysis.html").read_text(encoding="utf-8")
    status = json.loads((tmp_path / "run-status.json").read_text(encoding="utf-8"))
    assert report["run_status"] == "partial"
    assert report["generation_id"] in html
    assert status["status"] == "partial"
    assert status["stage"] == "summary"
    assert status["pending_items"] == ["Cluster_1"]


def test_annotate_assessment_requires_complete_integrated_response():
    complete = {
        "integration_response": "integrated set analysis",
        "integration_finish_reason": "stop",
    }
    assert runtime.is_verified_annotate_integration(complete)
    for blocked in (
        {**complete, "integration_finish_reason": "length"},
        {**complete, "integration_refusal": "Policy refusal"},
        {"integration_response": "legacy response"},
        {**complete, "incomplete": True},
    ):
        assert not runtime.is_verified_annotate_integration(blocked)


def _patch_main_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    params: argparse.Namespace,
    run_dir: Path,
) -> None:
    class Parser:
        @staticmethod
        def parse_args():
            return params

    monkeypatch.setattr(runtime, "build_argument_parser", lambda: Parser())
    monkeypatch.setattr(runtime, "validate_run_inputs", lambda _params: None)
    monkeypatch.setattr(
        runtime,
        "preflight_method_inputs",
        lambda _params: {"genes": []},
    )
    monkeypatch.setattr(
        "coreenrich.option_specs.ensure_organism",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "coreenrich.lea_paths.begin_network_session",
        lambda: "session",
    )

    def create_output(_method, _path):
        run_dir.mkdir(parents=True, exist_ok=True)
        return str(run_dir)

    monkeypatch.setattr(runtime, "setup_output_directory", create_output)
    monkeypatch.setattr(
        runtime,
        "initialize_client",
        lambda *_args, **_kwargs: (object(), False, "gpt-test"),
    )
    monkeypatch.setattr(
        runtime,
        "_build_model_identity",
        lambda params, **_kwargs: {
            "requested": params.model,
            "exact_model": "gpt-test",
            "backend": "openai",
        },
    )


def test_runtime_resume_rejects_run_held_by_an_active_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source = tmp_path / "study.zip"
    source.write_bytes(b"input")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    original = _params(source)
    original.output_dir = str(run_dir)
    runtime.save_run_params(str(run_dir), original)
    InferenceCheckpoint.create(run_dir, original)
    holder = RunDirectoryLease.acquire(run_dir, resume=False)
    resume_params = argparse.Namespace(
        resume=str(run_dir),
        key="test-key",
        hf_token="",
    )
    _patch_main_boundaries(monkeypatch, resume_params, run_dir)
    try:
        with pytest.raises(RunActiveError, match="already active"):
            runtime.main()
    finally:
        runtime.release_run_directory_lease()
        holder.release()


def test_sequential_cli_resume_reruns_preprocessing_and_skips_verified_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from coreenrich import lea_io, lea_lm
    from coreenrich.resource_limits import clear_run_budget

    source = tmp_path / "study.zip"
    source.write_bytes(b"input")
    run_dir = tmp_path / "run"
    params = _params(source)
    params.model = "gpt-4.1"
    calls: list[str] = []
    preprocessing = {"count": 0}

    def deterministic_preprocessing(_params):
        preprocessing["count"] += 1
        return {
            "Cluster_0": {
                "gene_sets": ["SET"],
                "gene_count": 1,
                "core_genes": {"TP53": "tumor suppressor"},
                "direction": 1,
            }
        }

    def complete_response(*_args, **_kwargs):
        calls.append("call")
        index = len(calls)
        return {
            "response": f"complete response {index}",
            "reasoning": "",
            "finish_reason": "stop",
        }, ""

    monkeypatch.setattr(lea_lm, "main", deterministic_preprocessing)
    monkeypatch.setattr(runtime, "_query_and_process", complete_response)
    _patch_main_boundaries(monkeypatch, params, run_dir)
    try:
        assert runtime.main() == 0
        assert len(calls) == 3
        runtime.release_run_directory_lease()

        resume_params = argparse.Namespace(
            resume=str(run_dir),
            key="test-key",
            hf_token="",
        )
        _patch_main_boundaries(monkeypatch, resume_params, run_dir)
        monkeypatch.setattr(
            runtime,
            "_query_and_process",
            lambda *_args, **_kwargs: pytest.fail(
                "verified checkpoint items must be skipped"
            ),
        )
        assert runtime.main() == 0
        assert preprocessing["count"] == 2
        assert len(calls) == 3
    finally:
        runtime.release_run_directory_lease()
        clear_run_budget()
        lea_io.clear_run_log()


def test_provider_failure_after_checkpoint_emits_partial_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from coreenrich import lea_io, lea_lm
    from coreenrich.resource_limits import clear_run_budget

    source = tmp_path / "study.zip"
    source.write_bytes(b"input")
    run_dir = tmp_path / "run"
    params = _params(source)
    params.model = "gpt-4.1"
    monkeypatch.setattr(
        lea_lm,
        "main",
        lambda _params: {
            "Cluster_0": {
                "gene_sets": ["SET"],
                "gene_count": 1,
                "core_genes": {"TP53": "tumor suppressor"},
                "direction": 1,
            }
        },
    )
    calls = {"count": 0}

    def fail_after_analysis(*_args, **_kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            return {
                "response": "checkpointed analysis",
                "reasoning": "",
                "finish_reason": "stop",
            }, ""
        raise ExternalServiceError("provider unavailable")

    monkeypatch.setattr(runtime, "_query_and_process", fail_after_analysis)
    _patch_main_boundaries(monkeypatch, params, run_dir)
    try:
        with pytest.raises(ExternalServiceError, match="provider unavailable"):
            runtime.main()
    finally:
        runtime.release_run_directory_lease()
        clear_run_budget()
        lea_io.clear_run_log()

    checkpoint = json.loads(
        (run_dir / CHECKPOINT_FILENAME).read_text(encoding="utf-8")
    )
    completed = [
        item
        for item in checkpoint["items"].values()
        if item["completion"]["complete"] is True
    ]
    assert [item["stage"] for item in completed] == ["analysis"]
    assert checkpoint["status"] == "partial"
    assert checkpoint["partial_stage"] == "summary"
    report = json.loads(
        (run_dir / "LEA_Cluster_Analysis.json").read_text(encoding="utf-8")
    )
    status = json.loads((run_dir / "run-status.json").read_text(encoding="utf-8"))
    assert report["run_status"] == "partial"
    assert report["analysis"]["Cluster_0"]["response"] == "checkpointed analysis"
    assert status["status"] == "partial"
    assert status["stage"] == "summary"


def test_annotate_self_assessment_uses_completed_integration_and_is_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from coreenrich import lea_io, utils
    from coreenrich.resource_limits import clear_run_budget

    source = tmp_path / "sets.gmt"
    source.write_text("SET\tdescription\tTP53\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    params = _params(source)
    params.method = "annotate"
    params.model = "gpt-4.1"
    params.self_assess = True
    monkeypatch.setattr(utils, "load_humannet_for_params", lambda _params: None)
    monkeypatch.setattr(
        utils,
        "subcluster_genes",
        lambda **_kwargs: {
            "subcluster_0": {
                "gene_count": 1,
                "genes": {"TP53": "tumor suppressor"},
            }
        },
    )
    observed_assessment_prompts: list[str] = []

    def staged_response(
        _client,
        _model,
        _is_llamacpp,
        _exact_model,
        system_prompt,
        user_prompt,
        _seed,
        _temp,
    ):
        if system_prompt == runtime.annotation_subcluster_system_prompt:
            response = "Subcluster mechanism."
        elif system_prompt == runtime.annotation_integration_system_prompt:
            response = "Integrated set mechanism.\nProposed Name: P53 program"
        elif system_prompt == runtime.self_assess_system_prompt:
            observed_assessment_prompts.append(user_prompt)
            response = "Assessment of the integrated mechanism."
        else:
            pytest.fail(f"unexpected inference stage: {system_prompt}")
        return {
            "response": response,
            "reasoning": "",
            "finish_reason": "stop",
        }, response

    monkeypatch.setattr(runtime, "_query_and_process", staged_response)
    _patch_main_boundaries(monkeypatch, params, run_dir)
    try:
        assert runtime.main() == 0
    finally:
        runtime.release_run_directory_lease()
        clear_run_budget()
        lea_io.clear_run_log()

    manifest = json.loads(
        (run_dir / "annotate-reports.json").read_text(encoding="utf-8")
    )
    report = json.loads(
        (run_dir / manifest["reports"][0]["json"]).read_text(encoding="utf-8")
    )
    entry = report["analysis"]["SET"]
    assert observed_assessment_prompts
    assert "Integrated set mechanism." in observed_assessment_prompts[0]
    assert (
        entry["self_assessment"]["response"]
        == "Assessment of the integrated mechanism."
    )
    checkpoint = json.loads(
        (run_dir / CHECKPOINT_FILENAME).read_text(encoding="utf-8")
    )
    stages = {item["stage"] for item in checkpoint["items"].values()}
    assert stages == {"subcluster", "integration", "assessment"}
    assert checkpoint["status"] == "complete"
