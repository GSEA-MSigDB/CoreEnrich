"""Input hashing, model identity, and report provenance."""

import argparse
import hashlib
import json
from pathlib import Path

import pytest

from coreenrich import runtime
from coreenrich.run_provenance import file_sha256
from coreenrich.workflow import ModelSetupError


def _params(input_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        method="lea",
        zip=str(input_path),
        gct=None,
        model="phi4",
        model_compute="automatic",
        n_ctx=None,
        n_gpu_layers=None,
        system_reserve_memory_pct=None,
        geneinfo="none",
        organism="human",
        nes_mode="value",
        nes_percentile=15,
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
        external_data_services=[],
        run_budget=None,
    )


def test_file_sha256_hashes_bytes_after_legacy_64mib_boundary(tmp_path: Path):
    first = tmp_path / "first.bin"
    second = tmp_path / "second.bin"
    boundary = 64 * 1024 * 1024
    for path, ending in ((first, b"A"), (second, b"B")):
        with open(path, "wb") as handle:
            handle.write(b"same-prefix")
            handle.seek(boundary)
            handle.write(ending)

    assert file_sha256(first) != file_sha256(second)
    with open(first, "rb") as handle:
        assert file_sha256(first) == hashlib.sha256(handle.read()).hexdigest()


def test_model_identity_rehashes_local_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"tampered")
    monkeypatch.setattr(
        runtime,
        "get_downloaded_model_record",
        lambda _repo, _filename=None: {
            "revision": "revision-1",
            "filename": model.name,
            "sha256": hashlib.sha256(b"trusted").hexdigest(),
            "size": len(b"trusted"),
        },
    )
    with pytest.raises(ModelSetupError, match="no longer matches"):
        runtime._build_model_identity(
            argparse.Namespace(model="phi4", seed=1, temp=0.1),
            is_llamacpp=True,
            exact_model="phi4",
            repo_id="owner/model",
            model_path=str(model),
            client=argparse.Namespace(_current_fit={}),
        )


def test_model_identity_skips_rehash_when_size_and_mtime_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    model = tmp_path / "model.gguf"
    payload = b"trusted-weights"
    model.write_bytes(payload)
    stat_result = model.stat()
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(
        runtime,
        "get_downloaded_model_record",
        lambda _repo, _filename=None: {
            "revision": "revision-1",
            "filename": model.name,
            "sha256": digest,
            "size": stat_result.st_size,
            "mtime_ns": stat_result.st_mtime_ns,
        },
    )

    def _unexpected_hash(_path):
        raise AssertionError("unchanged size and mtime should not be rehashed")

    monkeypatch.setattr(runtime, "file_sha256", _unexpected_hash)
    identity = runtime._build_model_identity(
        argparse.Namespace(model="phi4", seed=1, temp=0.1),
        is_llamacpp=True,
        exact_model="phi4",
        repo_id="owner/model",
        model_path=str(model),
        client=argparse.Namespace(_current_fit={}),
    )
    assert identity["sha256"] == digest


def test_model_identity_uses_final_generation_fit_after_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    model = tmp_path / "model.gguf"
    payload = b"trusted-weights"
    model.write_bytes(payload)
    stat_result = model.stat()
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(
        runtime,
        "get_downloaded_model_record",
        lambda _repo, _filename=None: {
            "revision": "revision-1",
            "filename": model.name,
            "sha256": digest,
            "size": stat_result.st_size,
            "mtime_ns": stat_result.st_mtime_ns,
        },
    )
    client = argparse.Namespace(
        _current_fit={"n_ctx": 2048, "n_gpu_layers": 16},
        _last_generation_fit={"n_ctx": 4096, "n_gpu_layers": 8},
    )

    identity = runtime._build_model_identity(
        argparse.Namespace(model="phi4", seed=1, temp=0.1),
        is_llamacpp=True,
        exact_model="phi4",
        repo_id="owner/model",
        model_path=str(model),
        client=client,
    )

    assert identity["fit"] == {"n_ctx": 4096, "n_gpu_layers": 8}
    assert identity["active_fit"] == {"n_ctx": 2048, "n_gpu_layers": 16}


def test_saved_report_renders_provenance(tmp_path: Path):
    source = tmp_path / "study.zip"
    source.write_bytes(b"input")
    params = _params(source)
    params.output_dir = str(tmp_path)
    params.model_identity = {
        "requested": "phi4",
        "exact_model": "phi4",
        "backend": "llama.cpp",
        "repo_id": "owner/model",
        "revision": "revision-1",
        "sha256": "c" * 64,
    }

    runtime.save_analysis_results(
        str(tmp_path),
        "analysis",
        {
            "themes": "theme",
            "themes_reasoning": "",
            "analysis": {
                "Cluster_0": {
                    "response": "answer",
                    "reasoning": "",
                    "summary": "summary",
                    "finish_reason": "stop",
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                    },
                }
            },
        },
        params,
    )

    payload = json.loads((tmp_path / "analysis.json").read_text(encoding="utf-8"))
    html = (tmp_path / "analysis.html").read_text(encoding="utf-8")
    assert payload["provenance"]["inputs"][0]["sha256"] == hashlib.sha256(
        b"input"
    ).hexdigest()
    assert payload["provenance"]["model_identity"]["revision"] == "revision-1"
    assert payload["provenance"]["run_params"]["cluster_method"] == "jaccard"
    assert payload["provenance"]["finish_reasons"] == ["stop"]
    assert payload["provenance"]["usage"][0]["total_tokens"] == 15
    assert "Run provenance" in html
    assert "revision-1" in html
