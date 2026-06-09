"""Tests for cached model removal (GGUF files, HF hub dirs, path/fit metadata)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from coreenrich import lea_paths, model_catalog
from coreenrich.gguf_utils import model_has_cache_artifacts, remove_cached_model_artifacts
from coreenrich.llama_fit import set_cached_fit_for_model


@pytest.fixture()
def writable_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(lea_paths, "app_writable_root", lambda: tmp_path)
    model_catalog.reload_model_catalog()
    return tmp_path


def test_remove_cached_model_clears_gguf_hf_dir_and_metadata(
    writable_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_id = "google/gemma-4-E2B-it-qat-q4_0-gguf"
    filename = "gemma-4-E2B_q4_0-it.gguf"
    cache_root = lea_paths.get_model_cache_dir()
    repo_cache = cache_root / "models--google--gemma-4-E2B-it-qat-q4_0-gguf"
    snapshot = repo_cache / "snapshots" / "abc123" / filename
    blob = repo_cache / "blobs" / "deadbeef"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(b"gguf")
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"blob")
    (repo_cache / "refs").mkdir(parents=True)
    (repo_cache / "refs" / "main").write_text("abc123", encoding="utf-8")

    model_catalog.save_downloaded_model_path(repo_id, str(snapshot))
    set_cached_fit_for_model(repo_id, {"n_ctx": 4096})

    assert model_has_cache_artifacts("gemma4-e2b")
    removed, errors = remove_cached_model_artifacts("gemma4-e2b")
    assert errors == []
    assert removed >= 1
    assert not repo_cache.exists()
    assert model_catalog.get_downloaded_model_path(repo_id) is None
    assert not model_has_cache_artifacts("gemma4-e2b")

    fit_path = lea_paths.get_model_fit_cache_path()
    payload = json.loads(fit_path.read_text(encoding="utf-8"))
    assert repo_id not in payload


def test_remove_cached_model_clears_orphan_hf_blob_dir(
    writable_root: Path,
) -> None:
    repo_id = "google/gemma-4-31B-it-qat-q4_0-gguf"
    cache_root = lea_paths.get_model_cache_dir()
    repo_cache = cache_root / "models--google--gemma-4-31B-it-qat-q4_0-gguf"
    blob = repo_cache / "blobs" / "0374ce7b0124db9ba96fc649e835c531"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"leftover-blob")
    stale_snapshot = (
        repo_cache
        / "snapshots"
        / "4a311c5261daa0702f80836f8866114943651ab0"
        / "gemma-4-31B_q4_0-it.gguf"
    )
    model_catalog.save_downloaded_model_path(repo_id, str(stale_snapshot))

    assert model_has_cache_artifacts("gemma4-31b")
    removed, errors = remove_cached_model_artifacts("gemma4-31b")
    assert errors == []
    assert removed >= 1
    assert not repo_cache.exists()
    assert model_catalog.get_downloaded_model_path(repo_id) is None
    assert not model_has_cache_artifacts("gemma4-31b")
