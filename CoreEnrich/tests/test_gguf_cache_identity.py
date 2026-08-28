"""Repository, revision, and digest identity tests for cached GGUF models."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from coreenrich import lea_paths, model_catalog
from coreenrich.gguf_utils import (
    ModelCacheIntegrityError,
    find_cached_gguf_for_repo,
)
from coreenrich.llama_fit import get_cached_fit_for_model, set_cached_fit_for_model


@pytest.fixture()
def isolated_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(lea_paths, "app_writable_root", lambda: tmp_path)
    model_catalog.reload_model_catalog()
    return lea_paths.get_model_cache_dir()


def _snapshot(
    cache_root: Path,
    repo_id: str,
    revision: str,
    filename: str,
    content: bytes,
) -> Path:
    repo_cache = cache_root / f"models--{repo_id.replace('/', '--')}"
    path = repo_cache / "snapshots" / revision / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _set_main_ref(cache_root: Path, repo_id: str, revision: str) -> None:
    ref = (
        cache_root
        / f"models--{repo_id.replace('/', '--')}"
        / "refs"
        / "main"
    )
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(revision, encoding="utf-8")


def test_find_cached_prefers_refs_main_and_persists_identity(
    isolated_cache: Path,
):
    repo_id = "owner/model"
    filename = "shared.gguf"
    _snapshot(isolated_cache, repo_id, "rev-a", filename, b"old")
    current = _snapshot(isolated_cache, repo_id, "rev-b", filename, b"current")
    _set_main_ref(isolated_cache, repo_id, "rev-b")

    found = find_cached_gguf_for_repo(
        repo_id, filename, cache_dir=str(isolated_cache)
    )

    assert found is not None
    assert Path(found).resolve() == current.resolve()
    record = model_catalog.get_downloaded_model_record(repo_id)
    assert record is not None
    assert record["filename"] == filename
    assert record["revision"] == "rev-b"
    assert record["sha256"] == hashlib.sha256(b"current").hexdigest()


def test_find_cached_rejects_ambiguous_snapshots_without_ref(
    isolated_cache: Path,
):
    repo_id = "owner/model"
    filename = "shared.gguf"
    _snapshot(isolated_cache, repo_id, "rev-a", filename, b"a")
    _snapshot(isolated_cache, repo_id, "rev-b", filename, b"b")

    assert (
        find_cached_gguf_for_repo(
            repo_id, filename, cache_dir=str(isolated_cache)
        )
        is None
    )
    assert model_catalog.get_downloaded_model_record(repo_id) is None


def test_find_cached_rejects_recorded_digest_mismatch(isolated_cache: Path):
    repo_id = "owner/model"
    filename = "shared.gguf"
    current = _snapshot(isolated_cache, repo_id, "rev-a", filename, b"trusted")
    _set_main_ref(isolated_cache, repo_id, "rev-a")
    assert find_cached_gguf_for_repo(
        repo_id, filename, cache_dir=str(isolated_cache)
    )

    current.write_bytes(b"tampered-content")

    with pytest.raises(ModelCacheIntegrityError, match="digest mismatch"):
        find_cached_gguf_for_repo(
            repo_id, filename, cache_dir=str(isolated_cache)
        )


def test_new_revision_invalidates_repo_fit_cache(isolated_cache: Path):
    repo_id = "owner/model"
    filename = "shared.gguf"
    _snapshot(isolated_cache, repo_id, "rev-a", filename, b"first")
    _set_main_ref(isolated_cache, repo_id, "rev-a")
    assert find_cached_gguf_for_repo(
        repo_id, filename, cache_dir=str(isolated_cache)
    )
    set_cached_fit_for_model(repo_id, {"n_ctx": 4096})
    assert get_cached_fit_for_model(repo_id) is not None

    current = _snapshot(isolated_cache, repo_id, "rev-b", filename, b"second")
    _set_main_ref(isolated_cache, repo_id, "rev-b")
    found = find_cached_gguf_for_repo(
        repo_id, filename, cache_dir=str(isolated_cache)
    )

    assert found is not None
    assert Path(found).resolve() == current.resolve()
    assert get_cached_fit_for_model(repo_id) is None


def test_configure_huggingface_hub_env_disables_windows_symlink_warning(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("HF_HUB_DISABLE_PROGRESS_BARS", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_SYMLINKS_WARNING", raising=False)

    from coreenrich.gguf_utils import configure_huggingface_hub_env

    configure_huggingface_hub_env()
    assert os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] == "1"
    assert os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] == "1"


def test_configure_huggingface_hub_env_preserves_user_overrides(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("HF_HUB_DISABLE_PROGRESS_BARS", "0")
    monkeypatch.setenv("HF_HUB_DISABLE_SYMLINKS_WARNING", "0")

    from coreenrich.gguf_utils import configure_huggingface_hub_env

    configure_huggingface_hub_env()
    assert os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] == "0"
    assert os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] == "0"
