"""Repository, revision, and digest identity tests for cached GGUF models."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from coreenrich import lea_paths, model_catalog
from coreenrich.gguf_utils import (
    ModelCacheIntegrityError,
    _persist_artifact_identity,
    find_cached_gguf_for_repo,
)
from coreenrich.llama_fit import (
    fit_cache_key_for_artifact,
    get_cached_fit_for_model,
    set_cached_fit_for_model,
)


REV_A = "a" * 40
REV_B = "b" * 40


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


def _record_verified(cache_root: Path, repo_id: str, path: Path) -> dict:
    repo_cache = cache_root / f"models--{repo_id.replace('/', '--')}"
    return _persist_artifact_identity(repo_id, path, repo_cache)


def test_find_cached_rejects_unverified_first_use(
    isolated_cache: Path,
):
    repo_id = "owner/model"
    filename = "shared.gguf"
    _snapshot(isolated_cache, repo_id, REV_A, filename, b"local-only")
    _set_main_ref(isolated_cache, repo_id, REV_A)

    found = find_cached_gguf_for_repo(
        repo_id, filename, cache_dir=str(isolated_cache)
    )

    assert found is None
    assert model_catalog.get_downloaded_model_record(repo_id) is None


def test_find_cached_rejects_ambiguous_snapshots_without_ref(
    isolated_cache: Path,
):
    repo_id = "owner/model"
    filename = "shared.gguf"
    _snapshot(isolated_cache, repo_id, REV_A, filename, b"a")
    _snapshot(isolated_cache, repo_id, REV_B, filename, b"b")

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
    current = _snapshot(isolated_cache, repo_id, REV_A, filename, b"trusted")
    _set_main_ref(isolated_cache, repo_id, REV_A)
    _record_verified(isolated_cache, repo_id, current)
    assert find_cached_gguf_for_repo(
        repo_id, filename, cache_dir=str(isolated_cache)
    )

    current.write_bytes(b"tampered-content")

    with pytest.raises(ModelCacheIntegrityError, match="digest mismatch"):
        find_cached_gguf_for_repo(
            repo_id, filename, cache_dir=str(isolated_cache)
        )


def test_find_cached_hashes_when_size_and_mtime_are_unchanged(
    isolated_cache: Path,
):
    repo_id = "owner/model"
    filename = "shared.gguf"
    current = _snapshot(isolated_cache, repo_id, REV_A, filename, b"aaaa")
    _set_main_ref(isolated_cache, repo_id, REV_A)
    _record_verified(isolated_cache, repo_id, current)
    assert find_cached_gguf_for_repo(
        repo_id, filename, cache_dir=str(isolated_cache)
    )
    record = model_catalog.get_downloaded_model_record(repo_id)
    assert record is not None
    current.write_bytes(b"bbbb")
    os.utime(current, ns=(int(record["mtime_ns"]), int(record["mtime_ns"])))

    assert current.stat().st_size == record["size"]
    assert current.stat().st_mtime_ns == record["mtime_ns"]
    with pytest.raises(ModelCacheIntegrityError, match="digest mismatch"):
        find_cached_gguf_for_repo(
            repo_id, filename, cache_dir=str(isolated_cache)
        )


def test_status_listing_does_not_reread_a_size_and_mtime_match(
    isolated_cache: Path,
):
    from coreenrich.model_download import READY, inspect_model_status

    repo_id = "owner/model"
    filename = "shared.gguf"
    current = _snapshot(isolated_cache, repo_id, REV_A, filename, b"aaaa")
    _set_main_ref(isolated_cache, repo_id, REV_A)
    _record_verified(isolated_cache, repo_id, current)
    assert find_cached_gguf_for_repo(
        repo_id, filename, cache_dir=str(isolated_cache)
    )
    record = model_catalog.get_downloaded_model_record(repo_id)
    assert record is not None
    current.write_bytes(b"bbbb")
    os.utime(current, ns=(int(record["mtime_ns"]), int(record["mtime_ns"])))

    status = inspect_model_status(repo_id, filename, cache_dir=str(isolated_cache))
    assert status.state == READY
    with pytest.raises(ModelCacheIntegrityError, match="digest mismatch"):
        find_cached_gguf_for_repo(
            repo_id, filename, cache_dir=str(isolated_cache)
        )


def test_find_cached_accepts_a_nested_gguf_path(isolated_cache: Path):
    repo_id = "owner/model"
    filename = "nested/model.gguf"
    revision = "c" * 40
    _snapshot(isolated_cache, repo_id, revision, "other/model.gguf", b"other")
    current = _snapshot(isolated_cache, repo_id, revision, filename, b"nested")
    _record_verified(isolated_cache, repo_id, current)

    found = find_cached_gguf_for_repo(
        repo_id, filename, cache_dir=str(isolated_cache), revision=revision
    )

    assert found is not None
    assert Path(found).read_bytes() == b"nested"
    assert Path(found).resolve() == current.resolve()
    record = model_catalog.get_downloaded_model_record(repo_id)
    assert record is not None
    assert record["filename"] == filename


def test_new_revision_invalidates_repo_fit_cache(isolated_cache: Path):
    repo_id = "owner/model"
    filename = "shared.gguf"
    first = _snapshot(isolated_cache, repo_id, REV_A, filename, b"first")
    _set_main_ref(isolated_cache, repo_id, REV_A)
    first_identity = _record_verified(isolated_cache, repo_id, first)
    assert find_cached_gguf_for_repo(
        repo_id, filename, cache_dir=str(isolated_cache)
    )
    first_key = fit_cache_key_for_artifact(
        repo_id,
        filename,
        first_identity["revision"],
        first_identity["sha256"],
    )
    set_cached_fit_for_model(first_key, {"n_ctx": 4096})
    assert get_cached_fit_for_model(first_key) is not None

    current = _snapshot(isolated_cache, repo_id, REV_B, filename, b"second")
    _set_main_ref(isolated_cache, repo_id, REV_B)
    _record_verified(isolated_cache, repo_id, current)
    found = find_cached_gguf_for_repo(
        repo_id, filename, cache_dir=str(isolated_cache)
    )

    assert found is not None
    assert Path(found).resolve() == current.resolve()
    assert get_cached_fit_for_model(first_key) is None


def _blob_symlink(snapshot: Path, blob: Path) -> None:
    """Link a snapshot name at one blob. Skip where the OS cannot symlink."""
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    try:
        snapshot.symlink_to(os.path.relpath(blob, snapshot.parent))
    except OSError as exc:
        pytest.skip(f"symlinks are not available: {exc}")
    assert snapshot.is_symlink()
    assert os.path.samestat(snapshot.stat(), blob.stat())


@pytest.mark.parametrize("shared", [False, True], ids=["repo-blobs", "cache-blobs"])
def test_find_cached_keeps_commit_for_a_blob_symlink(
    isolated_cache: Path, shared: bool
):
    """The snapshot name is the commit. The bytes stay in the one blob."""
    repo_id = "owner/model"
    filename = "model.gguf"
    revision = "a" * 40
    content = b"shared-blob" if shared else b"repo-blob"
    digest = hashlib.sha256(content).hexdigest()
    repo = isolated_cache / "models--owner--model"
    blob = (isolated_cache if shared else repo) / "blobs" / digest
    blob.parent.mkdir(parents=True)
    blob.write_bytes(content)
    snapshot = repo / "snapshots" / revision / filename
    _blob_symlink(snapshot, blob)
    _record_verified(isolated_cache, repo_id, snapshot)

    found = find_cached_gguf_for_repo(
        repo_id, filename, cache_dir=str(isolated_cache), revision=revision
    )

    assert found is not None
    found_path = Path(found)
    assert found_path.is_symlink()
    assert os.path.samestat(found_path.stat(), blob.stat())
    assert found_path.read_bytes() == content
    record = model_catalog.get_downloaded_model_record(repo_id)
    assert record is not None
    assert record["revision"] == revision
    assert record["sha256"] == digest


def test_find_cached_keeps_one_copy_through_an_xet_blob_chain(isolated_cache: Path):
    """Xet keeps one file. The recorded digest is the repo blob, not the xet id."""
    repo_id = "owner/model"
    filename = "model.gguf"
    revision = "d" * 40
    content = b"xet-bytes"
    digest = hashlib.sha256(content).hexdigest()
    xet_hash = "f" * 64
    repo = isolated_cache / "models--owner--model"
    shared = isolated_cache / "blobs" / xet_hash[:2] / xet_hash
    shared.parent.mkdir(parents=True)
    shared.write_bytes(content)
    etag = repo / "blobs" / digest
    etag.parent.mkdir(parents=True)
    try:
        etag.symlink_to(os.path.relpath(shared, etag.parent))
    except OSError as exc:
        pytest.skip(f"symlinks are not available: {exc}")
    snapshot = repo / "snapshots" / revision / filename
    _blob_symlink(snapshot, etag)
    _record_verified(isolated_cache, repo_id, snapshot)

    found = find_cached_gguf_for_repo(
        repo_id, filename, cache_dir=str(isolated_cache), revision=revision
    )

    assert found is not None
    found_path = Path(found)
    assert found_path.is_symlink()
    assert etag.is_symlink()
    assert os.path.samestat(found_path.stat(), shared.stat())
    regular = [
        item
        for item in isolated_cache.rglob("*")
        if item.is_file() and not item.is_symlink()
    ]
    assert regular == [shared]
    record = model_catalog.get_downloaded_model_record(repo_id)
    assert record is not None
    assert record["revision"] == revision
    assert record["sha256"] == digest
    assert record["sha256"] != xet_hash


def test_find_cached_ignores_a_partial_snapshot(isolated_cache: Path):
    repo_id = "owner/model"
    filename = "model.gguf"
    revision = "e" * 40
    snapshot = _snapshot(isolated_cache, repo_id, revision, filename, b"partial")
    Path(str(snapshot) + ".incomplete").write_bytes(b"partial")

    assert (
        find_cached_gguf_for_repo(
            repo_id, filename, cache_dir=str(isolated_cache), revision=revision
        )
        is None
    )


def test_find_cached_ignores_a_partial_etag(isolated_cache: Path):
    """A partial download sits beside ``blobs/<etag>``, not the Xet file."""
    repo_id = "owner/model"
    filename = "model.gguf"
    revision = "f" * 40
    content = b"etag-partial"
    digest = hashlib.sha256(content).hexdigest()
    xet_hash = "a" * 64
    repo = isolated_cache / "models--owner--model"
    shared = isolated_cache / "blobs" / xet_hash[:2] / xet_hash
    shared.parent.mkdir(parents=True)
    shared.write_bytes(content)
    etag = repo / "blobs" / digest
    etag.parent.mkdir(parents=True)
    try:
        etag.symlink_to(os.path.relpath(shared, etag.parent))
    except OSError as exc:
        pytest.skip(f"symlinks are not available: {exc}")
    snapshot = repo / "snapshots" / revision / filename
    _blob_symlink(snapshot, etag)
    Path(str(etag) + ".incomplete").write_bytes(b"partial")

    assert (
        find_cached_gguf_for_repo(
            repo_id, filename, cache_dir=str(isolated_cache), revision=revision
        )
        is None
    )


def test_find_cached_rejects_snapshot_symlink_outside_the_cache(
    isolated_cache: Path, tmp_path: Path
):
    repo_id = "owner/model"
    filename = "model.gguf"
    revision = "b" * 40
    outside = tmp_path / "outside.gguf"
    outside.write_bytes(b"not-a-cache-blob")
    snapshot = (
        isolated_cache
        / "models--owner--model"
        / "snapshots"
        / revision
        / filename
    )
    _blob_symlink(snapshot, outside)

    assert (
        find_cached_gguf_for_repo(
            repo_id, filename, cache_dir=str(isolated_cache), revision=revision
        )
        is None
    )
    assert model_catalog.get_downloaded_model_record(repo_id) is None


def test_resolve_snapshot_file_returns_the_symlink(
    isolated_cache: Path,
):
    from coreenrich.model_download import resolve_snapshot_file

    filename = "model.gguf"
    revision = "c" * 40
    content = b"pinned-snapshot"
    digest = hashlib.sha256(content).hexdigest()
    blob = isolated_cache / "blobs" / digest
    blob.parent.mkdir(parents=True)
    blob.write_bytes(content)
    repo_cache = isolated_cache / "models--owner--model"
    snapshot = repo_cache / "snapshots" / revision / filename
    _blob_symlink(snapshot, blob)

    resolved = resolve_snapshot_file(snapshot, repo_cache, revision, filename)

    assert resolved == snapshot
    assert resolved.is_symlink()
    assert os.path.samestat(resolved.stat(), blob.stat())
    assert resolved.read_bytes() == content


def test_remove_partial_download_drops_an_unreferenced_xet_blob(
    isolated_cache: Path,
) -> None:
    from coreenrich.model_download import remove_partial_download, write_download_status

    repo_id = "owner/model"
    filename = "model.gguf"
    revision = "d" * 40
    content = b"xet-bytes"
    digest = hashlib.sha256(content).hexdigest()
    xet_hash = "f" * 64
    repo = isolated_cache / "models--owner--model"
    shared = isolated_cache / "blobs" / xet_hash[:2] / xet_hash
    shared.parent.mkdir(parents=True)
    shared.write_bytes(content)
    refs = shared.with_name(shared.name + ".refs")
    refs.write_bytes(b"manifest")
    etag = repo / "blobs" / digest
    etag.parent.mkdir(parents=True)
    try:
        etag.symlink_to(os.path.relpath(shared, etag.parent))
    except OSError as exc:
        pytest.skip(f"symlinks are not available: {exc}")
    snapshot = repo / "snapshots" / revision / filename
    _blob_symlink(snapshot, etag)
    write_download_status(
        isolated_cache,
        {
            "repo_id": repo_id,
            "filename": filename,
            "state": "interrupted",
            "revision": revision,
            "etag": digest,
        },
    )

    assert remove_partial_download(repo_id, filename, cache_dir=str(isolated_cache))
    assert not shared.exists()
    assert not refs.exists()
    assert not (isolated_cache / "blobs" / xet_hash[:2]).exists()
    assert not snapshot.exists()
    assert not etag.exists()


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
