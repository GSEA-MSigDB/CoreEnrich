"""Tests for cached model removal (GGUF files, HF hub dirs, path/fit metadata)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from coreenrich import lea_paths, model_catalog
from coreenrich.gguf_utils import model_has_cache_artifacts, remove_cached_model_artifacts
from coreenrich.llama_fit import fit_cache_key_for_artifact, set_cached_fit_for_model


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
    pin = model_catalog.LLAMACPP_MODELS["gemma4-e2b"]["revision"]
    repo_cache = cache_root / "models--google--gemma-4-E2B-it-qat-q4_0-gguf"
    snapshot = repo_cache / "snapshots" / pin / filename
    blob = repo_cache / "blobs" / "deadbeef"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(b"gguf")
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"blob")
    (repo_cache / "refs").mkdir(parents=True)
    (repo_cache / "refs" / "main").write_text("abc123", encoding="utf-8")

    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    stat_result = snapshot.stat()
    monkeypatch.setattr(
        model_catalog,
        "expected_sha256_for_repo",
        lambda _repo, _filename=None: digest,
    )
    model_catalog.save_downloaded_model_path(
        repo_id,
        str(snapshot),
        filename=filename,
        revision=pin,
        sha256=digest,
        size=stat_result.st_size,
        mtime_ns=stat_result.st_mtime_ns,
    )
    fit_key = fit_cache_key_for_artifact(repo_id, filename, pin, digest)
    set_cached_fit_for_model(fit_key, {"n_ctx": 4096})

    assert model_has_cache_artifacts("gemma4-e2b")
    removed, errors = remove_cached_model_artifacts("gemma4-e2b")
    assert errors == []
    assert removed >= 1
    assert not repo_cache.exists()
    assert model_catalog.get_downloaded_model_path(repo_id) is None
    assert not model_has_cache_artifacts("gemma4-e2b")

    fit_path = lea_paths.get_model_fit_cache_path()
    payload = json.loads(fit_path.read_text(encoding="utf-8"))
    assert fit_key not in payload


def test_remove_one_quant_leaves_another_file_in_the_same_repo(
    writable_root: Path,
) -> None:
    repo_id = "google/gemma-4-E2B-it-qat-q4_0-gguf"
    filename = "gemma-4-E2B_q4_0-it.gguf"
    cache_root = lea_paths.get_model_cache_dir()
    pin = model_catalog.LLAMACPP_MODELS["gemma4-e2b"]["revision"]
    repo_cache = cache_root / "models--google--gemma-4-E2B-it-qat-q4_0-gguf"
    snapshot = repo_cache / "snapshots" / pin / filename
    other = repo_cache / "snapshots" / pin / "other.gguf"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(b"gguf")
    other.write_bytes(b"other-quant")
    model_catalog.save_downloaded_model_path(
        repo_id, str(snapshot), filename=filename, revision=pin, sha256="ab" * 32
    )
    model_catalog.save_downloaded_model_path(
        repo_id,
        str(other),
        filename="other.gguf",
        revision=pin,
        sha256="cd" * 32,
    )

    removed, errors = remove_cached_model_artifacts("gemma4-e2b")
    assert errors == []
    assert removed >= 1
    assert not snapshot.exists()
    assert other.read_bytes() == b"other-quant"
    assert repo_cache.is_dir()
    assert model_catalog.get_downloaded_model_record(repo_id, filename) is None
    assert (
        model_catalog.get_downloaded_model_record(repo_id, "other.gguf")["sha256"]
        == "cd" * 32
    )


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

    assert not model_has_cache_artifacts("gemma4-31b")
    removed, errors = remove_cached_model_artifacts("gemma4-31b")
    assert errors == []
    assert removed >= 1
    assert not repo_cache.exists()
    assert model_catalog.get_downloaded_model_path(repo_id) is None
    assert not model_has_cache_artifacts("gemma4-31b")


def test_remove_cached_model_does_not_delete_other_repo_same_filename(
    writable_root: Path,
) -> None:
    filename = "gemma-4-E2B_q4_0-it.gguf"
    cache_root = lea_paths.get_model_cache_dir()
    own = (
        cache_root
        / "models--google--gemma-4-E2B-it-qat-q4_0-gguf"
        / "snapshots"
        / "abc"
    )
    other = cache_root / "models--owner--B" / "snapshots" / "xyz"
    own.mkdir(parents=True)
    other.mkdir(parents=True)
    own_file = own / filename
    other_file = other / filename
    own_file.write_bytes(b"own")
    other_file.write_bytes(b"other")

    removed, errors = remove_cached_model_artifacts("gemma4-e2b")
    assert errors == []
    assert removed >= 1
    assert not own_file.exists()
    assert other_file.exists()
    assert other_file.read_bytes() == b"other"


def test_find_cached_gguf_is_repo_scoped(writable_root: Path) -> None:
    from coreenrich.gguf_utils import find_cached_gguf_for_repo

    cache_root = lea_paths.get_model_cache_dir()
    revision = "a" * 40
    owner_a = cache_root / "models--owner--A" / "snapshots" / revision
    owner_a.mkdir(parents=True)
    shared = owner_a / "shared.gguf"
    shared.write_bytes(b"aaa")
    stat_result = shared.stat()
    model_catalog.save_downloaded_model_path(
        "owner/A",
        str(shared),
        filename="shared.gguf",
        revision=revision,
        sha256=hashlib.sha256(b"aaa").hexdigest(),
        size=stat_result.st_size,
        mtime_ns=stat_result.st_mtime_ns,
    )

    found = find_cached_gguf_for_repo(
        "owner/A", "shared.gguf", cache_dir=str(cache_root)
    )
    assert found is not None
    assert Path(found).resolve() == shared.resolve()
    assert (
        find_cached_gguf_for_repo(
            "owner/B", "shared.gguf", cache_dir=str(cache_root)
        )
        is None
    )


def test_mapped_path_outside_repo_cache_is_ignored(writable_root: Path) -> None:
    from coreenrich.gguf_utils import find_cached_gguf_for_repo

    cache_root = lea_paths.get_model_cache_dir()
    other = cache_root / "models--owner--B" / "snapshots" / "rev"
    other.mkdir(parents=True)
    foreign = other / "shared.gguf"
    foreign.write_bytes(b"bbb")
    model_catalog.save_downloaded_model_path("owner/A", str(foreign))

    assert (
        find_cached_gguf_for_repo(
            "owner/A", "shared.gguf", cache_dir=str(cache_root)
        )
        is None
    )


def test_leftover_hub_dir_without_gguf_is_not_cached(writable_root: Path) -> None:
    from coreenrich.gguf_utils import find_cached_gguf_for_repo

    repo_id = "google/gemma-4-E4B-it-qat-q4_0-gguf"
    filename = "gemma-4-E4B_q4_0-it.gguf"
    cache_root = lea_paths.get_model_cache_dir()
    repo_cache = cache_root / "models--google--gemma-4-E4B-it-qat-q4_0-gguf"
    blob = repo_cache / "blobs" / "partial"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"x" * 1024)
    empty = repo_cache / "snapshots" / "rev" / filename
    empty.parent.mkdir(parents=True)
    empty.write_bytes(b"")
    (repo_cache / "refs").mkdir(parents=True)
    (repo_cache / "refs" / "main").write_text("rev", encoding="utf-8")

    assert (
        find_cached_gguf_for_repo(repo_id, filename, cache_dir=str(cache_root))
        is None
    )
    assert not model_has_cache_artifacts("gemma4-e4b")


def test_new_download_clears_leftover_hub_dir_before_retry(
    writable_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from coreenrich.gguf_utils import ensure_model_available

    repo_id = "google/gemma-4-E4B-it-qat-q4_0-gguf"
    filename = "gemma-4-E4B_q4_0-it.gguf"
    cache_root = lea_paths.get_model_cache_dir()
    repo_cache = cache_root / "models--google--gemma-4-E4B-it-qat-q4_0-gguf"
    leftover = repo_cache / "blobs" / "partial"
    leftover.parent.mkdir(parents=True)
    leftover.write_bytes(b"stale")
    seen: list[bool] = []

    pin = model_catalog.LLAMACPP_MODELS["gemma4-e4b"]["revision"]
    payload = b"complete-gguf"

    def fake_download(**kwargs):
        seen.append(repo_cache.exists())
        assert kwargs["revision"] == pin
        snapshot = repo_cache / "snapshots" / pin / filename
        snapshot.parent.mkdir(parents=True)
        snapshot.write_bytes(payload)
        (repo_cache / "refs").mkdir(parents=True)
        (repo_cache / "refs" / "main").write_text(pin, encoding="utf-8")
        return str(snapshot)

    def fake_metadata(*_args, **_kwargs):
        return type(
            "Meta",
            (),
            {
                "size": len(payload),
                "etag": hashlib.sha256(payload).hexdigest(),
                "commit_hash": pin,
            },
        )()

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    monkeypatch.setattr("huggingface_hub.get_hf_file_metadata", fake_metadata)
    monkeypatch.setattr(
        model_catalog,
        "expected_sha256_for_repo",
        lambda _repo, _filename=None: hashlib.sha256(payload).hexdigest(),
    )
    monkeypatch.setattr(
        "huggingface_hub.utils.disable_progress_bars", lambda: None
    )

    found = ensure_model_available(repo_id, filename, cache_dir=str(cache_root))
    assert seen == [True]
    assert Path(found).name == filename
    assert model_has_cache_artifacts("gemma4-e4b")


def test_failed_download_discards_incomplete_hub_cache(
    writable_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from coreenrich.gguf_utils import ensure_model_available

    repo_id = "google/gemma-4-E4B-it-qat-q4_0-gguf"
    filename = "gemma-4-E4B_q4_0-it.gguf"
    cache_root = lea_paths.get_model_cache_dir()
    repo_cache = cache_root / "models--google--gemma-4-E4B-it-qat-q4_0-gguf"

    pin = model_catalog.LLAMACPP_MODELS["gemma4-e4b"]["revision"]
    partial = repo_cache / "blobs" / "abc.incomplete"

    def fake_download(**kwargs):
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_bytes(b"interrupted-xet-chunk")
        (repo_cache / "refs").mkdir(parents=True, exist_ok=True)
        raise RuntimeError(
            "File reconstruction error: CAS Client Error: connection interrupted"
        )

    def fake_metadata(*_args, **_kwargs):
        return type(
            "Meta",
            (),
            {"size": 100, "etag": "abc", "commit_hash": pin},
        )()

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    monkeypatch.setattr("huggingface_hub.get_hf_file_metadata", fake_metadata)
    monkeypatch.setattr(
        "huggingface_hub.utils.disable_progress_bars", lambda: None
    )

    from coreenrich.model_download import DownloadFailed

    with pytest.raises(DownloadFailed, match="reconstruction"):
        ensure_model_available(repo_id, filename, cache_dir=str(cache_root))

    assert partial.is_file()
    assert partial.read_bytes() == b"interrupted-xet-chunk"
    assert not model_has_cache_artifacts("gemma4-e4b")
    assert model_catalog.get_downloaded_model_path(repo_id) is None


def test_authoritative_metadata_adopts_a_complete_cached_gguf(
    writable_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from coreenrich.gguf_utils import ensure_model_available, find_cached_gguf_for_repo

    repo_id = "google/gemma-4-E4B-it-qat-q4_0-gguf"
    filename = "gemma-4-E4B_q4_0-it.gguf"
    cache_root = lea_paths.get_model_cache_dir()
    pin = model_catalog.LLAMACPP_MODELS["gemma4-e4b"]["revision"]
    repo_cache = cache_root / "models--google--gemma-4-E4B-it-qat-q4_0-gguf"
    snapshot = repo_cache / "snapshots" / pin / filename
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(b"complete-gguf")
    (repo_cache / "refs").mkdir(parents=True)
    (repo_cache / "refs" / "main").write_text("abc123", encoding="utf-8")

    def fail_if_called(**kwargs):
        raise AssertionError("complete cache should not re-download")

    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()

    def fake_metadata(*_args, **_kwargs):
        return type(
            "Meta",
            (),
            {"size": snapshot.stat().st_size, "etag": digest, "commit_hash": pin},
        )()

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fail_if_called)
    monkeypatch.setattr("huggingface_hub.get_hf_file_metadata", fake_metadata)
    monkeypatch.setattr(
        model_catalog,
        "expected_sha256_for_repo",
        lambda _repo, _filename=None: digest,
    )

    found = ensure_model_available(repo_id, filename, cache_dir=str(cache_root))
    assert Path(found).resolve() == snapshot.resolve()
    assert find_cached_gguf_for_repo(
        repo_id, filename, cache_dir=str(cache_root)
    )
    assert model_has_cache_artifacts("gemma4-e4b")


def _symlink(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(os.path.relpath(target, link.parent))
    except OSError as exc:
        pytest.skip(f"symlinks are not available: {exc}")


def test_remove_cached_model_drops_unreferenced_shared_blobs(
    writable_root: Path,
) -> None:
    cache_root = lea_paths.get_model_cache_dir()
    removed_hash = "ab" + "1" * 62
    kept_hash = "cd" + "2" * 62
    shared_hash = "ef" + "3" * 62
    removed_blob = cache_root / "blobs" / removed_hash[:2] / removed_hash
    kept_blob = cache_root / "blobs" / kept_hash[:2] / kept_hash
    shared_blob = cache_root / "blobs" / shared_hash[:2] / shared_hash
    removed_refs = removed_blob.with_name(removed_blob.name + ".refs")
    for blob, payload in (
        (removed_blob, b"only-e4b"),
        (kept_blob, b"only-e2b"),
        (shared_blob, b"both"),
    ):
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(payload)
    removed_refs.write_bytes(b"refs")

    def _link_repo(model_key: str, blob: Path, name: str) -> None:
        cfg = model_catalog.LLAMACPP_MODELS[model_key]
        repo = cache_root / f"models--{cfg['repo_id'].replace('/', '--')}"
        etag = repo / "blobs" / name
        _symlink(etag, blob)
        snapshot = repo / "snapshots" / cfg["revision"] / cfg["filename"]
        _symlink(snapshot, etag)

    _link_repo("gemma4-e4b", removed_blob, "a" * 64)
    _link_repo("gemma4-e4b", shared_blob, "b" * 64)
    _link_repo("gemma4-e2b", kept_blob, "c" * 64)
    _link_repo("gemma4-e2b", shared_blob, "d" * 64)

    removed, errors = remove_cached_model_artifacts("gemma4-e4b")
    assert errors == []
    assert removed >= 1
    assert not removed_blob.exists()
    assert not removed_refs.exists()
    assert not (cache_root / "blobs" / removed_hash[:2]).exists()
    assert kept_blob.read_bytes() == b"only-e2b"
    assert shared_blob.read_bytes() == b"both"
    e2b_repo = cache_root / "models--google--gemma-4-E2B-it-qat-q4_0-gguf"
    assert e2b_repo.is_dir()
    assert not (
        cache_root / "models--google--gemma-4-E4B-it-qat-q4_0-gguf"
    ).exists()


def test_cache_helpers_do_not_mutate_real_profile(
    writable_root: Path,
) -> None:
    real_map = Path.home() / ".coreenrich" / "model_paths.json"
    before = real_map.read_text(encoding="utf-8") if real_map.exists() else None
    repo_id = "google/gemma-4-E2B-it-qat-q4_0-gguf"
    model_catalog.save_downloaded_model_path(repo_id, str(writable_root / "x.gguf"))
    model_catalog.remove_downloaded_model_path(repo_id)
    after = real_map.read_text(encoding="utf-8") if real_map.exists() else None
    assert after == before
