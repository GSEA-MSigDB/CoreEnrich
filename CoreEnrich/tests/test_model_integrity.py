"""Focused regressions for model identity, cache containment, and download state."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from coreenrich import gguf_utils, lea_paths, llama_fit, model_catalog, model_download
from coreenrich.gguf_utils import (
    ModelIdentityPersistenceError,
    _hf_hub_repo_cache_dir,
    prove_repo_cache_delete_target,
    remove_cached_model_artifacts,
)
from coreenrich.llama_fit import (
    clear_cached_fit_for_model,
    fit_cache_key_for_artifact,
    get_cached_fit_for_model,
    set_cached_fit_for_model,
)
from coreenrich.model_download import (
    FAILED,
    INTERRUPTED,
    MAX_MODEL_BYTES,
    READY,
    DownloadCancelled,
    DownloadFailed,
    ModelMetadataPersistenceError,
    _status_path,
    download_model,
    inspect_model_status,
)
from coreenrich.model_identity import validate_hf_model_repo_id


@pytest.fixture()
def cache_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(lea_paths, "app_writable_root", lambda: tmp_path)
    model_catalog.reload_model_catalog()
    return lea_paths.get_model_cache_dir()


@pytest.mark.parametrize(
    "repo_id",
    [
        r"owner\repo",
        "C:/repo",
        "owner/repo:stream",
        "owner/repo/extra",
        "/owner/repo",
        "owner/repo/",
        "owner//repo",
        "owner/.",
        "owner/..",
        "owner/re po",
        "owner/repo@revision",
        "owner/\x00repo",
        "owner/--repo",
        " owner/repo",
    ],
)
def test_strict_repo_ids_reject_windows_and_path_syntax(
    tmp_path: Path, repo_id: str
) -> None:
    with pytest.raises(ValueError):
        validate_hf_model_repo_id(repo_id)
    with pytest.raises(ValueError):
        _hf_hub_repo_cache_dir(tmp_path, repo_id)


def test_custom_registration_and_url_import_share_strict_repo_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom = tmp_path / "custom_models.json"
    custom.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(lea_paths, "get_custom_models_path", lambda: custom)
    try:
        with pytest.raises(ValueError):
            model_catalog.register_custom_llamacpp_model(
                "escape", r"C:\outside", "model.gguf"
            )
        with pytest.raises(ValueError):
            model_catalog.parse_huggingface_model_reference(
                "https://huggingface.co/owner//repo"
            )
        assert json.loads(custom.read_text(encoding="utf-8")) == {}
    finally:
        monkeypatch.undo()
        model_catalog.reload_model_catalog()


def test_status_and_lock_names_use_full_identity_hash(tmp_path: Path) -> None:
    first = _status_path(tmp_path, "owner/model", "dir/a.gguf")
    second = _status_path(tmp_path, "owner/model", "dir_a.gguf")
    assert first != second
    assert len(first.stem) == 64
    assert len(second.stem) == 64
    assert first.with_suffix(".lock") != second.with_suffix(".lock")


def test_recursive_delete_never_runs_when_containment_proof_fails(
    cache_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = model_catalog.LLAMACPP_MODELS["gemma4-e2b"]
    repo_cache = _hf_hub_repo_cache_dir(cache_root, cfg["repo_id"])
    keep = repo_cache / "blobs" / "keep"
    keep.parent.mkdir(parents=True)
    keep.write_bytes(b"keep")

    monkeypatch.setattr(gguf_utils, "prove_repo_cache_delete_target", lambda *_a: None)
    monkeypatch.setattr(
        gguf_utils.shutil,
        "rmtree",
        lambda *_a, **_k: pytest.fail("rmtree called without containment proof"),
    )

    removed, errors = remove_cached_model_artifacts("gemma4-e2b")
    assert removed == 0
    assert errors and "containment proof" in errors[0]
    assert keep.read_bytes() == b"keep"


def test_symlink_repo_cache_fails_direct_child_proof(
    tmp_path: Path,
) -> None:
    root = tmp_path / "cache"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    repo = root / "models--owner--repo"
    try:
        repo.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlinks are unavailable: {exc}")
    assert prove_repo_cache_delete_target(root, "owner/repo") is None


def test_exact_file_removal_cleans_unreferenced_repo_blob(
    cache_root: Path,
) -> None:
    cfg = model_catalog.LLAMACPP_MODELS["gemma4-e2b"]
    repo_cache = _hf_hub_repo_cache_dir(cache_root, cfg["repo_id"])
    blob = repo_cache / "blobs" / ("a" * 64)
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"target")
    snapshot = (
        repo_cache / "snapshots" / cfg["revision"] / cfg["filename"]
    )
    snapshot.parent.mkdir(parents=True)
    try:
        snapshot.symlink_to(os.path.relpath(blob, snapshot.parent))
    except OSError as exc:
        pytest.skip(f"file symlinks are unavailable: {exc}")
    other = snapshot.with_name("other.gguf")
    other.write_bytes(b"keep")

    removed, errors = remove_cached_model_artifacts("gemma4-e2b")
    assert errors == []
    assert removed >= 2
    assert not snapshot.exists()
    assert not blob.exists()
    assert other.read_bytes() == b"keep"


def test_offline_unverified_cache_is_not_adopted(cache_root: Path) -> None:
    repo_id = "owner/model"
    filename = "model.gguf"
    revision = "a" * 40
    snapshot = (
        cache_root
        / "models--owner--model"
        / "snapshots"
        / revision
        / filename
    )
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(b"local-only")

    def offline():
        raise ConnectionError("offline")

    with pytest.raises(DownloadFailed):
        download_model(
            repo_id,
            filename,
            cache_dir=str(cache_root),
            revision=revision,
            fetch_metadata=offline,
            hf_download=lambda **_kwargs: pytest.fail("download should not start"),
        )
    status = inspect_model_status(repo_id, filename, cache_dir=str(cache_root))
    assert status.state == FAILED
    assert model_catalog.get_downloaded_model_record(repo_id, filename) is None


def test_authoritative_metadata_adopts_existing_cache(cache_root: Path) -> None:
    repo_id = "owner/model"
    filename = "model.gguf"
    revision = "b" * 40
    payload = b"authoritative"
    digest = hashlib.sha256(payload).hexdigest()
    snapshot = (
        cache_root
        / "models--owner--model"
        / "snapshots"
        / revision
        / filename
    )
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(payload)

    path = download_model(
        repo_id,
        filename,
        cache_dir=str(cache_root),
        revision=revision,
        fetch_metadata=lambda: {
            "size": len(payload),
            "etag": digest,
            "commit_hash": revision,
        },
        hf_download=lambda **_kwargs: pytest.fail("verified cache should be adopted"),
    )
    record = model_catalog.get_downloaded_model_record(repo_id, filename)
    assert Path(path) == snapshot.absolute()
    assert record is not None
    assert record["sha256"] == digest
    assert inspect_model_status(repo_id, filename, cache_dir=str(cache_root)).state == READY


@pytest.mark.parametrize(
    "size,match",
    [
        (None, "valid positive"),
        (0, "valid positive"),
        (MAX_MODEL_BYTES + 1, "hard download limit"),
    ],
)
def test_metadata_size_policy_rejects_before_transfer(
    cache_root: Path, size: int | None, match: str
) -> None:
    revision = "c" * 40
    with pytest.raises(DownloadFailed, match=match):
        download_model(
            "owner/model",
            "model.gguf",
            cache_dir=str(cache_root),
            revision=revision,
            fetch_metadata=lambda: {
                "size": size,
                "etag": "d" * 64,
                "commit_hash": revision,
            },
            hf_download=lambda **_kwargs: pytest.fail("download should not start"),
        )


def test_free_space_policy_rejects_before_transfer(
    cache_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    revision = "d" * 40
    monkeypatch.setattr(
        model_download.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=1),
    )
    with pytest.raises(DownloadFailed, match="Insufficient free space"):
        download_model(
            "owner/model",
            "model.gguf",
            cache_dir=str(cache_root),
            revision=revision,
            fetch_metadata=lambda: {
                "size": 1024,
                "etag": "e" * 64,
                "commit_hash": revision,
            },
            hf_download=lambda **_kwargs: pytest.fail("download should not start"),
        )


def test_late_cancel_joins_watchdog_before_terminal_status(
    cache_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    revision = "e" * 40
    payload = b"cancelled"
    cancel = threading.Event()
    states: list[str] = []
    original_write = model_download.write_download_status

    def tracked_write(root: Path, status: dict) -> None:
        if status["state"] in {READY, FAILED, INTERRUPTED}:
            assert not any(
                thread.name == "download-stall" and thread.is_alive()
                for thread in threading.enumerate()
            )
        states.append(status["state"])
        original_write(root, status)

    monkeypatch.setattr(model_download, "write_download_status", tracked_write)

    def fake_download(**_kwargs):
        snapshot = (
            cache_root
            / "models--owner--model"
            / "snapshots"
            / revision
            / "model.gguf"
        )
        snapshot.parent.mkdir(parents=True)
        snapshot.write_bytes(payload)
        cancel.set()
        return str(snapshot)

    with pytest.raises(DownloadCancelled):
        download_model(
            "owner/model",
            "model.gguf",
            cache_dir=str(cache_root),
            revision=revision,
            cancel_event=cancel,
            fetch_metadata=lambda: {
                "size": len(payload),
                "etag": hashlib.sha256(payload).hexdigest(),
                "commit_hash": revision,
            },
            hf_download=fake_download,
        )
    assert states[-1] == INTERRUPTED
    time.sleep(0.05)
    assert inspect_model_status(
        "owner/model", "model.gguf", cache_dir=str(cache_root)
    ).state == INTERRUPTED


def test_cancel_after_verification_does_not_persist_identity(
    cache_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    revision = "f" * 40
    payload = b"verified-then-cancelled"
    cancel = threading.Event()
    original_verify = model_download.verify_downloaded_file

    def cancel_after_verify(*args, **kwargs):
        verified = original_verify(*args, **kwargs)
        cancel.set()
        return verified

    monkeypatch.setattr(model_download, "verify_downloaded_file", cancel_after_verify)

    def fake_download(**_kwargs):
        snapshot = (
            cache_root
            / "models--owner--model"
            / "snapshots"
            / revision
            / "model.gguf"
        )
        snapshot.parent.mkdir(parents=True)
        snapshot.write_bytes(payload)
        return str(snapshot)

    with pytest.raises(DownloadCancelled):
        download_model(
            "owner/model",
            "model.gguf",
            cache_dir=str(cache_root),
            revision=revision,
            cancel_event=cancel,
            fetch_metadata=lambda: {
                "size": len(payload),
                "etag": hashlib.sha256(payload).hexdigest(),
                "commit_hash": revision,
            },
            hf_download=fake_download,
        )
    assert model_catalog.get_downloaded_model_record(
        "owner/model", "model.gguf"
    ) is None


def test_identity_write_failure_is_failed_not_interrupted(
    cache_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    revision = "1" * 40
    payload = b"valid-bytes"

    def fake_download(**_kwargs):
        snapshot = (
            cache_root
            / "models--owner--model"
            / "snapshots"
            / revision
            / "model.gguf"
        )
        snapshot.parent.mkdir(parents=True)
        snapshot.write_bytes(payload)
        return str(snapshot)

    monkeypatch.setattr(
        model_download,
        "_persist_artifact_identity",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ModelIdentityPersistenceError("read-only metadata")
        ),
    )
    with pytest.raises(ModelMetadataPersistenceError, match="trusted identity"):
        download_model(
            "owner/model",
            "model.gguf",
            cache_dir=str(cache_root),
            revision=revision,
            fetch_metadata=lambda: {
                "size": len(payload),
                "etag": hashlib.sha256(payload).hexdigest(),
                "commit_hash": revision,
            },
            hf_download=fake_download,
        )
    status = inspect_model_status(
        "owner/model", "model.gguf", cache_dir=str(cache_root)
    )
    assert status.state == FAILED
    assert status.error_kind == "metadata"


def test_fit_cache_keys_and_clearing_are_artifact_scoped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        llama_fit, "default_user_fit_cache_path", lambda: tmp_path / "fit.json"
    )
    monkeypatch.setattr(llama_fit, "hardware_fit_fingerprint", lambda: "hardware")
    llama_fit._SESSION_FIT_CACHE.clear()
    first = fit_cache_key_for_artifact(
        "owner/model", "a.gguf", "a" * 40, "1" * 64
    )
    second = fit_cache_key_for_artifact(
        "owner/model", "b.gguf", "a" * 40, "2" * 64
    )
    assert first != second
    set_cached_fit_for_model(first, {"n_ctx": 1024})
    set_cached_fit_for_model(second, {"n_ctx": 2048})
    clear_cached_fit_for_model(first)
    assert get_cached_fit_for_model(first) is None
    assert get_cached_fit_for_model(second)["n_ctx"] == 2048

    cache = llama_fit.load_model_fit()
    cache["owner/model"] = {
        "n_ctx": 8192,
        "hardware_fingerprint": "hardware",
    }
    llama_fit.save_model_fit(cache)
    llama_fit._SESSION_FIT_CACHE.clear()
    assert get_cached_fit_for_model("owner/model") is None


def test_hardware_fingerprint_changes_with_gpu_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    heaps = [{"index": 0, "name": "GPU A", "size": 8 * 1024**3, "unified": False}]
    monkeypatch.setattr(llama_fit.sys, "platform", "win32")
    monkeypatch.setattr(llama_fit, "_get_vulkan_device_heaps", lambda: list(heaps))
    first = llama_fit.hardware_fit_fingerprint()
    heaps[0] = {
        "index": 0,
        "name": "GPU B",
        "size": 16 * 1024**3,
        "unified": False,
    }
    second = llama_fit.hardware_fit_fingerprint()
    assert first != second
    assert str(8 * 1024**3) in first
    assert str(16 * 1024**3) in second
