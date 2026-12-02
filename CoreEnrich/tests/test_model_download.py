"""Download lifecycle: progress, partial files, verification, and cancellation."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from coreenrich import lea_paths, model_catalog
from coreenrich.gguf_utils import find_cached_gguf_for_repo
from coreenrich.model_download import (
    INVALID,
    READY,
    DownloadBusy,
    DownloadCancelled,
    DownloadFailed,
    ModelVerificationError,
    RateEstimator,
    _HeadlessBar,
    _displayed_bytes,
    acquire_download_lock,
    download_model,
    format_progress_detail,
    inspect_model_status,
    reconcile_partial_blobs,
    verify_downloaded_file,
)


def test_http_progress_counts_a_chunk_once():
    bar = _HeadlessBar(total=100, initial=0)
    bar.update(10)
    bar.update_transfer(10)
    assert _displayed_bytes(bar) == 10


@pytest.fixture()
def cache_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(lea_paths, "app_writable_root", lambda: tmp_path)
    model_catalog.reload_model_catalog()
    return lea_paths.get_model_cache_dir()


def _meta(payload: bytes, revision: str, etag: str | None = None):
    return {
        "size": len(payload),
        "etag": etag if etag is not None else hashlib.sha256(payload).hexdigest(),
        "commit_hash": revision,
    }


def test_eta_is_omitted_until_the_sample_window_is_stable():
    rate = RateEstimator()
    rate.push(0, now=0.0)
    rate.push(1_000_000, now=1.0)
    assert rate.speed_bps() is None
    assert rate.eta_seconds(5_000_000) is None
    rate.push(4_000_000, now=4.0)
    assert rate.speed_bps() == pytest.approx(1_000_000)
    assert rate.eta_seconds(5_000_000) == pytest.approx(1.0)
    detail = format_progress_detail(
        4_000_000,
        5_000_000,
        speed_bps=rate.speed_bps(),
        eta_seconds=rate.eta_seconds(5_000_000),
    )
    assert "4.0 MB / 5.0 MB (80%)" in detail
    assert "remaining" in detail


def test_size_only_verification_is_not_described_as_cryptographic(tmp_path: Path):
    path = tmp_path / "model.gguf"
    path.write_bytes(b"weights")
    result = verify_downloaded_file(path, expected_size=7, etag="not-a-sha")
    assert result["verification"] == "size"
    assert "not cryptographic" in result["note"]
    with pytest.raises(ModelVerificationError, match="SHA-256"):
        verify_downloaded_file(
            path,
            expected_size=7,
            etag="a" * 64,
        )


def test_partial_cleanup_keeps_another_files_incomplete_blob(tmp_path: Path):
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    other = blobs / "old.incomplete"
    other.write_bytes(b"other-file")
    current = blobs / "new.incomplete"
    current.write_bytes(b"keep")
    assert reconcile_partial_blobs(tmp_path, "new") == "partial"
    assert current.is_file()
    assert other.is_file()
    unique = blobs / "new.abcd1234.incomplete"
    unique.write_bytes(b"temp")
    assert reconcile_partial_blobs(tmp_path, "new") == "partial"
    assert current.is_file()
    assert other.is_file()
    assert not unique.exists()
    assert reconcile_partial_blobs(tmp_path, None) == "fresh"
    assert current.is_file()


def test_download_verifies_sha256_before_ready(cache_root: Path):
    repo_id = "owner/model"
    filename = "model.gguf"
    revision = "c" * 40
    payload = b"verified-weights"

    def fake_download(**kwargs):
        assert kwargs["revision"] == revision
        repo = cache_root / "models--owner--model"
        snapshot = repo / "snapshots" / revision / filename
        snapshot.parent.mkdir(parents=True)
        snapshot.write_bytes(payload)
        return str(snapshot)

    path = download_model(
        repo_id,
        filename,
        cache_dir=str(cache_root),
        revision=revision,
        hf_download=fake_download,
        fetch_metadata=lambda: _meta(payload, revision),
        stall_seconds=30,
    )
    assert Path(path).read_bytes() == payload
    status = inspect_model_status(repo_id, filename, cache_dir=str(cache_root))
    assert status.state == READY
    assert find_cached_gguf_for_repo(
        repo_id, filename, cache_dir=str(cache_root), revision=revision
    )


def test_failed_transfer_keeps_partial_and_is_not_ready(cache_root: Path):
    repo_id = "owner/model"
    filename = "model.gguf"
    revision = "d" * 40
    partial = (
        cache_root
        / "models--owner--model"
        / "blobs"
        / (hashlib.sha256(b"x").hexdigest() + ".incomplete")
    )

    def fake_download(**kwargs):
        partial.parent.mkdir(parents=True)
        partial.write_bytes(b"partial-bytes")
        raise ConnectionError("connection reset")

    with pytest.raises(DownloadFailed, match="network"):
        download_model(
            repo_id,
            filename,
            cache_dir=str(cache_root),
            revision=revision,
            hf_download=fake_download,
            fetch_metadata=lambda: _meta(b"x" * 10, revision, etag="e" * 64),
            max_attempts=1,
            stall_seconds=30,
        )
    assert partial.is_file()
    status = inspect_model_status(repo_id, filename, cache_dir=str(cache_root))
    assert status.state != READY
    assert status.retryable is True


def test_cancel_leaves_partial_download(cache_root: Path):
    import threading

    repo_id = "owner/model"
    filename = "model.gguf"
    revision = "e" * 40
    cancel = threading.Event()
    partial = cache_root / "models--owner--model" / "blobs" / "keep.incomplete"

    def fake_download(**kwargs):
        bar = kwargs["tqdm_class"](total=100)
        partial.parent.mkdir(parents=True)
        partial.write_bytes(b"kept")
        cancel.set()
        bar.update(10)

    with pytest.raises(DownloadCancelled):
        download_model(
            repo_id,
            filename,
            cache_dir=str(cache_root),
            revision=revision,
            cancel_event=cancel,
            hf_download=fake_download,
            fetch_metadata=lambda: _meta(b"full-file", revision, etag=None),
            stall_seconds=30,
        )
    assert partial.is_file()
    status = inspect_model_status(repo_id, filename, cache_dir=str(cache_root))
    assert status.state == "interrupted"
    assert status.error_kind == "cancelled"


def test_checksum_failure_is_invalid_and_not_usable(cache_root: Path):
    repo_id = "owner/model"
    filename = "model.gguf"
    revision = "f" * 40

    def fake_download(**kwargs):
        repo = cache_root / "models--owner--model"
        snapshot = repo / "snapshots" / revision / filename
        snapshot.parent.mkdir(parents=True)
        snapshot.write_bytes(b"corrupt")
        return str(snapshot)

    with pytest.raises(ModelVerificationError):
        download_model(
            repo_id,
            filename,
            cache_dir=str(cache_root),
            revision=revision,
            hf_download=fake_download,
            fetch_metadata=lambda: _meta(b"expected", revision),
            stall_seconds=30,
        )
    status = inspect_model_status(repo_id, filename, cache_dir=str(cache_root))
    assert status.state == INVALID
    assert find_cached_gguf_for_repo(
        repo_id, filename, cache_dir=str(cache_root), revision=revision
    ) is None


def test_second_download_reports_the_lock_holder(cache_root: Path):
    from coreenrich.model_download import _lock_path

    lock = _lock_path(cache_root, "owner/model", "model.gguf")
    acquire_download_lock(lock)
    held = lock.read_text(encoding="utf-8")
    assert str(os.getpid()) in held
    with pytest.raises(DownloadBusy):
        acquire_download_lock(lock)


def _age_lock(lock: Path, seconds: float) -> None:
    stamp = time.time() - seconds
    os.utime(lock, (stamp, stamp))


def test_recent_empty_lock_stays_busy(cache_root: Path):
    from coreenrich.model_download import _lock_path

    lock = _lock_path(cache_root, "owner/model", "model.gguf")
    lock.parent.mkdir(parents=True)
    lock.write_text("", encoding="utf-8")
    with pytest.raises(DownloadBusy):
        acquire_download_lock(lock)
    assert lock.read_text(encoding="utf-8") == ""


def test_old_empty_lock_is_replaced(cache_root: Path):
    from coreenrich.model_download import _lock_path

    lock = _lock_path(cache_root, "owner/model", "model.gguf")
    lock.parent.mkdir(parents=True)
    lock.write_text("", encoding="utf-8")
    _age_lock(lock, 30)
    acquire_download_lock(lock)
    assert str(os.getpid()) in lock.read_text(encoding="utf-8")


def test_old_corrupt_lock_is_replaced(cache_root: Path):
    from coreenrich.model_download import _lock_path

    lock = _lock_path(cache_root, "owner/model", "model.gguf")
    lock.parent.mkdir(parents=True)
    lock.write_text("{", encoding="utf-8")
    _age_lock(lock, 30)
    acquire_download_lock(lock)
    assert str(os.getpid()) in lock.read_text(encoding="utf-8")


def test_catalog_revisions_are_immutable_commits():
    for name, cfg in model_catalog.DEFAULT_LLAMACPP_MODELS.items():
        revision = cfg["revision"]
        assert len(revision) == 40
        assert revision == revision.lower()
        assert model_catalog.pinned_revision_for_repo(cfg["repo_id"]) == revision
        assert name


def test_lower_progress_does_not_rewind_the_transfer():
    from coreenrich.model_download import _TransferSession

    seen: list[int] = []
    session = _TransferSession(
        cancel_event=None,
        stall_seconds=30,
        on_log=lambda *_args: None,
        on_progress=lambda done, _total: seen.append(done),
    )
    session.note(400, 1000)
    stamped = session.last_byte_at
    time.sleep(0.02)
    session.note(50, 1000)
    assert session.done == 400
    assert session.last_byte_at == stamped
    assert seen == [400]


def test_http_and_xet_callbacks_share_one_progress_count():
    """Match huggingface_hub 2.4 http_get and Xet progress callbacks."""
    from coreenrich.model_download import (
        _HeadlessBar,
        _TransferSession,
        _controlled_tqdm,
    )

    seen: list[int] = []
    session = _TransferSession(
        cancel_event=None,
        stall_seconds=30,
        on_log=lambda *_args: None,
        on_progress=lambda done, _total: seen.append(done),
    )
    session.total = 1000
    bar_cls = _controlled_tqdm(_HeadlessBar, session)
    http = bar_cls(total=1000, initial=0)
    http.update(100)
    http.update_transfer(100)
    assert session.done == 100

    xet = bar_cls(total=1000, initial=0)
    xet.update_transfer(400)
    xet.update(50)
    assert session.done == 400
    xet.update(400)
    assert session.done == 450
    assert seen[-1] == 450


def test_repeated_progress_does_not_reset_the_stall_clock():
    from coreenrich.model_download import _TransferSession

    session = _TransferSession(
        cancel_event=None,
        stall_seconds=30,
        on_log=lambda *_args: None,
        on_progress=None,
    )
    session.note(10, 100)
    stamped = session.last_byte_at
    time.sleep(0.02)
    session.note(10, 100)
    assert session.last_byte_at == stamped
    session.note(20, 100)
    assert session.last_byte_at > stamped


def test_stall_watch_reports_when_bytes_stop():
    from coreenrich.model_download import _TransferSession

    events: list[str] = []
    session = _TransferSession(
        cancel_event=None,
        stall_seconds=0.05,
        on_log=lambda event, _message: events.append(event),
        on_progress=None,
        on_stall=lambda _message: events.append("callback"),
    )
    session.last_byte_at = time.monotonic() - 1
    import threading

    watcher = threading.Thread(target=session.watch)
    watcher.start()
    deadline = time.monotonic() + 2
    while "callback" not in events and time.monotonic() < deadline:
        time.sleep(0.02)
    session.stop_watch.set()
    watcher.join(2)
    assert "stalled" in events
    assert "callback" in events


def test_backoff_wait_returns_when_cancelled():
    from coreenrich.model_download import _wait_backoff
    import threading

    cancel = threading.Event()
    cancel.set()

    def _fail_if_called(_seconds: float) -> None:
        raise AssertionError("backoff slept after cancellation")

    assert _wait_backoff(30, cancel, _fail_if_called) is False


def test_pid_is_running_does_not_kill_the_process():
    from coreenrich.model_download import pid_is_running

    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        time.sleep(0.2)
        assert pid_is_running(proc.pid) is True
        assert proc.poll() is None
    finally:
        proc.kill()
        proc.wait(timeout=5)
    assert pid_is_running(proc.pid) is False


def test_explicit_revision_wins_over_refs_main(cache_root: Path):
    repo_id = "owner/model"
    filename = "model.gguf"
    pinned = "a" * 40
    other = "b" * 40
    repo = cache_root / "models--owner--model"
    current = repo / "snapshots" / pinned / filename
    current.parent.mkdir(parents=True)
    current.write_bytes(b"pinned")
    stale = repo / "snapshots" / other / filename
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"other")
    ref = repo / "refs" / "main"
    ref.parent.mkdir(parents=True)
    ref.write_text(other, encoding="utf-8")
    stat_result = current.stat()
    assert model_catalog.save_downloaded_model_path(
        repo_id,
        str(current),
        filename=filename,
        revision=pinned,
        sha256=hashlib.sha256(b"pinned").hexdigest(),
        size=stat_result.st_size,
        mtime_ns=stat_result.st_mtime_ns,
    )

    found = find_cached_gguf_for_repo(
        repo_id, filename, cache_dir=str(cache_root), revision=pinned
    )
    assert found is not None
    assert Path(found).read_bytes() == b"pinned"


def test_remove_partial_refuses_a_live_lock_and_a_ready_model(cache_root: Path):
    from coreenrich.model_download import (
        _lock_path,
        read_download_status,
        remove_partial_download,
        write_download_status,
    )

    repo_id = "owner/model"
    filename = "model.gguf"
    lock = _lock_path(cache_root, repo_id, filename)
    acquire_download_lock(lock)
    with pytest.raises(DownloadBusy, match="still running"):
        remove_partial_download(repo_id, filename, cache_dir=str(cache_root))
    lock.unlink()

    write_download_status(
        cache_root,
        {"repo_id": repo_id, "filename": filename, "state": READY},
    )
    assert model_catalog.save_downloaded_model_path(
        repo_id, str(cache_root / filename)
    )
    assert remove_partial_download(repo_id, filename, cache_dir=str(cache_root)) is False
    assert read_download_status(cache_root, repo_id, filename)["state"] == READY
    assert model_catalog.get_downloaded_model_path(repo_id) == str(cache_root / filename)


def test_verified_record_survives_a_moved_refs_main(cache_root: Path):
    repo_id = "owner/custom"
    filename = "model.gguf"
    pinned = "a" * 40
    moved = "b" * 40
    repo = cache_root / "models--owner--custom"
    current = repo / "snapshots" / pinned / filename
    current.parent.mkdir(parents=True)
    current.write_bytes(b"verified")
    stat_result = current.stat()
    digest = hashlib.sha256(b"verified").hexdigest()
    assert model_catalog.save_downloaded_model_path(
        repo_id,
        str(current),
        filename=filename,
        revision=pinned,
        sha256=digest,
        size=stat_result.st_size,
        mtime_ns=stat_result.st_mtime_ns,
    )
    ref = repo / "refs" / "main"
    ref.parent.mkdir(parents=True)
    ref.write_text(moved, encoding="utf-8")

    found = find_cached_gguf_for_repo(repo_id, filename, cache_dir=str(cache_root))
    assert found is not None
    assert Path(found).read_bytes() == b"verified"


def test_remove_bad_snapshot_cannot_unlink_outside_the_cache(tmp_path: Path):
    from coreenrich.model_download import _remove_bad_snapshot, download_model

    repo = tmp_path / "models--owner--model"
    revision = "a" * 40
    snapshot = repo / "snapshots" / revision / "model.gguf"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(b"bad")
    blob = repo / "blobs" / ("b" * 64)
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"bad")
    outside = tmp_path / "credentials.dpapi.json"
    outside.write_text("secret", encoding="utf-8")
    sibling = repo / "model.gguf"
    sibling.write_bytes(b"keep")

    _remove_bad_snapshot(
        repo,
        "../..",
        "model.gguf",
        "../../credentials.dpapi.json",
    )
    _remove_bad_snapshot(
        repo,
        revision,
        "../../../credentials.dpapi.json",
        "../../credentials.dpapi.json",
    )

    assert outside.read_text(encoding="utf-8") == "secret"
    assert sibling.read_bytes() == b"keep"
    assert snapshot.is_file()
    assert blob.is_file()

    _remove_bad_snapshot(repo, revision, "model.gguf", "b" * 64)
    assert not snapshot.exists()
    assert not blob.exists()
    assert outside.is_file()

    with pytest.raises(ValueError, match="relative .gguf"):
        download_model("owner/repo", "../model.gguf", cache_dir=str(tmp_path))
