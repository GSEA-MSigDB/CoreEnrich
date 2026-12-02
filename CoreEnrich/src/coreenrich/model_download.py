"""Hugging Face model download lifecycle, separate from analysis orchestration.

Downloads report real byte progress and do not mark a model ready until size
and, when Hub metadata provides one, SHA-256 checks have passed. Revisions
are immutable commit SHAs, never branch names.

A failed transfer starts again. The installed Hugging Face client writes a
process-unique temporary file and deletes it on failure, so a later attempt
does not continue a saved partial. The Hub client may still reuse its own
chunk cache. A stalled transfer is detected when no new bytes arrive for two
minutes. The client does not expose a way to interrupt a socket read that is
already blocked, so that stall is logged and recorded immediately. The
attempt ends when the client returns or the next progress callback runs.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from coreenrich.gguf_utils import (
    ModelCacheIntegrityError,
    ModelIdentityPersistenceError,
    _blob_has_incomplete_sibling,
    _hf_hub_repo_cache_dir,
    _is_usable_gguf_artifact,
    _normalize_gguf_path,
    _path_is_inside,
    _path_is_link_or_junction,
    _persist_artifact_identity,
    _snapshot_revision,
    _resolved_shared_blob,
    configure_huggingface_hub_env,
    delete_unreferenced_shared_blobs,
    find_cached_gguf_for_repo,
    lexical_path_inside,
    prove_repo_cache_path,
    safe_blob_name,
    safe_relative_gguf_path,
)
from coreenrich.lea_io import diag
from coreenrich.lea_paths import atomic_write_json
from coreenrich.model_identity import normalize_sha256, validate_hf_model_repo_id

COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
MUTABLE_REVISIONS = frozenset({"main", "master", "head"})

# A transfer with no new bytes for this long is stalled. Two minutes is long
# enough for a slow link to deliver another chunk and short enough that a
# dead connection is not shown as active indefinitely.
DEFAULT_STALL_SECONDS = 120.0
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_SECONDS = (2.0, 8.0, 20.0)
PROGRESS_LOG_INTERVAL_SECONDS = 15.0
# An empty or corrupt lock younger than this may still be the publisher
# writing it. Older than this, nothing can read a pid from it, so it is stale.
STALE_UNPARSED_LOCK_SECONDS = 5.0
# A model file larger than 128 GiB is outside the supported desktop runtime
# envelope and is rejected before any transfer starts.
MAX_MODEL_BYTES = 128 * 1024**3
MIN_FREE_SPACE_MARGIN_BYTES = 2 * 1024**3
FREE_SPACE_MARGIN_FRACTION = 0.10

READY = "ready"
NOT_DOWNLOADED = "not_downloaded"
QUEUED = "queued"
DOWNLOADING = "downloading"
INTERRUPTED = "interrupted"
VERIFYING = "verifying"
FAILED = "failed"
INVALID = "invalid"

DOWNLOAD_AGAIN_LABEL = "Download again"
_RESTART_NOTE = (
    "The transfer will start again. The Hub client may reuse its own chunk cache."
)


class DownloadCancelled(Exception):
    """The user or caller cancelled the transfer."""


class DownloadStalled(Exception):
    """No bytes arrived within the stall interval."""


class DownloadBusy(Exception):
    """Another live process holds the download lock for this model."""


class DownloadFailed(Exception):
    """A download stopped without producing a verified model."""

    def __init__(self, message: str, *, kind: str) -> None:
        super().__init__(message)
        self.kind = kind


class ModelVerificationError(ModelCacheIntegrityError):
    """The file on disk does not match Hub size or checksum metadata."""

    def __init__(self, message: str, *, check: str) -> None:
        super().__init__(message)
        self.check = check


class ModelMetadataPersistenceError(RuntimeError):
    """Valid model bytes could not be committed to trusted metadata."""


class ModelDownloadPolicyError(RuntimeError):
    """Hub metadata or local capacity violates download policy."""

    def __init__(self, message: str, *, kind: str) -> None:
        super().__init__(message)
        self.kind = kind


@dataclass
class ModelCacheStatus:
    """Authoritative local status for one catalog file."""

    state: str
    downloaded_bytes: int = 0
    expected_bytes: int | None = None
    revision: str | None = None
    detail: str = ""
    error_kind: str = ""
    verification: str = ""
    # The user can start this download again. It does not mean bytes will continue.
    retryable: bool = False
    path: str | None = None


@dataclass
class RateEstimator:
    """Speed and ETA from a short sample window.

    ETA is omitted until the window spans at least three seconds of forward
    progress, so a single burst cannot invent a remaining time.
    """

    window_seconds: float = 20.0
    min_span_seconds: float = 3.0

    def __post_init__(self) -> None:
        self._samples: list[tuple[float, int]] = []

    def reset(self) -> None:
        self._samples.clear()

    def push(self, nbytes: int, *, now: float | None = None) -> None:
        moment = time.monotonic() if now is None else now
        count = max(0, int(nbytes))
        self._samples.append((moment, count))
        cutoff = moment - self.window_seconds
        self._samples = [
            (sample_time, sample_bytes)
            for sample_time, sample_bytes in self._samples
            if sample_time >= cutoff
        ]

    def speed_bps(self) -> float | None:
        if len(self._samples) < 2:
            return None
        start_time, start_bytes = self._samples[0]
        end_time, end_bytes = self._samples[-1]
        elapsed = end_time - start_time
        if elapsed < self.min_span_seconds or end_bytes < start_bytes:
            return None
        return (end_bytes - start_bytes) / elapsed

    def eta_seconds(self, total: int | None) -> float | None:
        if total is None or total <= 0 or not self._samples:
            return None
        done = self._samples[-1][1]
        if done >= total:
            return 0.0
        speed = self.speed_bps()
        if speed is None or speed < 1.0:
            return None
        return (total - done) / speed


def utc_timestamp() -> str:
    """UTC timestamp used for download and analysis logs."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def format_byte_size(nbytes: int) -> str:
    """Format a byte count as ``1.2 GB`` using decimal units."""
    size = max(0, int(nbytes))
    if size >= 1_000_000_000:
        return f"{size / 1_000_000_000:.1f} GB"
    if size >= 1_000_000:
        return f"{size / 1_000_000:.1f} MB"
    if size >= 1_000:
        return f"{size / 1_000:.1f} KB"
    return f"{size} B"


def format_transfer(done: int, total: int | None) -> str:
    """Return ``1.2 GB / 6.0 GB (20%)`` when the total is known."""
    done_text = format_byte_size(done)
    if total is None or total <= 0:
        return done_text
    percent = min(100, max(0, int(100.0 * done / total)))
    return f"{done_text} / {format_byte_size(total)} ({percent}%)"


def format_eta(seconds: float | None) -> str:
    if seconds is None:
        return ""
    remaining = max(0, int(seconds))
    minutes, secs = divmod(remaining, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def format_progress_detail(
    done: int,
    total: int | None,
    *,
    speed_bps: float | None = None,
    eta_seconds: float | None = None,
) -> str:
    detail = format_transfer(done, total)
    if speed_bps is not None and speed_bps >= 1.0:
        detail += f" · {format_byte_size(int(speed_bps))}/s"
    eta_text = format_eta(eta_seconds)
    if eta_text and total is not None and total > 0:
        detail += f" · {eta_text} remaining"
    return detail


def is_immutable_revision(revision: str | None) -> bool:
    """Return True for a full git commit SHA."""
    return bool(COMMIT_RE.fullmatch(str(revision or "").strip().lower()))


def is_mutable_revision(revision: str | None) -> bool:
    text = str(revision or "").strip().lower()
    return (not text) or text in MUTABLE_REVISIONS


def redact_secret(text: str, secret: str | None) -> str:
    if secret and secret in text:
        return text.replace(secret, "[redacted]")
    return text


def classify_download_error(exc: BaseException) -> str:
    """Classify a download failure for status and user-facing text."""
    if isinstance(exc, DownloadCancelled):
        return "cancelled"
    if isinstance(exc, DownloadStalled):
        return "stall"
    if isinstance(exc, DownloadBusy):
        return "conflict"
    if isinstance(exc, (ModelMetadataPersistenceError, ModelIdentityPersistenceError)):
        return "metadata"
    if isinstance(exc, ModelDownloadPolicyError):
        return exc.kind
    if isinstance(exc, ModelVerificationError):
        return "integrity"
    if isinstance(exc, ModelCacheIntegrityError):
        return "integrity"
    name = type(exc).__name__
    text = str(exc).lower()
    status = _http_status(exc)
    if name in {"GatedRepoError"} or status in {401, 403} or "unauthorized" in text or "access denied" in text:
        return "authentication"
    if name in {
        "RepositoryNotFoundError",
        "RevisionNotFoundError",
        "EntryNotFoundError",
        "LocalEntryNotFoundError",
    } or status == 404:
        return "missing"
    if status in {408, 429} or status is not None and status >= 500:
        return "network"
    if name in {
        "Timeout",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "ConnectError",
        "RemoteProtocolError",
        "NetworkError",
        "ConnectionError",
        "TimeoutException",
    }:
        return "network"
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return "network"
    if isinstance(exc, OSError):
        return "storage"
    if "revision" in text and "not" in text:
        return "missing"
    return "failed"


def user_message_for_error(exc: BaseException) -> str:
    kind = classify_download_error(exc)
    if kind == "cancelled":
        return f"Download cancelled. {_RESTART_NOTE}"
    if kind == "stall":
        return f"Download stalled because no data arrived. {_RESTART_NOTE}"
    if kind == "conflict":
        return str(exc) or "This model is already being downloaded in another session."
    if kind == "integrity":
        return str(exc)
    if kind == "metadata":
        return str(exc)
    if kind == "policy":
        return str(exc)
    if kind == "authentication":
        return (
            "Hugging Face denied access. Check the token and whether the "
            "repository is gated."
        )
    if kind == "missing":
        detail = " ".join(str(exc).split())
        if detail:
            return f"The model repository, revision, or file is unavailable. {detail}"
        return "The model repository, revision, or file is unavailable."
    if kind == "storage":
        return f"The download could not be written. {exc}"
    if kind == "network":
        return f"The download failed because of a network error. {_RESTART_NOTE}"
    detail = " ".join(str(exc).split())
    if detail:
        return f"The download failed. {detail}"
    return "The download failed. See the backend log for details."


def _http_status(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return status
    return None


def _status_path(cache_root: Path, repo_id: str, filename: str) -> Path:
    repo = validate_hf_model_repo_id(repo_id)
    safe_filename = safe_relative_gguf_path(filename)
    if safe_filename is None:
        raise ValueError("Download status filename must be a relative GGUF path.")
    identity = f"{repo}\0{safe_filename}".encode("utf-8")
    digest = hashlib.sha256(identity).hexdigest()
    return Path(cache_root) / "download_status" / f"{digest}.json"


def _lock_path(cache_root: Path, repo_id: str, filename: str) -> Path:
    return _status_path(cache_root, repo_id, filename).with_suffix(".lock")


def read_download_status(
    cache_root: Path, repo_id: str, filename: str
) -> dict | None:
    path = _status_path(cache_root, repo_id, filename)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def download_status_blocks_use(
    cache_root: Path, repo_id: str, filename: str
) -> bool:
    """Return True when a status record says this file is not verified yet."""
    payload = read_download_status(cache_root, repo_id, filename)
    if not payload:
        return False
    return str(payload.get("state") or "") != READY


def write_download_status(cache_root: Path, payload: dict) -> None:
    path = _status_path(
        cache_root, str(payload.get("repo_id") or ""), str(payload.get("filename") or "")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, payload)


def _windows_pid_is_running(pid: int) -> bool:
    """Return whether ``pid`` is alive without terminating it.

    ``os.kill(pid, 0)`` is a harmless probe on Unix. On the Windows runtime
    this project supports, that call is ``TerminateProcess`` and would stop
    the process being checked.
    """
    process_query_limited_information = 0x1000
    still_active = 259
    error_access_denied = 5
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = (
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint32,
    )
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.GetExitCodeProcess.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    )
    kernel32.GetExitCodeProcess.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
    kernel32.CloseHandle.restype = ctypes.c_int

    handle = kernel32.OpenProcess(process_query_limited_information, 0, int(pid))
    if not handle:
        return ctypes.get_last_error() == error_access_denied
    try:
        code = ctypes.c_uint32()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return ctypes.get_last_error() == error_access_denied
        return int(code.value) == still_active
    finally:
        kernel32.CloseHandle(handle)


def pid_is_running(pid: int) -> bool:
    """Return True when ``pid`` appears to be a live process."""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if sys.platform == "win32":
        return _windows_pid_is_running(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _read_lock(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _unparsed_lock_is_recent(path: Path) -> bool:
    try:
        age = time.time() - path.stat().st_mtime
    except OSError:
        return False
    return age < STALE_UNPARSED_LOCK_SECONDS


def _lock_is_live(path: Path) -> bool:
    payload = _read_lock(path)
    if not payload:
        return path.is_file() and _unparsed_lock_is_recent(path)
    try:
        pid = int(payload.get("pid") or 0)
    except (TypeError, ValueError):
        return False
    if pid == os.getpid():
        return True
    return pid_is_running(pid)


def acquire_download_lock(path: Path) -> None:
    """Take an exclusive download lock, replacing a lock whose pid is gone.

    The payload is written to a temporary file and published with ``os.link``,
    so the lock path never appears empty.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"pid": os.getpid(), "created": utc_timestamp()})
    for _attempt in range(2):
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{_attempt}.tmp")
        tmp.write_text(payload, encoding="utf-8")
        try:
            try:
                os.link(tmp, path)
            except FileExistsError:
                if _lock_is_live(path):
                    holder = _read_lock(path) or {}
                    raise DownloadBusy(
                        "This model is already being downloaded "
                        f"(pid {holder.get('pid', 'unknown')})."
                    )
                try:
                    path.unlink()
                except OSError as exc:
                    raise DownloadBusy(
                        f"Could not replace a stale download lock at {path}: {exc}"
                    ) from exc
                continue
            return
        finally:
            tmp.unlink(missing_ok=True)
    raise DownloadBusy(f"Could not acquire the download lock at {path}.")


def release_download_lock(path: Path) -> None:
    payload = _read_lock(path)
    if payload and int(payload.get("pid") or 0) not in {0, os.getpid()}:
        return
    try:
        path.unlink()
    except OSError:
        return


def normalize_etag(etag: str | None) -> str | None:
    """Return a single blob-name segment, or None when it could be a path."""
    return safe_blob_name(etag)


def _is_stable_partial_name(name: str, etag: str) -> bool:
    """True for ``<etag>.incomplete``, not ``<etag>.<uuid>.incomplete``."""
    return name == f"{etag}.incomplete"


def _partial_belongs_to_etag(name: str, etag: str) -> bool:
    return name.startswith(f"{etag}.") and name.endswith(".incomplete")


def reconcile_partial_blobs(
    repo_cache: Path, etag: str | None
) -> str:
    """Keep a partial blob only when its name is exactly ``<etag>.incomplete``.

    Returns ``fresh``, ``partial``, or ``restart``. ``partial`` means a stable
    incomplete file is present; the next transfer still starts from the
    beginning. A process-unique
    ``<etag>.<uuid>.incomplete`` file is deleted: the Hub client removes
    that file on failure and the next attempt starts again. A restart means
    an incompatible partial was removed. Without an etag, existing files are
    left in place.
    """
    blob_dir = repo_cache / "blobs"
    if _path_is_link_or_junction(blob_dir):
        raise ModelCacheIntegrityError(
            f"Repository blob directory is a link or junction: {blob_dir}"
        )
    if not blob_dir.is_dir():
        return "fresh"
    incompletes = [path for path in blob_dir.glob("*.incomplete") if path.is_file()]
    if not incompletes:
        return "fresh"
    if not etag:
        return "fresh"
    kept = False
    removed = False
    for path in incompletes:
        if not _partial_belongs_to_etag(path.name, etag):
            continue
        if _is_stable_partial_name(path.name, etag):
            kept = True
            continue
        try:
            path.unlink()
            removed = True
        except OSError:
            pass
    if kept:
        return "partial"
    if removed:
        return "restart"
    return "fresh"


def incomplete_byte_count(repo_cache: Path, etag: str | None = None) -> int:
    blob_dir = repo_cache / "blobs"
    if _path_is_link_or_junction(blob_dir) or not blob_dir.is_dir():
        return 0
    total = 0
    for path in blob_dir.glob("*.incomplete"):
        if etag and not _partial_belongs_to_etag(path.name, etag):
            continue
        try:
            total += path.stat().st_size
        except OSError:
            continue
    return total


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(4 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def validate_model_metadata_size(metadata: dict) -> int:
    """Return a trustworthy positive size within the supported hard ceiling."""
    if not isinstance(metadata, dict):
        raise ModelDownloadPolicyError(
            "Hugging Face returned invalid model file metadata.",
            kind="metadata",
        )
    size = metadata.get("size")
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ModelDownloadPolicyError(
            "Hugging Face did not provide a valid positive model file size; "
            "the download was not started.",
            kind="metadata",
        )
    if size > MAX_MODEL_BYTES:
        raise ModelDownloadPolicyError(
            f"The model is {format_byte_size(size)}, above CoreEnrich's "
            f"{format_byte_size(MAX_MODEL_BYTES)} hard download limit.",
            kind="policy",
        )
    return size


def ensure_download_free_space(cache_root: Path, expected_size: int) -> None:
    """Require room for the model plus a fixed/proportional safety margin."""
    margin = max(
        MIN_FREE_SPACE_MARGIN_BYTES,
        int(expected_size * FREE_SPACE_MARGIN_FRACTION),
    )
    try:
        free = int(shutil.disk_usage(cache_root).free)
    except OSError as exc:
        raise ModelDownloadPolicyError(
            f"Could not determine free space for the model cache: {exc}",
            kind="storage",
        ) from exc
    required = expected_size + margin
    if free < required:
        raise ModelDownloadPolicyError(
            f"Insufficient free space for this model. "
            f"{format_byte_size(required)} is required (including safety margin); "
            f"{format_byte_size(free)} is available.",
            kind="storage",
        )


def verify_downloaded_file(
    path: Path,
    *,
    expected_size: int | None,
    etag: str | None,
    expected_sha256: str | None = None,
) -> dict:
    """Check size and SHA-256 when Hub metadata authoritatively provides them.

    A size match without a SHA-256 etag is recorded as ``size``. Callers must
    not describe that result as cryptographic verification.
    """
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ModelVerificationError(
            f"Could not read the downloaded file {path}: {exc}",
            check="storage",
        ) from exc
    if expected_size is not None and int(expected_size) > 0 and size != int(expected_size):
        raise ModelVerificationError(
            f"Downloaded file is {format_byte_size(size)}; "
            f"Hugging Face reports {format_byte_size(int(expected_size))}. "
            "The file is incomplete or corrupted. Re-download it.",
            check="size",
        )
    normalized = normalize_etag(etag)
    metadata_digest = normalized if normalized and SHA256_RE.fullmatch(normalized) else None
    pinned_digest = normalize_sha256(expected_sha256)
    if expected_sha256 and pinned_digest is None:
        raise ModelVerificationError(
            "The catalog expected SHA-256 is invalid.",
            check="metadata",
        )
    if metadata_digest and pinned_digest and metadata_digest != pinned_digest:
        raise ModelVerificationError(
            "The catalog SHA-256 does not match authoritative Hugging Face metadata.",
            check="metadata",
        )
    authoritative_digest = pinned_digest or metadata_digest
    if authoritative_digest:
        digest = file_sha256(path)
        if digest != authoritative_digest:
            raise ModelVerificationError(
                f"SHA-256 mismatch for {path.name}. The download is invalid. "
                "Re-download it.",
                check="sha256",
            )
        return {
            "verification": "sha256",
            "sha256": digest,
            "size": size,
            "note": "SHA-256 matched authoritative Hub/catalog metadata.",
        }
    if expected_size is not None and int(expected_size) > 0:
        return {
            "verification": "size",
            "sha256": file_sha256(path),
            "size": size,
            "note": (
                "No authoritative SHA-256 was available from Hub metadata. "
                "Completeness was checked by file size and immutable revision "
                "only. This is not cryptographic integrity verification."
            ),
        }
    raise ModelVerificationError(
        "Hub metadata did not include a file size or SHA-256, so the "
        "download cannot be marked ready.",
        check="unavailable",
    )


def resolve_snapshot_file(
    returned: Path,
    repo_cache: Path,
    revision: str,
    filename: str,
) -> Path:
    """Return ``snapshots/<commit>/<filename>``.

    On macOS and Linux that path is a symlink to the one Hub blob. The
    blob is not copied.
    """
    if is_mutable_revision(revision):
        raise ModelCacheIntegrityError(
            "Refusing to use mutable model revision "
            f"{revision!r}. Pin an immutable commit SHA."
        )
    expected = repo_cache / "snapshots" / revision / filename
    if _is_usable_gguf_artifact(expected) and _path_is_inside(expected, repo_cache):
        return expected
    if _path_is_inside(returned, repo_cache):
        found = _snapshot_revision(returned, repo_cache)
        if (
            found
            and not is_mutable_revision(found)
            and found == revision
            and _is_usable_gguf_artifact(returned)
        ):
            return returned
    raise ModelCacheIntegrityError(
        "Cached model is not under an immutable snapshot revision: "
        f"{returned}"
    )


def _validate_repo_cache_layout(repo_cache: Path) -> None:
    """Reject link/junction cache subdirectories before Hub writes or cleanup."""
    for name in ("blobs", "snapshots", "refs"):
        child = repo_cache / name
        if _path_is_link_or_junction(child):
            raise ModelCacheIntegrityError(
                f"Repository cache {name} directory is a link or junction: {child}"
            )


def fetch_hub_metadata(
    repo_id: str,
    filename: str,
    revision: str,
    token: str | None,
) -> dict:
    """Read Hub file size, etag, and commit hash for ``revision``."""
    repo_id = validate_hf_model_repo_id(repo_id)
    configure_huggingface_hub_env()
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    meta_url = hf_hub_url(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        repo_type="model",
    )
    meta = get_hf_file_metadata(meta_url, token=token, timeout=60.0)
    size = getattr(meta, "size", None)
    commit = str(getattr(meta, "commit_hash", "") or revision).strip().lower()
    return {
        "etag": normalize_etag(getattr(meta, "etag", None)),
        "size": int(size) if size is not None and int(size) > 0 else None,
        "commit_hash": commit,
    }


def resolve_immutable_revision(
    repo_id: str,
    token: str | None,
    pinned: str | None = None,
    *,
    filename: str | None = None,
    model_info=None,
) -> str:
    """Return a commit SHA, using the catalog pin when one is configured.

    An unpinned custom model is resolved from the repository's current
    commit. The caller stores that SHA after the file is verified, so a
    failed download does not pin a commit that does not contain the file.
    Branch names are rejected. Disagreeing catalog pins raise.
    """
    from coreenrich.model_catalog import pinned_revision_for_repo

    repo_id = validate_hf_model_repo_id(repo_id)
    if not pinned:
        pinned = pinned_revision_for_repo(repo_id, filename)
    if pinned:
        text = str(pinned).strip().lower()
        if not is_immutable_revision(text):
            raise ModelCacheIntegrityError(
                f"Model revision {pinned!r} is not an immutable commit SHA."
            )
        return text
    if model_info is None:
        configure_huggingface_hub_env()
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo_id, token=token)
    else:
        info = model_info(repo_id, token)
    sha = str(getattr(info, "sha", "") or "").strip().lower()
    if not is_immutable_revision(sha):
        raise ModelCacheIntegrityError(
            f"Could not resolve an immutable commit for {repo_id}. "
            "Set an explicit revision commit SHA."
        )
    return sha


def default_hf_download(**kwargs):
    configure_huggingface_hub_env()
    from huggingface_hub import hf_hub_download

    try:
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()
    except Exception:
        pass
    return hf_hub_download(**kwargs)


def _wait_backoff(
    delay: float,
    cancel_event: threading.Event | None,
    sleeper: Callable[[float], None],
) -> bool:
    """Wait ``delay`` seconds. Return False when cancellation was requested."""
    remaining = max(0.0, float(delay))
    while remaining > 0:
        if cancel_event is not None and cancel_event.is_set():
            return False
        step = min(0.2, remaining)
        sleeper(step)
        remaining -= step
    return cancel_event is None or not cancel_event.is_set()


def _unlink_noted_shared_blob(
    path: Path, cache_root: Path, shared: list[Path]
) -> None:
    resolved = _resolved_shared_blob(path, cache_root)
    if resolved is not None:
        shared.append(resolved)
    try:
        if path.is_symlink() or path.is_file():
            path.unlink()
    except OSError:
        pass


def _another_snapshot_uses_blob(repo_cache: Path, blob: Path) -> bool:
    """True when a snapshot symlink still names this blob file."""
    snapshots = repo_cache / "snapshots"
    if not snapshots.is_dir():
        return False
    try:
        blob_stat = blob.stat()
    except OSError:
        return False
    for path in snapshots.rglob("*"):
        try:
            if path.is_symlink() and os.path.samestat(path.stat(), blob_stat):
                return True
        except OSError:
            continue
    return False


def _remove_bad_snapshot(
    repo_cache: Path, revision: str | None, filename: str, etag: str | None
) -> None:
    """Delete a failed snapshot only when both names stay inside the cache."""
    cache_root = repo_cache.parent
    if prove_repo_cache_path(cache_root, repo_cache) is None:
        return
    shared: list[Path] = []
    safe_revision = str(revision or "").strip().lower()
    safe_name = safe_relative_gguf_path(filename)
    if is_immutable_revision(safe_revision) and safe_name:
        revision_dir = repo_cache / "snapshots" / safe_revision
        snapshot = revision_dir / safe_name
        if lexical_path_inside(snapshot, revision_dir) and _path_is_inside(
            snapshot, repo_cache
        ):
            _unlink_noted_shared_blob(snapshot, cache_root, shared)
    blob_name = safe_blob_name(etag)
    if blob_name:
        blob_dir = repo_cache / "blobs"
        for suffix in ("", ".incomplete"):
            blob = blob_dir / f"{blob_name}{suffix}"
            if not lexical_path_inside(blob, blob_dir) or not _path_is_inside(
                blob, repo_cache
            ):
                continue
            if suffix == "" and _another_snapshot_uses_blob(repo_cache, blob):
                continue
            _unlink_noted_shared_blob(blob, cache_root, shared)
    delete_unreferenced_shared_blobs(cache_root, shared)


def remove_partial_download(
    repo_id: str,
    filename: str,
    cache_dir: str | None = None,
) -> bool:
    """Remove an unfinished or invalid download without touching other repos.

    Returns True when partial files were removed. A verified model is left
    in place. A live download lock raises ``DownloadBusy``.
    """
    from coreenrich.gguf_utils import _model_cache_dir
    from coreenrich.model_catalog import remove_downloaded_model_path

    repo_id = validate_hf_model_repo_id(repo_id)
    safe_filename = safe_relative_gguf_path(filename)
    if safe_filename is None:
        raise ValueError("filename must be a relative .gguf path.")
    filename = safe_filename
    root = Path(cache_dir or _model_cache_dir())
    lock = _lock_path(root, repo_id, filename)
    if lock.is_file() and _lock_is_live(lock):
        raise DownloadBusy(
            "A download for this model is still running. "
            "Cancel it before removing the partial file."
        )
    status = read_download_status(root, repo_id, filename) or {}
    if status.get("state") == READY:
        return False
    repo_cache = _hf_hub_repo_cache_dir(root, repo_id)
    if prove_repo_cache_path(root, repo_cache) is None:
        raise ModelCacheIntegrityError(
            "Refusing cache cleanup because the repository directory failed "
            f"containment proof: {repo_cache}"
        )
    _validate_repo_cache_layout(repo_cache)
    etag = normalize_etag(status.get("etag"))
    _remove_bad_snapshot(
        repo_cache,
        str(status.get("revision") or "") or None,
        filename,
        etag,
    )
    blob_dir = repo_cache / "blobs"
    shared: list[Path] = []
    if etag and blob_dir.is_dir():
        for path in blob_dir.glob("*.incomplete"):
            if _partial_belongs_to_etag(
                path.name, etag
            ) and _path_is_inside(path, repo_cache):
                _unlink_noted_shared_blob(path, root, shared)
    delete_unreferenced_shared_blobs(root, shared)
    try:
        _status_path(root, repo_id, filename).unlink()
    except OSError:
        pass
    try:
        _lock_path(root, repo_id, filename).unlink()
    except OSError:
        pass
    try:
        remove_downloaded_model_path(repo_id, filename)
    except Exception:
        pass
    return True


def inspect_model_status(
    repo_id: str,
    filename: str,
    cache_dir: str | None = None,
) -> ModelCacheStatus:
    """Derive model status from files and download metadata, not name alone."""
    from coreenrich.gguf_utils import _model_cache_dir

    repo_id = validate_hf_model_repo_id(repo_id)
    safe_filename = safe_relative_gguf_path(filename)
    if safe_filename is None:
        raise ValueError("filename must be a relative .gguf path.")
    filename = safe_filename
    root = Path(cache_dir or _model_cache_dir())
    repo_cache = _hf_hub_repo_cache_dir(root, repo_id)
    try:
        cached = find_cached_gguf_for_repo(
            repo_id, filename, cache_dir=str(root), verify_digest=False
        )
    except ModelCacheIntegrityError as exc:
        return ModelCacheStatus(
            state=INVALID,
            detail=str(exc),
            error_kind="integrity",
            retryable=True,
        )
    if cached:
        record_size = None
        try:
            record_size = Path(cached).stat().st_size
        except OSError:
            record_size = None
        return ModelCacheStatus(
            state=READY,
            downloaded_bytes=int(record_size or 0),
            expected_bytes=record_size,
            path=cached,
            verification="record",
            detail="Cached",
        )

    payload = read_download_status(root, repo_id, filename) or {}
    lock = _lock_path(root, repo_id, filename)
    downloaded = incomplete_byte_count(
        repo_cache, normalize_etag(payload.get("etag"))
    )
    expected = payload.get("expected_bytes")
    try:
        expected_int = int(expected) if expected is not None else None
    except (TypeError, ValueError):
        expected_int = None
    state = str(payload.get("state") or "")
    if lock.is_file() and _lock_is_live(lock):
        holder = _read_lock(lock) or {}
        if int(holder.get("pid") or 0) != os.getpid():
            return ModelCacheStatus(
                state=DOWNLOADING if state != QUEUED else QUEUED,
                downloaded_bytes=int(payload.get("downloaded_bytes") or downloaded),
                expected_bytes=expected_int,
                revision=payload.get("revision"),
                detail="Another session is downloading this model.",
                error_kind="conflict",
            )
    if state in {DOWNLOADING, QUEUED, VERIFYING} and not (
        lock.is_file() and _lock_is_live(lock)
    ):
        state = INTERRUPTED
    if not state:
        if downloaded > 0:
            state = INTERRUPTED
        else:
            state = NOT_DOWNLOADED
    if state == READY:
        state = INTERRUPTED if downloaded > 0 else NOT_DOWNLOADED
    return ModelCacheStatus(
        state=state,
        downloaded_bytes=int(payload.get("downloaded_bytes") or downloaded),
        expected_bytes=expected_int,
        revision=payload.get("revision"),
        detail=str(payload.get("detail") or ""),
        error_kind=str(payload.get("error_kind") or ""),
        verification=str(payload.get("verification") or ""),
        retryable=state in {INTERRUPTED, FAILED, INVALID} or downloaded > 0,
    )


class _TransferSession:
    def __init__(
        self,
        *,
        cancel_event: threading.Event | None,
        stall_seconds: float,
        on_log,
        on_progress: Callable[[int, int | None], None] | None,
        on_stall: Callable[[str], None] | None = None,
        on_unstall: Callable[[], None] | None = None,
    ) -> None:
        self.cancel_event = cancel_event
        self.stall_seconds = stall_seconds
        self.on_log = on_log
        self.on_progress = on_progress
        self.on_stall = on_stall
        self.on_unstall = on_unstall
        self.stalled = False
        self.stop_watch = threading.Event()
        self.last_byte_at = time.monotonic()
        self.rate = RateEstimator()
        self.last_progress_log = 0.0
        self.done = 0
        self.total: int | None = None
        self._stall_logged = False
        self._reported = False

    def note(self, done: int, total: int | None) -> None:
        done_value = max(0, int(done))
        # Xet reports disk reconstruction separately from network bytes, and the
        # disk count can briefly be lower. Keep the high-water mark so the run
        # progress panel and the stall clock do not rewind.
        if done_value < self.done:
            return
        advanced = done_value > self.done
        self.done = done_value
        if total is not None and int(total) > 0:
            self.total = int(total)
        if advanced:
            was_stalled = self.stalled or self._stall_logged
            self.last_byte_at = time.monotonic()
            self.stalled = False
            self._stall_logged = False
            if was_stalled and self.on_unstall is not None:
                self.on_unstall()
        # Repeated callbacks with the same byte count are not transfer
        # progress. Counting them would hide a stalled socket.
        if not advanced and self._reported:
            return
        self._reported = True
        self.rate.push(self.done)
        if self.on_progress is not None:
            self.on_progress(self.done, self.total)
        now = time.monotonic()
        finished = self.total is not None and self.done >= self.total
        if not finished and now - self.last_progress_log < PROGRESS_LOG_INTERVAL_SECONDS:
            return
        self.last_progress_log = now
        detail = format_progress_detail(
            self.done,
            self.total,
            speed_bps=self.rate.speed_bps(),
            eta_seconds=self.rate.eta_seconds(self.total),
        )
        self.on_log("progress", detail)

    def raise_if_stopped(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise DownloadCancelled("Download cancelled.")
        if self.stalled:
            raise DownloadStalled(
                "No download data received for "
                f"{int(self.stall_seconds)} seconds."
            )

    def watch(self) -> None:
        while not self.stop_watch.wait(1.0):
            if self.stop_watch.is_set():
                return
            if time.monotonic() - self.last_byte_at < self.stall_seconds:
                continue
            if self.stop_watch.is_set():
                return
            self.stalled = True
            if not self._stall_logged:
                self._stall_logged = True
                message = (
                    "No data received for "
                    f"{int(self.stall_seconds)} seconds."
                )
                self.on_log("stalled", message)
                if self.on_stall is not None:
                    self.on_stall(message)


def _stop_transfer_watchdog(
    session: _TransferSession, watcher: threading.Thread
) -> None:
    """Stop and join the stall watcher before publishing later states."""
    session.stop_watch.set()
    if watcher is not threading.current_thread() and watcher.is_alive():
        watcher.join()


def _displayed_bytes(bar) -> int:
    """Bytes the UI should show for one Hugging Face progress bar.

    ``huggingface_hub`` 2.x calls ``update`` for bytes written to disk and
    ``update_transfer`` for bytes received from the network. HTTP downloads
    call both with the same chunk. The bar's display count is the larger of
    the two, so those calls do not double-count and a lagging reconstruction
    update does not rewind the transfer.
    """
    displayed = getattr(bar, "_display_n", None)
    if callable(displayed):
        return max(0, int(displayed()))
    return max(0, int(getattr(bar, "n", 0) or 0))


def _controlled_tqdm(user_cls, session: _TransferSession):
    class Controlled(user_cls):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            total = kwargs.get("total")
            initial = kwargs.get("initial") or 0
            session.note(int(initial or 0), int(total) if total else session.total)

        def update(self, n=1):
            super().update(n)
            session.note(_displayed_bytes(self), _bar_total(self, session))
            session.raise_if_stopped()

        def update_transfer(self, n=1):
            updater = getattr(super(), "update_transfer", None)
            if updater is not None:
                updater(n)
            session.note(_displayed_bytes(self), _bar_total(self, session))
            session.raise_if_stopped()

    return Controlled


def _bar_total(bar, session: _TransferSession) -> int | None:
    total = getattr(bar, "total", None)
    try:
        if total is not None and int(total) > 0:
            return int(total)
    except (TypeError, ValueError):
        pass
    return session.total


class _HeadlessBar:
    """tqdm stand-in used when the caller does not supply a GUI progress bar."""

    def __init__(self, **kwargs):
        total = kwargs.get("total")
        initial = kwargs.get("initial") or 0
        self.n = int(initial or 0)
        self.total = int(total) if total else None
        self._transfer_n = 0

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def update(self, n=1):
        delta = 1 if n is None else int(n)
        self.n = max(0, self.n + delta)

    def update_transfer(self, n=1):
        delta = 0 if n is None else int(n)
        self._transfer_n = max(0, self._transfer_n + delta)

    def _display_n(self) -> int:
        return max(self.n, self._transfer_n)

    def set_postfix_str(self, *_args, **_kwargs):
        return None

    def set_transfer_postfix_str(self, *_args, **_kwargs):
        return None

    def refresh(self):
        return None

    def close(self):
        return None


def download_model(
    repo_id: str,
    filename: str,
    *,
    token: str | None = None,
    cache_dir: str | None = None,
    tqdm_class=None,
    on_event: Callable[[str, str], None] | None = None,
    on_progress: Callable[[int, int | None], None] | None = None,
    cancel_event: threading.Event | None = None,
    revision: str | None = None,
    stall_seconds: float = DEFAULT_STALL_SECONDS,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    backoff_seconds: tuple[float, ...] = DEFAULT_BACKOFF_SECONDS,
    hf_download: Callable | None = None,
    fetch_metadata: Callable | None = None,
    model_info: Callable | None = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> str:
    """Download ``filename`` from ``repo_id`` and return the verified snapshot path."""
    repo_id = validate_hf_model_repo_id(repo_id)
    safe_filename = safe_relative_gguf_path(filename)
    if safe_filename is None:
        raise ValueError(
            "repo_id and a relative .gguf filename are required to download a model."
        )
    filename = safe_filename
    from coreenrich.gguf_utils import _model_cache_dir
    from coreenrich.model_catalog import (
        expected_sha256_for_repo,
        get_downloaded_model_record,
        is_custom_model_artifact,
        pin_custom_model_revision,
        pinned_revision_for_repo,
    )

    cache_root = Path(
        os.path.abspath(Path(cache_dir or _model_cache_dir()).expanduser())
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    token = token or None
    status_lock = threading.RLock()
    status_terminal = False

    def emit(event: str, message: str) -> None:
        line = f"{utc_timestamp()} download {event}: {message}"
        safe = redact_secret(line, token)
        if on_event is not None:
            on_event(event, safe)
        else:
            diag(safe)

    def save_state(state: str, **fields) -> None:
        nonlocal status_terminal
        payload = {
            "repo_id": repo_id,
            "filename": filename,
            "state": state,
            "updated_at": utc_timestamp(),
            "revision": fields.get("revision", revision),
            "downloaded_bytes": int(fields.get("downloaded_bytes") or 0),
            "expected_bytes": fields.get("expected_bytes"),
            "etag": fields.get("etag"),
            "detail": fields.get("detail") or "",
            "error_kind": fields.get("error_kind") or "",
            "verification": fields.get("verification") or "",
        }
        with status_lock:
            if status_terminal:
                return
            write_download_status(cache_root, payload)
            if state in {READY, INTERRUPTED, FAILED, INVALID}:
                status_terminal = True

    def persist_custom_revision(resolved_revision: str) -> None:
        if not is_custom_model_artifact(repo_id, filename):
            return
        try:
            pin_custom_model_revision(repo_id, resolved_revision, filename)
            stored = pinned_revision_for_repo(repo_id, filename)
        except Exception as exc:
            raise ModelMetadataPersistenceError(
                "Model bytes were verified, but the custom model revision "
                f"could not be persisted: {exc}"
            ) from exc
        if stored != resolved_revision:
            raise ModelMetadataPersistenceError(
                "Model bytes were verified, but the custom model revision "
                "was not persisted."
            )

    def persist_verified_artifact(
        local_path: Path,
        repo_cache: Path,
        resolved_revision: str,
        verified: dict,
    ) -> None:
        persist_custom_revision(resolved_revision)
        try:
            _persist_artifact_identity(
                repo_id,
                local_path,
                repo_cache,
                verified_sha256=str(verified.get("sha256") or ""),
                verified_size=int(verified["size"]),
            )
        except ModelIdentityPersistenceError as exc:
            raise ModelMetadataPersistenceError(
                "Model bytes were verified, but their trusted identity "
                f"could not be persisted: {exc}"
            ) from exc

    cached = None
    try:
        cached = find_cached_gguf_for_repo(
            repo_id,
            filename,
            cache_dir=str(cache_root),
            revision=revision,
        )
    except ModelCacheIntegrityError as exc:
        emit("failed", str(exc))
        save_state(INVALID, detail=str(exc), error_kind="integrity")
        raise
    if cached:
        record = get_downloaded_model_record(repo_id, filename) or {}
        cached_revision = str(record.get("revision") or "")
        try:
            persist_custom_revision(cached_revision)
        except ModelMetadataPersistenceError as exc:
            save_state(
                FAILED,
                detail=str(exc),
                error_kind="metadata",
                revision=cached_revision,
                downloaded_bytes=Path(cached).stat().st_size,
                expected_bytes=Path(cached).stat().st_size,
                verification="record",
            )
            emit("failed", str(exc))
            raise
        emit("completed", f"Using verified cache {cached}")
        try:
            save_state(
                READY,
                detail="Cached and verified",
                verification="record",
                revision=cached_revision,
                downloaded_bytes=Path(cached).stat().st_size,
                expected_bytes=Path(cached).stat().st_size,
            )
        except Exception as exc:
            raise ModelMetadataPersistenceError(
                f"Verified cache status could not be persisted: {exc}"
            ) from exc
        return cached

    lock_path = _lock_path(cache_root, repo_id, filename)
    acquire_download_lock(lock_path)
    previous = read_download_status(cache_root, repo_id, filename) or {}
    try:
        pinned = revision or pinned_revision_for_repo(repo_id, filename)
        save_state(QUEUED, detail="Resolving model revision", revision=pinned)
        emit("queued", f"{repo_id} / {filename}")
        try:
            resolved_revision = resolve_immutable_revision(
                repo_id,
                token,
                pinned,
                filename=filename,
                model_info=model_info,
            )
        except Exception as exc:
            message = user_message_for_error(exc)
            emit("failed", f"{message}\n{redact_secret(traceback.format_exc(), token)}")
            save_state(
                FAILED,
                detail=message,
                error_kind=classify_download_error(exc),
                revision=pinned,
            )
            raise DownloadFailed(message, kind=classify_download_error(exc)) from exc

        repo_cache = _hf_hub_repo_cache_dir(cache_root, repo_id)
        if prove_repo_cache_path(cache_root, repo_cache) is None:
            message = (
                "Refusing model cache access because the repository directory "
                f"failed containment proof: {repo_cache}"
            )
            save_state(
                INVALID,
                detail=message,
                error_kind="integrity",
                revision=resolved_revision,
            )
            raise ModelCacheIntegrityError(message)
        try:
            _validate_repo_cache_layout(repo_cache)
        except ModelCacheIntegrityError as exc:
            save_state(
                INVALID,
                detail=str(exc),
                error_kind="integrity",
                revision=resolved_revision,
            )
            raise

        if str(previous.get("state") or "") == INVALID:
            _remove_bad_snapshot(
                repo_cache,
                str(previous.get("revision") or resolved_revision),
                filename,
                normalize_etag(previous.get("etag")),
            )
            emit("started", "Previous verification failure; starting a clean download.")

        try:
            if fetch_metadata is None:
                metadata = fetch_hub_metadata(
                    repo_id, filename, resolved_revision, token
                )
            else:
                metadata = fetch_metadata()
        except Exception as exc:
            message = user_message_for_error(exc)
            emit(
                "failed",
                f"{message}\n{redact_secret(traceback.format_exc(), token)}",
            )
            save_state(
                FAILED,
                detail=message,
                error_kind=classify_download_error(exc),
                revision=resolved_revision,
            )
            raise DownloadFailed(message, kind=classify_download_error(exc)) from exc
        try:
            expected_size = validate_model_metadata_size(metadata)
            etag = normalize_etag(metadata.get("etag"))
            expected_sha256 = expected_sha256_for_repo(repo_id, filename)
            commit = str(metadata.get("commit_hash") or "").strip().lower()
            if not is_immutable_revision(commit):
                raise ModelDownloadPolicyError(
                    "Hugging Face metadata did not identify an immutable commit; "
                    "the download was not started.",
                    kind="metadata",
                )
            if commit != resolved_revision:
                raise ModelDownloadPolicyError(
                    f"Pinned revision {resolved_revision} does not match the "
                    f"Hugging Face commit {commit} for {filename}.",
                    kind="metadata",
                )
        except Exception as exc:
            message = user_message_for_error(exc)
            emit("failed", message)
            save_state(
                FAILED,
                detail=message,
                error_kind=classify_download_error(exc),
                revision=resolved_revision,
            )
            raise DownloadFailed(message, kind=classify_download_error(exc)) from exc

        adoption_path = repo_cache / "snapshots" / resolved_revision / filename
        if (
            _is_usable_gguf_artifact(adoption_path)
            and _path_is_inside(adoption_path, repo_cache)
            and not _blob_has_incomplete_sibling(adoption_path)
        ):
            try:
                if cancel_event is not None and cancel_event.is_set():
                    raise DownloadCancelled("Download cancelled.")
                save_state(
                    VERIFYING,
                    revision=resolved_revision,
                    expected_bytes=expected_size,
                    etag=etag,
                    downloaded_bytes=adoption_path.stat().st_size,
                    detail="Verifying existing cache",
                )
                emit("verification_started", adoption_path.name)
                verified = verify_downloaded_file(
                    adoption_path,
                    expected_size=expected_size,
                    etag=etag,
                    expected_sha256=expected_sha256,
                )
                if cancel_event is not None and cancel_event.is_set():
                    raise DownloadCancelled("Download cancelled.")
                persist_verified_artifact(
                    adoption_path,
                    repo_cache,
                    resolved_revision,
                    verified,
                )
                try:
                    save_state(
                        READY,
                        revision=resolved_revision,
                        expected_bytes=verified["size"],
                        downloaded_bytes=verified["size"],
                        etag=etag,
                        verification=verified["verification"],
                        detail=verified.get("note") or "Verified",
                    )
                except Exception as exc:
                    raise ModelMetadataPersistenceError(
                        f"Verified cache status could not be persisted: {exc}"
                    ) from exc
                final_path = _normalize_gguf_path(str(adoption_path))
                emit("verification_completed", verified.get("note") or "Verified")
                emit("completed", final_path)
                return final_path
            except DownloadCancelled as exc:
                save_state(
                    INTERRUPTED,
                    revision=resolved_revision,
                    expected_bytes=expected_size,
                    etag=etag,
                    downloaded_bytes=adoption_path.stat().st_size,
                    detail=user_message_for_error(exc),
                    error_kind="cancelled",
                )
                emit("cancelled", user_message_for_error(exc))
                raise
            except ModelVerificationError as exc:
                _remove_bad_snapshot(repo_cache, resolved_revision, filename, etag)
                save_state(
                    INVALID,
                    revision=resolved_revision,
                    expected_bytes=expected_size,
                    etag=etag,
                    detail=str(exc),
                    error_kind="integrity",
                    verification=exc.check,
                )
                emit("failed", f"{exc}\n{traceback.format_exc()}")
                raise
            except ModelMetadataPersistenceError as exc:
                save_state(
                    FAILED,
                    revision=resolved_revision,
                    expected_bytes=expected_size,
                    etag=etag,
                    downloaded_bytes=adoption_path.stat().st_size,
                    detail=str(exc),
                    error_kind="metadata",
                    verification=verified.get("verification", ""),
                )
                emit("failed", str(exc))
                raise

        try:
            ensure_download_free_space(cache_root, expected_size)
        except ModelDownloadPolicyError as exc:
            message = user_message_for_error(exc)
            emit("failed", message)
            save_state(
                FAILED,
                detail=message,
                error_kind=classify_download_error(exc),
                revision=resolved_revision,
                etag=etag,
                expected_bytes=expected_size,
            )
            raise DownloadFailed(message, kind=classify_download_error(exc)) from exc

        partial_state = reconcile_partial_blobs(repo_cache, etag)
        if partial_state == "restart":
            emit(
                "interrupted",
                "Remote file identity changed or the partial file was incompatible. "
                "Starting a clean download.",
            )
        elif partial_state == "partial":
            emit(
                "interrupted",
                "A partial file is already in the cache. "
                f"{_RESTART_NOTE}",
            )
        save_state(
            DOWNLOADING,
            revision=resolved_revision,
            expected_bytes=expected_size,
            etag=etag,
            downloaded_bytes=incomplete_byte_count(repo_cache, etag),
            detail="Downloading",
        )
        emit("started", f"revision {resolved_revision}")

        downloader = hf_download or default_hf_download
        attempt = 0
        while True:
            attempt += 1
            session = _TransferSession(
                cancel_event=cancel_event,
                stall_seconds=stall_seconds,
                on_log=lambda event, message, _attempt=attempt: emit(event, message),
                on_progress=on_progress,
            )

            def _mark_stalled(message: str, _session=session) -> None:
                save_state(
                    DOWNLOADING,
                    revision=resolved_revision,
                    expected_bytes=expected_size,
                    etag=etag,
                    downloaded_bytes=incomplete_byte_count(repo_cache, etag) or _session.done,
                    detail=message,
                    error_kind="stall",
                )

            def _clear_stalled(_session=session) -> None:
                save_state(
                    DOWNLOADING,
                    revision=resolved_revision,
                    expected_bytes=expected_size,
                    etag=etag,
                    downloaded_bytes=incomplete_byte_count(repo_cache, etag) or _session.done,
                    detail="Downloading",
                    error_kind="",
                )

            session.on_stall = _mark_stalled
            session.on_unstall = _clear_stalled
            if expected_size:
                session.total = int(expected_size)
            watcher = threading.Thread(target=session.watch, name="download-stall", daemon=True)
            watcher.start()
            bar_cls = _controlled_tqdm(tqdm_class or _HeadlessBar, session)
            local_path: Path | None = None
            verified: dict | None = None
            try:
                session.raise_if_stopped()
                returned = downloader(
                    repo_id=repo_id,
                    filename=filename,
                    revision=resolved_revision,
                    cache_dir=str(cache_root),
                    token=token,
                    tqdm_class=bar_cls,
                )
                # Cancellation may arrive after the downloader's final callback.
                session.raise_if_stopped()
                # Hashing a multi-gigabyte file can take longer than the stall
                # window. Stop the watcher before verification starts.
                _stop_transfer_watchdog(session, watcher)
                session.raise_if_stopped()
                local_path = resolve_snapshot_file(
                    Path(returned), repo_cache, resolved_revision, filename
                )
                save_state(
                    VERIFYING,
                    revision=resolved_revision,
                    expected_bytes=expected_size,
                    etag=etag,
                    downloaded_bytes=local_path.stat().st_size,
                    detail="Verifying download",
                )
                emit("verification_started", local_path.name)
                verified = verify_downloaded_file(
                    local_path,
                    expected_size=expected_size,
                    etag=etag,
                    expected_sha256=expected_sha256,
                )
                # Do not commit identity or READY after a late cancellation.
                session.raise_if_stopped()
                emit(
                    "verification_completed",
                    verified.get("note") or verified["verification"],
                )
                persist_verified_artifact(
                    local_path,
                    repo_cache,
                    resolved_revision,
                    verified,
                )
                final_path = _normalize_gguf_path(str(local_path))
                try:
                    save_state(
                        READY,
                        revision=resolved_revision,
                        expected_bytes=verified["size"],
                        downloaded_bytes=verified["size"],
                        etag=etag,
                        verification=verified["verification"],
                        detail=verified.get("note") or "Verified",
                    )
                except Exception as exc:
                    raise ModelMetadataPersistenceError(
                        f"Verified cache status could not be persisted: {exc}"
                    ) from exc
                emit("completed", final_path)
                return final_path
            except DownloadCancelled as exc:
                _stop_transfer_watchdog(session, watcher)
                save_state(
                    INTERRUPTED,
                    revision=resolved_revision,
                    expected_bytes=expected_size,
                    etag=etag,
                    downloaded_bytes=incomplete_byte_count(repo_cache, etag) or session.done,
                    detail=user_message_for_error(exc),
                    error_kind="cancelled",
                )
                emit("cancelled", user_message_for_error(exc))
                raise
            except ModelMetadataPersistenceError as exc:
                _stop_transfer_watchdog(session, watcher)
                save_state(
                    FAILED,
                    revision=resolved_revision,
                    expected_bytes=expected_size,
                    etag=etag,
                    downloaded_bytes=(
                        local_path.stat().st_size
                        if local_path is not None and local_path.is_file()
                        else session.done
                    ),
                    detail=str(exc),
                    error_kind="metadata",
                    verification=(
                        str(verified.get("verification") or "")
                        if verified is not None
                        else ""
                    ),
                )
                emit("failed", str(exc))
                raise
            except ModelVerificationError as exc:
                _stop_transfer_watchdog(session, watcher)
                _remove_bad_snapshot(repo_cache, resolved_revision, filename, etag)
                save_state(
                    INVALID,
                    revision=resolved_revision,
                    expected_bytes=expected_size,
                    etag=etag,
                    detail=str(exc),
                    error_kind="integrity",
                    verification=exc.check,
                )
                emit("failed", f"{exc}\n{traceback.format_exc()}")
                raise
            except ModelCacheIntegrityError as exc:
                _stop_transfer_watchdog(session, watcher)
                save_state(
                    INVALID,
                    revision=resolved_revision,
                    expected_bytes=expected_size,
                    etag=etag,
                    detail=str(exc),
                    error_kind="integrity",
                )
                emit("failed", f"{exc}\n{traceback.format_exc()}")
                raise
            except Exception as exc:
                _stop_transfer_watchdog(session, watcher)
                kind = classify_download_error(exc)
                message = user_message_for_error(exc)
                diagnostic = redact_secret(traceback.format_exc(), token)
                retryable = kind in {"network", "stall", "storage", "cancelled"}
                if kind in {"network", "stall"} and attempt < max_attempts:
                    delay = backoff_seconds[min(attempt - 1, len(backoff_seconds) - 1)]
                    emit(
                        "failed",
                        f"{message} Attempt {attempt} of {max_attempts}; "
                        f"retrying in {delay:.0f}s.\n{diagnostic}",
                    )
                    save_state(
                        DOWNLOADING,
                        revision=resolved_revision,
                        expected_bytes=expected_size,
                        etag=etag,
                        downloaded_bytes=incomplete_byte_count(repo_cache, etag) or session.done,
                        detail=f"Retrying after {kind} failure",
                        error_kind=kind,
                    )
                    if not _wait_backoff(delay, cancel_event, sleeper):
                        cancelled = DownloadCancelled("Download cancelled.")
                        save_state(
                            INTERRUPTED,
                            revision=resolved_revision,
                            expected_bytes=expected_size,
                            etag=etag,
                            downloaded_bytes=incomplete_byte_count(repo_cache, etag) or session.done,
                            detail=user_message_for_error(cancelled),
                            error_kind="cancelled",
                        )
                        emit("cancelled", user_message_for_error(cancelled))
                        raise cancelled
                    emit(
                        "retrying",
                        f"Retry attempt {attempt + 1} of {max_attempts}. {_RESTART_NOTE}",
                    )
                    continue
                state = INTERRUPTED if retryable else FAILED
                event = "interrupted" if retryable else "failed"
                save_state(
                    state,
                    revision=resolved_revision,
                    expected_bytes=expected_size,
                    etag=etag,
                    downloaded_bytes=incomplete_byte_count(repo_cache, etag) or session.done,
                    detail=message,
                    error_kind=kind,
                )
                emit(event, f"{message}\n{diagnostic}")
                raise DownloadFailed(message, kind=kind) from exc
            finally:
                _stop_transfer_watchdog(session, watcher)
    finally:
        release_download_lock(lock_path)
