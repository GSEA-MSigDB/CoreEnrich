"""GGUF / model file and path utilities extracted from runtime.py.

This module contains small, platform-aware helpers for probing GGUF metadata,
path variants (Windows extended-length), and ensuring a stable `.gguf` filename
is available for native loaders.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
from pathlib import Path


class ModelCacheIntegrityError(RuntimeError):
    """Raised when a cached model no longer matches its recorded identity."""


def configure_huggingface_hub_env() -> None:
    """Quiet Hub cache warnings that assume Windows Developer Mode or admin.

    Hugging Face still stores blobs by copying when the process cannot create
    symlinks. Caching works either way; we just do not prompt users to elevate.
    Must run before ``huggingface_hub`` is imported (it reads these at import).
    """
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


configure_huggingface_hub_env()


_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_GGUF_NAME_RE = re.compile(r"\.gguf$", re.IGNORECASE)


def safe_relative_gguf_path(name: str) -> str | None:
    """Return a repo-relative ``.gguf`` path, or None when it can escape.

    Subdirectories are allowed. ``..``, absolute paths, drive letters, and
    NUL bytes are not, so a filename cannot be joined into a delete path
    outside the snapshot directory.
    """
    text = str(name or "").replace("\\", "/").strip()
    if not text or "\x00" in text or text.startswith("/"):
        return None
    if re.match(r"^[A-Za-z]:", text):
        return None
    parts: list[str] = []
    for part in text.split("/"):
        if part in {"", "."}:
            continue
        if (
            part == ".."
            or part.endswith(":")
            or part.endswith(".")
            or part.endswith(" ")
            or any(ch in part for ch in '<>:"|?*')
        ):
            return None
        parts.append(part)
    if not parts or _GGUF_NAME_RE.search(parts[-1]) is None:
        return None
    return "/".join(parts)


def safe_blob_name(name: str | None) -> str | None:
    """Return one blob filename segment, or None when it is not a name."""
    text = str(name or "").strip().strip('"')
    if text.lower().startswith("w/"):
        text = text[2:].strip().strip('"')
    text = text.lower()
    if (
        not text
        or text in {".", ".."}
        or ".." in text
        or len(text) > 200
        or any(ch in text for ch in "/\\:\x00")
    ):
        return None
    return text


def lexical_path_inside(path: Path, root: Path) -> bool:
    """Return True when ``path`` stays inside ``root`` without following links.

    ``os.path.abspath`` removes ``..`` but does not resolve the final symlink.
    That keeps an in-cache snapshot pointer deletable and rejects a path that
    climbs out of the cache.
    """
    named = _abspath(path)
    base = _abspath(root)
    if named is None or base is None:
        return False
    try:
        named.relative_to(base)
    except ValueError:
        return False
    return True


def get_hf_token(hf_token: str | None = None) -> str | None:
    """Return a sanitized HF token if provided, otherwise None."""
    if hf_token is None:
        return None
    try:
        t = str(hf_token).strip()
    except Exception:
        return None
    return t if t else None


def _model_cache_dir() -> str:
    """Hugging Face Hub download root."""
    import coreenrich.lea_paths as lea_paths

    root = lea_paths.get_model_cache_dir()
    return str(root.expanduser().absolute())


def _normalize_gguf_path(model_path: str) -> str:
    """Return stable absolute path string."""
    try:
        return str(Path(model_path).expanduser().absolute())
    except Exception:
        return os.path.abspath(str(model_path))


def _windows_extended_path(path: str) -> str:
    """Return Windows extended-length form; no-op on other platforms."""
    if sys.platform != "win32":
        return path
    if path.startswith("\\\\?\\"):
        return path
    if len(path) < 260:
        return path
    if path.startswith("\\\\"):
        return "\\\\?\\UNC\\" + path.lstrip("\\")
    return "\\\\?\\" + path


def _windows_plain_path(path: str) -> str:
    """Drop Windows extended-length prefix; no-op otherwise."""
    if sys.platform != "win32":
        return path
    if path.startswith("\\\\?\\UNC\\"):
        return "\\" + path[8:]
    if path.startswith("\\\\?\\"):
        return path[4:]
    return path


def _path_variants(path: str) -> list[str]:
    """Platform-safe candidate variants for probing the same filesystem entry."""
    p = _normalize_gguf_path(path)
    variants = [p]
    if sys.platform == "win32":
        ext = _windows_extended_path(p)
        plain = _windows_plain_path(p)
        if ext not in variants:
            variants.append(ext)
        if plain not in variants:
            variants.append(plain)
    return variants


def _is_usable_gguf_artifact(path: Path, expected_size: int | None = None) -> bool:
    """Return True when ``path`` is a non-empty GGUF, not an incomplete download."""
    name = path.name.lower()
    if name.endswith(".incomplete") or name.endswith(".lock"):
        return False
    if not _path_is_regular_file(str(path)):
        return False
    try:
        size = path.stat().st_size
    except OSError:
        return False
    if size <= 0:
        return False
    if expected_size is not None and int(expected_size) > 0 and size != int(expected_size):
        return False
    return True


def _path_is_regular_file(path: str) -> bool:
    """Platform-safe file check (Windows extended paths included)."""
    if not path:
        return False
    for p in _path_variants(path):
        try:
            if Path(p).is_file():
                return True
        except Exception:
            pass
        try:
            st = os.stat(p)
            try:
                import stat as _stat

                if _stat.S_ISREG(st.st_mode):
                    return True
            except Exception:
                if os.path.exists(p) and os.path.isfile(p):
                    return True
        except Exception:
            pass
    return False


def _hf_hub_repo_cache_dir(cache_root: Path, repo_id: str) -> Path:
    return cache_root / f"models--{repo_id.replace('/', '--')}"


def _under(path: Path, root: Path) -> bool:
    try:
        return os.path.commonpath([str(path), str(root)]) == str(root)
    except (ValueError, OSError):
        return False


def _abspath(path: Path) -> Path | None:
    """Absolute path with symlinks kept.

    Hub snapshot names are pointers. ``os.path.abspath`` is how the Hub
    names one; ``realpath`` would follow it and drop the commit.
    """
    try:
        return Path(os.path.abspath(Path(path).expanduser()))
    except (OSError, ValueError):
        return None


def _path_is_inside(path: Path, root: Path) -> bool:
    """Return True when ``path`` is a file in the repo cache ``root``.

    A regular file is the Windows cache. A symlink is the macOS and Linux
    cache, and its real file must sit in a Hub blob directory.
    """
    named = _abspath(path)
    repo = _abspath(root)
    if named is None or repo is None or not _under(named, repo):
        return False
    if not os.path.islink(path):
        return True
    try:
        target = Path(os.path.realpath(path))
        repo_real = Path(os.path.realpath(repo))
    except OSError:
        return False
    stores = (repo_real / "blobs", repo_real.parent / "blobs")
    return any(_under(target, store) for store in stores)


def _snapshot_parts(path: Path, repo_cache: Path) -> tuple[str, ...] | None:
    """Return ``snapshots/<revision>/<relative>`` without following a pointer."""
    named = _abspath(path)
    repo = _abspath(repo_cache)
    if named is None or repo is None:
        return None
    try:
        parts = named.relative_to(repo).parts
    except ValueError:
        return None
    if len(parts) < 3 or parts[0] != "snapshots":
        return None
    return parts


def _snapshot_revision(path: Path, repo_cache: Path) -> str | None:
    """Return the commit directory under ``snapshots/`` without following a pointer."""
    if not _path_is_inside(path, repo_cache):
        return None
    parts = _snapshot_parts(path, repo_cache)
    if parts is None:
        return None
    revision = parts[1].strip()
    return revision or None


def _snapshot_filename(path: Path, repo_cache: Path) -> str | None:
    """Return the repo-relative file under ``snapshots/<revision>/``."""
    parts = _snapshot_parts(path, repo_cache)
    if parts is None:
        return None
    return "/".join(parts[2:])


def _matches_snapshot_filename(path: Path, repo_cache: Path, filename: str) -> bool:
    relative = _snapshot_filename(path, repo_cache)
    wanted = str(filename).replace("\\", "/").lower()
    return relative is not None and relative.lower() == wanted


def _read_hf_ref_revision(repo_cache: Path, ref: str = "main") -> str | None:
    """Read a safe Hugging Face ref such as ``refs/main``."""
    ref_path = repo_cache / "refs" / ref
    try:
        revision = ref_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if (
        not revision
        or revision in {".", ".."}
        or "/" in revision
        or "\\" in revision
    ):
        return None
    return revision


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(4 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _hf_blob_sha256(path: Path) -> str | None:
    """Return the SHA-256 named by a snapshot pointer, without reading bytes.

    The pointer links to ``blobs/<sha256>``. An Xet blob links that name
    onward; the second name is not the file hash, so it is not read.
    """
    try:
        if not os.path.islink(path):
            return None
        name = Path(os.readlink(path)).name
    except OSError:
        return None
    return name.lower() if _SHA256_RE.fullmatch(name) else None


def _artifact_metadata(path: Path, repo_cache: Path) -> dict:
    stat_result = path.stat()
    digest = _hf_blob_sha256(path) or _file_sha256(path)
    return {
        "path": _normalize_gguf_path(str(path)),
        "filename": _snapshot_filename(path, repo_cache) or path.name,
        "revision": _snapshot_revision(path, repo_cache),
        "sha256": digest,
        "size": int(stat_result.st_size),
        "mtime_ns": int(stat_result.st_mtime_ns),
    }


def _record_matches_artifact(
    record: dict,
    path: Path,
    repo_cache: Path,
    filename: str,
    current_revision: str | None,
    *,
    verify_digest: bool = True,
) -> bool:
    """Validate a persisted model record without trusting path alone."""
    expected_revision = str(record.get("revision") or "")
    expected_digest = str(record.get("sha256") or "").lower()
    if (
        not expected_revision
        or not _SHA256_RE.fullmatch(expected_digest)
        or str(record.get("filename") or "").lower() != filename.lower()
        or _snapshot_revision(path, repo_cache) != expected_revision
        or (current_revision and expected_revision != current_revision)
    ):
        return False

    if verify_digest:
        actual_digest = _file_sha256(path)
    else:
        stat_result = path.stat()
        blob_digest = _hf_blob_sha256(path)
        if blob_digest is not None:
            actual_digest = blob_digest
        elif (
            record.get("size") == int(stat_result.st_size)
            and record.get("mtime_ns") == int(stat_result.st_mtime_ns)
        ):
            actual_digest = expected_digest
        else:
            actual_digest = _file_sha256(path)
    if actual_digest.lower() != expected_digest:
        raise ModelCacheIntegrityError(
            f"Cached model digest mismatch for {path}; refusing to load it."
        )
    return True


def _persist_artifact_identity(repo_id: str, path: Path, repo_cache: Path) -> None:
    from coreenrich.model_catalog import (
        get_downloaded_model_record,
        save_downloaded_model_path,
    )

    metadata = _artifact_metadata(path, repo_cache)
    revision = str(metadata.get("revision") or "")
    if not revision or revision.lower() in {"main", "master", "head"}:
        raise ModelCacheIntegrityError(
            f"Cached model is not under an immutable snapshot revision: {path}"
        )
    previous = get_downloaded_model_record(repo_id) or {}
    old_identity = (
        str(previous.get("revision") or ""),
        str(previous.get("sha256") or ""),
    )
    new_identity = (
        str(metadata.get("revision") or ""),
        str(metadata.get("sha256") or ""),
    )
    if previous and old_identity != new_identity:
        try:
            from coreenrich.llama_fit import clear_cached_fit_for_model

            clear_cached_fit_for_model(repo_id)
        except Exception:
            pass
    if not save_downloaded_model_path(repo_id, **metadata):
        raise ModelCacheIntegrityError(
            f"Could not persist model identity metadata for {path}."
        )


def _blob_has_incomplete_sibling(path: Path) -> bool:
    """Return True when Hub still has ``<etag>.incomplete`` beside this file.

    The snapshot pointer links at ``blobs/<etag>``. That is where a download
    writes its partial file. The later Xet link is not the partial.
    """
    try:
        if os.path.islink(path):
            link = Path(os.readlink(path))
            blob = link if link.is_absolute() else path.parent / link
        else:
            blob = path
        located = _abspath(blob)
    except OSError:
        return False
    if located is None:
        return False
    return Path(str(located) + ".incomplete").is_file()


def _catalog_pinned_revision(
    repo_id: str, filename: str | None = None
) -> str | None:
    try:
        from coreenrich.model_catalog import pinned_revision_for_repo
    except Exception:
        return None
    try:
        return pinned_revision_for_repo(repo_id, filename)
    except Exception:
        return None


def _unverified_download_blocks_use(
    cache_root: Path, repo_id: str, filename: str
) -> bool:
    try:
        from coreenrich.model_download import download_status_blocks_use
    except Exception:
        return False
    try:
        return download_status_blocks_use(cache_root, repo_id, filename)
    except Exception:
        return False


def find_cached_gguf_for_repo(
    repo_id: str,
    filename: str,
    cache_dir: str | None = None,
    revision: str | None = None,
    *,
    verify_digest: bool = True,
) -> str | None:
    """Return a GGUF path that belongs to ``repo_id`` only.

    Filename matches in other repositories are ignored. A persisted path map
    entry is used only when it still points inside that repository cache.

    ``verify_digest`` reads the file and compares it with the saved SHA-256.
    Load and download leave it on. A model-list status check turns it off so
    opening that list does not read every cached model.
    """
    safe_filename = safe_relative_gguf_path(filename)
    if not repo_id or safe_filename is None:
        return None
    filename = safe_filename
    cache_root = Path(cache_dir or _model_cache_dir())
    repo_cache = _hf_hub_repo_cache_dir(cache_root, repo_id)
    if _unverified_download_blocks_use(cache_root, repo_id, filename):
        return None

    pinned = str(
        revision or _catalog_pinned_revision(repo_id, filename) or ""
    ).strip()
    try:
        from coreenrich.model_catalog import get_downloaded_model_record

        mapped_record = get_downloaded_model_record(repo_id)
    except Exception:
        mapped_record = None
    recorded_revision = ""
    if isinstance(mapped_record, dict):
        recorded_revision = str(mapped_record.get("revision") or "").strip()
    ref_revision = "" if pinned else (_read_hf_ref_revision(repo_cache) or "")

    def _snapshot_file(rev: str) -> Path | None:
        if not rev:
            return None
        candidate = repo_cache / "snapshots" / rev / filename
        if (
            _is_usable_gguf_artifact(candidate)
            and _path_is_inside(candidate, repo_cache)
            and _matches_snapshot_filename(candidate, repo_cache, filename)
            and not _blob_has_incomplete_sibling(candidate)
        ):
            return candidate
        return None

    # A catalog pin always wins. refs/main wins only when that snapshot is
    # present; a moved ref with no file must not hide a verified record.
    if pinned:
        current_revision = pinned
    elif _snapshot_file(ref_revision) is not None:
        current_revision = ref_revision
    elif recorded_revision:
        current_revision = recorded_revision
    else:
        current_revision = ref_revision
    mapped = mapped_record.get("path") if isinstance(mapped_record, dict) else None
    if mapped and _is_usable_gguf_artifact(Path(str(mapped))):
        mapped_path = Path(str(mapped))
        if (
            _path_is_inside(mapped_path, repo_cache)
            and _matches_snapshot_filename(mapped_path, repo_cache, filename)
            and not _blob_has_incomplete_sibling(mapped_path)
            and _record_matches_artifact(
                mapped_record,
                mapped_path,
                repo_cache,
                filename,
                current_revision or None,
                verify_digest=verify_digest,
            )
        ):
            return _normalize_gguf_path(str(mapped_path))

    if not repo_cache.is_dir():
        return None
    if current_revision:
        current = repo_cache / "snapshots" / current_revision / filename
        if (
            _is_usable_gguf_artifact(current)
            and _path_is_inside(current, repo_cache)
            and _matches_snapshot_filename(current, repo_cache, filename)
            and not _blob_has_incomplete_sibling(current)
        ):
            _persist_artifact_identity(repo_id, current, repo_cache)
            return _normalize_gguf_path(str(current))
        return None

    snapshots = repo_cache / "snapshots"
    if not snapshots.is_dir():
        return None
    matches: list[Path] = []
    for path in snapshots.rglob("*"):
        try:
            if (
                _is_usable_gguf_artifact(path)
                and _matches_snapshot_filename(path, repo_cache, filename)
                and _path_is_inside(path, repo_cache)
                and not _blob_has_incomplete_sibling(path)
            ):
                matches.append(path)
        except OSError:
            continue
    if not matches:
        return None
    if len(matches) != 1:
        return None
    selected = matches[0]
    _persist_artifact_identity(repo_id, selected, repo_cache)
    return _normalize_gguf_path(str(selected))


def list_cached_files_for_repo(
    repo_id: str,
    filename: str,
    cache_dir: str | None = None,
) -> list[Path]:
    """List GGUF files for ``filename`` that live under ``repo_id``'s cache."""
    if not repo_id or not filename:
        return []
    cache_root = Path(cache_dir or _model_cache_dir())
    repo_cache = _hf_hub_repo_cache_dir(cache_root, repo_id)
    if not repo_cache.is_dir():
        return []
    found: list[Path] = []
    for path in repo_cache.rglob("*"):
        try:
            if (
                _is_usable_gguf_artifact(path)
                and _matches_snapshot_filename(path, repo_cache, filename)
                and _path_is_inside(path, repo_cache)
            ):
                found.append(path)
        except OSError:
            continue
    return found


def _remove_path_entry(path: Path, errors: list[str]) -> bool:
    try:
        if path.is_symlink() or path.is_file():
            path.unlink()
            return True
    except OSError as exc:
        errors.append(f"{path}: {exc}")
        return False
    return False


def remove_cached_model_artifacts(model: str) -> tuple[int, list[str]]:
    """Remove cached local model files and related metadata for a catalog model.

    Deletes matching GGUF files, the Hugging Face hub cache folder for the repo
    (blobs/refs/snapshots), the ``model_paths.json`` entry, and any saved VRAM
    fit profile.

    Returns ``(removed_count, errors)`` where ``removed_count`` counts deleted
    files plus one per removed cache directory tree.
    """
    try:
        from coreenrich.llama_fit import clear_cached_fit_for_model
        from coreenrich.model_catalog import (
            LLAMACPP_MODELS,
            get_downloaded_model_path,
            remove_downloaded_model_path,
            resolve_model_name as _resolve_model_name,
        )
    except Exception:
        def clear_cached_fit_for_model(_key: str) -> None:
            return

        LLAMACPP_MODELS = {}

        def _resolve_model_name(x):
            return x

        def get_downloaded_model_path(_repo_id: str):
            return None

        def remove_downloaded_model_path(_repo_id: str) -> None:
            return

    canonical = _resolve_model_name(model)
    cfg = LLAMACPP_MODELS.get(canonical) or {}
    repo_id = str(cfg.get("repo_id") or "").strip()
    filename = cfg.get("filename")
    if not filename:
        return 0, []
    cache_root = Path(_model_cache_dir())
    if not cache_root.is_dir():
        if repo_id:
            remove_downloaded_model_path(repo_id)
            clear_cached_fit_for_model(repo_id)
        return 0, []

    removed = 0
    errors: list[str] = []
    repo_cache_dir = _hf_hub_repo_cache_dir(cache_root, repo_id) if repo_id else None

    mapped = get_downloaded_model_path(repo_id) if repo_id else None
    if mapped:
        mapped_path = Path(mapped)
        if repo_cache_dir is not None and _path_is_inside(mapped_path, repo_cache_dir):
            if _remove_path_entry(mapped_path, errors):
                removed += 1

    if repo_id:
        if repo_cache_dir is not None and repo_cache_dir.is_dir():
            try:
                shutil.rmtree(repo_cache_dir)
                removed += 1
            except OSError as exc:
                errors.append(f"{repo_cache_dir}: {exc}")
        remove_downloaded_model_path(repo_id)
        clear_cached_fit_for_model(repo_id)

    return removed, errors


def discard_incomplete_model_cache(
    repo_id: str,
    filename: str,
    cache_dir: str | None = None,
) -> None:
    """Remove leftover Hub files when a download did not produce a usable GGUF.

    Hugging Face creates ``models--owner--repo`` before reconstruction finishes.
    A dropped connection can leave that folder behind without a complete model.
    """
    if not repo_id or not filename:
        return
    cd = cache_dir or _model_cache_dir()
    if find_cached_gguf_for_repo(
        repo_id, filename, cache_dir=cd, verify_digest=False
    ):
        return
    repo_cache = _hf_hub_repo_cache_dir(Path(cd), repo_id)
    if repo_cache.is_dir():
        shutil.rmtree(repo_cache, ignore_errors=True)
    try:
        from coreenrich.model_catalog import remove_downloaded_model_path

        remove_downloaded_model_path(repo_id)
    except Exception:
        pass


def model_has_cache_artifacts(model: str) -> bool:
    """Return True when a catalog model has a usable cached GGUF."""
    try:
        from coreenrich.model_catalog import (
            LLAMACPP_MODELS,
            resolve_model_name as _resolve_model_name,
        )
    except Exception:
        LLAMACPP_MODELS = {}

        def _resolve_model_name(x):
            return x

    canonical = _resolve_model_name(model)
    cfg = LLAMACPP_MODELS.get(canonical) or {}
    repo_id = str(cfg.get("repo_id") or "").strip()
    filename = cfg.get("filename")
    if not repo_id or not filename:
        return False
    try:
        return bool(
            find_cached_gguf_for_repo(
                repo_id,
                str(filename),
                cache_dir=str(Path(_model_cache_dir())),
                verify_digest=False,
            )
        )
    except ModelCacheIntegrityError:
        return False


def ensure_model_available(
    repo_id: str,
    filename: str,
    token: str | None = None,
    cache_dir: str | None = None,
    tqdm_class=None,
    on_event=None,
    on_progress=None,
    cancel_event=None,
    revision: str | None = None,
) -> str:
    """Download or reuse a verified GGUF snapshot for ``repo_id``.

    Partial files are kept when a transfer is interrupted. A model is returned
    only after revision, size, and available checksum checks pass.
    """
    from coreenrich.model_download import download_model

    return download_model(
        repo_id,
        filename,
        token=token,
        cache_dir=cache_dir,
        tqdm_class=tqdm_class,
        on_event=on_event,
        on_progress=on_progress,
        cancel_event=cancel_event,
        revision=revision,
    )
