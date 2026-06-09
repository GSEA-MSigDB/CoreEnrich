"""GGUF / model file and path utilities extracted from runtime.py.

This module contains small, platform-aware helpers for probing GGUF metadata,
path variants (Windows extended-length), and ensuring a stable `.gguf` filename
is available for native loaders.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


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
    target_name = str(filename).lower()
    seen_paths: set[str] = set()

    mapped = get_downloaded_model_path(repo_id) if repo_id else None
    if mapped:
        mapped_path = Path(mapped)
        seen_paths.add(str(mapped_path.resolve(strict=False)))
        if _remove_path_entry(mapped_path, errors):
            removed += 1

    for p in cache_root.rglob("*"):
        try:
            if not p.is_file():
                continue
            if p.name.lower() != target_name:
                continue
            resolved = str(p.resolve(strict=False))
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            if _remove_path_entry(p, errors):
                removed += 1
        except OSError as exc:
            errors.append(f"{p}: {exc}")

    if repo_id:
        repo_cache_dir = _hf_hub_repo_cache_dir(cache_root, repo_id)
        if repo_cache_dir.is_dir():
            try:
                shutil.rmtree(repo_cache_dir)
                removed += 1
            except OSError as exc:
                errors.append(f"{repo_cache_dir}: {exc}")
        remove_downloaded_model_path(repo_id)
        clear_cached_fit_for_model(repo_id)

    return removed, errors


def model_has_cache_artifacts(model: str) -> bool:
    """Return True when a catalog model has on-disk cache data or path metadata."""
    try:
        from coreenrich.model_catalog import (
            LLAMACPP_MODELS,
            get_downloaded_model_path,
            resolve_model_name as _resolve_model_name,
        )
    except Exception:
        LLAMACPP_MODELS = {}

        def _resolve_model_name(x):
            return x

        def get_downloaded_model_path(_repo_id: str):
            return None

    canonical = _resolve_model_name(model)
    cfg = LLAMACPP_MODELS.get(canonical) or {}
    repo_id = str(cfg.get("repo_id") or "").strip()
    filename = cfg.get("filename")
    cache_root = Path(_model_cache_dir())
    if filename and cache_root.is_dir():
        target_name = str(filename).lower()
        for p in cache_root.rglob("*"):
            try:
                if p.is_file() and p.name.lower() == target_name:
                    return True
            except OSError:
                continue
    if repo_id:
        mapped = get_downloaded_model_path(repo_id)
        if mapped:
            return True
        repo_cache_dir = _hf_hub_repo_cache_dir(cache_root, repo_id)
        if repo_cache_dir.is_dir():
            return True
    return False


def ensure_model_available(
    repo_id: str,
    filename: str,
    token: str | None = None,
    cache_dir: str | None = None,
    tqdm_class=None,
) -> str:
    """
    Ensure a GGUF file is available locally. If the file exists in `cache_dir`
    return its normalized path; otherwise download it from the Hugging Face Hub
    using `hf_hub_download` and return the downloaded path.

    Parameters:
      - repo_id, filename: HF repo and filename (required)
      - token: optional HF token (cleaned by callers)
      - cache_dir: optional cache directory (defaults to internal model_cache)
      - tqdm_class: optional progress class forwarded to `hf_hub_download`

    Raises: any exception from `hf_hub_download` on failure.
    """
    if not repo_id or not filename:
        raise ValueError(
            "repo_id and filename are required to ensure model availability")
    cd = cache_dir or _model_cache_dir()
    candidate = str(Path(cd) / filename)
    if _path_is_regular_file(candidate):
        return _normalize_gguf_path(candidate)

    try:
        from coreenrich.model_catalog import get_downloaded_model_path

        mapped = get_downloaded_model_path(repo_id)
        if mapped and _path_is_regular_file(mapped):
            return _normalize_gguf_path(mapped)
    except Exception:
        pass

    # Search the cache tree for a matching filename (handles HF nested cache layout)
    try:
        root = Path(cd)
        if root.exists() and root.is_dir():
            for p in root.rglob("*"):
                try:
                    if p.is_file() and p.name.lower() == filename.lower():
                        return _normalize_gguf_path(str(p))
                except Exception:
                    continue
    except Exception:
        pass

    # Download via huggingface_hub in a single location to centralize behavior.
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    try:
        from huggingface_hub import hf_hub_download

        try:
            from huggingface_hub.utils import disable_progress_bars

            disable_progress_bars()
        except Exception:
            pass

        local = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            cache_dir=cd,
            token=token,
            tqdm_class=tqdm_class,
        )
        try:
            from coreenrich.model_catalog import save_downloaded_model_path
            save_downloaded_model_path(repo_id, str(local))
        except Exception:
            pass
        return _normalize_gguf_path(local)
    except Exception:
        raise
