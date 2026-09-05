"""Project vs PyInstaller bundle paths (writable root, resource root)."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path


def is_pyinstaller_bundle() -> bool:
    return bool(getattr(sys, "frozen", False)) and hasattr(sys, "_MEIPASS")


def bundle_root() -> Path:
    """Directory where application .py modules live (extracted bundle or repo root)."""
    if is_pyinstaller_bundle():
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parent


def frozen_runtime_executable() -> Path:
    """Return the frozen executable used to spawn analysis.

    The GUI is a noconsole binary. QProcess still attaches pipes, and
    ``ensure_stdio_streams`` reconnects stdout/stderr in the child.
    """
    return Path(sys.executable)


_hardened_writable_roots: set[str] = set()


def harden_private_path(path: Path, *, directory: bool = False) -> None:
    """Apply owner-only POSIX mode and, on Windows, an owner-only DACL."""
    path = Path(path)
    mode = 0o700 if directory else 0o600
    try:
        os.chmod(path, mode)
    except OSError:
        pass
    if sys.platform == "win32":
        try:
            from coreenrich.secret_store import harden_windows_acl

            harden_windows_acl(path)
        except Exception:
            pass


def app_writable_root() -> Path:
    """Directory for outputs, model cache, and subprocess cwd."""
    root = Path.home() / ".coreenrich"
    root.mkdir(parents=True, exist_ok=True)
    key = str(root)
    if key not in _hardened_writable_roots:
        harden_private_path(root, directory=True)
        _hardened_writable_roots.add(key)
    return root

def get_output_dir(method: str) -> Path:
    """Centralized creation and resolution of method-specific output directories."""
    # Maps method names directly to folder names.
    # Fallback to f"{method}_results"
    folder_name = f"{method}_results"
    out_dir = app_writable_root() / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def sanitize_run_label(name: str) -> str:
    """Filesystem-safe label for a run subfolder."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
    return safe if safe else "run"


def input_path_run_label(input_path: str) -> str:
    """Derive a run label from an input file or directory path."""
    p = Path(input_path)
    label = p.name if p.is_dir() else p.stem
    return sanitize_run_label(label)


def create_run_output_dir(method: str, input_path: str) -> Path:
    """Create a per-run subfolder under the method's results root.

    Subfolder name: ``{dataset_label}_{YYYYMMDD_HHMMSS}_{mmm}``.
    """
    base = get_output_dir(method)
    label = input_path_run_label(input_path)
    ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    ms = int(time.time() * 1000) % 1000
    run_dir = base / f"{label}_{ts}_{ms:03d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


METHOD_REPORT_PATTERNS: dict[str, list[str]] = {
    "lea": ["LEA_Cluster_Analysis.html", "LEA_Cluster_Analysis.json"],
    "lera": ["LERA_Analysis.html", "LERA_Analysis.json"],
    "annotate": [
        "*.annotate.html",
        "*.annotate.json",
        "*.annotate.*.html",
        "*.annotate.*.json",
    ],
    "self_assess": ["Self_Assessment.html", "Self_Assessment.json"],
}


def find_latest_report(method: str) -> Path | None:
    """Return the newest report file under run subfolders (or legacy flat layout)."""
    base = get_output_dir(method)
    patterns = METHOD_REPORT_PATTERNS.get(method, [])
    if not patterns:
        return None

    candidates: list[Path] = []
    for entry in base.iterdir():
        if entry.is_dir():
            for pattern in patterns:
                candidates.extend(entry.glob(pattern))
    for pattern in patterns:
        candidates.extend(base.glob(pattern))

    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)

def get_model_cache_dir() -> Path:
    """Directory for storing downloaded .gguf models."""
    d = app_writable_root() / "model_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d

def get_token_cache_path() -> Path:
    """Legacy plaintext token cache path, retained only for secure migration."""
    return app_writable_root() / "token_cache.json"


def get_credential_store_path() -> Path:
    """Path to the current-user DPAPI payload used on Windows."""
    return app_writable_root() / "credentials.dpapi.json"


def get_token_preferences_path() -> Path:
    """Non-secret preferences associated with remembered credentials."""
    return app_writable_root() / "credential_preferences.json"


def get_custom_models_path() -> Path:
    """Path to the user's custom models configuration."""
    return app_writable_root() / "custom_models.json"

def get_model_fit_cache_path() -> Path:
    """Path to the cached model VRAM fit profiles json."""
    return app_writable_root() / "model_fit.json"

def get_model_paths_map_path() -> Path:
    """Path to the mapping of canonical model names to their file paths."""
    return app_writable_root() / "model_paths.json"


def get_network_cache_dir() -> Path:
    """Directory for cached interaction networks (HumanNet)."""
    d = app_writable_root() / "network_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Write ``text`` to ``path`` via a same-directory replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        prefix=".tmp_", suffix=path.suffix or ".txt", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding=encoding) as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, payload: object) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def write_private_json(path: Path, payload: object) -> None:
    """Write JSON with owner-only permissions when the OS supports them."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(str(path), flags, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass

