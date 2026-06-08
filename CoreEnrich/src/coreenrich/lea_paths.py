"""Project vs PyInstaller bundle paths (writable root, resource root)."""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path


def is_pyinstaller_bundle() -> bool:
    return bool(getattr(sys, "frozen", False)) and hasattr(sys, "_MEIPASS")


def bundle_root() -> Path:
    """Directory where application .py modules live (extracted bundle or repo root)."""
    if is_pyinstaller_bundle():
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parent


def app_writable_root() -> Path:
    """Directory for outputs, model cache, and subprocess cwd."""
    root = Path.home() / ".coreenrich"
    root.mkdir(parents=True, exist_ok=True)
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
    """Path to the cached API tokens JSON."""
    return app_writable_root() / "token_cache.json"

def get_custom_models_path() -> Path:
    """Path to the user's custom models configuration."""
    return app_writable_root() / "custom_models.json"

def get_model_fit_cache_path() -> Path:
    """Path to the cached model VRAM fit profiles json."""
    return app_writable_root() / "model_fit.json"

def get_model_paths_map_path() -> Path:
    """Path to the mapping of canonical model names to their file paths."""
    return app_writable_root() / "model_paths.json"

def get_annotate_logs_dir() -> Path:
    """Directory for storing fallback annotation operation logs."""
    d = app_writable_root() / "annotate_logs"
    d.mkdir(parents=True, exist_ok=True)
    return d
