"""Project vs PyInstaller bundle paths (writable root, resource root)."""

from __future__ import annotations

import sys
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
