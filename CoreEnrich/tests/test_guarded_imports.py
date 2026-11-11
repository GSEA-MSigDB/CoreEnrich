"""The import scanner sees dynamic imports PyInstaller would miss."""

from __future__ import annotations

import sys
from pathlib import Path

BUILD_SCRIPTS = Path(__file__).resolve().parents[1] / "build_scripts"
sys.path.insert(0, str(BUILD_SCRIPTS))
from guarded_imports import collect_deferred_imports  # noqa: E402


def _modules(tmp_path: Path) -> set[str]:
    found = collect_deferred_imports([tmp_path])
    modules: set[str] = set()
    for names in found.values():
        modules.update(names)
    return modules


def test_module_level_importlib_calls_are_reported(tmp_path: Path):
    (tmp_path / "direct.py").write_text(
        'import importlib\nimportlib.import_module("hf_xet")\n',
        encoding="utf-8",
    )
    (tmp_path / "alias.py").write_text(
        'from importlib import import_module\nimport_module("tiktoken")\n',
        encoding="utf-8",
    )
    assert _modules(tmp_path) == {"hf_xet", "tiktoken"}


def test_nested_import_module_call_is_still_reported(tmp_path: Path):
    (tmp_path / "nested.py").write_text(
        "def load():\n"
        "    import importlib\n"
        "    return importlib.import_module('leidenalg')\n",
        encoding="utf-8",
    )
    assert "leidenalg" in _modules(tmp_path)
    assert "importlib" in _modules(tmp_path)
