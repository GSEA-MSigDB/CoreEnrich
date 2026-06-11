"""PyInstaller hook for the coreenrich package.

Ensures every submodule is collected (CLI/GUI/runtime paths differ) and adds
third-party modules only referenced from deferred import sites in our sources.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

_HOOKS_DIR = Path(__file__).resolve().parent
_BUILD_SCRIPTS = _HOOKS_DIR.parent
_PKG_DIR = _BUILD_SCRIPTS.parent / "src" / "coreenrich"

if str(_BUILD_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_BUILD_SCRIPTS))

from guarded_imports import third_party_deferred_imports  # noqa: E402


def _skip_noise_submodules(name: str) -> bool:
    n = name.lower()
    if ".tests." in n or n.endswith(".tests"):
        return False
    return True


hiddenimports = collect_submodules("coreenrich", filter=_skip_noise_submodules)
datas = collect_data_files("coreenrich")

if _PKG_DIR.is_dir():
    hiddenimports += sorted(third_party_deferred_imports([_PKG_DIR]))

hiddenimports = sorted(set(hiddenimports))
