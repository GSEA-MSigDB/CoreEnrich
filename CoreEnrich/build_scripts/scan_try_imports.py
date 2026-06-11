"""CLI: verify PyInstaller hiddenimports cover deferred (non-toplevel) imports.

Usage:
    python scan_try_imports.py [--check] [paths...]

Default paths: src/coreenrich and build_scripts/lea_launcher.py.
``--check`` exits 1 when any third-party deferred import is missing from
``build_utils.get_pyinstaller_assets()`` hiddenimports.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from guarded_imports import (
    collect_deferred_imports,
    collect_try_block_imports,
    filter_runtime_modules,
    flatten_imports,
    runtime_scan_targets,
)

_SCRIPT_DIR = Path(__file__).resolve().parent


def _load_known_hiddenimports() -> set[str]:
    sys.path.insert(0, str(_SCRIPT_DIR))
    try:
        from build_utils import get_pyinstaller_assets

        _datas, _bins, hidden = get_pyinstaller_assets(
            _SCRIPT_DIR,
            _SCRIPT_DIR.parent,
            _SCRIPT_DIR.parent / "src" / "coreenrich",
        )
        return set(hidden)
    finally:
        if sys.path and sys.path[0] == str(_SCRIPT_DIR):
            sys.path.pop(0)


def _is_covered(module: str, known: set[str]) -> bool:
    if module in known:
        return True
    parts = module.split(".")
    for i in range(len(parts) - 1, 0, -1):
        if ".".join(parts[:i]) in known:
            return True
    return False


def find_gaps(runtime_imports: set[str], known: set[str]) -> list[str]:
    return sorted(m for m in runtime_imports if not _is_covered(m, known))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit 1 when deferred imports are missing from hiddenimports",
    )
    parser.add_argument(
        "--try-only",
        action="store_true",
        help="Only report imports inside try blocks (legacy view)",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Files or directories to scan",
    )
    args = parser.parse_args(argv)

    if args.paths:
        scan_paths = [p.resolve() for p in args.paths]
    else:
        scan_paths = runtime_scan_targets(
            _SCRIPT_DIR,
            _SCRIPT_DIR.parent / "src" / "coreenrich",
        )

    collector = collect_try_block_imports if args.try_only else collect_deferred_imports
    by_file = collector(scan_paths)
    runtime = filter_runtime_modules(flatten_imports(by_file))

    label = "try-block" if args.try_only else "deferred"
    print(f"Third-party {label} imports (PyInstaller may miss these):")
    for path in sorted(by_file):
        mods = sorted(filter_runtime_modules(by_file[path]))
        if not mods:
            continue
        print(f"  {path}")
        for mod in mods:
            print(f"    {mod}")
    print()

    known = _load_known_hiddenimports()
    gaps = find_gaps(runtime, known)
    if gaps:
        print("Missing from PyInstaller hiddenimports:")
        for mod in gaps:
            print(f"  {mod}")
        if args.check:
            return 1
    else:
        print("All deferred runtime imports are covered by hiddenimports.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
