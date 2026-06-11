"""Remove build artifacts left by release builds.

Called from build_release_windows.ps1 and build_release_macos.sh after PyInstaller
(or on script exit via trap/finally). Does not remove ``dist/`` unless
``--remove-dist`` is passed.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def _rm_path(path: Path, *, dry_run: bool) -> bool:
    if not path.exists():
        return False
    if dry_run:
        print(f"would remove: {path}")
        return True
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)
    print(f"removed: {path}")
    return True


def _rm_glob(parent: Path, pattern: str, *, dry_run: bool) -> int:
    if not parent.is_dir():
        return 0
    count = 0
    for match in sorted(parent.glob(pattern)):
        if _rm_path(match, dry_run=dry_run):
            count += 1
    return count


def clean_build_artifacts(
    project_root: Path,
    *,
    remove_dist: bool = False,
    dry_run: bool = False,
) -> int:
    project_root = project_root.resolve()
    build_scripts = project_root / "build_scripts"
    removed = 0

    for rel in (
        "build",
        ".venv-release",
        ".build-tools",
        "build_scripts/.generated",
    ):
        if _rm_path(project_root / rel, dry_run=dry_run):
            removed += 1

    if remove_dist:
        if _rm_path(project_root / "dist", dry_run=dry_run):
            removed += 1

    for base in (project_root / "src", project_root):
        removed += _rm_glob(base, "*.egg-info", dry_run=dry_run)

    if build_scripts.is_dir():
        seen_caches: set[Path] = set()
        for cache in sorted(build_scripts.rglob("__pycache__")):
            if not cache.is_dir():
                continue
            key = cache.resolve()
            if key in seen_caches:
                continue
            seen_caches.add(key)
            if _rm_path(cache, dry_run=dry_run):
                removed += 1

    return removed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="Directory containing pyproject.toml (default: parent of build_scripts)",
    )
    parser.add_argument(
        "--remove-dist",
        action="store_true",
        help="Also remove dist/ (default: keep release output)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print paths that would be removed without deleting",
    )
    args = parser.parse_args(argv)

    root = args.project_root
    if root is None:
        root = Path(__file__).resolve().parent.parent

    if not (root / "pyproject.toml").is_file():
        print(f"ERROR: pyproject.toml not found under {root}", file=sys.stderr)
        return 1

    count = clean_build_artifacts(
        root,
        remove_dist=args.remove_dist,
        dry_run=args.dry_run,
    )
    if count == 0 and not args.dry_run:
        print("nothing to clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
