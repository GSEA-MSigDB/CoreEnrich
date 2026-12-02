"""Shared build helper functions for CoreEnrich.spec.

These functions collect PyInstaller datas, binaries and hiddenimports.
This module is intentionally defensive: if imported outside a PyInstaller-capable
environment, the collection functions fall back to empty lists so the caller
can still run (or print a helpful warning).
"""
from __future__ import annotations

import importlib.metadata
import json
import os
import re
import sys
from pathlib import Path
from typing import List, Tuple

try:
    from PyInstaller.utils.hooks import (
        collect_all,
        collect_data_files,
        collect_dynamic_libs,
        collect_submodules,
        copy_metadata,
    )
except Exception:
    collect_all = None
    collect_data_files = None
    collect_dynamic_libs = None
    collect_submodules = None
    copy_metadata = None

_LAZY_COLLECT_ALL_PACKAGES = (
    "certifi",
    "gguf",
    "huggingface_hub",
    "jinja2",
    "markdown2",
    "tiktoken",
)

# matplotlib.colors imports these while the module is loading. They must be
# collected into the PYZ archive. Do not switch them to module_collection_mode
# "py": that stores the source only as data files, and the macOS .app bundler
# moves data to Contents/Resources while sys._MEIPASS is Contents/Frameworks.
FROZEN_PURE_MODULES = (
    "PIL",
    "PIL.Image",
    "PIL.PngImagePlugin",
)

# Pillow 10 is the current line: Python 3 only. The legacy PIL distribution
# stopped at 1.1.7 and uses the same import name.
_MODERN_PILLOW = (10,)


def _skip_noise_submodules(name: str) -> bool:
    n = name.lower()
    if ".tests." in n or n.endswith(".tests"):
        return False
    if n.startswith("pil.imagetk") or n.startswith("pil.imageqt"):
        return False
    if n.startswith("pyside6.scripts."):
        return False
    if "array_api_compat.torch" in n:
        return False
    if "array_api_compat.dask" in n or ".dask.array" in n:
        return False
    if "array_api_compat.cupy" in n:
        return False
    if "._numba" in n:
        return False
    return True


def _collect_llama_cpp_without_importing() -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], List[str]]:
    if collect_data_files is None or collect_dynamic_libs is None:
        raise RuntimeError(
            "PyInstaller collection hooks are unavailable; refusing to freeze llama.cpp with empty assets."
        )

    datas = collect_data_files("llama_cpp", include_py_files=False)

    raw_binaries = collect_dynamic_libs("llama_cpp")
    binaries = []
    for src, dest in raw_binaries:
        if "llama_cpp" not in dest:
            binaries.append((src, "llama_cpp"))
        else:
            binaries.append((src, dest))

    import importlib.util
    spec = importlib.util.find_spec("llama_cpp")
    if spec and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            p = Path(loc)
            for ext in ("*.dll", "*.pyd", "*.so", "*.dylib"):
                for match in p.rglob(ext):
                    rel_path = match.parent.relative_to(p)
                    if str(rel_path) == ".":
                        binaries.append((str(match), "llama_cpp"))
                    else:
                        binaries.append(
                            (str(match), f"llama_cpp/{rel_path.as_posix()}"))

    hiddenimports = [
        "llama_cpp",
        "llama_cpp.llama",
        "llama_cpp.llama_cpp",
        "llama_cpp.llama_chat_format",
    ]
    hiddenimports = sorted(set(hiddenimports))

    for dist_name in ("llama-cpp-python", "llama_cpp_python"):
        try:
            datas += copy_metadata(dist_name)
            break
        except Exception:
            continue

    unique_bins = []
    seen_bins = set()
    for src, dest in binaries:
        k = (os.path.normcase(src), dest)
        if k not in seen_bins:
            seen_bins.add(k)
            unique_bins.append((src, dest))

    return datas, unique_bins, hiddenimports


def _bundle_vulkan_loader_and_runtime() -> List[Tuple[str, str]]:
    if os.environ.get("LEA_BUNDLE_VULKAN", "").strip().lower() not in ("1", "true", "yes"):
        return []
    if sys.platform not in ("win32", "darwin"):
        return []
    out: List[Tuple[str, str]] = []
    seen = set()

    def _add_dll(path: str, dest: str = ".") -> None:
        if not path or not os.path.isfile(path):
            return
        key = os.path.normcase(os.path.abspath(path))
        if key in seen:
            return
        seen.add(key)
        out.append((path, dest))

    if sys.platform == "win32":
        roots = []
        raw = (os.environ.get("VULKAN_SDK")
               or "").strip().strip('"').strip("'")
        if raw and os.path.isdir(raw):
            roots.append(os.path.normpath(raw))
        base = r"C:\VulkanSDK"
        if os.path.isdir(base):
            try:
                subs = [
                    os.path.join(base, d)
                    for d in os.listdir(base)
                    if os.path.isdir(os.path.join(base, d)) and d[0].isdigit()
                ]
            except OSError:
                subs = []

            def _sdk_ver_key(path: str):
                name = os.path.basename(path)
                parts = name.split(".")
                nums = []
                for p in parts:
                    if p.isdigit():
                        nums.append(int(p))
                    else:
                        break
                return tuple(nums) if nums else (0,)

            subs.sort(key=_sdk_ver_key, reverse=True)
            roots.extend(subs[:3])

        for root in roots:
            for sub in ("Bin", "bin"):
                b = os.path.join(root, sub)
                loader = os.path.join(b, "vulkan-1.dll")
                _add_dll(loader)

        if not out:
            windir = (os.environ.get("WINDIR") or r"C:\Windows").strip()
            _add_dll(os.path.join(windir, "System32", "vulkan-1.dll"))

        if out:
            print(
                f"Vulkan redist: bundling {len(out)} loader DLL(s) from SDK/System paths")
            return out
        raise RuntimeError(
            "LEA_BUNDLE_VULKAN is set but vulkan-1.dll was not found under VULKAN_SDK, "
            r"C:\VulkanSDK, or %WINDIR%\System32."
        )

    roots: List[Path] = []
    raw = (os.environ.get("VULKAN_SDK") or "").strip().strip('"').strip("'")
    if raw:
        p = Path(raw).resolve()
        if p.name == "macOS" and (p / "lib").is_dir():
            roots.append(p.parent)
        elif (p / "macOS" / "lib").is_dir():
            roots.append(p)
    for base in (Path("/usr/local/VulkanSDK"), Path.home() / "VulkanSDK"):
        if not base.is_dir():
            continue
        for child in sorted(base.iterdir(), reverse=True):
            try:
                if child.is_dir() and (child / "macOS" / "lib").is_dir():
                    roots.append(child)
            except OSError:
                continue

    unique_roots: List[Path] = []
    seen_roots = set()
    for r in roots:
        key = str(r).lower()
        if key not in seen_roots:
            seen_roots.add(key)
            unique_roots.append(r)

    for root in unique_roots:
        lib_dir = root / "macOS" / "lib"
        for name in ("libvulkan.1.dylib", "libMoltenVK.dylib"):
            dylib = lib_dir / name
            if dylib.is_file():
                _add_dll(str(dylib), "Frameworks")

    if out:
        print(
            f"Vulkan redist: bundling {len(out)} macOS Vulkan/MoltenVK dylib(s)")
        return out
    raise RuntimeError(
        "LEA_BUNDLE_VULKAN is set but macOS Vulkan/MoltenVK dylibs were not found "
        "under VULKAN_SDK or /usr/local/VulkanSDK."
    )


def _bundle_macos_vulkan_icd_datas() -> List[Tuple[str, str]]:
    if sys.platform != "darwin":
        return []
    if os.environ.get("LEA_BUNDLE_VULKAN", "").strip().lower() not in ("1", "true", "yes"):
        return []
    sdk_roots: List[Path] = []
    raw = (os.environ.get("VULKAN_SDK") or "").strip().strip('"').strip("'")
    if raw:
        p = Path(raw).resolve()
        if p.name == "macOS" and (p / "share" / "vulkan").is_dir():
            sdk_roots.append(p.parent)
        elif (p / "macOS" / "share" / "vulkan").is_dir():
            sdk_roots.append(p)
    for base in (Path("/usr/local/VulkanSDK"), Path.home() / "VulkanSDK"):
        if not base.is_dir():
            continue
        for child in sorted(base.iterdir(), reverse=True):
            try:
                if child.is_dir() and (child / "macOS" / "share" / "vulkan").is_dir():
                    sdk_roots.append(child)
            except OSError:
                continue

    seen = set()
    out: List[Tuple[str, str]] = []
    generated_dir = Path(__file__).parent / ".generated"
    try:
        generated_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        generated_dir = None

    for root in sdk_roots:
        icd = root / "macOS" / "share" / "vulkan" / "icd.d" / "MoltenVK_icd.json"
        if not icd.is_file():
            continue
        key = str(icd).lower()
        if key in seen:
            continue
        seen.add(key)
        payload_path = str(icd)
        if generated_dir is not None:
            generated = generated_dir / "MoltenVK_icd.json"
            try:
                with icd.open("r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict) and isinstance(raw.get("ICD"), dict):
                    raw["ICD"]["library_path"] = "../../../Frameworks/libMoltenVK.dylib"
                with generated.open("w", encoding="utf-8") as f:
                    json.dump(raw, f, indent=2)
                payload_path = str(generated)
            except Exception:
                payload_path = str(icd)
        out.append((payload_path, "Resources/vulkan/icd.d"))
    return out


def _collect_package_runtime(
    pkg: str,
    *,
    collect_submods: bool = True,
    include_py_files: bool = False,
    required_binaries: bool = False,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], List[str]]:
    d = []
    b = []
    h = []
    if collect_data_files is None or collect_dynamic_libs is None:
        raise RuntimeError(
            f"PyInstaller collection hooks are unavailable; cannot collect {pkg}."
        )
    try:
        d += collect_data_files(pkg, include_py_files=include_py_files)
    except Exception as exc:
        raise RuntimeError(f"Failed to collect data files for {pkg}: {exc}") from exc
    try:
        b += collect_dynamic_libs(pkg)
    except Exception as exc:
        if required_binaries:
            raise RuntimeError(f"Failed to collect dynamic libs for {pkg}: {exc}") from exc
    if required_binaries and not b:
        raise RuntimeError(f"No dynamic libraries collected for required package {pkg}.")
    if collect_submods:
        try:
            h += collect_submodules(pkg, filter=_skip_noise_submodules)
        except Exception as exc:
            raise RuntimeError(f"Failed to collect submodules for {pkg}: {exc}") from exc
    try:
        if copy_metadata is None:
            raise RuntimeError("PyInstaller copy_metadata is unavailable.")
        d += copy_metadata(pkg)
    except Exception as exc:
        if pkg == "hf_xet":
            raise RuntimeError(
                f"Failed to copy hf_xet package metadata: {exc}"
            ) from exc
    return d, b, h


def _release_version(version: str) -> tuple[int, ...]:
    numbers: list[int] = []
    for piece in version.split("."):
        digits: list[str] = []
        for character in piece:
            if not character.isdigit():
                break
            digits.append(character)
        if not digits:
            break
        numbers.append(int("".join(digits)))
    return tuple(numbers)


def _require_modern_pillow() -> str:
    """Return the installed pillow version.

    Matplotlib imports this package as ``PIL``. The distribution name is
    ``pillow``. Pillow 10 or newer is required on every platform.
    """
    try:
        dist = importlib.metadata.distribution("pillow")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "The pillow distribution is not installed. "
            "matplotlib imports it as PIL, including in the macOS app."
        ) from exc
    version = str(dist.version)
    if _release_version(version) < _MODERN_PILLOW:
        minimum = ".".join(str(part) for part in _MODERN_PILLOW)
        raise RuntimeError(
            f"pillow {version} is installed. The freeze requires pillow {minimum} or newer."
        )
    return version


def _pillow_package_dir() -> Path | None:
    """Locate the installed Pillow package without importing its C extensions."""
    try:
        import importlib.util

        spec = importlib.util.find_spec("PIL")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations)))


def _collect_pillow() -> Tuple[List, List, List]:
    """Collect Pillow's vendored shared libraries, not a second copy of the package.

    ``hook-PIL`` does not collect data files. ``import PIL`` works when ``PIL``
    and ``PIL.Image`` are in the PYZ, which is where a frozen importer looks
    first. ``collect_all("PIL")`` also copies the ``.py`` files in as data
    (``include_py_files`` defaults to True). On a macOS ``.app`` those files
    are stored under ``Contents/Resources`` and cross-linked from
    ``Contents/Frameworks``. That copy is not the import. Collection mode
    ``"py"`` removes the modules from the PYZ, and then the import does depend
    on those links.

    The macOS wheel failure is the extension. Delocate puts libraries in
    ``PIL/.dylibs`` and links ``_imaging`` with ``@loader_path/.dylibs/<lib>``.
    PyInstaller 6 rewrites that to ``@rpath/<basename>`` and symlinks the
    basename at the top of ``Contents/Frameworks`` to the library kept in
    ``PIL/.dylibs``. ``collect_dynamic_libs("PIL")`` with no ``destdir`` keeps
    that layout, matching the numpy hook shipped with PyInstaller 6.
    ``destdir="."`` is the PyInstaller 5 layout; the dependency scan replaces
    that flattened file with the symlink.

    ``collect_dynamic_libs`` matches ``*.dylib`` and ``lib*.so``, not
    ``_imaging.cpython-*-darwin.so``. The extension is collected because it
    is imported. Pillow 12 swallows a failed ``_imaging`` import inside
    ``Image.py``, so the freeze smoke imports ``PIL._imaging`` itself.
    """
    if collect_dynamic_libs is None or collect_submodules is None:
        raise RuntimeError(
            "PyInstaller collection hooks are unavailable; refusing to freeze without Pillow."
        )
    _require_modern_pillow()
    if _pillow_package_dir() is None:
        raise RuntimeError(
            "pillow is installed, but its PIL package is not importable."
        )
    binaries = list(collect_dynamic_libs("PIL"))
    if sys.platform == "darwin":
        dylibs = [
            (src, dest)
            for src, dest in binaries
            if Path(src).suffix == ".dylib"
        ]
        if not dylibs:
            raise RuntimeError(
                "Pillow's macOS wheel has no PIL/.dylibs libraries. "
                "_imaging cannot load after PyInstaller rewrites its install names to @rpath."
            )
        outside_package = [
            dest for _src, dest in dylibs if "PIL" not in Path(dest).parts
        ]
        if outside_package:
            raise RuntimeError(
                "Pillow dylibs were collected outside the PIL directory "
                f"({outside_package}). PyInstaller 6 expects them to stay in PIL/.dylibs."
            )
    hiddenimports = list(collect_submodules("PIL", filter=_skip_noise_submodules))
    missing = [name for name in FROZEN_PURE_MODULES if name not in hiddenimports]
    if missing:
        raise RuntimeError(
            "pillow is missing modules matplotlib imports at startup: "
            + ", ".join(missing)
        )
    return [], binaries, hiddenimports


def _deferred_third_party_hiddenimports(spec_dir: Path, internals_dir: Path) -> List[str]:
    """AST scan for imports."""
    try:
        from guarded_imports import runtime_scan_targets, third_party_deferred_imports
    except Exception as exc:
        print(f"WARNING: guarded_imports unavailable: {exc}")
        return []

    return sorted(third_party_deferred_imports(runtime_scan_targets(spec_dir, internals_dir)))


def _collect_lazy_packages() -> Tuple[List, List, List]:
    """collect_all() for packages with deferred imports and/or data files."""
    datas: List = []
    binaries: List = []
    hiddenimports: List[str] = []
    if collect_all is None:
        raise RuntimeError(
            "PyInstaller collect_all is unavailable; refusing to freeze with empty package assets."
        )

    failures: List[str] = []
    for pkg in _LAZY_COLLECT_ALL_PACKAGES:
        try:
            d, b, h = collect_all(pkg, filter_submodules=_skip_noise_submodules)
            datas += d
            binaries += b
            hiddenimports += h
        except Exception as exc:
            failures.append(f"{pkg}: {exc}")
    if failures:
        raise RuntimeError(
            "PyInstaller collect_all failed:\n  " + "\n  ".join(failures)
        )
    return datas, binaries, hiddenimports


def _bundle_tokenizer_vocab(project_root: Path) -> List[Tuple[str, str]]:
    """Ship the bundled tiktoken vocabulary next to the coreenrich package."""
    folder = project_root / "src" / "coreenrich" / "data" / "tiktoken"
    if not folder.is_dir():
        return []
    return [
        (str(path), "coreenrich/data/tiktoken")
        for path in sorted(folder.iterdir())
        if path.is_file()
    ]


def get_pyinstaller_assets(spec_dir: Path, project_root: Path, internals_dir: Path) -> Tuple[List, List, List]:
    datas: List = _bundle_tokenizer_vocab(project_root)
    assets_dir = project_root / "assets"
    for icon_name in ("coreenrich.png", "coreenrich.ico", "coreenrich.icns"):
        icon_path = assets_dir / icon_name
        if icon_path.is_file():
            datas.append((str(icon_path), "assets"))
    binaries: List = []

    _vulkan_rt = _bundle_vulkan_loader_and_runtime()
    if _vulkan_rt:
        binaries += _vulkan_rt
    datas += _bundle_macos_vulkan_icd_datas()

    # coreenrich submodules: hook-coreenrich.py
    hiddenimports = [
        "coreenrich",
        "matplotlib.backends.backend_agg",
        "PySide6.QtCore",
        "PySide6.QtGui",
        "PySide6.QtWidgets",
        "hf_xet",
        "httpx",
        "openai",
        "matplotlib",
        "matplotlib.pyplot",
        "matplotlib.colors",
        # matplotlib.colors imports these from pillow at module load.
        "PIL",
        "PIL.Image",
        "PIL.PngImagePlugin",
        "numpy",
        "pandas",
        "sklearn.cluster",
        "sklearn.feature_extraction.text",
        "sklearn.metrics",
        "sklearn.metrics.pairwise",
        "igraph",
        "leidenalg",
        "ctypes",
        "_ctypes",
    ]

    _ld, _lb, _lh = _collect_lazy_packages()
    datas += _ld
    binaries += _lb
    hiddenimports += _lh

    _pd, _pb, _ph = _collect_pillow()
    datas += _pd
    binaries += _pb
    hiddenimports += _ph

    for pkg, submods in (
        ("PySide6", False),
        ("hf_xet", False),
        ("openai", False),
    ):
        d, b, h = _collect_package_runtime(
            pkg,
            collect_submods=submods,
            include_py_files=False,
            required_binaries=(pkg == "PySide6"),
        )
        datas += d
        binaries += b
        hiddenimports += h

    _ld, _lb, _lh = _collect_llama_cpp_without_importing()
    datas += _ld
    binaries += _lb
    hiddenimports += _lh

    # Lazy GPU heap probes in llama_fit are not visible to PyInstaller's static analysis.
    if sys.platform == "darwin":
        hiddenimports.append("Metal")
    else:
        hiddenimports.append("vulkan")

    hiddenimports += _deferred_third_party_hiddenimports(spec_dir, internals_dir)

    hiddenimports = sorted(set(hiddenimports))

    try:
        exclude_basenames = {
            "qsqlibase.dll",
            "qsqlmimer.dll",
            "qsqloci.dll",
            "qsqlpsql.dll",
            "qtquickshapesdesignhelpersplugin.dll",
        }
        filtered_bins = []
        removed = []
        for src, dest in binaries:
            base = os.path.basename(src).lower()
            if base in exclude_basenames:
                removed.append((src, dest))
                continue
            filtered_bins.append((src, dest))
        if removed:
            print(
                f"PyInstaller: excluding {len(removed)} optional PySide6 plugin binaries")
            binaries = filtered_bins
    except Exception:
        pass

    binaries = _drop_conda_sourced_binaries(binaries)
    binaries = _drop_foreign_qt_binaries(binaries)

    return datas, binaries, hiddenimports


_QT_SHARED_LIB = re.compile(
    r"^(?:lib)?qt[56].+\.(?:dll|dylib|so(?:\.\d+)*)$",
    re.IGNORECASE,
)


def _portable_basename(src: str) -> str:
    """Return the final path component for Windows or POSIX paths."""
    return src.replace("\\", "/").rsplit("/", 1)[-1]


def _portable_path_parts(src: str) -> list[str]:
    """Split a binary path on both separators so Linux CI can inspect Windows paths."""
    text = src.replace("\\", "/")
    if len(text) >= 2 and text[1] == ":":
        text = text[2:]
    return [part.lower() for part in text.split("/") if part]


def _qt_lib_from_pyside_tree(src: str) -> bool:
    return bool(set(_portable_path_parts(src)) & {"pyside6", "shiboken6"})


def _drop_foreign_qt_binaries(
    binaries: List[Tuple[str, str]],
) -> List[Tuple[str, str]]:
    """Drop Qt shared libraries that did not come from PySide6/shiboken6.

    PyInstaller's Windows dependency scanner searches PATH. A conda/Anaconda
    ``Library\\bin`` entry then contributes a second, older ``Qt6Core.dll`` at
    the bundle root. That copy loads first and PySide6.QtWidgets fails with
    ``specified procedure could not be found``.
    """
    kept: List[Tuple[str, str]] = []
    dropped = 0
    for src, dest in binaries:
        name = _portable_basename(src)
        if _QT_SHARED_LIB.match(name) and not _qt_lib_from_pyside_tree(src):
            dropped += 1
            continue
        kept.append((src, dest))
    if dropped:
        print(
            f"PyInstaller: dropping {dropped} Qt libraries from PATH/conda; "
            "keeping PySide6/shiboken6 copies only"
        )
    return kept


_CONDA_DIR_NAMES = {
    "anaconda",
    "anaconda3",
    "miniconda",
    "miniconda3",
    "miniforge",
    "miniforge3",
    "mambaforge",
    "micromamba",
    "conda",
}
_CONDA_LIB_DIRS = {"bin", "lib", "mingw-w64"}


def _source_is_conda_tree(src: str) -> bool:
    parts = _portable_path_parts(src)
    if _CONDA_DIR_NAMES & set(parts):
        return True
    for index, part in enumerate(parts[:-1]):
        if part == "library" and parts[index + 1] in _CONDA_LIB_DIRS:
            return True
    return False


def _drop_conda_sourced_binaries(
    binaries: List[Tuple[str, str]],
) -> List[Tuple[str, str]]:
    """Drop DLLs discovered via a conda/Anaconda prefix on PATH.

    Those copies (MSVC runtime, ICU, zlib, Qt) shadow the PySide6/venv
    libraries and freeze a bundle that fails to import QtWidgets.
    """
    kept: List[Tuple[str, str]] = []
    dropped = 0
    for src, dest in binaries:
        if _source_is_conda_tree(src):
            dropped += 1
            continue
        kept.append((src, dest))
    if dropped:
        print(
            f"PyInstaller: dropping {dropped} binaries collected from a conda prefix"
        )
    return kept
