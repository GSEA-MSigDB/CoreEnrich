"""Lightweight Vulkan-first llama.cpp shared-library setup.

This module configures runtime loader paths for Vulkan (preferred).
CUDA-specific helpers were removed during the Vulkan-first refactor.

Imported early to configure runtime linker paths and `LLAMA_CPP_LIB`
before loading heavier scientific packages.
"""

from __future__ import annotations

import glob
import importlib.util
import os
import sys

from coreenrich.lea_io import diag

_DLL_DIRECTORY_HANDLES: list[object] = []
_DLL_DIRECTORY_KEYS: set[str] = set()


def _strip_quote(s: str) -> str:
    s = (s or "").strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        return s[1:-1]
    return s


def _retain_windows_dll_directory(path: str) -> None:
    add = getattr(os, "add_dll_directory", None)
    key = os.path.normcase(os.path.abspath(path))
    if not callable(add) or key in _DLL_DIRECTORY_KEYS:
        return
    try:
        handle = add(path)
    except (OSError, FileNotFoundError, ValueError):
        return
    _DLL_DIRECTORY_KEYS.add(key)
    _DLL_DIRECTORY_HANDLES.append(handle)


def _add_windows_dll_search_paths() -> None:
    """Register DLL directories (3.8+). Required for frozen apps so CUDA/Vulkan deps resolve when loading GGML backends."""
    if sys.platform != "win32":
        return
    if not callable(getattr(os, "add_dll_directory", None)):
        return
    seen_dirs: set[str] = set()
    vk_root = _resolve_vulkan_sdk_root_windows()
    if vk_root:
        for sub in ("Bin", "bin"):
            vb = os.path.join(vk_root, sub)
            if os.path.isdir(vb):
                key = vb.casefold()
                if key not in seen_dirs:
                    seen_dirs.add(key)
                    _retain_windows_dll_directory(vb)
                break
    lib = _llama_cpp_lib_dir_on_syspath()
    if lib:
        lib = os.path.normpath(lib)
        key = lib.casefold()
        if key not in seen_dirs and os.path.isdir(lib):
            _retain_windows_dll_directory(lib)


def _prepend_llama_cpp_lib_dir_windows() -> None:
    """Prepend ``llama_cpp\\lib`` (directory of ``llama.dll``) for dependent GGML DLLs."""
    if sys.platform != "win32":
        return
    lib = _llama_cpp_lib_dir_on_syspath()
    if not lib:
        return
    lib = os.path.normpath(lib)
    cur = os.environ.get("PATH", "")
    if lib.lower() not in cur.lower():
        os.environ["PATH"] = lib + os.pathsep + cur


def _resolve_vulkan_sdk_root_windows() -> str | None:
    """SDK root from ``VULKAN_SDK`` or newest folder under ``C:\\VulkanSDK``."""
    vk = _strip_quote(os.environ.get("VULKAN_SDK", ""))
    if vk and os.path.isdir(vk):
        return os.path.normpath(vk)
    base = r"C:\VulkanSDK"
    if not os.path.isdir(base):
        return None
    try:
        subs = [
            os.path.join(base, d)
            for d in os.listdir(base)
            if os.path.isdir(os.path.join(base, d)) and d[:1].isdigit()
        ]
    except OSError:
        return None
    if not subs:
        return None

    def _key(path: str):
        name = os.path.basename(path)
        nums: list[int] = []
        for part in name.split("."):
            if part.isdigit():
                nums.append(int(part))
            else:
                break
        return tuple(nums) if nums else (0,)

    subs.sort(key=_key, reverse=True)
    return subs[0]


def _prepend_vulkan_sdk_bin_windows() -> None:
    """Prepend Vulkan SDK ``Bin`` so ``ggml-vulkan`` finds ``vulkan-1.dll`` during dev/frozen load."""
    if sys.platform != "win32":
        return
    root = _resolve_vulkan_sdk_root_windows()
    if not root:
        return
    for sub in ("Bin", "bin"):
        b = os.path.join(root, sub)
        if os.path.isdir(b) and any(
            os.path.isfile(os.path.join(b, name))
            for name in ("vulkan-1.dll", "vulkaninfo.exe")
        ):
            cur = os.environ.get("PATH", "")
            if b.lower() not in cur.lower():
                os.environ["PATH"] = b + os.pathsep + cur
            return


def _iter_llama_cpp_libdirs():
    """Yield candidate `llama_cpp` lib directories in import resolution order."""
    seen: set[str] = set()
    try:
        spec = importlib.util.find_spec("llama_cpp")
        if spec is not None:
            roots = []
            if spec.submodule_search_locations:
                roots.extend(spec.submodule_search_locations)
            elif spec.origin:
                roots.append(os.path.dirname(os.path.abspath(spec.origin)))
            for pr in roots:
                if not pr:
                    continue
                for libdir in (os.path.join(os.path.abspath(pr), "lib"), os.path.abspath(pr)):
                    if libdir not in seen and os.path.isdir(libdir):
                        seen.add(libdir)
                        yield libdir
    except (ValueError, ModuleNotFoundError, ImportError, TypeError):
        pass
    for root in sys.path:
        if not root or not os.path.isdir(root):
            continue
        for libdir in (os.path.join(root, "llama_cpp", "lib"), os.path.join(root, "llama_cpp")):
            if libdir in seen or not os.path.isdir(libdir):
                continue
            seen.add(libdir)
            yield libdir


def _ensure_llama_cpp_lib_env() -> None:
    """Set `LLAMA_CPP_LIB` to the shared library path importlib would load."""
    for libdir in _iter_llama_cpp_libdirs():
        matches = glob.glob(os.path.join(libdir, "libllama*.so"))
        if not matches and sys.platform == "darwin":
            matches = glob.glob(os.path.join(libdir, "libllama*.dylib"))
        if not matches and sys.platform == "win32":
            matches = glob.glob(os.path.join(libdir, "libllama*.dll"))
            if not matches:
                matches = glob.glob(os.path.join(libdir, "llama.dll"))
        if matches:
            chosen = matches[0]
            os.environ["LLAMA_CPP_LIB"] = chosen
            return
    diag("libllama not found for llama_cpp package; LLAMA_CPP_LIB not set")


def _llama_cpp_lib_dir_on_syspath() -> str | None:
    for libdir in _iter_llama_cpp_libdirs():
        return libdir
    return None


def prepare_llama_cpp_environment() -> None:
    """Ensure Vulkan runtime libs and `LLAMA_CPP_LIB` are configured before importing `llama_cpp`."""
    if sys.platform == "win32":
        _prepend_vulkan_sdk_bin_windows()
        _add_windows_dll_search_paths()
    _ensure_llama_cpp_lib_env()
    if sys.platform == "win32":
        _prepend_llama_cpp_lib_dir_windows()


# LD path before LLAMA_CPP_LIB so shared libs resolve consistently.
if sys.platform == "win32":
    _prepend_vulkan_sdk_bin_windows()
    _add_windows_dll_search_paths()
_ensure_llama_cpp_lib_env()
if sys.platform == "win32":
    _prepend_llama_cpp_lib_dir_windows()
