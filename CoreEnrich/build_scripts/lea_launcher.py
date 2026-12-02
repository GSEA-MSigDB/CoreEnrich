"""
Single frozen entrypoint for PyInstaller: GUI, runtime worker, self-assess, or llama smoke test.

Development: run ``python -m coreenrich.lea_gui``; this module is only required for the bundled exe.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# Hugging Face reads these at import. Copy-based cache on Windows is expected
# without Developer Mode or an elevated process.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

_DLL_DIRECTORY_HANDLES: list[object] = []
_DLL_DIRECTORY_KEYS: set[str] = set()


def _retain_dll_directory(directory: str) -> None:
    """Keep Windows DLL-directory handles alive until process shutdown."""
    add_dll_directory = getattr(os, "add_dll_directory", None)
    key = os.path.normcase(os.path.abspath(directory))
    if add_dll_directory is None or key in _DLL_DIRECTORY_KEYS:
        return
    try:
        handle = add_dll_directory(directory)
    except (OSError, ValueError):
        return
    _DLL_DIRECTORY_KEYS.add(key)
    _DLL_DIRECTORY_HANDLES.append(handle)


def _extend_path_for_llama_cpp():
    try:
        import importlib.util

        spec = importlib.util.find_spec("llama_cpp")
        if spec and spec.submodule_search_locations:
            base_dir = spec.submodule_search_locations[0]
            llama_lib_dir = os.path.join(base_dir, "lib")
            for pd in (llama_lib_dir, base_dir):
                if os.path.isdir(pd):
                    os.environ["PATH"] = pd + os.pathsep + \
                        os.environ.get("PATH", "")
    except Exception:
        pass


def _prefer_bundled_native_libs() -> None:
    """Search bundled PySide6/shiboken6 before PATH copies (conda, Vulkan SDK)."""
    if not getattr(sys, "frozen", False):
        return
    meipass = getattr(sys, "_MEIPASS", None)
    if not meipass:
        return
    dirs = [
        os.path.join(meipass, "PySide6"),
        os.path.join(meipass, "shiboken6"),
        meipass,
    ]
    for directory in dirs:
        if not os.path.isdir(directory):
            continue
        _retain_dll_directory(directory)
    for directory in reversed(dirs):
        if not os.path.isdir(directory):
            continue
        os.environ["PATH"] = directory + os.pathsep + os.environ.get("PATH", "")


_prefer_bundled_native_libs()
_extend_path_for_llama_cpp()


def _llama_gpu_backend_built() -> bool:
    """True when ggml-vulkan/ggml-metal was compiled in; ignores live GPU presence."""
    stem = {"win32": "ggml-vulkan", "darwin": "ggml-metal"}.get(sys.platform, "")
    if not stem:
        return False
    try:
        import llama_cpp

        lib = Path(llama_cpp.__file__).resolve().parent / "lib"
    except Exception:
        return False
    return lib.is_dir() and any(
        stem in path.name.lower() for path in lib.iterdir() if path.is_file()
    )


def _llama_smoke_main() -> None:
    try:
        from coreenrich.lea_io import ensure_stdio_streams

        ensure_stdio_streams()
    except Exception:
        pass
    try:
        import coreenrich.llama_env as llama_env

        llama_env.prepare_llama_cpp_environment()
    except Exception as e:
        print(f"LLAMA_CPP_IMPORT_OK=0 ERR=runtime_env:{e!r}", flush=True)
        raise SystemExit(1) from e
    try:
        from llama_cpp import llama_print_system_info, llama_supports_gpu_offload

        print("LLAMA_CPP_MODULE_OK=1", flush=True)
    except Exception as e:
        print(f"LLAMA_CPP_IMPORT_OK=0 ERR={e!r}", flush=True)
        raise SystemExit(1) from e
    try:
        raw_system_info = llama_print_system_info()
        system_info = (
            raw_system_info.decode("utf-8", errors="replace")
            if isinstance(raw_system_info, bytes)
            else str(raw_system_info)
        )
        compact_info = system_info.upper().replace(" ", "")
        avx512_enabled = any(
            f"{feature}=1" in compact_info
            for feature in (
                "AVX512",
                "AVX512_VBMI",
                "AVX512_VNNI",
                "AVX512_BF16",
            )
        )
        print(f"LLAMA_SYSTEM_INFO={system_info}", flush=True)
        if avx512_enabled:
            print("PORTABLE_CPU=0 ERR=AVX512_ENABLED", flush=True)
            raise SystemExit(1)
    except SystemExit:
        raise
    except Exception as e:
        print(f"PORTABLE_CPU=0 ERR={e!r}", flush=True)
        raise SystemExit(1) from e
    try:
        gpu = bool(llama_supports_gpu_offload())
    except Exception as e:
        print(f"LLAMA_GPU_PROBE_ERR={e!r}", flush=True)
        raise SystemExit(1) from e
    print(
        f"LLAMA_CPP_IMPORT_OK=1 GPU_BACKEND={int(_llama_gpu_backend_built())} "
        f"GPU_OFFLOAD={int(gpu)} PORTABLE_CPU=1",
        flush=True,
    )
    raise SystemExit(0)


def _hf_xet_version() -> str:
    """Import the packaged Xet client and its distribution metadata."""
    from coreenrich.lea_io import diag

    try:
        import hf_xet
        import importlib.metadata

        version = importlib.metadata.version("hf_xet")
        if hf_xet is None or not version:
            raise RuntimeError("hf_xet did not expose a package version")
    except Exception as exc:
        diag(f"HF_XET_IMPORT_OK=0 ERR={exc!r}")
        raise SystemExit(1) from exc
    return version


def _io_smoke_main() -> None:
    """Verify frozen worker stdout, stderr, and run.log plumbing."""
    from coreenrich.lea_io import (
        begin_run_log,
        clear_run_log,
        diag,
        ensure_stdio_streams,
        transcript,
    )

    hf_xet_version = _hf_xet_version()

    ensure_stdio_streams()
    os.environ.setdefault("MPLBACKEND", "Agg")
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt  # noqa: F401
        # Pillow 12 swallows a failed `from . import _imaging` unless the
        # message starts with "The _imaging extension", so `from PIL import
        # Image` can succeed while the extension never loaded.
        import PIL._imaging as imaging
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo  # noqa: F401

        if getattr(Image, "core", None) is not imaging:
            raise RuntimeError(
                "Pillow Image.core is not the _imaging extension "
                f"({getattr(Image, 'core', None)!r})."
            )
    except Exception as exc:
        diag(f"RUNTIME_MPL_PIL_OK=0 ERR={exc!r}")
        raise SystemExit(1) from exc
    try:
        with tempfile.TemporaryDirectory(prefix="coreenrich-io-smoke-") as temp_dir:
            log_path = begin_run_log(Path(temp_dir))
            transcript("RUNTIME_IO_STDOUT_OK=1")
            diag("RUNTIME_IO_STDERR_OK=1")
            transcript("RUNTIME_MPL_PIL_OK=1")
            transcript(f"HF_XET_IMPORT_OK=1 VERSION={hf_xet_version}")
            log_text = log_path.read_text(encoding="utf-8")
            required = (
                "CoreEnrich run log",
                "RUNTIME_IO_STDOUT_OK=1",
                "RUNTIME_IO_STDERR_OK=1",
                "RUNTIME_MPL_PIL_OK=1",
                "HF_XET_IMPORT_OK=1",
            )
            missing = [marker for marker in required if marker not in log_text]
            if missing:
                diag(f"RUNTIME_IO_RUN_LOG_OK=0 missing={missing}")
                raise SystemExit(1)
            transcript("RUNTIME_IO_RUN_LOG_OK=1")
    finally:
        clear_run_log()
    raise SystemExit(0)


def _gui_smoke_main() -> None:
    """Construct and close the packaged main window using an offscreen backend."""
    marker = os.environ.get("COREENRICH_GUI_SMOKE_MARKER", "").strip()
    if not marker:
        raise SystemExit(2)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from coreenrich.lea_gui import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    app.processEvents()
    window.close()
    Path(marker).write_text("GUI_STARTUP_OK=1\n", encoding="utf-8")
    raise SystemExit(0)


def main() -> None:
    argv = sys.argv[1:]
    if argv and argv[0] == "--lea-runtime":
        sys.argv = [sys.argv[0]] + argv[1:]
        from coreenrich.lea_io import ensure_stdio_streams
        from coreenrich import runtime

        ensure_stdio_streams()
        runtime.run_with_cleanup()
        return
    if argv and argv[0] == "--lea-self-assess":
        sys.argv = [sys.argv[0]] + argv[1:]
        from coreenrich.lea_io import ensure_stdio_streams
        from coreenrich import self_assess

        ensure_stdio_streams()
        self_assess.run_with_cleanup()
        return
    if argv and argv[0] == "--lea-smoke-llama":
        _llama_smoke_main()
        return
    if argv and argv[0] == "--lea-smoke-io":
        _io_smoke_main()
        return
    if argv and argv[0] == "--lea-smoke-gui":
        _gui_smoke_main()
        return
    if argv and argv[0] == "--lea-download-model":
        from coreenrich.lea_io import ensure_stdio_streams

        ensure_stdio_streams()
        if argv[1:] == ["--smoke-stdio"]:
            from coreenrich.model_download_worker import protocol_smoke_main

            raise SystemExit(protocol_smoke_main())
        from coreenrich.model_download_worker import main as download_main

        raise SystemExit(download_main())

    from coreenrich.lea_gui import main as gui_main

    gui_main()


if __name__ == "__main__":
    main()
