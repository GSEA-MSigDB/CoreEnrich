"""
Single frozen entrypoint for PyInstaller: GUI, runtime worker, or llama smoke test.

Development: run ``python -m coreenrich.lea_gui``; this module is only required for the bundled exe.
"""

from __future__ import annotations

import os
import sys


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


_extend_path_for_llama_cpp()


def _llama_smoke_main() -> None:
    try:
        import coreenrich.llama_env as llama_env

        llama_env.prepare_llama_cpp_environment()
    except Exception as e:
        print(f"LLAMA_CPP_IMPORT_OK=0 ERR=runtime_env:{e!r}", flush=True)
        raise SystemExit(1) from e
    try:
        from llama_cpp import llama_supports_gpu_offload

        print("LLAMA_CPP_MODULE_OK=1", flush=True)
    except Exception as e:
        print(f"LLAMA_CPP_IMPORT_OK=0 ERR={e!r}", flush=True)
        raise SystemExit(1) from e
    try:
        gpu = bool(llama_supports_gpu_offload())
    except Exception as e:
        print(f"LLAMA_GPU_PROBE_ERR={e!r}", flush=True)
        raise SystemExit(1) from e
    print(f"LLAMA_CPP_IMPORT_OK=1 GPU_OFFLOAD={int(gpu)}", flush=True)
    raise SystemExit(0)


def main() -> None:
    argv = sys.argv[1:]
    if argv and argv[0] == "--lea-runtime":
        sys.argv = [sys.argv[0]] + argv[1:]
        from coreenrich import runtime

        runtime.run_with_cleanup()
        return
    if argv and argv[0] == "--lea-smoke-llama":
        _llama_smoke_main()
        return

    from coreenrich.lea_gui import main as gui_main

    gui_main()


if __name__ == "__main__":
    main()
