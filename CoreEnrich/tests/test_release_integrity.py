"""Release manifest and frozen-worker smoke regressions."""

from __future__ import annotations

import gc
import io
import os
import subprocess
import sys
import tomllib
import weakref
from pathlib import Path

import pytest

from coreenrich import lea_paths


BUILD_SCRIPTS = Path(__file__).resolve().parents[1] / "build_scripts"
REPOSITORY_ROOT = BUILD_SCRIPTS.parents[1]
sys.path.insert(0, str(BUILD_SCRIPTS))
import build_utils  # noqa: E402
import lea_launcher  # noqa: E402
import release_integrity  # noqa: E402
import universal2_wheels  # noqa: E402

DOWNLOAD_WORKER_STDOUT = (
    '{"event":"smoke","protocol":1,"marker":"DOWNLOAD_WORKER_STDOUT_OK=1"}\n'
)
DOWNLOAD_WORKER_STDERR = "DOWNLOAD_WORKER_STDERR_OK=1\n"


def test_release_manifest_roundtrip_and_tamper_detection(tmp_path: Path):
    release_root = tmp_path / "dist"
    bundle = release_root / "CoreEnrich"
    bundle.mkdir(parents=True)
    (bundle / "CoreEnrich.exe").write_bytes(b"gui")
    (bundle / "payload.bin").write_bytes(b"data")
    (release_root / "pip-freeze.txt").write_text("pkg==1\n", encoding="utf-8")

    manifest = release_integrity.write_release_manifest(release_root)
    release_integrity.verify_release_manifest(release_root, manifest)

    (bundle / "payload.bin").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="changed"):
        release_integrity.verify_release_manifest(release_root, manifest)


def test_release_manifest_rejects_unexpected_files(tmp_path: Path):
    release_root = tmp_path / "dist"
    release_root.mkdir()
    (release_root / "artifact.bin").write_bytes(b"one")
    manifest = release_integrity.write_release_manifest(release_root)
    (release_root / "extra.bin").write_bytes(b"two")

    with pytest.raises(ValueError, match="unexpected"):
        release_integrity.verify_release_manifest(release_root, manifest)


def test_release_lock_metadata_detects_stale_exports(tmp_path: Path):
    (tmp_path / "build_scripts").mkdir()
    for relative in release_integrity._LOCK_INPUTS:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{relative}\n", encoding="utf-8")
    metadata = tmp_path / "build_scripts" / "release-lock-metadata.json"
    release_integrity.write_release_lock_metadata(tmp_path, metadata)
    release_integrity.verify_release_lock_metadata(tmp_path, metadata)

    (tmp_path / "uv.lock").write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="stale"):
        release_integrity.verify_release_lock_metadata(tmp_path, metadata)


def test_cyclonedx_sbom_is_bound_to_runtime_lock(tmp_path: Path, monkeypatch):
    class FakeDist:
        def __init__(self, name: str, version: str):
            self.metadata = {"Name": name, "License-Expression": "MIT"}
            self.version = version

    monkeypatch.setattr(
        release_integrity.importlib.metadata,
        "distributions",
        lambda: [
            FakeDist("CoreEnrich", "0.9"),
            FakeDist("llama-cpp-python", "0.3.38"),
            FakeDist("PySide6", "6.11.1"),
        ],
    )
    monkeypatch.setattr(
        release_integrity.platform,
        "python_version",
        release_integrity.pinned_python_version,
    )
    requirements = tmp_path / "runtime.lock"
    requirements.write_text("PySide6==6.11.1 \\\n  --hash=sha256:" + "a" * 64, encoding="utf-8")
    uv_lock = tmp_path / "uv.lock"
    uv_lock.write_text("locked\n", encoding="utf-8")
    sbom = tmp_path / "sbom.cdx.json"
    release_integrity.write_cyclonedx_sbom(
        sbom,
        requirements_path=requirements,
        lock_path=uv_lock,
        architectures=["x86_64", "arm64"],
    )
    release_integrity.verify_cyclonedx_sbom(
        sbom,
        lock_path=uv_lock,
        requirements_path=requirements,
        architectures=["arm64", "x86_64"],
    )

    uv_lock.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        release_integrity.verify_cyclonedx_sbom(
            sbom,
            lock_path=uv_lock,
            requirements_path=requirements,
            architectures=["arm64", "x86_64"],
        )


def test_release_lock_metadata_is_portable_across_line_endings(tmp_path: Path):
    for relative in release_integrity._LOCK_INPUTS:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"first\r\nsecond\r\n")
    metadata = tmp_path / "build_scripts" / "release-lock-metadata.json"
    release_integrity.write_release_lock_metadata(tmp_path, metadata)

    for relative in release_integrity._LOCK_INPUTS:
        (tmp_path / relative).write_bytes(b"first\nsecond\n")

    release_integrity.verify_release_lock_metadata(tmp_path, metadata)


def test_frozen_smoke_requires_llama_stdout_stderr_and_run_log(monkeypatch):
    calls: list[str] = []

    def fake_run(_exe, argument):
        calls.append(argument)
        if argument == "--lea-smoke-llama":
            return subprocess.CompletedProcess(
                [],
                0,
                stdout=(
                    "LLAMA_CPP_IMPORT_OK=1 GPU_BACKEND=1 "
                    "GPU_OFFLOAD=0 PORTABLE_CPU=1\n"
                ),
                stderr="",
            )
        if argument == "--lea-smoke-download-worker":
            return subprocess.CompletedProcess(
                [], 0, stdout=DOWNLOAD_WORKER_STDOUT, stderr=DOWNLOAD_WORKER_STDERR
            )
        return subprocess.CompletedProcess(
            [],
            0,
            stdout=(
                "RUNTIME_IO_STDOUT_OK=1\nRUNTIME_IO_RUN_LOG_OK=1\n"
                "RUNTIME_MPL_PIL_OK=1\nHF_XET_IMPORT_OK=1\n"
            ),
            stderr="RUNTIME_IO_STDERR_OK=1\n",
        )

    monkeypatch.setattr(release_integrity, "_run_frozen_smoke", fake_run)
    output = release_integrity.smoke_frozen_worker(Path("CoreEnrich"))
    assert calls == [
        "--lea-smoke-llama",
        "--lea-smoke-io",
        "--lea-smoke-download-worker",
    ]
    assert "RUNTIME_IO_RUN_LOG_OK=1" in output
    assert "RUNTIME_MPL_PIL_OK=1" in output


def test_download_worker_protocol_smoke_restores_windowed_stdio(monkeypatch):
    from coreenrich import lea_io, model_download_worker

    stdout = io.StringIO()
    stderr = io.StringIO()

    def restore_stdio():
        sys.stdout = stdout
        sys.stderr = stderr

    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(lea_io, "ensure_stdio_streams", restore_stdio)

    assert model_download_worker.protocol_smoke_main() == 0
    assert '"event": "smoke"' in stdout.getvalue()
    assert "DOWNLOAD_WORKER_STDOUT_OK=1" in stdout.getvalue()
    assert stderr.getvalue() == DOWNLOAD_WORKER_STDERR


def test_release_download_smoke_uses_real_worker_branch(monkeypatch):
    commands: list[list[str]] = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(release_integrity.subprocess, "run", fake_run)
    release_integrity._run_frozen_smoke(
        Path("CoreEnrich.exe"), "--lea-smoke-download-worker"
    )
    assert commands == [
        ["CoreEnrich.exe", "--lea-download-model", "--smoke-stdio"]
    ]


def test_frozen_download_branch_initializes_stdio_before_worker(monkeypatch):
    from coreenrich import lea_io, model_download_worker

    events: list[str] = []
    monkeypatch.setattr(sys, "argv", ["CoreEnrich", "--lea-download-model"])
    monkeypatch.setattr(
        lea_io, "ensure_stdio_streams", lambda: events.append("stdio")
    )

    def worker_main():
        assert events == ["stdio"]
        events.append("worker")
        return 0

    monkeypatch.setattr(model_download_worker, "main", worker_main)
    with pytest.raises(SystemExit) as exc_info:
        lea_launcher.main()
    assert exc_info.value.code == 0
    assert events == ["stdio", "worker"]


def test_dll_directory_handles_are_retained_process_wide(
    tmp_path, monkeypatch
):
    from coreenrich import llama_env

    class Handle:
        pass

    monkeypatch.setattr(
        os, "add_dll_directory", lambda _path: Handle(), raising=False
    )

    launcher_dir = tmp_path / "launcher"
    runtime_dir = tmp_path / "runtime"
    launcher_dir.mkdir()
    runtime_dir.mkdir()
    lea_launcher._retain_dll_directory(str(launcher_dir))
    llama_env._retain_windows_dll_directory(str(runtime_dir))

    launcher_ref = weakref.ref(lea_launcher._DLL_DIRECTORY_HANDLES[-1])
    runtime_ref = weakref.ref(llama_env._DLL_DIRECTORY_HANDLES[-1])
    gc.collect()
    assert launcher_ref() is not None
    assert runtime_ref() is not None


def test_frozen_smoke_requires_gpu_backend_not_live_device(monkeypatch):
    def fake_run(_exe, argument):
        if argument == "--lea-smoke-llama":
            return subprocess.CompletedProcess(
                [],
                0,
                stdout="LLAMA_CPP_IMPORT_OK=1 GPU_BACKEND=0 GPU_OFFLOAD=0\n",
                stderr="",
            )
        return subprocess.CompletedProcess(
            [],
            0,
            stdout="RUNTIME_IO_STDOUT_OK=1\nRUNTIME_IO_RUN_LOG_OK=1\nRUNTIME_MPL_PIL_OK=1\n",
            stderr="RUNTIME_IO_STDERR_OK=1\n",
        )

    monkeypatch.setattr(release_integrity, "_run_frozen_smoke", fake_run)
    with pytest.raises(RuntimeError, match="GPU backend library is missing"):
        release_integrity.smoke_frozen_worker(Path("CoreEnrich"))


def test_frozen_smoke_rejects_nonportable_cpu_backend(monkeypatch):
    monkeypatch.setattr(
        release_integrity,
        "_run_frozen_smoke",
        lambda _exe, _argument: subprocess.CompletedProcess(
            [],
            0,
            stdout="LLAMA_CPP_IMPORT_OK=1 GPU_BACKEND=1 GPU_OFFLOAD=0\n",
            stderr="",
        ),
    )

    with pytest.raises(RuntimeError, match="CPU backend is not portable"):
        release_integrity.smoke_frozen_worker(Path("CoreEnrich"))


def test_frozen_smoke_requires_matplotlib_pil_marker(monkeypatch):
    def fake_run(_exe, argument):
        if argument == "--lea-smoke-llama":
            return subprocess.CompletedProcess(
                [],
                0,
                stdout=(
                    "LLAMA_CPP_IMPORT_OK=1 GPU_BACKEND=1 "
                    "GPU_OFFLOAD=0 PORTABLE_CPU=1\n"
                ),
                stderr="",
            )
        return subprocess.CompletedProcess(
            [],
            0,
            stdout="RUNTIME_IO_STDOUT_OK=1\nRUNTIME_IO_RUN_LOG_OK=1\n",
            stderr="RUNTIME_IO_STDERR_OK=1\n",
        )

    monkeypatch.setattr(release_integrity, "_run_frozen_smoke", fake_run)
    with pytest.raises(RuntimeError, match="matplotlib/PIL"):
        release_integrity.smoke_frozen_worker(Path("CoreEnrich"))


def test_frozen_smoke_requires_hf_xet_marker(monkeypatch):
    def fake_run(_exe, argument):
        if argument == "--lea-smoke-llama":
            return subprocess.CompletedProcess(
                [],
                0,
                stdout=(
                    "LLAMA_CPP_IMPORT_OK=1 GPU_BACKEND=1 "
                    "GPU_OFFLOAD=0 PORTABLE_CPU=1\n"
                ),
                stderr="",
            )
        return subprocess.CompletedProcess(
            [],
            0,
            stdout=(
                "RUNTIME_IO_STDOUT_OK=1\nRUNTIME_IO_RUN_LOG_OK=1\n"
                "RUNTIME_MPL_PIL_OK=1\n"
            ),
            stderr="RUNTIME_IO_STDERR_OK=1\n",
        )

    monkeypatch.setattr(release_integrity, "_run_frozen_smoke", fake_run)
    with pytest.raises(RuntimeError, match="hf_xet"):
        release_integrity.smoke_frozen_worker(Path("CoreEnrich"))


def test_hf_xet_metadata_copy_failure_is_fatal(monkeypatch):
    monkeypatch.setattr(build_utils, "collect_data_files", lambda *_a, **_k: [])
    monkeypatch.setattr(build_utils, "collect_dynamic_libs", lambda *_a, **_k: [])
    monkeypatch.setattr(build_utils, "collect_submodules", lambda *_a, **_k: [])

    def _boom(_pkg):
        raise RuntimeError("metadata missing")

    monkeypatch.setattr(build_utils, "copy_metadata", _boom)
    with pytest.raises(RuntimeError, match="hf_xet"):
        build_utils._collect_package_runtime("hf_xet", collect_submods=False)
    datas, _binaries, _hidden = build_utils._collect_package_runtime(
        "openai", collect_submods=False
    )
    assert datas == []


def test_pyinstaller_spec_keeps_pillow_for_matplotlib():
    spec = (BUILD_SCRIPTS / "CoreEnrich.spec").read_text(encoding="utf-8")
    utils = (BUILD_SCRIPTS / "build_utils.py").read_text(encoding="utf-8")
    launcher = (BUILD_SCRIPTS / "lea_launcher.py").read_text(encoding="utf-8")
    assert '"PIL"' not in spec
    assert '"Pillow"' not in spec
    assert "module_collection_mode" not in spec
    assert "FROZEN_PURE_MODULES" in spec
    assert "not collected into the PYZ" in spec
    assert '"PIL"' in utils
    assert '"PIL.Image"' in utils
    assert '"PIL.PngImagePlugin"' in utils
    assert 'collect_dynamic_libs("PIL")' in utils
    assert 'collect_dynamic_libs("PIL",' not in utils
    assert 'collect_submodules("PIL"' in utils
    assert "PIL" not in build_utils._LAZY_COLLECT_ALL_PACKAGES
    assert build_utils.FROZEN_PURE_MODULES == (
        "PIL",
        "PIL.Image",
        "PIL.PngImagePlugin",
    )
    assert "_ensure_frozen_pillow" not in launcher
    assert "import PIL._imaging as imaging" in launcher
    assert "from PIL.PngImagePlugin import PngInfo" in launcher


def test_project_requires_pillow_on_every_platform():
    with (BUILD_SCRIPTS.parent / "pyproject.toml").open("rb") as handle:
        dependencies = tomllib.load(handle)["project"]["dependencies"]
    assert "pillow>=13.0.0" in dependencies
    names = [
        dep.split(">", 1)[0].split("<", 1)[0].split("=", 1)[0].split(";", 1)[0].strip().lower()
        for dep in dependencies
    ]
    assert names.count("pillow") == 1
    assert "pil" not in names

    with (BUILD_SCRIPTS.parent / "uv.lock").open("rb") as handle:
        packages = {pkg["name"]: pkg for pkg in tomllib.load(handle)["package"]}
    assert any(dep["name"] == "pillow" for dep in packages["coreenrich"]["dependencies"])
    urls = [wheel["url"] for wheel in packages["pillow"]["wheels"]]
    assert any(url.endswith("cp311-cp311-macosx_11_0_arm64.whl") for url in urls)
    assert any(url.endswith("cp311-cp311-macosx_10_10_x86_64.whl") for url in urls)
    for lock_name in (
        "requirements-runtime-no-llama.lock",
        "requirements-release-no-llama.lock",
        "requirements-release.lock",
    ):
        lines = (BUILD_SCRIPTS / lock_name).read_text(encoding="utf-8").splitlines()
        pin = next(line for line in lines if line.startswith("pillow=="))
        assert pin.startswith("pillow==13.0.0")
        assert "sys_platform" not in pin


def test_freeze_requires_the_pillow_distribution(monkeypatch):
    def missing(name: str):
        raise build_utils.importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(build_utils.importlib.metadata, "distribution", missing)
    with pytest.raises(RuntimeError, match="pillow"):
        build_utils._require_modern_pillow()


def test_freeze_rejects_pillow_older_than_the_modern_line(monkeypatch):
    class Dist:
        version = "9.5.0"

    monkeypatch.setattr(
        build_utils.importlib.metadata, "distribution", lambda _name: Dist()
    )
    with pytest.raises(RuntimeError, match="pillow 10 or newer"):
        build_utils._require_modern_pillow()


def test_pillow_shared_libraries_stay_in_package_directory():
    if build_utils.collect_dynamic_libs is None:
        pytest.skip("PyInstaller hooks are not installed")
    if build_utils._pillow_package_dir() is None:
        pytest.skip("Pillow is not installed")
    _datas, binaries, hiddenimports = build_utils._collect_pillow()
    for name in build_utils.FROZEN_PURE_MODULES:
        assert name in hiddenimports
    assert "PIL.ImageTk" not in hiddenimports
    assert "PIL.ImageQt" not in hiddenimports
    dylibs = [(src, dest) for src, dest in binaries if Path(src).suffix == ".dylib"]
    if sys.platform == "darwin":
        assert dylibs, "macOS Pillow wheel did not yield .dylibs"
    for _src, dest in binaries:
        assert Path(dest) != Path(".")
        assert "PIL" in Path(dest).parts


def test_windows_release_build_disables_host_native_and_avx512():
    script = (BUILD_SCRIPTS / "build_release_windows.ps1").read_text(
        encoding="utf-8"
    )
    assert "-DGGML_NATIVE=OFF" in script
    assert "-DGGML_AVX2=ON" in script
    assert "-DGGML_AVX512=OFF" in script
    assert "-DGGML_AVX512_VBMI=OFF" in script
    assert "-DGGML_AVX512_VNNI=OFF" in script
    assert "-DGGML_AVX512_BF16=OFF" in script


def test_frozen_smoke_runs_under_requested_architecture(monkeypatch):
    calls: list[tuple[str, str | None]] = []

    def fake_run(_exe, argument, architecture=None):
        calls.append((argument, architecture))
        if argument == "--lea-smoke-llama":
            return subprocess.CompletedProcess(
                [],
                0,
                stdout=(
                    "LLAMA_CPP_IMPORT_OK=1 GPU_BACKEND=1 "
                    "GPU_OFFLOAD=0 PORTABLE_CPU=1\n"
                ),
                stderr="",
            )
        if argument == "--lea-smoke-download-worker":
            return subprocess.CompletedProcess(
                [], 0, stdout=DOWNLOAD_WORKER_STDOUT, stderr=DOWNLOAD_WORKER_STDERR
            )
        return subprocess.CompletedProcess(
            [],
            0,
            stdout=(
                "RUNTIME_IO_STDOUT_OK=1\nRUNTIME_IO_RUN_LOG_OK=1\n"
                "RUNTIME_MPL_PIL_OK=1\nHF_XET_IMPORT_OK=1\n"
            ),
            stderr="RUNTIME_IO_STDERR_OK=1\n",
        )

    monkeypatch.setattr(release_integrity, "_run_frozen_smoke", fake_run)
    release_integrity.smoke_frozen_worker(
        Path("CoreEnrich"), architecture="arm64"
    )
    assert calls == [
        ("--lea-smoke-llama", "arm64"),
        ("--lea-smoke-io", "arm64"),
        ("--lea-smoke-download-worker", "arm64"),
    ]


def test_source_worker_io_smoke_emits_all_markers(capsys):
    with pytest.raises(SystemExit) as exc_info:
        lea_launcher._io_smoke_main()
    captured = capsys.readouterr()
    assert exc_info.value.code == 0
    assert "RUNTIME_IO_STDOUT_OK=1" in captured.out
    assert "RUNTIME_IO_RUN_LOG_OK=1" in captured.out
    assert "RUNTIME_MPL_PIL_OK=1" in captured.out
    assert "HF_XET_IMPORT_OK=1" in captured.out
    assert "RUNTIME_IO_STDERR_OK=1" in captured.err


def test_frozen_runtime_uses_the_gui_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    gui = tmp_path / "CoreEnrich.exe"
    gui.write_bytes(b"gui")
    monkeypatch.setattr(lea_paths, "is_pyinstaller_bundle", lambda: True)
    monkeypatch.setattr(lea_paths.sys, "platform", "win32")
    monkeypatch.setattr(lea_paths.sys, "executable", str(gui))
    assert lea_paths.frozen_runtime_executable() == gui


def test_foreign_qt_binaries_from_conda_path_are_dropped():
    binaries = [
        (r"C:\venv\Lib\site-packages\PySide6\Qt6Core.dll", "PySide6"),
        (r"C:\venv\Lib\site-packages\PySide6\Qt6Widgets.dll", "PySide6"),
        (r"C:\Users\me\anaconda3\Library\bin\Qt6Core.dll", "."),
        (r"C:\Users\me\anaconda3\Library\bin\Qt6Gui.dll", "."),
        (r"C:\venv\Lib\site-packages\shiboken6\shiboken6.abi3.dll", "shiboken6"),
        ("/opt/conda/lib/libQt6Core.so.6", "."),
        (
            "/opt/venv/lib/python3.11/site-packages/PySide6/Qt/lib/libQt6Core.so.6",
            "PySide6",
        ),
    ]
    kept = build_utils._drop_foreign_qt_binaries(binaries)
    assert kept == [
        (r"C:\venv\Lib\site-packages\PySide6\Qt6Core.dll", "PySide6"),
        (r"C:\venv\Lib\site-packages\PySide6\Qt6Widgets.dll", "PySide6"),
        (r"C:\venv\Lib\site-packages\shiboken6\shiboken6.abi3.dll", "shiboken6"),
        (
            "/opt/venv/lib/python3.11/site-packages/PySide6/Qt/lib/libQt6Core.so.6",
            "PySide6",
        ),
    ]


def test_conda_prefix_binaries_are_dropped_from_pyinstaller_collection():
    binaries = [
        (r"C:\venv\Lib\site-packages\PySide6\icuuc.dll", "PySide6"),
        (r"C:\Users\me\anaconda3\Library\bin\icuuc.dll", "."),
        (r"C:\Users\me\anaconda3\Library\bin\MSVCP140.dll", "."),
        (r"C:\Users\me\miniconda3\Library\bin\zlib.dll", "."),
        (r"C:\venv\Scripts\python.exe", "."),
    ]
    kept = build_utils._drop_conda_sourced_binaries(binaries)
    assert kept == [
        (r"C:\venv\Lib\site-packages\PySide6\icuuc.dll", "PySide6"),
        (r"C:\venv\Scripts\python.exe", "."),
    ]


def test_frozen_gui_smoke_timeout_includes_captured_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    def fake_run(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(
            ["CoreEnrich.exe", "--lea-smoke-gui"],
            120,
            output="",
            stderr="ImportError: DLL load failed while importing QtWidgets\n",
        )

    monkeypatch.setattr(release_integrity.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="QtWidgets") as exc_info:
        release_integrity.smoke_frozen_gui(tmp_path / "CoreEnrich.exe")
    assert "timed out" in str(exc_info.value)


def test_release_workflows_build_both_platforms_and_publish_signed_only():
    test_workflow = (
        REPOSITORY_ROOT / ".github" / "workflows" / "pytest.yml"
    ).read_text(encoding="utf-8")
    build_workflow = (
        REPOSITORY_ROOT / ".github" / "workflows" / "release-build.yml"
    ).read_text(encoding="utf-8")
    publish_workflow = (
        REPOSITORY_ROOT / ".github" / "workflows" / "release-publish.yml"
    ).read_text(encoding="utf-8")
    assert "workflow_call:" in test_workflow
    assert "verify-versions" in test_workflow
    assert "runs-on: windows-latest" in build_workflow
    assert "runs-on: macos-15" in build_workflow
    assert "build_release_windows.ps1" in build_workflow
    assert "build_release_macos.sh" in build_workflow
    assert "verify-manifest" in build_workflow
    assert "verify-archive" in build_workflow
    assert "CoreEnrich/src/**" in build_workflow
    assert "attest-build-provenance@977bb373" in build_workflow
    assert "github.event.repository.visibility == 'public'" in build_workflow
    assert "github.event.repository.visibility == 'public'" in publish_workflow
    assert "actions/checkout@v" not in build_workflow
    assert "actions/setup-python@" not in test_workflow
    assert "actions/setup-python@" not in build_workflow
    assert "actions/setup-python@" not in publish_workflow
    pin = release_integrity.pinned_python_version()
    for workflow in (test_workflow, build_workflow, publish_workflow):
        assert "astral-sh/setup-uv@" in workflow
        assert f'python-version: "{pin}"' in workflow
    assert "enable-cache: false" in build_workflow
    assert "enable-cache: false" in publish_workflow
    assert "smoke-frozen" in (
        BUILD_SCRIPTS / "build_release_windows.ps1"
    ).read_text(encoding="utf-8")
    assert "smoke-frozen" in (
        BUILD_SCRIPTS / "build_release_macos.sh"
    ).read_text(encoding="utf-8")
    assert "COREENRICH_REQUIRE_PINNED_VULKAN" in (
        BUILD_SCRIPTS / "build_release_windows.ps1"
    ).read_text(encoding="utf-8")
    assert "write-source-metadata" in (
        BUILD_SCRIPTS / "build_release_windows.ps1"
    ).read_text(encoding="utf-8")
    assert "write-source-metadata" in (
        BUILD_SCRIPTS / "build_release_macos.sh"
    ).read_text(encoding="utf-8")
    assert "WINDOWS_CERTIFICATE_PFX_BASE64" in publish_workflow
    assert "APPLE_CERTIFICATE_P12_BASE64" in publish_workflow
    assert "needs: [preflight, quality]" in publish_workflow
    assert "needs: [preflight, windows, macos]" in publish_workflow
    assert "uses: ./.github/workflows/pytest.yml" in publish_workflow
    assert "must be annotated" in publish_workflow
    assert "Refusing mutable branch build" in publish_workflow
    assert "COREENRICH_REQUIRE_PINNED_VULKAN" in publish_workflow
    assert "verify-archive" in publish_workflow
    assert "Stage draft release only" in publish_workflow
    assert "keep manual publication" in publish_workflow
    assert "--draft=false" not in publish_workflow
    assert "already public; refusing" in publish_workflow
    assert "Draft release already contains assets" in publish_workflow
    assert "asset set is not exact" in publish_workflow
    assert "publication must remain manual" in publish_workflow
    assert "persist-credentials: false" in publish_workflow
    assert "smoke-frozen-gui" in publish_workflow
    assert "verify-universal2" in publish_workflow
    assert "actions/upload-artifact@v" not in publish_workflow
    assert "actions/download-artifact@v" not in publish_workflow
    assert "verify-lock-metadata" in test_workflow


def test_release_build_verifies_packaged_metadata_manifest():
    workflow = (
        REPOSITORY_ROOT / ".github" / "workflows" / "release-build.yml"
    ).read_text(encoding="utf-8")
    assert '--manifest (Join-Path $verify "release_meta/release-manifest.json")' in workflow
    assert '--manifest "${verify}/release_meta/release-manifest.json"' in workflow


def test_pyinstaller_spec_builds_a_single_noconsole_gui():
    spec = (BUILD_SCRIPTS / "CoreEnrich.spec").read_text(encoding="utf-8")
    assert 'name="CoreEnrich"' in spec or '"name": "CoreEnrich"' in spec
    assert "CoreEnrichWorker" not in spec
    assert "console=False" in spec or '"console": False' in spec
    assert "console=True" not in spec and '"console": True' not in spec
    assert 'org.gsea-msigdb.coreenrich' in spec
    assert "file_version_info.txt" in spec
    assert "coreenrich.ico" in spec
    assert "coreenrich.icns" in spec
    assert "CFBundleShortVersionString" in spec
    assert "LSMinimumSystemVersion" in spec
    assert (BUILD_SCRIPTS / "file_version_info.txt").is_file()
    assert "GSEA-MSigDB" in (BUILD_SCRIPTS / "file_version_info.txt").read_text(
        encoding="utf-8"
    )
    assets = BUILD_SCRIPTS.parent / "assets"
    assert (assets / "coreenrich.png").is_file()
    assert (assets / "coreenrich.ico").is_file()
    assert (assets / "coreenrich.icns").is_file()


def test_release_builders_ship_third_party_notices_bundle():
    windows = (BUILD_SCRIPTS / "build_release_windows.ps1").read_text(encoding="utf-8")
    macos = (BUILD_SCRIPTS / "build_release_macos.sh").read_text(encoding="utf-8")
    assert "write-notices" in windows
    assert "write-notices" in macos
    assert "third_party_notices" in windows
    assert "third_party_notices" in macos
    third_party = (BUILD_SCRIPTS.parents[1] / "THIRD-PARTY.md").read_text(
        encoding="utf-8"
    )
    release = (BUILD_SCRIPTS.parents[1] / "RELEASE.md").read_text(encoding="utf-8")
    assert "inventory.json" in third_party
    assert "write-notices" in release
    assert "write_third_party_notices" in (
        BUILD_SCRIPTS / "release_integrity.py"
    ).read_text(encoding="utf-8")


def test_signing_scripts_fail_closed_and_verify_signatures():
    windows = (BUILD_SCRIPTS / "sign_release_windows.ps1").read_text(
        encoding="utf-8"
    )
    macos = (BUILD_SCRIPTS / "sign_release_macos.sh").read_text(encoding="utf-8")
    assert "refusing an unsigned release" in windows
    assert "WINDOWS_CERTIFICATE_THUMBPRINT" in windows
    assert "/p " not in windows
    assert "verify /pa /v" in windows.lower()
    assert "refusing an unsigned release" in macos
    assert "--keychain-profile" in macos
    assert "--password" not in macos
    assert "notarytool submit" in macos
    assert "stapler staple" in macos
    assert "spctl --assess" in macos
    assert "--deep" not in macos.split("codesign --verify", 1)[0]
    assert "--strict" in macos


def test_release_dependencies_and_native_source_are_hash_locked():
    windows = (BUILD_SCRIPTS / "build_release_windows.ps1").read_text(
        encoding="utf-8"
    )
    macos = (BUILD_SCRIPTS / "build_release_macos.sh").read_text(encoding="utf-8")
    universal = (BUILD_SCRIPTS / "universal2_wheels.py").read_text(encoding="utf-8")
    for relative in (
        "requirements-release.lock",
        "requirements-release-no-llama.lock",
        "requirements-runtime-no-llama.lock",
        "release-lock-metadata.json",
    ):
        assert (BUILD_SCRIPTS / relative).is_file()
    assert "--require-hashes" in windows
    assert "--no-build-isolation" in windows
    assert "verify-lock-metadata" in windows
    assert "uv python install" in windows
    assert "uv python dir" in windows
    assert "cpython-$ExpectedVersion-windows-*" in windows
    resolver = windows.split("function Resolve-PinnedPython", 1)[1].split("function Get-PinnedPythonSha256", 1)[0]
    assert "ManagedPythonDir" in resolver
    assert "python find" not in resolver
    assert '"install"' in windows
    assert "copy_only=1" in windows
    assert "--require-hashes" in macos
    assert "verify-lock-metadata" in macos
    assert "write-sbom" in windows
    assert "write-sbom" in macos
    assert "smoke-frozen-gui" in windows
    assert "--architecture" in macos
    assert "verify-universal2" in macos
    assert "abetlen.github.io" not in universal
    assert "verify_file_digest" in universal


def _pip_lock_package_names(path: Path) -> set[str]:
    names: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("--"):
            continue
        if "==" not in stripped:
            continue
        names.add(stripped.split("==", 1)[0].lower().replace("_", "-"))
    return names


def test_frozen_macos_native_wheels_include_intel():
    with (BUILD_SCRIPTS.parent / "uv.lock").open("rb") as handle:
        lock = tomllib.load(handle)
    packages = {pkg["name"]: pkg for pkg in lock["package"]}
    freeze_names = _pip_lock_package_names(
        BUILD_SCRIPTS / "requirements-release-no-llama.lock"
    ) | _pip_lock_package_names(
        BUILD_SCRIPTS / "requirements-runtime-no-llama.lock"
    )
    missing: list[str] = []
    for name in sorted(freeze_names):
        pkg = packages.get(name)
        if pkg is None:
            continue
        macos = [
            wheel["url"]
            for wheel in pkg.get("wheels") or []
            if "macosx" in wheel.get("url", "")
        ]
        if not macos:
            continue
        has_intel = any(
            "x86_64" in url or "universal2" in url for url in macos
        )
        has_arm = any("arm64" in url or "universal2" in url for url in macos)
        if has_arm and not has_intel:
            missing.append(f"{name}=={pkg['version']}")
    assert not missing, (
        "macOS freeze requires Intel or universal2 wheels for: "
        + ", ".join(missing)
    )


def _universal2_builder(tmp_path: Path) -> universal2_wheels.Universal2WheelBuilder:
    config = universal2_wheels.Config(
        venv_python=tmp_path / "universal-python",
        arm_python=tmp_path / "arm-python",
        x86_python=tmp_path / "x86-python",
        downloads=tmp_path / "downloads",
        requirements_lock=tmp_path / "runtime.lock",
        llama_version="0.3.38",
        llama_filename="llama.tar.gz",
        llama_url="https://example.invalid/llama.tar.gz",
        llama_sha256="a" * 64,
    )
    return universal2_wheels.Universal2WheelBuilder(config)


def test_universal2_llama_builds_use_architecture_native_pythons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    builder = _universal2_builder(tmp_path)
    config = builder.config
    source = tmp_path / "llama.tar.gz"
    calls: list[tuple[Path, dict[str, str]]] = []

    monkeypatch.setenv("PATH", os.pathsep.join(["/opt/homebrew/bin", "/usr/bin"]))
    monkeypatch.setenv(
        "PKG_CONFIG_PATH", os.pathsep.join(["/opt/homebrew/lib/pkgconfig"])
    )
    monkeypatch.setenv("OPENSSL_ROOT_DIR", "/opt/homebrew/opt/openssl@3")
    monkeypatch.setattr(builder, "_verified_llama_sdist", lambda: source)

    def fake_run_pip(python: Path, *args: str, env=None):
        calls.append((python, env or {}))
        dest = Path(args[args.index("-w") + 1])
        dest.mkdir(parents=True, exist_ok=True)
        arch = "arm64" if python == config.arm_python else "x86_64"
        (
            dest / f"llama_cpp_python-0.3.38-py3-none-macosx_13_0_{arch}.whl"
        ).write_bytes(b"whl")

    monkeypatch.setattr(universal2_wheels, "run_pip", fake_run_pip)
    builder._build_llama(config.arm_python, config.w_arm, "arm64")
    builder._build_llama(config.x86_python, config.w_x86, "x86_64")

    assert [call[0] for call in calls] == [config.arm_python, config.x86_python]
    arm_env = calls[0][1]
    x86_env = calls[1][1]
    assert "CMAKE_OSX_ARCHITECTURES=arm64" in arm_env["CMAKE_ARGS"]
    assert "CMAKE_OSX_ARCHITECTURES=x86_64" in x86_env["CMAKE_ARGS"]
    for env in (arm_env, x86_env):
        assert "LLAMA_OPENSSL=OFF" in env["CMAKE_ARGS"]
        assert "CMAKE_DISABLE_FIND_PACKAGE_OpenSSL=ON" in env["CMAKE_ARGS"]
    assert "CMAKE_IGNORE_PREFIX_PATH=/opt/homebrew" in x86_env["CMAKE_ARGS"]
    assert "/opt/homebrew" not in x86_env.get("PATH", "")
    assert "/opt/homebrew" not in x86_env.get("PKG_CONFIG_PATH", "")
    assert "OPENSSL_ROOT_DIR" not in x86_env
    assert "/usr/bin" in x86_env.get("PATH", "")


def test_find_wheel_matches_pip_platform_filenames(tmp_path: Path):
    builder = _universal2_builder(tmp_path)
    arm_wheel = (
        builder.config.w_arm
        / "llama_cpp_python-0.3.38-py3-none-macosx_13_0_arm64.whl"
    )
    x86_wheel = (
        builder.config.w_x86
        / "llama_cpp_python-0.3.38-py3-none-macosx_13_0_x86_64.whl"
    )
    arm_wheel.parent.mkdir(parents=True)
    x86_wheel.parent.mkdir(parents=True)
    arm_wheel.write_bytes(b"arm")
    x86_wheel.write_bytes(b"x86")
    (
        builder.config.w_arm
        / "llama_cpp_python-0.3.33-py3-none-macosx_13_0_arm64.whl"
    ).write_bytes(b"old")

    assert (
        universal2_wheels.find_wheel(
            builder.config.w_arm, "llama-cpp-python", "0.3.38"
        )
        == arm_wheel
    )
    assert (
        universal2_wheels.find_wheel(
            builder.config.w_x86, "llama-cpp-python", "0.3.38"
        )
        == x86_wheel
    )


def test_native_wheels_merge_and_portable_wheels_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    builder = _universal2_builder(tmp_path)
    for directory in (
        builder.config.w_arm,
        builder.config.w_x86,
        builder.config.w_fat,
    ):
        directory.mkdir(parents=True)
    arm_wheel = (
        builder.config.w_arm
        / "llama_cpp_python-0.3.38-py3-none-macosx_13_0_arm64.whl"
    )
    x86_wheel = (
        builder.config.w_x86
        / "llama_cpp_python-0.3.38-py3-none-macosx_13_0_x86_64.whl"
    )
    portable = builder.config.w_arm / "requests-2.34.2-py3-none-any.whl"
    arm_wheel.write_bytes(b"arm")
    x86_wheel.write_bytes(b"x86")
    portable.write_bytes(b"any")
    merged: list[tuple[Path, Path]] = []

    def fake_merge(x86: Path, arm: Path) -> None:
        merged.append((x86, arm))

    monkeypatch.setattr(builder, "_merge_wheels", fake_merge)
    builder._emit_fat_wheels()
    assert merged == [(x86_wheel, arm_wheel)]
    assert (builder.config.w_fat / portable.name).read_bytes() == b"any"


def test_release_version_sources_agree_and_match_tag():
    version = release_integrity.verify_release_versions(REPOSITORY_ROOT)
    assert version == "0.9"
    assert release_integrity.tag_for_version(version) == "v0.9"
    assert (
        release_integrity.verify_release_versions(
            REPOSITORY_ROOT, expected_tag="v0.9"
        )
        == "0.9"
    )
    with pytest.raises(ValueError, match="does not match project version"):
        release_integrity.verify_release_versions(
            REPOSITORY_ROOT, expected_tag="v9.9"
        )


def test_committed_vulkan_pin_rejects_mutable_overrides():
    pinned = release_integrity.pinned_vulkan_windows()
    url, digest = release_integrity.require_vulkan_download_pin(
        "", "", committed_only=True
    )
    assert url == pinned["url"]
    assert digest == pinned["sha256"]
    with pytest.raises(ValueError, match="committed vulkan_windows URL"):
        release_integrity.require_vulkan_download_pin(
            "https://example.invalid/vulkan.exe",
            pinned["sha256"],
            committed_only=True,
        )
    with pytest.raises(ValueError, match="committed vulkan_windows SHA-256"):
        release_integrity.require_vulkan_download_pin(
            pinned["url"],
            "0" * 64,
            committed_only=True,
        )


def test_release_source_metadata_roundtrip(tmp_path: Path):
    metadata = release_integrity.write_release_source_metadata(
        tmp_path / "release-source.json",
        commit_sha="a" * 40,
        tag="v0.9",
        version="0.9",
    )
    payload = release_integrity.verify_release_source_metadata(
        metadata,
        expected_commit_sha="a" * 40,
        expected_tag="v0.9",
        expected_version="0.9",
    )
    assert payload["commit_sha"] == "a" * 40
    with pytest.raises(ValueError, match="SHA mismatch"):
        release_integrity.verify_release_source_metadata(
            metadata, expected_commit_sha="b" * 40
        )


def _populate_minimal_release_tree(
    root: Path, *, platform_name: str, use_metadata_subdir: bool = False
) -> None:
    metadata_root = (
        root / release_integrity.RELEASE_METADATA_DIR
        if use_metadata_subdir
        else root
    )
    metadata_root.mkdir(parents=True, exist_ok=True)
    (root / "RELEASE.md").write_text("release notes\n", encoding="utf-8")
    (root / "THIRD-PARTY.md").write_text("notices\n", encoding="utf-8")
    (metadata_root / "sbom.cdx.json").write_text("{}\n", encoding="utf-8")
    notices = metadata_root / "third_party_notices"
    notices.mkdir(parents=True)
    (notices / "NOTICES.txt").write_text("notices\n", encoding="utf-8")
    (notices / "inventory.json").write_text("{}\n", encoding="utf-8")
    release_integrity.write_release_source_metadata(
        metadata_root / "release-source.json",
        commit_sha="c" * 40,
        tag="v0.9",
        version="0.9",
    )
    if platform_name == "windows":
        exe_dir = root / "CoreEnrich"
        exe_dir.mkdir(parents=True)
        (exe_dir / "CoreEnrich.exe").write_bytes(b"MZ-windows")
    else:
        mac_bin = root / "CoreEnrich.app" / "Contents" / "MacOS"
        mac_bin.mkdir(parents=True)
        (mac_bin / "CoreEnrich").write_bytes(b"mach-o")
        info = root / "CoreEnrich.app" / "Contents" / "Info.plist"
        import plistlib

        with info.open("wb") as handle:
            plistlib.dump(
                {
                    "CFBundleShortVersionString": "0.9",
                    "CFBundleVersion": "0.9",
                    "CFBundleIdentifier": "org.gsea-msigdb.coreenrich",
                },
                handle,
            )
    release_integrity.write_release_manifest(
        root,
        metadata_root / release_integrity.MANIFEST_NAME,
    )


def test_verify_windows_release_archive_checks_contents_and_digest(tmp_path: Path):
    stage = tmp_path / "stage"
    stage.mkdir()
    _populate_minimal_release_tree(stage, platform_name="windows")
    archive = tmp_path / "CoreEnrich-windows-signed.zip"
    import zipfile

    with zipfile.ZipFile(archive, "w") as handle:
        for path in stage.rglob("*"):
            if path.is_file():
                handle.write(path, path.relative_to(stage).as_posix())
    digest = release_integrity.sha256_file(archive)
    (tmp_path / "CoreEnrich-windows-signed.zip.sha256").write_text(
        f"{digest}  CoreEnrich-windows-signed.zip\n", encoding="utf-8"
    )
    extracted = release_integrity.verify_release_archive(
        archive,
        platform_name="windows",
        destination=tmp_path / "extracted",
        expected_commit_sha="c" * 40,
        expected_tag="v0.9",
        expected_version="0.9",
    )
    assert (extracted / "CoreEnrich" / "CoreEnrich.exe").is_file()
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        release_integrity.verify_release_archive(
            archive,
            platform_name="windows",
            destination=tmp_path / "bad-digest",
            expected_digest="0" * 64,
        )


def test_verify_macos_release_archive_checks_bundle_metadata(tmp_path: Path):
    stage = tmp_path / "stage"
    stage.mkdir()
    _populate_minimal_release_tree(stage, platform_name="macos")
    archive = tmp_path / "CoreEnrich-macos-signed.tar.gz"
    import tarfile

    with tarfile.open(archive, "w:gz") as handle:
        for path in stage.rglob("*"):
            handle.add(path, arcname=path.relative_to(stage).as_posix())
    extracted = release_integrity.verify_release_archive(
        archive,
        platform_name="macos",
        destination=tmp_path / "extracted",
        expected_commit_sha="c" * 40,
        expected_tag="v0.9",
        expected_version="0.9",
    )
    assert (extracted / "CoreEnrich.app" / "Contents" / "MacOS" / "CoreEnrich").is_file()
    assert (extracted / "third_party_notices" / "inventory.json").is_file()


def test_verify_windows_release_archive_accepts_metadata_subdir(tmp_path: Path):
    stage = tmp_path / "stage"
    stage.mkdir()
    _populate_minimal_release_tree(
        stage,
        platform_name="windows",
        use_metadata_subdir=True,
    )
    archive = tmp_path / "CoreEnrich-windows-modern.zip"
    import zipfile

    with zipfile.ZipFile(archive, "w") as handle:
        for path in stage.rglob("*"):
            if path.is_file():
                handle.write(path, path.relative_to(stage).as_posix())
    extracted = release_integrity.verify_release_archive(
        archive,
        platform_name="windows",
        destination=tmp_path / "extracted-modern",
        expected_commit_sha="c" * 40,
        expected_tag="v0.9",
        expected_version="0.9",
    )
    assert (extracted / "CoreEnrich" / "CoreEnrich.exe").is_file()
    assert (
        extracted
        / release_integrity.RELEASE_METADATA_DIR
        / "third_party_notices"
        / "inventory.json"
    ).is_file()


def test_refresh_release_locks_updates_exports_and_metadata(tmp_path: Path, monkeypatch):
    for relative in release_integrity._LOCK_INPUTS:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"old {relative}\n", encoding="utf-8")

    calls: list[list[str]] = []

    def fake_run(command, *, cwd, check):
        calls.append(command)
        if command[:3] == ["fake-uv", "export", "--locked"]:
            output = next(
                arg for arg in command
                if arg.startswith("build_scripts/")
            )
            (tmp_path / output).write_text("exported\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(release_integrity.subprocess, "run", fake_run)
    metadata = tmp_path / "build_scripts" / "release-lock-metadata.json"

    release_integrity.refresh_release_locks(tmp_path, "fake-uv", metadata)

    assert calls[0] == ["fake-uv", "lock"]
    assert len(calls) == 4
    release_integrity.verify_release_lock_metadata(tmp_path, metadata)
