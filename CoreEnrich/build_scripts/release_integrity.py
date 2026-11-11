"""Hash verification, freeze provenance, and frozen-binary smoke helpers."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import tomllib
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote

PINS_NAME = "release_pins.json"
MANIFEST_NAME = "release-manifest.json"
LOCK_METADATA_NAME = "release-lock-metadata.json"
SBOM_NAME = "sbom.cdx.json"
CHUNK_SIZE = 1024 * 1024
_REQUIREMENT_LINE_RE = re.compile(r"^([A-Za-z0-9_.-]+)==")
_LOCK_INPUTS = (
    "pyproject.toml",
    "uv.lock",
    "build_scripts/requirements-release.lock",
    "build_scripts/requirements-release-no-llama.lock",
    "build_scripts/requirements-runtime-no-llama.lock",
    "build_scripts/release_pins.json",
)


def pins_path() -> Path:
    return Path(__file__).resolve().parent / PINS_NAME


def load_release_pins(path: Path | None = None) -> dict[str, Any]:
    target = path or pins_path()
    with target.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Release pins file is not an object: {target}")
    return data


def pinned_python_version(pins: dict[str, Any] | None = None) -> str:
    data = pins if pins is not None else load_release_pins()
    version = str((data.get("python_standalone") or {}).get("version") or "").strip()
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("Pinned standalone Python version is missing or malformed.")
    return version


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_portable_text(path: Path) -> str:
    """Hash UTF-8 text after canonical LF newline normalization."""
    with Path(path).open("r", encoding="utf-8", newline=None) as handle:
        normalized = handle.read()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def normalize_digest(value: str) -> str:
    text = (value or "").strip().lower().replace("0x", "")
    if text.startswith("sha256:"):
        text = text.split(":", 1)[1]
    return text


def verify_file_digest(path: Path, expected: str) -> str:
    """Return the file digest after confirming it matches ``expected``."""
    wanted = normalize_digest(expected)
    if len(wanted) != 64 or any(ch not in "0123456789abcdef" for ch in wanted):
        raise ValueError(
            f"Refusing to accept {path}: expected SHA-256 digest is missing or malformed."
        )
    actual = sha256_file(path)
    if actual != wanted:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {wanted}, got {actual}"
        )
    return actual


def pinned_python_asset(triple: str, pins: dict[str, Any] | None = None) -> dict[str, str]:
    data = pins if pins is not None else load_release_pins()
    assets = ((data.get("python_standalone") or {}).get("assets") or {})
    asset = assets.get(triple)
    if not isinstance(asset, dict):
        raise KeyError(f"No python-build-standalone pin for {triple!r}")
    filename = str(asset.get("filename") or "").strip()
    sha256 = str(asset.get("sha256") or "").strip()
    if not filename or not sha256:
        raise ValueError(f"Incomplete python-build-standalone pin for {triple!r}")
    base = str((data.get("python_standalone") or {}).get("base_url") or "").rstrip("/")
    return {
        "filename": filename,
        "sha256": sha256,
        "url": f"{base}/{filename}" if base else filename,
    }


def pinned_llama_sdist(pins: dict[str, Any] | None = None) -> dict[str, str]:
    """Return the immutable llama-cpp-python source pin used by native builds."""
    data = pins if pins is not None else load_release_pins()
    asset = data.get("llama_cpp_python") or {}
    if not isinstance(asset, dict):
        raise ValueError("llama_cpp_python release pin must be an object.")
    result = {
        key: str(asset.get(key) or "").strip()
        for key in ("version", "filename", "url", "sha256")
    }
    if not all(result.values()):
        raise ValueError("llama_cpp_python release pin is incomplete.")
    digest = normalize_digest(result["sha256"])
    if (
        digest != result["sha256"].lower()
        or len(digest) != 64
        or any(ch not in "0123456789abcdef" for ch in digest)
    ):
        raise ValueError("llama_cpp_python SHA-256 pin is malformed.")
    if "latest" in result["url"].lower():
        raise ValueError("llama_cpp_python URL must be immutable, not 'latest'.")
    return result


def require_vulkan_download_pin(
    url: str | None,
    sha256: str | None,
    *,
    pins: dict[str, Any] | None = None,
    allow_file_pins: bool = True,
) -> tuple[str, str]:
    """Refuse unsigned latest Vulkan downloads; require URL + digest together."""
    pinned_url = (url or "").strip()
    pinned_sha = normalize_digest(sha256 or "")
    if (not pinned_url or not pinned_sha) and allow_file_pins:
        data = pins if pins is not None else load_release_pins()
        vulkan = data.get("vulkan_windows") or {}
        if isinstance(vulkan, dict):
            if not pinned_url:
                pinned_url = str(vulkan.get("url") or "").strip()
            if not pinned_sha:
                pinned_sha = normalize_digest(str(vulkan.get("sha256") or ""))
    if not pinned_url or not pinned_sha:
        raise ValueError(
            "Vulkan SDK is not installed. Set VULKAN_SDK to an existing SDK, or set "
            "both VULKAN_SDK_URL and VULKAN_SDK_SHA256 to download a pinned installer. "
            "Downloading LunarG 'latest' without a digest is not allowed."
        )
    if "latest" in pinned_url.lower():
        raise ValueError(
            "VULKAN_SDK_URL must pin an immutable versioned installer, not 'latest'."
        )
    if len(pinned_sha) != 64:
        raise ValueError("VULKAN_SDK_SHA256 must be a 64-character SHA-256 hex digest.")
    return pinned_url, pinned_sha


def write_pip_freeze(python_exe: str, output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [python_exe, "-m", "pip", "freeze"],
        check=True,
        capture_output=True,
        text=True,
    )
    version_proc = subprocess.run(
        [python_exe, "--version"],
        check=True,
        capture_output=True,
        text=True,
    )
    output_path.write_text(
        f"# {version_proc.stdout.strip()}\n{proc.stdout}",
        encoding="utf-8",
    )
    return output_path


def _release_lock_payload(project_root: Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    files: dict[str, str] = {}
    for relative in _LOCK_INPUTS:
        path = root / relative
        if not path.is_file():
            raise ValueError(f"Required release lock input is missing: {path}")
        files[relative] = sha256_portable_text(path)
    return {"schema_version": 1, "files": files}


def write_release_lock_metadata(project_root: Path, output_path: Path) -> Path:
    """Record the exact project and lock inputs used by release scripts."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(_release_lock_payload(project_root), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def verify_release_lock_metadata(project_root: Path, metadata_path: Path) -> None:
    """Fail closed when pyproject, uv.lock, exports, or native pins drift."""
    target = Path(metadata_path)
    try:
        recorded = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read release lock metadata {target}: {exc}") from exc
    expected = _release_lock_payload(project_root)
    if recorded != expected:
        raise ValueError(
            "Release lock metadata is stale. Regenerate uv.lock and both exported "
            "requirements files, then rewrite release-lock-metadata.json."
        )


def _normalise_package_name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", str(value or "").strip()).lower()


def _normalise_architecture(value: str) -> str:
    architecture = str(value or "").strip().lower()
    if architecture in {"amd64", "x64", "x86-64"}:
        return "x86_64"
    if architecture in {"aarch64", "arm64"}:
        return "arm64"
    return architecture


def _locked_runtime_packages(requirements_path: Path) -> dict[str, str]:
    from packaging.requirements import Requirement

    packages: dict[str, str] = {}
    for line in Path(requirements_path).read_text(encoding="utf-8").splitlines():
        requirement_line = line.strip().removesuffix("\\").strip()
        match = _REQUIREMENT_LINE_RE.match(requirement_line)
        if match:
            requirement = Requirement(requirement_line)
            if requirement.marker is None or requirement.marker.evaluate():
                exact = [
                    spec.version
                    for spec in requirement.specifier
                    if spec.operator in {"==", "==="} and "*" not in spec.version
                ]
                if len(exact) != 1:
                    raise ValueError(
                        f"Runtime requirement is not exactly pinned: {requirement_line}"
                    )
                packages[_normalise_package_name(requirement.name)] = exact[0]
    return packages


def _coreenrich_version_for_requirements(requirements_path: Path) -> str:
    """Return the CoreEnrich version bound into a runtime SBOM.

    The project file next to the lock wins, so a source checkout and an
    installed copy cannot disagree. Otherwise use the discovered
    ``coreenrich`` distribution, which is the same inventory the SBOM writes.
    """
    candidates = [
        Path(requirements_path).resolve().parent.parent / "pyproject.toml",
        Path(requirements_path).resolve().parent / "pyproject.toml",
    ]
    for candidate in candidates:
        if candidate.is_file():
            with candidate.open("rb") as handle:
                return str(tomllib.load(handle)["project"]["version"])
    for dist in importlib.metadata.distributions():
        name = _normalise_package_name(dist.metadata.get("Name") or "")
        version = str(getattr(dist, "version", "") or "").strip()
        if name == "coreenrich" and version:
            return version
    raise ValueError(
        "Cannot determine the CoreEnrich version. Place pyproject.toml beside "
        "the runtime lock, or install the coreenrich package."
    )


def _expected_runtime_versions(requirements_path: Path) -> dict[str, str]:
    expected = _locked_runtime_packages(requirements_path)
    expected["coreenrich"] = _coreenrich_version_for_requirements(requirements_path)
    expected["llama-cpp-python"] = pinned_llama_sdist()["version"]
    return expected


def write_cyclonedx_sbom(
    output_path: Path,
    *,
    requirements_path: Path,
    lock_path: Path,
    architectures: list[str] | tuple[str, ...] | None = None,
) -> Path:
    """Write a deterministic CycloneDX inventory of installed runtime packages."""
    target_architectures = sorted(
        {
            _normalise_architecture(value)
            for value in (architectures or [platform.machine()])
        }
        - {""}
    )
    if not target_architectures:
        raise ValueError("At least one release architecture is required for the SBOM.")
    python_version = pinned_python_version()
    if platform.python_version() != python_version:
        raise ValueError(
            f"SBOM generation requires pinned Python {python_version}; "
            f"running {platform.python_version()}."
        )
    wanted = _expected_runtime_versions(requirements_path)
    installed: dict[str, importlib.metadata.Distribution] = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name") or ""
        normalised = _normalise_package_name(name)
        if normalised in wanted:
            installed[normalised] = dist
    missing = sorted(set(wanted) - set(installed))
    if missing:
        raise ValueError(
            "Cannot write runtime SBOM; locked packages are not installed: "
            + ", ".join(missing)
        )

    components: list[dict[str, Any]] = []
    for normalised in sorted(installed):
        dist = installed[normalised]
        display_name = str(dist.metadata.get("Name") or normalised)
        version = str(dist.version)
        if version != wanted[normalised]:
            raise ValueError(
                f"Installed {display_name} version {version} does not match "
                f"the locked release version {wanted[normalised]}."
            )
        purl = f"pkg:pypi/{quote(normalised)}@{quote(version)}"
        component: dict[str, Any] = {
            "type": "application" if normalised == "coreenrich" else "library",
            "bom-ref": purl,
            "name": display_name,
            "version": version,
            "purl": purl,
        }
        license_expression = str(
            dist.metadata.get("License-Expression") or ""
        ).strip()
        if license_expression:
            component["licenses"] = [{"expression": license_expression}]
        components.append(component)

    python_ref = f"pkg:generic/cpython@{quote(python_version)}"
    components.append(
        {
            "type": "platform",
            "bom-ref": python_ref,
            "name": "CPython",
            "version": python_version,
            "purl": python_ref,
            "properties": [
                {
                    "name": "coreenrich:architectures",
                    "value": ",".join(target_architectures),
                }
            ],
        }
    )

    dependencies: list[dict[str, Any]] = []
    refs_by_name = {
        _normalise_package_name(component["name"]): component["bom-ref"]
        for component in components
        if component.get("type") != "platform"
    }
    from packaging.requirements import Requirement

    for normalised, dist in sorted(installed.items()):
        depends_on: set[str] = set()
        for raw_requirement in getattr(dist, "requires", None) or []:
            try:
                requirement = Requirement(raw_requirement)
            except Exception as exc:
                raise ValueError(
                    f"Cannot parse installed dependency metadata for "
                    f"{dist.metadata.get('Name')}: {raw_requirement!r}"
                ) from exc
            if requirement.marker is not None and not requirement.marker.evaluate():
                continue
            target = refs_by_name.get(_normalise_package_name(requirement.name))
            if target:
                depends_on.add(target)
        dependencies.append(
            {
                "ref": refs_by_name[normalised],
                "dependsOn": sorted(depends_on),
            }
        )
    dependencies.append({"ref": python_ref, "dependsOn": []})

    lock_digest = sha256_portable_text(Path(lock_path))
    requirements_digest = sha256_portable_text(Path(requirements_path))
    serial = uuid.uuid5(
        uuid.NAMESPACE_URL,
        "coreenrich:"
        f"{lock_digest}:{requirements_digest}:{python_version}:"
        f"{platform.system()}:{','.join(target_architectures)}",
    )
    payload = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{serial}",
        "version": 1,
        "metadata": {
            "component": next(
                component
                for component in components
                if _normalise_package_name(component["name"]) == "coreenrich"
            ),
            "properties": [
                {"name": "coreenrich:python", "value": python_version},
                {"name": "coreenrich:uv-lock-sha256", "value": lock_digest},
                {
                    "name": "coreenrich:runtime-requirements-sha256",
                    "value": requirements_digest,
                },
                {"name": "coreenrich:platform", "value": platform.system()},
                {
                    "name": "coreenrich:architectures",
                    "value": ",".join(target_architectures),
                },
            ],
        },
        "components": components,
        "dependencies": dependencies,
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def verify_cyclonedx_sbom(
    sbom_path: Path,
    *,
    lock_path: Path,
    requirements_path: Path,
    architectures: list[str] | tuple[str, ...] | None = None,
) -> None:
    """Check the release SBOM contract and its lockfile binding."""
    target_architectures = sorted(
        {
            _normalise_architecture(value)
            for value in (architectures or [platform.machine()])
        }
        - {""}
    )
    python_version = pinned_python_version()
    try:
        payload = json.loads(Path(sbom_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read CycloneDX SBOM {sbom_path}: {exc}") from exc
    if payload.get("bomFormat") != "CycloneDX" or payload.get("specVersion") != "1.5":
        raise ValueError("Release SBOM is not CycloneDX 1.5.")
    components = [
        component
        for component in payload.get("components", [])
        if isinstance(component, dict)
    ]
    python_components = {
        _normalise_package_name(component.get("name", "")): str(
            component.get("version") or ""
        )
        for component in components
        if str(component.get("purl") or "").startswith("pkg:pypi/")
    }
    expected = _expected_runtime_versions(requirements_path)
    if python_components != expected:
        raise ValueError(
            "Release SBOM Python component set or versions do not exactly "
            "match the platform runtime lock."
        )
    cpython = [
        component
        for component in components
        if _normalise_package_name(component.get("name", "")) == "cpython"
        and component.get("type") == "platform"
    ]
    if len(cpython) != 1 or cpython[0].get("version") != python_version:
        raise ValueError("Release SBOM is missing the exact bundled CPython runtime.")
    properties = {
        str(item.get("name")): str(item.get("value"))
        for item in (payload.get("metadata", {}).get("properties", []))
        if isinstance(item, dict)
    }
    if properties.get("coreenrich:uv-lock-sha256") != sha256_portable_text(
        Path(lock_path)
    ):
        raise ValueError("Release SBOM does not match uv.lock.")
    if properties.get(
        "coreenrich:runtime-requirements-sha256"
    ) != sha256_portable_text(Path(requirements_path)):
        raise ValueError("Release SBOM does not match the runtime requirements lock.")
    if properties.get("coreenrich:platform") != platform.system():
        raise ValueError("Release SBOM platform does not match the release host.")
    if properties.get("coreenrich:python") != python_version:
        raise ValueError("Release SBOM Python version does not match the release pin.")
    if properties.get("coreenrich:architectures") != ",".join(target_architectures):
        raise ValueError("Release SBOM architecture set is incorrect.")
    component_refs = {
        str(component.get("bom-ref") or "") for component in components
    }
    dependency_items = [
        item for item in payload.get("dependencies", []) if isinstance(item, dict)
    ]
    dependency_refs = {str(item.get("ref") or "") for item in dependency_items}
    referenced_dependencies = {
        str(reference)
        for item in dependency_items
        for reference in (item.get("dependsOn") or [])
    }
    if (
        len(dependency_items) != len(dependency_refs)
        or component_refs != dependency_refs
        or not referenced_dependencies.issubset(component_refs)
    ):
        raise ValueError("Release SBOM dependency graph is incomplete.")


def _manifest_entries(root: Path, manifest_path: Path) -> list[dict[str, Any]]:
    root = Path(root).resolve()
    manifest_path = Path(manifest_path).resolve()
    entries: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        if path.resolve(strict=False) == manifest_path:
            continue
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            entries.append(
                {
                    "path": relative,
                    "type": "symlink",
                    "target": os.readlink(path),
                }
            )
        elif path.is_file():
            entries.append(
                {
                    "path": relative,
                    "type": "file",
                    "size": int(path.stat().st_size),
                    "sha256": sha256_file(path),
                }
            )
    return entries


def write_release_manifest(
    root: Path,
    output_path: Path | None = None,
) -> Path:
    """Write a deterministic SHA-256 manifest for a release directory."""
    release_root = Path(root).resolve()
    if not release_root.is_dir():
        raise ValueError(f"Release root is not a directory: {release_root}")
    target = Path(output_path or (release_root / MANIFEST_NAME)).resolve()
    payload = {
        "schema_version": 1,
        "root": release_root.name,
        "entries": _manifest_entries(release_root, target),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target


def verify_release_manifest(root: Path, manifest_path: Path) -> None:
    """Fail when a release tree differs from its recorded manifest."""
    release_root = Path(root).resolve()
    target = Path(manifest_path).resolve()
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read release manifest {target}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError(f"Unsupported release manifest schema: {target}")
    expected_entries = payload.get("entries")
    if not isinstance(expected_entries, list):
        raise ValueError(f"Release manifest entries are invalid: {target}")

    expected: dict[str, dict[str, Any]] = {}
    for entry in expected_entries:
        if not isinstance(entry, dict) or not entry.get("path"):
            raise ValueError(f"Malformed release manifest entry: {entry!r}")
        relative = str(entry["path"])
        if relative in expected:
            raise ValueError(f"Duplicate release manifest path: {relative}")
        expected[relative] = entry
    actual = {
        str(entry["path"]): entry
        for entry in _manifest_entries(release_root, target)
    }
    if expected != actual:
        missing = sorted(set(expected) - set(actual))
        unexpected = sorted(set(actual) - set(expected))
        changed = sorted(
            path
            for path in set(expected) & set(actual)
            if expected[path] != actual[path]
        )
        raise ValueError(
            "Release manifest verification failed"
            f"; missing={missing}, unexpected={unexpected}, changed={changed}"
        )


def _decode_captured_output(stdout: object, stderr: object) -> tuple[str, str]:
    def _decode(value: object) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", "replace")
        return str(value)

    return _decode(stdout), _decode(stderr)


def _run_frozen_smoke(
    exe: Path, argument: str, architecture: str | None = None
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    command = [str(exe), argument]
    if architecture:
        command = ["arch", f"-{architecture}", *command]
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=120,
    )


def smoke_frozen_worker(
    exe: Path,
    extra_args: list[str] | None = None,
    *,
    architecture: str | None = None,
) -> str:
    """Run packaged llama and worker-I/O smokes and require all markers."""
    if extra_args:
        raise ValueError("Frozen smoke does not accept extra worker arguments.")

    def run(argument: str) -> subprocess.CompletedProcess:
        if architecture is None:
            return _run_frozen_smoke(exe, argument)
        return _run_frozen_smoke(exe, argument, architecture)

    llama = run("--lea-smoke-llama")
    llama_output = f"{llama.stdout or ''}{llama.stderr or ''}"
    if llama.returncode != 0:
        raise RuntimeError(
            f"Frozen llama smoke failed (exit {llama.returncode}). "
            f"Output:\n{llama_output}"
        )
    if "LLAMA_CPP_IMPORT_OK=1" not in llama_output:
        raise RuntimeError(
            "Frozen llama smoke exited 0 but did not report "
            f"LLAMA_CPP_IMPORT_OK=1. Output:\n{llama_output}"
        )
    if "GPU_BACKEND=1" not in llama_output:
        raise RuntimeError(
            "Frozen llama GPU backend library is missing. "
            f"Output:\n{llama_output}"
        )
    if "PORTABLE_CPU=1" not in llama_output:
        raise RuntimeError(
            "Frozen llama CPU backend is not portable across supported AVX2 hosts. "
            f"Output:\n{llama_output}"
        )

    io_smoke = run("--lea-smoke-io")
    io_output = f"{io_smoke.stdout or ''}{io_smoke.stderr or ''}"
    if io_smoke.returncode != 0:
        raise RuntimeError(
            f"Frozen I/O smoke failed (exit {io_smoke.returncode}). "
            f"Output:\n{io_output}"
        )
    if "RUNTIME_IO_STDOUT_OK=1" not in (io_smoke.stdout or ""):
        raise RuntimeError(f"Frozen worker stdout marker missing. Output:\n{io_output}")
    if "RUNTIME_IO_STDERR_OK=1" not in (io_smoke.stderr or ""):
        raise RuntimeError(f"Frozen worker stderr marker missing. Output:\n{io_output}")
    if "RUNTIME_IO_RUN_LOG_OK=1" not in io_output:
        raise RuntimeError(f"Frozen worker run.log marker missing. Output:\n{io_output}")
    if "RUNTIME_MPL_PIL_OK=1" not in io_output:
        raise RuntimeError(
            "Frozen worker matplotlib/PIL import marker missing. Output:\n"
            f"{io_output}"
        )
    if "HF_XET_IMPORT_OK=1" not in io_output:
        raise RuntimeError(
            "Frozen worker hf_xet import marker missing. Output:\n"
            f"{io_output}"
        )
    return f"{llama_output}{io_output}"


def smoke_frozen_gui(exe: Path, *, architecture: str | None = None) -> None:
    """Construct the packaged GUI and require its out-of-process marker."""
    with tempfile.TemporaryDirectory(prefix="coreenrich-gui-smoke-") as temp_dir:
        marker = Path(temp_dir) / "gui-startup.txt"
        env = os.environ.copy()
        env["COREENRICH_GUI_SMOKE_MARKER"] = str(marker)
        env.setdefault("QT_QPA_PLATFORM", "offscreen")
        command = [str(exe), "--lea-smoke-gui"]
        if architecture:
            command = ["arch", f"-{architecture}", *command]
        try:
            proc = subprocess.run(
                command,
                capture_output=True,
                text=True,
                env=env,
                check=False,
                timeout=120,
            )
        except subprocess.TimeoutExpired as exc:
            stdout, stderr = _decode_captured_output(exc.stdout, exc.stderr)
            raise RuntimeError(
                "Frozen GUI startup smoke timed out after 120 seconds. "
                f"marker_exists={marker.is_file()} stdout={stdout!r} stderr={stderr!r}"
            ) from exc
        if (
            proc.returncode != 0
            or not marker.is_file()
            or "GUI_STARTUP_OK=1" not in marker.read_text(encoding="utf-8")
        ):
            raise RuntimeError(
                f"Frozen GUI startup smoke failed (exit {proc.returncode}). "
                f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
            )


def verify_universal2_tree(root: Path) -> None:
    """Require every Mach-O file in a macOS bundle to contain both slices."""
    bundle = Path(root)
    failures: list[str] = []
    inspected = 0
    macho_magics = {
        b"\xce\xfa\xed\xfe",
        b"\xcf\xfa\xed\xfe",
        b"\xfe\xed\xfa\xce",
        b"\xfe\xed\xfa\xcf",
        b"\xca\xfe\xba\xbe",
        b"\xbe\xba\xfe\xca",
    }
    for path in sorted(bundle.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            with path.open("rb") as handle:
                magic = handle.read(4)
        except OSError:
            continue
        if magic not in macho_magics:
            continue
        inspected += 1
        proc = subprocess.run(
            ["lipo", "-archs", str(path)],
            check=False,
            capture_output=True,
            text=True,
        )
        architectures = set((proc.stdout or "").split())
        if proc.returncode != 0 or not {"x86_64", "arm64"}.issubset(architectures):
            failures.append(str(path.relative_to(bundle)))
    if not inspected:
        raise ValueError(f"No Mach-O files found under {bundle}.")
    if failures:
        raise ValueError(
            "Release bundle contains non-universal Mach-O files: "
            + ", ".join(failures)
        )


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CoreEnrich release integrity helpers")
    sub = parser.add_subparsers(dest="command", required=True)

    verify = sub.add_parser("verify-file", help="Verify a file against a SHA-256 digest")
    verify.add_argument("--path", required=True)
    verify.add_argument("--sha256", required=True)

    pinned = sub.add_parser("verify-python-asset", help="Verify a pinned standalone Python archive")
    pinned.add_argument("--path", required=True)
    pinned.add_argument("--triple", required=True)

    vulkan = sub.add_parser("require-vulkan-pin", help="Validate Vulkan download pin env values")
    vulkan.add_argument("--url", default="")
    vulkan.add_argument("--sha256", default="")

    freeze = sub.add_parser("write-freeze", help="Write pip freeze provenance")
    freeze.add_argument("--python", required=True)
    freeze.add_argument("--out", required=True)

    lock_write = sub.add_parser(
        "write-lock-metadata", help="Record release lock input digests"
    )
    lock_write.add_argument("--project-root", required=True)
    lock_write.add_argument("--out", required=True)

    lock_verify = sub.add_parser(
        "verify-lock-metadata", help="Reject stale release lock exports"
    )
    lock_verify.add_argument("--project-root", required=True)
    lock_verify.add_argument("--metadata", required=True)

    sbom = sub.add_parser("write-sbom", help="Write a CycloneDX runtime SBOM")
    sbom.add_argument("--out", required=True)
    sbom.add_argument("--requirements", required=True)
    sbom.add_argument("--lock", required=True)
    sbom.add_argument("--architecture", action="append", default=None)

    verify_sbom = sub.add_parser(
        "verify-sbom", help="Verify the CycloneDX runtime SBOM"
    )
    verify_sbom.add_argument("--sbom", required=True)
    verify_sbom.add_argument("--lock", required=True)
    verify_sbom.add_argument("--requirements", required=True)
    verify_sbom.add_argument("--architecture", action="append", default=None)

    smoke = sub.add_parser("smoke-frozen", help="Smoke-test a frozen CoreEnrich executable")
    smoke.add_argument("--exe", required=True)
    smoke.add_argument("--architecture", choices=("arm64", "x86_64"), default=None)

    gui_smoke = sub.add_parser(
        "smoke-frozen-gui", help="Construct and close the packaged GUI"
    )
    gui_smoke.add_argument("--exe", required=True)
    gui_smoke.add_argument("--architecture", choices=("arm64", "x86_64"), default=None)

    universal = sub.add_parser(
        "verify-universal2", help="Require both slices in every Mach-O bundle file"
    )
    universal.add_argument("--root", required=True)

    manifest = sub.add_parser(
        "write-manifest", help="Write a SHA-256 release tree manifest"
    )
    manifest.add_argument("--root", required=True)
    manifest.add_argument("--out", default="")

    verify_manifest = sub.add_parser(
        "verify-manifest", help="Verify a release tree manifest"
    )
    verify_manifest.add_argument("--root", required=True)
    verify_manifest.add_argument("--manifest", required=True)

    args = parser.parse_args(argv)
    if args.command == "verify-file":
        verify_file_digest(Path(args.path), args.sha256)
        return 0
    if args.command == "verify-python-asset":
        asset = pinned_python_asset(args.triple)
        verify_file_digest(Path(args.path), asset["sha256"])
        return 0
    if args.command == "require-vulkan-pin":
        require_vulkan_download_pin(args.url, args.sha256)
        return 0
    if args.command == "write-freeze":
        write_pip_freeze(args.python, Path(args.out))
        return 0
    if args.command == "write-lock-metadata":
        write_release_lock_metadata(Path(args.project_root), Path(args.out))
        return 0
    if args.command == "verify-lock-metadata":
        verify_release_lock_metadata(
            Path(args.project_root), Path(args.metadata)
        )
        return 0
    if args.command == "write-sbom":
        write_cyclonedx_sbom(
            Path(args.out),
            requirements_path=Path(args.requirements),
            lock_path=Path(args.lock),
            architectures=args.architecture,
        )
        return 0
    if args.command == "verify-sbom":
        verify_cyclonedx_sbom(
            Path(args.sbom),
            lock_path=Path(args.lock),
            requirements_path=Path(args.requirements),
            architectures=args.architecture,
        )
        return 0
    if args.command == "smoke-frozen":
        smoke_frozen_worker(Path(args.exe), architecture=args.architecture)
        return 0
    if args.command == "smoke-frozen-gui":
        smoke_frozen_gui(Path(args.exe), architecture=args.architecture)
        return 0
    if args.command == "verify-universal2":
        verify_universal2_tree(Path(args.root))
        return 0
    if args.command == "write-manifest":
        output = Path(args.out) if args.out else None
        write_release_manifest(Path(args.root), output)
        return 0
    if args.command == "verify-manifest":
        verify_release_manifest(Path(args.root), Path(args.manifest))
        return 0
    parser.error(f"Unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(_cli())
