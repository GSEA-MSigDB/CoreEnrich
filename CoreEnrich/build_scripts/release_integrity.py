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
SOURCE_METADATA_NAME = "release-source.json"
RELEASE_METADATA_DIR = "release_meta"
CHUNK_SIZE = 1024 * 1024
_REQUIREMENT_LINE_RE = re.compile(r"^([A-Za-z0-9_.-]+)==")
_VERSION_ASSIGN_RE = re.compile(
    r'^__version__\s*=\s*["\']([^"\']+)["\']\s*$', re.MULTILINE
)
_SPEC_APP_VERSION_RE = re.compile(
    r'^_APP_VERSION\s*=\s*["\']([^"\']+)["\']\s*$', re.MULTILINE
)
_FILE_VERSION_STRING_RE = re.compile(
    r'StringStruct\(\s*"(?:File|Product)Version"\s*,\s*"([^"]+)"\s*\)'
)
_FILEVERS_TUPLE_RE = re.compile(
    r"filevers\s*=\s*\((\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\)"
)
_PRODVERS_TUPLE_RE = re.compile(
    r"prodvers\s*=\s*\((\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\)"
)
_SKILL_VERSION_RE = re.compile(
    r"(?ms)\A---\r?\n.*?^\s*version:\s*[\"']?([^\"'\n]+)[\"']?\s*$"
)
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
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


def pinned_vulkan_windows(pins: dict[str, Any] | None = None) -> dict[str, str]:
    """Return the committed Windows Vulkan installer pin used by signed builds."""
    data = pins if pins is not None else load_release_pins()
    vulkan = data.get("vulkan_windows") or {}
    if not isinstance(vulkan, dict):
        raise ValueError("release_pins.json is missing vulkan_windows.")
    payload = {
        key: str(vulkan.get(key) or "").strip()
        for key in ("version", "filename", "url", "sha256")
    }
    if not all(payload.values()):
        raise ValueError("vulkan_windows pin is incomplete in release_pins.json.")
    if "latest" in payload["url"].lower():
        raise ValueError("vulkan_windows URL must be immutable, not 'latest'.")
    digest = normalize_digest(payload["sha256"])
    if len(digest) != 64:
        raise ValueError("vulkan_windows SHA-256 pin is malformed.")
    payload["sha256"] = digest
    return payload


def require_vulkan_download_pin(
    url: str | None,
    sha256: str | None,
    *,
    pins: dict[str, Any] | None = None,
    allow_file_pins: bool = True,
    committed_only: bool = False,
) -> tuple[str, str]:
    """Refuse unsigned latest Vulkan downloads; require URL + digest together."""
    if committed_only:
        pinned = pinned_vulkan_windows(pins)
        override_url = (url or "").strip()
        override_sha = normalize_digest(sha256 or "")
        if override_url and override_url != pinned["url"]:
            raise ValueError(
                "Signed builds must use the committed vulkan_windows URL from "
                "release_pins.json; mutable VULKAN_SDK_URL overrides are refused."
            )
        if override_sha and override_sha != pinned["sha256"]:
            raise ValueError(
                "Signed builds must use the committed vulkan_windows SHA-256 from "
                "release_pins.json; mutable VULKAN_SDK_SHA256 overrides are refused."
            )
        return pinned["url"], pinned["sha256"]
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


def refresh_release_locks(project_root: Path, uv_executable: str, metadata_path: Path) -> None:
    """Regenerate uv.lock, all release exports, and their integrity metadata."""
    root = Path(project_root).resolve()
    uv = str(uv_executable)
    subprocess.run([uv, "lock"], cwd=root, check=True)

    exports = (
        (
            uv, "export", "--locked", "--extra", "build",
            "--no-dev", "--no-emit-project", "--output-file",
            "build_scripts/requirements-release.lock",
        ),
        (
            uv, "export", "--locked", "--extra", "build",
            "--no-dev", "--no-emit-project", "--no-emit-package", "llama-cpp-python",
            "--output-file", "build_scripts/requirements-release-no-llama.lock",
        ),
        (
            uv, "export", "--locked", "--no-dev",
            "--no-emit-project", "--no-emit-package", "llama-cpp-python",
            "--output-file", "build_scripts/requirements-runtime-no-llama.lock",
        ),
    )
    for command in exports:
        subprocess.run(command, cwd=root, check=True)

    write_release_lock_metadata(root, Path(metadata_path))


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
    installed = _installed_runtime_distributions(wanted)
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


_LICENSE_NAME_HINTS = (
    "license",
    "licence",
    "copying",
    "notice",
    "authors",
    "lgpl",
    "gpl",
)


def _looks_like_license_path(path: str) -> bool:
    name = Path(path).name.lower()
    return any(hint in name for hint in _LICENSE_NAME_HINTS)


def _distribution_preference(dist: importlib.metadata.Distribution) -> tuple[int, int]:
    """Prefer complete site-packages installs over path/editable shadows."""
    try:
        root = Path(dist.locate_file("")).as_posix().lower()
    except Exception:
        root = ""
    site_score = 1 if "/site-packages" in root or "\\site-packages" in root.replace("/", "\\") else 0
    file_count = len(list(dist.files or []))
    return (site_score, file_count)


def _installed_runtime_distributions(
    wanted: dict[str, str],
) -> dict[str, importlib.metadata.Distribution]:
    installed: dict[str, importlib.metadata.Distribution] = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name") or ""
        normalised = _normalise_package_name(name)
        if normalised not in wanted:
            continue
        current = installed.get(normalised)
        if current is None or _distribution_preference(dist) > _distribution_preference(
            current
        ):
            installed[normalised] = dist
    return installed


def _license_expression_for(dist: importlib.metadata.Distribution) -> str:
    expression = str(dist.metadata.get("License-Expression") or "").strip()
    if expression:
        return expression
    return str(dist.metadata.get("License") or "").strip()


def _is_copyleft_expression(expression: str) -> bool:
    text = (expression or "").strip()
    if not text:
        return False
    # Prose License fields can be long; only the first line is treated as a
    # classifier. Use token boundaries so words like "agreement" do not match.
    head = text.splitlines()[0].lower()
    return re.search(r"\b(agpl|lgpl|gpl)(?:-\d|\b)", head) is not None


def _collect_distribution_license_files(
    dist: importlib.metadata.Distribution,
) -> tuple[list[dict[str, str]], list[str]]:
    """Copy recoverable license/notice texts from an installed distribution."""
    recovered: list[dict[str, str]] = []
    gaps: list[str] = []
    for relative in dist.files or []:
        relative_text = str(relative).replace("\\", "/")
        if not _looks_like_license_path(relative_text):
            continue
        try:
            source = Path(dist.locate_file(relative))
        except Exception:
            gaps.append(f"unreadable path entry: {relative_text}")
            continue
        if not source.is_file():
            gaps.append(f"missing license path: {relative_text}")
            continue
        try:
            text = source.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            gaps.append(f"could not read {relative_text}: {exc}")
            continue
        if not text.strip():
            gaps.append(f"empty license path: {relative_text}")
            continue
        recovered.append(
            {
                "source": relative_text,
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "text": text if text.endswith("\n") else text + "\n",
            }
        )
    return recovered, gaps


def write_third_party_notices(
    output_dir: Path,
    *,
    requirements_path: Path,
) -> Path:
    """Write an exact frozen-runtime notice/license inventory from installed packages.

    Gaps are recorded to make follow-up review explicit.
    """
    wanted = _expected_runtime_versions(requirements_path)
    installed = _installed_runtime_distributions(wanted)
    missing = sorted(set(wanted) - set(installed))
    if missing:
        raise ValueError(
            "Cannot write third-party notices; locked packages are not installed: "
            + ", ".join(missing)
        )

    root = Path(output_dir)
    licenses_root = root / "licenses"
    if root.exists():
        for path in sorted(root.rglob("*"), reverse=True):
            if path.is_file() or path.is_symlink():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
    licenses_root.mkdir(parents=True, exist_ok=True)

    inventory: list[dict[str, Any]] = []
    review_notes: list[str] = [
        "Downloaded model weights retain their own upstream terms and are not covered here.",
    ]
    for normalised in sorted(installed):
        dist = installed[normalised]
        display_name = str(dist.metadata.get("Name") or normalised)
        version = str(dist.version)
        if version != wanted[normalised]:
            raise ValueError(
                f"Installed {display_name} version {version} does not match "
                f"the locked release version {wanted[normalised]}."
            )
        expression = _license_expression_for(dist)
        recovered, gaps = _collect_distribution_license_files(dist)
        package_dir = licenses_root / f"{normalised}-{version}"
        written: list[dict[str, str]] = []
        if recovered:
            package_dir.mkdir(parents=True, exist_ok=True)
            for index, item in enumerate(recovered, start=1):
                source_name = Path(item["source"]).name or f"license-{index}.txt"
                destination = package_dir / f"{index:02d}-{source_name}"
                destination.write_text(item["text"], encoding="utf-8")
                written.append(
                    {
                        "source": item["source"],
                        "path": destination.relative_to(root).as_posix(),
                        "sha256": item["sha256"],
                    }
                )
        entry = {
            "name": display_name,
            "normalized_name": normalised,
            "version": version,
            "license_expression": expression or None,
            "copyleft": _is_copyleft_expression(expression),
            "license_files": written,
            "gaps": gaps,
        }
        inventory.append(entry)
        if not expression:
            review_notes.append(
                f"{display_name}=={version}: no License-Expression/License metadata recovered."
            )
        if not written:
            review_notes.append(
                f"{display_name}=={version}: no redistributable license/notice text recovered "
                "from the installed package."
            )
        elif entry["copyleft"]:
            recovered_blob = "\n".join(
                Path(root, item["path"]).read_text(encoding="utf-8", errors="replace")
                for item in written
            ).lower()
            if "gnu general public license" not in recovered_blob and "gnu lesser general public license" not in recovered_blob:
                review_notes.append(
                    f"{display_name}=={version}: copyleft metadata present but GPL/LGPL notice "
                    "text could not be confirmed from installed files."
                )
        for gap in gaps:
            review_notes.append(f"{display_name}=={version}: {gap}")

    inventory_path = root / "inventory.json"
    inventory_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generator": "coreenrich.release_integrity.write_third_party_notices",
                "requirements": str(Path(requirements_path).as_posix()),
                "package_count": len(inventory),
                "packages": inventory,
                "review_notes": sorted(set(review_notes)),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    notices_lines = [
        "CoreEnrich third-party notices",
        "==============================",
        "",
        "Generated from the locked runtime dependency inventory installed in the",
        "build environment. This file is an inventory aid; package license texts",
        "live under licenses/.",
        "",
        "Review notes are listed in inventory.json under review_notes.",
        "",
    ]
    for entry in inventory:
        notices_lines.append(
            f"- {entry['name']}=={entry['version']}: "
            f"{entry['license_expression'] or 'license metadata missing'}"
        )
        for item in entry["license_files"]:
            notices_lines.append(f"  license file: {item['path']}")
        for gap in entry["gaps"]:
            notices_lines.append(f"  gap: {gap}")
        if not entry["license_files"]:
            notices_lines.append("  gap: no license/notice text recovered")
    notices_lines.append("")
    (root / "NOTICES.txt").write_text("\n".join(notices_lines), encoding="utf-8")
    return root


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


def repository_root_from(project_root: Path | None = None) -> Path:
    """Return the repository root that contains CoreEnrich/ and .claude/."""
    if project_root is not None:
        root = Path(project_root).resolve()
        if (root / "pyproject.toml").is_file() and (root / "src" / "coreenrich").is_dir():
            return root.parent
        if (root / "CoreEnrich" / "pyproject.toml").is_file():
            return root
        raise ValueError(f"Could not locate CoreEnrich repository root from {root}")
    here = Path(__file__).resolve().parent
    return here.parents[1]


def project_root_from(repository_root: Path | None = None) -> Path:
    """Return the CoreEnrich Python project root."""
    repo = (
        Path(repository_root).resolve()
        if repository_root is not None
        else repository_root_from()
    )
    project = repo / "CoreEnrich"
    if not (project / "pyproject.toml").is_file():
        raise ValueError(f"CoreEnrich project root is missing: {project}")
    return project


def _windows_file_version(version: str) -> str:
    parts = [part for part in str(version).strip().split(".") if part != ""]
    if not parts or any(not part.isdigit() for part in parts):
        raise ValueError(f"Unsupported CoreEnrich version for Windows resources: {version!r}")
    while len(parts) < 4:
        parts.append("0")
    return ".".join(parts[:4])


def _read_pyproject_version(project_root: Path) -> str:
    with (project_root / "pyproject.toml").open("rb") as handle:
        version = str(tomllib.load(handle)["project"]["version"]).strip()
    if not version:
        raise ValueError("pyproject.toml project.version is empty.")
    return version


def _read_module_version(project_root: Path) -> str:
    text = (project_root / "src" / "coreenrich" / "version.py").read_text(encoding="utf-8")
    match = _VERSION_ASSIGN_RE.search(text)
    if match is None:
        raise ValueError("src/coreenrich/version.py does not define __version__.")
    return match.group(1).strip()


def _read_spec_version(project_root: Path) -> str:
    text = (project_root / "build_scripts" / "CoreEnrich.spec").read_text(encoding="utf-8")
    match = _SPEC_APP_VERSION_RE.search(text)
    if match is None:
        raise ValueError("CoreEnrich.spec does not define _APP_VERSION.")
    return match.group(1).strip()


def _read_windows_resource_version(project_root: Path) -> str:
    text = (project_root / "build_scripts" / "file_version_info.txt").read_text(
        encoding="utf-8"
    )
    strings = {match.group(1).strip() for match in _FILE_VERSION_STRING_RE.finditer(text)}
    if len(strings) != 1:
        raise ValueError(
            "file_version_info.txt FileVersion/ProductVersion strings disagree "
            f"or are missing: {sorted(strings)}"
        )
    filevers = _FILEVERS_TUPLE_RE.search(text)
    prodvers = _PRODVERS_TUPLE_RE.search(text)
    if filevers is None or prodvers is None:
        raise ValueError("file_version_info.txt is missing filevers/prodvers tuples.")
    tuple_version = ".".join(filevers.groups())
    if tuple_version != ".".join(prodvers.groups()):
        raise ValueError("file_version_info.txt filevers and prodvers disagree.")
    string_version = next(iter(strings))
    if string_version != tuple_version:
        raise ValueError(
            "file_version_info.txt version strings disagree with filevers/prodvers."
        )
    return string_version


def _read_skill_version(repository_root: Path) -> str:
    text = (repository_root / ".claude" / "skills" / "coreenrich" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    match = _SKILL_VERSION_RE.search(text)
    if match is None:
        raise ValueError("Claude skill SKILL.md is missing metadata.version.")
    return match.group(1).strip()


def tag_for_version(version: str) -> str:
    """Return the immutable release tag name for a project version."""
    text = str(version).strip()
    if not text:
        raise ValueError("Version is empty.")
    return text if text.startswith("v") else f"v{text}"


def version_from_tag(tag: str) -> str:
    """Return the project version encoded by a release tag."""
    text = str(tag).strip()
    if not text.startswith("v") or len(text) < 2:
        raise ValueError(f"Release tag must look like v0.1; got {tag!r}")
    version = text[1:]
    if not version or any(part == "" for part in version.split(".")):
        raise ValueError(f"Release tag encodes an invalid version: {tag!r}")
    return version


def collect_release_versions(
    repository_root: Path | None = None,
) -> dict[str, str]:
    """Read every version source that must agree for a publication build."""
    repo = (
        Path(repository_root).resolve()
        if repository_root is not None
        else repository_root_from()
    )
    project = project_root_from(repo)
    return {
        "pyproject": _read_pyproject_version(project),
        "module": _read_module_version(project),
        "spec": _read_spec_version(project),
        "windows_resource": _read_windows_resource_version(project),
        "skill": _read_skill_version(repo),
    }


def verify_release_versions(
    repository_root: Path | None = None,
    *,
    expected_tag: str | None = None,
    expected_version: str | None = None,
) -> str:
    """Fail closed when VERSION / pyproject / desktop / skill metadata disagree."""
    versions = collect_release_versions(repository_root)
    project_version = versions["pyproject"]
    disagreements = {
        name: value
        for name, value in versions.items()
        if name != "windows_resource" and value != project_version
    }
    expected_windows = _windows_file_version(project_version)
    if versions["windows_resource"] != expected_windows:
        disagreements["windows_resource"] = versions["windows_resource"]
    if disagreements:
        raise ValueError(
            "Release version sources disagree "
            f"(pyproject={project_version!r}, mismatches={disagreements})."
        )
    if expected_version is not None and expected_version != project_version:
        raise ValueError(
            f"Expected version {expected_version!r} but sources report {project_version!r}."
        )
    if expected_tag is not None:
        wanted = version_from_tag(expected_tag)
        if wanted != project_version:
            raise ValueError(
                f"Release tag {expected_tag!r} does not match project version "
                f"{project_version!r}."
            )
        if tag_for_version(project_version) != expected_tag.strip():
            raise ValueError(
                f"Release tag {expected_tag!r} is not the canonical tag "
                f"{tag_for_version(project_version)!r}."
            )
    return project_version


def write_release_source_metadata(
    output_path: Path,
    *,
    commit_sha: str,
    tag: str,
    version: str | None = None,
) -> Path:
    """Embed the immutable source commit/tag used to build a release archive."""
    sha = str(commit_sha).strip().lower()
    if not _COMMIT_SHA_RE.fullmatch(sha):
        raise ValueError("Release source commit SHA must be a 40-character hex digest.")
    release_tag = str(tag).strip()
    project_version = (
        str(version).strip() if version is not None else version_from_tag(release_tag)
    )
    if tag_for_version(project_version) != release_tag:
        raise ValueError(
            f"Release tag {release_tag!r} does not match version {project_version!r}."
        )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "commit_sha": sha,
        "tag": release_tag,
        "version": project_version,
    }
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target


def verify_release_source_metadata(
    metadata_path: Path,
    *,
    expected_commit_sha: str | None = None,
    expected_tag: str | None = None,
    expected_version: str | None = None,
) -> dict[str, str]:
    """Verify the immutable source binding embedded in a release archive."""
    target = Path(metadata_path)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read release source metadata {target}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError(f"Unsupported release source metadata schema: {target}")
    commit_sha = str(payload.get("commit_sha") or "").strip().lower()
    tag = str(payload.get("tag") or "").strip()
    version = str(payload.get("version") or "").strip()
    if not _COMMIT_SHA_RE.fullmatch(commit_sha):
        raise ValueError(f"Release source metadata has an invalid commit SHA: {target}")
    if not tag or not version:
        raise ValueError(f"Release source metadata is missing tag/version: {target}")
    if tag_for_version(version) != tag:
        raise ValueError(
            f"Release source metadata tag/version disagree: tag={tag!r} version={version!r}"
        )
    if expected_commit_sha is not None and commit_sha != expected_commit_sha.strip().lower():
        raise ValueError(
            f"Release source SHA mismatch: expected {expected_commit_sha}, got {commit_sha}"
        )
    if expected_tag is not None and tag != expected_tag.strip():
        raise ValueError(
            f"Release source tag mismatch: expected {expected_tag}, got {tag}"
        )
    if expected_version is not None and version != expected_version.strip():
        raise ValueError(
            f"Release source version mismatch: expected {expected_version}, got {version}"
        )
    return {"commit_sha": commit_sha, "tag": tag, "version": version}


def _require_relative_file(root: Path, relative: str) -> Path:
    path = root / relative
    if not path.is_file():
        raise ValueError(f"Release archive is missing required file: {relative}")
    return path


def _require_relative_dir(root: Path, relative: str) -> Path:
    path = root / relative
    if not path.is_dir():
        raise ValueError(f"Release archive is missing required directory: {relative}")
    return path


def _find_release_metadata_file(root: Path, filename: str) -> Path:
    preferred = root / RELEASE_METADATA_DIR / filename
    if preferred.is_file():
        return preferred
    legacy = root / filename
    if legacy.is_file():
        return legacy
    raise ValueError(
        "Release archive is missing required file: "
        f"{RELEASE_METADATA_DIR}/{filename} (or legacy {filename})"
    )


def _find_release_metadata_dir(root: Path, dirname: str) -> Path:
    preferred = root / RELEASE_METADATA_DIR / dirname
    if preferred.is_dir():
        return preferred
    legacy = root / dirname
    if legacy.is_dir():
        return legacy
    raise ValueError(
        "Release archive is missing required directory: "
        f"{RELEASE_METADATA_DIR}/{dirname} (or legacy {dirname})"
    )


def _verify_archive_common(root: Path) -> None:
    manifest = _find_release_metadata_file(root, MANIFEST_NAME)
    verify_release_manifest(root, manifest)
    _find_release_metadata_file(root, SBOM_NAME)
    _require_relative_file(root, "RELEASE.md")
    _require_relative_file(root, "THIRD-PARTY.md")
    notices = _find_release_metadata_dir(root, "third_party_notices")
    for relative in (
        "NOTICES.txt",
        "inventory.json",
    ):
        _require_relative_file(notices, relative)


def _verify_windows_archive_tree(root: Path) -> None:
    _verify_archive_common(root)
    _require_relative_file(root, "CoreEnrich/CoreEnrich.exe")
    # Icons/version resources are compiled into the PE; the shipped tree must
    # still retain the Windows product layout and notice bundle.
    if any(path.suffix.lower() == ".app" for path in root.iterdir()):
        raise ValueError("Windows archive unexpectedly contains a macOS .app bundle.")


def _verify_macos_archive_tree(root: Path) -> None:
    _verify_archive_common(root)
    app = _require_relative_dir(root, "CoreEnrich.app")
    _require_relative_file(app, "Contents/MacOS/CoreEnrich")
    info_plist = _require_relative_file(app, "Contents/Info.plist")
    try:
        import plistlib
    except ImportError as exc:  # pragma: no cover - stdlib
        raise ValueError("plistlib is required to verify macOS archives.") from exc
    with info_plist.open("rb") as handle:
        info = plistlib.load(handle)
    short_version = str(info.get("CFBundleShortVersionString") or "").strip()
    bundle_version = str(info.get("CFBundleVersion") or "").strip()
    bundle_id = str(info.get("CFBundleIdentifier") or "").strip()
    if short_version != bundle_version:
        raise ValueError(
            "macOS Info.plist CFBundleShortVersionString/CFBundleVersion disagree."
        )
    if bundle_id != "org.gsea-msigdb.coreenrich":
        raise ValueError(f"macOS bundle identifier is incorrect: {bundle_id!r}")
    source = root / RELEASE_METADATA_DIR / SOURCE_METADATA_NAME
    if not source.is_file():
        source = root / SOURCE_METADATA_NAME
    if source.is_file():
        metadata = verify_release_source_metadata(source)
        if metadata["version"] != short_version:
            raise ValueError(
                "macOS Info.plist version does not match release-source.json."
            )


def _extract_release_archive(archive: Path, destination: Path) -> None:
    archive = Path(archive)
    destination.mkdir(parents=True, exist_ok=True)
    suffix = "".join(archive.suffixes).lower()
    if suffix.endswith(".zip"):
        import zipfile

        with zipfile.ZipFile(archive) as handle:
            handle.extractall(destination)
        return
    if suffix.endswith(".tar.gz") or suffix.endswith(".tgz"):
        import tarfile

        with tarfile.open(archive, "r:*") as handle:
            try:
                handle.extractall(destination, filter="data")
            except TypeError:
                handle.extractall(destination)
        return
    raise ValueError(f"Unsupported release archive type: {archive}")


def verify_release_archive(
    archive: Path,
    *,
    platform_name: str,
    destination: Path | None = None,
    expected_digest: str | None = None,
    expected_commit_sha: str | None = None,
    expected_tag: str | None = None,
    expected_version: str | None = None,
) -> Path:
    """Extract and verify a completed Windows/macOS publication archive."""
    archive_path = Path(archive)
    if not archive_path.is_file():
        raise ValueError(f"Release archive does not exist: {archive_path}")
    if expected_digest is not None:
        verify_file_digest(archive_path, expected_digest)
    digest_sidecar = Path(str(archive_path) + ".sha256")
    if digest_sidecar.is_file():
        sidecar_text = digest_sidecar.read_text(encoding="utf-8").strip().split()
        if not sidecar_text:
            raise ValueError(f"Empty archive digest sidecar: {digest_sidecar}")
        verify_file_digest(archive_path, sidecar_text[0])

    platform_key = str(platform_name).strip().lower()
    if platform_key not in {"windows", "macos"}:
        raise ValueError(f"Unsupported archive platform: {platform_name!r}")

    owns_destination = destination is None
    extract_root = (
        Path(destination).resolve()
        if destination is not None
        else Path(tempfile.mkdtemp(prefix=f"coreenrich-{platform_key}-archive-"))
    )
    try:
        if extract_root.exists() and any(extract_root.iterdir()):
            raise ValueError(f"Archive extract destination is not empty: {extract_root}")
        _extract_release_archive(archive_path, extract_root)
        if platform_key == "windows":
            _verify_windows_archive_tree(extract_root)
        else:
            _verify_macos_archive_tree(extract_root)
        source_path = extract_root / RELEASE_METADATA_DIR / SOURCE_METADATA_NAME
        if not source_path.is_file():
            source_path = extract_root / SOURCE_METADATA_NAME
        if (
            expected_commit_sha is not None
            or expected_tag is not None
            or expected_version is not None
            or source_path.is_file()
        ):
            if not source_path.is_file():
                raise ValueError(
                    f"Release archive is missing {SOURCE_METADATA_NAME}; "
                    "publication builds must embed the immutable source SHA."
                )
            verify_release_source_metadata(
                source_path,
                expected_commit_sha=expected_commit_sha,
                expected_tag=expected_tag,
                expected_version=expected_version,
            )
        return extract_root
    except Exception:
        if owns_destination:
            import shutil

            shutil.rmtree(extract_root, ignore_errors=True)
        raise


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
    if argument == "--lea-smoke-download-worker":
        # Exercise the real frozen download-worker branch in a no-network mode.
        command = [str(exe), "--lea-download-model", "--smoke-stdio"]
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
    """Run packaged backend, I/O, and download-worker protocol smokes."""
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

    download_worker = run("--lea-smoke-download-worker")
    download_output = (
        f"{download_worker.stdout or ''}{download_worker.stderr or ''}"
    )
    if download_worker.returncode != 0:
        raise RuntimeError(
            f"Frozen download-worker smoke failed (exit {download_worker.returncode}). "
            f"Output:\n{download_output}"
        )
    protocol_ok = False
    for line in str(download_worker.stdout or "").splitlines():
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(payload, dict)
            and payload.get("event") == "smoke"
            and payload.get("protocol") == 1
            and payload.get("marker") == "DOWNLOAD_WORKER_STDOUT_OK=1"
        ):
            protocol_ok = True
            break
    if not protocol_ok:
        raise RuntimeError(
            "Frozen download-worker JSON protocol marker missing. "
            f"Output:\n{download_output}"
        )
    if "DOWNLOAD_WORKER_STDERR_OK=1" not in (download_worker.stderr or ""):
        raise RuntimeError(
            "Frozen download-worker stderr marker missing. "
            f"Output:\n{download_output}"
        )
    return f"{llama_output}{io_output}{download_output}"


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
    vulkan.add_argument(
        "--committed-only",
        action="store_true",
        help="Refuse mutable env overrides; use release_pins.json only",
    )

    versions = sub.add_parser(
        "verify-versions",
        help="Fail when VERSION / pyproject / desktop / skill metadata disagree",
    )
    versions.add_argument("--repository-root", default="")
    versions.add_argument("--expected-tag", default="")
    versions.add_argument("--expected-version", default="")

    source_write = sub.add_parser(
        "write-source-metadata",
        help="Embed the immutable release commit/tag into an archive tree",
    )
    source_write.add_argument("--out", required=True)
    source_write.add_argument("--commit-sha", required=True)
    source_write.add_argument("--tag", required=True)
    source_write.add_argument("--version", default="")

    source_verify = sub.add_parser(
        "verify-source-metadata",
        help="Verify embedded release commit/tag metadata",
    )
    source_verify.add_argument("--metadata", required=True)
    source_verify.add_argument("--expected-commit-sha", default="")
    source_verify.add_argument("--expected-tag", default="")
    source_verify.add_argument("--expected-version", default="")

    archive_verify = sub.add_parser(
        "verify-archive",
        help="Extract and verify a completed Windows/macOS release archive",
    )
    archive_verify.add_argument("--archive", required=True)
    archive_verify.add_argument("--platform", required=True, choices=("windows", "macos"))
    archive_verify.add_argument("--destination", default="")
    archive_verify.add_argument("--expected-digest", default="")
    archive_verify.add_argument("--expected-commit-sha", default="")
    archive_verify.add_argument("--expected-tag", default="")
    archive_verify.add_argument("--expected-version", default="")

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

    notices = sub.add_parser(
        "write-notices",
        help="Write the frozen third-party notice/license inventory bundle",
    )
    notices.add_argument("--out", required=True)
    notices.add_argument("--requirements", required=True)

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

    lock_refresh = sub.add_parser(
        "refresh-lock-metadata", help="Regenerate uv.lock and all release lock exports"
    )
    lock_refresh.add_argument("--project-root", required=True)
    lock_refresh.add_argument("--metadata", required=True)
    lock_refresh.add_argument("--uv", required=True)

    args = parser.parse_args(argv)
    if args.command == "verify-file":
        verify_file_digest(Path(args.path), args.sha256)
        return 0
    if args.command == "verify-python-asset":
        asset = pinned_python_asset(args.triple)
        verify_file_digest(Path(args.path), asset["sha256"])
        return 0
    if args.command == "require-vulkan-pin":
        require_vulkan_download_pin(
            args.url,
            args.sha256,
            committed_only=bool(args.committed_only),
        )
        return 0
    if args.command == "verify-versions":
        verify_release_versions(
            Path(args.repository_root) if args.repository_root else None,
            expected_tag=args.expected_tag or None,
            expected_version=args.expected_version or None,
        )
        return 0
    if args.command == "write-source-metadata":
        write_release_source_metadata(
            Path(args.out),
            commit_sha=args.commit_sha,
            tag=args.tag,
            version=args.version or None,
        )
        return 0
    if args.command == "verify-source-metadata":
        verify_release_source_metadata(
            Path(args.metadata),
            expected_commit_sha=args.expected_commit_sha or None,
            expected_tag=args.expected_tag or None,
            expected_version=args.expected_version or None,
        )
        return 0
    if args.command == "verify-archive":
        verify_release_archive(
            Path(args.archive),
            platform_name=args.platform,
            destination=Path(args.destination) if args.destination else None,
            expected_digest=args.expected_digest or None,
            expected_commit_sha=args.expected_commit_sha or None,
            expected_tag=args.expected_tag or None,
            expected_version=args.expected_version or None,
        )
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
    if args.command == "write-notices":
        write_third_party_notices(
            Path(args.out),
            requirements_path=Path(args.requirements),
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
    if args.command == "refresh-lock-metadata":
        refresh_release_locks(
            Path(args.project_root),
            args.uv,
            Path(args.metadata),
        )
        return 0
    parser.error(f"Unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(_cli())
