"""Download hash-locked macOS wheels, build llama-cpp-python per arch, merge to universal2."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from packaging.tags import Tag
from packaging.utils import parse_wheel_filename
from release_integrity import load_release_pins, verify_file_digest

LLAMA_PKG = "llama-cpp-python"
PLATFORMS_X86 = ("macosx_13_0_x86_64",)
PLATFORMS_ARM = ("macosx_13_0_arm64",)
MACOSX_DEPLOYMENT_TARGET = "13.0"
HOMEBREW_PREFIX = "/opt/homebrew"


@dataclass(frozen=True)
class Config:
    venv_python: Path
    arm_python: Path
    x86_python: Path
    downloads: Path
    requirements_lock: Path
    llama_version: str
    llama_filename: str
    llama_url: str
    llama_sha256: str
    sdkroot: str = ""

    @property
    def w_arm(self) -> Path:
        return self.downloads / "w_arm"

    @property
    def w_x86(self) -> Path:
        return self.downloads / "w_x86"

    @property
    def w_fat(self) -> Path:
        return self.downloads / "w_fat"


def pkg_key(name: str) -> str:
    return name.lower().replace("_", "-")


def parse_wheel(path: Path) -> tuple[str, str, frozenset[Tag]]:
    name, version, _build, tags = parse_wheel_filename(path.name)
    return str(name), str(version), tags


def is_portable_wheel(tags: frozenset[Tag]) -> bool:
    return any(tag.platform == "any" or "universal2" in tag.platform for tag in tags)


def platform_args(platforms: Iterable[str]) -> list[str]:
    args: list[str] = []
    for platform in platforms:
        args.extend(["--platform", platform])
    return args


def find_wheel(directory: Path, package: str, version: str) -> Path | None:
    target = pkg_key(package)
    for whl in directory.glob("*.whl"):
        name, ver, _tags = parse_wheel(whl)
        if pkg_key(name) == target and ver == version:
            return whl
    return None


def require_wheel(directory: Path, package: str, version: str) -> Path:
    found = find_wheel(directory, package, version)
    if found is not None:
        return found
    names = sorted(path.name for path in directory.glob("*.whl"))
    raise SystemExit(
        f"ERROR: {package}=={version} wheel missing in {directory}. "
        f"Have: {names or ['<none>']}."
    )


def run_pip(python: Path, *args: str, env: dict[str, str] | None = None) -> None:
    subprocess.run([str(python), "-m", "pip", *args], check=True, env=env)


def _is_homebrew(path: str) -> bool:
    normalized = path.replace("\\", "/").rstrip("/")
    return normalized == HOMEBREW_PREFIX or normalized.startswith(HOMEBREW_PREFIX + "/")


def _without_homebrew(env: dict[str, str]) -> dict[str, str]:
    cleaned = dict(env)
    for key in ("PATH", "PKG_CONFIG_PATH", "CMAKE_PREFIX_PATH"):
        value = cleaned.get(key)
        if not value:
            continue
        kept = [part for part in value.split(os.pathsep) if part and not _is_homebrew(part)]
        if kept:
            cleaned[key] = os.pathsep.join(kept)
        else:
            cleaned.pop(key, None)
    cleaned.pop("OPENSSL_ROOT_DIR", None)
    cleaned.pop("OPENSSL_DIR", None)
    return cleaned


class Universal2WheelBuilder:
    def __init__(self, config: Config) -> None:
        self.config = config

    def build(self) -> None:
        if not self.config.requirements_lock.is_file():
            raise SystemExit(
                f"ERROR: Runtime lock file is missing: {self.config.requirements_lock}"
            )
        self._prepare_directories()
        print("Downloading hash-locked arm64 runtime wheels...")
        self._download_wheels(self.config.arm_python, self.config.w_arm, PLATFORMS_ARM)
        print("Downloading hash-locked x86_64 runtime wheels...")
        self._download_wheels(self.config.x86_python, self.config.w_x86, PLATFORMS_X86)
        self._build_llama(self.config.arm_python, self.config.w_arm, "arm64")
        self._build_llama(self.config.x86_python, self.config.w_x86, "x86_64")
        print("Merging native wheels into universal2...")
        self._emit_fat_wheels()
        self._verify_completeness()
        self._install_fat_wheels()

    def _prepare_directories(self) -> None:
        for directory in (self.config.w_x86, self.config.w_arm, self.config.w_fat):
            shutil.rmtree(directory, ignore_errors=True)
            directory.mkdir(parents=True)

    def _download_wheels(
        self, python: Path, dest: Path, platforms: Iterable[str]
    ) -> None:
        run_pip(
            python,
            "download",
            "-r",
            str(self.config.requirements_lock),
            "--require-hashes",
            "--only-binary=:all:",
            "--no-cache-dir",
            "-d",
            str(dest),
            "--implementation",
            "cp",
            "--python-version",
            "311",
            "--abi",
            "cp311",
            *platform_args(platforms),
        )

    def _verified_llama_sdist(self) -> Path:
        target = self.config.downloads / self.config.llama_filename
        if not target.is_file():
            partial = target.with_suffix(target.suffix + ".part")
            partial.unlink(missing_ok=True)
            print(f"Downloading pinned {LLAMA_PKG} source archive...")
            with urllib.request.urlopen(self.config.llama_url, timeout=120) as response:
                with partial.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
            os.replace(partial, target)
        verify_file_digest(target, self.config.llama_sha256)
        return target

    def _llama_build_env(self, architecture: str) -> dict[str, str]:
        env = os.environ.copy()
        env["FORCE_CMAKE"] = "1"
        env["MACOSX_DEPLOYMENT_TARGET"] = MACOSX_DEPLOYMENT_TARGET
        cmake_args = [
            f"-DCMAKE_OSX_ARCHITECTURES={architecture}",
            f"-DCMAKE_OSX_SYSROOT={self.config.sdkroot}",
            "-DGGML_METAL=ON",
            "-DGGML_NATIVE=OFF",
            "-DLLAMA_OPENSSL=OFF",
            "-DCMAKE_DISABLE_FIND_PACKAGE_OpenSSL=ON",
        ]
        if architecture == "x86_64":
            # GitHub's arm64 runners expose Homebrew OpenSSL; x86_64 must not link it.
            cmake_args.append(f"-DCMAKE_IGNORE_PREFIX_PATH={HOMEBREW_PREFIX}")
            env = _without_homebrew(env)
        env["CMAKE_ARGS"] = " ".join(cmake_args)
        return env

    def _build_llama(self, python: Path, dest: Path, architecture: str) -> None:
        source = self._verified_llama_sdist()
        print(f"Building pinned {LLAMA_PKG} {self.config.llama_version} for {architecture}...")
        run_pip(
            python,
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--no-cache-dir",
            "-w",
            str(dest),
            str(source),
            env=self._llama_build_env(architecture),
        )
        wheel = require_wheel(dest, LLAMA_PKG, self.config.llama_version)
        _name, _version, tags = parse_wheel(wheel)
        if not any(architecture in tag.platform for tag in tags):
            raise SystemExit(f"ERROR: {wheel.name} is not a {architecture} wheel.")

    def _emit_fat_wheels(self) -> None:
        for arm_wheel in sorted(self.config.w_arm.glob("*.whl"), key=lambda path: path.name):
            name, version, tags = parse_wheel(arm_wheel)
            if is_portable_wheel(tags):
                shutil.copy2(arm_wheel, self.config.w_fat / arm_wheel.name)
                continue
            x86_wheel = require_wheel(self.config.w_x86, name, version)
            self._merge_wheels(x86_wheel, arm_wheel)

    def _merge_wheels(self, x86_wheel: Path, arm_wheel: Path) -> None:
        _name_x, ver_x, _ = parse_wheel(x86_wheel)
        _name_a, ver_a, _ = parse_wheel(arm_wheel)
        if ver_x != ver_a:
            raise SystemExit(f"Version mismatch: {x86_wheel.name} vs {arm_wheel.name}")
        env = os.environ.copy()
        env["MACOSX_DEPLOYMENT_TARGET"] = MACOSX_DEPLOYMENT_TARGET
        subprocess.run(
            [
                str(self.config.venv_python),
                "-m",
                "delocate.cmd.delocate_merge",
                str(x86_wheel),
                str(arm_wheel),
                "-w",
                str(self.config.w_fat),
            ],
            check=True,
            env=env,
        )

    def _verify_completeness(self) -> None:
        expected = {pkg_key(parse_wheel(whl)[0]) for whl in self.config.w_arm.glob("*.whl")}
        actual = {pkg_key(parse_wheel(whl)[0]) for whl in self.config.w_fat.glob("*.whl")}
        missing = sorted(expected - actual)
        if missing:
            raise SystemExit(
                "ERROR: Universal wheel set is incomplete. Missing packages: "
                + ", ".join(missing)
            )

    def _install_fat_wheels(self) -> None:
        by_pkg: dict[str, tuple[Path, str]] = {}
        for whl in sorted(self.config.w_fat.glob("*.whl"), key=lambda path: path.name):
            name, version, _tags = parse_wheel(whl)
            key = pkg_key(name)
            previous = by_pkg.get(key)
            if previous and previous[1] != version:
                raise SystemExit(
                    f"ERROR: Conflicting wheels for {key}: {previous[0].name} vs {whl.name}"
                )
            by_pkg[key] = (whl, version)
        wheels = [entry[0] for entry in by_pkg.values()]
        if not wheels:
            raise SystemExit("ERROR: No wheels to install.")
        run_pip(
            self.config.venv_python,
            "install",
            "--no-deps",
            "--force-reinstall",
            *[str(whl) for whl in wheels],
        )


def parse_args(argv: list[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(
        description="Build universal2 wheels for macOS release builds.",
    )
    parser.add_argument("--venv-python", type=Path, required=True)
    parser.add_argument("--arm-python", type=Path, required=True)
    parser.add_argument("--x86-python", type=Path, required=True)
    parser.add_argument("--downloads", type=Path, required=True)
    parser.add_argument("--requirements-lock", type=Path, required=True)
    parser.add_argument("--pins", type=Path, required=True)
    args = parser.parse_args(argv)
    pins = load_release_pins(args.pins)
    llama = pins.get("llama_cpp_python")
    required_pin_fields = ("version", "filename", "url", "sha256")
    if not isinstance(llama, dict) or not all(llama.get(key) for key in required_pin_fields):
        parser.error("release pins contain no complete llama_cpp_python source pin")
    return Config(
        venv_python=args.venv_python.resolve(),
        arm_python=args.arm_python.resolve(),
        x86_python=args.x86_python.resolve(),
        downloads=args.downloads.resolve(),
        requirements_lock=args.requirements_lock.resolve(),
        llama_version=str(llama["version"]),
        llama_filename=str(llama["filename"]),
        llama_url=str(llama["url"]),
        llama_sha256=str(llama["sha256"]),
        sdkroot=os.environ.get("SDKROOT") or "",
    )


def main(argv: list[str] | None = None) -> int:
    Universal2WheelBuilder(parse_args(argv)).build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
