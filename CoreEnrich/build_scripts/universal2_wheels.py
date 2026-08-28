"""Build universal2 Python wheels for macOS release builds.

Resolves dependencies on arm64, acquires matching x86_64 wheels (download or
source build), merges native wheels with delocate, and installs into the
release virtualenv.
"""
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
DEFAULT_PLATFORMS_X86 = ("macosx_13_0_x86_64",)
DEFAULT_PLATFORMS_ARM = ("macosx_13_0_arm64",)
# Apple Silicon Homebrew dylibs are arm64-only; x86_64 must not link them.
APPLE_SILICON_HOMEBREW_PREFIX = "/opt/homebrew"
_HOMEBREW_SEARCH_ENV_VARS = (
    "PATH",
    "PKG_CONFIG_PATH",
    "CMAKE_PREFIX_PATH",
    "CMAKE_LIBRARY_PATH",
    "CMAKE_INCLUDE_PATH",
    "CPATH",
    "C_INCLUDE_PATH",
    "CPLUS_INCLUDE_PATH",
    "LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "DYLD_FALLBACK_LIBRARY_PATH",
)


@dataclass(frozen=True)
class Config:
    project_root: Path
    venv_python: Path
    arm_python: Path
    x86_python: Path
    downloads: Path
    requirements_lock: Path
    llama_version: str
    llama_filename: str
    llama_url: str
    llama_sha256: str
    platforms_x86: tuple[str, ...] = DEFAULT_PLATFORMS_X86
    platforms_arm: tuple[str, ...] = DEFAULT_PLATFORMS_ARM
    sdkroot: str | None = None
    macosx_deployment_target: str = "13.0"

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
    return name, version, tags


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


def run_pip(python: Path, *args: str, env: dict[str, str] | None = None) -> None:
    subprocess.run([str(python), "-m", "pip", *args], check=True, env=env)


class Universal2WheelBuilder:
    def __init__(self, config: Config) -> None:
        self.config = config
        self._skip_merge: set[str] = {LLAMA_PKG}

    def build(self) -> None:
        self._prepare_directories()
        self._ensure_arch_python(self.config.arm_python, "arm64")
        self._ensure_arch_python(self.config.x86_python, "x86_64")

        print("Downloading hash-locked arm64 runtime wheels...")
        self._download_arm_wheels(self.config.requirements_lock)
        self._build_llama_arm()
        self._download_x86_wheels(self.config.requirements_lock)

        self._build_llama_x86()

        print("Ensuring x86_64 wheels for each native arm64 dependency...")
        for arm_wheel in sorted(self.config.w_arm.glob("*.whl"), key=lambda p: p.name):
            name, version, tags = parse_wheel(arm_wheel)
            if pkg_key(name) in self._skip_merge:
                continue
            if is_portable_wheel(tags):
                shutil.copy2(arm_wheel, self.config.w_fat / arm_wheel.name)
                continue
            x86_wheel = self._acquire_x86_wheel(name, version)
            self._merge_wheel_pair(x86_wheel, arm_wheel)

        self._merge_llama()
        self._verify_completeness()
        self._install_fat_wheels()

    def _prepare_directories(self) -> None:
        for directory in (self.config.w_x86, self.config.w_arm, self.config.w_fat):
            shutil.rmtree(directory, ignore_errors=True)
            directory.mkdir(parents=True)

    def _download_arm_wheels(self, requirements: Path) -> None:
        if not requirements.is_file():
            raise SystemExit(f"ERROR: Runtime lock file is missing: {requirements}")
        run_pip(
            self.config.arm_python,
            "download",
            "-r",
            str(requirements),
            "--require-hashes",
            "--only-binary=:all:",
            "--no-cache-dir",
            "-d",
            str(self.config.w_arm),
            "--implementation",
            "cp",
            "--python-version",
            "311",
            "--abi",
            "cp311",
            *platform_args(self.config.platforms_arm),
        )

    def _download_x86_wheels(self, requirements: Path) -> None:
        run_pip(
            self.config.x86_python,
            "download",
            "-r",
            str(requirements),
            "--require-hashes",
            "--only-binary=:all:",
            "--no-cache-dir",
            "-d",
            str(self.config.w_x86),
            "--implementation",
            "cp",
            "--python-version",
            "311",
            "--abi",
            "cp311",
            *platform_args(self.config.platforms_x86),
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

    @staticmethod
    def _is_apple_silicon_homebrew_path(path: str) -> bool:
        normalized = path.replace("\\", "/").rstrip("/")
        prefix = APPLE_SILICON_HOMEBREW_PREFIX
        return normalized == prefix or normalized.startswith(prefix + "/")

    @classmethod
    def _without_homebrew_host_libs(cls, env: dict[str, str]) -> dict[str, str]:
        """Keep the Intel llama.cpp slice from linking Apple Silicon Homebrew libs."""
        cleaned = dict(env)
        for key in _HOMEBREW_SEARCH_ENV_VARS:
            value = cleaned.get(key)
            if not value:
                continue
            kept = [
                part
                for part in value.split(os.pathsep)
                if part and not cls._is_apple_silicon_homebrew_path(part)
            ]
            if kept:
                cleaned[key] = os.pathsep.join(kept)
            else:
                cleaned.pop(key, None)
        cleaned.pop("OPENSSL_ROOT_DIR", None)
        cleaned.pop("OPENSSL_DIR", None)
        return cleaned

    def _llama_build_env(self, architecture: str) -> dict[str, str]:
        env = os.environ.copy()
        env["FORCE_CMAKE"] = "1"
        sdkroot = self.config.sdkroot or ""
        # llama.cpp auto-links OpenSSL when found. That pulls arm64 Homebrew
        # libssl into the x86_64 slice on GitHub's macOS runners.
        cmake_args = [
            f"-DCMAKE_OSX_ARCHITECTURES={architecture}",
            f"-DCMAKE_OSX_SYSROOT={sdkroot}",
            "-DGGML_METAL=ON",
            "-DGGML_NATIVE=OFF",
            "-DLLAMA_OPENSSL=OFF",
            "-DCMAKE_DISABLE_FIND_PACKAGE_OpenSSL=ON",
        ]
        if architecture == "x86_64":
            cmake_args.append(
                f"-DCMAKE_IGNORE_PREFIX_PATH={APPLE_SILICON_HOMEBREW_PREFIX}"
            )
            env = self._without_homebrew_host_libs(env)
        env["CMAKE_ARGS"] = " ".join(cmake_args)
        env.setdefault("MACOSX_DEPLOYMENT_TARGET", self.config.macosx_deployment_target)
        return env

    def _build_llama_arm(self) -> None:
        source = self._verified_llama_sdist()
        print(
            f"Building pinned {LLAMA_PKG} {self.config.llama_version} for arm64..."
        )
        run_pip(
            self.config.arm_python,
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--no-cache-dir",
            "-w",
            str(self.config.w_arm),
            str(source),
            env=self._llama_build_env("arm64"),
        )

    @staticmethod
    def _ensure_arch_python(python: Path, architecture: str) -> None:
        if not python.exists():
            raise SystemExit(
                f"ERROR: {architecture} Python not found at {python}"
            )
        if subprocess.run([str(python), "-c", "pass"]).returncode:
            raise SystemExit(
                f"ERROR: Cannot run {architecture} Python required for "
                "the universal2 build. Install Rosetta when building the "
                "x86_64 slice on Apple Silicon."
            )

    def _acquire_x86_wheel(self, name: str, version: str) -> Path:
        existing = find_wheel(self.config.w_x86, name, version)
        if existing:
            return existing

        raise SystemExit(
            "ERROR: The hash-locked runtime export did not provide an x86_64 "
            f"wheel for {name}=={version}; refusing an unhashed source fallback."
        )

    def _build_llama_x86(self) -> None:
        source = self._verified_llama_sdist()
        print(
            f"Building pinned {LLAMA_PKG} {self.config.llama_version} for x86_64..."
        )
        run_pip(
            self.config.x86_python,
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--no-cache-dir",
            "-w",
            str(self.config.w_x86),
            str(source),
            env=self._llama_build_env("x86_64"),
        )

    def _find_llama_wheel(
        self, directory: Path, required_architecture: str
    ) -> Path | None:
        wheels = sorted(
            whl
            for whl in directory.glob("llama_cpp_python-*.whl")
            if "none-any" not in whl.name
        )
        for wheel in wheels:
            _name, version, tags = parse_wheel(wheel)
            if version != self.config.llama_version:
                continue
            if any(
                "universal2" in tag.platform
                or required_architecture in tag.platform
                for tag in tags
            ):
                return wheel
        return None

    def _merge_wheel_pair(self, x86_wheel: Path, arm_wheel: Path) -> None:
        _name_x, ver_x, _ = parse_wheel(x86_wheel)
        _name_a, ver_a, _ = parse_wheel(arm_wheel)
        if ver_x != ver_a:
            raise SystemExit(f"Version mismatch: {x86_wheel.name} vs {arm_wheel.name}")

        if (
            "universal2" in x86_wheel.name
            or "universal2" in arm_wheel.name
            or x86_wheel.name == arm_wheel.name
        ):
            source = arm_wheel if "universal2" in arm_wheel.name else x86_wheel
            shutil.copy2(source, self.config.w_fat / source.name)
            return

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
        )

    def _merge_llama(self) -> None:
        llama_x86 = self._find_llama_wheel(self.config.w_x86, "x86_64")
        llama_arm = self._find_llama_wheel(self.config.w_arm, "arm64")
        if llama_x86 is None or llama_arm is None:
            raise SystemExit("ERROR: llama-cpp-python x86_64/arm64 wheels missing.")
        for wheel in (llama_x86, llama_arm):
            _name, version, _tags = parse_wheel(wheel)
            if version != self.config.llama_version:
                raise SystemExit(
                    f"ERROR: Expected {LLAMA_PKG} {self.config.llama_version}, "
                    f"got {wheel.name}."
                )
        print(f"Merging llama-cpp-python: {llama_x86.name} + {llama_arm.name}")
        self._merge_wheel_pair(llama_x86, llama_arm)

    def _verify_completeness(self) -> None:
        expected = {
            pkg_key(parse_wheel(whl)[0])
            for whl in self.config.w_arm.glob("*.whl")
        }
        actual = {
            pkg_key(parse_wheel(whl)[0])
            for whl in self.config.w_fat.glob("*.whl")
        }
        missing = sorted(expected - actual)
        if missing:
            raise SystemExit(
                "ERROR: Universal wheel set is incomplete. Missing packages: "
                + ", ".join(missing)
            )

    def _install_fat_wheels(self) -> None:
        by_pkg: dict[str, tuple[Path, str]] = {}
        for whl in sorted(self.config.w_fat.glob("*.whl"), key=lambda p: p.name):
            name, version, _tags = parse_wheel(whl)
            key = pkg_key(name)
            previous = by_pkg.get(key)
            if previous and previous[1] != version:
                raise SystemExit(
                    f"ERROR: Conflicting wheels for {key}: "
                    f"{previous[0].name} vs {whl.name}"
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
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--venv-python", type=Path, required=True)
    parser.add_argument("--arm-python", type=Path, required=True)
    parser.add_argument("--x86-python", type=Path, required=True)
    parser.add_argument("--downloads", type=Path, required=True)
    parser.add_argument("--requirements-lock", type=Path, required=True)
    parser.add_argument("--pins", type=Path, required=True)
    parser.add_argument("--sdkroot", default=os.environ.get("SDKROOT"))
    parser.add_argument(
        "--platforms-x86",
        nargs="+",
        default=list(DEFAULT_PLATFORMS_X86),
    )
    parser.add_argument(
        "--platforms-arm",
        nargs="+",
        default=list(DEFAULT_PLATFORMS_ARM),
    )
    parser.add_argument(
        "--macosx-deployment-target",
        default="13.0",
    )
    args = parser.parse_args(argv)
    pins = load_release_pins(args.pins)
    llama = pins.get("llama_cpp_python") or {}
    required_pin_fields = ("version", "filename", "url", "sha256")
    if not isinstance(llama, dict) or not all(llama.get(key) for key in required_pin_fields):
        parser.error("release pins contain no complete llama_cpp_python source pin")
    return Config(
        project_root=args.project_root.resolve(),
        venv_python=args.venv_python.resolve(),
        arm_python=args.arm_python.resolve(),
        x86_python=args.x86_python.resolve(),
        downloads=args.downloads.resolve(),
        requirements_lock=args.requirements_lock.resolve(),
        llama_version=str(llama["version"]),
        llama_filename=str(llama["filename"]),
        llama_url=str(llama["url"]),
        llama_sha256=str(llama["sha256"]),
        platforms_x86=tuple(args.platforms_x86),
        platforms_arm=tuple(args.platforms_arm),
        sdkroot=args.sdkroot,
        macosx_deployment_target=args.macosx_deployment_target,
    )


def main(argv: list[str] | None = None) -> int:
    config = parse_args(argv)
    Universal2WheelBuilder(config).build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
