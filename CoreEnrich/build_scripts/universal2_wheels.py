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
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from packaging.tags import Tag
from packaging.utils import parse_wheel_filename

LLAMA_PKG = "llama-cpp-python"
DEFAULT_PLATFORMS_X86 = ("macosx_12_0_x86_64",)
DEFAULT_PLATFORMS_ARM = ("macosx_12_0_arm64",)
DEFAULT_LLAMA_METAL_INDEX = (
    "https://abetlen.github.io/llama-cpp-python/whl/metal"
)


@dataclass(frozen=True)
class Config:
    project_root: Path
    venv_python: Path
    x86_python: Path
    downloads: Path
    platforms_x86: tuple[str, ...] = DEFAULT_PLATFORMS_X86
    platforms_arm: tuple[str, ...] = DEFAULT_PLATFORMS_ARM
    llama_metal_index: str = DEFAULT_LLAMA_METAL_INDEX
    sdkroot: str | None = None
    macosx_deployment_target: str = "12.0"

    @property
    def w_arm(self) -> Path:
        return self.downloads / "w_arm"

    @property
    def w_x86(self) -> Path:
        return self.downloads / "w_x86"

    @property
    def w_fat(self) -> Path:
        return self.downloads / "w_fat"


def load_project_dependencies(project_root: Path) -> list[str]:
    pyproject = project_root / "pyproject.toml"
    with pyproject.open("rb") as fh:
        data = tomllib.load(fh)
    deps = data.get("project", {}).get("dependencies", [])
    if not isinstance(deps, list):
        raise SystemExit(f"Invalid dependencies in {pyproject}")
    return [str(dep) for dep in deps]


def split_llama_dependency(dependencies: list[str]) -> tuple[list[str], str | None]:
    bulk: list[str] = []
    llama_spec: str | None = None
    for dep in dependencies:
        base = dep.split("[")[0].strip().lower()
        if base.startswith(LLAMA_PKG):
            llama_spec = dep
        else:
            bulk.append(dep)
    return bulk, llama_spec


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


def pip_succeeded(python: Path, *args: str) -> bool:
    return subprocess.run(
        [str(python), "-m", "pip", *args],
        capture_output=True,
    ).returncode == 0


class Universal2WheelBuilder:
    def __init__(self, config: Config) -> None:
        self.config = config
        self._skip_merge: set[str] = {LLAMA_PKG}

    def build(self) -> None:
        self._prepare_directories()
        all_dependencies = load_project_dependencies(self.config.project_root)
        bulk_dependencies, llama_spec = split_llama_dependency(all_dependencies)
        requirements = self._write_requirements(all_dependencies)

        print("Downloading arm64 wheels (resolves full dependency tree)...")
        self._download_arm_wheels(bulk_dependencies, requirements)
        self._download_llama_arm(llama_spec)
        self._ensure_x86_python()

        if self._find_llama_wheel(self.config.w_arm) is not None:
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

    def _write_requirements(self, dependencies: list[str]) -> Path:
        requirements = self.config.downloads / "wheel_requirements.txt"
        requirements.write_text("\n".join(dependencies) + "\n", encoding="utf-8")
        return requirements

    def _download_arm_wheels(
        self,
        bulk_dependencies: list[str],
        constraints: Path,
    ) -> None:
        if not bulk_dependencies:
            return
        bulk_requirements = self.config.downloads / "wheel_requirements_bulk.txt"
        bulk_requirements.write_text(
            "\n".join(bulk_dependencies) + "\n",
            encoding="utf-8",
        )
        run_pip(
            self.config.venv_python,
            "download",
            "-r",
            str(bulk_requirements),
            "--only-binary=:all:",
            "--no-cache-dir",
            "--constraint",
            str(constraints),
            "-d",
            str(self.config.w_arm),
            *platform_args(self.config.platforms_arm),
        )

    def _download_llama_arm(self, llama_spec: str | None) -> None:
        if llama_spec is None:
            raise SystemExit(
                f"ERROR: {LLAMA_PKG} dependency not found in pyproject.toml"
            )
        print(f"Downloading {LLAMA_PKG} arm64 Metal wheel ({llama_spec})...")
        if not pip_succeeded(
            self.config.venv_python,
            "download",
            "--no-deps",
            "--only-binary=:all:",
            "--no-cache-dir",
            "--extra-index-url",
            self.config.llama_metal_index,
            "-d",
            str(self.config.w_arm),
            *platform_args(self.config.platforms_arm),
            llama_spec,
        ):
            raise SystemExit(
                f"ERROR: No arm64 Metal wheel for {LLAMA_PKG}.\n"
                f"  Spec: {llama_spec}\n"
                f"  Index: {self.config.llama_metal_index}"
            )

    def _ensure_x86_python(self) -> None:
        if not self.config.x86_python.exists():
            raise SystemExit(
                f"ERROR: x86_64 Python not found at {self.config.x86_python}"
            )
        if subprocess.run([str(self.config.x86_python), "-c", "pass"]).returncode:
            raise SystemExit(
                "ERROR: Cannot run x86_64 Python (required for Intel Mac support).\n"
                "  Run this build on an Intel Mac or install Rosetta on Apple Silicon."
            )

    def _acquire_x86_wheel(self, name: str, version: str) -> Path:
        existing = find_wheel(self.config.w_x86, name, version)
        if existing:
            return existing

        spec = f"{name}=={version}"
        download_cmd = [
            "download",
            spec,
            "--only-binary=:all:",
            "--no-deps",
            "--no-cache-dir",
            "-d",
            str(self.config.w_x86),
            *platform_args(self.config.platforms_x86),
        ]
        if pip_succeeded(self.config.venv_python, *download_cmd):
            found = find_wheel(self.config.w_x86, name, version)
            if found:
                return found

        print(f"No x86_64 wheel for {spec}; building from source...")
        build_env = os.environ.copy()
        build_env.setdefault("MACOSX_DEPLOYMENT_TARGET", self.config.macosx_deployment_target)
        run_pip(
            self.config.x86_python,
            "wheel",
            spec,
            "--no-deps",
            "--no-cache-dir",
            "-w",
            str(self.config.w_x86),
            env=build_env,
        )

        found = find_wheel(self.config.w_x86, name, version)
        if not found:
            raise SystemExit(f"ERROR: Failed to produce x86_64 wheel for {spec}")
        return found

    def _build_llama_x86(self) -> None:
        llama_wheel = self._find_llama_wheel(self.config.w_arm)
        if llama_wheel is None:
            raise SystemExit(
                "ERROR: llama-cpp-python arm64 wheel missing after download.\n"
                f"  Metal index: {self.config.llama_metal_index}"
            )

        _name, version, _tags = parse_wheel(llama_wheel)
        spec = f"{LLAMA_PKG}=={version}"
        print(f"Building llama-cpp-python x86_64 wheel from source ({spec})...")
        build_env = os.environ.copy()
        build_env["FORCE_CMAKE"] = "1"
        sdkroot = self.config.sdkroot or ""
        build_env["CMAKE_ARGS"] = (
            f"-DCMAKE_OSX_SYSROOT={sdkroot} -DGGML_METAL=ON -DGGML_NATIVE=OFF"
        )
        run_pip(
            self.config.x86_python,
            "wheel",
            "--no-deps",
            "--no-cache-dir",
            "--no-binary",
            LLAMA_PKG,
            "-w",
            str(self.config.w_x86),
            spec,
            env=build_env,
        )

    def _find_llama_wheel(self, directory: Path) -> Path | None:
        wheels = sorted(
            whl
            for whl in directory.glob("llama_cpp_python-*.whl")
            if "none-any" not in whl.name
        )
        return wheels[0] if wheels else None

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
        llama_x86 = self._find_llama_wheel(self.config.w_x86)
        llama_arm = self._find_llama_wheel(self.config.w_arm)
        if llama_x86 is None or llama_arm is None:
            raise SystemExit("ERROR: llama-cpp-python x86_64/arm64 wheels missing.")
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
    parser.add_argument("--x86-python", type=Path, required=True)
    parser.add_argument("--downloads", type=Path, required=True)
    parser.add_argument("--sdkroot", default=os.environ.get("SDKROOT"))
    parser.add_argument(
        "--llama-metal-index",
        default=DEFAULT_LLAMA_METAL_INDEX,
    )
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
        default="12.0",
    )
    args = parser.parse_args(argv)
    return Config(
        project_root=args.project_root.resolve(),
        venv_python=args.venv_python.resolve(),
        x86_python=args.x86_python.resolve(),
        downloads=args.downloads.resolve(),
        platforms_x86=tuple(args.platforms_x86),
        platforms_arm=tuple(args.platforms_arm),
        llama_metal_index=args.llama_metal_index,
        sdkroot=args.sdkroot,
        macosx_deployment_target=args.macosx_deployment_target,
    )


def main(argv: list[str] | None = None) -> int:
    config = parse_args(argv)
    Universal2WheelBuilder(config).build()
    return 0


if __name__ == "__main__":
    sys.exit(main())
