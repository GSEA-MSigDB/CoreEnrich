#!/usr/bin/env python3
"""Python build CLI for CoreEnrich.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import os
from pathlib import Path


def run_powershell_script(script_path: Path, args: list[str]):
    cmd = ["powershell", "-NoProfile", "-ExecutionPolicy",
           "Bypass", "-File", str(script_path)] + args
    subprocess.check_call(cmd)


def run_shell_script(script_path: Path, args: list[str]):
    cmd = ["/bin/bash", str(script_path)] + args
    subprocess.check_call(cmd)


def run_pyinstaller_spec(spec_path: Path, extra_args: list[str] | None = None):
    try:
        import PyInstaller.__main__ as pim
    except Exception:
        print("PyInstaller is not installed. Install it with: pip install pyinstaller")
        raise SystemExit(2)
    args = [str(spec_path), "--noconfirm"]
    if extra_args:
        args += extra_args
    pim.run(args)


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    venv_bin = os.path.dirname(sys.executable)
    if venv_bin:
        os.environ["PATH"] = venv_bin + os.pathsep + os.environ.get("PATH", "")

    parser = argparse.ArgumentParser(prog="build.py")
    sub = parser.add_subparsers(dest="cmd")

    p = sub.add_parser(
        "bundle", help="Create distributable bundle using PyInstaller")
    p.add_argument("--skip-pyinstaller", action="store_true",
                   dest="skip_pyinstaller", help="Do not run PyInstaller (only env/deps)")
    p.add_argument("--refresh-deps", action="store_true",
                   help="Force dependencies refresh (passed to PS1)")
    p.add_argument("--rebuild-llama", action="store_true",
                   help="Force llama rebuild (passed to PS1)")
    p.add_argument("--no-clean-pyinstaller", action="store_true",
                   help="Pass -NoCleanPyInstaller to PS1")
    p.add_argument("--spec", type=Path, default=Path(__file__).parent /
                   "CoreEnrich.spec", help="Path to PyInstaller spec")

    args = parser.parse_args(argv)

    if args.cmd == "bundle":
        spec_path: Path = args.spec
        helper_did_packaging = False
        ps1 = Path(__file__).parent / "build_release_windows.ps1"
        if ps1.exists() and os.name == "nt":
            ps1_args: list[str] = []
            if args.refresh_deps:
                ps1_args.append("-RefreshDeps")
            if args.rebuild_llama:
                ps1_args.append("-RebuildLlama")
            if args.skip_pyinstaller:
                ps1_args.append("-SkipPyInstaller")
            if args.no_clean_pyinstaller:
                ps1_args.append("-NoCleanPyInstaller")
            try:
                run_powershell_script(ps1, ps1_args)
                helper_did_packaging = not args.skip_pyinstaller
            except subprocess.CalledProcessError as e:
                print("PowerShell environment/deps step failed.")
                return e.returncode
        elif sys.platform == "darwin":
            sh = Path(__file__).parent / "build_release_macos.sh"
            if sh.exists():
                sh_args: list[str] = []
                if args.refresh_deps:
                    sh_args.append("--refresh-deps")
                if args.rebuild_llama:
                    sh_args.append("--rebuild-llama")
                if args.skip_pyinstaller:
                    sh_args.append("--skip-pyinstaller")
                if args.no_clean_pyinstaller:
                    sh_args.append("--no-clean-pyinstaller")
                try:
                    run_shell_script(sh, sh_args)
                    helper_did_packaging = not args.skip_pyinstaller
                except subprocess.CalledProcessError as e:
                    print("macOS environment/deps step failed.")
                    return e.returncode
            else:
                print(
                    f"Warning: {sh} not found; skipping macOS environment setup.")
        else:
            if os.name == "nt":
                print(f"Warning: {ps1} not found; skipping environment setup.")

        if not args.skip_pyinstaller and not helper_did_packaging:
            try:
                run_pyinstaller_spec(spec_path)
            except subprocess.CalledProcessError as e:
                print("PyInstaller failed.")
                return e.returncode
        elif not args.skip_pyinstaller and helper_did_packaging:
            print("PyInstaller packaging already performed by platform release script.")
        else:
            print("Skipping PyInstaller packaging (--skip-pyinstaller).")

        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
