#!/usr/bin/env python3
"""Launch the CoreEnrich skill and install its scientific packages when needed.

The first run that lacks those packages creates ``~/.coreenrich/skill-venv``
and installs the hash-locked ``requirements.txt`` there. Python 3.11 or 3.12
is required for that install. A later run reuses the environment.

The full CoreEnrich application package requires CPython 3.11 only; this
bootstrap intentionally allows 3.12 so Claude skill hosts can use either.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

_SUPPORTED_PYTHONS = {(3, 11), (3, 12)}
_BOOTSTRAP_ENV = "COREENRICH_SKILL_BOOTSTRAP"
_HARD_MODULES = ("pandas", "numpy", "sklearn", "matplotlib")
_OPTIONAL_MODULES = (
    "igraph",
    "leidenalg",
    "networkx",
    "requests",
    "jinja2",
    "markdown2",
    "PIL",
)
_REPORT_MODULES = ("jinja2", "markdown2", "markupsafe")
_GMT_MODULES = _REPORT_MODULES + ("pandas", "numpy")


def modules_for_command(argv: list[str]) -> tuple[str, ...]:
    """Return import names the given CLI command needs."""
    command = _command_name(argv)
    if command == "prepare":
        return _HARD_MODULES + _OPTIONAL_MODULES
    if command == "write-gmt":
        return _GMT_MODULES
    if command in {"submit", "next"}:
        return _REPORT_MODULES
    return ()


def _command_name(argv: list[str]) -> str:
    for arg in argv[1:]:
        if arg in {"-h", "--help"}:
            return "help"
        if arg in {"prepare", "submit", "next", "write-gmt"}:
            return arg
    return ""


def missing_modules(names: tuple[str, ...] | list[str]) -> list[str]:
    missing = []
    for name in names:
        try:
            if importlib.util.find_spec(name) is None:
                missing.append(name)
        except (ImportError, ValueError):
            missing.append(name)
    return missing


def _script_dir() -> Path:
    return Path(__file__).resolve().parent


def _requirements_file() -> Path:
    return _script_dir() / "requirements.txt"


def _skill_venv() -> Path:
    return Path.home() / ".coreenrich" / "skill-venv"


def _venv_python(venv: Path) -> Path:
    folder = "Scripts" if sys.platform == "win32" else "bin"
    return venv / folder / ("python.exe" if sys.platform == "win32" else "python")


def _add_checkout_to_path() -> None:
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "CoreEnrich" / "src"
        if (candidate / "coreenrich" / "claude_skill.py").is_file():
            src = str(candidate)
            if src not in sys.path:
                sys.path.insert(0, src)
            return


def _supported_interpreter(executable: str) -> bool:
    path = Path(executable)
    if not path.is_file():
        return False
    try:
        completed = subprocess.run(
            [str(path), "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return False
    return completed.returncode == 0 and completed.stdout.strip() in {"3.11", "3.12"}


def _absolute_interpreter(executable: str) -> str | None:
    path = Path(executable)
    if path.is_file():
        resolved = str(path.resolve())
        return resolved if _supported_interpreter(resolved) else None
    located = shutil.which(executable)
    if not located:
        return None
    resolved = str(Path(located).resolve())
    return resolved if _supported_interpreter(resolved) else None


def _find_supported_python() -> str | None:
    if sys.version_info[:2] in _SUPPORTED_PYTHONS:
        return str(Path(sys.executable).resolve())
    if sys.platform == "win32":
        for version in ("3.12", "3.11"):
            try:
                completed = subprocess.run(
                    ["py", f"-{version}", "-c", "import sys; print(sys.executable)"],
                    check=False,
                    capture_output=True,
                    text=True,
                )
            except OSError:
                continue
            executable = completed.stdout.strip()
            if completed.returncode == 0 and executable:
                resolved = _absolute_interpreter(executable)
                if resolved:
                    return resolved
    for name in ("python3.12", "python3.11", "python"):
        resolved = _absolute_interpreter(name)
        if resolved:
            return resolved
    return None


def _interpreter_missing(python: str, names: tuple[str, ...]) -> list[str]:
    code = (
        "import importlib.util\n"
        f"names={list(names)!r}\n"
        "missing=[]\n"
        "for name in names:\n"
        "    spec=None\n"
        "    try:\n"
        "        spec=importlib.util.find_spec(name)\n"
        "    except Exception:\n"
        "        spec=None\n"
        "    if spec is None:\n"
        "        missing.append(name)\n"
        "print(','.join(missing))\n"
    )
    try:
        completed = subprocess.run(
            [python, "-c", code],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return list(names)
    if completed.returncode != 0:
        return list(names)
    return [item for item in completed.stdout.strip().split(",") if item]


def _install_requirements(python: str, venv: Path) -> bool:
    requirements = _requirements_file()
    if not requirements.is_file():
        sys.stderr.write(f"Missing hash-locked requirements file: {requirements}\n")
        return False
    venv.parent.mkdir(parents=True, exist_ok=True)
    created = subprocess.run(
        [python, "-m", "venv", str(venv)],
        check=False,
        capture_output=True,
        text=True,
    )
    if created.returncode != 0:
        sys.stderr.write(created.stderr or created.stdout or "Could not create the skill environment.\n")
        return False
    target = _venv_python(venv)
    command = [
        str(target),
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--require-hashes",
        "--only-binary",
        ":all:",
        "-r",
        str(requirements),
    ]
    installed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )
    if installed.returncode != 0:
        sys.stderr.write(installed.stderr or installed.stdout or "Package install failed.\n")
        return False
    return target.is_file()


def ensure_environment(argv: list[str]) -> None:
    """Install missing scientific packages, then re-run this script inside that environment."""
    needed = modules_for_command(argv)
    if not needed or not missing_modules(needed):
        return
    if os.environ.get(_BOOTSTRAP_ENV) == "1":
        if _command_name(argv) == "prepare" and missing_modules(_HARD_MODULES):
            joined = ", ".join(missing_modules(_HARD_MODULES))
            sys.stderr.write(
                "CoreEnrich still cannot import "
                f"{joined} after the install attempt.\n"
            )
            raise SystemExit(1)
        return
    python = _find_supported_python()
    if python is None:
        sys.stderr.write(
            "CoreEnrich's scientific packages need Python 3.11 or 3.12.\n"
        )
        raise SystemExit(1)
    venv = _skill_venv()
    target = _venv_python(venv)
    if target.is_file() and not _interpreter_missing(str(target), needed):
        _reexec(target, argv)
    if not _install_requirements(python, venv):
        if _command_name(argv) == "prepare" and missing_modules(_HARD_MODULES):
            sys.stderr.write(
                "Could not install pandas, numpy, scikit-learn, and matplotlib. "
                "Prepare needs those packages and a network connection.\n"
            )
            raise SystemExit(1)
        sys.stderr.write(
            "Optional packages were not installed. "
            "The run continues with the libraries already available.\n"
        )
        return
    _reexec(_venv_python(_skill_venv()), argv)


def _reexec(python: Path, argv: list[str]) -> None:
    env = os.environ.copy()
    env[_BOOTSTRAP_ENV] = "1"
    os.execve(str(python), [str(python), *argv], env)


def main() -> int:
    _add_checkout_to_path()
    ensure_environment(sys.argv)
    try:
        from coreenrich.claude_skill import main as skill_main
    except ImportError as exc:
        sys.stderr.write(
            f"CoreEnrich could not be imported ({exc}). "
            "Run this script again where Python 3.11 or 3.12 can reach PyPI.\n"
        )
        return 1
    return int(skill_main())


if __name__ == "__main__":
    raise SystemExit(main())
