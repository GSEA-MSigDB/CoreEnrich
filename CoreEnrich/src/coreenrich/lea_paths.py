"""Project vs PyInstaller bundle paths (writable root, resource root)."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path


def is_pyinstaller_bundle() -> bool:
    return bool(getattr(sys, "frozen", False)) and hasattr(sys, "_MEIPASS")


def bundle_root() -> Path:
    """Directory where application .py modules live (extracted bundle or repo root)."""
    if is_pyinstaller_bundle():
        return Path(getattr(sys, "_MEIPASS"))
    return Path(__file__).resolve().parent


def frozen_runtime_executable() -> Path:
    """Return the frozen executable used to spawn analysis.

    The GUI is a noconsole binary. QProcess still attaches pipes, and
    ``ensure_stdio_streams`` reconnects stdout/stderr in the child.
    """
    return Path(sys.executable)


_hardened_writable_roots: set[str] = set()


def harden_private_path(path: Path, *, directory: bool = False) -> None:
    """Apply owner-only POSIX mode and, on Windows, an owner-only DACL."""
    path = Path(path)
    mode = 0o700 if directory else 0o600
    try:
        os.chmod(path, mode)
    except OSError:
        pass
    if sys.platform == "win32":
        try:
            from coreenrich.secret_store import harden_windows_acl

            harden_windows_acl(path)
        except Exception:
            pass


def app_writable_root() -> Path:
    """Directory for outputs, model cache, and subprocess cwd."""
    root = Path.home() / ".coreenrich"
    root.mkdir(parents=True, exist_ok=True)
    key = str(root)
    if key not in _hardened_writable_roots:
        harden_private_path(root, directory=True)
        _hardened_writable_roots.add(key)
    return root

def get_output_dir(method: str) -> Path:
    """Centralized creation and resolution of method-specific output directories."""
    # Maps method names directly to folder names.
    # Fallback to f"{method}_results"
    folder_name = f"{method}_results"
    out_dir = app_writable_root() / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def sanitize_run_label(name: str) -> str:
    """Filesystem-safe label for a run subfolder."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
    return safe if safe else "run"


def input_path_run_label(input_path: str) -> str:
    """Derive a run label from an input file or directory path."""
    p = Path(input_path)
    label = p.name if p.is_dir() else p.stem
    return sanitize_run_label(label)


def create_run_output_dir(method: str, input_path: str) -> Path:
    """Create a per-run subfolder under the method's results root.

    Subfolder name: ``{dataset_label}_{YYYYMMDD_HHMMSS}_{mmm}``.
    """
    base = get_output_dir(method)
    label = input_path_run_label(input_path)
    ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    ms = int(time.time() * 1000) % 1000
    run_dir = base / f"{label}_{ts}_{ms:03d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


METHOD_REPORT_PATTERNS: dict[str, list[str]] = {
    "lea": ["LEA_Cluster_Analysis.html", "LEA_Cluster_Analysis.json"],
    "lera": ["LERA_Analysis.html", "LERA_Analysis.json"],
    "annotate": [
        "*.annotate.html",
        "*.annotate.json",
        "*.annotate.*.html",
        "*.annotate.*.json",
    ],
    "self_assess": ["Self_Assessment.html", "Self_Assessment.json"],
}


def find_latest_report(method: str) -> Path | None:
    """Return the newest report file under run subfolders (or legacy flat layout)."""
    base = get_output_dir(method)
    patterns = METHOD_REPORT_PATTERNS.get(method, [])
    if not patterns:
        return None

    candidates: list[Path] = []
    for entry in base.iterdir():
        if entry.is_dir():
            for pattern in patterns:
                candidates.extend(entry.glob(pattern))
    for pattern in patterns:
        candidates.extend(base.glob(pattern))

    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)

def get_model_cache_dir() -> Path:
    """Directory for storing downloaded .gguf models."""
    d = app_writable_root() / "model_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d

def get_token_cache_path() -> Path:
    """Legacy plaintext token cache path, retained only for secure migration."""
    return app_writable_root() / "token_cache.json"


def get_credential_store_path() -> Path:
    """Path to the current-user DPAPI payload used on Windows."""
    return app_writable_root() / "credentials.dpapi.json"


def get_token_preferences_path() -> Path:
    """Non-secret preferences associated with remembered credentials."""
    return app_writable_root() / "credential_preferences.json"


def get_custom_models_path() -> Path:
    """Path to the user's custom models configuration."""
    return app_writable_root() / "custom_models.json"

def get_model_fit_cache_path() -> Path:
    """Path to the cached model VRAM fit profiles json."""
    return app_writable_root() / "model_fit.json"

def get_model_paths_map_path() -> Path:
    """Path to the mapping of canonical model names to their file paths."""
    return app_writable_root() / "model_paths.json"


def get_network_cache_dir() -> Path:
    """Directory for cached interaction networks (HumanNet)."""
    d = app_writable_root() / "network_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


# Windows error codes for a file that is briefly locked by another program.
_WIN_REPLACE_ERRORS = frozenset({5, 32, 33})


def replace_file(
    src: Path,
    dest: Path,
    *,
    attempts: int = 6,
    sleeper=time.sleep,
) -> None:
    """Replace ``dest`` with ``src`` in the same directory.

    A Windows sharing violation is retried. CoreEnrich closes the network
    file before replacing it, so this covers a short lock such as antivirus.
    """
    delay = 0.05
    for attempt in range(max(1, attempts)):
        try:
            os.replace(src, dest)
            return
        except OSError as exc:
            winerror = getattr(exc, "winerror", None)
            if winerror not in _WIN_REPLACE_ERRORS or attempt + 1 == attempts:
                raise
            sleeper(delay)
            delay = min(delay * 2, 0.4)


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Write ``text`` to ``path`` via a same-directory replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        prefix=".tmp_", suffix=path.suffix or ".txt", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding=encoding) as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        replace_file(Path(tmp), path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, payload: object) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def atomic_publish_text_pair(
    first_path: Path,
    first_text: str,
    second_path: Path,
    second_text: str,
) -> None:
    """Publish two sibling text files with rollback to the prior visible pair."""
    first = Path(first_path)
    second = Path(second_path)
    if first == second or first.parent.resolve() != second.parent.resolve():
        raise ValueError("Atomic text pairs must be distinct sibling files.")
    parent = first.parent
    parent.mkdir(parents=True, exist_ok=True)

    staged: list[Path] = []
    for destination, text in ((first, first_text), (second, second_text)):
        fd, raw_path = tempfile.mkstemp(
            prefix=f".stage_{destination.stem}_",
            suffix=destination.suffix or ".txt",
            dir=str(parent),
        )
        stage = Path(raw_path)
        staged.append(stage)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
        except Exception:
            stage.unlink(missing_ok=True)
            for prior in staged:
                prior.unlink(missing_ok=True)
            raise

    generation = uuid.uuid4().hex
    backups = {
        first: parent / f".backup_{generation}_{first.name}",
        second: parent / f".backup_{generation}_{second.name}",
    }
    moved_backups: list[Path] = []
    installed: list[Path] = []
    cleanup_backups = True
    try:
        for destination in (first, second):
            if os.path.lexists(destination):
                replace_file(destination, backups[destination])
                moved_backups.append(destination)
        replace_file(staged[0], first)
        installed.append(first)
        replace_file(staged[1], second)
        installed.append(second)
    except Exception as publish_exc:
        rollback_errors: list[str] = []
        for destination in reversed(installed):
            try:
                destination.unlink(missing_ok=True)
            except OSError as exc:
                rollback_errors.append(f"remove {destination.name}: {exc}")
        for destination in reversed(moved_backups):
            backup = backups[destination]
            try:
                if os.path.lexists(destination):
                    destination.unlink()
                replace_file(backup, destination)
            except OSError as exc:
                rollback_errors.append(f"restore {destination.name}: {exc}")
        if rollback_errors:
            cleanup_backups = False
            details = "; ".join(rollback_errors)
            raise OSError(
                f"Report pair publish failed ({publish_exc}); rollback failed: {details}"
            ) from publish_exc
        raise
    finally:
        for path in staged:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        if cleanup_backups:
            for backup in backups.values():
                try:
                    backup.unlink(missing_ok=True)
                except OSError:
                    pass


NETWORK_SESSION_ENV = "COREENRICH_NETWORK_SESSION"
_NETWORK_SESSION_RE = re.compile(r"^[0-9a-f]{32}$")
_NETWORK_TSV_NAME = "HumanNet-FN.symbol.tsv"
_HUMANNET_STAMP_NAME = "humannet.json"


def _read_json_object(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def begin_network_session() -> str:
    """Return the id shared by this application launch and its workers.

    HumanNet refresh runs once for an id. The saved network file stays in
    place for a later launch when that refresh cannot reach the server.
    """
    import secrets

    raw = os.environ.get(NETWORK_SESSION_ENV, "").strip().lower()
    if _NETWORK_SESSION_RE.fullmatch(raw) is None:
        raw = secrets.token_hex(16)
        os.environ[NETWORK_SESSION_ENV] = raw
    return raw


def humannet_tsv_path() -> Path:
    """Durable HumanNet TSV. A refresh replaces it only after a full download."""
    return get_network_cache_dir() / _NETWORK_TSV_NAME


def humannet_stamp_path() -> Path:
    return get_network_cache_dir() / _HUMANNET_STAMP_NAME


def read_humannet_stamp() -> dict:
    """Return the recorded digest and last refresh result for HumanNet."""
    return _read_json_object(humannet_stamp_path())


def write_humannet_stamp(payload: dict) -> None:
    atomic_write_json(humannet_stamp_path(), payload)


def promote_saved_humannet() -> Path | None:
    """Keep one durable HumanNet file and drop per-launch session copies.

    An earlier build stored the file under ``sessions/<id>/``. That copy is
    moved to the durable path when it is the only saved network.
    """
    root = get_network_cache_dir()
    dest = root / _NETWORK_TSV_NAME
    if dest.is_symlink():
        try:
            dest.unlink()
        except OSError:
            return None
    if not dest.is_file():
        sessions = root / "sessions"
        candidates: list[Path] = []
        if sessions.is_dir():
            candidates = [
                path
                for path in sessions.glob(f"*/{_NETWORK_TSV_NAME}")
                if path.is_file() and not path.is_symlink()
            ]
        if candidates:
            newest = max(candidates, key=lambda path: path.stat().st_mtime_ns)
            temporary = dest.with_name(dest.name + ".promote")
            try:
                shutil.copyfile(newest, temporary)
                replace_file(temporary, dest)
            except OSError:
                temporary.unlink(missing_ok=True)
    if dest.is_file():
        sessions = root / "sessions"
        if sessions.exists():
            shutil.rmtree(sessions, ignore_errors=True)
        return dest
    return None


def write_private_json(path: Path, payload: object) -> None:
    """Write JSON with owner-only permissions when the OS supports them."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(str(path), flags, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass

