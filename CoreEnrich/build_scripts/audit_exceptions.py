"""Validate time-limited dependency-audit exceptions and run pip-audit."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path


def active_exceptions(path: Path, *, today: date | None = None) -> list[dict]:
    from packaging.specifiers import InvalidSpecifier, SpecifierSet
    from packaging.utils import canonicalize_name

    target = Path(path)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read audit exceptions {target}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Unsupported dependency-audit exception schema.")
    entries = payload.get("exceptions")
    if not isinstance(entries, list):
        raise ValueError("Dependency-audit exceptions must be a list.")

    current = today or date.today()
    active: list[dict] = []
    ids: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"Malformed dependency-audit exception: {entry!r}")
        advisory = str(entry.get("id") or "").strip()
        package = str(entry.get("package") or "").strip()
        affected = str(entry.get("affected") or "").strip()
        reason = str(entry.get("reason") or "").strip()
        raw_expiry = str(entry.get("expires") or "").strip()
        if not advisory or not package or not affected or not reason or not raw_expiry:
            raise ValueError(f"Incomplete dependency-audit exception: {entry!r}")
        try:
            SpecifierSet(affected)
        except InvalidSpecifier as exc:
            raise ValueError(
                f"Invalid affected range for {advisory}: {affected}"
            ) from exc
        try:
            expiry = date.fromisoformat(raw_expiry)
        except ValueError as exc:
            raise ValueError(
                f"Invalid expiry for dependency-audit exception {advisory}: {raw_expiry}"
            ) from exc
        if expiry < current:
            raise ValueError(
                f"Dependency-audit exception {advisory} expired on {expiry.isoformat()}."
            )
        if advisory in ids:
            raise ValueError(f"Duplicate dependency-audit exception: {advisory}")
        ids.add(advisory)
        active.append(
            {
                **entry,
                "id": advisory,
                "package": canonicalize_name(package),
                "affected": affected,
            }
        )
    return active


def active_exception_ids(path: Path, *, today: date | None = None) -> list[str]:
    return [entry["id"] for entry in active_exceptions(path, today=today)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = list(args.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        parser.error("a pip-audit command is required after --")
    if "--format" in command or "-f" in command or "--output" in command or "-o" in command:
        raise ValueError("The audit wrapper controls pip-audit JSON output options.")
    proc = subprocess.run(
        [*command, "--format", "json"],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode not in (0, 1):
        sys.stderr.write(proc.stderr)
        return proc.returncode
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError("pip-audit did not return valid JSON output.") from exc

    from packaging.specifiers import SpecifierSet
    from packaging.utils import canonicalize_name
    from packaging.version import Version

    findings: list[dict] = []
    for dependency in payload.get("dependencies", []):
        if not isinstance(dependency, dict):
            continue
        package = canonicalize_name(str(dependency.get("name") or ""))
        version = str(dependency.get("version") or "")
        for vulnerability in dependency.get("vulns") or []:
            if not isinstance(vulnerability, dict):
                continue
            findings.append(
                {
                    "id": str(vulnerability.get("id") or ""),
                    "aliases": {
                        str(alias) for alias in vulnerability.get("aliases") or []
                    },
                    "package": package,
                    "version": version,
                }
            )

    used: set[str] = set()
    unexcepted: list[dict] = []
    exceptions = active_exceptions(args.file)
    for finding in findings:
        matched = None
        for exception in exceptions:
            advisory_ids = {finding["id"], *finding["aliases"]}
            if (
                exception["id"] in advisory_ids
                and exception["package"] == finding["package"]
                and Version(finding["version"])
                in SpecifierSet(exception["affected"])
            ):
                matched = exception
                break
        if matched is None:
            unexcepted.append(finding)
        else:
            used.add(matched["id"])

    unused = [entry["id"] for entry in exceptions if entry["id"] not in used]
    if unused:
        raise ValueError(
            "Dependency-audit exceptions did not match an active advisory/package/"
            f"version: {', '.join(unused)}"
        )
    if unexcepted:
        for finding in unexcepted:
            print(
                f"{finding['package']} {finding['version']}: {finding['id']}",
                file=sys.stderr,
            )
        return 1
    for advisory in sorted(used):
        print(f"Applied validated dependency-audit exception: {advisory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
