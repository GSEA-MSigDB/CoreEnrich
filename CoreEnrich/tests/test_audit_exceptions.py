import json
import sys
from datetime import date
from pathlib import Path

import pytest

BUILD_SCRIPTS = Path(__file__).resolve().parents[1] / "build_scripts"
sys.path.insert(0, str(BUILD_SCRIPTS))
from audit_exceptions import active_exception_ids, main  # noqa: E402


def test_dependency_audit_exception_is_narrow_and_not_expired():
    path = (
        Path(__file__).resolve().parents[2]
        / "security"
        / "dependency-audit-exceptions.json"
    )
    assert active_exception_ids(path, today=date.today()) == [
        "PYSEC-2026-2447",
        "CVE-2026-137940",
    ]


def test_expired_dependency_audit_exception_fails(tmp_path):
    path = tmp_path / "exceptions.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "exceptions": [
                    {
                        "id": "PYSEC-test",
                        "package": "example",
                            "affected": "==1.0",
                        "reason": "No fixed version exists.",
                        "expires": "2026-01-01",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="expired"):
        active_exception_ids(path, today=date(2026, 8, 15))


@pytest.mark.parametrize(
    ("package", "version", "advisory", "accepted"),
    [
        ("pillow", "13.0.0", "CVE-2026-137940", True),
        ("pillow", "12.3.0", "CVE-2026-137940", False),
        ("other", "13.0.0", "CVE-2026-137940", False),
        ("pillow", "13.0.0", "CVE-other", False),
    ],
)
def test_pillow_exception_matches_only_the_reviewed_finding(
    tmp_path, monkeypatch, package, version, advisory, accepted
):
    from types import SimpleNamespace

    exceptions = tmp_path / "exceptions.json"
    exceptions.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "exceptions": [{
                    "id": "CVE-2026-137940",
                    "package": "pillow",
                    "affected": "==13.0.0",
                    "reason": "No fixed version exists.",
                    "expires": "2099-01-01",
                }],
            }
        ),
        encoding="utf-8",
    )
    payload = {"dependencies": [{
        "name": package, "version": version, "vulns": [{"id": advisory}]
    }]}
    monkeypatch.setattr(
        "audit_exceptions.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=1, stdout=json.dumps(payload), stderr=""
        ),
    )
    if accepted:
        assert main(["--file", str(exceptions), "--", "pip-audit"]) == 0
    else:
        with pytest.raises(ValueError, match="did not match"):
            main(["--file", str(exceptions), "--", "pip-audit"])
