import json
import sys
from datetime import date
from pathlib import Path

import pytest

BUILD_SCRIPTS = Path(__file__).resolve().parents[1] / "build_scripts"
sys.path.insert(0, str(BUILD_SCRIPTS))
from audit_exceptions import active_exception_ids  # noqa: E402


def test_dependency_audit_exception_is_narrow_and_not_expired():
    path = (
        Path(__file__).resolve().parents[2]
        / "security"
        / "dependency-audit-exceptions.json"
    )
    assert active_exception_ids(path, today=date(2026, 8, 15)) == [
        "PYSEC-2026-2447"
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
