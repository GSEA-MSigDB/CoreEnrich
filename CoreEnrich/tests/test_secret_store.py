"""Credential persistence must never write API tokens in plaintext."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from coreenrich import secret_store

_SID = "S-1-5-21-1-2-3-1001"
_ADMIN_SID = "S-1-5-21-1-2-3-500"


@pytest.mark.parametrize(
    "sddl",
    [
        f"D:P(A;;FA;;;{_SID})",
        f"D:PAI(A;;FA;;;{_SID})",
        f"D:AIP(A;;FA;;;{_SID})",
        f"D:AI(A;;FA;;;{_SID})",
        f"D:ARP(A;;FA;;;{_SID})",
        f"D:P(A;;0x1f01ff;;;{_SID})",
        f"D:AIP(A;;0x001F01FF;;;{_SID})",
        f"D:P(A;;GA;;;{_SID})",
        f"D:P(A;;CCDCLCSWRPWPDTLOCRSDRCWDWO;;;{_SID})",
    ],
)
def test_owner_only_dacl_sddl_accepts_canonical_windows_forms(sddl: str):
    assert secret_store._owner_only_windows_dacl_sddl(sddl, _SID)


@pytest.mark.parametrize(
    ("sddl", "sid"),
    [
        ("D:PAI(A;;FA;;;LA)", _ADMIN_SID),
        ("D:P(A;;FA;;;LA)", _ADMIN_SID),
        ("D:P(A;;FA;;;SY)", "S-1-5-18"),
    ],
)
def test_owner_only_dacl_sddl_accepts_well_known_account_aliases(sddl: str, sid: str):
    assert secret_store._owner_only_windows_dacl_sddl(sddl, sid)


@pytest.mark.parametrize(
    "sddl",
    [
        f"(A;;FA;;;{_SID})",
        f"D:AIP(A;;FA;;;{_SID})(A;;FA;;;SY)",
        f"D:P(A;ID;FA;;;{_SID})",
        f"D:P(A;;FR;;;{_SID})",
        f"D:P(A;;FA;;;S-1-5-18)",
        "D:PAI(A;;FA;;;LA)",
        "D:P(A;;FA;;;BA)",
        "",
    ],
)
def test_owner_only_dacl_sddl_rejects_unprotected_or_shared_acls(sddl: str):
    assert not secret_store._owner_only_windows_dacl_sddl(sddl, _SID)


def _redirect_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Path]:
    paths = {
        "legacy": tmp_path / "token_cache.json",
        "credentials": tmp_path / "credentials.dpapi.json",
        "preferences": tmp_path / "credential_preferences.json",
    }
    monkeypatch.setattr(
        secret_store.lea_paths, "get_token_cache_path", lambda: paths["legacy"]
    )
    monkeypatch.setattr(
        secret_store.lea_paths,
        "get_credential_store_path",
        lambda: paths["credentials"],
    )
    monkeypatch.setattr(
        secret_store.lea_paths,
        "get_token_preferences_path",
        lambda: paths["preferences"],
    )
    return paths


@pytest.mark.skipif(
    secret_store.secure_storage_backend() != "windows-dpapi",
    reason="DPAPI roundtrip is Windows-specific and must not touch a real keychain.",
)
def test_windows_dpapi_roundtrip_contains_no_plaintext(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    paths = _redirect_paths(monkeypatch, tmp_path)
    secret_store.save_token_state(
        openai_key="sk-test-secret",
        hf_token="hf_test_secret",
        remember_tokens=True,
    )

    disk_text = paths["credentials"].read_text(encoding="utf-8")
    assert "sk-test-secret" not in disk_text
    assert "hf_test_secret" not in disk_text
    assert not paths["legacy"].exists()
    restored = secret_store.load_token_state()
    assert restored["openai_key"] == "sk-test-secret"
    assert restored["hf_token"] == "hf_test_secret"
    assert restored["remember_tokens"] is True

    secret_store.clear_token_state()
    assert not paths["credentials"].exists()
    assert not paths["preferences"].exists()


@pytest.mark.skipif(
    secret_store.secure_storage_backend() != "windows-dpapi",
    reason="Legacy migration uses the Windows test store without touching Keychain.",
)
def test_legacy_plaintext_cache_is_migrated_and_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    paths = _redirect_paths(monkeypatch, tmp_path)
    paths["legacy"].write_text(
        json.dumps(
            {
                "openai_key": "legacy-openai",
                "hf_token": "legacy-hf",
                "save_model_to_cache": False,
                "remember_tokens": True,
            }
        ),
        encoding="utf-8",
    )

    restored = secret_store.load_token_state()
    assert restored["openai_key"] == "legacy-openai"
    assert restored["hf_token"] == "legacy-hf"
    assert not paths["legacy"].exists()
    assert "legacy-openai" not in paths["credentials"].read_text(encoding="utf-8")

    secret_store.clear_token_state()


def test_unsupported_platform_refuses_secret_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _redirect_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(secret_store.sys, "platform", "linux")
    with pytest.raises(secret_store.SecretStoreError, match="unavailable"):
        secret_store.save_token_state(
            openai_key="secret",
            hf_token="token",
            remember_tokens=True,
        )
    assert not (tmp_path / "token_cache.json").exists()


def test_malformed_preferences_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    paths = _redirect_paths(monkeypatch, tmp_path)
    paths["preferences"].write_text("not-json", encoding="utf-8")
    with pytest.raises(secret_store.SecretStoreError, match="malformed"):
        secret_store.load_token_state()


def test_legacy_plaintext_is_removed_when_secure_storage_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    paths = _redirect_paths(monkeypatch, tmp_path)
    paths["legacy"].write_text(
        json.dumps(
            {
                "openai_key": "sk-plaintext",
                "hf_token": "hf-plaintext",
                "remember_tokens": True,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(secret_store, "secure_storage_available", lambda: False)
    with pytest.raises(secret_store.SecretStoreError, match="removed"):
        secret_store.load_token_state()
    assert not paths["legacy"].exists()
    assert not paths["credentials"].exists()
    assert not paths["preferences"].exists()


def test_macos_keychain_keeps_secrets_out_of_process_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    paths = _redirect_paths(monkeypatch, tmp_path)
    stored: dict[str, str] = {}

    def add(account: str, value: str) -> int:
        stored[account] = value
        return 0

    def find(account: str) -> str:
        return stored.get(account, "")

    def delete(account: str) -> int:
        stored.pop(account, None)
        return 0

    def forbid_subprocess(*args, **kwargs):
        raise AssertionError(args)

    monkeypatch.setattr(secret_store.sys, "platform", "darwin")
    monkeypatch.setattr(secret_store, "_keychain_add", add)
    monkeypatch.setattr(secret_store, "_keychain_find", find)
    monkeypatch.setattr(secret_store, "_keychain_delete", delete)
    monkeypatch.setattr(subprocess, "run", forbid_subprocess)
    monkeypatch.setattr(subprocess, "Popen", forbid_subprocess)

    secret_store.save_token_state(
        openai_key="sk-live-secret",
        hf_token="hf-live-secret",
        remember_tokens=True,
    )
    restored = secret_store.load_token_state()
    assert restored["openai_key"] == "sk-live-secret"
    assert restored["hf_token"] == "hf-live-secret"
    preferences = paths["preferences"].read_text(encoding="utf-8")
    assert "sk-live-secret" not in preferences
    assert "hf-live-secret" not in preferences
    secret_store.clear_token_state()
    assert stored == {}


def test_windows_sid_lookup_is_windows_only(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(secret_store.sys, "platform", "linux")
    with pytest.raises(secret_store.SecretStoreError, match="Windows"):
        secret_store._current_windows_sid()


def _windows_account_for_sid(sid: str) -> tuple[str, str]:
    import ctypes
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32.ConvertStringSidToSidW.argtypes = [
        wintypes.LPCWSTR,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    advapi32.ConvertStringSidToSidW.restype = wintypes.BOOL
    advapi32.LookupAccountSidW.argtypes = [
        wintypes.LPCWSTR,
        ctypes.c_void_p,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.LookupAccountSidW.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    psid = ctypes.c_void_p()
    if not advapi32.ConvertStringSidToSidW(sid, ctypes.byref(psid)):
        raise AssertionError(ctypes.WinError(ctypes.get_last_error()))
    try:
        name_len = wintypes.DWORD(0)
        domain_len = wintypes.DWORD(0)
        use = wintypes.DWORD()
        advapi32.LookupAccountSidW(
            None,
            psid,
            None,
            ctypes.byref(name_len),
            None,
            ctypes.byref(domain_len),
            ctypes.byref(use),
        )
        name = ctypes.create_unicode_buffer(name_len.value)
        domain = ctypes.create_unicode_buffer(domain_len.value)
        if not advapi32.LookupAccountSidW(
            None,
            psid,
            name,
            ctypes.byref(name_len),
            domain,
            ctypes.byref(domain_len),
            ctypes.byref(use),
        ):
            raise AssertionError(ctypes.WinError(ctypes.get_last_error()))
        return domain.value or "", name.value or ""
    finally:
        kernel32.LocalFree(psid)


def _windows_user_name() -> str:
    import ctypes
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    advapi32.GetUserNameW.argtypes = [wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
    advapi32.GetUserNameW.restype = wintypes.BOOL
    size = wintypes.DWORD(256)
    buffer = ctypes.create_unicode_buffer(size.value)
    if not advapi32.GetUserNameW(buffer, ctypes.byref(size)):
        raise AssertionError(ctypes.WinError(ctypes.get_last_error()))
    return buffer.value


@pytest.mark.skipif(sys.platform != "win32", reason="Process-token SID is Windows-specific.")
def test_windows_user_sid_is_the_process_account(monkeypatch: pytest.MonkeyPatch):
    def forbid_subprocess(*args, **kwargs):
        raise AssertionError(args)

    monkeypatch.setattr(subprocess, "run", forbid_subprocess)
    monkeypatch.setattr(subprocess, "Popen", forbid_subprocess)
    sid = secret_store._current_windows_sid()
    _domain, name = _windows_account_for_sid(sid)
    assert name.casefold() == _windows_user_name().casefold()


def test_invalid_legacy_plaintext_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    paths = _redirect_paths(monkeypatch, tmp_path)
    paths["legacy"].write_text('["not", "an", "object"]', encoding="utf-8")
    monkeypatch.setattr(secret_store, "secure_storage_available", lambda: True)
    with pytest.raises(secret_store.SecretStoreError, match="removed"):
        secret_store.load_token_state()
    assert not paths["legacy"].exists()
