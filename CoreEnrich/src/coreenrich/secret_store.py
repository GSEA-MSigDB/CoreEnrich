"""Current-user credential persistence without plaintext token files."""

from __future__ import annotations

import base64
import ctypes
import json
import sys
from ctypes import wintypes
from pathlib import Path

from coreenrich import lea_paths

_SERVICE = "MSigDB.CoreEnrich"
_OPENAI_ACCOUNT = "openai-api-key"
_HF_ACCOUNT = "huggingface-token"
_SCHEMA_VERSION = 1


class SecretStoreError(RuntimeError):
    """Credential persistence is unavailable or failed safely."""


def secure_storage_backend() -> str | None:
    if sys.platform == "win32":
        return "windows-dpapi"
    if sys.platform == "darwin":
        return "macos-keychain"
    return None


def secure_storage_available() -> bool:
    return secure_storage_backend() is not None


def _windows_dpapi(data: bytes, *, decrypt: bool) -> bytes:
    if sys.platform != "win32":
        raise SecretStoreError("Windows DPAPI is available only on Windows.")

    class DataBlob(ctypes.Structure):
        _fields_ = [
            ("cbData", wintypes.DWORD),
            ("pbData", ctypes.POINTER(ctypes.c_byte)),
        ]

    input_buffer = ctypes.create_string_buffer(data)
    input_blob = DataBlob(
        len(data), ctypes.cast(input_buffer, ctypes.POINTER(ctypes.c_byte))
    )
    output_blob = DataBlob()
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    flags = 0x1  # CRYPTPROTECT_UI_FORBIDDEN
    if decrypt:
        ok = crypt32.CryptUnprotectData(
            ctypes.byref(input_blob),
            None,
            None,
            None,
            None,
            flags,
            ctypes.byref(output_blob),
        )
    else:
        ok = crypt32.CryptProtectData(
            ctypes.byref(input_blob),
            "CoreEnrich credentials",
            None,
            None,
            None,
            flags,
            ctypes.byref(output_blob),
        )
    if not ok:
        raise SecretStoreError(f"Windows DPAPI failed with error {ctypes.get_last_error()}.")
    try:
        return ctypes.string_at(output_blob.pbData, output_blob.cbData)
    finally:
        kernel32.LocalFree(output_blob.pbData)


def _current_windows_sid() -> str:
    """Return the user SID from this process token."""
    if sys.platform != "win32":
        raise SecretStoreError("Windows user SID is available only on Windows.")

    token_query = 0x0008
    token_user_class = 1
    error_insufficient_buffer = 122

    class SidAndAttributes(ctypes.Structure):
        _fields_ = [
            ("Sid", ctypes.c_void_p),
            ("Attributes", wintypes.DWORD),
        ]

    class TokenUser(ctypes.Structure):
        _fields_ = [("User", SidAndAttributes)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi32.OpenProcessToken.restype = wintypes.BOOL
    advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.GetTokenInformation.restype = wintypes.BOOL
    advapi32.ConvertSidToStringSidW.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(wintypes.LPWSTR),
    ]
    advapi32.ConvertSidToStringSidW.restype = wintypes.BOOL

    token = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(
        kernel32.GetCurrentProcess(),
        token_query,
        ctypes.byref(token),
    ):
        raise SecretStoreError(
            "Could not open the process token: "
            f"{ctypes.WinError(ctypes.get_last_error())}"
        )
    try:
        needed = wintypes.DWORD()
        advapi32.GetTokenInformation(
            token, token_user_class, None, 0, ctypes.byref(needed)
        )
        if ctypes.get_last_error() != error_insufficient_buffer or not needed.value:
            raise SecretStoreError(
                "Could not size the process token user: "
                f"{ctypes.WinError(ctypes.get_last_error())}"
            )
        buffer = ctypes.create_string_buffer(needed.value)
        if not advapi32.GetTokenInformation(
            token,
            token_user_class,
            buffer,
            needed.value,
            ctypes.byref(needed),
        ):
            raise SecretStoreError(
                "Could not read the process token user: "
                f"{ctypes.WinError(ctypes.get_last_error())}"
            )
        user = ctypes.cast(buffer, ctypes.POINTER(TokenUser)).contents
        rendered = wintypes.LPWSTR()
        if not advapi32.ConvertSidToStringSidW(
            user.User.Sid, ctypes.byref(rendered)
        ):
            raise SecretStoreError(
                "Could not render the process token SID: "
                f"{ctypes.WinError(ctypes.get_last_error())}"
            )
        try:
            sid = rendered.value or ""
        finally:
            kernel32.LocalFree(rendered)
    finally:
        kernel32.CloseHandle(token)
    if not sid.startswith("S-1-"):
        raise SecretStoreError("Could not determine the current Windows user SID.")
    return sid


_FILE_ALL_ACCESS = 0x1F01FF
_GENERIC_ALL = 0x10000000
_FULL_CONTROL_SDDL_RIGHTS = frozenset(
    {
        "FA",
        "GA",
        "CCDCLCSWRPWPDTLOCRSDRCWDWO",
    }
)


def _windows_sddl_rights_are_full_control(rights: str) -> bool:
    token = rights.strip().upper()
    if token in _FULL_CONTROL_SDDL_RIGHTS:
        return True
    if token.startswith("0X"):
        try:
            value = int(token, 16)
        except ValueError:
            return False
        return (value & _FILE_ALL_ACCESS) == _FILE_ALL_ACCESS or (
            value & _GENERIC_ALL
        ) == _GENERIC_ALL
    return False


def _windows_sid_has_rid(sid: str, rid: int) -> bool:
    parts = sid.split("-")
    return (
        len(parts) == 8
        and parts[:4] == ["S", "1", "5", "21"]
        and all(part.isdigit() for part in parts[4:])
        and int(parts[-1]) == rid
    )


def _windows_sddl_trustee_matches_sid(trustee: str, sid: str) -> bool:
    """True when an SDDL trustee is the same account as ``sid``.

    ``ConvertSecurityDescriptorToStringSecurityDescriptor`` renders some
    well-known accounts as aliases (``LA`` for the built-in Administrator)
    instead of the canonical ``S-1-…`` form from the process token.
    """
    if trustee == sid:
        return True
    alias = trustee.strip().upper()
    if alias == "LA":
        return _windows_sid_has_rid(sid, 500)
    if alias == "LG":
        return _windows_sid_has_rid(sid, 501)
    if alias == "SY":
        return sid == "S-1-5-18"
    if alias == "LS":
        return sid == "S-1-5-19"
    if alias == "NS":
        return sid == "S-1-5-20"
    return False


def _owner_only_windows_dacl_sddl(actual_sddl: str, sid: str) -> bool:
    """True when SDDL has exactly one non-inherited owner-full-control ACE.

    Windows does not guarantee SDDL flag order (``D:PAI`` vs ``D:AIP``),
    that ``SE_DACL_PROTECTED`` is echoed on read, that FILE_ALL_ACCESS
    is rendered as ``FA`` rather than a hex mask, or that well-known
    account SIDs are rendered in canonical ``S-1-…`` form.
    """
    if not actual_sddl.startswith("D:"):
        return False
    first_ace = actual_sddl.find("(")
    last_ace = actual_sddl.rfind(")")
    if first_ace < 0 or last_ace < first_ace:
        return False
    body = actual_sddl[first_ace : last_ace + 1]
    if body.count("(") != 1 or body.count(")") != 1:
        return False
    fields = body[1:-1].split(";")
    if len(fields) < 6:
        return False
    ace_type, ace_flags, rights, _object_guid, _inherit_guid, trustee = fields[:6]
    if (
        ace_type != "A"
        or "ID" in ace_flags
        or not _windows_sddl_trustee_matches_sid(trustee, sid)
    ):
        return False
    return _windows_sddl_rights_are_full_control(rights)


def harden_windows_acl(path: Path) -> None:
    if sys.platform != "win32":
        return
    sid = _current_windows_sid()
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    security_descriptor = ctypes.c_void_p()
    descriptor_size = wintypes.DWORD()
    sddl = f"D:P(A;;FA;;;{sid})"

    convert = advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW
    convert.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(wintypes.DWORD),
    ]
    convert.restype = wintypes.BOOL
    if not convert(
        sddl,
        1,
        ctypes.byref(security_descriptor),
        ctypes.byref(descriptor_size),
    ):
        raise SecretStoreError(
            "Could not construct an owner-only Windows security descriptor: "
            f"{ctypes.WinError(ctypes.get_last_error())}"
        )

    dacl_present = wintypes.BOOL()
    dacl_defaulted = wintypes.BOOL()
    dacl = ctypes.c_void_p()
    try:
        get_dacl = advapi32.GetSecurityDescriptorDacl
        get_dacl.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(wintypes.BOOL),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(wintypes.BOOL),
        ]
        get_dacl.restype = wintypes.BOOL
        if not get_dacl(
            security_descriptor,
            ctypes.byref(dacl_present),
            ctypes.byref(dacl),
            ctypes.byref(dacl_defaulted),
        ) or not dacl_present:
            raise SecretStoreError(
                "Could not read the owner-only Windows security descriptor."
            )

        set_security = advapi32.SetNamedSecurityInfoW
        set_security.argtypes = [
            wintypes.LPWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        set_security.restype = wintypes.DWORD
        result = set_security(
            str(path),
            1,  # SE_FILE_OBJECT
            0x00000004 | 0x80000000,  # DACL + protected DACL
            None,
            None,
            dacl,
            None,
        )
        if result:
            raise SecretStoreError(
                f"Could not apply an owner-only Windows ACL to {path}: "
                f"{ctypes.WinError(result)}"
            )
    finally:
        kernel32.LocalFree(security_descriptor)

    verified_descriptor = ctypes.c_void_p()
    verified_dacl = ctypes.c_void_p()
    get_named = advapi32.GetNamedSecurityInfoW
    get_named.argtypes = [
        wintypes.LPWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    get_named.restype = wintypes.DWORD
    result = get_named(
        str(path),
        1,
        0x00000004,
        None,
        None,
        ctypes.byref(verified_dacl),
        None,
        ctypes.byref(verified_descriptor),
    )
    if result:
        raise SecretStoreError(
            f"Could not verify the Windows ACL for {path}: {ctypes.WinError(result)}"
        )
    rendered = wintypes.LPWSTR()
    rendered_length = wintypes.ULONG()
    try:
        to_string = advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW
        to_string.argtypes = [
            ctypes.c_void_p,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.LPWSTR),
            ctypes.POINTER(wintypes.ULONG),
        ]
        to_string.restype = wintypes.BOOL
        if not to_string(
            verified_descriptor,
            1,
            0x00000004,
            ctypes.byref(rendered),
            ctypes.byref(rendered_length),
        ):
            raise SecretStoreError(
                f"Could not render the Windows ACL for verification: "
                f"{ctypes.WinError(ctypes.get_last_error())}"
            )
        actual_sddl = rendered.value or ""
        if not _owner_only_windows_dacl_sddl(actual_sddl, sid):
            raise SecretStoreError(
                f"Owner-only Windows ACL verification failed for {path}: {actual_sddl}"
            )
    finally:
        if rendered:
            kernel32.LocalFree(rendered)
        if verified_descriptor:
            kernel32.LocalFree(verified_descriptor)


def _write_private_payload(path: Path, payload: dict) -> None:
    lea_paths.write_private_json(path, payload)
    harden_windows_acl(path)


_ERR_SEC_DUPLICATE_ITEM = -25299
_ERR_SEC_ITEM_NOT_FOUND = -25300


def _load_security_framework():
    """Load the macOS Security framework. The secret never enters argv."""
    if sys.platform != "darwin":
        raise SecretStoreError("macOS Keychain is only available on macOS.")
    library = ctypes.CDLL("/System/Library/Frameworks/Security.framework/Security")
    core = ctypes.CDLL(
        "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
    )
    library.SecKeychainAddGenericPassword.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.SecKeychainAddGenericPassword.restype = ctypes.c_int32
    library.SecKeychainFindGenericPassword.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.SecKeychainFindGenericPassword.restype = ctypes.c_int32
    library.SecKeychainItemDelete.argtypes = [ctypes.c_void_p]
    library.SecKeychainItemDelete.restype = ctypes.c_int32
    library.SecKeychainItemFreeContent.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    library.SecKeychainItemFreeContent.restype = ctypes.c_int32
    core.CFRelease.argtypes = [ctypes.c_void_p]
    core.CFRelease.restype = None
    library.CFRelease = core.CFRelease
    return library


def _release_keychain_item(library, item: ctypes.c_void_p) -> None:
    if item and item.value:
        library.CFRelease(item)


def _keychain_add(account: str, value: str) -> int:
    library = _load_security_framework()
    service = _SERVICE.encode("utf-8")
    account_bytes = account.encode("utf-8")
    secret = ctypes.create_string_buffer(value.encode("utf-8"))
    item = ctypes.c_void_p()
    status = library.SecKeychainAddGenericPassword(
        None,
        len(service),
        service,
        len(account_bytes),
        account_bytes,
        len(secret) - 1,
        ctypes.cast(secret, ctypes.c_void_p),
        ctypes.byref(item),
    )
    _release_keychain_item(library, item)
    return int(status)


def _keychain_find(account: str) -> str:
    library = _load_security_framework()
    service = _SERVICE.encode("utf-8")
    account_bytes = account.encode("utf-8")
    length = ctypes.c_uint32()
    data = ctypes.c_void_p()
    item = ctypes.c_void_p()
    status = library.SecKeychainFindGenericPassword(
        None,
        len(service),
        service,
        len(account_bytes),
        account_bytes,
        ctypes.byref(length),
        ctypes.byref(data),
        ctypes.byref(item),
    )
    try:
        if int(status) == _ERR_SEC_ITEM_NOT_FOUND:
            return ""
        if int(status) != 0 or not data.value:
            raise SecretStoreError(f"macOS Keychain read failed ({int(status)}).")
        raw = ctypes.string_at(data.value, int(length.value))
        return raw.decode("utf-8")
    finally:
        if data.value:
            library.SecKeychainItemFreeContent(None, data)
        _release_keychain_item(library, item)


def _keychain_delete(account: str) -> int:
    library = _load_security_framework()
    service = _SERVICE.encode("utf-8")
    account_bytes = account.encode("utf-8")
    item = ctypes.c_void_p()
    status = library.SecKeychainFindGenericPassword(
        None,
        len(service),
        service,
        len(account_bytes),
        account_bytes,
        None,
        None,
        ctypes.byref(item),
    )
    if int(status) == _ERR_SEC_ITEM_NOT_FOUND:
        return 0
    if int(status) != 0:
        return int(status)
    try:
        return int(library.SecKeychainItemDelete(item))
    finally:
        _release_keychain_item(library, item)


def _macos_set(account: str, value: str) -> None:
    if not value:
        status = _keychain_delete(account)
    else:
        status = _keychain_add(account, value)
        if status == _ERR_SEC_DUPLICATE_ITEM:
            removed = _keychain_delete(account)
            if removed not in (0, _ERR_SEC_ITEM_NOT_FOUND):
                raise SecretStoreError(f"macOS Keychain update failed ({removed}).")
            status = _keychain_add(account, value)
    if status not in (0, _ERR_SEC_ITEM_NOT_FOUND):
        raise SecretStoreError(f"macOS Keychain operation failed ({int(status)}).")


def _macos_get(account: str) -> str:
    return _keychain_find(account)


def _save_secret_values(openai_key: str, hf_token: str) -> None:
    backend = secure_storage_backend()
    if backend == "windows-dpapi":
        plaintext = json.dumps(
            {
                "schema_version": _SCHEMA_VERSION,
                "openai_key": openai_key,
                "hf_token": hf_token,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        encrypted = _windows_dpapi(plaintext, decrypt=False)
        _write_private_payload(
            lea_paths.get_credential_store_path(),
            {
                "schema_version": _SCHEMA_VERSION,
                "backend": backend,
                "ciphertext": base64.b64encode(encrypted).decode("ascii"),
            },
        )
        return
    if backend == "macos-keychain":
        _macos_set(_OPENAI_ACCOUNT, openai_key)
        _macos_set(_HF_ACCOUNT, hf_token)
        return
    raise SecretStoreError(
        "Secure credential persistence is unavailable on this platform; "
        "use environment variables or session-only fields."
    )


def _load_secret_values() -> tuple[str, str]:
    backend = secure_storage_backend()
    if backend == "windows-dpapi":
        path = lea_paths.get_credential_store_path()
        if not path.is_file():
            return "", ""
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if (
                not isinstance(payload, dict)
                or payload.get("schema_version") != _SCHEMA_VERSION
                or payload.get("backend") != backend
            ):
                raise ValueError("Unexpected credential-store schema or backend.")
            encrypted = base64.b64decode(payload["ciphertext"], validate=True)
            plaintext = _windows_dpapi(encrypted, decrypt=True)
            decoded = json.loads(plaintext.decode("utf-8"))
            if (
                not isinstance(decoded, dict)
                or decoded.get("schema_version") != _SCHEMA_VERSION
            ):
                raise ValueError("Unexpected decrypted credential schema.")
        except (
            OSError,
            KeyError,
            TypeError,
            UnicodeDecodeError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            raise SecretStoreError("Stored Windows credentials are unreadable.") from exc
        return (
            str(decoded.get("openai_key") or ""),
            str(decoded.get("hf_token") or ""),
        )
    if backend == "macos-keychain":
        return _macos_get(_OPENAI_ACCOUNT), _macos_get(_HF_ACCOUNT)
    return "", ""


def save_token_state(
    *,
    openai_key: str,
    hf_token: str,
    remember_tokens: bool,
) -> None:
    """Persist secrets in the OS-backed store and preferences separately."""
    if not remember_tokens:
        clear_token_state()
        return
    _save_secret_values(openai_key.strip(), hf_token.strip())
    _write_private_payload(
        lea_paths.get_token_preferences_path(),
        {
            "schema_version": _SCHEMA_VERSION,
            "backend": secure_storage_backend(),
            "remember_tokens": True,
        },
    )
    lea_paths.get_token_cache_path().unlink(missing_ok=True)


def _read_preferences() -> dict:
    path = lea_paths.get_token_preferences_path()
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SecretStoreError("Stored credential preferences are unreadable.") from exc
    except json.JSONDecodeError as exc:
        raise SecretStoreError("Stored credential preferences are malformed.") from exc
    if not isinstance(payload, dict):
        raise SecretStoreError("Stored credential preferences must be a JSON object.")
    if payload.get("schema_version") != _SCHEMA_VERSION:
        raise SecretStoreError("Stored credential preferences use an unsupported schema.")
    if payload.get("backend") != secure_storage_backend():
        raise SecretStoreError(
            "Stored credential preferences belong to a different secure-storage backend."
        )
    return payload


def _discard_legacy_plaintext(legacy: Path) -> None:
    try:
        legacy.unlink(missing_ok=True)
    except OSError as exc:
        raise SecretStoreError(
            "The old plaintext credential file could not be removed. "
            f"Delete {legacy.name} and enter the keys again."
        ) from exc


def _migrate_legacy_plaintext() -> dict | None:
    legacy = lea_paths.get_token_cache_path()
    if not legacy.is_file():
        return None
    if not secure_storage_available():
        _discard_legacy_plaintext(legacy)
        raise SecretStoreError(
            "Secure credential storage is unavailable, so the old plaintext "
            "credential file was removed. Enter the keys again for this session."
        )
    try:
        payload = json.loads(legacy.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SecretStoreError("Legacy plaintext credentials are unreadable.") from exc
    except json.JSONDecodeError as exc:
        try:
            legacy.unlink()
        except OSError as remove_exc:
            raise SecretStoreError(
                "Legacy plaintext credentials are malformed and could not be removed."
            ) from remove_exc
        raise SecretStoreError(
            "Malformed legacy plaintext credentials were removed; re-enter credentials."
        ) from exc
    if not isinstance(payload, dict):
        try:
            legacy.unlink(missing_ok=True)
        except OSError as remove_exc:
            raise SecretStoreError(
                "Invalid legacy plaintext credentials could not be removed."
            ) from remove_exc
        raise SecretStoreError(
            "Invalid legacy plaintext credentials were removed; re-enter credentials."
        )
    if not payload.get("remember_tokens"):
        legacy.unlink(missing_ok=True)
        return None
    save_token_state(
        openai_key=str(payload.get("openai_key") or ""),
        hf_token=str(payload.get("hf_token") or ""),
        remember_tokens=True,
    )
    return payload


def load_token_state() -> dict:
    """Load remembered state and migrate any legacy plaintext file once."""
    migrated = _migrate_legacy_plaintext()
    preferences = _read_preferences()
    remember = bool(preferences.get("remember_tokens"))
    if not remember:
        return {
            "openai_key": "",
            "hf_token": "",
            "remember_tokens": False,
        }
    openai_key, hf_token = _load_secret_values()
    return {
        "openai_key": openai_key,
        "hf_token": hf_token,
        "remember_tokens": True,
    }


def clear_token_state() -> None:
    """Delete secure credentials, non-secret preferences, and legacy plaintext."""
    backend = secure_storage_backend()
    if backend == "macos-keychain":
        _macos_set(_OPENAI_ACCOUNT, "")
        _macos_set(_HF_ACCOUNT, "")
    for path in (
        lea_paths.get_credential_store_path(),
        lea_paths.get_token_preferences_path(),
        lea_paths.get_token_cache_path(),
    ):
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            raise SecretStoreError(f"Could not delete stored credential state: {path}") from exc
