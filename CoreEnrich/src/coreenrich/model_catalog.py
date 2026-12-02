"""Central model catalog used by CLI/runtime, GUI, and packaging metadata.

Each local model ``revision`` is an immutable Hugging Face commit SHA. To
update a model, replace that SHA after confirming ``filename`` still exists
at the new commit. Do not pin branch names such as ``main``.
"""

from __future__ import annotations

import ast
import json
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict
from urllib.parse import unquote, urlparse

from coreenrich import lea_paths
from coreenrich.model_identity import (
    normalize_immutable_revision,
    normalize_sha256,
    validate_hf_model_repo_id,
)

_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_PATH_MAP_SEP = "\n"


class CatalogPinConflict(ValueError):
    """Two catalog rows name different commits for one repository file."""


class CatalogDigestConflict(ValueError):
    """Two catalog rows name different SHA-256 pins for one repository file."""


def _model_file_key(repo_id: str, filename: str) -> str:
    return f"{validate_hf_model_repo_id(repo_id)}{_PATH_MAP_SEP}{filename}"


def _record_matches_filename(record: dict, filename: str | None) -> bool:
    if not filename:
        return True
    wanted = str(filename).replace("\\", "/").lstrip("/").lower()
    recorded = str(record.get("filename") or "").replace("\\", "/").lstrip("/").lower()
    if recorded:
        return recorded == wanted
    normalized = str(record.get("path") or "").replace("\\", "/").rstrip("/").lower()
    return bool(wanted) and (
        normalized.endswith("/" + wanted) or normalized.endswith(wanted)
    )


def _records_for_repo(cache: dict, repo_id: str) -> list[tuple[str, dict]]:
    """Legacy repo key plus every file key for that repository."""
    repo_id = validate_hf_model_repo_id(repo_id)
    found: list[tuple[str, dict]] = []
    legacy = cache.get(repo_id)
    if isinstance(legacy, dict):
        found.append((repo_id, legacy))
    prefix = f"{repo_id}{_PATH_MAP_SEP}"
    for key, value in cache.items():
        if isinstance(value, dict) and str(key).startswith(prefix):
            found.append((str(key), value))
    return found


def parse_huggingface_model_reference(
    text: str,
) -> tuple[str, str | None, str | None]:
    """Return ``(repo_id, filename, revision)`` from a repo id or Hub URL.

    File URLs look like ``/owner/repo/resolve/<revision>/<file>``. The
    revision segment is not part of the filename. Only a 40-character commit
    SHA is returned; branch names such as ``main`` are dropped.
    """
    raw = (text or "").strip()
    if not raw:
        return "", None, None
    parsed = urlparse(raw)
    if parsed.scheme and parsed.netloc:
        host = parsed.netloc.lower()
        if host in {"huggingface.co", "hf.co"} or host.endswith(
            (".huggingface.co", ".hf.co")
        ):
            path_text = parsed.path[1:] if parsed.path.startswith("/") else parsed.path
            if path_text.startswith("/"):
                raise ValueError(
                    "Hugging Face model repo_id must not contain empty path segments."
                )
            parts = path_text.split("/")
            if len(parts) >= 2:
                repo_id = validate_hf_model_repo_id(f"{parts[0]}/{parts[1]}")
                marker = next(
                    (name for name in ("resolve", "blob") if name in parts),
                    None,
                )
                if marker is not None:
                    tail = parts[parts.index(marker) + 1 :]
                    if len(tail) >= 2:
                        revision = unquote(tail[0]).strip().lower()
                        filename = unquote("/".join(tail[1:]))
                        stored = revision if _COMMIT_RE.fullmatch(revision) else None
                        return repo_id, filename, stored
                    return repo_id, None, None
                if len(parts) > 2:
                    return repo_id, unquote("/".join(parts[2:])), None
                return repo_id, None, None
    return validate_hf_model_repo_id(raw), None, None

DEFAULT_LLAMACPP_MODELS = {
    "gemma4-e2b": {
        "repo_id": "google/gemma-4-E2B-it-qat-q4_0-gguf",
        "filename": "gemma-4-E2B_q4_0-it.gguf",
        "revision": "675cff42a74c774d6cb76f76d8eacb49b48c9b93",
        "sha256": "fa401b55b07ee70a54c6dae3903c783a6e65064312529ea57175cb5f8dec6634",
        "default_temperature": 0.01,
    },
    "gemma4-e4b": {
        "repo_id": "google/gemma-4-E4B-it-qat-q4_0-gguf",
        "filename": "gemma-4-E4B_q4_0-it.gguf",
        "revision": "4b4a2c1d584be7264f87aac328a1bc739ce81b6c",
        "sha256": "676c35070db6dbe52f93e9c864ee0fba4eddea94b9c875d9cb10daff453fbaee",
        "default_temperature": 0.01,
    },
    "gemma4-12b": {
        "repo_id": "google/gemma-4-12B-it-qat-q4_0-gguf",
        "filename": "gemma-4-12b-it-qat-q4_0.gguf",
        "revision": "29d097773436b69ff9feafd636ab4cf873786537",
        "sha256": "93567e57a8fe10b23569b9d9ec38cd005deedf71e29477c421a4b83f418a538b",
        "default_temperature": 0.01,
    },
    "gemma4-26b-a4b": {
        "repo_id": "google/gemma-4-26B-A4B-it-qat-q4_0-gguf",
        "filename": "gemma-4-26B_q4_0-it.gguf",
        "revision": "d1c082be9cf3c8a514acf63b8761f4b41935842e",
        "sha256": "3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d",
        "default_temperature": 0.01,
    },
    "gemma4-31b": {
        "repo_id": "google/gemma-4-31B-it-qat-q4_0-gguf",
        "filename": "gemma-4-31B_q4_0-it.gguf",
        "revision": "59dde24573e7e61570dba08b18a2e1fe246955ed",
        "sha256": "179cfb99212709597eae5929112cfca677e1bbf566178b479ae1da0c4772874b",
        "default_temperature": 0.01,
    },
    "phi4": {
        "repo_id": "lmstudio-community/Phi-4-mini-reasoning-GGUF",
        "filename": "Phi-4-mini-reasoning-Q8_0.gguf",
        "revision": "70c2a48a2018ea49c7c4f8de77b2b073babf794d",
        "sha256": "d709abf9ba3ab5cab68aefc52688e2cd373866afacea22bcde8883a5b760acb7",
        "default_temperature": 0.01,
    },
    "glm-4.7-flash": {
        "repo_id": "unsloth/GLM-4.7-Flash-GGUF",
        "filename": "GLM-4.7-Flash-UD-Q4_K_XL.gguf",
        "revision": "0d32489ecb9db6d2a4fc93bd27ef01519f95474d",
        "sha256": "b0d4fbc1211f891b4cfbf2a497160bfe06a49412420068904d426b7a13f4ba7f",
        "default_temperature": 0.01,
    },
    "qwen3.6-27b": {
        "repo_id": "unsloth/Qwen3.6-27B-GGUF",
        "filename": "Qwen3.6-27B-UD-Q4_K_XL.gguf",
        "revision": "82d411acf4a06cfb8d9b073a5211bf410bfc29bf",
        "sha256": "ff6941ded525b34eb159496762c29dd0ec6e71dc31b74d57e75d871a03eec259",
        "default_temperature": 0.01,
        "chat_template_kwargs": {"preserve_thinking": True, "enable_thinking": True},
    },
}

MODEL_ALIASES = {
    "gemma4-e2b": "gemma4-e2b",
    "gemma4-e4b": "gemma4-e4b",
    "gemma4-12b": "gemma4-12b",
    "gemma4-26b-a4b": "gemma4-26b-a4b",
    "gemma4-31b": "gemma4-31b",
    "gemma4e2b": "gemma4-e2b",
    "gemma4e4b": "gemma4-e4b",
    "gemma412b": "gemma4-12b",
    "gemma426ba4b": "gemma4-26b-a4b",
    "gemma431b": "gemma4-31b",
    "phi4": "phi4",
    "phi4mini": "phi4",
    "phi4-mini": "phi4",
    "glm4.7flash": "glm-4.7-flash",
    "glm-4.7-flash": "glm-4.7-flash",
    "glm47": "glm-4.7-flash",
    "qwen36": "qwen3.6-27b",
    "qwen3.6": "qwen3.6-27b",
    "qwen3.6-27b": "qwen3.6-27b",
}

_OPENAI_MODELS_URL = "https://api.openai.com/v1/models"
_OPENAI_LIST_TIMEOUT_SECONDS = 8
# GET /v1/models lists every model on the account. Chat ids are gpt-*,
# chatgpt-*, and numbered o-series releases (o1, o3, o4, ...).
_OPENAI_CHAT_ID = re.compile(r"^(?:gpt-|chatgpt-|o\d)")
_OPENAI_EXCLUDED_ID_PARTS = (
    "embed",
    "whisper",
    "tts",
    "dall-e",
    "moderation",
    "realtime",
    "transcrib",
    "audio",
    "image",
    "davinci",
    "babbage",
    "instruct",
)

_DEFAULT_OFFERED_LOCAL = ["gemma4-e2b", "gemma4-e4b", "gemma4-12b",
                          "gemma4-26b-a4b", "gemma4-31b", "phi4-mini", "glm-4.7-flash", "qwen3.6-27b"]


def _custom_models_path():
    return lea_paths.get_custom_models_path()


def _model_path_map_path():
    return lea_paths.get_model_paths_map_path()


def _safe_model_key(name: str) -> str:
    s = (name or "").strip().lower()
    if not s:
        raise ValueError("Model name is required.")
    s = re.sub(r"[^a-z0-9._-]+", "-", s)
    s = re.sub(r"-{2,}", "-", s).strip("-")
    if not s:
        raise ValueError("Model name must contain alphanumeric characters.")
    return s


def _normalize_model_entry(raw: dict) -> dict:
    repo_id = validate_hf_model_repo_id(raw.get("repo_id", ""))
    filename = str(raw.get("filename", "")).strip()
    from coreenrich.gguf_utils import safe_relative_gguf_path

    safe_filename = safe_relative_gguf_path(filename)
    if safe_filename is None:
        raise ValueError(
            "filename must be a relative .gguf path inside the model repository."
        )
    filename = safe_filename
    dt_raw = raw.get("default_temperature", 0.7)
    try:
        default_temperature = float(dt_raw)
    except Exception:
        default_temperature = 0.7

    out = {
        "repo_id": repo_id,
        "filename": filename,
        "default_temperature": default_temperature,
    }
    revision = str(raw.get("revision") or "").strip().lower()
    if revision:
        if normalize_immutable_revision(revision) is None:
            raise ValueError(
                "revision must be an immutable Hugging Face commit SHA, "
                "not a branch name."
            )
        out["revision"] = revision
    expected_sha256 = str(
        raw.get("sha256") or raw.get("expected_sha256") or ""
    ).strip().lower()
    if expected_sha256:
        if normalize_sha256(expected_sha256) is None:
            raise ValueError("expected SHA-256 must be exactly 64 hexadecimal characters.")
        out["sha256"] = expected_sha256
    m = str(raw.get("min_llama_cpp_python", "")).strip()
    if m:
        out["min_llama_cpp_python"] = m
    if "chat_template_kwargs" in raw:
        val = raw.get("chat_template_kwargs")
        if isinstance(val, str):
            try:
                parsed = json.loads(val)
            except Exception:
                try:
                    parsed = ast.literal_eval(val)
                except Exception:
                    parsed = val
        else:
            parsed = val
        out["chat_template_kwargs"] = parsed
    return out


def _read_json_object(path, *, strict: bool) -> dict:
    """Load a JSON object. A strict read raises instead of looking empty."""
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        if strict:
            raise
        return {}
    if not isinstance(payload, dict):
        if strict:
            raise ValueError(f"{path.name} is not a JSON object.")
        return {}
    return payload


def _load_model_path_map(*, strict: bool = False) -> Dict[str, dict[str, Any]]:
    path = _model_path_map_path()
    try:
        payload = _read_json_object(path, strict=strict)
    except (OSError, json.JSONDecodeError, ValueError):
        if strict:
            raise
        return {}
    if not payload:
        return {}
    out: Dict[str, dict[str, Any]] = {}
    for key, val in payload.items():
        if isinstance(val, str):
            out[str(key)] = {"path": val}
            continue
        if not isinstance(val, dict) or not val.get("path"):
            continue
        record = {
            field: val[field]
            for field in (
                "path",
                "filename",
                "revision",
                "sha256",
                "size",
                "mtime_ns",
            )
            if field in val
        }
        record["path"] = str(record["path"])
        out[str(key)] = record
    return out


def _save_model_path_map(cache: Dict[str, dict[str, Any]]) -> None:
    path = _model_path_map_path()
    lea_paths.atomic_write_json(path, cache)


def save_downloaded_model_path(
    repo_id: str,
    path: str,
    *,
    filename: str | None = None,
    revision: str | None = None,
    sha256: str | None = None,
    size: int | None = None,
    mtime_ns: int | None = None,
) -> bool:
    """Persist artifact identity for one repository file.

    A filename keys the record so a second file in the same repository does
    not replace the first. Callers that omit a filename keep the legacy
    repository-only record.
    """
    try:
        if not path:
            return False
        repo_id = validate_hf_model_repo_id(repo_id)
        mp = _load_model_path_map(strict=True)
        record: dict[str, Any] = {"path": str(path)}
        for key, value in (
            ("filename", filename),
            ("revision", revision),
            ("sha256", sha256),
            ("size", size),
            ("mtime_ns", mtime_ns),
        ):
            if value is not None and value != "":
                record[key] = value
        repo = repo_id
        if filename:
            legacy = mp.get(repo)
            if isinstance(legacy, dict):
                if _record_matches_filename(legacy, filename):
                    del mp[repo]
                else:
                    old_name = str(legacy.get("filename") or "")
                    if not old_name:
                        old_path = str(legacy.get("path") or "").replace("\\", "/")
                        old_name = old_path.rsplit("/", 1)[-1]
                    if old_name:
                        mp[_model_file_key(repo, old_name)] = legacy
                    del mp[repo]
            mp[_model_file_key(repo, str(filename))] = record
        else:
            mp[repo] = record
        _save_model_path_map(mp)
        return True
    except Exception:
        return False


def get_downloaded_model_record(
    repo_id: str, filename: str | None = None
) -> dict[str, Any] | None:
    """Return a copy of one file's artifact identity, or the sole repo record."""
    try:
        repo_id = validate_hf_model_repo_id(repo_id)
        mp = _load_model_path_map()
        repo = repo_id
        if filename:
            hit = mp.get(_model_file_key(repo, str(filename)))
            if isinstance(hit, dict):
                return dict(hit)
            legacy = mp.get(repo)
            if isinstance(legacy, dict) and _record_matches_filename(legacy, filename):
                return dict(legacy)
            return None
        legacy = mp.get(repo)
        if isinstance(legacy, dict):
            return dict(legacy)
        matches = [value for _key, value in _records_for_repo(mp, repo)]
        if len(matches) == 1:
            return dict(matches[0])
        return None
    except Exception:
        return None


def get_downloaded_model_path(
    repo_id: str, filename: str | None = None
) -> str | None:
    """Return a previously recorded path for one repository file, or None."""
    record = get_downloaded_model_record(repo_id, filename)
    if record and record.get("path"):
        return str(record["path"])
    return None


def remove_downloaded_model_path(
    repo_id: str, filename: str | None = None
) -> None:
    """Drop one file's record, or every record for the repository.

    ``filename`` leaves other files in that repository in place. Omitting it
    removes the legacy key and every file key for the repository.
    """
    try:
        repo_id = validate_hf_model_repo_id(repo_id)
        mp = _load_model_path_map(strict=True)
        repo = repo_id
        if filename:
            mp.pop(_model_file_key(repo, str(filename)), None)
            legacy = mp.get(repo)
            if isinstance(legacy, dict) and _record_matches_filename(legacy, filename):
                del mp[repo]
        else:
            for key, _value in _records_for_repo(mp, repo):
                mp.pop(key, None)
        _save_model_path_map(mp)
    except Exception:
        return


def _load_custom_model_document(*, strict: bool = False) -> dict:
    """Raw ``custom_models.json``. Invalid rows are kept for the caller."""
    return _read_json_object(_custom_models_path(), strict=strict)


def load_custom_llamacpp_models(*, strict: bool = False) -> Dict[str, dict]:
    payload = _load_custom_model_document(strict=strict)
    out: Dict[str, dict] = {}
    for key, cfg in payload.items():
        if not isinstance(cfg, dict):
            continue
        try:
            out[_safe_model_key(str(key))] = _normalize_model_entry(cfg)
        except Exception:
            continue
    return out


def _save_custom_llamacpp_models(models: Dict[str, dict]) -> None:
    path = _custom_models_path()
    lea_paths.atomic_write_json(path, models)


def _build_catalogs() -> tuple[Dict[str, dict], Dict[str, str], list[str]]:
    custom = load_custom_llamacpp_models()
    llm = {**DEFAULT_LLAMACPP_MODELS, **custom}
    aliases = dict(MODEL_ALIASES)
    for key in llm:
        aliases.setdefault(key, key)

    # Build offered local models while deduplicating alias/canonical variants
    # (for example, "gemma4e2b" and "gemma4-e2b") by canonical target.
    offered: list[str] = []
    seen_local_canonical: set[str] = set()
    for key in [*_DEFAULT_OFFERED_LOCAL, *custom.keys()]:
        canonical = aliases.get(key, key)
        if canonical not in llm or canonical in seen_local_canonical:
            continue
        offered.append(key)
        seen_local_canonical.add(canonical)

    return llm, aliases, offered


LLAMACPP_MODELS, _ALIASES_WITH_CUSTOM, OFFERED_MODELS = _build_catalogs()


def reload_model_catalog() -> None:
    global LLAMACPP_MODELS, _ALIASES_WITH_CUSTOM, OFFERED_MODELS
    LLAMACPP_MODELS, _ALIASES_WITH_CUSTOM, OFFERED_MODELS = _build_catalogs()


def register_custom_llamacpp_model(
    canonical_name: str,
    repo_id: str,
    filename: str,
    default_temperature: float = 0.01,
    revision: str | None = None,
    expected_sha256: str | None = None,
) -> str:
    # Register metadata for the Model Manager UI.
    # The runtime loader determines the actual effective context when the model is loaded
    # based on available memory and the model's GGUF metadata.
    canonical = _safe_model_key(canonical_name)
    raw_entry = {
        "repo_id": repo_id,
        "filename": filename,
        "default_temperature": default_temperature,
    }
    if revision:
        raw_entry["revision"] = revision
    if expected_sha256:
        raw_entry["sha256"] = expected_sha256
    entry = _normalize_model_entry(raw_entry)
    document = _load_custom_model_document(strict=True)
    document[canonical] = entry
    _save_custom_llamacpp_models(document)
    reload_model_catalog()
    return canonical


def unregister_custom_llamacpp_model(canonical_name: str) -> None:
    try:
        key = _safe_model_key(canonical_name)
    except ValueError:
        return
    document = _load_custom_model_document(strict=True)
    if key in document:
        del document[key]
        _save_custom_llamacpp_models(document)
        reload_model_catalog()


def pin_custom_model_revision(
    repo_id: str,
    revision: str,
    filename: str | None = None,
) -> bool:
    """Store a resolved commit on custom models that do not already have one.

    Built-in catalog pins are left unchanged. An entry that already names a
    commit is left unchanged. Rows that cannot be normalized stay on disk
    untouched.
    """
    sha = str(revision or "").strip().lower()
    try:
        repo_id = validate_hf_model_repo_id(repo_id)
    except ValueError:
        return False
    if not _COMMIT_RE.fullmatch(sha):
        return False
    wanted = str(filename or "").strip().lower()
    document = _load_custom_model_document(strict=False)
    changed = False
    for cfg in document.values():
        if not isinstance(cfg, dict):
            continue
        try:
            entry = _normalize_model_entry(cfg)
        except Exception:
            continue
        if str(entry.get("repo_id") or "") != repo_id:
            continue
        entry_filename = str(entry.get("filename") or "").strip().lower()
        if wanted and entry_filename != wanted:
            continue
        if str(entry.get("revision") or "").strip():
            continue
        cfg["revision"] = sha
        changed = True
    if not changed:
        return False
    _save_custom_llamacpp_models(document)
    reload_model_catalog()
    return True


def is_custom_model_artifact(repo_id: str, filename: str) -> bool:
    """Return whether a custom catalog row names this exact repository file."""
    try:
        repo_id = validate_hf_model_repo_id(repo_id)
    except ValueError:
        return False
    wanted = str(filename or "").strip().lower()
    return any(
        str(cfg.get("repo_id") or "") == repo_id
        and str(cfg.get("filename") or "").strip().lower() == wanted
        for cfg in load_custom_llamacpp_models().values()
    )


def pinned_revision_for_repo(
    repo_id: str, filename: str | None = None
) -> str | None:
    """Return the catalog commit SHA for one repository file.

    When ``filename`` is omitted, a pin is returned only when every matching
    catalog row agrees. Two files in one repository do not share a pin.
    Disagreement for one file raises ``CatalogPinConflict`` instead of
    following a moving branch.
    """
    repo_id = validate_hf_model_repo_id(repo_id)
    wanted = str(filename or "").strip().lower()
    revisions: list[str] = []
    for cfg in LLAMACPP_MODELS.values():
        if str(cfg.get("repo_id") or "") != repo_id:
            continue
        cfg_filename = str(cfg.get("filename") or "").strip().lower()
        if wanted and cfg_filename != wanted:
            continue
        revision = str(cfg.get("revision") or "").strip().lower()
        if _COMMIT_RE.fullmatch(revision):
            revisions.append(revision)
    unique = list(dict.fromkeys(revisions))
    if len(unique) > 1:
        file_note = f" file {wanted}" if wanted else ""
        raise CatalogPinConflict(
            f"Catalog entries for {repo_id}{file_note} name different commits "
            f"({', '.join(unique)}). Keep one commit SHA for each file."
        )
    if len(unique) == 1:
        return unique[0]
    return None


def expected_sha256_for_repo(
    repo_id: str, filename: str | None = None
) -> str | None:
    """Return the authoritative catalog SHA-256 for one repository file."""
    repo_id = validate_hf_model_repo_id(repo_id)
    wanted = str(filename or "").strip().lower()
    digests: list[str] = []
    for cfg in LLAMACPP_MODELS.values():
        if str(cfg.get("repo_id") or "") != repo_id:
            continue
        cfg_filename = str(cfg.get("filename") or "").strip().lower()
        if wanted and cfg_filename != wanted:
            continue
        digest = normalize_sha256(cfg.get("sha256"))
        if digest:
            digests.append(digest)
    unique = list(dict.fromkeys(digests))
    if len(unique) > 1:
        file_note = f" file {wanted}" if wanted else ""
        raise CatalogDigestConflict(
            f"Catalog entries for {repo_id}{file_note} name different SHA-256 "
            f"digests ({', '.join(unique)})."
        )
    return unique[0] if unique else None


def resolve_model_name(model: str) -> str:
    """Resolve alias to a canonical local model name."""
    if not model:
        return model
    return _ALIASES_WITH_CUSTOM.get(model.lower(), model)


def is_local_catalog_model(model: str) -> bool:
    """Return True when ``model`` resolves to a llama.cpp catalog entry."""
    if not model:
        return False
    return resolve_model_name(model) in LLAMACPP_MODELS


def is_openai_model_name(model: str) -> bool:
    """Return True for a chat-style OpenAI model id.

    The model menu and ``--model`` both use this check. Embeddings, speech,
    and image ids are excluded. A model list does not have to be fetched
    first, so the CLI can name a chat model directly.
    """
    name = str(model or "").strip().lower()
    if _OPENAI_CHAT_ID.match(name) is None:
        return False
    return not any(part in name for part in _OPENAI_EXCLUDED_ID_PARTS)


def offered_model_names(openai_model_ids: list[str] | None = None) -> list[str]:
    """Local catalog names, then chat ids from an OpenAI model list."""
    offered = list(OFFERED_MODELS)
    for model_id in openai_model_ids or []:
        name = str(model_id or "").strip()
        if name and name not in offered and is_openai_model_name(name):
            offered.append(name)
    return offered


def openai_chat_model_ids(payload: dict, *, today: str | None = None) -> list[str]:
    """Return chat model ids from a ``GET /v1/models`` payload, newest first.

    Models whose ``shutdown_date`` is before ``today`` (UTC ``YYYY-MM-DD``)
    are omitted. The endpoint itself does not separate chat models from
    embeddings, speech, or image models.
    """
    if today is None:
        today = datetime.now(timezone.utc).date().isoformat()
    ranked: list[tuple[int, str]] = []
    for item in payload.get("data") or []:
        if not isinstance(item, dict):
            continue
        model_id = str(item.get("id") or "").strip()
        if not is_openai_model_name(model_id):
            continue
        shutdown = item.get("shutdown_date")
        if isinstance(shutdown, str) and shutdown[:10] < today:
            continue
        try:
            created = int(item.get("created") or 0)
        except (TypeError, ValueError):
            created = 0
        ranked.append((created, model_id))
    ranked.sort(key=lambda pair: (-pair[0], pair[1]))
    return list(dict.fromkeys(model_id for _, model_id in ranked))


def fetch_openai_model_ids(
    api_key: str, timeout: float = _OPENAI_LIST_TIMEOUT_SECONDS
) -> list[str]:
    """List the account's current chat models. Raises if the key or call fails."""
    key = (api_key or "").strip()
    if not key:
        raise ValueError("An OpenAI API key is required to list models.")
    request = urllib.request.Request(
        _OPENAI_MODELS_URL,
        headers={
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(
            f"OpenAI model list failed ({exc.code}): {detail}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"OpenAI model list failed: {exc.reason}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("OpenAI model list returned an unexpected payload.")
    return openai_chat_model_ids(payload)

