"""Central model catalog used by CLI/runtime, GUI, and packaging metadata."""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Dict
from coreenrich import lea_paths

DEFAULT_LLAMACPP_MODELS = {
    "gemma4-e2b": {
        "repo_id": "google/gemma-4-E2B-it-qat-q4_0-gguf",
        "filename": "gemma-4-E2B_q4_0-it.gguf",
        "default_temperature": 0.01,
    },
    "gemma4-e4b": {
        "repo_id": "google/gemma-4-E4B-it-qat-q4_0-gguf",
        "filename": "gemma-4-E4B_q4_0-it.gguf",
        "default_temperature": 0.01,
    },
    "gemma4-12b": {
        "repo_id": "google/gemma-4-12B-it-qat-q4_0-gguf",
        "filename": "gemma-4-12b-it-qat-q4_0.gguf",
        "default_temperature": 0.01,
    },
    "gemma4-26b-a4b": {
        "repo_id": "google/gemma-4-26B-A4B-it-qat-q4_0-gguf",
        "filename": "gemma-4-26B_q4_0-it.gguf",
        "default_temperature": 0.01,
    },
    "gemma4-31b": {
        "repo_id": "google/gemma-4-31B-it-qat-q4_0-gguf",
        "filename": "gemma-4-31B_q4_0-it.gguf",
        "default_temperature": 0.01,
    },
    "phi4": {
        "repo_id": "lmstudio-community/Phi-4-mini-reasoning-GGUF",
        "filename": "Phi-4-mini-reasoning-Q8_0.gguf",
        "default_temperature": 0.01,
    },
    "glm-4.7-flash": {
        "repo_id": "unsloth/GLM-4.7-Flash-GGUF",
        "filename": "GLM-4.7-Flash-UD-Q4_K_XL.gguf",
        "default_temperature": 0.01,
    },
    "qwen3.6-27b": {
        "repo_id": "unsloth/Qwen3.6-27B-GGUF",
        "filename": "Qwen3.6-27B-UD-Q4_K_XL.gguf",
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

OPENAI_OFFERED_MODELS = ["gpt-5.5", "gpt-5.4", "gpt-5.4-mini"]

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
    repo_id = str(raw.get("repo_id", "")).strip()
    filename = str(raw.get("filename", "")).strip()
    if not repo_id or "/" not in repo_id:
        raise ValueError("repo_id must look like 'owner/repo'.")
    if not filename:
        raise ValueError("filename is required.")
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
    m = str(raw.get("min_llama_cpp_python", "")).strip()
    if m:
        out["min_llama_cpp_python"] = m
    for opt in (
        "llama_flash_attn",
        "top_p",
        "min_p",
        "repeat_penalty",
        "chat_template_kwargs",
        "llama_kv_q8",
    ):
        if opt in raw:
            if opt == "chat_template_kwargs":
                val = raw.get(opt)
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
                out[opt] = parsed
            else:
                out[opt] = raw.get(opt)
    return out


def _load_model_path_map() -> Dict[str, dict[str, Any]]:
    path = _model_path_map_path()
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(payload, dict):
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
    """Persist a repository-scoped model artifact identity record."""
    try:
        if not repo_id or not path:
            return False
        mp = _load_model_path_map()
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
        mp[str(repo_id)] = record
        _save_model_path_map(mp)
        return True
    except Exception:
        return False


def get_downloaded_model_record(repo_id: str) -> dict[str, Any] | None:
    """Return a copy of a repository's persisted artifact identity record."""
    try:
        if not repo_id:
            return None
        record = _load_model_path_map().get(str(repo_id))
        return dict(record) if isinstance(record, dict) else None
    except Exception:
        return None


def get_downloaded_model_path(repo_id: str) -> str | None:
    """Return a previously-recorded downloaded model path for `repo_id`, or None."""
    record = get_downloaded_model_record(repo_id)
    if record and record.get("path"):
        return str(record["path"])
    return None


def remove_downloaded_model_path(repo_id: str) -> None:
    """Drop a persisted repo_id -> path mapping."""
    try:
        if not repo_id:
            return
        mp = _load_model_path_map()
        if str(repo_id) not in mp:
            return
        del mp[str(repo_id)]
        _save_model_path_map(mp)
    except Exception:
        return


def load_custom_llamacpp_models() -> Dict[str, dict]:
    path = _custom_models_path()
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(models, indent=2), encoding="utf-8")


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

    # Keep OpenAI offerings unique in case of accidental duplicates.
    for key in OPENAI_OFFERED_MODELS:
        if key not in offered:
            offered.append(key)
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
    hf_token: str = "",
) -> str:
    # Register metadata for the Model Manager UI.
    # The runtime loader determines the actual effective context when the model is loaded
    # based on available memory and the model's GGUF metadata.
    canonical = _safe_model_key(canonical_name)
    entry = _normalize_model_entry(
        {
            "repo_id": repo_id,
            "filename": filename,
            "default_temperature": default_temperature,
        }
    )
    custom = load_custom_llamacpp_models()
    custom[canonical] = entry
    _save_custom_llamacpp_models(custom)
    reload_model_catalog()
    return canonical


def unregister_custom_llamacpp_model(canonical_name: str) -> None:
    custom = load_custom_llamacpp_models()
    if canonical_name in custom:
        del custom[canonical_name]
        _save_custom_llamacpp_models(custom)
        reload_model_catalog()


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
    """Return True for known or gpt-* OpenAI model identifiers."""
    if not model:
        return False
    name = str(model).strip()
    return name in OPENAI_OFFERED_MODELS or name.lower().startswith("gpt-")

