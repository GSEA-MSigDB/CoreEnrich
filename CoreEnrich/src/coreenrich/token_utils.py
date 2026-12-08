"""Token estimation helper using tiktoken with a safe fallback.

Provides utilities to estimate token counts for system and user prompts.
When a loaded llama.cpp client is available, prefer its GGUF tokenizer.

The cl100k_base vocabulary is bundled. Tiktoken is not allowed to download
another encoding.
"""
import hashlib
import os
import shutil
from math import ceil
from pathlib import Path
from typing import Any, Optional, Dict

_cached_encodings: Dict[str, object] = {}
_TIKTOKEN_CACHE = Path(__file__).resolve().parent / "data" / "tiktoken"
_fallback_logged = False
_tiktoken_cache_prepared = False


def _configure_tiktoken() -> None:
    """Stage bundled vocab into a writable cache and point tiktoken to it."""
    global _tiktoken_cache_prepared
    if _tiktoken_cache_prepared:
        return

    source_dir = _TIKTOKEN_CACHE
    if not source_dir.is_dir():
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(source_dir))
        _tiktoken_cache_prepared = True
        return

    target_dir = source_dir
    try:
        from coreenrich.lea_paths import app_writable_root

        target_dir = app_writable_root() / "tiktoken_cache"
        target_dir.mkdir(parents=True, exist_ok=True)
        for src in source_dir.iterdir():
            if not src.is_file():
                continue
            dst = target_dir / src.name
            if dst.is_file() and dst.stat().st_size == src.stat().st_size:
                continue
            shutil.copy2(src, dst)
    except Exception:
        # If writable staging fails, use package data path directly.
        target_dir = source_dir

    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(target_dir))
    _tiktoken_cache_prepared = True


def _log_token_estimate_fallback() -> None:
    global _fallback_logged
    if _fallback_logged:
        return
    _fallback_logged = True
    try:
        from coreenrich.lea_io import diag

        diag(
            "Token estimate used the character heuristic because the bundled "
            "tokenizer was unavailable."
        )
    except Exception:
        return

PROMPT_NCTX_OUTPUT_RESERVE_FRAC = 0.15
PROMPT_NCTX_TEMPLATE_OVERHEAD = 64


class InsufficientContextError(ValueError):
    """Raised when n_ctx cannot hold the prompt plus the completion reserve."""


def _get_encoding(model: Optional[str] = None):
    _configure_tiktoken()
    try:
        import tiktoken
    except Exception:
        return None

    # Prefer encoding_for_model when a model name is provided and recognized.
    try:
        if model:
            try:
                enc = tiktoken.encoding_for_model(model)
                return enc
            except Exception:
                pass
        # Fallback to a general-purpose tokenizer
        try:
            enc = tiktoken.get_encoding("cl100k_base")
            return enc
        except Exception:
            # Last-resort: try the one that often exists on older tiktoken
            try:
                enc = tiktoken.get_encoding("p50k_base")
                return enc
            except Exception:
                return None
    except Exception:
        return None


def estimate_tokens(text: str, model: Optional[str] = None) -> int:
    """Estimate token count for a single string using tiktoken.

    Returns an integer token count. If tiktoken is unavailable, falls back
    to a simple whitespace-based heuristic.
    """
    if not text:
        return 0
    enc = _get_encoding(model)
    if enc is None:
        _log_token_estimate_fallback()
        # Fallback heuristic: assume ~1 token per 4 characters (conservative)
        return max(1, int(len(text) / 4))
    try:
        toks = enc.encode(text)
        return len(toks)
    except Exception:
        _log_token_estimate_fallback()
        return max(1, int(len(text) / 4))


def estimate_prompt_tokens(system_prompt: str, user_prompt: str, model: Optional[str] = None) -> Dict[str, int]:
    """Estimate tokens for both system and user prompts and return a dict.

    Returned keys: `system_tokens`, `user_tokens`, `total_tokens`.
    """
    s = estimate_tokens(system_prompt or "", model=model)
    u = estimate_tokens(user_prompt or "", model=model)
    return {"system_tokens": int(s), "user_tokens": int(u), "total_tokens": int(s + u)}


def _llama_tokenize(client: Any, text: str) -> list | None:
    """Return token ids from a llama.cpp client, or None if unavailable."""
    if client is None or not text:
        return None
    tokenize = getattr(client, "tokenize", None)
    if not callable(tokenize):
        inner = getattr(client, "_llm", None)
        tokenize = getattr(inner, "tokenize", None) if inner is not None else None
    if not callable(tokenize):
        return None
    data = text.encode("utf-8")
    try:
        try:
            toks = tokenize(data, add_bos=False)
        except TypeError:
            toks = tokenize(data)
        return list(toks)
    except Exception:
        return None


def count_tokens_with_model(
    text: str, client: Any = None, model: Optional[str] = None
) -> int:
    """Count tokens with the loaded GGUF tokenizer when present, else tiktoken."""
    if not text:
        return 0
    toks = _llama_tokenize(client, text)
    if toks is not None:
        return len(toks)
    return estimate_tokens(text, model=model)


def _render_chat_prompt(
    system_prompt: str,
    user_prompt: str,
    client: Any,
    chat_template_kwargs: dict | None,
) -> str | None:
    """Render messages with an available model chat-template implementation."""
    if client is None:
        return None
    messages = [
        {"role": "system", "content": system_prompt or ""},
        {"role": "user", "content": user_prompt or ""},
    ]
    targets = [client]
    inner = getattr(client, "_llm", None)
    if inner is not None and inner is not client:
        targets.append(inner)
    template_kwargs = dict(chat_template_kwargs or {})
    for target in targets:
        apply_template = getattr(target, "apply_chat_template", None)
        if not callable(apply_template):
            continue
        attempts = [
            {
                "tokenize": False,
                "add_generation_prompt": True,
                **template_kwargs,
            },
            {"add_generation_prompt": True, **template_kwargs},
            {"tokenize": False, "add_generation_prompt": True},
            {"add_generation_prompt": True},
        ]
        for kwargs in attempts:
            try:
                rendered = apply_template(messages, **kwargs)
            except (TypeError, ValueError):
                continue
            except Exception:
                break
            if isinstance(rendered, bytes):
                return rendered.decode("utf-8", errors="replace")
            if isinstance(rendered, str):
                return rendered
    return None


def count_chat_prompt_tokens(
    system_prompt: str,
    user_prompt: str,
    client: Any = None,
    model: Optional[str] = None,
    chat_template_kwargs: dict | None = None,
) -> int:
    """Count tokens for a system+user pair, including chat-template overhead."""
    rendered = _render_chat_prompt(
        system_prompt,
        user_prompt,
        client,
        chat_template_kwargs,
    )
    if rendered is not None:
        return count_tokens_with_model(rendered, client=client, model=model)

    combined = f"{system_prompt or ''}\n{user_prompt or ''}"
    counted = count_tokens_with_model(combined, client=client, model=model)
    if client is not None and _llama_tokenize(client, combined) is not None:
        return counted + PROMPT_NCTX_TEMPLATE_OVERHEAD
    meta = estimate_prompt_tokens(system_prompt or "", user_prompt or "", model=model)
    return int(meta["total_tokens"]) + PROMPT_NCTX_TEMPLATE_OVERHEAD


def completion_reserve_for_prompt_tokens(prompt_tokens: int) -> int:
    """Completion tokens to reserve: 15% of the prompt, at least 1."""
    return max(1, ceil(int(prompt_tokens) * PROMPT_NCTX_OUTPUT_RESERVE_FRAC))


def required_nctx_for_prompt_tokens(
    prompt_tokens: int, reserve: int | None = None
) -> int:
    """Minimum n_ctx that can hold ``prompt_tokens`` plus a completion reserve.

    ``prompt_tokens`` should already include chat-template overhead from
    ``count_chat_prompt_tokens``. The reserve defaults to 15% of the prompt.
    """
    if reserve is None:
        reserve = completion_reserve_for_prompt_tokens(prompt_tokens)
    return max(1, int(prompt_tokens) + int(reserve))


def output_token_budget(
    n_ctx: int,
    prompt_tokens: int,
) -> int:
    """Return the remaining context available for generation.

    Requires the same 15% completion reserve used when selecting an ``n_ctx``
    candidate.
    """
    reserve = completion_reserve_for_prompt_tokens(prompt_tokens)
    remaining = int(n_ctx) - int(prompt_tokens)
    if remaining < reserve:
        raise InsufficientContextError(
            f"Prompt needs {int(prompt_tokens)} tokens plus at least "
            f"{reserve} completion tokens, but n_ctx is {int(n_ctx)}."
        )
    return remaining
