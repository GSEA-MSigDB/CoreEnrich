"""Token estimation helper using tiktoken with a safe fallback.

Provides utilities to estimate token counts for system and user prompts.
"""
from typing import Optional, Dict

_cached_encodings: Dict[str, object] = {}


def _get_encoding(model: Optional[str] = None):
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
        # Fallback heuristic: assume ~1 token per 4 characters (conservative)
        return max(1, int(len(text) / 4))
    try:
        toks = enc.encode(text)
        return len(toks)
    except Exception:
        # graceful fallback
        return max(1, int(len(text) / 4))


def estimate_prompt_tokens(system_prompt: str, user_prompt: str, model: Optional[str] = None) -> Dict[str, int]:
    """Estimate tokens for both system and user prompts and return a dict.

    Returned keys: `system_tokens`, `user_tokens`, `total_tokens`.
    """
    s = estimate_tokens(system_prompt or "", model=model)
    u = estimate_tokens(user_prompt or "", model=model)
    return {"system_tokens": int(s), "user_tokens": int(u), "total_tokens": int(s + u)}
