"""Strict model identifiers shared by catalog, cache, and download code."""

from __future__ import annotations

import re


_HF_REPO_SEGMENT_RE = re.compile(
    r"^[A-Za-z0-9_](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9_])?$"
)
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def validate_hf_model_repo_id(repo_id: object) -> str:
    """Return a strict ``owner/repo`` Hugging Face model identifier.

    Repository identifiers cross network and filesystem trust boundaries.
    Accept only the ASCII syntax supported by the Hub and exactly two
    non-empty path segments.
    """
    if not isinstance(repo_id, str):
        raise ValueError("Hugging Face model repo_id must be a string.")
    text = repo_id
    if not text or text != text.strip():
        raise ValueError("Hugging Face model repo_id must be exactly 'owner/repo'.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise ValueError("Hugging Face model repo_id cannot contain control characters.")
    if "\\" in text or ":" in text:
        raise ValueError(
            "Hugging Face model repo_id cannot contain backslashes or drive syntax."
        )
    if text.startswith("/") or text.endswith("/") or text.count("/") != 1:
        raise ValueError("Hugging Face model repo_id must be exactly 'owner/repo'.")

    owner, repo = text.split("/")
    for segment in (owner, repo):
        if (
            segment in {"", ".", ".."}
            or ".." in segment
            or "--" in segment
            or _HF_REPO_SEGMENT_RE.fullmatch(segment) is None
        ):
            raise ValueError(
                "Hugging Face model repo_id contains an unsupported owner or repo name."
            )
    return text


def normalize_immutable_revision(revision: object) -> str | None:
    """Return a lowercase immutable Hub commit, or ``None``."""
    text = str(revision or "").strip().lower()
    return text if _COMMIT_RE.fullmatch(text) else None


def normalize_sha256(digest: object) -> str | None:
    """Return a lowercase SHA-256 digest, or ``None``."""
    text = str(digest or "").strip().lower()
    return text if _SHA256_RE.fullmatch(text) else None
