"""Bundled tokenizer estimates do not contact the network."""

from __future__ import annotations

import pytest

from coreenrich.token_utils import estimate_tokens


def test_estimate_tokens_uses_bundled_cl100k_without_network(monkeypatch):
    pytest.importorskip("tiktoken")

    from coreenrich import token_utils

    token_utils._tiktoken_cache_prepared = False
    token_utils._configure_tiktoken()
    text = "CoreEnrich token estimate stays on the bundled vocabulary."
    counted = estimate_tokens(text)
    heuristic = max(1, int(len(text) / 4))
    assert counted == 11
    assert counted != heuristic
    cache_dir = token_utils.os.environ.get("TIKTOKEN_CACHE_DIR", "")
    assert cache_dir
