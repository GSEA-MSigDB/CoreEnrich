"""Bundled tokenizer estimates do not contact the network."""

from __future__ import annotations

import pytest

from coreenrich.token_utils import estimate_tokens


def test_estimate_tokens_uses_bundled_cl100k_without_network(monkeypatch):
    pytest.importorskip("tiktoken")

    def fail_get(*_args, **_kwargs):
        raise AssertionError("tokenizer download")

    monkeypatch.setattr("requests.get", fail_get, raising=False)
    import tiktoken.load as load

    monkeypatch.setattr(load, "read_file", fail_get)
    from coreenrich import token_utils

    token_utils._tiktoken_reader_installed = False
    token_utils._configure_tiktoken()
    text = "CoreEnrich token estimate stays on the bundled vocabulary."
    counted = estimate_tokens(text)
    heuristic = max(1, int(len(text) / 4))
    assert counted == 11
    assert counted != heuristic
    with pytest.raises(FileNotFoundError):
        load.read_file("https://example.invalid/missing.tiktoken")
