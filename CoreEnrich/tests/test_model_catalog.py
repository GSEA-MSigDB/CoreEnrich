from coreenrich.model_catalog import (
    LLAMACPP_MODELS,
    OFFERED_MODELS,
    OPENAI_OFFERED_MODELS,
    is_local_catalog_model,
    is_openai_model_name,
    resolve_model_name,
)


def test_phi4_aliases_resolve_to_catalog_entry():
    assert resolve_model_name("phi4") == "phi4"
    assert resolve_model_name("phi4-mini") == "phi4"
    assert resolve_model_name("phi4mini") == "phi4"
    assert "phi4" in LLAMACPP_MODELS
    assert is_local_catalog_model("phi4-mini") is True
    assert is_local_catalog_model("not-a-real-model") is False


def test_every_offered_local_model_resolves_to_catalog():
    for name in OFFERED_MODELS:
        resolved = resolve_model_name(name)
        if name in OPENAI_OFFERED_MODELS or is_openai_model_name(name):
            continue
        assert resolved in LLAMACPP_MODELS, f"{name} resolved to {resolved!r}"
