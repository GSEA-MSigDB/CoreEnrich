import json

import pytest

from coreenrich import lea_paths
from coreenrich.model_catalog import (
    LLAMACPP_MODELS,
    OFFERED_MODELS,
    OPENAI_OFFERED_MODELS,
    is_local_catalog_model,
    is_openai_model_name,
    parse_huggingface_model_reference,
    pinned_revision_for_repo,
    register_custom_llamacpp_model,
    reload_model_catalog,
    resolve_model_name,
    save_downloaded_model_path,
    unregister_custom_llamacpp_model,
)


def test_phi4_aliases_resolve_to_catalog_entry():
    assert resolve_model_name("phi4") == "phi4"
    assert resolve_model_name("phi4-mini") == "phi4"
    assert resolve_model_name("phi4mini") == "phi4"
    assert "phi4" in LLAMACPP_MODELS
    assert is_local_catalog_model("phi4-mini") is True
    assert is_local_catalog_model("not-a-real-model") is False


def test_huggingface_file_url_keeps_only_an_immutable_revision():
    repo_id, filename, revision = parse_huggingface_model_reference(
        "https://huggingface.co/owner/repo/resolve/main/dir/model.gguf"
    )
    assert repo_id == "owner/repo"
    assert filename == "dir/model.gguf"
    assert revision is None
    sha = "a" * 40
    blob_repo, blob_file, blob_revision = parse_huggingface_model_reference(
        "https://hf.co/owner/repo/blob/" + sha + "/model.gguf"
    )
    assert blob_repo == "owner/repo"
    assert blob_file == "model.gguf"
    assert blob_revision == sha
    plain_repo, plain_file, plain_revision = parse_huggingface_model_reference(
        "owner/repo"
    )
    assert plain_repo == "owner/repo"
    assert plain_file is None
    assert plain_revision is None


def test_custom_model_stores_url_commit_and_not_a_branch(tmp_path, monkeypatch):
    custom = tmp_path / "custom_models.json"
    custom.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(lea_paths, "get_custom_models_path", lambda: custom)
    sha = "b" * 40
    try:
        with pytest.raises(ValueError, match="immutable"):
            register_custom_llamacpp_model(
                "branch-model", "owner/repo", "model.gguf", revision="main"
            )
        register_custom_llamacpp_model(
            "sha-model", "owner/custom-repo", "model.gguf", revision=sha
        )
        stored = json.loads(custom.read_text(encoding="utf-8"))
        assert stored["sha-model"]["revision"] == sha
        assert pinned_revision_for_repo("owner/custom-repo", "model.gguf") == sha
        assert pinned_revision_for_repo("owner/custom-repo", "other.gguf") is None
    finally:
        monkeypatch.undo()
        reload_model_catalog()


def test_every_offered_local_model_resolves_to_catalog():
    for name in OFFERED_MODELS:
        resolved = resolve_model_name(name)
        if name in OPENAI_OFFERED_MODELS or is_openai_model_name(name):
            continue
        assert resolved in LLAMACPP_MODELS, f"{name} resolved to {resolved!r}"


def test_corrupt_catalog_is_not_replaced(tmp_path, monkeypatch):
    custom = tmp_path / "custom_models.json"
    custom.write_text("{", encoding="utf-8")
    paths = tmp_path / "model_paths.json"
    paths.write_text("{", encoding="utf-8")
    monkeypatch.setattr(lea_paths, "get_custom_models_path", lambda: custom)
    monkeypatch.setattr(lea_paths, "get_model_paths_map_path", lambda: paths)
    with pytest.raises(json.JSONDecodeError):
        register_custom_llamacpp_model("My Model", "owner/repo", "model.gguf")
    assert custom.read_text(encoding="utf-8") == "{"
    assert save_downloaded_model_path("owner/repo", str(tmp_path / "model.gguf")) is False
    assert paths.read_text(encoding="utf-8") == "{"


def test_unregister_normalizes_the_model_name(tmp_path, monkeypatch):
    custom = tmp_path / "custom_models.json"
    custom.write_text(
        json.dumps(
            {"my-model": {"repo_id": "owner/repo", "filename": "model.gguf"}}
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(lea_paths, "get_custom_models_path", lambda: custom)
    unregister_custom_llamacpp_model("My Model")
    assert json.loads(custom.read_text(encoding="utf-8")) == {}
    monkeypatch.undo()
    reload_model_catalog()
