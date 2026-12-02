import json
import urllib.request

import pytest

from coreenrich import lea_paths, model_catalog
from coreenrich.model_catalog import (
    LLAMACPP_MODELS,
    OFFERED_MODELS,
    CatalogPinConflict,
    fetch_openai_model_ids,
    get_downloaded_model_record,
    is_local_catalog_model,
    is_openai_model_name,
    offered_model_names,
    openai_chat_model_ids,
    parse_huggingface_model_reference,
    pin_custom_model_revision,
    pinned_revision_for_repo,
    register_custom_llamacpp_model,
    reload_model_catalog,
    remove_downloaded_model_path,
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


def test_two_files_in_one_repo_keep_separate_records(tmp_path, monkeypatch):
    paths = tmp_path / "model_paths.json"
    paths.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(lea_paths, "get_model_paths_map_path", lambda: paths)
    assert save_downloaded_model_path(
        "owner/repo",
        str(tmp_path / "a.gguf"),
        filename="a.gguf",
        sha256="a" * 64,
        revision="1" * 40,
    )
    assert save_downloaded_model_path(
        "owner/repo",
        str(tmp_path / "b.gguf"),
        filename="b.gguf",
        sha256="b" * 64,
        revision="2" * 40,
    )
    assert get_downloaded_model_record("owner/repo", "a.gguf")["sha256"] == "a" * 64
    assert get_downloaded_model_record("owner/repo", "b.gguf")["sha256"] == "b" * 64
    remove_downloaded_model_path("owner/repo", "a.gguf")
    assert get_downloaded_model_record("owner/repo", "a.gguf") is None
    assert get_downloaded_model_record("owner/repo", "b.gguf")["sha256"] == "b" * 64


def test_conflicting_pins_for_one_file_are_rejected(tmp_path, monkeypatch):
    custom = tmp_path / "custom_models.json"
    custom.write_text(
        json.dumps(
            {
                "one": {
                    "repo_id": "owner/repo",
                    "filename": "model.gguf",
                    "revision": "a" * 40,
                },
                "two": {
                    "repo_id": "owner/repo",
                    "filename": "model.gguf",
                    "revision": "b" * 40,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(lea_paths, "get_custom_models_path", lambda: custom)
    reload_model_catalog()
    try:
        with pytest.raises(CatalogPinConflict, match="different commits"):
            pinned_revision_for_repo("owner/repo", "model.gguf")
    finally:
        monkeypatch.undo()
        reload_model_catalog()


def test_pin_keeps_a_row_that_cannot_be_normalized(tmp_path, monkeypatch):
    custom = tmp_path / "custom_models.json"
    custom.write_text(
        json.dumps(
            {
                "good": {"repo_id": "owner/repo", "filename": "model.gguf"},
                "bad": {"repo_id": "not-a-repo", "filename": "../escape.gguf"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(lea_paths, "get_custom_models_path", lambda: custom)
    try:
        assert pin_custom_model_revision("owner/repo", "c" * 40, "model.gguf")
        stored = json.loads(custom.read_text(encoding="utf-8"))
        assert stored["good"]["revision"] == "c" * 40
        assert stored["bad"]["filename"] == "../escape.gguf"
    finally:
        monkeypatch.undo()
        reload_model_catalog()


def test_every_offered_local_model_resolves_to_catalog():
    for name in OFFERED_MODELS:
        resolved = resolve_model_name(name)
        assert resolved in LLAMACPP_MODELS, f"{name} resolved to {resolved!r}"
        assert is_openai_model_name(name) is False


def test_openai_list_keeps_current_chat_models_newest_first():
    payload = {
        "object": "list",
        "data": [
            {"id": "text-embedding-3-small", "created": 90, "object": "model"},
            {"id": "whisper-1", "created": 80, "object": "model"},
            {"id": "gpt-4o-audio-preview", "created": 70, "object": "model"},
            {"id": "dall-e-3", "created": 60, "object": "model"},
            {
                "id": "gpt-4.1",
                "created": 20,
                "object": "model",
                "shutdown_date": "2026-11-02",
            },
            {"id": "gpt-5.4-mini", "created": 30, "object": "model"},
            {"id": "o4-mini", "created": 40, "object": "model", "shutdown_date": None},
            {"id": "gpt-5.5", "created": 50, "object": "model"},
            {"id": "o5-mini", "created": 55, "object": "model"},
            {"id": "gpt-5.5", "created": 50, "object": "model"},
        ],
    }
    assert openai_chat_model_ids(payload, today="2026-11-03") == [
        "o5-mini",
        "gpt-5.5",
        "o4-mini",
        "gpt-5.4-mini",
    ]
    assert is_openai_model_name("gpt-5.5") is True
    assert is_openai_model_name("o4-mini") is True
    assert is_openai_model_name("o5-mini") is True
    assert is_openai_model_name("gpt-4o-audio-preview") is False
    assert is_openai_model_name("text-embedding-3-small") is False


def test_fetch_openai_model_ids_uses_bearer_list_endpoint(monkeypatch):
    body = json.dumps(
        {"data": [{"id": "gpt-5.5", "created": 2, "object": "model"}]}
    ).encode()

    class _Response:
        def read(self):
            return body

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def fake_urlopen(request, timeout=0):
        assert request.full_url == "https://api.openai.com/v1/models"
        assert request.get_header("Authorization") == "Bearer test-key"
        assert request.get_method() == "GET"
        assert timeout == 8
        return _Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert fetch_openai_model_ids("test-key") == ["gpt-5.5"]
    with pytest.raises(ValueError, match="API key"):
        fetch_openai_model_ids("  ")


def test_offered_model_names_appends_chat_ids_only():
    names = offered_model_names(
        ["gpt-5.5", "text-embedding-3-small", "gpt-5.5", "o4-mini"]
    )
    assert names[-2:] == ["gpt-5.5", "o4-mini"]
    assert "text-embedding-3-small" not in names
    assert all(is_local_catalog_model(name) for name in names[:-2])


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


def test_custom_model_filename_must_stay_inside_the_repository(tmp_path, monkeypatch):
    custom = tmp_path / "custom_models.json"
    custom.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(lea_paths, "get_custom_models_path", lambda: custom)
    try:
        with pytest.raises(ValueError, match="relative .gguf"):
            register_custom_llamacpp_model(
                "escape", "owner/repo", "../credentials.gguf"
            )
        register_custom_llamacpp_model(
            "nested", "owner/repo", "nested/model.gguf"
        )
        stored = json.loads(custom.read_text(encoding="utf-8"))
        assert stored["nested"]["filename"] == "nested/model.gguf"
    finally:
        monkeypatch.undo()
        reload_model_catalog()


def test_custom_model_persists_explicit_expected_sha256(tmp_path, monkeypatch):
    custom = tmp_path / "custom_models.json"
    custom.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(lea_paths, "get_custom_models_path", lambda: custom)
    digest = "a" * 64
    try:
        register_custom_llamacpp_model(
            "pinned-digest",
            "owner/repo",
            "model.gguf",
            expected_sha256=digest,
        )
        stored = json.loads(custom.read_text(encoding="utf-8"))
        assert stored["pinned-digest"]["sha256"] == digest
        with pytest.raises(ValueError, match="SHA-256"):
            register_custom_llamacpp_model(
                "bad-digest",
                "owner/repo",
                "model.gguf",
                expected_sha256="not-a-digest",
            )
    finally:
        monkeypatch.undo()
        reload_model_catalog()


def test_builtin_catalog_sha256_pins_are_well_formed():
    for config in model_catalog.DEFAULT_LLAMACPP_MODELS.values():
        assert len(config["sha256"]) == 64
        int(config["sha256"], 16)
