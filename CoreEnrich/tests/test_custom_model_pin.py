"""An unpinned custom model keeps the first commit it resolves."""

from __future__ import annotations

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QListWidget

from coreenrich import lea_paths
from coreenrich.lea_gui import MainWindow
from coreenrich.model_catalog import (
    LLAMACPP_MODELS,
    load_custom_llamacpp_models,
    pin_custom_model_revision,
    register_custom_llamacpp_model,
    reload_model_catalog,
)
from coreenrich.model_download import resolve_immutable_revision


class _Info:
    def __init__(self, sha: str):
        self.sha = sha


def test_custom_model_resolve_pins_the_commit_and_reuses_it(tmp_path, monkeypatch):
    custom = tmp_path / "custom_models.json"
    custom.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(lea_paths, "get_custom_models_path", lambda: custom)
    catalog_revision = LLAMACPP_MODELS["gemma4-e4b"]["revision"]
    first_sha = "a" * 40
    later_sha = "b" * 40
    calls = {"count": 0}

    def model_info(_repo_id, _token):
        calls["count"] += 1
        return _Info(first_sha if calls["count"] == 1 else later_sha)

    try:
        register_custom_llamacpp_model("Field Model", "owner/custom-repo", "model.gguf")
        first = resolve_immutable_revision(
            "owner/custom-repo",
            None,
            filename="model.gguf",
            model_info=model_info,
        )
        unresolved = json.loads(custom.read_text(encoding="utf-8"))
        assert "revision" not in unresolved["field-model"]
        assert pin_custom_model_revision(
            "owner/custom-repo", first, "model.gguf"
        )
        second = resolve_immutable_revision(
            "owner/custom-repo",
            None,
            filename="model.gguf",
            model_info=model_info,
        )
        stored = json.loads(custom.read_text(encoding="utf-8"))
        assert first == first_sha
        assert second == first_sha
        assert calls["count"] == 1
        assert stored["field-model"]["revision"] == first_sha
        assert "gemma4-e4b" not in stored
        assert LLAMACPP_MODELS["gemma4-e4b"]["revision"] == catalog_revision
        assert load_custom_llamacpp_models()["field-model"]["revision"] == first_sha

        app = QApplication.instance() or QApplication([])
        widget = QListWidget()

        class _Host:
            def _model_cache_status(self, _canonical):
                return None

        MainWindow._refresh_model_cache_list_widget(_Host(), widget)
        labels = [widget.item(index).text() for index in range(widget.count())]
        assert any(
            "field-model" in label and first_sha in label for label in labels
        )
        app.processEvents()
    finally:
        monkeypatch.undo()
        reload_model_catalog()
