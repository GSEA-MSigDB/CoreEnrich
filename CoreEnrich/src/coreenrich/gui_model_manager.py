"""Model Manager dialog mixed into the main window."""

from __future__ import annotations

import time

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

import coreenrich.lea_paths as lea_paths
import coreenrich.model_catalog as model_catalog
from coreenrich.gguf_utils import model_has_cache_artifacts
from coreenrich.model_download import (
    DOWNLOAD_AGAIN_LABEL,
    FAILED,
    INTERRUPTED,
    INVALID,
    READY,
    DownloadBusy,
    RateEstimator,
    format_progress_detail,
    remove_partial_download,
)


def install_download_close_guard(dlg: QDialog, is_running, on_allow_close) -> None:
    """Ignore close, Escape, and done() while a download process is running."""

    def _close_event(event) -> None:
        if is_running():
            event.ignore()
            return
        on_allow_close()
        QDialog.closeEvent(dlg, event)

    def _reject() -> None:
        if is_running():
            return
        on_allow_close()
        QDialog.reject(dlg)

    def _done(code) -> None:
        if is_running():
            return
        QDialog.done(dlg, code)

    dlg.closeEvent = _close_event
    dlg.reject = _reject
    dlg.done = _done


class ModelManagerMixin:
    def open_model_cache_manager(self):
        # Local import: lea_gui imports this mixin.
        from coreenrich.lea_gui import ModelDownloadProcess
        dlg = QDialog(self)
        dlg.setWindowTitle("Model Manager")
        dlg.resize(760, 460)
        thread_state: dict = {
            "download": None,
            "download_t0": None,
            "download_display_ctx": "",
            "download_last_log_pct": -1,
            "rate": RateEstimator(),
        }
        lay = QVBoxLayout(dlg)
        credentials_group, credentials_form = self._make_group_form("API credentials")
        (
            model_manager_key,
            model_manager_hf_token,
            model_manager_remember_tokens,
            model_manager_clear_saved_tokens_btn,
            _model_manager_get_models,
        ) = self._add_credential_block(credentials_form, dlg)
        model_manager_key.setText(self.coreenrich_tab.key.text())
        model_manager_hf_token.setText(self.coreenrich_tab.hf_token.text())
        model_manager_remember_tokens.setChecked(
            bool(
                self.coreenrich_tab.remember_tokens.isChecked()
                or self.annotate_tab.annotate_remember_tokens.isChecked()
            )
        )
        lay.addWidget(credentials_group)

        lay.addWidget(
            QLabel(
                "Select a local model to download or remove from the model cache:"
            )
        )

        list_widget = QListWidget(dlg)
        list_widget.setObjectName("modelCacheList")
        list_widget.setSelectionMode(QAbstractItemView.SingleSelection)
        list_widget.setSpacing(2)
        list_widget.setAlternatingRowColors(True)
        lay.addWidget(list_widget)

        # Download progress host
        _download_progress_host = QWidget(dlg)
        _download_progress_host.setMinimumWidth(260)
        _download_progress_host.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed)
        progress_col = QVBoxLayout(_download_progress_host)
        progress_col.setSpacing(2)
        progress_col.setContentsMargins(0, 0, 0, 0)
        download_progress = QProgressBar(_download_progress_host)
        download_progress.setMinimumWidth(220)
        download_progress.setMaximum(100)
        download_progress.setValue(0)
        download_progress.setTextVisible(False)
        download_status_label = QLabel("", _download_progress_host)
        download_status_label.setObjectName("statusHint")
        download_status_label.setWordWrap(True)
        download_status_label.setMinimumHeight(16)
        progress_col.addWidget(download_progress)
        progress_col.addWidget(download_status_label)
        lay.addWidget(_download_progress_host)

        btn_row = QHBoxLayout()
        import_btn = QPushButton("Import Hugging Face Model…", dlg)
        remove_custom_btn = QPushButton("Remove Custom", dlg)
        refresh_btn = QPushButton("Refresh", dlg)
        action_btn = QPushButton("Download Model", dlg)
        cancel_btn = QPushButton("Cancel Download", dlg)
        remove_partial_btn = QPushButton("Remove Download", dlg)
        close_btn = QPushButton("Close", dlg)
        cancel_btn.setEnabled(False)
        remove_partial_btn.setEnabled(False)
        btn_row.addWidget(import_btn)
        btn_row.addWidget(remove_custom_btn)
        btn_row.addWidget(refresh_btn)
        btn_row.addWidget(action_btn)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(remove_partial_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(close_btn)
        lay.addLayout(btn_row)

        # Helper functions (defined before wiring signals)
        def _set_download_busy(busy: bool):
            refresh_btn.setEnabled(not busy)
            import_btn.setEnabled(not busy)
            close_btn.setEnabled(not busy)
            remove_custom_btn.setEnabled(
                not busy and _is_current_item_custom())
            remove_partial_btn.setEnabled(not busy and _partial_removal_allowed())
            action_btn.setEnabled(
                not busy and list_widget.currentItem() is not None)
            cancel_btn.setEnabled(busy)
            if busy:
                action_btn.setText("Downloading Model...")
            else:
                _update_action_btn()
                _apply_download_progress_idle()

        def _apply_download_progress_idle() -> None:
            download_progress.setMaximum(100)
            download_progress.setValue(0)
            download_progress.setFormat("")
            download_progress.setTextVisible(False)
            download_status_label.setText("")

        def _is_current_item_custom() -> bool:
            selected = list_widget.currentItem()
            if not selected:
                return False
            canonical = selected.data(Qt.UserRole)
            return canonical in model_catalog.load_custom_llamacpp_models()

        def _on_download_progress(
            overall_done: int,
            overall_total: int,
            part_done: int,
            part_total: int,
            phase: str,
        ) -> None:
            bar = download_progress
            bar.setTextVisible(True)
            if thread_state["download_t0"] is None:
                thread_state["download_t0"] = time.monotonic()
                thread_state["rate"] = RateEstimator()
            rate = thread_state["rate"]
            measured_done = overall_done if overall_total > 0 else part_done
            measured_total = overall_total if overall_total > 0 else (
                part_total if part_total > 0 else None
            )
            rate.push(measured_done)
            speed = rate.speed_bps()
            eta = rate.eta_seconds(measured_total)
            detail = format_progress_detail(
                measured_done,
                measured_total,
                speed_bps=speed,
                eta_seconds=eta,
            )
            if measured_total:
                bar.setMaximum(100)
                pct = min(100, max(0, int(100.0 * measured_done / measured_total)))
                bar.setValue(pct)
                prefix = "" if overall_total > 0 else f"{phase}: "
                bar.setFormat(prefix + detail)
            else:
                bar.setMaximum(0)
                bar.setValue(0)
                bar.setFormat(f"{phase}: {detail}")

            log_pct = bar.value() if bar.maximum() > 0 else -1
            last_log_pct = thread_state.get("download_last_log_pct", -1)
            if log_pct < 0:
                return
            if last_log_pct < 0 or log_pct >= last_log_pct + 10:
                thread_state["download_last_log_pct"] = log_pct
                ctx = thread_state.get("download_display_ctx", "download")
                from coreenrich.model_download import utc_timestamp

                self._append_app_log(
                    f"{utc_timestamp()} Model manager progress: {ctx}: {bar.format()}\n"
                )

        def _reset_download_progress() -> None:
            thread_state["download_t0"] = None
            thread_state["download_display_ctx"] = ""
            thread_state["download_last_log_pct"] = -1
            _apply_download_progress_idle()

        def _selected_state() -> str:
            selected = list_widget.currentItem()
            if not selected:
                return "not_downloaded"
            state = selected.data(Qt.UserRole + 1)
            if state:
                return str(state)
            status = self._model_cache_status(selected.data(Qt.UserRole))
            return status.state if status is not None else "not_downloaded"

        def _partial_removal_allowed() -> bool:
            return _selected_state() in {INTERRUPTED, FAILED, INVALID}

        def _update_action_btn():
            selected = list_widget.currentItem()
            if not selected:
                action_btn.setText("Download Model")
                action_btn.setEnabled(False)
                remove_custom_btn.setEnabled(False)
                remove_partial_btn.setEnabled(False)
                return
            if thread_state["download"] and thread_state["download"].isRunning():
                action_btn.setText("Downloading Model...")
                action_btn.setEnabled(False)
                remove_custom_btn.setEnabled(False)
                remove_partial_btn.setEnabled(False)
                cancel_btn.setEnabled(True)
                return
            state = _selected_state()
            labels = {
                READY: "Delete Cached Model",
                INTERRUPTED: DOWNLOAD_AGAIN_LABEL,
                FAILED: "Retry Download",
                INVALID: "Re-download",
            }
            action_btn.setText(labels.get(state, "Download Model"))
            action_btn.setEnabled(True)
            remove_custom_btn.setEnabled(_is_current_item_custom())
            remove_partial_btn.setEnabled(state in {INTERRUPTED, FAILED, INVALID})
            cancel_btn.setEnabled(False)

        def _do_refresh():
            self._refresh_model_dropdowns()
            self._refresh_model_cache_list_widget(list_widget)
            _update_action_btn()

        def _download_selected():
            if thread_state["download"] and thread_state["download"].isRunning():
                return
            selected = list_widget.currentItem()
            if not selected:
                QMessageBox.information(
                    dlg, "Model Manager", "No model selected.")
                return
            canonical = selected.data(Qt.UserRole)
            cfg = model_catalog.LLAMACPP_MODELS.get(canonical) or {}
            repo_id = cfg.get("repo_id")
            filename = cfg.get("filename")
            if not repo_id or not filename:
                QMessageBox.warning(
                    dlg, "Model Manager", f"Missing repo_id or filename for {canonical}"
                )
                return
            token = model_manager_hf_token.text().strip() or None
            cache_dir = str(lea_paths.get_model_cache_dir())
            thread_state["download"] = ModelDownloadProcess(
                canonical=str(canonical),
                repo_id=str(repo_id),
                filename=str(filename),
                token=token,
                cache_dir=cache_dir,
            )
            thread_state["download"].setParent(dlg)

            # prepare progress UI
            thread_state["download_t0"] = None
            thread_state["download_display_ctx"] = (
                f"{canonical}  ·  {repo_id}  ·  {filename}"
            )
            download_status_label.setText(thread_state["download_display_ctx"])
            download_progress.setTextVisible(True)
            download_progress.setMaximum(100)
            download_progress.setValue(0)
            download_progress.setFormat("Fetching size…")
            thread_state["download_last_log_pct"] = -1
            self._append_app_log(
                f"Model manager: downloading {canonical} ({repo_id} / {filename})…\n"
            )

            def _message_parent():
                return self if not dlg.isVisible() else dlg

            def _on_ok(model_name: str, local_path: str):
                self._append_app_log(
                    f"Model manager: downloaded model '{model_name}' to {local_path}.\n"
                )

                _do_refresh()
                QMessageBox.information(
                    _message_parent(),
                    "Model Manager",
                    f"Download complete:\n{local_path}",
                )

            def _on_err(model_name: str, message: str):
                from coreenrich.model_download import utc_timestamp

                self._append_app_log(
                    f"{utc_timestamp()} Model manager: download '{model_name}' "
                    f"stopped: {message}\n"
                )
                _do_refresh()
                _reset_download_progress()
                parent = _message_parent()
                if message.startswith("Download cancelled"):
                    QMessageBox.information(parent, "Model Manager", message)
                    return
                QMessageBox.warning(
                    parent,
                    "Model Manager",
                    f"Could not download model '{model_name}':\n{message}",
                )

            def _on_finished():
                t = thread_state["download"]
                thread_state["download"] = None
                _reset_download_progress()
                _set_download_busy(False)
                if t is not None:
                    t.deleteLater()

            def _on_download_log(line: str) -> None:
                text = line if line.endswith("\n") else line + "\n"
                self._append_app_log(text)
                if "download stalled:" in line.lower():
                    download_status_label.setText(line.strip())

            thread_state["download"].progress.connect(_on_download_progress)
            thread_state["download"].log_line.connect(_on_download_log)
            thread_state["download"].finished_ok.connect(_on_ok)
            thread_state["download"].finished_err.connect(_on_err)
            thread_state["download"].finished.connect(_on_finished)
            _set_download_busy(True)
            thread_state["download"].start()

        def _refuse_if_model_in_use(canonical: str) -> bool:
            if not self._model_is_in_use(canonical):
                return False
            QMessageBox.warning(
                dlg,
                "Model Manager",
                f"'{canonical}' is being used by the active analysis. "
                "Stop that run before removing the model.",
            )
            return True

        def _delete_selected():
            selected = list_widget.currentItem()
            if not selected:
                QMessageBox.information(
                    dlg, "Model Manager", "No cached model selected."
                )
                return
            canonical = selected.data(Qt.UserRole)
            if _refuse_if_model_in_use(canonical):
                return
            removed, errors = self._delete_cached_model_files(canonical)
            self._append_app_log(
                f"Model manager: removed {removed} file(s) for model '{canonical}'.\n"
            )
            _do_refresh()
            if errors:
                QMessageBox.warning(
                    dlg,
                    "Model Manager",
                    "Some files could not be removed:\n" +
                    "\n".join(errors[:8]),
                )

        def _action_selected():
            selected = list_widget.currentItem()
            if not selected:
                return
            canonical = selected.data(Qt.UserRole)
            if _selected_state() == READY:
                _delete_selected()
            else:
                _download_selected()

        def _cancel_download():
            download = thread_state.get("download")
            if download is not None and download.isRunning():
                download.cancel()
                self._append_app_log("Model manager: cancellation requested.\n")

        def _remove_partial_selected():
            selected = list_widget.currentItem()
            if not selected:
                return
            canonical = selected.data(Qt.UserRole)
            if _refuse_if_model_in_use(canonical):
                return
            cfg = model_catalog.LLAMACPP_MODELS.get(canonical) or {}
            repo_id = str(cfg.get("repo_id") or "")
            filename = str(cfg.get("filename") or "")
            if repo_id and filename:
                try:
                    removed = remove_partial_download(repo_id, filename)
                except DownloadBusy as exc:
                    QMessageBox.warning(dlg, "Model Manager", str(exc))
                    return
                if not removed:
                    QMessageBox.information(
                        dlg,
                        "Model Manager",
                        "This model is already verified and was left in place.",
                    )
                    return
            self._append_app_log(
                f"Model manager: removed incomplete download for '{canonical}'.\n"
            )
            _do_refresh()

        def _remove_custom_selected():
            selected = list_widget.currentItem()
            if not selected:
                return
            canonical = selected.data(Qt.UserRole)
            if _refuse_if_model_in_use(canonical):
                return

            # Remove any physical cached model binaries first
            self._delete_cached_model_files(canonical)
            # Unregister entry from custom_models.json registry
            model_catalog.unregister_custom_llamacpp_model(canonical)

            self._append_app_log(
                f"Model manager: Unregistered custom model '{canonical}'.\n")
            _do_refresh()

        def _sync_model_manager_fields():
            with QSignalBlocker(model_manager_key), QSignalBlocker(
                model_manager_hf_token
            ), QSignalBlocker(model_manager_remember_tokens):
                model_manager_key.setText(self.coreenrich_tab.key.text())
                model_manager_hf_token.setText(self.coreenrich_tab.hf_token.text())
                model_manager_remember_tokens.setChecked(
                    bool(
                        self.coreenrich_tab.remember_tokens.isChecked()
                        or self.annotate_tab.annotate_remember_tokens.isChecked()
                    )
                )

        def _on_model_manager_key_changed(text: str):
            self.coreenrich_tab.key.setText(text)
            self.annotate_tab.annotate_key.setText(text)

        def _on_model_manager_hf_token_changed(text: str):
            self.coreenrich_tab.hf_token.setText(text)
            self.annotate_tab.annotate_hf_token.setText(text)

        def _persist_model_manager_credentials():
            if model_manager_remember_tokens.isChecked():
                self.save_token_cache()

        def _on_model_manager_remember_tokens_toggled(checked: bool):
            with QSignalBlocker(self.coreenrich_tab.remember_tokens):
                self.coreenrich_tab.remember_tokens.setChecked(checked)
            self.on_shared_remember_toggled(checked, "core")

        def _on_model_manager_clear_saved_tokens():
            self.clear_saved_tokens()
            _sync_model_manager_fields()

        # Wire signals after helpers are defined
        list_widget.currentItemChanged.connect(
            lambda _cur, _prev: _update_action_btn())
        list_widget.itemDoubleClicked.connect(
            lambda item: (
                _download_selected()
                if item.data(Qt.UserRole + 1) != READY
                else None
            )
        )
        refresh_btn.clicked.connect(_do_refresh)
        import_btn.clicked.connect(
            lambda: self._show_import_hf_model_dialog(dlg, list_widget)
        )
        remove_custom_btn.clicked.connect(_remove_custom_selected)
        action_btn.clicked.connect(_action_selected)
        cancel_btn.clicked.connect(_cancel_download)
        remove_partial_btn.clicked.connect(_remove_partial_selected)
        close_btn.clicked.connect(dlg.accept)

        model_manager_key.textChanged.connect(_on_model_manager_key_changed)
        model_manager_hf_token.textChanged.connect(
            _on_model_manager_hf_token_changed)
        model_manager_key.editingFinished.connect(
            _persist_model_manager_credentials)
        model_manager_hf_token.editingFinished.connect(
            _persist_model_manager_credentials)
        model_manager_remember_tokens.toggled.connect(
            _on_model_manager_remember_tokens_toggled
        )
        model_manager_clear_saved_tokens_btn.clicked.connect(
            _on_model_manager_clear_saved_tokens
        )

        # initial population
        _do_refresh()

        def _download_running() -> bool:
            dl = thread_state.get("download")
            return dl is not None and dl.isRunning()

        install_download_close_guard(
            dlg,
            _download_running,
            _persist_model_manager_credentials,
        )
        dlg.exec()

    def _show_import_hf_model_dialog(
        self, parent_dlg: QDialog, list_widget: QListWidget
    ):
        # Local import: the thread class lives in lea_gui, which imports this mixin.
        from coreenrich.lea_gui import HfListRepoFilesThread
        # Import dialog: parse HF repo/URL and optional filename from user input.
        def _parse_hf_input(repo_text: str) -> tuple[str, str | None, str | None]:
            return model_catalog.parse_huggingface_model_reference(repo_text)

        import_dlg = QDialog(parent_dlg)
        import_dlg.setWindowTitle("Import Hugging Face GGUF")
        form = QFormLayout(import_dlg)

        name = QLineEdit(import_dlg)
        repo = QLineEdit(import_dlg)
        filename = QLineEdit(import_dlg)
        expected_sha256 = QLineEdit(import_dlg)
        form.addRow("Model key:", name)
        form.addRow("HF repo_id:", repo)
        form.addRow("GGUF filename:", filename)
        form.addRow("Expected SHA-256 (optional):", expected_sha256)
        row = QHBoxLayout()
        detect_btn = QPushButton("Detect File", import_dlg)
        save_btn = QPushButton("Save", import_dlg)
        cancel_btn = QPushButton("Cancel", import_dlg)
        row.addWidget(detect_btn)
        row.addStretch(1)
        row.addWidget(save_btn)
        row.addWidget(cancel_btn)
        form.addRow(row)

        def _apply_repo_files(files: list):
            preferred_exts = [".gguf", ".safetensors",
                              ".bin", ".pth", ".pt", ".ckpt"]
            candidates = [
                f
                for f in files
                if any(f.lower().endswith(ext) for ext in preferred_exts)
            ]
            if not candidates:
                candidates = files
            if not candidates:
                QMessageBox.information(
                    import_dlg, "Detect File", "No files found in the repository."
                )
                return
            if len(candidates) == 1:
                filename.setText(candidates[0])
                QMessageBox.information(
                    import_dlg, "Detect File", f"Detected file: {candidates[0]}"
                )
                return
            try:
                from PySide6.QtWidgets import QInputDialog

                choice, ok = QInputDialog.getItem(
                    import_dlg,
                    "Select model file",
                    "Choose file:",
                    candidates,
                    0,
                    False,
                )
                if ok and choice:
                    filename.setText(choice)
            except Exception as exc:
                QMessageBox.warning(
                    import_dlg,
                    "Detect File",
                    f"Failed to show selection dialog:\n{exc}",
                )

        def _detect():
            try:
                repo_id, _hint, _revision = _parse_hf_input(repo.text().strip())
            except ValueError as exc:
                QMessageBox.warning(import_dlg, "Detect File", str(exc))
                return
            if not repo_id:
                QMessageBox.warning(
                    import_dlg, "Detect File", "Enter HF repo (owner/repo or HF URL)."
                )
                return
            detect_btn.setEnabled(False)
            thread = HfListRepoFilesThread(repo_id)
            thread.setParent(import_dlg)

            def _on_files(files: list):
                detect_btn.setEnabled(True)
                _apply_repo_files(files)
                thread.deleteLater()

            def _on_err(message: str):
                detect_btn.setEnabled(True)
                QMessageBox.warning(
                    import_dlg, "Detect File", f"Failed to list repo files:\n{message}"
                )
                thread.deleteLater()

            thread.finished_ok.connect(_on_files)
            thread.finished_err.connect(_on_err)
            thread.start()

        def _on_repo_changed(text: str) -> None:
            try:
                repo_id, hint, _revision = _parse_hf_input(text)
                if hint and not filename.text().strip():
                    filename.setText(hint)
            except Exception:
                pass

        repo.textChanged.connect(_on_repo_changed)

        def _save():
            try:
                repo_id, hint, revision = _parse_hf_input(repo.text().strip())
                fname = filename.text().strip() or (hint or "")
                if not repo_id:
                    QMessageBox.warning(
                        import_dlg, "Import", "HF repo_id is required.")
                    return
                if not fname:
                    QMessageBox.warning(
                        import_dlg, "Import", "GGUF filename is required."
                    )
                    return
                # Register model metadata and refresh the UI.
                canonical = model_catalog.register_custom_llamacpp_model(
                    canonical_name=name.text().strip() or repo_id,
                    repo_id=repo_id,
                    filename=fname,
                    default_temperature=0.01,
                    revision=revision,
                    expected_sha256=expected_sha256.text().strip() or None,
                )
                import_dlg.accept()
                # Refresh UI after model is registered
                self._refresh_model_cache_list_widget(list_widget)
                self._refresh_model_dropdowns()

                # If already cached, inform the user.
                if model_has_cache_artifacts(canonical):
                    QMessageBox.information(
                        self, "Import", f"Model '{canonical}' is already cached."
                    )
                else:
                    QMessageBox.information(
                        self,
                        "Import Model",
                        f"'{canonical}' added to model selector.",
                    )
                return
            except Exception as exc:
                QMessageBox.warning(
                    import_dlg, "Import", f"Failed to import model:\n{exc}"
                )

        detect_btn.clicked.connect(_detect)
        save_btn.clicked.connect(_save)
        cancel_btn.clicked.connect(import_dlg.reject)
        import_dlg.exec()
