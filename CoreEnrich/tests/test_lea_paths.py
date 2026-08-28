import os
import stat
import time

import pytest

from coreenrich import lea_paths


@pytest.fixture
def isolated_writable_root(tmp_path, monkeypatch):
    monkeypatch.setattr(lea_paths, "app_writable_root", lambda: tmp_path)
    return tmp_path


def test_sanitize_run_label():
    assert lea_paths.sanitize_run_label("My Data Set!") == "My_Data_Set"
    assert lea_paths.sanitize_run_label("___") == "run"


def test_input_path_run_label_uses_stem_for_files():
    assert lea_paths.input_path_run_label("/data/gsea_results.zip") == "gsea_results"


def test_create_run_output_dir_names_subfolder(isolated_writable_root):
    run_dir = lea_paths.create_run_output_dir("lea", "/inputs/my_study.zip")
    assert run_dir.parent == isolated_writable_root / "lea_results"
    assert run_dir.name.startswith("my_study_")
    assert run_dir.is_dir()


def test_find_latest_report_prefers_newest_in_run_subfolders(isolated_writable_root):
    base = lea_paths.get_output_dir("lea")
    older_run = base / "study_a_20200101_000000_000"
    newer_run = base / "study_b_20200102_000000_000"
    older_run.mkdir(parents=True)
    newer_run.mkdir(parents=True)

    older_report = older_run / "LEA_Cluster_Analysis.html"
    newer_report = newer_run / "LEA_Cluster_Analysis.html"
    older_report.write_text("old", encoding="utf-8")
    time.sleep(0.01)
    newer_report.write_text("new", encoding="utf-8")

    latest = lea_paths.find_latest_report("lea")
    assert latest == newer_report


def test_app_writable_root_is_owner_only(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(lea_paths.Path, "home", classmethod(lambda cls: home))
    lea_paths._hardened_writable_roots.clear()
    root = lea_paths.app_writable_root()
    assert root == home / ".coreenrich"
    mode = stat.S_IMODE(root.stat().st_mode)
    if os.name != "nt":
        assert mode == 0o700


def test_find_latest_report_supports_legacy_flat_layout(isolated_writable_root):
    base = lea_paths.get_output_dir("annotate")
    legacy = base / "legacy_set.annotate.html"
    legacy.write_text("legacy", encoding="utf-8")

    latest = lea_paths.find_latest_report("annotate")
    assert latest == legacy
