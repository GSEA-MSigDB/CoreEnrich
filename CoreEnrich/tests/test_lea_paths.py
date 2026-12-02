import gzip
import json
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


def test_network_session_id_is_shared_for_one_launch(
    isolated_writable_root, monkeypatch
):
    monkeypatch.delenv(lea_paths.NETWORK_SESSION_ENV, raising=False)
    saved = lea_paths.humannet_tsv_path()
    saved.write_text("saved\n", encoding="utf-8")

    first = lea_paths.begin_network_session()
    assert lea_paths.begin_network_session() == first
    assert saved.read_text(encoding="utf-8") == "saved\n"

    monkeypatch.delenv(lea_paths.NETWORK_SESSION_ENV, raising=False)
    second = lea_paths.begin_network_session()
    assert second != first
    assert saved.read_text(encoding="utf-8") == "saved\n"


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b"", "non-empty graph"),
        (b"A\tB\tnan\n", "non-finite weight"),
    ],
)
def test_humannet_refresh_validates_content_before_atomic_replace(
    tmp_path, monkeypatch, payload, message
):
    from coreenrich import utils

    saved = tmp_path / "HumanNet-FN.symbol.tsv"
    saved.write_text("OLD\tCACHE\t1.0\n", encoding="utf-8")

    def publish(_url, dest, max_bytes=None):
        lea_paths.Path(dest).write_bytes(gzip.compress(payload))

    monkeypatch.setattr(utils, "_download_file_with_ssl_fallback", publish)
    with pytest.raises(OSError, match=message):
        utils._refresh_humannet_file(saved)

    assert saved.read_text(encoding="utf-8") == "OLD\tCACHE\t1.0\n"
    assert not saved.with_name(saved.name + ".incoming").exists()
    assert not saved.with_name(saved.name + ".gz").exists()


def test_humannet_refresh_enforces_edge_ceiling_before_replace(
    tmp_path, monkeypatch
):
    from coreenrich import utils

    saved = tmp_path / "HumanNet-FN.symbol.tsv"
    saved.write_text("OLD\tCACHE\t1.0\n", encoding="utf-8")

    def publish(_url, dest, max_bytes=None):
        lea_paths.Path(dest).write_bytes(
            gzip.compress(b"A\tB\t1.0\nC\tD\t2.0\n")
        )

    monkeypatch.setattr(utils, "HUMANNET_MAX_EDGES", 1)
    monkeypatch.setattr(utils, "_download_file_with_ssl_fallback", publish)
    with pytest.raises(utils.ResourceLimitError, match="edge limit"):
        utils._refresh_humannet_file(saved)

    assert saved.read_text(encoding="utf-8") == "OLD\tCACHE\t1.0\n"


def test_humannet_loader_rejects_malformed_cached_lines(tmp_path, monkeypatch):
    from coreenrich import utils

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "HumanNet-FN.symbol.tsv").write_text(
        "A\tB\tnot-a-weight\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(utils, "_HUMANNET_GRAPH", None)
    monkeypatch.setattr(utils, "_HUMANNET_SESSION", None)

    with pytest.raises(OSError, match="non-numeric weight"):
        utils.load_humannet_graph(str(cache_dir))


def test_humannet_keeps_the_previous_file_when_refresh_fails(
    isolated_writable_root, monkeypatch
):
    from coreenrich import utils

    monkeypatch.delenv(lea_paths.NETWORK_SESSION_ENV, raising=False)
    monkeypatch.setattr(utils, "_HUMANNET_GRAPH", None)
    monkeypatch.setattr(utils, "_HUMANNET_SESSION", None)
    saved = lea_paths.humannet_tsv_path()

    def offline(url, dest, max_bytes=None):
        raise TimeoutError("offline")

    monkeypatch.setattr(utils, "_download_file_with_ssl_fallback", offline)
    with pytest.raises(TimeoutError, match="offline"):
        utils.download_humannet()
    assert not saved.exists()

    def publish(url, dest, max_bytes=None, payload: bytes = b"A\tB\t1.0\n"):
        import pathlib

        pathlib.Path(dest).write_bytes(gzip.compress(payload))

    monkeypatch.setattr(utils, "_download_file_with_ssl_fallback", publish)
    first = utils.download_humannet()
    assert lea_paths.Path(first) == saved
    assert saved.read_text(encoding="utf-8").startswith("A\tB")
    stamp = lea_paths.read_humannet_stamp()
    digest = stamp["sha256"]
    assert stamp["persistence"] == "refreshed"
    assert len(digest) == 64

    class Params:
        pass

    params = Params()
    utils._record_network_provenance(params, "complete")
    assert params.network_provenance["sha256"] == digest
    assert params.network_provenance["persistence"] == "refreshed"

    monkeypatch.setattr(
        utils,
        "_download_file_with_ssl_fallback",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("reused")),
    )
    assert utils.download_humannet() == first

    monkeypatch.delenv(lea_paths.NETWORK_SESSION_ENV, raising=False)

    def fail_after_writing_partial(url, dest, max_bytes=None):
        import pathlib

        pathlib.Path(dest).write_bytes(b"partial-gz")
        raise TimeoutError("offline")

    monkeypatch.setattr(
        utils, "_download_file_with_ssl_fallback", fail_after_writing_partial
    )
    kept = utils.download_humannet()
    assert lea_paths.Path(kept) == saved
    assert saved.read_text(encoding="utf-8").startswith("A\tB")
    assert not saved.with_name(saved.name + ".gz").exists()
    assert not saved.with_name(saved.name + ".incoming").exists()
    retained = lea_paths.read_humannet_stamp()
    assert retained["persistence"] == "retained"
    assert retained["sha256"] == digest
    assert retained["refresh_error"] == "offline"
    utils._record_network_provenance(params, "complete")
    assert params.network_provenance["persistence"] == "retained"
    assert params.network_provenance["reason"] == "offline"
    assert params.network_provenance["sha256"] == digest

    monkeypatch.setattr(
        utils,
        "_download_file_with_ssl_fallback",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("retried")),
    )
    assert utils.download_humannet() == str(saved)

    monkeypatch.delenv(lea_paths.NETWORK_SESSION_ENV, raising=False)
    monkeypatch.setattr(
        utils,
        "_download_file_with_ssl_fallback",
        lambda url, dest, max_bytes=None: publish(
            url, dest, max_bytes, payload=b"C\tD\t1\n"
        ),
    )
    utils.download_humannet()
    assert saved.read_text(encoding="utf-8").startswith("C\tD")
    assert lea_paths.read_humannet_stamp()["persistence"] == "refreshed"
    assert lea_paths.read_humannet_stamp()["sha256"] != digest


def test_humannet_promotes_a_session_copy_before_a_failed_refresh(
    isolated_writable_root, monkeypatch
):
    from coreenrich import utils

    monkeypatch.delenv(lea_paths.NETWORK_SESSION_ENV, raising=False)
    root = lea_paths.get_network_cache_dir()
    session = root / "sessions" / ("ab" * 16)
    session.mkdir(parents=True)
    (session / "HumanNet-FN.symbol.tsv").write_text("A\tB\t1.0\n", encoding="utf-8")
    monkeypatch.setattr(
        utils,
        "_download_file_with_ssl_fallback",
        lambda *args, **kwargs: (_ for _ in ()).throw(TimeoutError("offline")),
    )

    kept = utils.download_humannet()

    assert lea_paths.Path(kept) == lea_paths.humannet_tsv_path()
    assert lea_paths.Path(kept).read_text(encoding="utf-8") == "A\tB\t1.0\n"
    assert not (root / "sessions").exists()
    assert lea_paths.read_humannet_stamp()["persistence"] == "retained"


def test_humannet_promotion_replaces_a_symlink_without_following_it(
    isolated_writable_root, monkeypatch
):
    from coreenrich import utils

    monkeypatch.delenv(lea_paths.NETWORK_SESSION_ENV, raising=False)
    monkeypatch.setattr(utils, "_HUMANNET_GRAPH", None)
    monkeypatch.setattr(utils, "_HUMANNET_SESSION", None)
    outside = isolated_writable_root / "outside.tsv"
    outside.write_text("secret\n", encoding="utf-8")
    root = lea_paths.get_network_cache_dir()
    root.mkdir(parents=True, exist_ok=True)
    dest = lea_paths.humannet_tsv_path()
    try:
        dest.symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"symlinks are not available: {exc}")
    session = root / "sessions" / ("cd" * 16)
    session.mkdir(parents=True)
    (session / "HumanNet-FN.symbol.tsv").write_text("A\tB\t1.0\n", encoding="utf-8")
    monkeypatch.setattr(
        utils,
        "_download_file_with_ssl_fallback",
        lambda *args, **kwargs: (_ for _ in ()).throw(TimeoutError("offline")),
    )

    kept = utils.download_humannet()

    assert lea_paths.Path(kept).read_text(encoding="utf-8") == "A\tB\t1.0\n"
    assert not lea_paths.Path(kept).is_symlink()
    assert outside.read_text(encoding="utf-8") == "secret\n"
    assert not (root / "sessions").exists()


def test_replace_file_retries_a_windows_sharing_violation(tmp_path):
    dest = tmp_path / "HumanNet-FN.symbol.tsv"
    dest.write_bytes(b"old\n")
    src = tmp_path / "incoming"
    src.write_bytes(b"new\n")
    calls = {"n": 0}
    real_replace = lea_paths.os.replace

    def flaky(src_path, dest_path):
        calls["n"] += 1
        if calls["n"] < 3:
            exc = PermissionError(13, "The process cannot access the file")
            exc.winerror = 32
            raise exc
        real_replace(src_path, dest_path)

    lea_paths.os.replace = flaky
    try:
        lea_paths.replace_file(src, dest, sleeper=lambda _delay: None)
    finally:
        lea_paths.os.replace = real_replace

    assert calls["n"] == 3
    assert dest.read_bytes() == b"new\n"


def test_atomic_report_pair_rolls_back_both_files_on_second_replace_failure(
    tmp_path, monkeypatch
):
    json_path = tmp_path / "report.json"
    html_path = tmp_path / "report.html"
    json_path.write_text("old-json\n", encoding="utf-8")
    html_path.write_text("old-html\n", encoding="utf-8")
    real_replace = lea_paths.replace_file

    def fail_second_stage(src, dest, **kwargs):
        source = lea_paths.Path(src)
        destination = lea_paths.Path(dest)
        if source.name.startswith(".stage_") and destination == html_path:
            raise OSError("simulated HTML publish failure")
        return real_replace(source, destination, **kwargs)

    monkeypatch.setattr(lea_paths, "replace_file", fail_second_stage)
    with pytest.raises(OSError, match="simulated HTML publish failure"):
        lea_paths.atomic_publish_text_pair(
            json_path,
            "new-json\n",
            html_path,
            "new-html\n",
        )

    assert json_path.read_text(encoding="utf-8") == "old-json\n"
    assert html_path.read_text(encoding="utf-8") == "old-html\n"
    assert not list(tmp_path.glob(".stage_*"))
    assert not list(tmp_path.glob(".backup_*"))
