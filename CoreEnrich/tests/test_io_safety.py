import json
import os
import stat
import zipfile
from pathlib import Path

import pytest

from coreenrich.lea_io import safe_output_stem
from coreenrich.lea_paths import write_private_json
from coreenrich.utils import (
    MYGENE_QUERY_URL,
    get_gene_summaries,
    prepare_gsea_results_workdir,
    safe_extract_zip,
)


def test_safe_extract_zip_rejects_dotdot(tmp_path: Path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("../evil.txt", "nope")
        handle.writestr("ok.txt", "yes")
    dest = tmp_path / "out"
    with pytest.raises(OSError, match="unsafe ZIP member"):
        safe_extract_zip(archive, dest)
    assert not (tmp_path / "evil.txt").exists()


def test_safe_extract_zip_allows_nested_files(tmp_path: Path):
    archive = tmp_path / "good.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("edb/results.edb", "<xml/>")
    dest = tmp_path / "out"
    safe_extract_zip(archive, dest)
    assert (dest / "edb" / "results.edb").is_file()


def test_prepare_gsea_results_workdir_uses_writable_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "coreenrich.lea_paths.app_writable_root", lambda: tmp_path
    )
    archive = tmp_path / "study.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("edb/results.edb", "<xml/>")
        handle.writestr("edb/ranks.rnk", "GENE\t1\n")
    extracted, remove = prepare_gsea_results_workdir(str(archive))
    assert remove is True
    assert extracted.startswith(str(tmp_path))
    assert Path(extracted).name.startswith("gsea_results_")


def test_prepare_gsea_results_workdir_cleans_staging_on_any_ordinary_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from coreenrich import utils

    monkeypatch.setattr("coreenrich.lea_paths.app_writable_root", lambda: tmp_path)
    archive = tmp_path / "study.zip"
    archive.write_bytes(b"placeholder")
    monkeypatch.setattr(
        utils,
        "safe_extract_zip",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ValueError("unexpected extraction failure")
        ),
    )

    with pytest.raises(ValueError, match="unexpected extraction failure"):
        prepare_gsea_results_workdir(str(archive))

    assert list(tmp_path.glob("gsea_results_*")) == []
    assert utils.GSEA_STAGING_REMOVAL_PATH is None


def test_get_gene_summaries_uses_https_timeout_and_species(
    monkeypatch: pytest.MonkeyPatch,
):
    captured: dict = {}

    class _Resp:
        status_code = 200

        def json(self):
            return [{"query": "TP53", "taxid": 9606, "summary": "tumor protein"}]

    def _fake_post(url, data=None, headers=None, timeout=None):
        captured["url"] = url
        captured["data"] = data
        captured["timeout"] = timeout
        return _Resp()

    monkeypatch.setattr("coreenrich.utils.requests.post", _fake_post)
    summaries = get_gene_summaries(["TP53"], taxid=9606)
    assert captured["url"] == MYGENE_QUERY_URL
    assert captured["url"].startswith("https://")
    assert captured["timeout"] == 30
    assert captured["data"]["species"] == "9606"
    assert summaries["TP53"] == "tumor protein"


def test_write_private_json_roundtrip(tmp_path: Path):
    path = tmp_path / "token_cache.json"
    write_private_json(path, {"hf_token": "secret"})
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["hf_token"] == "secret"
    if os.name != "nt":
        mode = stat.S_IMODE(path.stat().st_mode)
        assert mode == 0o600


def test_safe_output_stem_disambiguates_colliding_names():
    slash = safe_output_stem("A/B")
    space = safe_output_stem("A B")
    assert slash != space
    assert slash.startswith("A_B_")
    assert space.startswith("A_B_")
    assert safe_output_stem("A/B") == slash
