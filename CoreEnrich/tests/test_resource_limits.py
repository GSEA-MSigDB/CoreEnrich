import gzip
import io
import json
import zipfile
from pathlib import Path

import pytest

from coreenrich.gsea_parse import parse_edb_file, parse_gmt_file
from coreenrich.lea_io import _print_stream, begin_run_log, clear_run_log
from coreenrich.lea_paths import atomic_write_json
from coreenrich.lera_lm import parse_gct
from coreenrich.option_specs import CLUSTER_MAX_SPEC
from coreenrich.resource_limits import (
    CLUSTER_MAX_HARD,
    ResourceLimitError,
    RunBudget,
    attach_run_budget,
    checked_product,
    clamp_cluster_max,
    clear_run_budget,
    consume_llm_call,
    decompress_gzip_limited,
    ensure_llm_token_capacity,
    extract_zip_limited,
    parse_xml_tree,
    record_llm_usage,
)
from coreenrich.run_provenance import build_run_provenance
from coreenrich.utils import _is_unsafe_zip_member, safe_extract_zip


def test_checked_product_reports_shape_and_actionable_limit():
    assert checked_product(2, 5, limit=10, label="Test matrix") == 10
    with pytest.raises(
        ResourceLimitError,
        match=r"Test matrix would materialize 12 cells \(3 x 4\); maximum is 10",
    ):
        checked_product(3, 4, limit=10, label="Test matrix")


def test_cluster_max_hard_cap_is_enforced():
    assert CLUSTER_MAX_SPEC.maximum == CLUSTER_MAX_HARD
    assert clamp_cluster_max(10000) == CLUSTER_MAX_HARD
    assert clamp_cluster_max(0) == 1


def test_zip_rejects_too_many_members(tmp_path: Path):
    archive = tmp_path / "many.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        for i in range(5):
            handle.writestr(f"f{i}.txt", "x")
    dest = tmp_path / "out"
    with pytest.raises(ResourceLimitError, match="members"):
        extract_zip_limited(
            archive,
            dest,
            is_unsafe_member=_is_unsafe_zip_member,
            max_members=3,
        )


def test_zip_rejects_high_compression_ratio(tmp_path: Path):
    archive = tmp_path / "bomb.zip"
    payload = b"\x00" * 50_000
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        handle.writestr("zeros.bin", payload)
    dest = tmp_path / "out"
    with pytest.raises(ResourceLimitError, match="ratio"):
        extract_zip_limited(
            archive,
            dest,
            is_unsafe_member=_is_unsafe_zip_member,
            max_ratio=2.0,
        )


def test_safe_extract_zip_still_allows_small_archives(tmp_path: Path):
    archive = tmp_path / "ok.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("edb/results.edb", "<xml/>")
    dest = tmp_path / "out"
    safe_extract_zip(archive, dest)
    assert (dest / "edb" / "results.edb").is_file()


def test_xml_rejects_excessive_depth(tmp_path: Path):
    nested = "<a>" * 10 + "x" + "</a>" * 10
    path = tmp_path / "deep.xml"
    path.write_text(f"<?xml version='1.0'?>{nested}", encoding="utf-8")
    with pytest.raises(ResourceLimitError, match="nesting depth"):
        parse_xml_tree(path, max_depth=4)


def test_xml_rejects_too_many_elements():
    xml = "<root>" + "".join(f"<n{i}/>" for i in range(20)) + "</root>"
    with pytest.raises(ResourceLimitError, match="element count"):
        parse_xml_tree(io.BytesIO(xml.encode("utf-8")), max_elements=5)


def test_parse_edb_still_accepts_normal_file(tmp_path: Path):
    edb = tmp_path / "results.edb"
    edb.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<EDB>
  <DTG GENESET="C5#POS_SET" NES="1.5" NP="0.01" FDR="0.1"
       HIT_INDICES="0 1" RANK_AT_ES="1" RANK_SCORE_AT_ES="0.4"/>
</EDB>
""",
        encoding="utf-8",
    )
    df = parse_edb_file(str(edb))
    assert "POS_SET" in df.index


def test_gzip_rejects_oversized_output(tmp_path: Path):
    gz_path = tmp_path / "blob.gz"
    dest = tmp_path / "out.bin"
    with gzip.open(gz_path, "wb") as handle:
        handle.write(b"abcdefghij")
    with pytest.raises(ResourceLimitError, match="gzip"):
        decompress_gzip_limited(gz_path, dest, max_bytes=4)
    assert not dest.exists()


def test_bounded_download_removes_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import coreenrich.utils as utils

    class Response:
        headers = {}

        def __init__(self):
            self.chunks = [b"abc", b"def", b""]

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _size):
            return self.chunks.pop(0)

    class Opener:
        def open(self, *_args, **_kwargs):
            return Response()

    monkeypatch.setattr(
        utils.urllib.request, "build_opener", lambda *_args, **_kwargs: Opener()
    )
    destination = tmp_path / "download.gz"
    with pytest.raises(ResourceLimitError, match="Download exceeds"):
        utils._download_file_with_ssl_fallback(
            "https://example.invalid/data", str(destination), max_bytes=4
        )
    assert not destination.exists()
    assert not (tmp_path / "download.gz.part").exists()


def test_gmt_rejects_too_many_sets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("coreenrich.gsea_parse.GMT_MAX_SETS", 1)
    gmt = tmp_path / "sets.gmt"
    gmt.write_text("A\tNA\tG1\nB\tNA\tG2\n", encoding="utf-8")
    with pytest.raises(ResourceLimitError, match="gene sets"):
        parse_gmt_file(str(gmt))


def test_gct_rejects_oversize_dimensions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("coreenrich.lera_lm.GCT_MAX_ROWS", 1)
    gct = tmp_path / "big.gct"
    gct.write_text(
        "#1.2\n"
        "2\t1\n"
        "Name\tDescription\tSampleA\n"
        "GENE1\tdesc1\t1.5\n"
        "GENE2\tdesc2\t2.5\n",
        encoding="utf-8",
    )
    with pytest.raises(ResourceLimitError, match="dimensions"):
        parse_gct(str(gct))


def test_gct_rejects_oversize_product_before_table_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    gct = tmp_path / "wide.gct"
    gct.write_text(
        "#1.2\n50000\t1000\nName\tDescription\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "coreenrich.lera_lm.pd.read_csv",
        lambda *_args, **_kwargs: pytest.fail("pandas must not materialize the table"),
    )
    with pytest.raises(ResourceLimitError, match="GCT expression matrix"):
        parse_gct(str(gct))


def test_run_budget_caps_calls():
    attach_run_budget(max_calls=1, max_runtime_sec=60)
    try:
        consume_llm_call()
        with pytest.raises(ResourceLimitError, match="model calls"):
            consume_llm_call()
    finally:
        clear_run_budget()


def test_run_budget_checks_only_materialized_stage_without_reserving_calls():
    budget = RunBudget(max_calls=5, max_runtime_sec=60, calls=3)
    budget.check_stage_capacity("summary", 2)
    assert budget.calls == 3
    assert budget.remaining_calls == 2

    with pytest.raises(
        ResourceLimitError,
        match=r"Stage 'themes' requires 3 model calls, but only 2 calls remain",
    ):
        budget.check_stage_capacity("themes", 3)
    assert budget.calls == 3


def test_run_budget_caps_cumulative_tokens_and_honors_cancellation(tmp_path: Path):
    cancel_path = tmp_path / ".cancel-requested"
    budget = attach_run_budget(
        max_calls=10,
        max_runtime_sec=60,
        max_total_tokens=100,
        cancel_path=cancel_path,
    )
    try:
        record_llm_usage({"total_tokens": 80})
        assert budget.total_tokens == 80
        with pytest.raises(ResourceLimitError, match="token budget"):
            ensure_llm_token_capacity(21)

        cancel_path.write_text("cancel\n", encoding="utf-8")
        with pytest.raises(ResourceLimitError, match="cancellation"):
            consume_llm_call()
    finally:
        clear_run_budget()


def test_run_provenance_records_network_status():
    params = type(
        "P",
        (),
        {
            "model": "phi4",
            "method": "lea",
            "run_budget": None,
            "annotation_provenance": {
                "service": "MyGene.info",
                "status": "skipped",
            },
            "network_provenance": {
                "service": "HumanNet",
                "status": "unavailable",
                "reason": "missing graph",
            },
        },
    )()
    prov = build_run_provenance(params, [])
    assert prov["annotation"]["status"] == "skipped"
    assert prov["network"]["service"] == "HumanNet"
    assert prov["network"]["status"] == "unavailable"


def test_provenance_hashes_input_files(tmp_path: Path):
    src = tmp_path / "input.zip"
    src.write_bytes(b"abc")
    params = type("P", (), {"model": "phi4", "method": "lea", "run_budget": None})()
    prov = build_run_provenance(params, [str(src)])
    assert prov["model"] == "phi4"
    assert prov["method"] == "lea"
    assert src.name in prov["input_sha256"]


def test_atomic_write_json_replaces_file(tmp_path: Path):
    path = tmp_path / "state.json"
    atomic_write_json(path, {"n": 1})
    atomic_write_json(path, {"n": 2})
    assert json.loads(path.read_text(encoding="utf-8")) == {"n": 2}


def test_print_stream_logs_when_stdout_is_none(tmp_path: Path):
    clear_run_log()
    begin_run_log(tmp_path)
    _print_stream(None, "frozen-worker line")
    text = (tmp_path / "run.log").read_text(encoding="utf-8")
    assert "frozen-worker line" in text
    clear_run_log()
