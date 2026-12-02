"""Tests for shared GSEA EDB parse / filter helpers."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from coreenrich.gsea_parse import (
    count_by_nes_sign,
    filter_gsea_results,
    find_edb_and_rnk,
    find_results_edb_zip_member,
    GseaPairingError,
    GmtParseError,
    inspect_gsea_input,
    load_gsea_results_table,
    parse_edb_file,
    parse_gmt_file,
    read_ranked_list_file,
    validate_hit_indices,
)
from coreenrich.resource_limits import ResourceLimitError
from coreenrich.workflow import InputValidationError, preflight_method_inputs


_EDB_XML = """<?xml version="1.0" encoding="UTF-8"?>
<EDB>
  <DTG GENESET="C5#POS_SET" NES="1.5" NP="0.01" FDR="0.1"
       HIT_INDICES="0 1 2" RANK_AT_ES="2" RANK_SCORE_AT_ES="0.4"/>
  <DTG GENESET="C5#NEG_SET" NES="-1.2" NP="0.02" FDR="0.2"
       HIT_INDICES="8 9" RANK_AT_ES="8" RANK_SCORE_AT_ES="-0.3"/>
  <DTG GENESET="C5#WEAK_SET" NES="0.2" NP="0.5" FDR="0.8"
       HIT_INDICES="3" RANK_AT_ES="3" RANK_SCORE_AT_ES="0.1"/>
</EDB>
"""


@pytest.fixture
def edb_tree(tmp_path: Path) -> Path:
    edb_dir = tmp_path / "edb"
    edb_dir.mkdir()
    edb_path = edb_dir / "results.edb"
    edb_path.write_text(_EDB_XML, encoding="utf-8")
    (edb_dir / "ranks.rnk").write_text("GENE\t1.0\n", encoding="utf-8")
    return tmp_path


def _signed_nes_frame() -> pd.DataFrame:
    """10 positive + 10 negative sets with increasing |NES|."""
    rows = []
    for i in range(1, 11):
        rows.append(
            {
                "GENESET": f"POS_{i}",
                "NES": float(i),
                "NP": 0.01,
                "FDR": 0.01,
                "HIT_INDICES": "0",
                "RANK_AT_ES": 0,
                "RANK_SCORE_AT_ES": 1.0,
            }
        )
        rows.append(
            {
                "GENESET": f"NEG_{i}",
                "NES": float(-i),
                "NP": 0.01,
                "FDR": 0.01,
                "HIT_INDICES": "0",
                "RANK_AT_ES": 0,
                "RANK_SCORE_AT_ES": -1.0,
            }
        )
    df = pd.DataFrame(rows).set_index("GENESET")
    return df


def test_parse_and_filter_by_absolute_nes(edb_tree: Path):
    df = load_gsea_results_table(str(edb_tree))
    assert list(df.index) == ["POS_SET", "NEG_SET", "WEAK_SET"]

    filtered = filter_gsea_results(
        df, pval=0.05, fdr=0.25, nes_mode="value", nes=0.5
    )
    assert list(filtered.index) == ["POS_SET", "NEG_SET"]
    assert count_by_nes_sign(filtered) == (1, 1)

    empty = filter_gsea_results(
        df, pval=0.05, fdr=0.25, nes_mode="value", nes=2.0
    )
    assert count_by_nes_sign(empty) == (0, 0)


def test_filter_top_percent_independent_per_sign():
    df = _signed_nes_frame()
    # Top 20% of 10 => 2 per sign: POS_10, POS_9 and NEG_10, NEG_9
    filtered = filter_gsea_results(
        df, pval=1.0, fdr=1.0, nes_mode="percentile", nes_percentile=20
    )
    assert set(filtered.index) == {"POS_10", "POS_9", "NEG_10", "NEG_9"}
    assert count_by_nes_sign(filtered) == (2, 2)


def test_percentile_mode_ignores_nes_value():
    df = _signed_nes_frame()
    filtered = filter_gsea_results(
        df,
        pval=1.0,
        fdr=1.0,
        nes_mode="percentile",
        nes=100.0,  # would exclude everything in value mode
        nes_percentile=10,
    )
    # Top 10% of 10 => 1 per sign
    assert set(filtered.index) == {"POS_10", "NEG_10"}


def test_pval_fdr_apply_on_top_of_percentile():
    df = _signed_nes_frame()
    df.loc["POS_10", "FDR"] = 0.9
    filtered = filter_gsea_results(
        df, pval=1.0, fdr=0.25, nes_mode="percentile", nes_percentile=10
    )
    assert list(filtered.index) == ["NEG_10"]


def test_load_from_zip_without_full_extract(tmp_path: Path):
    zip_path = tmp_path / "gsea.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("MyRun/edb/results.edb", _EDB_XML)
        zf.writestr("MyRun/edb/ranks.rnk", "GENE\t1.0\n")

    assert find_results_edb_zip_member(str(zip_path)) == "MyRun/edb/results.edb"
    df = load_gsea_results_table(str(zip_path))
    assert len(df) == 3
    assert float(df.loc["NEG_SET", "NES"]) == pytest.approx(-1.2)


def test_find_edb_and_rnk(edb_tree: Path):
    edb, rnk = find_edb_and_rnk(str(edb_tree))
    assert edb is not None and edb.endswith("results.edb")
    assert rnk is not None and rnk.endswith(".rnk")
    assert "edb" in rnk.replace("\\", "/")


def test_find_edb_and_rnk_does_not_pair_across_runs(tmp_path: Path):
    run_a = tmp_path / "runA" / "edb"
    run_b = tmp_path / "runB" / "edb"
    run_a.mkdir(parents=True)
    run_b.mkdir(parents=True)
    (run_a / "results.edb").write_text(_EDB_XML, encoding="utf-8")
    (run_b / "ranks.rnk").write_text("GENE\t1.0\n", encoding="utf-8")

    edb, rnk = find_edb_and_rnk(str(tmp_path))
    assert edb is not None and edb.endswith("results.edb")
    assert "runA" in edb.replace("\\", "/")
    assert rnk is None


def test_find_edb_and_rnk_rejects_multiple_edb_files(tmp_path: Path):
    for name in ("runA", "runB"):
        edb_dir = tmp_path / name / "edb"
        edb_dir.mkdir(parents=True)
        (edb_dir / "results.edb").write_text(_EDB_XML, encoding="utf-8")
        (edb_dir / "ranks.rnk").write_text("GENE\t1.0\n", encoding="utf-8")

    with pytest.raises(GseaPairingError, match="Multiple results.edb"):
        find_edb_and_rnk(str(tmp_path))


def test_find_edb_and_rnk_rejects_multiple_rnk_files(tmp_path: Path):
    edb_dir = tmp_path / "edb"
    edb_dir.mkdir()
    (edb_dir / "results.edb").write_text(_EDB_XML, encoding="utf-8")
    (edb_dir / "a.rnk").write_text("GENE\t1.0\n", encoding="utf-8")
    (edb_dir / "b.rnk").write_text("GENE\t2.0\n", encoding="utf-8")

    with pytest.raises(GseaPairingError, match="Multiple .rnk"):
        find_edb_and_rnk(str(tmp_path))


def test_validate_hit_indices_rejects_out_of_range():
    assert validate_hit_indices([0, 2], rnk_length=3, geneset="SET") == [0, 2]
    with pytest.raises(GseaPairingError, match="outside ranked list"):
        validate_hit_indices([0, 5], rnk_length=3, geneset="SET")


def test_parse_gmt_splits_on_tabs_not_spaces(tmp_path: Path):
    gmt = tmp_path / "sets.gmt"
    gmt.write_text(
        "SET_A\tDescription with spaces\tTP53\tBAX\n",
        encoding="utf-8",
    )
    rows = parse_gmt_file(str(gmt))
    assert rows == [("SET_A", "Description with spaces", ["TP53", "BAX"])]


def test_parse_gmt_normalizes_set_name_and_preserves_description(tmp_path: Path):
    gmt = tmp_path / "sets.gmt"
    gmt.write_text(
        "  SET   A  \tDescription  kept verbatim \tTP53\n",
        encoding="utf-8",
    )
    assert parse_gmt_file(str(gmt)) == [
        ("SET A", "Description  kept verbatim ", ["TP53"])
    ]


def test_parse_gmt_detects_duplicates_after_name_normalization(tmp_path: Path):
    gmt = tmp_path / "duplicate-normalized.gmt"
    gmt.write_text(
        "SET  A\tdesc\tTP53\n SET A \tother\tBAX\n",
        encoding="utf-8",
    )
    with pytest.raises(GmtParseError, match="Duplicate gene-set name"):
        parse_gmt_file(str(gmt))


def test_parse_gmt_rejects_duplicates_and_whitespace_split_genes(tmp_path: Path):
    gmt = tmp_path / "bad.gmt"
    gmt.write_text(
        "SET_A\tdesc\tTP53\nSET_A\tother\tBAX\n",
        encoding="utf-8",
    )
    with pytest.raises(GmtParseError, match="Duplicate gene-set name"):
        parse_gmt_file(str(gmt))


def test_parse_gmt_rejects_control_characters(tmp_path: Path):
    gmt = tmp_path / "bad-control.gmt"
    gmt.write_text("SET_A\tdesc\tTP53\u2028BAX\n", encoding="utf-8")
    with pytest.raises(GmtParseError, match="control character"):
        parse_gmt_file(str(gmt))


def test_gsea_preflight_rejects_probability_outside_unit_interval(tmp_path: Path):
    run = tmp_path / "run"
    edb = run / "edb"
    edb.mkdir(parents=True)
    (edb / "results.edb").write_text(
        '<EDB><DTG GENESET="C5#SET" NES="1.5" NP="-0.01" FDR="0.1" '
        'HIT_INDICES="0 1" RANK_AT_ES="1" RANK_SCORE_AT_ES="0.5"/></EDB>',
        encoding="utf-8",
    )
    (edb / "ranks.rnk").write_text("G0\t2\nG1\t1\n", encoding="utf-8")
    with pytest.raises(GseaPairingError, match="NP"):
        inspect_gsea_input(str(run))


@pytest.mark.parametrize(
    ("hits", "rank_at_es", "nes", "message"),
    [
        ("", "1", "1.5", "no HIT_INDICES"),
        ("0 0", "1", "1.5", "duplicate HIT_INDICES"),
        ("0", "3", "1.5", "outside ranked list"),
        ("2", "1", "1.5", "no leading-edge hits"),
        ("0", "1", "-1.5", "no leading-edge hits"),
    ],
)
def test_gsea_preflight_rejects_inconsistent_leading_edge_metadata(
    tmp_path: Path,
    hits: str,
    rank_at_es: str,
    nes: str,
    message: str,
):
    run = tmp_path / "run"
    edb = run / "edb"
    edb.mkdir(parents=True)
    (edb / "results.edb").write_text(
        '<EDB><DTG GENESET="C5#SET" '
        f'NES="{nes}" NP="0.01" FDR="0.1" HIT_INDICES="{hits}" '
        f'RANK_AT_ES="{rank_at_es}" RANK_SCORE_AT_ES="0.5"/></EDB>',
        encoding="utf-8",
    )
    (edb / "ranks.rnk").write_text(
        "G0\t3\nG1\t2\nG2\t1\n", encoding="utf-8"
    )
    with pytest.raises(GseaPairingError, match=message):
        inspect_gsea_input(str(run))


@pytest.mark.parametrize(
    ("ranks", "message"),
    [
        ("TP53\t2\nTP53\t1\n", "duplicate gene identifier"),
        ("TP53\tinf\nBAX\t1\n", "non-finite rank"),
        ("TP53\tnot-a-number\nBAX\t1\n", "non-numeric rank"),
    ],
)
def test_gsea_preflight_rejects_ambiguous_ranked_lists(
    tmp_path: Path, ranks: str, message: str
):
    run = tmp_path / "run"
    edb = run / "edb"
    edb.mkdir(parents=True)
    (edb / "results.edb").write_text(
        '<EDB><DTG GENESET="C5#SET" NES="1.5" NP="0.01" FDR="0.1" '
        'HIT_INDICES="0" RANK_AT_ES="0" RANK_SCORE_AT_ES="0.5"/></EDB>',
        encoding="utf-8",
    )
    (edb / "ranks.rnk").write_text(ranks, encoding="utf-8")
    with pytest.raises(GseaPairingError, match=message):
        inspect_gsea_input(str(run))


def test_parse_edb_file_direct(edb_tree: Path):
    edb = edb_tree / "edb" / "results.edb"
    df = parse_edb_file(str(edb))
    assert isinstance(df, pd.DataFrame)
    assert "NES" in df.columns


def test_geneset_without_hash_keeps_its_name(tmp_path: Path):
    edb = tmp_path / "results.edb"
    edb.write_text(
        '<EDB><DTG GENESET="HALLMARK_APOPTOSIS" NES="1.5" NP="0.01" FDR="0.1" '
        'HIT_INDICES="0" RANK_AT_ES="0" RANK_SCORE_AT_ES="0.5"/>'
        '<DTG GENESET="c2#c5#APOPTOSIS" NES="1.2" NP="0.01" FDR="0.1" '
        'HIT_INDICES="0" RANK_AT_ES="0" RANK_SCORE_AT_ES="0.4"/></EDB>',
        encoding="utf-8",
    )
    df = parse_edb_file(str(edb))
    assert list(df.index) == ["HALLMARK_APOPTOSIS", "APOPTOSIS"]


def test_percentile_filter_keeps_ties_at_the_cutoff():
    rows = []
    for index, nes in enumerate((5.0, 5.0, 5.0, 5.0, 1.0)):
        rows.append(
            {
                "GENESET": f"SET_{index}",
                "NES": nes,
                "NP": 0.01,
                "FDR": 0.01,
                "HIT_INDICES": "0",
                "RANK_AT_ES": 0,
                "RANK_SCORE_AT_ES": 1.0,
            }
        )
    df = pd.DataFrame(rows).set_index("GENESET")
    filtered = filter_gsea_results(
        df, pval=1.0, fdr=1.0, nes_mode="percentile", nes_percentile=20
    )
    assert set(filtered.index) == {"SET_0", "SET_1", "SET_2", "SET_3"}


def test_ranked_list_keeps_identifier_text(tmp_path: Path):
    path = tmp_path / "ranks.rnk"
    path.write_text("NA\t1\n7157\t2\n0001\t3\n", encoding="utf-8")
    ranked = read_ranked_list_file(str(path))
    assert ranked["Gene"].tolist() == ["NA", "7157", "0001"]


def test_ranked_list_size_is_checked_before_pandas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = tmp_path / "ranks.rnk"
    path.write_text("TP53\t1\n", encoding="utf-8")
    monkeypatch.setattr("coreenrich.gsea_parse.RNK_MAX_BYTES", 1)
    monkeypatch.setattr(
        "coreenrich.gsea_parse.pd.read_csv",
        lambda *_args, **_kwargs: pytest.fail("pandas must not read an oversized RNK"),
    )
    with pytest.raises(ResourceLimitError, match="Ranked list"):
        read_ranked_list_file(str(path))


def test_ranked_list_pandas_read_is_row_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = tmp_path / "ranks.rnk"
    path.write_text("TP53\t2\nBAX\t1\n", encoding="utf-8")
    observed: dict[str, int] = {}
    real_read_csv = pd.read_csv

    def capture_read_csv(*args, **kwargs):
        observed["nrows"] = kwargs["nrows"]
        return real_read_csv(*args, **kwargs)

    monkeypatch.setattr("coreenrich.gsea_parse.RNK_MAX_ROWS", 1)
    monkeypatch.setattr("coreenrich.gsea_parse.pd.read_csv", capture_read_csv)
    with pytest.raises(ResourceLimitError, match="rows"):
        read_ranked_list_file(str(path))
    assert observed["nrows"] == 2


def test_gmt_strips_surrounding_space_from_gene_ids(tmp_path: Path):
    path = tmp_path / "sets.gmt"
    path.write_text("SET\tdesc\t TP53 \tBAX\n", encoding="utf-8")
    _name, _description, members = parse_gmt_file(str(path))[0]
    assert members == ["TP53", "BAX"]


def test_multiple_results_edb_files_are_rejected(tmp_path: Path):
    for folder in ("a", "b"):
        edb_dir = tmp_path / folder
        edb_dir.mkdir()
        (edb_dir / "results.edb").write_text("<EDB></EDB>", encoding="utf-8")
    with pytest.raises(GseaPairingError, match="Multiple results.edb"):
        load_gsea_results_table(str(tmp_path))


def test_directory_preview_enforces_file_count_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "results.edb").write_text("<EDB/>", encoding="utf-8")
    (tmp_path / "other.txt").write_text("x", encoding="utf-8")
    monkeypatch.setattr("coreenrich.gsea_parse.GSEA_DISCOVERY_MAX_FILES", 1)
    with pytest.raises(ResourceLimitError, match="more than 1 files"):
        load_gsea_results_table(str(tmp_path))


def test_directory_preview_depth_limit_is_layout_agnostic_resource_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    nested = tmp_path / "arbitrary" / "layout"
    nested.mkdir(parents=True)
    (nested / "results.edb").write_text("<EDB/>", encoding="utf-8")
    monkeypatch.setattr("coreenrich.gsea_parse.GSEA_DISCOVERY_MAX_DEPTH", 1)
    with pytest.raises(ResourceLimitError, match="depth"):
        load_gsea_results_table(str(tmp_path))


def test_zip_preview_reuses_archive_depth_limit(tmp_path: Path):
    archive = tmp_path / "deep.zip"
    member = "/".join(["level"] * 65 + ["results.edb"])
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr(member, "<EDB/>")
    with pytest.raises(ResourceLimitError, match="depth"):
        find_results_edb_zip_member(str(archive))


def test_malformed_edb_xml_uses_typed_input_boundary(tmp_path: Path):
    arbitrary = tmp_path / "arbitrary" / "nested"
    arbitrary.mkdir(parents=True)
    (arbitrary / "results.edb").write_text(
        "<EDB><DTG></EDB>", encoding="utf-8"
    )
    (arbitrary / "ranked-any-name.rnk").write_text("TP53\t1\n", encoding="utf-8")
    params = argparse.Namespace(
        method="lea",
        zip=str(tmp_path),
        pval=1.0,
        fdr=1.0,
        nes_mode="value",
        nes=0.0,
        nes_percentile=100.0,
    )
    with pytest.raises(InputValidationError, match="Malformed results.edb XML"):
        preflight_method_inputs(params)
