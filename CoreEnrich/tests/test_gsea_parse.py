"""Tests for shared GSEA EDB parse / filter helpers."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from coreenrich.gsea_parse import (
    count_by_nes_sign,
    filter_gsea_results,
    find_edb_and_rnk,
    find_results_edb_zip_member,
    load_gsea_results_table,
    parse_edb_file,
)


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


def test_parse_edb_file_direct(edb_tree: Path):
    edb = edb_tree / "edb" / "results.edb"
    df = parse_edb_file(str(edb))
    assert isinstance(df, pd.DataFrame)
    assert "NES" in df.columns
