"""Shared GSEA results.edb loading and gene-set filtering."""

from __future__ import annotations

import io
import math
import os
import posixpath
import xml.etree.ElementTree as ET
import zipfile
from typing import BinaryIO

import pandas as pd


def find_results_edb_in_dir(directory: str) -> str | None:
    """Return the absolute path to ``results.edb`` under ``directory``, if any."""
    for root, _, files in os.walk(directory):
        if "results.edb" in files:
            return os.path.join(root, "results.edb")
    return None


def find_edb_and_rnk(directory: str) -> tuple[str | None, str | None]:
    """Locate ``results.edb`` and the edb-tree ``.rnk`` under ``directory``.

    Walk order matches the historical LEA/LERA discovery loop: keep scanning until
    both paths are found, then stop.
    """
    edb_file: str | None = None
    rnk_file: str | None = None
    for root, _, files in os.walk(directory):
        for file in files:
            if file == "results.edb":
                edb_file = os.path.join(root, file)
            elif file.endswith(".rnk") and "edb" in root:
                rnk_file = os.path.join(root, file)
        if edb_file and rnk_file:
            break
    return edb_file, rnk_file


def find_results_edb_zip_member(zip_path: str) -> str | None:
    """Return the ZIP member name for ``results.edb``, preferring the shallowest path."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        candidates = [
            name
            for name in zf.namelist()
            if posixpath.basename(name) == "results.edb" and not name.endswith("/")
        ]
    if not candidates:
        return None
    candidates.sort(key=lambda n: (n.count("/"), len(n), n))
    return candidates[0]


def _dataframe_from_edb_root(root: ET.Element) -> pd.DataFrame:
    geneset_list: list[str | None] = []
    nes_list: list[str | None] = []
    np_list: list[str | None] = []
    fdr_list: list[str | None] = []
    hit_indices_list: list[str | None] = []
    rank_at_es_list: list[str | None] = []
    rank_score_at_es_list: list[str | None] = []

    for dtg in root.findall(".//DTG"):
        geneset_list.append(dtg.get("GENESET"))
        nes_list.append(dtg.get("NES"))
        np_list.append(dtg.get("NP"))
        fdr_list.append(dtg.get("FDR"))
        hit_indices_list.append(dtg.get("HIT_INDICES"))
        rank_at_es_list.append(dtg.get("RANK_AT_ES"))
        rank_score_at_es_list.append(dtg.get("RANK_SCORE_AT_ES"))

    gsea_results = pd.DataFrame(
        {
            "GENESET": geneset_list,
            "NES": nes_list,
            "NP": np_list,
            "FDR": fdr_list,
            "HIT_INDICES": hit_indices_list,
            "RANK_AT_ES": rank_at_es_list,
            "RANK_SCORE_AT_ES": rank_score_at_es_list,
        }
    )

    gsea_results["GENESET"] = gsea_results["GENESET"].str.split("#").str[1]
    gsea_results.set_index("GENESET", inplace=True)
    gsea_results["NES"] = gsea_results["NES"].astype(float)
    gsea_results["NP"] = gsea_results["NP"].astype(float)
    gsea_results["FDR"] = gsea_results["FDR"].astype(float)
    gsea_results["RANK_AT_ES"] = gsea_results["RANK_AT_ES"].astype(float)
    gsea_results["RANK_AT_ES"] = gsea_results["RANK_AT_ES"].astype(int)
    gsea_results["RANK_SCORE_AT_ES"] = gsea_results["RANK_SCORE_AT_ES"].astype(float)
    return gsea_results


def parse_edb_file(edb_path: str) -> pd.DataFrame:
    """Parse a ``results.edb`` file path into the standard GSEA results table."""
    tree = ET.parse(edb_path)
    return _dataframe_from_edb_root(tree.getroot())


def parse_edb_stream(stream: BinaryIO) -> pd.DataFrame:
    """Parse ``results.edb`` XML from an open binary stream."""
    tree = ET.parse(stream)
    return _dataframe_from_edb_root(tree.getroot())


def load_gsea_results_table(zip_or_dir: str) -> pd.DataFrame:
    """Load the GSEA gene-set table from a ZIP, extracted directory, or ``results.edb``.

    For ZIP inputs, only the ``results.edb`` member is read — the archive is not
    extracted to a staging directory.
    """
    p = os.path.abspath(os.path.normpath(os.path.expanduser(zip_or_dir)))
    if not os.path.exists(p):
        raise FileNotFoundError(f"GSEA path not found: {zip_or_dir}")

    if os.path.isfile(p) and os.path.basename(p) == "results.edb":
        return parse_edb_file(p)

    if os.path.isdir(p):
        edb_path = find_results_edb_in_dir(p)
        if not edb_path:
            raise FileNotFoundError(
                "results.edb file not found in the GSEA results directory tree."
            )
        return parse_edb_file(edb_path)

    if os.path.isfile(p):
        try:
            member = find_results_edb_zip_member(p)
        except zipfile.BadZipFile as e:
            raise OSError(f"Not a valid ZIP file: {zip_or_dir}") from e
        if not member:
            raise FileNotFoundError(
                "results.edb file not found in the GSEA results ZIP archive."
            )
        with zipfile.ZipFile(p, "r") as zf:
            # Buffer into BytesIO so ElementTree always gets a seekable stream
            # without extracting the archive to disk.
            return parse_edb_stream(io.BytesIO(zf.read(member)))

    raise FileNotFoundError(f"GSEA path is not a file or directory: {zip_or_dir}")


def filter_gsea_results(
    df: pd.DataFrame,
    pval: float,
    fdr: float,
    *,
    nes_mode: str = "percentile",
    nes: float = 0.5,
    nes_percentile: float = 15.0,
) -> pd.DataFrame:
    """Filter gene sets by NES mode, then by NP / FDR.

    ``nes_mode``:
      - ``\"percentile\"``: keep the top ``nes_percentile`` percent of sets by
        NES within each sign independently (positive: largest NES; negative:
        most negative NES). Absolute ``nes`` is ignored.
      - ``\"value\"``: keep sets with ``|NES| >= nes``. ``nes_percentile`` is
        ignored.

    P-value and FDR thresholds always apply on top of the NES filter.
    """
    if df.empty:
        return df.iloc[0:0]

    mode = (nes_mode or "percentile").strip().lower()
    if mode == "value":
        nes_mask = df["NES"].abs() >= nes
    else:
        nes_mask = _top_percent_nes_mask(df, nes_percentile)

    return df[nes_mask & (df["NP"] <= pval) & (df["FDR"] <= fdr)]


def _top_percent_nes_mask(df: pd.DataFrame, top_pct: float) -> pd.Series:
    """Boolean mask: top ``top_pct``% of positive and of negative NES separately."""
    mask = pd.Series(False, index=df.index)
    if top_pct <= 0:
        return mask
    if top_pct >= 100:
        return pd.Series(True, index=df.index)

    pos_idx = df.index[df["NES"] >= 0]
    neg_idx = df.index[df["NES"] < 0]

    if len(pos_idx):
        k = max(1, int(math.ceil(len(pos_idx) * float(top_pct) / 100.0)))
        keep = df.loc[pos_idx, "NES"].nlargest(k).index
        mask.loc[keep] = True

    if len(neg_idx):
        k = max(1, int(math.ceil(len(neg_idx) * float(top_pct) / 100.0)))
        keep = df.loc[neg_idx, "NES"].nsmallest(k).index
        mask.loc[keep] = True

    return mask


def count_by_nes_sign(filtered: pd.DataFrame) -> tuple[int, int]:
    """Return ``(positive_nes_count, negative_nes_count)`` for filtered sets."""
    if filtered.empty:
        return 0, 0
    positive = int((filtered["NES"] >= 0).sum())
    negative = int((filtered["NES"] < 0).sum())
    return positive, negative
