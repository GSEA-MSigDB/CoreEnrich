"""Shared GSEA results.edb loading and gene-set filtering."""

from __future__ import annotations

import io
import math
import os
import posixpath
import xml.etree.ElementTree as ET
import zipfile
from typing import BinaryIO, Iterable

import pandas as pd


from coreenrich.resource_limits import (
    GSEA_DISCOVERY_MAX_DEPTH,
    GSEA_DISCOVERY_MAX_FILES,
    GMT_MAX_BYTES,
    GMT_MAX_MEMBERS_PER_SET,
    GMT_MAX_SETS,
    RNK_MAX_BYTES,
    RNK_MAX_ROWS,
    ResourceLimitError,
    enforce_file_size,
    enforce_zip_limits,
    parse_xml_tree,
    read_zip_member_limited,
)


class GseaPairingError(ValueError):
    """Raised when EDB/RNK discovery is ambiguous or hit indices are invalid."""


class GmtParseError(ValueError):
    """Raised when a GMT file is malformed or has colliding set names."""


def _contains_unsafe_control(value: str) -> bool:
    return any(
        ord(char) < 32
        or 127 <= ord(char) <= 159
        or char in {"\u2028", "\u2029"}
        for char in value
    )


def _bounded_directory_files(directory: str) -> list[str]:
    """Enumerate a directory tree within file-count and depth ceilings."""
    base = os.path.abspath(directory)
    paths: list[str] = []
    for root, directories, files in os.walk(base):
        relative = os.path.relpath(root, base)
        depth = 0 if relative == os.curdir else len(relative.split(os.sep))
        if depth > GSEA_DISCOVERY_MAX_DEPTH:
            raise ResourceLimitError(
                "GSEA directory depth exceeds the "
                f"{GSEA_DISCOVERY_MAX_DEPTH} level limit."
            )

        directories[:] = sorted(
            name
            for name in directories
            if not os.path.islink(os.path.join(root, name))
        )
        if depth == GSEA_DISCOVERY_MAX_DEPTH and directories:
            raise ResourceLimitError(
                "GSEA directory depth exceeds the "
                f"{GSEA_DISCOVERY_MAX_DEPTH} level limit."
            )

        for name in sorted(files):
            paths.append(os.path.abspath(os.path.join(root, name)))
            if len(paths) > GSEA_DISCOVERY_MAX_FILES:
                raise ResourceLimitError(
                    "GSEA directory contains more than "
                    f"{GSEA_DISCOVERY_MAX_FILES} files."
                )
    return paths


def find_results_edb_in_dir(directory: str) -> str | None:
    """Return the absolute path to the only ``results.edb`` under ``directory``."""
    edb_paths = sorted(
        {
            path
            for path in _bounded_directory_files(directory)
            if os.path.basename(path) == "results.edb"
        }
    )
    if not edb_paths:
        return None
    if len(edb_paths) > 1:
        raise GseaPairingError(
            "Multiple results.edb files found; refusing to choose one:\n"
            + "\n".join(edb_paths)
        )
    return edb_paths[0]


def find_edb_and_rnk(directory: str) -> tuple[str | None, str | None]:
    """Locate a unique ``results.edb`` and its sibling ``.rnk`` under ``directory``.

    Pairing is directory-scoped: the ranked list must live next to ``results.edb``.
    Multiple EDB files, or multiple RNK files in that folder, are rejected so a
    leading-edge index is never applied to a different GSEA run.
    """
    all_files = _bounded_directory_files(directory)
    edb_paths = [
        path for path in all_files if os.path.basename(path) == "results.edb"
    ]
    unique_edb = sorted(set(edb_paths))
    if not unique_edb:
        return None, None
    if len(unique_edb) > 1:
        listed = "\n".join(unique_edb)
        raise GseaPairingError(
            "Multiple results.edb files found; refusing to pair EDB/RNK "
            f"across GSEA runs:\n{listed}"
        )

    edb_file = unique_edb[0]
    edb_dir = os.path.dirname(edb_file)
    rnk_files = sorted(
        path
        for path in all_files
        if os.path.dirname(path) == edb_dir and path.lower().endswith(".rnk")
    )
    if not rnk_files:
        return edb_file, None
    if len(rnk_files) > 1:
        listed = "\n".join(rnk_files)
        raise GseaPairingError(
            f"Multiple .rnk files found next to {edb_file}; refusing "
            f"ambiguous pairing:\n{listed}"
        )
    return edb_file, rnk_files[0]


def validate_hit_indices(
    hit_indices: Iterable[int], rnk_length: int, geneset: str
) -> list[int]:
    """Return integer hit indices after checking they fall inside the ranked list."""
    indices = [int(i) for i in hit_indices]
    if rnk_length <= 0:
        raise GseaPairingError(
            f"Ranked list is empty while validating hits for {geneset}."
        )
    bad = [i for i in indices if i < 0 or i >= rnk_length]
    if bad:
        raise GseaPairingError(
            f"Gene set {geneset} has HIT_INDICES {bad} outside ranked list "
            f"length {rnk_length}."
        )
    return indices


def leading_edge_hit_indices(hit_indices, rank_at_es, nes) -> list[int]:
    """Return ranked-list indices that belong to a gene set's leading edge.

    Positive NES: hits at or before ``RANK_AT_ES`` (the ES peak).
    Negative NES: hits at or after ``RANK_AT_ES`` (the reverse-peak / trough).
    Sign comes from NES, not ``RANK_SCORE_AT_ES``.
    """
    indices = [int(i) for i in hit_indices]
    peak = int(rank_at_es)
    if float(nes) >= 0:
        return [index for index in indices if index <= peak]
    return [index for index in indices if index >= peak]


def parse_gmt_file(path: str) -> list[tuple[str, str, list[str]]]:
    """Parse a GMT file using strict tab splitting.

    Each non-empty line must contain a set name, a description, and at least one
    gene. Duplicate set names are rejected. Member lists are de-duplicated while
    preserving order.
    """
    rows: list[tuple[str, str, list[str]]] = []
    seen_names: dict[str, int] = {}
    enforce_file_size(path, GMT_MAX_BYTES, "GMT file")
    with open(path, "r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            parts = line.rstrip("\n\r").split("\t")
            if len(parts) < 3:
                raise GmtParseError(
                    f"GMT line {lineno} must be tab-separated with a set name, "
                    "description, and at least one gene."
                )
            raw_set_name, description = parts[0], parts[1]
            if (
                not raw_set_name.strip()
                or _contains_unsafe_control(raw_set_name)
                or _contains_unsafe_control(description)
            ):
                raise GmtParseError(
                    f"GMT line {lineno} contains an empty name or unsafe control character."
                )
            set_name = " ".join(raw_set_name.split())
            members: list[str] = []
            seen_members: set[str] = set()
            for gene in parts[2:]:
                gene = gene.strip()
                if _contains_unsafe_control(gene):
                    raise GmtParseError(
                        f"GMT line {lineno} contains an unsafe control character "
                        "in a gene identifier."
                    )
                if not gene or gene in seen_members:
                    continue
                seen_members.add(gene)
                members.append(gene)
            if not members:
                raise GmtParseError(
                    f"GMT line {lineno} ({set_name!r}) has no gene members."
                )
            if len(members) > GMT_MAX_MEMBERS_PER_SET:
                raise ResourceLimitError(
                    f"GMT set {set_name!r} has {len(members)} members; "
                    f"maximum is {GMT_MAX_MEMBERS_PER_SET}."
                )
            if set_name in seen_names:
                raise GmtParseError(
                    f"Duplicate gene-set name {set_name!r} on GMT lines "
                    f"{seen_names[set_name]} and {lineno}."
                )
            seen_names[set_name] = lineno
            rows.append((set_name, description, members))
            if len(rows) > GMT_MAX_SETS:
                raise ResourceLimitError(
                    f"GMT has more than {GMT_MAX_SETS} gene sets."
                )
    return rows


def find_results_edb_zip_member(zip_path: str) -> str | None:
    """Return the ZIP member name for the only recursive ``results.edb`` match."""
    with enforce_zip_limits(zip_path) as zf:
        candidates = [
            info.filename
            for info in zf.infolist()
            if posixpath.basename(info.filename) == "results.edb"
            and not info.is_dir()
            and not info.filename.endswith("/")
        ]
    if not candidates:
        return None
    if len(candidates) > 1:
        raise GseaPairingError(
            "Multiple results.edb files found in the ZIP; refusing to choose one:\n"
            + "\n".join(sorted(candidates))
        )
    return candidates[0]


def _geneset_label(value: object) -> str:
    """Return the gene-set name after the last ``#`` collection prefix."""
    if value is None:
        return ""
    text = str(value).strip()
    if "#" in text:
        text = text.rsplit("#", 1)[1].strip()
    return text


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

    labels = gsea_results["GENESET"].map(_geneset_label)
    if labels.eq("").any():
        raise GseaPairingError(
            "results.edb contains a gene set with an empty name."
        )
    if labels.duplicated().any():
        duplicate = labels[labels.duplicated()].iloc[0]
        raise GseaPairingError(
            f"results.edb contains duplicate gene-set identifier {duplicate!r}."
        )
    gsea_results["GENESET"] = labels
    gsea_results.set_index("GENESET", inplace=True)
    for field in ("NES", "NP", "FDR", "RANK_SCORE_AT_ES"):
        gsea_results[field] = pd.to_numeric(gsea_results[field], errors="coerce")
    rank_at_es = pd.to_numeric(gsea_results["RANK_AT_ES"], errors="coerce")
    if rank_at_es.isna().any() or not all(
        math.isfinite(float(value)) and float(value).is_integer()
        for value in rank_at_es
    ):
        raise GseaPairingError(
            "results.edb contains a missing, non-finite, or non-integral "
            "RANK_AT_ES value."
        )
    gsea_results["RANK_AT_ES"] = rank_at_es.astype(int)
    return gsea_results


def parse_edb_file(edb_path: str) -> pd.DataFrame:
    """Parse a ``results.edb`` file path into the standard GSEA results table."""
    try:
        tree = parse_xml_tree(edb_path)
    except ET.ParseError as exc:
        raise GseaPairingError(f"Malformed results.edb XML: {exc}") from exc
    return _dataframe_from_edb_root(tree.getroot())


def parse_edb_stream(stream: BinaryIO) -> pd.DataFrame:
    """Parse ``results.edb`` XML from an open binary stream."""
    try:
        tree = parse_xml_tree(stream)
    except ET.ParseError as exc:
        raise GseaPairingError(f"Malformed results.edb XML: {exc}") from exc
    return _dataframe_from_edb_root(tree.getroot())


def _parse_rnk_stream(stream: BinaryIO, *, source: str) -> pd.DataFrame:
    """Parse and validate a two-column ranked list without retaining extra data."""
    try:
        ranked = pd.read_csv(
            stream,
            sep="\t",
            header=None,
            dtype=str,
            keep_default_na=False,
            nrows=RNK_MAX_ROWS + 1,
        )
    except pd.errors.EmptyDataError as exc:
        raise GseaPairingError(f"Ranked list is empty: {source}") from exc
    if ranked.empty:
        raise GseaPairingError(f"Ranked list is empty: {source}")
    if len(ranked) > RNK_MAX_ROWS:
        raise ResourceLimitError(
            f"Ranked list has {len(ranked)} rows; maximum is {RNK_MAX_ROWS}."
        )
    if ranked.shape[1] != 2:
        raise GseaPairingError(
            f"Ranked list must contain exactly two tab-separated columns: {source}"
        )
    ranked.columns = ["Gene", "Rank"]
    ranked["Gene"] = ranked["Gene"].astype(str).str.strip()
    if (ranked["Gene"] == "").any():
        raise GseaPairingError(f"Ranked list contains an empty gene identifier: {source}")
    if ranked["Gene"].duplicated().any():
        duplicate = ranked.loc[ranked["Gene"].duplicated(), "Gene"].iloc[0]
        raise GseaPairingError(
            f"Ranked list contains duplicate gene identifier {duplicate!r}: {source}"
        )
    numeric = pd.to_numeric(ranked["Rank"], errors="coerce")
    if numeric.isna().any():
        raise GseaPairingError(f"Ranked list contains a non-numeric rank: {source}")
    if not all(math.isfinite(float(value)) for value in numeric):
        raise GseaPairingError(f"Ranked list contains a non-finite rank: {source}")
    ranked["Rank"] = numeric
    return ranked


def read_ranked_list_file(path: str) -> pd.DataFrame:
    """Read a two-column ranked list with gene identifiers kept as text."""
    enforce_file_size(path, RNK_MAX_BYTES, "Ranked list")
    with open(path, "rb") as handle:
        return _parse_rnk_stream(handle, source=path)


def _validate_results_against_ranks(results: pd.DataFrame, rank_length: int) -> None:
    if results.empty:
        raise GseaPairingError("results.edb contains no gene-set results.")
    if results.index.hasnans or results.index.duplicated().any():
        raise GseaPairingError(
            "results.edb contains missing or duplicate gene-set identifiers."
        )
    for geneset, row in results.iterrows():
        for field in ("NES", "NP", "FDR", "RANK_SCORE_AT_ES"):
            try:
                value = float(row.get(field))
            except (TypeError, ValueError) as exc:
                raise GseaPairingError(
                    f"Gene set {geneset} has invalid numeric field {field}."
                ) from exc
            if not math.isfinite(value):
                raise GseaPairingError(
                    f"Gene set {geneset} has non-finite numeric field {field}."
                )
            if field in ("NP", "FDR") and not 0.0 <= value <= 1.0:
                raise GseaPairingError(
                    f"Gene set {geneset} has {field} {value} outside [0, 1]."
                )
        raw_hits = str(row.get("HIT_INDICES") or "").split()
        try:
            hits = [int(value) for value in raw_hits if value]
        except ValueError as exc:
            raise GseaPairingError(
                f"Gene set {geneset} contains a non-integer HIT_INDICES value."
            ) from exc
        if not hits:
            raise GseaPairingError(
                f"Gene set {geneset} contains no HIT_INDICES values."
            )
        if len(set(hits)) != len(hits):
            raise GseaPairingError(
                f"Gene set {geneset} contains duplicate HIT_INDICES values."
            )
        validated_hits = validate_hit_indices(hits, rank_length, str(geneset))
        try:
            peak_value = float(row.get("RANK_AT_ES"))
        except (TypeError, ValueError) as exc:
            raise GseaPairingError(
                f"Gene set {geneset} has an invalid RANK_AT_ES value."
            ) from exc
        if not math.isfinite(peak_value) or not peak_value.is_integer():
            raise GseaPairingError(
                f"Gene set {geneset} has a non-integral RANK_AT_ES value."
            )
        peak = int(peak_value)
        if peak < 0 or peak >= rank_length:
            raise GseaPairingError(
                f"Gene set {geneset} has RANK_AT_ES {peak} outside ranked "
                f"list length {rank_length}."
            )
        if not leading_edge_hit_indices(validated_hits, peak, row.get("NES")):
            raise GseaPairingError(
                f"Gene set {geneset} has no leading-edge hits consistent with "
                "its NES direction and RANK_AT_ES."
            )


def _zip_edb_rnk_members(zip_path: str) -> tuple[str, str]:
    """Return a unique results.edb member and its unique sibling RNK member."""
    with enforce_zip_limits(zip_path) as zf:
        names = [
            info.filename
            for info in zf.infolist()
            if not info.is_dir() and not info.filename.endswith("/")
        ]
    edb_members = sorted(
        name for name in names if posixpath.basename(name) == "results.edb"
    )
    if not edb_members:
        raise GseaPairingError(
            "results.edb file not found in the GSEA results ZIP archive."
        )
    if len(edb_members) != 1:
        raise GseaPairingError(
            "Multiple results.edb files found in the ZIP; refusing ambiguous "
            "EDB/RNK pairing:\n" + "\n".join(edb_members)
        )
    edb_member = edb_members[0]
    edb_dir = posixpath.dirname(edb_member)
    rnk_members = sorted(
        name
        for name in names
        if posixpath.dirname(name) == edb_dir and name.lower().endswith(".rnk")
    )
    if not rnk_members:
        raise GseaPairingError(
            f"No .rnk file found next to ZIP member {edb_member!r}."
        )
    if len(rnk_members) != 1:
        raise GseaPairingError(
            f"Multiple .rnk files found next to {edb_member!r}; refusing "
            "ambiguous pairing:\n" + "\n".join(rnk_members)
        )
    return edb_member, rnk_members[0]


def inspect_gsea_input(zip_or_dir: str) -> dict:
    """Fully validate GSEA EDB/RNK structure without extracting an archive."""
    path = os.path.abspath(os.path.normpath(os.path.expanduser(zip_or_dir)))
    if not os.path.exists(path):
        raise FileNotFoundError(f"GSEA path not found: {zip_or_dir}")

    if os.path.isdir(path):
        edb_path, rnk_path = find_edb_and_rnk(path)
        if not edb_path:
            raise GseaPairingError(
                "results.edb file not found in the GSEA results directory tree."
            )
        if not rnk_path:
            raise GseaPairingError(f"No .rnk file found next to {edb_path}.")
        enforce_file_size(rnk_path, RNK_MAX_BYTES, "Ranked list")
        results = parse_edb_file(edb_path)
        with open(rnk_path, "rb") as handle:
            ranked = _parse_rnk_stream(handle, source=rnk_path)
        components = [edb_path, rnk_path]
    elif os.path.isfile(path):
        edb_member, rnk_member = _zip_edb_rnk_members(path)
        results = parse_edb_stream(
            io.BytesIO(read_zip_member_limited(path, edb_member))
        )
        ranked = _parse_rnk_stream(
            io.BytesIO(
                read_zip_member_limited(path, rnk_member, max_bytes=RNK_MAX_BYTES)
            ),
            source=f"{path}!/{rnk_member}",
        )
        components = [f"{path}!/{edb_member}", f"{path}!/{rnk_member}"]
    else:
        raise FileNotFoundError(f"GSEA path is not a file or directory: {zip_or_dir}")

    _validate_results_against_ranks(results, len(ranked))
    return {
        "results": results,
        "genes": ranked["Gene"].tolist(),
        "rank_length": int(len(ranked)),
        "input_components": components,
    }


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
        return parse_edb_stream(io.BytesIO(read_zip_member_limited(p, member)))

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
        scores = df.loc[pos_idx, "NES"]
        cutoff = scores.nlargest(k).min()
        mask.loc[scores.index[scores >= cutoff]] = True

    if len(neg_idx):
        k = max(1, int(math.ceil(len(neg_idx) * float(top_pct) / 100.0)))
        scores = df.loc[neg_idx, "NES"]
        cutoff = scores.nsmallest(k).max()
        mask.loc[scores.index[scores <= cutoff]] = True

    return mask


def count_by_nes_sign(filtered: pd.DataFrame) -> tuple[int, int]:
    """Return ``(positive_nes_count, negative_nes_count)`` for filtered sets."""
    if filtered.empty:
        return 0, 0
    positive = int((filtered["NES"] >= 0).sum())
    negative = int((filtered["NES"] < 0).sum())
    return positive, negative
