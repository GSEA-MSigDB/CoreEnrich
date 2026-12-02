from pathlib import Path

import pandas as pd
import pytest

from coreenrich.lea_io import str_to_bool
from coreenrich.lera_lm import (
    gct_identifier_coverage,
    parse_gct,
    residual_expression_for_genes,
)


def test_str_to_bool():
    assert str_to_bool("true") is True
    assert str_to_bool("0") is False
    with pytest.raises(ValueError):
        str_to_bool("yes")


def test_parse_gct_reads_dimensions(tmp_path: Path):
    gct = tmp_path / "tiny.gct"
    gct.write_text(
        "#1.2\n"
        "2\t1\n"
        "Name\tDescription\tSampleA\n"
        "GENE1\tdesc1\t1.5\n"
        "GENE2\tdesc2\t2.5\n",
        encoding="utf-8",
    )
    version, dimensions, df = parse_gct(str(gct))
    assert version == "#1.2"
    assert dimensions == "2\t1"
    assert list(df["NAME"]) == ["GENE1", "GENE2"]
    assert df.shape == (2, 3)


def test_parse_gct_bounds_pandas_to_declared_rows_plus_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    gct = tmp_path / "bounded.gct"
    gct.write_text(
        "#1.2\n"
        "1\t1\n"
        "Name\tDescription\tSampleA\n"
        "GENE1\tdesc1\t1.5\n",
        encoding="utf-8",
    )
    observed: dict[str, int] = {}
    real_read_csv = pd.read_csv

    def capture_read_csv(*args, **kwargs):
        observed["nrows"] = kwargs["nrows"]
        return real_read_csv(*args, **kwargs)

    monkeypatch.setattr("coreenrich.lera_lm.pd.read_csv", capture_read_csv)
    parse_gct(str(gct))
    assert observed["nrows"] == 2


def test_parse_gct_detects_rows_beyond_declared_shape(tmp_path: Path):
    gct = tmp_path / "extra-row.gct"
    gct.write_text(
        "#1.2\n"
        "1\t1\n"
        "Name\tDescription\tSampleA\n"
        "GENE1\tdesc1\t1.5\n"
        "GENE2\tdesc2\t2.5\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="data dimensions"):
        parse_gct(str(gct))


def test_parse_gct_canonicalizes_name_and_fills_residuals(tmp_path: Path):
    gct = tmp_path / "std.gct"
    gct.write_text(
        "#1.2\n"
        "2\t1\n"
        "Name\tDescription\tSampleA\n"
        "GENE1\tdesc1\t1.5\n"
        "GENE2\tdesc2\t2.5\n",
        encoding="utf-8",
    )
    _, _, df = parse_gct(str(gct))
    assert "NAME" in df.columns
    assert "Name" not in df.columns
    residual = residual_expression_for_genes(["GENE1", "MISSING"], df)
    assert float(residual.loc["GENE1", "SampleA"]) == pytest.approx(1.5)
    assert pd.isna(residual.loc["MISSING", "SampleA"])


def test_parse_gct_rejects_unknown_version(tmp_path: Path):
    gct = tmp_path / "bad.gct"
    gct.write_text(
        "#2.0\n"
        "1\t1\n"
        "Name\tDescription\tSampleA\n"
        "GENE1\tdesc1\t1.5\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported GCT version"):
        parse_gct(str(gct))


@pytest.mark.parametrize(
    ("dimensions", "header", "rows", "message"),
    [
        ("one\t1", "Name\tDescription\tSampleA", "GENE1\tdesc\t1", "integers"),
        ("1\t1\t0", "Name\tDescription\tSampleA", "GENE1\tdesc\t1", "exactly"),
        ("1\t1", "ID\tDescription\tSampleA", "GENE1\tdesc\t1", "header"),
        (
            "2\t1",
            "Name\tDescription\tSampleA",
            "GENE1\tdesc\t1\nGENE1\tdesc\t2",
            "duplicate gene",
        ),
        (
            "1\t2",
            "Name\tDescription\tSampleA\t SampleA ",
            "GENE1\tdesc\t1\t2",
            "unique",
        ),
        (
            "1\t1",
            "Name\tDescription\tSampleA",
            "GENE1\tdesc\tNaN",
            "numeric and non-missing",
        ),
        (
            "1\t1",
            "Name\tDescription\tSampleA",
            "GENE1\tdesc\tinf",
            "finite",
        ),
    ],
)
def test_parse_gct_rejects_ambiguous_or_nonfinite_data(
    tmp_path: Path,
    dimensions: str,
    header: str,
    rows: str,
    message: str,
):
    gct = tmp_path / "malformed.gct"
    gct.write_text(
        f"#1.2\n{dimensions}\n{header}\n{rows}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=message):
        parse_gct(str(gct))


def test_gct_identifier_coverage_reports_missing_residuals():
    gct = pd.DataFrame(
        {"NAME": ["G0", "G1"], "Description": ["", ""], "S1": [1.0, 2.0]}
    )
    coverage, missing = gct_identifier_coverage(["G0", "G2", "G3"], gct)
    assert coverage == pytest.approx(1 / 3)
    assert missing == ["G2", "G3"]
