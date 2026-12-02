"""Pipeline-level regressions for high-risk scientific input handling."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from coreenrich import lea_lm, lera_lm
from coreenrich.resource_limits import ResourceLimitError


def _write_gsea_run(root: Path, edb_xml: str, ranks: list[tuple[str, float]]) -> Path:
    edb_dir = root / "edb"
    edb_dir.mkdir(parents=True)
    (edb_dir / "results.edb").write_text(edb_xml, encoding="utf-8")
    (edb_dir / "ranks.rnk").write_text(
        "".join(f"{gene}\t{rank}\n" for gene, rank in ranks),
        encoding="utf-8",
    )
    return root


def test_lea_checks_rank_by_set_product_before_dense_materialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    gsea_dir = _write_gsea_run(
        tmp_path / "gsea",
        """<EDB>
  <DTG GENESET="C5#SET" NES="1.5" NP="0.01" FDR="0.1"
       HIT_INDICES="0" RANK_AT_ES="0" RANK_SCORE_AT_ES="0.4"/>
</EDB>
""",
        [("G0", 2.0), ("G1", 1.0)],
    )
    monkeypatch.setattr(
        lea_lm,
        "checked_product",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ResourceLimitError("LEA matrix blocked")
        ),
    )
    params = argparse.Namespace(
        zip=str(gsea_dir),
        output_dir=str(tmp_path / "output"),
        pval=1.0,
        fdr=1.0,
        nes_mode="value",
        nes=0.0,
        nes_percentile=100.0,
        cluster_method="jaccard",
        cluster_max=3,
        seed=0,
        geneinfo="none",
        lea_core="union",
        organism="human",
    )
    with pytest.raises(ResourceLimitError, match="LEA matrix blocked"):
        lea_lm.main(params)


def test_lea_negative_pipeline_uses_nes_and_excludes_pre_trough_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    gsea_dir = _write_gsea_run(
        tmp_path / "gsea",
        """<?xml version="1.0" encoding="UTF-8"?>
<EDB>
  <DTG GENESET="C5#NEG_SET" NES="-1.5" NP="0.01" FDR="0.1"
       HIT_INDICES="1 4 7 10" RANK_AT_ES="7" RANK_SCORE_AT_ES="0.25"/>
</EDB>
""",
        [(f"G{i}", float(10 - i)) for i in range(11)],
    )
    observed: dict[str, pd.DataFrame] = {}

    def fake_jaccard(data, max_clusters, output_dir):
        observed["membership"] = data.copy()
        return np.array([0]), 1

    def fake_cluster_data(data, params, *, cluster_labels):
        assert list(cluster_labels) == [0]
        return {
            0: {
                "gene_sets": ["NEG_SET"],
                "gene_count": len(data.index),
                "core_genes": list(data.index),
            }
        }

    monkeypatch.setattr(lea_lm, "jaccard_clustering", fake_jaccard)
    monkeypatch.setattr(lea_lm, "generate_jaccard_cluster_data", fake_cluster_data)

    output_dir = tmp_path / "output"
    params = argparse.Namespace(
        zip=str(gsea_dir),
        output_dir=str(output_dir),
        pval=1.0,
        fdr=1.0,
        nes_mode="value",
        nes=0.0,
        nes_percentile=100.0,
        cluster_method="jaccard",
        cluster_max=3,
        seed=0,
        geneinfo="none",
        lea_core="union",
        organism="human",
    )

    result = lea_lm.main(params)

    membership = observed["membership"]
    assert list(membership.index) == ["G7", "G10"]
    assert list(membership.columns) == ["NEG_SET"]
    assert membership["NEG_SET"].tolist() == [1, 1]
    assert result["Cluster_0"]["core_genes"] == ["G7", "G10"]


def test_lera_pipeline_accepts_standard_name_header_through_clustering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    gsea_dir = _write_gsea_run(
        tmp_path / "gsea",
        """<?xml version="1.0" encoding="UTF-8"?>
<EDB>
  <DTG GENESET="C5#POS_SET" NES="1.5" NP="0.01" FDR="0.1"
       HIT_INDICES="2 3" RANK_AT_ES="3" RANK_SCORE_AT_ES="0.4"/>
</EDB>
""",
        [("G0", 10.0), ("G1", 8.0), ("G2", 5.0), ("G3", 4.0), ("G4", -1.0)],
    )
    gct = tmp_path / "standard.gct"
    gct.write_text(
        "#1.2\n"
        "5\t2\n"
        "Name\tDescription\tSampleA\tSampleB\n"
        "G0\tdesc\t1.0\t2.0\n"
        "G1\tdesc\t3.0\t4.0\n"
        "G2\tdesc\t5.0\t6.0\n"
        "G3\tdesc\t7.0\t8.0\n"
        "G4\tdesc\t9.0\t10.0\n",
        encoding="utf-8",
    )
    clustered_inputs: list[pd.DataFrame] = []

    def fake_kmeans(data, cluster_max, seed):
        clustered_inputs.append(data.copy())
        return np.array([]), 1, None, np.zeros(len(data.index), dtype=int)

    monkeypatch.setattr(lera_lm, "kmeans_clustering_with_elbow", fake_kmeans)
    monkeypatch.setattr(lera_lm, "get_gene_summaries_for_params", lambda *_: {})
    monkeypatch.setattr(
        lera_lm,
        "clean_gene_summaries",
        lambda *_args, **_kwargs: ({}, 0, 0, 0.0, 0, 0, 0.0),
    )

    output_dir = tmp_path / "output"
    params = argparse.Namespace(
        zip=str(gsea_dir),
        gct=str(gct),
        output_dir=str(output_dir),
        pval=1.0,
        fdr=1.0,
        nes_mode="value",
        nes=0.0,
        nes_percentile=100.0,
        cluster_max=2,
        seed=0,
        geneinfo="none",
        organism="human",
    )

    positive, negative = lera_lm.main(params)

    assert len(clustered_inputs) == 1
    clustered = clustered_inputs[0]
    assert list(clustered.index) == ["G0", "G1"]
    assert list(clustered.columns) == ["SampleA", "SampleB"]
    assert clustered.loc["G0", "SampleA"] == pytest.approx(1.0)
    assert clustered.loc["G1", "SampleB"] == pytest.approx(4.0)
    assert positive[0]["core_genes"] == ["G0", "G1"]
    assert negative == {}


def test_lera_theme_pipeline_sends_negative_clusters_and_neg_phen(
    monkeypatch: pytest.MonkeyPatch,
):
    from coreenrich import runtime

    captured: dict[str, object] = {}

    def fake_query_and_process(*args, **_kwargs):
        captured["prompt"] = args[5]
        return {"response": "themes", "reasoning": "", "incomplete": False}, None

    monkeypatch.setattr(runtime, "_query_and_process", fake_query_and_process)
    params = argparse.Namespace(
        pos_phen="tumor",
        neg_phen="normal tissue",
        seed=0,
        temp=0.01,
    )
    analysis = {
        "Upregulated_Cluster_0": {"summary": "positive residual biology"},
        "Downregulated_Cluster_1": {"summary": "negative residual biology"},
    }
    request = runtime.prepare_lera_theme_request(analysis, params)
    assert request["upregulated"] == {
        "Upregulated_Cluster_0": "positive residual biology"
    }
    assert request["downregulated"] == {
        "Downregulated_Cluster_1": "negative residual biology"
    }
    assert request["neg_phen"] == "normal tissue"

    result = runtime.generate_overall_themes(
        client=None,
        model="phi4",
        is_llamacpp=True,
        exact_model="phi4",
        summaries=request["upregulated"],
        downregulated_summaries=request["downregulated"],
        pos_phen=request["pos_phen"],
        neg_phen=request["neg_phen"],
        params=params,
    )
    prompt = str(captured["prompt"])
    assert "negative residual biology" in prompt
    assert "normal tissue" in prompt
    assert "Downregulated Cluster Summaries" in prompt
    assert result["themes"] == "themes"


def test_residual_expression_matches_string_identifiers():
    gct = pd.DataFrame(
        {
            "NAME": ["7157", "0001"],
            "Description": ["na", "na"],
            "S1": [1.0, 3.0],
            "S2": [2.0, 4.0],
        }
    )
    covered, missing = lera_lm.gct_identifier_coverage(["7157", "0001"], gct)
    assert covered == 1.0
    assert missing == []
    joined = lera_lm.residual_expression_for_genes(["7157", "0001"], gct)
    assert joined.loc["7157"].tolist() == [1.0, 2.0]
    assert lera_lm.cluster_expression_average(joined) == 2.5


def test_cluster_colors_accept_noncontiguous_labels():
    palette = ["red", "blue"]
    assert lera_lm.colors_for_cluster_labels([0, 2, 0], palette) == [
        "red",
        "blue",
        "red",
    ]
