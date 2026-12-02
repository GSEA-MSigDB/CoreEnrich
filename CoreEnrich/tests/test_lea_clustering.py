import argparse

import numpy as np
import pandas as pd
import pytest

from coreenrich.lea_lm import (
    build_kmeans_lea_cluster_data,
    flatten_clusters,
    leading_edge_hit_indices,
)
from coreenrich.resource_limits import ResourceLimitError
from coreenrich.utils import (
    cap_network_communities,
    clean_and_prepare_data_jaccard,
    find_optimal_jaccard_clusters,
    generate_jaccard_cluster_data,
    jaccard_clustering,
    jaccard_core_gene_symbols,
    kmeans_clustering_with_elbow,
    prepare_lea_kmeans_features,
    subcluster_genes,
    subcluster_genes_semantic,
    visualize_subclusters,
)


def test_leading_edge_positive_keeps_hits_up_to_peak():
    assert leading_edge_hit_indices([0, 2, 5, 9], rank_at_es=5, nes=1.2) == [
        0,
        2,
        5,
    ]


def test_leading_edge_negative_keeps_hits_from_trough():
    assert leading_edge_hit_indices(
        [1, 4, 7, 10], rank_at_es=7, nes=-1.5
    ) == [7, 10]


def test_leading_edge_matches_gsea_java_and_fgsea_contract():
    """Synthetic gold for the documented Broad GSEA / fgsea leading-edge rule.

    Positive NES keeps hits at or before RANK_AT_ES. Negative NES keeps hits
    at or after RANK_AT_ES (the reverse-peak / trough), including that peak
    hit and excluding the closest prior hit.
    """
    hits = [0, 3, 6, 9, 12]
    assert leading_edge_hit_indices(hits, rank_at_es=6, nes=2.1) == [0, 3, 6]
    assert leading_edge_hit_indices(hits, rank_at_es=6, nes=-2.1) == [6, 9, 12]
    assert 3 not in leading_edge_hit_indices(hits, rank_at_es=6, nes=-2.1)


def test_kmeans_cluster_schema_maps_genes_not_sets():
    df = pd.DataFrame(
        {
            "HALLMARK_APOPTOSIS": [1.2, 0.0, 0.8],
            "HALLMARK_P53": [0.9, 0.0, 0.0],
            "HALLMARK_MYC": [0.0, -1.1, 0.0],
        },
        index=["TP53", "MYC", "BAX"],
    )
    rnk = pd.DataFrame({"Gene": ["TP53", "MYC", "BAX"], "Rank": [2.0, -3.0, 1.5]})
    labels = np.array([0, 1, 0])

    clusters = build_kmeans_lea_cluster_data(
        df, labels, rnk, geneinfo="none", n_clusters=2
    )

    assert set(clusters[0]["core_genes"]) == {"TP53", "BAX"}
    assert clusters[0]["gene_count"] == 2
    assert "HALLMARK_APOPTOSIS" in clusters[0]["gene_sets"]
    assert "HALLMARK_MYC" not in clusters[0]["gene_sets"]
    assert clusters[0]["direction"] == 1

    assert clusters[1]["core_genes"] == ["MYC"]
    assert clusters[1]["gene_sets"] == ["HALLMARK_MYC"]
    assert clusters[1]["direction"] == -1

    flat = flatten_clusters(clusters)
    assert "Cluster_0" in flat
    assert flat["Cluster_0"]["gene_count"] == 2


def test_cluster_direction_uses_majority_sign_not_mean():
    df = pd.DataFrame({"SET": [1.0, 1.0, 1.0]}, index=["A", "B", "C"])
    rnk = pd.DataFrame(
        {"Gene": ["A", "B", "C"], "Rank": [10.0, -1.0, -1.0]}
    )
    clusters = build_kmeans_lea_cluster_data(
        df, np.array([0, 0, 0]), rnk, geneinfo="none", n_clusters=1
    )
    assert clusters[0]["direction"] == -1

    tied = build_kmeans_lea_cluster_data(
        pd.DataFrame({"SET": [1.0, 1.0]}, index=["A", "B"]),
        np.array([0, 0]),
        pd.DataFrame({"Gene": ["A", "B"], "Rank": [5.0, -1.0]}),
        geneinfo="none",
        n_clusters=1,
    )
    assert tied[0]["direction"] == 0


def test_jaccard_intersection_vs_union():
    df = pd.DataFrame(
        {"SET_A": [1, 1, 0], "SET_B": [1, 0, 1]},
        index=["G1", "G2", "G3"],
    )
    assert jaccard_core_gene_symbols(df, "intersection") == ["G1"]
    assert jaccard_core_gene_symbols(df, "union") == ["G1", "G2", "G3"]


def test_zero_rank_is_membership_not_absence():
    df = pd.DataFrame(
        {"SET_A": [0.0, np.nan], "SET_B": [np.nan, 1.5]},
        index=["ZERO", "POS"],
    )
    binary = clean_and_prepare_data_jaccard(df)
    assert int(binary.loc["ZERO", "SET_A"]) == 1
    assert int(binary.loc["ZERO", "SET_B"]) == 0

    features = prepare_lea_kmeans_features(df)
    assert float(features.loc["ZERO", "SET_A__member"]) == 1.0
    assert float(features.loc["ZERO", "SET_A__rank"]) == 0.0
    assert float(features.loc["ZERO", "SET_B__member"]) == 0.0


def test_kmeans_selects_three_separated_groups():
    values = np.full((9, 3), np.nan)
    values[0:3, 0] = 1.0
    values[3:6, 1] = 1.0
    values[6:9, 2] = 1.0
    df = pd.DataFrame(
        values,
        columns=["SET_A", "SET_B", "SET_C"],
        index=[f"G{i}" for i in range(9)],
    )
    features = prepare_lea_kmeans_features(df)
    _, k, _, labels = kmeans_clustering_with_elbow(features, cluster_max=3, seed=0)
    assert k == 3
    assert len(set(labels)) == 3


def test_jaccard_two_disjoint_sets_are_not_forced_together(tmp_path):
    df = pd.DataFrame(
        {"SET_A": [1, 1, 0], "SET_B": [0, 0, 1]},
        index=["G1", "G2", "G3"],
    )
    labels, n_clusters = jaccard_clustering(
        df, max_clusters=3, output_dir=str(tmp_path)
    )
    assert n_clusters == 2
    assert len(set(labels)) == 2

    params = argparse.Namespace(
        cluster_max=3,
        geneinfo="none",
        lea_core="intersection",
        output_dir=str(tmp_path),
    )
    cluster_data = generate_jaccard_cluster_data(
        df, params, cluster_labels=labels
    )
    flat = flatten_clusters(cluster_data)
    assert len(flat) == 2
    cores = {tuple(sorted(info["core_genes"])) for info in flat.values()}
    assert ("G1", "G2") in cores
    assert ("G3",) in cores


def test_jaccard_two_sets_respect_cluster_max_one(tmp_path):
    df = pd.DataFrame(
        {"SET_A": [1, 0], "SET_B": [0, 1]},
        index=["G1", "G2"],
    )
    labels, n_clusters = jaccard_clustering(
        df, max_clusters=1, output_dir=str(tmp_path)
    )
    assert n_clusters == 1
    assert list(labels) == [1, 1]


def test_jaccard_negative_silhouette_requires_real_relative_improvement():
    assert (
        find_optimal_jaccard_clusters(
            [-0.2, -0.3, -0.19],
            [2, 3, 4],
            threshold_multiplier=1.1,
        )
        == 2
    )
    assert (
        find_optimal_jaccard_clusters(
            [-0.2, -0.3, -0.17],
            [2, 3, 4],
            threshold_multiplier=1.1,
        )
        == 4
    )


def test_jaccard_checks_quadratic_allocation_before_distance_matrix(
    tmp_path, monkeypatch
):
    from coreenrich import utils

    df = pd.DataFrame(
        {
            "SET_A": [1, 0, 0],
            "SET_B": [0, 1, 0],
            "SET_C": [0, 0, 1],
        },
        index=["G1", "G2", "G3"],
    )
    monkeypatch.setattr(
        utils,
        "checked_product",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ResourceLimitError("Jaccard allocation blocked")
        ),
    )
    monkeypatch.setattr(
        utils,
        "pairwise_distances",
        lambda *_args, **_kwargs: pytest.fail("distance matrix must not be built"),
    )
    with pytest.raises(ResourceLimitError, match="allocation blocked"):
        jaccard_clustering(df, max_clusters=3, output_dir=str(tmp_path))


def test_semantic_checks_quadratic_allocation_before_distance_matrix(monkeypatch):
    from coreenrich import utils

    monkeypatch.setattr(
        utils,
        "checked_product",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ResourceLimitError("Semantic allocation blocked")
        ),
    )
    monkeypatch.setattr(
        utils,
        "pairwise_distances",
        lambda *_args, **_kwargs: pytest.fail("distance matrix must not be built"),
    )
    with pytest.raises(ResourceLimitError, match="Semantic allocation blocked"):
        subcluster_genes_semantic(
            "C",
            {
                "A": "alpha signaling pathway",
                "B": "beta metabolic pathway",
                "C": "gamma repair pathway",
            },
        )


def test_subcluster_legend_matches_remainder_nodes(tmp_path, monkeypatch):
    import igraph as ig
    import networkx  # noqa: F401
    from coreenrich import utils

    graph = ig.Graph.TupleList(
        [("A", "B"), ("B", "C")],
        vertex_name_attr="name",
    )
    graph.es["weight"] = [1.0, 1.0]
    entries: list[dict] = []
    real_line = utils.plt.Line2D

    def capture_line(*args, **kwargs):
        entries.append(kwargs)
        return real_line(*args, **kwargs)

    monkeypatch.setattr(utils.plt, "Line2D", capture_line)
    visualize_subclusters(
        "Cluster",
        graph,
        [{"A", "B"}],
        {"C", "NOT_IN_GRAPH"},
        output_dir=str(tmp_path),
    )

    remainder = [entry for entry in entries if entry.get("label", "").startswith("Remainder")]
    assert len(remainder) == 1
    assert remainder[0]["label"] == "Remainder (1 genes)"
    assert remainder[0]["markerfacecolor"] == "lightgray"


def test_cap_network_communities_counts_remainder_against_max():
    pairs = [{"A1", "A2"}, {"B1", "B2"}, {"C1", "C2"}, {"D1", "D2"}]
    kept, remainder = cap_network_communities(pairs, max_subclusters=2)
    assert len(kept) == 1
    assert remainder
    assert len(kept) + (1 if remainder else 0) == 2
    assigned = set().union(*kept) | remainder
    assert assigned == set().union(*pairs)


def test_network_subclustering_respects_max_and_seed(tmp_path):
    import igraph as ig

    pairs = [("A1", "A2"), ("B1", "B2"), ("C1", "C2"), ("D1", "D2")]
    graph = ig.Graph.TupleList(pairs, vertex_name_attr="name")
    graph.es["weight"] = [1.0] * graph.ecount()
    core = {gene: "desc" for pair in pairs for gene in pair}

    result = subcluster_genes(
        cluster_id="Network",
        core_genes=core,
        humannet_graph=graph,
        max_subclusters=2,
        allow_semantic_fallback=False,
        seed=7,
        subcluster_graph_dir=str(tmp_path),
        subcluster_graph_prefix="net",
    )
    assert len(result) <= 2
    assigned = set()
    for bucket in result.values():
        assigned.update(bucket["genes"].keys())
    assert assigned == set(core)
