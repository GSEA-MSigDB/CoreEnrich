# Parse the Leading Edge Analysis of a GSEA Run and perform an LM based analysis of each cluster of leading edge genes

import os
from coreenrich.lea_paths import get_output_dir
_OUT_DIR = str(get_output_dir('lea'))
import re
import shutil
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from coreenrich.lea_io import diag
from coreenrich.utils import (
    clean_and_prepare_data_jaccard,
    clean_and_prepare_data_kmeans,
    clean_gene_summaries,
    generate_jaccard_cluster_data,
    get_gene_summaries,
    jaccard_clustering,
    kmeans_clustering_with_elbow,
    load_humannet_graph,
    prepare_gsea_results_workdir,
    subcluster_genes,
)


def flatten_clusters(cluster_data, prefix="Cluster_"):
    """Flatten nested cluster dictionaries into a single-level mapping.

    Args:
        cluster_data (dict): Nested cluster structure where leaf dicts contain a
            "gene_sets" entry.
        prefix (str): Prefix to use for generated flattened keys.

    Returns:
        dict: Mapping from flattened cluster keys to the corresponding leaf dicts.
    """
    flat = {}
    for key, value in cluster_data.items():
        if isinstance(value, dict) and "gene_sets" in value:
            flat[f"{prefix}{key}"] = value
        elif isinstance(value, dict):
            # Recursively flatten nested clusters with updated prefix
            sub_flat = flatten_clusters(value, prefix=f"{prefix}{key}_sub")
            flat.update(sub_flat)
    return flat


def main(params):
    """Main LEA workflow: load GSEA results, cluster leading-edge genes, and return clusters.

    Args:
        params: Namespace or object with CLI parameters (e.g., `zip`, `nes`, `pval`,
            `fdr`, `cluster_method`, `cluster_max`, `seed`, `geneinfo`).

    Returns:
        dict: Flattened cluster data mapping integer cluster ids to cluster metadata.
    """

    if not params.zip:
        diag(
            "Error: Please provide the --zip argument to specify the ZIP file or GSEA output directory of GSEA results."
        )
        return {}

    try:
        gsea_work_dir, remove_gsea_workdir = prepare_gsea_results_workdir(params.zip)
    except OSError as e:
        diag(f"Error: {e}")
        return {}

    edb_file = ""
    rnk_file = ""
    for root, _, files in os.walk(gsea_work_dir):
        for file in files:
            if file == "results.edb":
                edb_file = os.path.join(root, file)
            elif file.endswith(".rnk") and "edb" in root:
                rnk_file = os.path.join(root, file)

        if edb_file and rnk_file:
            break

    if not edb_file:
        if remove_gsea_workdir:
            shutil.rmtree(gsea_work_dir, ignore_errors=True)
        diag("Error: 'results.edb' file not found in the GSEA results directory tree.")
        return {}

    if not rnk_file:
        if remove_gsea_workdir:
            shutil.rmtree(gsea_work_dir, ignore_errors=True)
        diag(
            "Error: '.rnk' file not found in the 'edb' subdirectory of the GSEA results directory tree."
        )
        return {}

    out_dir = getattr(params, "output_dir", None) or _OUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    tree = ET.parse(edb_file)
    root = tree.getroot()

    geneset_list = []
    nes_list = []
    np_list = []
    fdr_list = []
    hit_indices_list = []
    rank_at_es_list = []
    rank_score_at_es_list = []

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

    gsea_results_filtered = gsea_results[
        (abs(gsea_results["NES"]) >= params.nes)
        & (gsea_results["NP"] <= params.pval)
        & (gsea_results["FDR"] <= params.fdr)
    ]

    passing_sets = gsea_results_filtered.index.tolist()

    if not passing_sets:
        diag("No gene sets passed filtering thresholds; no clusters to analyze.")
        if remove_gsea_workdir:
            shutil.rmtree(gsea_work_dir, ignore_errors=True)
        return {}

    diag(f"{len(passing_sets)} gene sets passed filters")
    data_rnk = pd.read_csv(rnk_file, sep="\t", header=None, names=["Gene", "Rank"])

    hit_indices_dict = {}
    for geneset in passing_sets:
        hit_indices = gsea_results_filtered.loc[geneset, "HIT_INDICES"].split(" ")
        hit_indices_dict[geneset] = [int(i) for i in hit_indices]

    leading_edge_df = pd.DataFrame(
        np.full((len(data_rnk), len(passing_sets)), np.nan),
        index=data_rnk["Gene"],
        columns=passing_sets,
    )

    for geneset, indices in hit_indices_dict.items():
        rank_at_es = gsea_results_filtered.loc[geneset, "RANK_AT_ES"]

        if gsea_results_filtered.loc[geneset, "RANK_SCORE_AT_ES"] >= 0:
            # Positively enriched: keep hits up to and including the ES peak
            relevant_indices = [index for index in indices if index <= rank_at_es]
        else:
            # Negatively enriched: keep hits at or beyond the ES trough
            closest_index = max((i for i in indices if i < rank_at_es), default=None)
            relevant_indices = [
                index
                for index in indices
                if index == closest_index or index >= rank_at_es
            ]

        for index in relevant_indices:
            leading_edge_df.loc[data_rnk.iloc[index]["Gene"], geneset] = (
                data_rnk.iloc[index]["Rank"]
            )

    leading_edge_df.to_csv(f"{out_dir}/leading_edge_output.tsv", sep="\t")

    if params.cluster_method == "kmeans":
        # NaN → 0 fill: the rnk metric for leading-edge genes, 0 otherwise
        leading_edge_df_filled = clean_and_prepare_data_kmeans(leading_edge_df)

        wcss, elbow_point, kmeans_clusters, cluster_labels = (
            kmeans_clustering_with_elbow(
                leading_edge_df_filled, params.cluster_max, params.seed
            )
        )

        plt.plot(
            range(1, min(params.cluster_max, len(leading_edge_df_filled.index)) + 1),
            wcss,
            marker="o",
        )
        plt.xlabel("Number of Clusters")
        plt.ylabel("Within-Cluster Sum of Squares (WCSS)")
        plt.title("kMeans Elbow Plot")
        plt.axvline(x=elbow_point, color="red", linestyle="--", label="Elbow Point")
        plt.legend()
        # Save elbow plot with a safe, descriptive filename derived from the GSEA workdir
        safe_prefix = (
            re.sub(
                r"[^A-Za-z0-9_.-]+",
                "_",
                os.path.basename(os.path.normpath(gsea_work_dir)),
            ).strip("_")
            if "gsea_work_dir" in locals() and gsea_work_dir
            else "gsea"
        )
        elbow_filename = os.path.join(
            out_dir, f"{safe_prefix}_cluster_elbow.png"
        )
        plt.savefig(elbow_filename)
        diag(f"k-means elbow: k={elbow_point} (plot saved to {elbow_filename})")

        relevant_clusters = list(range(elbow_point))
        cluster_data = {}

        for cluster_id in relevant_clusters:
            cluster_indices = np.where(cluster_labels == cluster_id)[0]
            cluster = leading_edge_df_filled.iloc[cluster_indices]
            cluster_gene_sets = cluster.index.values
            cluster_genes_sum = cluster.sum()
            cluster_genes = cluster_genes_sum.index[
                np.nonzero(cluster_genes_sum)
            ].tolist()
            cluster_genes_set = list(set(cluster_genes))

            mean_rank = 0
            if cluster_genes_set:
                cluster_ranks = data_rnk.loc[
                    data_rnk["Gene"].isin(cluster_genes_set), "Rank"
                ]
                if not cluster_ranks.empty:
                    mean_rank = cluster_ranks.mean()

            direction = 1 if mean_rank >= 0 else -1

            cluster_data[cluster_id] = {
                "gene_sets": list(set(cluster_gene_sets)),
                "gene_count": len(cluster_genes_set),
                "core_genes": {},
                "direction": direction,
            }

            if params.geneinfo == "full":
                cluster_data[cluster_id]["core_genes"] = get_gene_summaries(
                    cluster_genes_set
                )

            else:
                cluster_data[cluster_id]["core_genes"] = cluster_genes_set

        for cluster_id, data in cluster_data.items():
            diag(f"Cluster {cluster_id}: {data['gene_count']} genes, direction={data['direction']}")
    elif params.cluster_method == "jaccard":
        leading_edge_df_filled = clean_and_prepare_data_jaccard(leading_edge_df)
        leading_edge_df_filled.to_csv(
            f"{out_dir}/leading_edge_output_binarized.tsv", sep="\t"
        )

        cluster_labels, optimal_clusters = jaccard_clustering(
            leading_edge_df_filled, params.cluster_max, output_dir=out_dir
        )
        cluster_data = generate_jaccard_cluster_data(
            leading_edge_df_filled, params, cluster_labels=cluster_labels
        )
        flattened_cluster_data = flatten_clusters(cluster_data)

        for cluster_key, cluster_info in flattened_cluster_data.items():
            core_genes_list = []
            if isinstance(cluster_info.get("core_genes"), dict):
                core_genes_list = list(cluster_info["core_genes"].keys())
            elif isinstance(cluster_info.get("core_genes"), list):
                core_genes_list = cluster_info["core_genes"]

            mean_rank = 0
            if core_genes_list:
                cluster_ranks = data_rnk.loc[
                    data_rnk["Gene"].isin(core_genes_list), "Rank"
                ]
                if not cluster_ranks.empty:
                    mean_rank = cluster_ranks.mean()

            flattened_cluster_data[cluster_key]["direction"] = (
                1 if mean_rank >= 0 else -1
            )
            diag(
                f"{cluster_key} Direction: {flattened_cluster_data[cluster_key]['direction']}"
            )

        if remove_gsea_workdir:
            shutil.rmtree(gsea_work_dir, ignore_errors=True)
        return flattened_cluster_data

    elif params.cluster_method == "network":
        leading_edge_df_filled = clean_and_prepare_data_jaccard(leading_edge_df)
        leading_edge_df_filled.to_csv(
            f"{out_dir}/leading_edge_output_binarized.tsv", sep="\t"
        )

        combined_genes = leading_edge_df_filled.index[
            leading_edge_df_filled.sum(axis=1) >= 1
        ].tolist()
        if not combined_genes:
            diag("No leading-edge genes found for network clustering.")
            if remove_gsea_workdir:
                shutil.rmtree(gsea_work_dir, ignore_errors=True)
            return {}

        try:
            humannet_graph = load_humannet_graph(cache_dir="./cache")
        except Exception as e:
            diag(
                f"Warning: Failed to load HumanNet network for LEA network clustering: {e}"
            )
            humannet_graph = None

        if humannet_graph is None and params.geneinfo != "full":
            diag(
                "Warning: HumanNet could not be loaded; network subclustering needs --geneinfo full "
                "to fall back to semantic (TF-IDF) subclustering. Using a single combined cluster."
            )

        if params.geneinfo == "full":
            raw = get_gene_summaries(combined_genes)
            cleaned, *_ = clean_gene_summaries(raw, threshold=0.8)
            core_genes_dict = {g: cleaned.get(g, "No Summary") for g in combined_genes}
        else:
            core_genes_dict = {g: "" for g in combined_genes}

        # Sanitize the workdir basename for use in filenames
        safe_prefix = (
            re.sub(
                r"[^A-Za-z0-9_.-]+",
                "_",
                os.path.basename(os.path.normpath(gsea_work_dir)),
            ).strip("_")
            if "gsea_work_dir" in locals() and gsea_work_dir
            else "gsea"
        )
        subclusters = subcluster_genes(
            cluster_id="Network",
            core_genes=core_genes_dict,
            humannet_graph=humannet_graph,
            max_subclusters=5,
            allow_semantic_fallback=(params.geneinfo == "full"),
            subcluster_graph_dir=out_dir,
            subcluster_graph_prefix=f"{safe_prefix}_Network",
        )

        cluster_data = {}
        cid = 1
        for _, sc_val in subclusters.items():
            sc_genes = sc_val.get("genes", {})
            sc_gene_list = (
                list(sc_genes.keys()) if isinstance(sc_genes, dict) else list(sc_genes)
            )

            contributing_sets = []
            gene_set_cols = list(leading_edge_df_filled.columns)
            sc_gene_set = set(sc_gene_list)
            for col in gene_set_cols:
                genes_in_col = set(
                    leading_edge_df_filled.index[
                        leading_edge_df_filled[col] == 1
                    ].tolist()
                )
                if sc_gene_set & genes_in_col:
                    contributing_sets.append(col)

            cluster_data[cid] = {
                "gene_sets": contributing_sets,
                "gene_count": len(sc_gene_list),
                "core_genes": sc_genes if params.geneinfo == "full" else sc_gene_list,
            }
            cid += 1

        flattened_cluster_data = flatten_clusters(cluster_data)

        for cluster_key, cluster_info in flattened_cluster_data.items():
            core_genes_list = []
            if isinstance(cluster_info.get("core_genes"), dict):
                core_genes_list = list(cluster_info["core_genes"].keys())
            elif isinstance(cluster_info.get("core_genes"), list):
                core_genes_list = cluster_info["core_genes"]

            mean_rank = 0
            if core_genes_list:
                cluster_ranks = data_rnk.loc[
                    data_rnk["Gene"].isin(core_genes_list), "Rank"
                ]
                if not cluster_ranks.empty:
                    mean_rank = cluster_ranks.mean()

            flattened_cluster_data[cluster_key]["direction"] = (
                1 if mean_rank >= 0 else -1
            )
            diag(
                f"{cluster_key} Direction: {flattened_cluster_data[cluster_key]['direction']}"
            )

        if remove_gsea_workdir:
            shutil.rmtree(gsea_work_dir, ignore_errors=True)
        return flattened_cluster_data

    else:
        raise RuntimeError(
            "Error: Invalid clustering method specified. Please choose one of 'kmeans', 'jaccard', or 'network'."
        )

    if remove_gsea_workdir:
        shutil.rmtree(gsea_work_dir, ignore_errors=True)

    return cluster_data


if __name__ == "__main__":
    main()
