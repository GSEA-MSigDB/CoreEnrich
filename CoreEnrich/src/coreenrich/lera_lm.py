# Parse the Leading Edge Analysis of a GSEA Run and perform an LM based analysis of each cluster of leading edge genes

import csv
import json
import os
from coreenrich.lea_paths import get_output_dir
_OUT_DIR = str(get_output_dir('lera'))
import shutil
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from coreenrich.lea_io import diag
from coreenrich.utils import (
    clean_and_prepare_data_kmeans,
    clean_gene_summaries,
    get_gene_summaries,
    kmeans_clustering_with_elbow,
    prepare_gsea_results_workdir,
)


def parse_gct(file_path):
    """Read a GCT file and return its version, dimensions, and data frame.

    Args:
        file_path (str): Path to the GCT file.

    Returns:
        tuple: (version, dimensions, df) where `df` is a pandas DataFrame of the data.
    """
    df = pd.read_csv(file_path, sep="\t", skiprows=2)

    with open(file_path, "r") as file:
        lines = file.readlines()
        version = lines[0].strip()
        dimensions = lines[1].strip()

    sample_names = lines[2].strip().split("\t")
    df.columns = sample_names

    num_rows, num_columns = map(int, dimensions.split("\t"))

    # +2 accounts for the 'Name' and 'Description' columns
    if len(df) != num_rows or len(df.columns) != num_columns + 2:
        raise ValueError(
            "The data dimensions do not match the specified dimensions in the GCT file."
        )

    return version, dimensions, df


def main(params):
    """Main LERA workflow: extract GSEA leading-edge genes and perform clustering.

    Args:
        params: Namespace or object with CLI parameters (e.g., `zip`, `nes`, `pval`,
            `fdr`, `cluster_max`, `seed`, `gct`).
    """

    if not params.zip:
        diag(
            "Error: Please provide the --zip argument to specify the ZIP file or GSEA output directory of GSEA results."
        )
        return

    try:
        gsea_work_dir, remove_gsea_workdir = prepare_gsea_results_workdir(params.zip)
    except OSError as e:
        diag(f"Error: {e}")
        return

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
        return

    if not rnk_file:
        if remove_gsea_workdir:
            shutil.rmtree(gsea_work_dir, ignore_errors=True)
        diag(
            "Error: '.rnk' file not found in the 'edb' subdirectory of the GSEA results directory tree."
        )
        return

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

    data_rnk = pd.read_csv(rnk_file, sep="\t", header=None, names=["Gene", "Rank"])

    hit_indices_dict = {}
    for geneset in passing_sets:
        hit_indices = gsea_results_filtered.loc[geneset, "HIT_INDICES"].split(" ")
        hit_indices_dict[geneset] = [int(i) for i in hit_indices]

    relevant_indices_set = set()

    for geneset, indices in hit_indices_dict.items():
        rank_at_es = gsea_results_filtered.loc[geneset, "RANK_AT_ES"]

        if gsea_results_filtered.loc[geneset, "RANK_SCORE_AT_ES"] >= 0:
            # Positively enriched: keep hits up to and including the ES peak
            relevant_indices_set.update(
                index for index in indices if index <= rank_at_es
            )
        else:
            # Negatively enriched: keep hits at or beyond the ES trough
            closest_index = max((i for i in indices if i < rank_at_es), default=None)
            relevant_indices_set.update(
                index
                for index in indices
                if index == closest_index or index >= rank_at_es
            )

    # Expand to include non-leading-edge genes that still rank above the upper quartile
    positive_values = data_rnk.iloc[list(relevant_indices_set)].loc[
        data_rnk["Rank"] > 0, "Rank"
    ]
    upper_quartile_positive = positive_values.quantile(0.75)
    lera_genes_positive = data_rnk[
        (~data_rnk.index.isin(relevant_indices_set))
        & (data_rnk["Rank"] > upper_quartile_positive)
    ]["Gene"]

    negative_values = data_rnk.iloc[list(relevant_indices_set)].loc[
        data_rnk["Rank"] < 0, "Rank"
    ]
    lower_quartile_negative = negative_values.quantile(0.25)
    lera_genes_negative = data_rnk[
        (~data_rnk.index.isin(relevant_indices_set))
        & (data_rnk["Rank"] < lower_quartile_negative)
    ]["Gene"]

    diag(f"Residual positive genes: {len(lera_genes_positive)}")
    diag(f"Residual negative genes: {len(lera_genes_negative)}")

    gct_file_path = params.gct
    _, _, gct_data = parse_gct(gct_file_path)

    residual_positive_df = pd.DataFrame(
        index=lera_genes_positive, columns=gct_data.columns[2:]
    )
    residual_negative_df = pd.DataFrame(
        index=lera_genes_negative, columns=gct_data.columns[2:]
    )

    for gene in lera_genes_positive:
        if gene in gct_data["NAME"].values:
            residual_positive_df.loc[gene] = (
                gct_data.loc[gct_data["NAME"] == gene].iloc[:, 2:].values[0]
            )
    for gene in lera_genes_negative:
        if gene in gct_data["NAME"].values:
            residual_negative_df.loc[gene] = (
                gct_data.loc[gct_data["NAME"] == gene].iloc[:, 2:].values[0]
            )

    lera_genes_positive_filled = clean_and_prepare_data_kmeans(residual_positive_df)

    cluster_labels_pos = np.array([], dtype=int)
    elbow_point_pos = 0
    wcss_pos = np.array([])
    if not lera_genes_positive_filled.empty and lera_genes_positive_filled.shape[1] > 0:
        wcss_pos, elbow_point_pos, _kmeans_clusters_pos, cluster_labels_pos = (
            kmeans_clustering_with_elbow(
                lera_genes_positive_filled, params.cluster_max, params.seed
            )
        )
    else:
        diag("No positive residual genes to cluster.")

    if len(wcss_pos) > 0:
        plt.plot(
            range(
                1, min(params.cluster_max, len(lera_genes_positive_filled.index)) + 1
            ),
            wcss_pos,
            marker="o",
        )
        plt.xlabel("Number of Clusters")
        plt.ylabel("Within-Cluster Sum of Squares (WCSS)")
        plt.title("kMeans Elbow Plot - Positive Genes")
        plt.axvline(x=elbow_point_pos, color="red", linestyle="--", label="Elbow Point")
        plt.legend()
        plt.savefig(f"{out_dir}/positive_genes_cluster_elbow.png")
        plt.close()
        diag(f"k-means elbow (positive): k={elbow_point_pos}")

    if len(cluster_labels_pos) > 0:
        clustered_positive_data = lera_genes_positive_filled.copy()
        clustered_positive_data["Cluster"] = cluster_labels_pos
        clustered_positive_data = clustered_positive_data.sort_values("Cluster")
        heatmap_positive_data = clustered_positive_data.drop(columns=["Cluster"])
        cluster_labels_sorted = clustered_positive_data["Cluster"].values
        num_clusters = len(set(cluster_labels_pos))
        cluster_palette = plt.cm.tab20(np.linspace(0, 1, num_clusters))
        cluster_colors = [cluster_palette[label] for label in cluster_labels_sorted]
        _, ax = plt.subplots(figsize=(12, 10))
        heatmap = ax.imshow(
            heatmap_positive_data,
            aspect="auto",
            interpolation="nearest",
            cmap="viridis",
        )
        cbar = plt.colorbar(heatmap, ax=ax)
        cbar.set_label("Expression Level")
        for i, color in enumerate(cluster_colors):
            ax.add_patch(
                plt.Rectangle(
                    (0, i), width=-0.5, height=1, color=color, transform=ax.transData
                )
            )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("K-Means Heatmap for Positive Genes with Cluster Information")
        plt.savefig(f"{out_dir}/kmeans_positive_cluster_heatmap.png")
        plt.close()

    lera_genes_negative_filled = clean_and_prepare_data_kmeans(residual_negative_df)

    cluster_labels_neg = np.array([], dtype=int)
    elbow_point_neg = 0
    wcss_neg = np.array([])
    if not lera_genes_negative_filled.empty and lera_genes_negative_filled.shape[1] > 0:
        wcss_neg, elbow_point_neg, _kmeans_clusters_neg, cluster_labels_neg = (
            kmeans_clustering_with_elbow(
                lera_genes_negative_filled, params.cluster_max, params.seed
            )
        )
    else:
        diag("No negative residual genes to cluster.")

    if len(wcss_neg) > 0:
        plt.plot(
            range(
                1, min(params.cluster_max, len(lera_genes_negative_filled.index)) + 1
            ),
            wcss_neg,
            marker="o",
        )
        plt.xlabel("Number of Clusters")
        plt.ylabel("Within-Cluster Sum of Squares (WCSS)")
        plt.title("kMeans Elbow Plot - Negative Genes")
        plt.axvline(x=elbow_point_neg, color="red", linestyle="--", label="Elbow Point")
        plt.legend()
        plt.savefig(f"{out_dir}/negative_genes_cluster_elbow.png")
        plt.close()
        diag(f"k-means elbow (negative): k={elbow_point_neg}")

    if len(cluster_labels_neg) > 0:
        clustered_negative_data = lera_genes_negative_filled.copy()
        clustered_negative_data["Cluster"] = cluster_labels_neg
        clustered_negative_data = clustered_negative_data.sort_values("Cluster")
        heatmap_negative_data = clustered_negative_data.drop(columns=["Cluster"])
        cluster_labels_sorted_neg = clustered_negative_data["Cluster"].values
        num_clusters_neg = len(set(cluster_labels_neg))
        cluster_palette_neg = plt.cm.tab20(np.linspace(0, 1, num_clusters_neg))
        cluster_colors_neg = [
            cluster_palette_neg[label] for label in cluster_labels_sorted_neg
        ]
        _, ax = plt.subplots(figsize=(12, 10))
        heatmap = ax.imshow(
            heatmap_negative_data,
            aspect="auto",
            interpolation="nearest",
            cmap="viridis",
        )
        cbar = plt.colorbar(heatmap, ax=ax)
        cbar.set_label("Expression Level")
        for i, color in enumerate(cluster_colors_neg):
            ax.add_patch(
                plt.Rectangle(
                    (0, i), width=-0.5, height=1, color=color, transform=ax.transData
                )
            )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("K-Means Heatmap for Negative Genes with Cluster Information")
        plt.savefig(f"{out_dir}/kmeans_negative_cluster_heatmap.png")
        plt.close()

    relevant_clusters_pos = []
    relevant_clusters_neg = []

    for i in range(elbow_point_pos):
        relevant_clusters_pos.append(i)

    for i in range(elbow_point_neg):
        relevant_clusters_neg.append(i)

    cluster_data_pos = {}
    cluster_data_neg = {}

    all_genes = set()

    for cluster_id in relevant_clusters_pos:
        cluster_indices_pos = np.where(cluster_labels_pos == cluster_id)[0]
        cluster_pos = lera_genes_positive_filled.iloc[cluster_indices_pos]
        cluster_genes_pos = cluster_pos.index.values
        all_genes.update(cluster_genes_pos)

    for cluster_id in relevant_clusters_neg:
        cluster_indices_neg = np.where(cluster_labels_neg == cluster_id)[0]
        cluster_neg = lera_genes_negative_filled.iloc[cluster_indices_neg]
        cluster_genes_neg = cluster_neg.index.values
        all_genes.update(cluster_genes_neg)

    raw_summaries = get_gene_summaries(list(all_genes))
    (
        cleaned_summaries,
        original_char_count,
        filtered_char_count,
        char_filtration_percentage,
        original_sentence_count,
        filtered_sentence_count,
        sentence_filtration_percentage,
    ) = clean_gene_summaries(raw_summaries, threshold=0.8)

    diag(
        f"Gene summary filtration: {sentence_filtration_percentage:.1f}% of sentences removed"
    )

    with open(f"{out_dir}/global_filtration_summary.log", "w") as log_file:
        log_file.write(f"Original Character Count: {original_char_count}\n")
        log_file.write(f"Filtered Character Count: {filtered_char_count}\n")
        log_file.write("\n")
        log_file.write(f"Original Sentence Count: {original_sentence_count}\n")
        log_file.write(f"Filtered Sentence Count: {filtered_sentence_count}\n")
        log_file.write("\n")
        log_file.write(
            f"Char Filtration Percentage: {char_filtration_percentage:.2f}%\n"
        )
        log_file.write(
            f"Sentence Filtration Percentage: {sentence_filtration_percentage:.2f}%\n"
        )

    with open(f"{out_dir}/raw_gene_summaries.json", "w") as raw_file:
        json.dump(raw_summaries, raw_file, indent=4)
    with open(f"{out_dir}/cleaned_gene_summaries.json", "w") as cleaned_file:
        json.dump(cleaned_summaries, cleaned_file, indent=4)

    for cluster_id in relevant_clusters_pos:
        cluster_indices_pos = np.where(cluster_labels_pos == cluster_id)[0]
        cluster_pos = lera_genes_positive_filled.iloc[cluster_indices_pos]
        cluster_gene_sets_pos = cluster_pos.index.values
        cluster_genes_sum_pos = cluster_pos.sum()
        cluster_genes_pos = cluster_pos.index.values

        cluster_data_pos[cluster_id] = {
            "cluster_average": sum(cluster_genes_sum_pos) / len(cluster_genes_sum_pos),
            "core_genes": {},
        }

        if params.geneinfo == "full":
            for gene in set(cluster_genes_pos):
                cluster_data_pos[cluster_id]["core_genes"][gene] = (
                    cleaned_summaries.get(gene, "No Summary")
                )
        else:
            cluster_data_pos[cluster_id]["core_genes"] = list(cluster_gene_sets_pos)

    with open(f"{out_dir}/cluster_positive_genes.json", "w") as file:
        json.dump(cluster_data_pos, file)

    for cluster_id in relevant_clusters_neg:
        cluster_indices_neg = np.where(cluster_labels_neg == cluster_id)[0]
        cluster_neg = lera_genes_negative_filled.iloc[cluster_indices_neg]
        cluster_gene_sets_neg = cluster_neg.index.values
        cluster_genes_sum_neg = cluster_neg.sum()
        cluster_genes_neg = cluster_neg.index.values

        cluster_data_neg[cluster_id] = {
            "cluster_average": sum(cluster_genes_sum_neg) / len(cluster_genes_sum_neg),
            "core_genes": {},
        }

        if params.geneinfo == "full":
            for gene in set(cluster_genes_neg):
                cluster_data_neg[cluster_id]["core_genes"][gene] = (
                    cleaned_summaries.get(gene, "No Summary")
                )
        else:
            cluster_data_neg[cluster_id]["core_genes"] = list(cluster_gene_sets_neg)

    with open(f"{out_dir}/cluster_negative_genes.json", "w") as file:
        json.dump(cluster_data_neg, file)


    # Write per-cluster gene lists to CSV
    with open(f"{out_dir}/positive_clusters_genes.csv", "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Cluster_ID", "Gene"])

        for cluster_id, data in cluster_data_pos.items():
            if params.geneinfo == "full":
                for gene in data["core_genes"].keys():
                    writer.writerow([cluster_id, gene])
            else:
                for gene in data["core_genes"]:
                    writer.writerow([cluster_id, gene])


    with open(f"{out_dir}/negative_clusters_genes.csv", "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Cluster_ID", "Gene"])

        for cluster_id, data in cluster_data_neg.items():
            if params.geneinfo == "full":
                for gene in data["core_genes"].keys():
                    writer.writerow([cluster_id, gene])
            else:
                for gene in data["core_genes"]:
                    writer.writerow([cluster_id, gene])

    if remove_gsea_workdir:
        shutil.rmtree(gsea_work_dir, ignore_errors=True)

    return cluster_data_pos, cluster_data_neg


if __name__ == "__main__":
    main()
