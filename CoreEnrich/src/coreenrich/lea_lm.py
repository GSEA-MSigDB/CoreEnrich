# Parse the Leading Edge Analysis of a GSEA Run and perform an LM based analysis of each cluster of leading edge genes

import os
import re
import shutil

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from coreenrich.gsea_parse import (
    count_by_nes_sign,
    filter_gsea_results,
    find_edb_and_rnk,
    leading_edge_hit_indices,
    parse_edb_file,
    read_ranked_list_file,
    validate_hit_indices,
)
from coreenrich.lea_io import diag
from coreenrich.run_progress import open_phase, progress_tick
from coreenrich.lea_paths import get_output_dir
from coreenrich.option_specs import ensure_organism, geneinfo_fetches_annotations
from coreenrich.resource_limits import checked_product
from coreenrich.workflow import WorkflowError
from coreenrich.utils import (
    ANNOTATION_UNAVAILABLE,
    annotation_or_unavailable,
    clean_and_prepare_data_jaccard,
    clean_gene_summaries,
    generate_jaccard_cluster_data,
    get_gene_summaries_for_params,
    jaccard_clustering,
    kmeans_clustering_with_elbow,
    load_humannet_for_params,
    prepare_gsea_results_workdir,
    prepare_lea_kmeans_features,
    subcluster_genes,
)


def cluster_direction(data_rnk, genes) -> int:
    """Return the majority sign of nonzero ranks.

    A single large score cannot outvote the rest of the cluster. Ties, zeros,
    and missing ranks stay 0, which the prompts treat as no clear direction.
    """
    if not genes:
        return 0
    ranks = data_rnk.loc[data_rnk["Gene"].isin(list(genes)), "Rank"]
    positive = 0
    negative = 0
    for value in ranks.tolist():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number > 0:
            positive += 1
        elif number < 0:
            negative += 1
    if positive > negative:
        return 1
    if negative > positive:
        return -1
    return 0


def build_kmeans_lea_cluster_data(
    leading_edge_df_filled,
    cluster_labels,
    data_rnk,
    geneinfo: str,
    *,
    n_clusters: int | None = None,
    gene_summaries_fn=None,
) -> dict:
    """Map k-means gene clusters onto Jaccard's gene_sets / core_genes schema.

    Rows of ``leading_edge_df_filled`` are genes; columns are gene sets.
    K-means clusters genes. Each cluster's ``core_genes`` are those genes;
    ``gene_sets`` are columns with a non-zero value in the cluster.
    """
    labels = np.asarray(cluster_labels)
    if n_clusters is None:
        n_clusters = int(labels.max()) + 1 if labels.size else 0

    cluster_data = {}
    for cluster_id in range(n_clusters):
        cluster_indices = np.where(labels == cluster_id)[0]
        cluster = leading_edge_df_filled.iloc[cluster_indices]
        cluster_genes = [str(g) for g in cluster.index.tolist()]
        contributing_sets = [
            str(col)
            for col in cluster.columns
            if pd.to_numeric(cluster[col], errors="coerce").fillna(0).ne(0).any()
        ]

        direction = cluster_direction(data_rnk, cluster_genes)

        if geneinfo_fetches_annotations(geneinfo):
            if gene_summaries_fn is not None:
                core_genes = gene_summaries_fn(cluster_genes)
            else:
                core_genes = {g: ANNOTATION_UNAVAILABLE for g in cluster_genes}
        else:
            core_genes = cluster_genes

        cluster_data[cluster_id] = {
            "gene_sets": contributing_sets,
            "gene_count": len(cluster_genes),
            "core_genes": core_genes,
            "direction": direction,
        }
    return cluster_data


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
        raise WorkflowError(
            "Please provide the --zip argument to specify the ZIP file or GSEA output directory of GSEA results."
        )

    try:
        gsea_work_dir, remove_gsea_workdir = prepare_gsea_results_workdir(params.zip)
    except OSError as e:
        raise WorkflowError(str(e)) from e

    edb_file, rnk_file = find_edb_and_rnk(gsea_work_dir)

    if not edb_file:
        if remove_gsea_workdir:
            shutil.rmtree(gsea_work_dir, ignore_errors=True)
        raise WorkflowError(
            "'results.edb' file not found in the GSEA results directory tree."
        )

    if not rnk_file:
        if remove_gsea_workdir:
            shutil.rmtree(gsea_work_dir, ignore_errors=True)
        raise WorkflowError(
            "'.rnk' file not found in the 'edb' subdirectory of the GSEA results directory tree."
        )

    out_dir = getattr(params, "output_dir", None) or str(get_output_dir("lea"))
    os.makedirs(out_dir, exist_ok=True)

    gsea_phase = open_phase("GSEA processing", "parsing and filtering gene sets")
    try:
        gsea_results = parse_edb_file(edb_file)
        gsea_results_filtered = filter_gsea_results(
            gsea_results,
            params.pval,
            params.fdr,
            nes_mode=getattr(params, "nes_mode", "percentile"),
            nes=params.nes,
            nes_percentile=getattr(params, "nes_percentile", 15),
        )
    except Exception:
        gsea_phase.fail()
        raise
    else:
        gsea_phase.succeed()

    passing_sets = gsea_results_filtered.index.tolist()

    if not passing_sets:
        diag("No gene sets passed filtering thresholds; no clusters to analyze.")
        if remove_gsea_workdir:
            shutil.rmtree(gsea_work_dir, ignore_errors=True)
        raise WorkflowError(
            "No gene sets passed filtering thresholds; no clusters to analyze."
        )

    pos_n, neg_n = count_by_nes_sign(gsea_results_filtered)
    diag(
        f"{len(passing_sets)} gene sets passed filters "
        f"(+NES {pos_n}, -NES {neg_n})"
    )
    data_rnk = read_ranked_list_file(rnk_file)
    ensure_organism(params, data_rnk["Gene"].tolist())
    rnk_length = len(data_rnk)

    hit_indices_dict = {}
    leading_phase = open_phase(
        "Leading-edge extraction", f"{len(passing_sets)} gene sets"
    )
    try:
        for geneset_index, geneset in enumerate(passing_sets, start=1):
            progress_tick(
                str(geneset),
                completed=geneset_index,
                total=len(passing_sets),
            )
            raw_hits = str(gsea_results_filtered.loc[geneset, "HIT_INDICES"]).split()
            hit_indices_dict[geneset] = validate_hit_indices(
                [int(i) for i in raw_hits if i], rnk_length, str(geneset)
            )

        checked_product(
            len(data_rnk),
            len(passing_sets),
            label="LEA rank-by-set matrix",
        )
        leading_edge_df = pd.DataFrame(
            np.full((len(data_rnk), len(passing_sets)), np.nan),
            index=data_rnk["Gene"],
            columns=passing_sets,
        )

        for geneset, indices in hit_indices_dict.items():
            rank_at_es = gsea_results_filtered.loc[geneset, "RANK_AT_ES"]
            nes = gsea_results_filtered.loc[geneset, "NES"]
            relevant_indices = leading_edge_hit_indices(indices, rank_at_es, nes)

            for index in relevant_indices:
                leading_edge_df.loc[data_rnk.iloc[index]["Gene"], geneset] = (
                    data_rnk.iloc[index]["Rank"]
                )

        leading_edge_df.to_csv(f"{out_dir}/leading_edge_output.tsv", sep="\t")
    except Exception:
        leading_phase.fail()
        raise
    else:
        leading_phase.succeed()

    if params.cluster_method == "kmeans":
        feature_df = prepare_lea_kmeans_features(leading_edge_df)
        membership_df = clean_and_prepare_data_jaccard(leading_edge_df).loc[
            feature_df.index
        ]

        wcss, elbow_point, kmeans_clusters, cluster_labels = (
            kmeans_clustering_with_elbow(
                feature_df, params.cluster_max, params.seed
            )
        )

        elbow_figure = plt.figure()
        elbow_axes = elbow_figure.add_subplot(111)
        elbow_axes.plot(
            range(1, len(wcss) + 1),
            wcss,
            marker="o",
        )
        elbow_axes.set_xlabel("Number of Clusters")
        elbow_axes.set_ylabel("Within-Cluster Sum of Squares (WCSS)")
        elbow_axes.set_title("kMeans Elbow Plot")
        elbow_axes.axvline(
            x=elbow_point, color="red", linestyle="--", label="Elbow Point"
        )
        elbow_axes.legend()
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
        elbow_figure.savefig(elbow_filename)
        plt.close(elbow_figure)
        diag(f"k-means elbow: k={elbow_point} (plot saved to {elbow_filename})")

        relevant_clusters = list(range(elbow_point))
        cluster_data = build_kmeans_lea_cluster_data(
            membership_df,
            cluster_labels,
            data_rnk,
            params.geneinfo,
            n_clusters=elbow_point,
            gene_summaries_fn=(
                (lambda genes: get_gene_summaries_for_params(genes, params))
                if geneinfo_fetches_annotations(params.geneinfo)
                else None
            ),
        )
        # Restrict to elbow-selected cluster ids (0 .. elbow_point-1).
        cluster_data = {
            cid: cluster_data[cid] for cid in relevant_clusters if cid in cluster_data
        }

        for cluster_id, data in cluster_data.items():
            diag(f"Cluster {cluster_id}: {data['gene_count']} genes, direction={data['direction']}")

        flattened_cluster_data = flatten_clusters(cluster_data)
        if remove_gsea_workdir:
            shutil.rmtree(gsea_work_dir, ignore_errors=True)
        return flattened_cluster_data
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

            flattened_cluster_data[cluster_key]["direction"] = cluster_direction(
                data_rnk, core_genes_list
            )
            diag(
                f"{cluster_key} Direction: {flattened_cluster_data[cluster_key]['direction']}"
            )

        if remove_gsea_workdir:
            shutil.rmtree(gsea_work_dir, ignore_errors=True)
        return flattened_cluster_data

    elif params.cluster_method == "network":
        network_phase = open_phase("Clustering", "network subclustering")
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
            network_phase.succeed()
            return {}

        humannet_graph = load_humannet_for_params(params)

        if humannet_graph is None and params.geneinfo != "full":
            diag(
                "Warning: HumanNet could not be loaded; network subclustering needs --geneinfo full "
                "to fall back to semantic (TF-IDF) subclustering. Using a single combined cluster."
            )

        if geneinfo_fetches_annotations(params.geneinfo):
            raw = get_gene_summaries_for_params(combined_genes, params)
            if params.geneinfo == "full":
                cleaned, *_ = clean_gene_summaries(raw, threshold=0.8)
                core_genes_dict = {
                    g: annotation_or_unavailable(cleaned, g) for g in combined_genes
                }
            else:
                core_genes_dict = {
                    g: annotation_or_unavailable(raw, g) for g in combined_genes
                }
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
            max_subclusters=params.cluster_max,
            allow_semantic_fallback=(params.geneinfo == "full"),
            seed=params.seed,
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
                "core_genes": sc_genes if geneinfo_fetches_annotations(params.geneinfo) else sc_gene_list,
            }
            cid += 1

        flattened_cluster_data = flatten_clusters(cluster_data)

        for cluster_key, cluster_info in flattened_cluster_data.items():
            core_genes_list = []
            if isinstance(cluster_info.get("core_genes"), dict):
                core_genes_list = list(cluster_info["core_genes"].keys())
            elif isinstance(cluster_info.get("core_genes"), list):
                core_genes_list = cluster_info["core_genes"]

            flattened_cluster_data[cluster_key]["direction"] = cluster_direction(
                data_rnk, core_genes_list
            )
            diag(
                f"{cluster_key} Direction: {flattened_cluster_data[cluster_key]['direction']}"
            )

        if remove_gsea_workdir:
            shutil.rmtree(gsea_work_dir, ignore_errors=True)
        network_phase.succeed()
        return flattened_cluster_data

    raise RuntimeError(
        "Error: Invalid clustering method specified. Please choose one of 'kmeans', 'jaccard', or 'network'."
    )


if __name__ == "__main__":
    raise SystemExit(
        "lea_lm is not a standalone CLI; run runtime.py or the CoreEnrich GUI."
    )
