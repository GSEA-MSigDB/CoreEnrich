# Parse the Leading Edge Analysis of a GSEA Run and perform an LM based analysis of each cluster of leading edge genes

import csv
import json
import os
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
from coreenrich.resource_limits import (
    GCT_MAX_BYTES,
    GCT_MAX_COLS,
    GCT_MAX_ROWS,
    LERA_MIN_GCT_COVERAGE,
    ResourceLimitError,
    checked_product,
    enforce_file_size,
)
from coreenrich.lea_io import diag
from coreenrich.run_progress import open_phase, progress_tick
from coreenrich.lea_paths import get_output_dir
from coreenrich.option_specs import ensure_organism, geneinfo_fetches_annotations
from coreenrich.workflow import InputValidationError, WorkflowError
from coreenrich.utils import (
    ANNOTATION_UNAVAILABLE,
    clean_and_prepare_data_kmeans,
    clean_gene_summaries,
    get_gene_summaries_for_params,
    kmeans_clustering_with_elbow,
    prepare_gsea_results_workdir,
)


_SUPPORTED_GCT_VERSIONS = {"1.2", "1.3"}


def parse_gct(file_path):
    """Read a GCT file and return its version, dimensions, and data frame.

    Identifier and description columns are canonicalized to ``NAME`` and
    ``Description``. Sample values are coerced to numeric. GCT 1.2 is fully
    supported; GCT 1.3 is accepted only when it has no extra row/column ids.
    """
    enforce_file_size(file_path, GCT_MAX_BYTES, "GCT file")
    with open(file_path, "r", encoding="utf-8") as handle:
        version_line = handle.readline()
        dimensions_line = handle.readline()
        header_line = handle.readline()
    if not version_line or not dimensions_line or not header_line:
        raise ValueError("GCT file is too short to contain a header and data.")

    version = version_line.strip()
    dimensions = dimensions_line.strip()
    version_key = version.lstrip("#").strip()
    if version_key not in _SUPPORTED_GCT_VERSIONS:
        raise ValueError(
            f"Unsupported GCT version {version!r}; expected #1.2 or #1.3."
        )

    dim_parts = dimensions.split("\t")
    expected_dim_fields = 2 if version_key == "1.2" else 4
    if len(dim_parts) != expected_dim_fields:
        raise ValueError(
            f"GCT {version_key} dimensions line must contain exactly "
            f"{expected_dim_fields} tab-separated integers."
        )
    try:
        dimension_values = [int(value) for value in dim_parts]
    except ValueError as exc:
        raise ValueError("GCT dimension values must all be integers.") from exc
    num_rows, num_columns = dimension_values[:2]
    if num_rows < 1 or num_columns < 1:
        raise ValueError("GCT row and column counts must both be positive.")
    if num_rows > GCT_MAX_ROWS or num_columns > GCT_MAX_COLS:
        raise ResourceLimitError(
            f"GCT dimensions {num_rows}x{num_columns} exceed "
            f"{GCT_MAX_ROWS} rows or {GCT_MAX_COLS} columns."
        )
    if version_key == "1.3" and any(value < 0 for value in dimension_values[2:]):
        raise ValueError("GCT row and column metadata counts must not be negative.")
    if version_key == "1.3" and any(dimension_values[2:]):
        raise ValueError(
            "GCT 1.3 files with extra row/column identifiers are not supported."
        )

    checked_product(num_rows, num_columns, label="GCT expression matrix")
    header = header_line.rstrip("\n\r").split("\t")
    if len(header) != num_columns + 2:
        raise ValueError(
            "The GCT header column count does not match the specified dimensions."
        )
    if (
        len(header) < 2
        or header[0].strip().lower() != "name"
        or header[1].strip().lower() != "description"
    ):
        raise ValueError(
            "GCT header must begin with Name and Description columns."
        )
    sample_cols = [str(name).strip() for name in header[2:]]
    if any(not name for name in sample_cols):
        raise ValueError("GCT sample column names must not be blank.")
    if len(set(sample_cols)) != len(sample_cols):
        raise ValueError("GCT sample column names must be unique.")

    df = pd.read_csv(
        file_path,
        sep="\t",
        skiprows=2,
        dtype=str,
        keep_default_na=False,
        nrows=num_rows + 1,
    )
    if len(header) == len(df.columns):
        df.columns = header
    if df.shape[1] < 2:
        raise ValueError("GCT file must include identifier and description columns.")
    columns = list(df.columns)
    columns[0] = "NAME"
    columns[1] = "Description"
    df.columns = columns

    if len(df) != num_rows or len(df.columns) != num_columns + 2:
        raise ValueError(
            "The data dimensions do not match the specified dimensions in the GCT file."
        )

    df.columns = ["NAME", "Description", *sample_cols]

    raw_names = df["NAME"]
    if raw_names.isna().any():
        raise ValueError("GCT contains a missing gene identifier.")
    df["NAME"] = raw_names.astype(str).str.strip()
    if (df["NAME"] == "").any():
        raise ValueError("GCT contains a blank gene identifier.")
    duplicates = df.loc[df["NAME"].duplicated(keep=False), "NAME"].unique().tolist()
    if duplicates:
        preview = ", ".join(map(str, duplicates[:5]))
        raise ValueError(f"GCT contains duplicate gene identifiers: {preview}.")

    numeric_samples = df[sample_cols].apply(pd.to_numeric, errors="coerce")
    if numeric_samples.isna().any().any():
        raise ValueError("GCT expression values must all be numeric and non-missing.")
    if not np.isfinite(numeric_samples.to_numpy(dtype=float)).all():
        raise ValueError("GCT expression values must all be finite.")
    df[sample_cols] = numeric_samples

    return version, dimensions, df


def gct_identifier_coverage(genes, gct_data: pd.DataFrame) -> tuple[float, list[str]]:
    """Return RNK/residual coverage against GCT NAME identifiers."""
    if "NAME" not in gct_data.columns:
        raise KeyError("GCT data is missing a NAME identifier column.")
    names = {str(value).strip() for value in gct_data["NAME"].tolist()}
    gene_list = [str(gene).strip() for gene in genes]
    missing = [gene for gene in gene_list if gene not in names]
    if not gene_list:
        return 1.0, []
    return (len(gene_list) - len(missing)) / len(gene_list), missing


def residual_expression_for_genes(genes, gct_data: pd.DataFrame) -> pd.DataFrame:
    """Return GCT sample columns indexed by residual gene identifiers."""
    if "NAME" not in gct_data.columns:
        raise KeyError("GCT data is missing a NAME identifier column.")
    gene_list = [str(gene).strip() for gene in genes]
    sample_cols = list(gct_data.columns[2:])
    out = pd.DataFrame(index=gene_list, columns=sample_cols, dtype=float)
    if not gene_list or not sample_cols:
        return out
    names = gct_data["NAME"].map(lambda value: str(value).strip())
    if names.duplicated().any():
        raise ValueError("GCT data contains duplicate NAME identifiers.")
    indexed = gct_data.copy()
    indexed.index = names
    present = [gene for gene in gene_list if gene in indexed.index]
    if present:
        out.loc[present, sample_cols] = indexed.loc[present, sample_cols].to_numpy()
    return out


def cluster_expression_average(frame: pd.DataFrame) -> float:
    """Mean of every expression value in a cluster, ignoring missing cells."""
    values = frame.to_numpy(dtype=float)
    if values.size == 0 or np.isnan(values).all():
        return 0.0
    return float(np.nanmean(values))


def colors_for_cluster_labels(labels, palette):
    """Map cluster ids onto a palette even when the ids are not contiguous."""
    ordered = sorted({int(label) for label in labels})
    index_of = {label: position for position, label in enumerate(ordered)}
    return [palette[index_of[int(label)]] for label in labels]


def main(params):
    """Main LERA workflow: extract GSEA leading-edge genes and perform clustering.

    Args:
        params: Namespace or object with CLI parameters (e.g., `zip`, `nes`, `pval`,
            `fdr`, `cluster_max`, `seed`, `gct`).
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

    out_dir = getattr(params, "output_dir", None) or str(get_output_dir("lera"))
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

        relevant_indices_set = set()

        for geneset, indices in hit_indices_dict.items():
            rank_at_es = gsea_results_filtered.loc[geneset, "RANK_AT_ES"]
            nes = gsea_results_filtered.loc[geneset, "NES"]
            relevant_indices_set.update(
                leading_edge_hit_indices(indices, rank_at_es, nes)
            )
    except Exception:
        leading_phase.fail()
        raise
    else:
        leading_phase.succeed()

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

    residual_genes = list(lera_genes_positive) + list(lera_genes_negative)
    coverage, missing = gct_identifier_coverage(residual_genes, gct_data)
    params.lera_gct_coverage = {
        "coverage": coverage,
        "missing_count": len(missing),
        "missing_genes": missing[:50],
    }
    if residual_genes and coverage < LERA_MIN_GCT_COVERAGE:
        raise InputValidationError(
            "Fewer than "
            f"{LERA_MIN_GCT_COVERAGE:.0%} of LERA residual genes are present "
            f"in the GCT ({len(missing)} missing). Refusing a silently "
            "truncated residual matrix."
        )
    residual_positive_df = residual_expression_for_genes(
        lera_genes_positive, gct_data
    )
    residual_negative_df = residual_expression_for_genes(
        lera_genes_negative, gct_data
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
        cluster_palette = plt.cm.tab20(np.linspace(0, 1, max(num_clusters, 1)))
        cluster_colors = colors_for_cluster_labels(
            cluster_labels_sorted, cluster_palette
        )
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
        cluster_palette_neg = plt.cm.tab20(np.linspace(0, 1, max(num_clusters_neg, 1)))
        cluster_colors_neg = colors_for_cluster_labels(
            cluster_labels_sorted_neg, cluster_palette_neg
        )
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

    geneinfo_mode = (getattr(params, "geneinfo", "full") or "").strip().lower()
    if geneinfo_fetches_annotations(geneinfo_mode):
        raw_summaries = get_gene_summaries_for_params(list(all_genes), params)
        (
            cleaned_summaries,
            original_char_count,
            filtered_char_count,
            char_filtration_percentage,
            original_sentence_count,
            filtered_sentence_count,
            sentence_filtration_percentage,
        ) = clean_gene_summaries(raw_summaries, threshold=0.8)
        annotation_source = (
            raw_summaries if geneinfo_mode == "short" else cleaned_summaries
        )
        annotation_missing = ANNOTATION_UNAVAILABLE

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
    else:
        raw_summaries = {}
        cleaned_summaries = {}
        annotation_source = {}
        annotation_missing = ""
        params.annotation_provenance = {
            "service": "MyGene.info",
            "status": "skipped",
            "reason": "geneinfo=none",
            "requested_genes": len(all_genes),
            "annotated_genes": 0,
            "unavailable_genes": 0,
        }
        diag("Skipping MyGene.info annotation because geneinfo=none.")

    for cluster_id in relevant_clusters_pos:
        cluster_indices_pos = np.where(cluster_labels_pos == cluster_id)[0]
        cluster_pos = lera_genes_positive_filled.iloc[cluster_indices_pos]
        cluster_gene_sets_pos = cluster_pos.index.values
        cluster_genes_pos = cluster_pos.index.values

        cluster_data_pos[cluster_id] = {
            "cluster_average": cluster_expression_average(cluster_pos),
            "core_genes": {},
            "gene_count": len(set(cluster_genes_pos)),
        }

        if geneinfo_fetches_annotations(params.geneinfo):
            for gene in set(cluster_genes_pos):
                cluster_data_pos[cluster_id]["core_genes"][gene] = (
                    annotation_source.get(gene, annotation_missing)
                )
        else:
            cluster_data_pos[cluster_id]["core_genes"] = list(cluster_gene_sets_pos)

    with open(f"{out_dir}/cluster_positive_genes.json", "w") as file:
        json.dump(cluster_data_pos, file)

    for cluster_id in relevant_clusters_neg:
        cluster_indices_neg = np.where(cluster_labels_neg == cluster_id)[0]
        cluster_neg = lera_genes_negative_filled.iloc[cluster_indices_neg]
        cluster_gene_sets_neg = cluster_neg.index.values
        cluster_genes_neg = cluster_neg.index.values

        cluster_data_neg[cluster_id] = {
            "cluster_average": cluster_expression_average(cluster_neg),
            "core_genes": {},
            "gene_count": len(set(cluster_genes_neg)),
        }

        if geneinfo_fetches_annotations(params.geneinfo):
            for gene in set(cluster_genes_neg):
                cluster_data_neg[cluster_id]["core_genes"][gene] = (
                    annotation_source.get(gene, annotation_missing)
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
            if geneinfo_fetches_annotations(params.geneinfo):
                for gene in data["core_genes"].keys():
                    writer.writerow([cluster_id, gene])
            else:
                for gene in data["core_genes"]:
                    writer.writerow([cluster_id, gene])


    with open(f"{out_dir}/negative_clusters_genes.csv", "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Cluster_ID", "Gene"])

        for cluster_id, data in cluster_data_neg.items():
            if geneinfo_fetches_annotations(params.geneinfo):
                for gene in data["core_genes"].keys():
                    writer.writerow([cluster_id, gene])
            else:
                for gene in data["core_genes"]:
                    writer.writerow([cluster_id, gene])

    if remove_gsea_workdir:
        shutil.rmtree(gsea_work_dir, ignore_errors=True)

    return cluster_data_pos, cluster_data_neg


if __name__ == "__main__":
    raise SystemExit(
        "lera_lm is not a standalone CLI; run runtime.py or the CoreEnrich GUI."
    )
