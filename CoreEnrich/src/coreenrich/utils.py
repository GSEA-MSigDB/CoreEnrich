import gzip
import os
from coreenrich.lea_paths import get_output_dir
_OUT_DIR = str(get_output_dir('lea'))
import re
import shutil
import ssl
import urllib.request
import zipfile

import igraph as ig
import leidenalg
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import requests
from coreenrich.lea_io import diag, transcript
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

# Global cache for HumanNet network to avoid reloading during same run
_HUMANNET_GRAPH = None

# If `prepare_gsea_results_workdir` expanded a zip into a staging directory, that absolute
# path; otherwise None. Used by runtime to remove only the extracted copy on exit, not a
# user-supplied GSEA output folder.
GSEA_STAGING_REMOVAL_PATH: str | None = None

def _download_file_with_ssl_fallback(url: str, dest_path: str) -> None:
    """Download a URL to disk using an explicit SSL context."""
    try:
        import certifi

        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()

    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, context=ctx, timeout=120) as response:
        with open(dest_path, "wb") as out:
            shutil.copyfileobj(response, out)


def prepare_gsea_results_workdir(zip_or_dir: str) -> tuple[str, bool]:
    """
    Return an absolute path to a directory tree that contains GSEA `results.edb` (and related files),
    and whether that path should be removed after the analysis.

    If ``zip_or_dir`` is an existing directory, it is used in place and must not be deleted.
    If it is a file, it is treated as a ZIP and extracted to ``gsea_results`` in the process CWD
    (that directory should be removed after a successful run).
    """
    global GSEA_STAGING_REMOVAL_PATH
    p = os.path.abspath(os.path.normpath(os.path.expanduser(zip_or_dir)))
    if not os.path.exists(p):
        raise FileNotFoundError(f"GSEA path not found: {zip_or_dir}")
    if os.path.isdir(p):
        GSEA_STAGING_REMOVAL_PATH = None
        return p, False
    if os.path.isfile(p):
        extract_dir = "gsea_results"
        try:
            with zipfile.ZipFile(p, "r") as zip_ref:
                zip_ref.extractall(extract_dir)
        except zipfile.BadZipFile as e:
            GSEA_STAGING_REMOVAL_PATH = None
            raise OSError(f"Not a valid ZIP file: {zip_or_dir}") from e
        GSEA_STAGING_REMOVAL_PATH = os.path.abspath(extract_dir)
        return GSEA_STAGING_REMOVAL_PATH, True
    GSEA_STAGING_REMOVAL_PATH = None
    raise FileNotFoundError(f"GSEA path is not a file or directory: {zip_or_dir}")


def clean_and_prepare_data_kmeans(df):
    """
    Cleans and prepares data for clustering by handling missing values and converting data types.

    Args:
        df (DataFrame): Input DataFrame to clean.

    Returns:
        DataFrame: Cleaned and prepared DataFrame.
    """
    df = df.apply(pd.to_numeric, errors="coerce").astype(float)
    df = df.dropna(how="all")  # Drop rows where all elements are NaN
    df_filled = df.fillna(0)  # Fill NaNs with a 0
    return df_filled


def clean_and_prepare_data_jaccard(df):
    """
    Cleans and prepares data for clustering by handling missing values and converting data types.

    Args:
        df (DataFrame): Input DataFrame to clean.

    Returns:
        DataFrame: Cleaned and prepared DataFrame.
    """
    # For Jaccard, convert values to binary presence/absence (1 = present, 0 = absent).
    df = df.apply(pd.to_numeric, errors="coerce").astype(float)
    df = df.dropna(how="all")  # Drop rows where all elements are NaN
    df_filled = df.apply(
        lambda col: col.map(lambda x: 1 if pd.notna(x) and x != 0 else 0)
    )  # Treat non-zero values as 1
    return df_filled


def find_optimal_jaccard_clusters(scores, clusters_range, threshold_multiplier=1.1):
    """
    Identify the optimal number of clusters based on silhouette scores.

    Args:
        scores (list): Silhouette scores for each cluster count.
        clusters_range (list): List of cluster numbers corresponding to scores.
        threshold_multiplier (float): Minimum factor for a later score to override earlier peak.

    Returns:
        int: Optimal number of clusters.
    """
    # Step 1: Find the tentative optimal cluster before the first drop
    tentative_index = 0
    max_score = scores[0]

    for i in range(1, len(scores)):
        if scores[i] < scores[i - 1]:
            break
        if scores[i] > max_score:
            max_score = scores[i]
            tentative_index = i

    # Step 2: Find the maximum score and its index
    global_max_index = scores.index(max(scores))
    global_max_score = scores[global_max_index]

    # Step 3: Check if the maximum score satisfies the threshold condition
    if global_max_score >= max_score * threshold_multiplier:
        return clusters_range[global_max_index]

    # Step 4: Return the tentative optimal cluster
    return clusters_range[tentative_index]


def jaccard_clustering(
    leading_edge_df, max_clusters, group_tag="global", output_dir: str | None = None
):
    """
    Perform Jaccard-based hierarchical clustering on a given DataFrame.

    Args:
        leading_edge_df (pd.DataFrame): DataFrame where columns represent gene sets.
        max_clusters (int): Maximum number of clusters to consider.
        group_tag (str): Tag to include in the output filename (default: "global").

    Returns:
        tuple: Cluster labels for each sample and the optimal number of clusters.
    """
    # Step 1: Prepare the data
    leading_edge_array = leading_edge_df.to_numpy().T
    n_samples = leading_edge_array.shape[0]
    max_clusters = min(max_clusters, n_samples - 1)

    # Step 2: Edge case for single sample
    if n_samples <= 1:
        return [0] * n_samples, 1

    # Step 3: Compute Jaccard distance matrix
    try:
        jaccard_distances = pairwise_distances(leading_edge_array, metric="jaccard")
    except Exception as e:
        raise ValueError(f"Error computing Jaccard distances: {e}")

    # Step 4: Calculate silhouette scores for different cluster counts
    silhouette_scores = []
    range_n_clusters = range(2, max_clusters + 1)

    for n_clusters in range_n_clusters:
        clustering = AgglomerativeClustering(
            metric="precomputed", linkage="average", n_clusters=n_clusters
        )
        labels = clustering.fit_predict(jaccard_distances)

        # Silhouette score requires at least 2 clusters
        if len(set(labels)) > 1:
            score = silhouette_score(jaccard_distances, labels, metric="precomputed")
            silhouette_scores.append(score)
        else:
            silhouette_scores.append(-1)

    if not silhouette_scores or max(silhouette_scores) == -1:
        return [0] * n_samples, 1

    # Step 5: Refine optimal cluster selection
    optimal_clusters = find_optimal_jaccard_clusters(
        silhouette_scores, list(range_n_clusters)
    )

    # Step 6: Perform clustering with optimal clusters
    clustering = AgglomerativeClustering(
        metric="precomputed", linkage="average", n_clusters=optimal_clusters
    )
    cluster_labels = clustering.fit_predict(jaccard_distances)

    # Adjust cluster labels to start at 1
    cluster_labels = cluster_labels + 1

    # Step 7: Save the silhouette plot with updated filename including group_tag
    plt.figure(figsize=(8, 6))
    plt.plot(range_n_clusters, silhouette_scores, marker="o", linestyle="-")
    plt.axvline(
        x=optimal_clusters,
        color="r",
        linestyle="--",
        label=f"Optimal Clusters: {optimal_clusters}",
    )
    plt.title("Silhouette Scores vs Number of Clusters")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Silhouette Score")
    plt.xticks(range_n_clusters)
    plt.legend()
    plt.grid(True)

    plot_dir = output_dir or _OUT_DIR
    os.makedirs(plot_dir, exist_ok=True)
    plot_filename = f"{plot_dir}/silhouette_scores_{group_tag}_{n_samples}_sets.png"
    plt.savefig(plot_filename)
    plt.close()

    return cluster_labels, optimal_clusters


def download_humannet(cache_dir: str = "./cache") -> str:
    """
    Download HumanNet-FN.symbol.tsv.gz if not cached, decompress and return path to TSV file.

    Args:
        cache_dir (str): Directory to store cached network file.

    Returns:
        str: Path to the decompressed TSV file.
    """
    os.makedirs(cache_dir, exist_ok=True)

    tsv_path = os.path.join(cache_dir, "HumanNet-FN.symbol.tsv")

    if os.path.exists(tsv_path):
        diag(f"Using cached HumanNet network: {tsv_path}")
        return tsv_path

    url = "https://www.inetbio.org/humannet/networks/HumanNet-FN.symbol.tsv.gz"
    gz_path = os.path.join(cache_dir, "HumanNet-FN.symbol.tsv.gz")

    diag(f"Downloading HumanNet network from {url}...")
    _download_file_with_ssl_fallback(url, gz_path)

    diag(f"Decompressing {gz_path}...")
    with gzip.open(gz_path, "rb") as f_in:
        with open(tsv_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)

    os.remove(gz_path)

    diag(f"Cached HumanNet network at {tsv_path}")
    return tsv_path


def load_humannet_graph(cache_dir: str = "./cache") -> ig.Graph:
    """
    Load HumanNet network into an igraph graph with caching.
    Only loads the network once per run.

    Args:
        cache_dir (str): Directory to store cached network file.

    Returns:
        ig.Graph: igraph Graph with genes as nodes and interaction scores as edge weights.
    """
    global _HUMANNET_GRAPH

    if _HUMANNET_GRAPH is not None:
        return _HUMANNET_GRAPH

    tsv_path = download_humannet(cache_dir)

    diag("Loading HumanNet network into graph...")

    edges = []
    weights = []
    genes = set()

    with open(tsv_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                gene1, gene2, score = parts[0], parts[1], parts[2]
                try:
                    weight = float(score)
                    genes.add(gene1)
                    genes.add(gene2)
                    edges.append((gene1, gene2))
                    weights.append(weight)
                except ValueError:
                    continue

    G = ig.Graph()
    gene_list = sorted(genes)
    G.add_vertices(gene_list)
    G.add_edges(edges)
    G.es["weight"] = weights

    diag(f"Loaded HumanNet network: {G.vcount()} nodes, {G.ecount()} edges")
    _HUMANNET_GRAPH = G
    return G


def visualize_subclusters(
    cluster_id: str,
    subgraph: ig.Graph,
    communities: list,
    genes_not_in_network: set,
    output_dir: str = _OUT_DIR,
    filename_prefix: str | None = None,
) -> None:
    """
    Visualize subclusters with per-subcluster coloring and gene labels.
    """
    os.makedirs(output_dir, exist_ok=True)

    num_communities = len(communities)
    colors = plt.cm.tab20(np.linspace(0, 1, max(num_communities, 2)))

    gene_names = subgraph.vs["name"]

    node_colors = []
    node_to_community = {}

    for comm_idx, comm in enumerate(communities):
        for gene in comm:
            node_to_community[gene] = comm_idx

    for gene in gene_names:
        if gene in node_to_community:
            node_colors.append(colors[node_to_community[gene]])
        else:
            node_colors.append("lightgray")

    try:
        layout = subgraph.layout_fruchterman_reingold(
            weights="weight", seed=42, niter=500
        )
    except Exception:
        layout = subgraph.layout_auto()

    pos = {
        subgraph.vs[i]["name"]: (layout[i][0], layout[i][1]) for i in range(len(layout))
    }

    nx_graph = nx.Graph()
    nx_graph.add_nodes_from(gene_names)
    for edge in subgraph.es:
        source = subgraph.vs[edge.source]["name"]
        target = subgraph.vs[edge.target]["name"]
        nx_graph.add_edge(source, target, weight=edge["weight"])

    _, ax = plt.subplots(figsize=(16, 12))

    nx.draw_networkx_edges(nx_graph, pos, alpha=0.2, width=0.5, ax=ax)
    nx.draw_networkx_nodes(
        nx_graph, pos, node_color=node_colors, node_size=300, alpha=0.8, ax=ax
    )
    nx.draw_networkx_labels(nx_graph, pos, font_size=8, font_weight="bold", ax=ax)

    legend_elements = []
    for comm_idx, comm in enumerate(communities):
        if len(comm) > 1:
            label = f"SC{comm_idx + 1} ({len(comm)} genes)"
        else:
            label = "Single gene"
        legend_elements.append(
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=colors[comm_idx],
                markersize=10,
                label=label,
            )
        )

    if genes_not_in_network:
        legend_elements.append(
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor="red",
                markersize=10,
                label=f"Not in network ({len(genes_not_in_network)} genes)",
            )
        )

    ax.legend(handles=legend_elements, loc="upper left", bbox_to_anchor=(1, 1))

    ax.set_title(
        f"Gene Subclusters for {cluster_id}\n{subgraph.vcount()} genes, {subgraph.ecount()} interactions",
        fontsize=14,
        fontweight="bold",
    )
    ax.axis("off")

    plt.tight_layout()

    safe_cluster = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(cluster_id)).strip("_")
    if not safe_cluster:
        safe_cluster = "cluster"

    if filename_prefix:
        safe_prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(filename_prefix)).strip("_")
        if not safe_prefix:
            safe_prefix = "output"
        filename = os.path.join(
            output_dir,
            f"{safe_prefix}.{safe_cluster}_subcluster_graph_{subgraph.vcount()}g_{subgraph.ecount()}e.png",
        )
    else:
        filename = os.path.join(
            output_dir,
            f"{safe_cluster}_subcluster_graph_{subgraph.vcount()}g_{subgraph.ecount()}e.png",
        )
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()

    transcript(f"Saved subcluster graph: {filename}")


def _text_usable_for_semantic(gene: str, text) -> bool:
    t = (text or "").strip()
    if not t or t == "No Summary":
        return False
    if t.startswith("Error:") or t.startswith("Request failed:"):
        return False
    return True


def _enough_gene_text_for_semantic_subclustering(core_genes: dict) -> bool:
    """At least two genes with meaningful summaries, required to form multiple semantic groups."""
    n = sum(1 for g, tx in core_genes.items() if _text_usable_for_semantic(g, tx))
    return n >= 2


def _text_doc_for_tfidf(gene: str, text) -> str:
    """Build document for TF-IDF."""
    if _text_usable_for_semantic(gene, text):
        return (text or "").strip()
    return f"{gene} locus unannotated"


def subcluster_genes_semantic(
    cluster_id: str,
    core_genes: dict,
    max_subclusters: int = 3,
    seed: int = 42,
) -> dict:
    """
    Subcluster genes using TF-IDF cosine / agglomerative clustering (semantic similarity).
    Used when HumanNet is missing, too sparse, or a gene subset does not form a useful graph.
    """
    if not core_genes:
        return {}

    ordered = sorted(core_genes.keys())
    n = len(ordered)
    n_ok = sum(1 for g in ordered if _text_usable_for_semantic(g, core_genes.get(g)))
    if n < 2:
        g = ordered[0]
        return {
            f"{cluster_id}_SC1": {
                "parent_cluster": cluster_id,
                "genes": {g: core_genes[g]},
                "gene_count": 1,
            }
        }
    if n_ok < 2:
        diag(f"Cluster {cluster_id}: insufficient summaries ({n_ok} usable) for semantic subclustering; using single cluster.")
        return {
            f"{cluster_id}_SC1": {
                "parent_cluster": cluster_id,
                "genes": dict(core_genes),
                "gene_count": n,
            }
        }

    diag(f"Cluster {cluster_id}: subclustering via TF-IDF semantic similarity ({n_ok}/{n} genes usable).")
    docs = [_text_doc_for_tfidf(g, core_genes[g]) for g in ordered]
    try:
        vectorizer = TfidfVectorizer(
            max_features=8000,
            min_df=1,
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b\w\w+\b",
        )
        X = vectorizer.fit_transform(docs)
    except Exception as e:
        diag(f"TF-IDF failed for {cluster_id}: {e}; using single cluster.")
        return {
            f"{cluster_id}_SC1": {
                "parent_cluster": cluster_id,
                "genes": dict(core_genes),
                "gene_count": n,
            }
        }

    if X.shape[0] < 2 or getattr(X, "nnz", 1) == 0:
        return {
            f"{cluster_id}_SC1": {
                "parent_cluster": cluster_id,
                "genes": dict(core_genes),
                "gene_count": n,
            }
        }

    dist = pairwise_distances(X, metric="cosine", n_jobs=1)
    np.fill_diagonal(dist, 0.0)

    max_k = min(max(1, max_subclusters), n - 1)
    best_k = 1
    best_score = -1.0
    best_labels = None

    if n >= 3 and max_k >= 2:
        for k in range(2, max_k + 1):
            clus = AgglomerativeClustering(
                n_clusters=k, metric="precomputed", linkage="average"
            )
            labels = clus.fit_predict(dist)
            if len(np.unique(labels)) < 2:
                continue
            try:
                score = silhouette_score(dist, labels, metric="precomputed")
            except Exception:
                continue
            if score > best_score:
                best_score = score
                best_k = k
                best_labels = np.asarray(labels, dtype=int)

    if best_k < 2 or best_labels is None:
        return {
            f"{cluster_id}_SC1": {
                "parent_cluster": cluster_id,
                "genes": dict(core_genes),
                "gene_count": n,
            }
        }

    subclusters = {}
    sc_idx = 0
    for lab in range(best_k):
        group = [ordered[i] for i in range(n) if best_labels[i] == lab]
        if not group:
            continue
        sc_idx += 1
        sub_id = f"{cluster_id}_SC{sc_idx}"
        gdict = {g: core_genes[g] for g in group}
        subclusters[sub_id] = {
            "parent_cluster": cluster_id,
            "genes": gdict,
            "gene_count": len(gdict),
        }

    if len(subclusters) == 1:
        return {
            f"{cluster_id}_SC1": {
                "parent_cluster": cluster_id,
                "genes": dict(core_genes),
                "gene_count": n,
            }
        }
    return subclusters


def subcluster_genes(
    cluster_id: str,
    core_genes: dict,
    humannet_graph: ig.Graph = None,
    max_subclusters: int = 3,
    allow_semantic_fallback: bool = True,
    seed: int = 42,
    subcluster_graph_dir: str = _OUT_DIR,
    subcluster_graph_prefix: str | None = None,
) -> dict:
    """
    Subcluster genes using community detection on the HumanNet interaction network, with
    an optional TF-IDF semantic fallback when the graph is missing, too small, or too sparse
    and gene summaries are available (e.g. --geneinfo full).

    Args:
        cluster_id (str): The identifier for the parent cluster.
        core_genes (dict): Dictionary of genes and their descriptions.
        humannet_graph (ig.Graph, optional): Pre-loaded HumanNet igraph. If None, semantic or single cluster.
        max_subclusters (int): Maximum subclusters to consider.
        allow_semantic_fallback: If True and at least two genes have real summaries, use
            semantic clustering when HumanNet cannot be used or maps fewer than half of genes
            (or the induced subgraph has no edges).
        seed: Random seed (reserved for future use).
        subcluster_graph_dir: Directory for HumanNet subcluster PNGs (e.g. annotate → ./annotate_results).

    Returns:
        dict: Dictionary mapping subcluster_id to subcluster data containing gene subsets.
    """
    if len(core_genes) == 0:
        return {}

    gene_symbols = set(core_genes.keys())
    n_genes = len(gene_symbols)
    want_semantic = (
        allow_semantic_fallback
        and _enough_gene_text_for_semantic_subclustering(core_genes)
    )

    def _single():
        return {
            f"{cluster_id}_SC1": {
                "parent_cluster": cluster_id,
                "genes": core_genes,
                "gene_count": len(core_genes),
            }
        }

    if humannet_graph is None:
        if want_semantic:
            diag(f"No HumanNet for {cluster_id}; falling back to semantic subclustering.")
            return subcluster_genes_semantic(
                cluster_id, core_genes, max_subclusters=max_subclusters, seed=seed
            )
        diag(f"No HumanNet for {cluster_id}; using single cluster.")
        return _single()

    all_genes_in_network = set(humannet_graph.vs["name"])
    genes_in_network = gene_symbols.intersection(all_genes_in_network)
    genes_not_in_network = gene_symbols - genes_in_network
    in_net_count = len(genes_in_network)
    ratio_in_net = in_net_count / n_genes if n_genes else 0.0

    transcript(
        f"Cluster {cluster_id}: {in_net_count}/{len(gene_symbols)} genes found in HumanNet"
    )

    if want_semantic and (in_net_count < 3 or ratio_in_net < 0.5):
        diag(f"Cluster {cluster_id}: low HumanNet coverage; using semantic subclustering.")
        return subcluster_genes_semantic(
            cluster_id, core_genes, max_subclusters=max_subclusters, seed=seed
        )

    if in_net_count < 3:
        diag(f"Cluster {cluster_id}: too few genes in network; using single cluster.")
        return _single()

    gene_indices = [
        humannet_graph.vs.find(name=gene).index for gene in genes_in_network
    ]
    subgraph = humannet_graph.induced_subgraph(gene_indices)

    transcript(
        f"Extracted subgraph: {subgraph.vcount()} nodes, {subgraph.ecount()} edges"
    )

    if want_semantic and subgraph.ecount() == 0:
        diag(f"Cluster {cluster_id}: induced subgraph has no edges; using semantic subclustering.")
        return subcluster_genes_semantic(
            cluster_id, core_genes, max_subclusters=max_subclusters, seed=seed
        )

    try:
        partition = leidenalg.find_partition(
            subgraph,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=0.5,
            seed=42,
        )

        communities = [
            set(subgraph.vs[i]["name"] for i in community) for community in partition
        ]
        transcript(f"Found {len(communities)} communities for {cluster_id}")
    except Exception as e:
        diag(f"Warning: Leiden clustering failed: {e}")
        diag("Falling back to connected components.")
        components = subgraph.components()
        communities = [
            set(subgraph.vs[idx]["name"] for idx in component)
            for component in components
        ]

    subclusters = {}
    community_idx = 1
    single_gene_communities = []

    for comm in communities:
        if len(comm) > 1:
            subcluster_id = f"{cluster_id}_SC{community_idx}"
            subcluster_genes_dict = {gene: core_genes[gene] for gene in comm}

            subclusters[subcluster_id] = {
                "parent_cluster": cluster_id,
                "genes": subcluster_genes_dict,
                "gene_count": len(subcluster_genes_dict),
            }
            community_idx += 1
        elif len(comm) == 1:
            single_gene_communities.extend(comm)

    assigned_genes = set()
    for comm in communities:
        if len(comm) > 1:
            assigned_genes.update(comm)

    isolated_in_network = genes_in_network - assigned_genes
    remainder_genes = genes_not_in_network | isolated_in_network

    if len(remainder_genes) > 0:
        remainder_id = f"{cluster_id}_Remainder"
        remainder_genes_dict = {gene: core_genes[gene] for gene in remainder_genes}

        subclusters[remainder_id] = {
            "parent_cluster": cluster_id,
            "genes": remainder_genes_dict,
            "gene_count": len(remainder_genes_dict),
        }
        transcript(
            f"Created remainder bin for {cluster_id}: {len(remainder_genes)} genes (includes {len(single_gene_communities)} single-gene communities)"
        )

    if not subclusters:
        diag(f"Warning: {cluster_id} had no subcluster buckets after community detection; using single cluster.")
        return _single()

    if len(subclusters) == 1:
        return {
            f"{cluster_id}_SC1": {
                "parent_cluster": cluster_id,
                "genes": core_genes,
                "gene_count": len(core_genes),
            }
        }

    visualize_subclusters(
        cluster_id,
        subgraph,
        communities,
        genes_not_in_network,
        output_dir=subcluster_graph_dir,
        filename_prefix=subcluster_graph_prefix,
    )

    return subclusters


def generate_jaccard_cluster_data(
    leading_edge_df,
    params,
    max_depth=3,
    depth=0,
    col_names=None,
    cluster_labels=None,
    group_tag="global",
):
    """
    Generates Jaccard cluster data. By default this uses the intersection (shared genes)
    across gene sets to define `core_genes`, but can be switched to use the union
    (all genes present in any gene set) by setting `params.lea_core` to 'union'.
    If cluster_labels is not provided, it calls jaccard_clustering automatically.

    Args:
        leading_edge_df (pd.DataFrame): Binary DataFrame (rows: genes, columns: gene sets).
        params: Object with settings (e.g. params.geneinfo, params.cluster_max).
        max_depth (int): Maximum recursion depth.
        depth (int): Current recursion depth.
        col_names (list, optional): List of gene set names corresponding to the columns.
        cluster_labels (array-like, optional): If not provided, jaccard_clustering is run internally.
        group_tag (str): Tag to include in the output filename (default: "global").

    Returns:
        dict: Cluster data dictionary.
    """
    # Initialize col_names from DataFrame columns if not provided.
    if col_names is None:
        col_names = list(leading_edge_df.columns)
    df = leading_edge_df.copy()

    if cluster_labels is None:
        run_output_dir = getattr(params, "output_dir", None) or _OUT_DIR
        cluster_labels, _ = jaccard_clustering(
            df, params.cluster_max, group_tag, output_dir=run_output_dir
        )

    # Convert unique_clusters to built-in ints for JSON compatibility.
    unique_clusters = [int(cid) for cid in np.unique(cluster_labels)]

    cluster_data = {}

    for cid in unique_clusters:
        # Ensure cluster_labels is at least 1D to avoid scalar issues.
        indices = np.where(np.atleast_1d(cluster_labels) == cid)[0]
        # If there's only one column, force indices to [0] to prevent an empty gene_sets list.
        if len(col_names) == 1:
            indices = [0]
        gene_sets = [col_names[i] for i in indices]

        df_cluster = df.loc[:, gene_sets]
        # Ensure df_cluster remains a DataFrame when a single column is selected.
        if isinstance(df_cluster, pd.Series):
            df_cluster = df_cluster.to_frame()

        # Determine core genes according to requested method (intersection vs union)
        core_method = getattr(params, "lea_core", "intersection")
        if core_method is None:
            core_method = "intersection"
        core_method = core_method.lower()

        if core_method == "union":
            # Any gene present in at least one gene set in the cluster
            genes_in_core = df_cluster.index[df_cluster.sum(axis=1) >= 1].tolist()
        else:
            # Default: genes present in all gene sets in the cluster (intersection)
            genes_in_core = df_cluster.index[
                df_cluster.sum(axis=1) == len(gene_sets)
            ].tolist()

        # Only attempt recursive splitting when using the intersection method.
        # If using union mode, recursion is unlikely to help and may cause
        # repetitive re-clustering of the same columns.
        if (
            core_method == "intersection"
            and len(genes_in_core) == 0
            and depth < max_depth
            and df_cluster.shape[1] > 1
        ):
            # Recursively perform clustering on the subset, passing updated group_tag.
            sub_cluster_data = generate_jaccard_cluster_data(
                leading_edge_df[gene_sets],
                params,
                max_depth,
                depth + 1,
                col_names=gene_sets,
                group_tag=f"cluster_{cid}",
            )
            cluster_data[cid] = sub_cluster_data
        else:
            cluster_data[cid] = {
                "gene_sets": gene_sets,
                "gene_count": len(genes_in_core),
                "core_genes": genes_in_core if params.geneinfo != "full" else {},
            }
            if params.geneinfo == "full":
                raw_summaries = get_gene_summaries(genes_in_core)
                cleaned_summaries, _, _, _, _, _, _ = clean_gene_summaries(
                    raw_summaries, threshold=0.8
                )
                for gene in genes_in_core:
                    cluster_data[cid]["core_genes"][gene] = cleaned_summaries.get(
                        gene, "No Summary"
                    )

    return cluster_data


def kmeans_clustering_with_elbow(data, cluster_max=10, seed=42):
    """
    Performs K-means clustering on the given data and computes the elbow point.

    Parameters:
        data (pd.DataFrame): The data to cluster, with rows as genes and columns as samples.
        cluster_max (int): The maximum number of clusters to consider for the elbow method.
        seed (int): Random seed for K-means clustering.

    Returns:
        wcss (np.ndarray): Array of WCSS values for each number of clusters considered.
        elbow_point (int): The number of clusters at the elbow point.
        kmeans_clusters (KMeans): The fitted KMeans object at the elbow point.
        cluster_labels (np.ndarray): Array of cluster labels assigned to each data point.
    """

    if data is None or data.empty:
        raise ValueError("Cannot run K-means clustering on empty data.")
    if data.shape[1] == 0:
        raise ValueError("Cannot run K-means clustering with zero feature columns.")

    n_samples = len(data.index)
    max_k = max(1, min(cluster_max, n_samples))

    wcss = np.array([])
    for n_clusters in range(1, max_k + 1):
        kmeans = KMeans(n_clusters=n_clusters, random_state=seed)
        kmeans.fit(data)
        wcss = np.append(wcss, kmeans.inertia_)

    if max_k == 1:
        elbow_point = 1
    else:
        rate_of_decrease = np.array([])
        for i in range(1, len(wcss)):
            denom = wcss[i - 1] if wcss[i - 1] != 0 else 1.0
            rate_of_decrease = np.append(
                rate_of_decrease, (wcss[i - 1] - wcss[i]) / denom
            )

        if len(rate_of_decrease) < 3:
            elbow_point = 1
        else:
            second_derivative = np.diff(np.sign(np.diff(rate_of_decrease)))
            elbow_indices = []
            for condition in [-2, 0, 2]:
                matches = np.where(second_derivative == condition)[0]
                if len(matches) > 0:
                    elbow_indices.append(int(matches[0]))

            if elbow_indices:
                elbow_point = max(elbow_indices) + 1
            else:
                # Fallback: choose the strongest acceleration change point.
                elbow_point = int(np.argmax(np.abs(np.diff(rate_of_decrease)))) + 1

    elbow_point = max(1, min(elbow_point, max_k))

    kmeans_clusters = KMeans(n_clusters=elbow_point, random_state=seed)
    kmeans_clusters.fit(data)
    cluster_labels = kmeans_clusters.labels_

    return wcss, elbow_point, kmeans_clusters, cluster_labels


def clean_gene_summaries(summaries, threshold=0.8):
    """
    Cleans gene summaries by filtering redundant sentences globally and calculates filtration metrics.

    Args:
        summaries (dict): A dictionary mapping each gene to its raw summary.
        threshold (float): Cosine similarity threshold for filtering redundant sentences globally.

    Returns:
        tuple: A tuple containing:
            - dict: Cleaned summaries for each gene.
            - float: Character filtration percentage across all summaries.
            - float: Sentence filtration percentage across all summaries.
    """
    phrases_to_remove = [
        r"Alternative splicing results in multiple transcript variants encoding different isoforms",
        r"Multiple alternatively spliced variants, encoding the same protein, have been identified",
        r"Alternative splicing results in three transcript variants encoding different isoforms",
        r"Other variants may also exist, but the full-length natures of their transcripts has yet to be defined",
        r"Two transcript variants encoding different isoforms have been found for this gene",
        r"Alternatively spliced transcript variants encoding multiple isoforms have been observed for this gene",
        r"A pseudogene of this gene is located on the long arm of chromosome [0-9XY]+",
        r"A pseudogene of this gene is located on the short arm of chromosome [0-9XY]+",
        r"A pseudogene of this gene is located on chromosome [0-9XY]+",
        r"Multiple transcript variants exist",
        r"Alternative splicing occurs at this locus",
        r"Alternate splicing results in multiple transcript variants",
        r"Alternatively spliced transcript variants have been found for this gene",
    ]
    cleaned_summaries = {}
    original_char_count = 0
    filtered_char_count = 0
    original_sentence_count = 0
    filtered_sentence_count = 0

    all_sentences = []
    gene_to_sentences = {}

    for gene, summary in summaries.items():
        for phrase in phrases_to_remove:
            summary = re.sub(phrase, "", summary)

        sentences = [s.strip() for s in summary.split(".") if s.strip()]
        gene_to_sentences[gene] = sentences
        all_sentences.extend(sentences)

        original_char_count += len(summary)
        original_sentence_count += len(sentences)

    if not all_sentences:
        return {}, 0, 0, 0, 0, 0, 0

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(all_sentences)
    similarity_matrix = cosine_similarity(tfidf_matrix)

    redundant_sentences = set()
    for i, row in enumerate(similarity_matrix):
        for j in range(i + 1, len(row)):
            if row[j] > threshold:
                redundant_sentences.add(all_sentences[j])

    for gene, sentences in gene_to_sentences.items():
        first_sentence = sentences[0] if sentences else ""
        remaining_sentences = [s for s in sentences[1:] if s not in redundant_sentences]
        cleaned_summary = f"{first_sentence}. {' '.join(remaining_sentences)}."
        filtered_sentence_count += len(remaining_sentences) + (
            1 if first_sentence else 0
        )

        filtered_char_count += len(cleaned_summary)
        cleaned_summaries[gene] = cleaned_summary

    char_filtration_percentage = (
        (original_char_count - filtered_char_count) / original_char_count * 100
        if original_char_count > 0
        else 0
    )
    sentence_filtration_percentage = (
        (original_sentence_count - filtered_sentence_count)
        / original_sentence_count
        * 100
        if original_sentence_count > 0
        else 0
    )

    return (
        cleaned_summaries,
        original_char_count,
        filtered_char_count,
        char_filtration_percentage,
        original_sentence_count,
        filtered_sentence_count,
        sentence_filtration_percentage,
    )


def get_gene_summaries(genes, batch_size=100):
    """
    Fetches summaries for a list of genes from MyGene.info in batches, handling API errors gracefully.

    Args:
        genes (list): List of gene symbols to fetch summaries for.
        batch_size (int): The number of genes to process in one batch (default is 100).

    Returns:
        dict: A dictionary mapping each gene to its summary or an error message if fetching failed.
    """

    summaries = {}

    for i in range(0, len(genes), batch_size):
        gene_batch = genes[i : i + batch_size]
        query = ",".join(gene_batch)

        params = {
            "q": query,
            "scopes": "symbol",
            "fields": "name,symbol,taxid,entrezgene,summary",
            "size": 1,
        }

        headers = {"content-type": "application/x-www-form-urlencoded"}

        try:
            response = requests.post(
                "http://mygene.info/v3/query", data=params, headers=headers
            )

            if response.status_code == 200:
                results = response.json()

                for result in results:
                    gene = result.get("query", "Unknown")
                    if "summary" in result:
                        cleaned_summary = re.sub(
                            r"\s{2,}", " ", result["summary"]
                        ).strip()
                        cleaned_summary = re.sub(r"\[.*?\]", "", cleaned_summary)
                        cleaned_summary = re.sub(r"\. \.", ".", cleaned_summary)
                        summaries[gene] = cleaned_summary
                    else:
                        summaries[gene] = "No Summary"
            else:
                error_message = f"Error: {response.status_code}"
                for gene in gene_batch:
                    summaries[gene] = error_message

        except requests.exceptions.RequestException as e:
            for gene in gene_batch:
                summaries[gene] = f"Request failed: {e}"

    return summaries
