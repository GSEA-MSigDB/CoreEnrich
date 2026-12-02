import gzip
import hashlib
import math
import os
import re
import shutil
import ssl
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

from coreenrich.lea_paths import (
    begin_network_session,
    get_output_dir,
    humannet_tsv_path,
    promote_saved_humannet,
    read_humannet_stamp,
    replace_file,
    write_humannet_stamp,
)

try:
    import igraph as ig
except ImportError:  # HumanNet communities are optional for the skill sandbox.
    ig = None
try:
    import leidenalg
except ImportError:
    leidenalg = None
try:
    import networkx as nx
except ImportError:
    nx = None
try:
    import requests
except ImportError:
    requests = None
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from coreenrich.lea_io import diag, transcript
from coreenrich.resource_limits import (
    CLUSTER_MAX_HARD,
    HUMANNET_MAX_BYTES,
    HUMANNET_MAX_EDGES,
    SENTENCE_SIM_MAX,
    ResourceLimitError,
    check_run_budget,
    checked_product,
    decompress_gzip_limited,
    extract_zip_limited,
)
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

# In-process HumanNet graph. The file on disk survives launches.
_HUMANNET_GRAPH = None
_HUMANNET_SHA256: str | None = None
_HUMANNET_PERSISTENCE: str | None = None
_HUMANNET_SESSION: str | None = None
_HUMANNET_REASON: str = ""
_HUMANNET_FETCHED_AT: str = ""
_HUMANNET_URL = "https://www.inetbio.org/humannet/networks/HumanNet-FN.symbol.tsv.gz"

# If `prepare_gsea_results_workdir` expanded a zip into a staging directory, that absolute
# path; otherwise None. Used by runtime to remove only the extracted copy on exit, not a
# user-supplied GSEA output folder.
GSEA_STAGING_REMOVAL_PATH: str | None = None
MYGENE_QUERY_URL = "https://mygene.info/v3/query"
_MYGENE_TIMEOUT_SEC = 30
ANNOTATION_UNAVAILABLE = "[annotation unavailable]"
LEGACY_MISSING_ANNOTATION = frozenset(
    {"No Summary", "No name", ANNOTATION_UNAVAILABLE}
)


def annotation_or_unavailable(mapping, gene: str) -> str:
    """Return stored annotation text, or an explicit unavailable marker."""
    if not isinstance(mapping, dict):
        return ANNOTATION_UNAVAILABLE
    value = mapping.get(gene)
    if not isinstance(value, str):
        return ANNOTATION_UNAVAILABLE
    cleaned = value.strip()
    if not cleaned or cleaned in LEGACY_MISSING_ANNOTATION:
        return ANNOTATION_UNAVAILABLE
    return value


def _default_plot_dir() -> str:
    return str(get_output_dir("lea"))


def _is_unsafe_zip_member(name: str) -> bool:
    """Return True if a ZIP member path could escape the extract directory."""
    normalized = name.replace("\\", "/")
    if not normalized or normalized.startswith("/") or normalized.startswith("\\"):
        return True
    if re.match(r"^[A-Za-z]:", normalized):
        return True
    parts = Path(normalized).parts
    return any(part == ".." for part in parts)


def safe_extract_zip(zip_path: str | Path, dest_dir: str | Path) -> Path:
    """Extract ``zip_path`` into ``dest_dir``, rejecting traversal and zip bombs."""
    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    return extract_zip_limited(
        zip_path, dest, is_unsafe_member=_is_unsafe_zip_member
    )


def _download_file_with_ssl_fallback(
    url: str, dest_path: str, *, max_bytes: int
) -> None:
    """Download a URL atomically with an explicit SSL context and size ceiling."""
    try:
        import certifi

        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()

    destination = Path(dest_path)
    partial = destination.with_suffix(destination.suffix + ".part")
    partial.unlink(missing_ok=True)
    req = urllib.request.Request(url)
    # Honor HTTP(S)_PROXY so a sandboxed Claude Code session can reach an
    # allowed host. urlopen() does not consult those variables.
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
    try:
        with opener.open(req, timeout=120) as response:
            raw_length = response.headers.get("Content-Length")
            if raw_length:
                try:
                    content_length = int(raw_length)
                except ValueError:
                    content_length = 0
                if content_length > max_bytes:
                    raise ResourceLimitError(
                        f"Download exceeds the {max_bytes} byte size limit."
                    )
            total = 0
            with partial.open("wb") as out:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise ResourceLimitError(
                            f"Download exceeds the {max_bytes} byte size limit."
                        )
                    out.write(chunk)
        replace_file(partial, destination)
    finally:
        partial.unlink(missing_ok=True)


def prepare_gsea_results_workdir(zip_or_dir: str) -> tuple[str, bool]:
    """
    Return an absolute path to a directory tree that contains GSEA `results.edb` (and related files),
    and whether that path should be removed after the analysis.

    If ``zip_or_dir`` is an existing directory, it is used in place and must not be deleted.
    If it is a file, it is treated as a ZIP and extracted under the app writable root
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
        from coreenrich.lea_paths import app_writable_root

        GSEA_STAGING_REMOVAL_PATH = None
        extract_dir = tempfile.mkdtemp(
            prefix="gsea_results_", dir=str(app_writable_root())
        )
        try:
            safe_extract_zip(p, extract_dir)
        except Exception:
            shutil.rmtree(extract_dir, ignore_errors=True)
            GSEA_STAGING_REMOVAL_PATH = None
            raise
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
    # Rank 0 is a real leading-edge value and must not be treated as absence.
    df = df.apply(pd.to_numeric, errors="coerce").astype(float)
    df = df.dropna(how="all")  # Drop rows where all elements are NaN
    df_filled = df.notna().astype(int)
    return df_filled


def prepare_lea_kmeans_features(df):
    """Encode leading-edge membership separately from rank for K-means.

    ``NaN`` means the gene is not in that set's leading edge. Rank zero is a
    real membership value and is not collapsed into absence.
    """
    numeric = df.apply(pd.to_numeric, errors="coerce").astype(float)
    numeric = numeric.dropna(how="all")
    membership = numeric.notna().astype(float)
    ranks = numeric.fillna(0.0)
    membership.columns = [f"{col}__member" for col in membership.columns]
    ranks.columns = [f"{col}__rank" for col in ranks.columns]
    return pd.concat([membership, ranks], axis=1)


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

    # Step 3: Require a true relative improvement, including for negative scores.
    required_improvement = abs(max_score) * max(
        0.0, float(threshold_multiplier) - 1.0
    )
    if global_max_score >= max_score + required_improvement:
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
    requested_max = min(max(1, int(max_clusters)), CLUSTER_MAX_HARD)

    # Step 2: Edge case for single sample
    if n_samples <= 1:
        return [0] * n_samples, 1

    # Two gene sets cannot produce a silhouette score. Split only when they are
    # disjoint; otherwise keep them in one cluster.
    if n_samples == 2:
        if requested_max < 2:
            return np.array([1, 1], dtype=int), 1
        checked_product(2, 2, label="Jaccard distance matrix")
        two_set_distances = pairwise_distances(
            leading_edge_array.astype(bool), metric="jaccard"
        )
        if float(two_set_distances[0, 1]) >= 1.0 - 1e-9:
            return np.array([1, 2], dtype=int), 2
        return np.array([1, 1], dtype=int), 1

    # Step 3: Compute Jaccard distance matrix
    from coreenrich.run_progress import open_phase, progress_tick

    max_clusters = min(requested_max, n_samples - 1)
    checked_product(
        n_samples,
        n_samples,
        label="Jaccard distance matrix",
    )
    similarity_phase = open_phase("Similarity calculations", "pairwise Jaccard distances")
    try:
        jaccard_distances = pairwise_distances(
            leading_edge_array.astype(bool), metric="jaccard"
        )
    except Exception as e:
        similarity_phase.fail()
        raise ValueError(f"Error computing Jaccard distances: {e}") from e
    else:
        similarity_phase.succeed()

    # Step 4: Calculate silhouette scores for different cluster counts
    silhouette_scores = []
    range_n_clusters = list(range(2, max_clusters + 1))
    clustering_phase = open_phase(
        "Clustering", f"agglomerative clustering, up to {max_clusters}"
    )

    try:
        for cluster_index, n_clusters in enumerate(range_n_clusters, start=1):
            progress_tick(
                f"silhouette k={n_clusters}",
                completed=cluster_index,
                total=len(range_n_clusters),
            )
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
            clustering_phase.succeed()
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

        plot_dir = output_dir or _default_plot_dir()
        os.makedirs(plot_dir, exist_ok=True)
        plot_filename = f"{plot_dir}/silhouette_scores_{group_tag}_{n_samples}_sets.png"
        plt.savefig(plot_filename)
        plt.close()
    except Exception:
        clustering_phase.fail()
        raise
    else:
        clustering_phase.succeed()

    return cluster_labels, optimal_clusters


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _remember_humannet_file(
    digest: str,
    *,
    persistence: str,
    reason: str = "",
    fetched_at: str = "",
) -> None:
    """Record which HumanNet file this process will use."""
    global _HUMANNET_SHA256, _HUMANNET_PERSISTENCE, _HUMANNET_REASON, _HUMANNET_FETCHED_AT
    _HUMANNET_SHA256 = digest
    _HUMANNET_PERSISTENCE = persistence
    _HUMANNET_REASON = reason
    _HUMANNET_FETCHED_AT = fetched_at


def _refresh_failure_reason(exc: Exception) -> str:
    text = " ".join(str(exc).split()) or type(exc).__name__
    if len(text) > 300:
        return text[:297] + "..."
    return text


def _usable_saved_network(path: Path) -> bool:
    try:
        if path.is_symlink() or not path.is_file():
            return False
        size = path.stat().st_size
    except OSError:
        return False
    return 0 < size <= HUMANNET_MAX_BYTES


def _saved_network_digest(path: Path, stamp: dict) -> str | None:
    """Return the digest of a saved file that is safe to keep using.

    A file with a recorded digest must still match it. A file saved before
    digests were recorded is accepted once, and its digest is stored after that.
    """
    if not _usable_saved_network(path):
        return None
    digest = _sha256_file(str(path))
    expected = str(stamp.get("sha256") or "").lower()
    if re.fullmatch(r"[0-9a-f]{64}", expected) and digest != expected:
        return None
    return digest


def _download_humannet_into(cache_dir: str) -> str:
    """Download into an explicit directory, leaving an existing file in place."""
    os.makedirs(cache_dir, exist_ok=True)
    tsv = Path(cache_dir) / "HumanNet-FN.symbol.tsv"
    if _usable_saved_network(tsv):
        digest = _sha256_file(str(tsv))
        _remember_humannet_file(digest, persistence="provided")
        return str(tsv)
    _refresh_humannet_file(tsv)
    digest = _sha256_file(str(tsv))
    _remember_humannet_file(digest, persistence="provided")
    return str(tsv)


def _refresh_humannet_file(tsv: Path) -> None:
    """Download and decompress beside ``tsv``, then replace it."""
    gz_path = tsv.with_name(tsv.name + ".gz")
    incoming = tsv.with_name(tsv.name + ".incoming")
    try:
        incoming.unlink(missing_ok=True)
        diag(f"Downloading HumanNet network from {_HUMANNET_URL}...")
        _download_file_with_ssl_fallback(
            _HUMANNET_URL, str(gz_path), max_bytes=HUMANNET_MAX_BYTES
        )
        diag(f"Decompressing {gz_path}...")
        decompress_gzip_limited(gz_path, incoming, max_bytes=HUMANNET_MAX_BYTES)
        if incoming.is_symlink() or not incoming.is_file():
            raise OSError("HumanNet download did not produce a regular file.")
        _validate_humannet_tsv(incoming)
        replace_file(incoming, tsv)
    finally:
        incoming.unlink(missing_ok=True)
        gz_path.unlink(missing_ok=True)


def download_humannet(cache_dir: str | None = None) -> str:
    """Return the HumanNet TSV, refreshing it once for this app launch.

    The new file is written beside the saved copy and replaces it only after
    the download and decompress finish. When the server cannot be reached,
    the previous file is kept and reused for the rest of this launch.
    An explicit ``cache_dir`` is used as given and is not refreshed.
    """
    if cache_dir is not None:
        return _download_humannet_into(cache_dir)

    session_id = begin_network_session()
    promote_saved_humannet()
    tsv = humannet_tsv_path()
    stamp = read_humannet_stamp()
    if str(stamp.get("checked_session") or "") == session_id:
        digest = _saved_network_digest(tsv, stamp)
        if digest is not None:
            _remember_humannet_file(
                digest,
                persistence=str(stamp.get("persistence") or "retained"),
                reason=str(stamp.get("refresh_error") or ""),
                fetched_at=str(stamp.get("fetched_at") or ""),
            )
            diag(f"Using HumanNet network already checked this launch: {tsv}")
            return str(tsv)

    try:
        _refresh_humannet_file(tsv)
    except Exception as exc:
        digest = _saved_network_digest(tsv, stamp)
        if digest is None:
            raise
        reason = _refresh_failure_reason(exc)
        fetched_at = str(stamp.get("fetched_at") or "")
        if str(stamp.get("sha256") or "").lower() != digest:
            fetched_at = ""
        _remember_humannet_file(
            digest,
            persistence="retained",
            reason=reason,
            fetched_at=fetched_at,
        )
        write_humannet_stamp(
            {
                "sha256": digest,
                "bytes": tsv.stat().st_size,
                "fetched_at": fetched_at,
                "persistence": "retained",
                "checked_session": session_id,
                "refresh_error": reason,
            }
        )
        diag(
            "HumanNet could not be refreshed "
            f"({reason}). Using the previous file: {tsv}"
        )
        return str(tsv)

    digest = _sha256_file(str(tsv))
    fetched_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _remember_humannet_file(digest, persistence="refreshed", fetched_at=fetched_at)
    write_humannet_stamp(
        {
            "sha256": digest,
            "bytes": tsv.stat().st_size,
            "fetched_at": fetched_at,
            "persistence": "refreshed",
            "checked_session": session_id,
            "refresh_error": "",
        }
    )
    diag(f"HumanNet network refreshed at {tsv}")
    return str(tsv)


def _iter_validated_humannet_edges(path: str | Path):
    """Yield HumanNet edges while rejecting malformed or oversized graphs."""
    edge_count = 0
    genes: set[str] = set()
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line_number % 10_000 == 0:
                check_run_budget()
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split("\t")
            if len(parts) < 3:
                raise OSError(
                    f"HumanNet line {line_number} does not contain two genes "
                    "and a weight."
                )
            gene1, gene2, score = (
                parts[0].strip(),
                parts[1].strip(),
                parts[2].strip(),
            )
            if not gene1 or not gene2:
                raise OSError(
                    f"HumanNet line {line_number} contains a blank gene identifier."
                )
            try:
                weight = float(score)
            except ValueError as exc:
                raise OSError(
                    f"HumanNet line {line_number} has a non-numeric weight."
                ) from exc
            if not math.isfinite(weight):
                raise OSError(
                    f"HumanNet line {line_number} has a non-finite weight."
                )

            edge_count += 1
            if edge_count > HUMANNET_MAX_EDGES:
                raise ResourceLimitError(
                    f"HumanNet exceeds the {HUMANNET_MAX_EDGES} edge limit."
                )
            genes.add(gene1)
            genes.add(gene2)
            yield gene1, gene2, weight

    if edge_count == 0 or len(genes) < 2:
        raise OSError(
            "HumanNet does not contain a non-empty graph with at least two genes."
        )


def _validate_humannet_tsv(path: str | Path) -> tuple[int, int]:
    """Fully validate a HumanNet candidate and return edge/gene counts."""
    edge_count = 0
    genes: set[str] = set()
    for gene1, gene2, _weight in _iter_validated_humannet_edges(path):
        edge_count += 1
        genes.add(gene1)
        genes.add(gene2)
    return edge_count, len(genes)


def load_humannet_graph(cache_dir: str | None = None) -> "ig.Graph":
    """
    Load HumanNet network into an igraph graph with caching.
    Only loads the network once per run.

    Args:
        cache_dir (str): Directory to store cached network file.

    Returns:
        ig.Graph: igraph Graph with genes as nodes and interaction scores as edge weights.
    """
    global _HUMANNET_GRAPH, _HUMANNET_SESSION

    if ig is None:
        raise ImportError(
            "python-igraph is not installed, so HumanNet clustering is unavailable."
        )
    session_id = begin_network_session() if cache_dir is None else None
    if _HUMANNET_GRAPH is not None and _HUMANNET_SESSION == session_id:
        return _HUMANNET_GRAPH

    tsv_path = download_humannet(cache_dir)
    if os.path.getsize(tsv_path) > HUMANNET_MAX_BYTES:
        raise ResourceLimitError(
            f"HumanNet TSV exceeds the {HUMANNET_MAX_BYTES} byte size limit."
        )

    diag("Loading HumanNet network into graph...")

    edges = []
    weights = []
    genes = set()

    for gene1, gene2, weight in _iter_validated_humannet_edges(tsv_path):
        genes.add(gene1)
        genes.add(gene2)
        edges.append((gene1, gene2))
        weights.append(weight)

    G = ig.Graph()
    gene_list = sorted(genes)
    G.add_vertices(gene_list)
    G.add_edges(edges)
    G.es["weight"] = weights

    diag(f"Loaded HumanNet network: {G.vcount()} nodes, {G.ecount()} edges")
    _HUMANNET_GRAPH = G
    _HUMANNET_SESSION = session_id
    return G


def visualize_subclusters(
    cluster_id: str,
    subgraph: "ig.Graph",
    communities: list,
    genes_not_in_network: set,
    output_dir: str | None = None,
    filename_prefix: str | None = None,
) -> None:
    """
    Visualize subclusters with per-subcluster coloring and gene labels.
    """
    if nx is None:
        diag("networkx is not installed; skipping the subcluster drawing.")
        return
    output_dir = output_dir or _default_plot_dir()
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

    remainder_in_graph = set(genes_not_in_network) & set(gene_names)
    if remainder_in_graph:
        legend_elements.append(
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor="lightgray",
                markersize=10,
                label=f"Remainder ({len(remainder_in_graph)} genes)",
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


def _normalized_annotation_text(text) -> str:
    return re.sub(r"[.\s]+$", "", str(text or "").strip())


def _text_usable_for_semantic(gene: str, text) -> bool:
    t = (text or "").strip()
    if not t or t in LEGACY_MISSING_ANNOTATION:
        return False
    if _normalized_annotation_text(t) in LEGACY_MISSING_ANNOTATION:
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

    checked_product(n, n, label="Semantic distance matrix")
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


def cap_network_communities(
    communities,
    genes_not_in_network=None,
    max_subclusters: int = 3,
):
    """Keep at most ``max_subclusters`` buckets, counting remainder if needed.

    Multi-gene communities are kept in descending size order (gene names break
    ties). Overflow communities and single-gene/unmapped genes become remainder.
    """
    max_subclusters = max(1, int(max_subclusters))
    communities = [set(comm) for comm in communities if comm]
    unmapped = set(genes_not_in_network or ())
    multi = [comm for comm in communities if len(comm) > 1]
    singles: set = set()
    for comm in communities:
        if len(comm) == 1:
            singles |= comm
    remainder = set(unmapped) | singles
    multi_sorted = sorted(
        multi, key=lambda comm: (-len(comm), tuple(sorted(str(gene) for gene in comm)))
    )
    if len(multi_sorted) <= max_subclusters and not remainder:
        return multi_sorted, set()
    keep_n = max(0, max_subclusters - 1)
    kept = multi_sorted[:keep_n]
    for extra in multi_sorted[keep_n:]:
        remainder |= extra
    return kept, remainder


def subcluster_genes(
    cluster_id: str,
    core_genes: dict,
    humannet_graph: "ig.Graph | None" = None,
    max_subclusters: int = 3,
    allow_semantic_fallback: bool = True,
    seed: int = 42,
    subcluster_graph_dir: str | None = None,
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
        seed: Random seed for Leiden community detection.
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

    if int(max_subclusters) <= 1:
        return _single()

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
        if leidenalg is None:
            raise ImportError("leidenalg is not installed.")
        partition = leidenalg.find_partition(
            subgraph,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=0.5,
            seed=int(seed),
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

    kept_communities, remainder_genes = cap_network_communities(
        communities, genes_not_in_network, max_subclusters
    )

    subclusters = {}
    for community_idx, comm in enumerate(kept_communities, 1):
        subcluster_genes_dict = {
            gene: core_genes[gene] for gene in comm if gene in core_genes
        }
        if not subcluster_genes_dict:
            continue
        subclusters[f"{cluster_id}_SC{community_idx}"] = {
            "parent_cluster": cluster_id,
            "genes": subcluster_genes_dict,
            "gene_count": len(subcluster_genes_dict),
        }

    if remainder_genes:
        remainder_genes_dict = {
            gene: core_genes[gene] for gene in remainder_genes if gene in core_genes
        }
        if remainder_genes_dict:
            subclusters[f"{cluster_id}_Remainder"] = {
                "parent_cluster": cluster_id,
                "genes": remainder_genes_dict,
                "gene_count": len(remainder_genes_dict),
            }
            transcript(
                f"Created remainder bin for {cluster_id}: {len(remainder_genes_dict)} genes"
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
        kept_communities,
        remainder_genes,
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
    from coreenrich.option_specs import geneinfo_fetches_annotations

    # Initialize col_names from DataFrame columns if not provided.
    if col_names is None:
        col_names = list(leading_edge_df.columns)
    df = leading_edge_df.copy()

    if cluster_labels is None:
        run_output_dir = getattr(params, "output_dir", None) or _default_plot_dir()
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
        core_method = (getattr(params, "lea_core", None) or "intersection").lower()
        genes_in_core = jaccard_core_gene_symbols(df_cluster, core_method)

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
                "core_genes": genes_in_core if not geneinfo_fetches_annotations(params.geneinfo) else {},
            }
            if geneinfo_fetches_annotations(params.geneinfo):
                raw_summaries = get_gene_summaries_for_params(genes_in_core, params)
                if (getattr(params, "geneinfo", "full") or "").strip().lower() == "short":
                    for gene in genes_in_core:
                        cluster_data[cid]["core_genes"][gene] = (
                            annotation_or_unavailable(raw_summaries, gene)
                        )
                else:
                    cleaned_summaries, _, _, _, _, _, _ = clean_gene_summaries(
                        raw_summaries, threshold=0.8
                    )
                    for gene in genes_in_core:
                        cluster_data[cid]["core_genes"][gene] = (
                            annotation_or_unavailable(cleaned_summaries, gene)
                        )

    return cluster_data


def jaccard_core_gene_symbols(df_cluster, core_method: str | None = "intersection") -> list:
    """Return core gene symbols for a binary gene x gene-set cluster frame."""
    method = (core_method or "intersection").lower()
    if method == "union":
        return df_cluster.index[df_cluster.sum(axis=1) >= 1].tolist()
    return df_cluster.index[df_cluster.sum(axis=1) == df_cluster.shape[1]].tolist()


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
    n_features = int(getattr(data, "shape", (n_samples, 0))[1] or 0)
    checked_product(n_samples, max(n_features, 1), label="K-means input")
    max_k = max(1, min(int(cluster_max), n_samples, CLUSTER_MAX_HARD))
    X = data.to_numpy() if hasattr(data, "to_numpy") else np.asarray(data)
    X = np.asarray(X, dtype=float)
    if X.size:
        from sklearn.preprocessing import StandardScaler

        # Membership bits and raw ranks (or expression values) share one
        # Euclidean space. Scale each column so a large rank cannot swamp
        # a 0/1 membership feature. Constant columns become zeros.
        X = StandardScaler().fit_transform(X)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    from coreenrich.run_progress import open_phase, progress_tick

    wcss = np.array([])
    clustering_phase = open_phase("Clustering", f"k-means elbow, up to {max_k}")
    try:
        for cluster_index, n_clusters in enumerate(range(1, max_k + 1), start=1):
            progress_tick(
                f"k-means k={n_clusters}",
                completed=cluster_index,
                total=max_k,
            )
            check_run_budget()
            kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
            kmeans.fit(X)
            wcss = np.append(wcss, kmeans.inertia_)

        if max_k == 1:
            elbow_point = 1
        else:
            best_k = 1
            best_score = -1.0
            for k in range(2, max_k + 1):
                kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
                labels = kmeans.fit_predict(X)
                if len(set(labels)) < 2:
                    continue
                try:
                    score = silhouette_score(X, labels)
                except ValueError:
                    continue
                if score > best_score:
                    best_score = score
                    best_k = k
            elbow_point = best_k

        elbow_point = max(1, min(elbow_point, max_k))

        kmeans_clusters = KMeans(n_clusters=elbow_point, random_state=seed, n_init=10)
        kmeans_clusters.fit(X)
        cluster_labels = kmeans_clusters.labels_

    except Exception:
        clustering_phase.fail()
        raise
    else:
        clustering_phase.succeed()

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
        if not isinstance(summary, str) or not _text_usable_for_semantic(gene, summary):
            cleaned_summaries[gene] = ANNOTATION_UNAVAILABLE
            continue
        for phrase in phrases_to_remove:
            summary = re.sub(phrase, "", summary)

        sentences = [
            part.strip()
            for part in re.split(r"(?<=[.!?])\s+(?=[A-Z])", summary)
            if part.strip()
        ]
        gene_to_sentences[gene] = sentences
        all_sentences.extend(sentences)

        original_char_count += len(summary)
        original_sentence_count += len(sentences)

    if not all_sentences:
        return cleaned_summaries, 0, 0, 0, 0, 0, 0

    redundant_sentence_indices: dict[str, set[int]] = {}
    if len(all_sentences) <= SENTENCE_SIM_MAX:
        for gene, sentences in gene_to_sentences.items():
            if len(sentences) < 2:
                continue
            checked_product(
                len(sentences),
                len(sentences),
                label=f"Sentence similarity matrix for {gene}",
            )
            vectorizer = TfidfVectorizer()
            tfidf_matrix = vectorizer.fit_transform(sentences)
            similarity_matrix = cosine_similarity(tfidf_matrix)
            redundant = redundant_sentence_indices.setdefault(gene, set())
            for i, row in enumerate(similarity_matrix):
                for j in range(i + 1, len(row)):
                    if row[j] > threshold:
                        redundant.add(j)
    else:
        diag(
            f"Skipping pairwise sentence similarity for {len(all_sentences)} "
            f"sentences (limit {SENTENCE_SIM_MAX})."
        )

    for gene, sentences in gene_to_sentences.items():
        redundant = redundant_sentence_indices.get(gene, set())
        kept = [
            sentence
            for index, sentence in enumerate(sentences)
            if index == 0 or index not in redundant
        ]
        cleaned_summary = " ".join(kept).strip()
        filtered_sentence_count += len(kept)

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


def gene_annotation_from_hit(result: dict, geneinfo: str | None = "full") -> str:
    """Map a MyGene hit to the text stored for --geneinfo full/short/none."""
    mode = (geneinfo or "full").strip().lower()
    name = str(result.get("name") or "").strip()
    summary = result.get("summary")
    cleaned_summary = ""
    if isinstance(summary, str) and summary.strip():
        cleaned_summary = re.sub(r"\s{2,}", " ", summary).strip()
        cleaned_summary = re.sub(r"\[.*?\]", "", cleaned_summary)
        cleaned_summary = re.sub(r"\. \.", ".", cleaned_summary).strip()
    if mode == "none":
        return ""
    if mode == "short":
        return name or ANNOTATION_UNAVAILABLE
    return cleaned_summary or ANNOTATION_UNAVAILABLE


def get_gene_summaries_for_params(genes, params) -> dict:
    """Fetch MyGene summaries using the resolved organism/taxid on ``params``."""
    from coreenrich.option_specs import (
        ensure_organism,
        geneinfo_fetches_annotations,
        taxid_for_organism,
    )

    gene_list = [str(gene) for gene in genes]
    organism = ensure_organism(params, gene_list)
    mode = getattr(params, "geneinfo", "full")
    if not geneinfo_fetches_annotations(mode):
        status = {
            "service": "MyGene.info",
            "status": "skipped",
            "reason": "geneinfo=none",
            "requested_genes": len(gene_list),
            "annotated_genes": 0,
            "unavailable_genes": 0,
        }
        _record_annotation_provenance(params, status)
        return {gene: "" for gene in gene_list}
    taxid = taxid_for_organism(organism)
    summaries, status = get_gene_summaries(
        gene_list,
        taxid=taxid,
        geneinfo=mode,
        return_status=True,
    )
    _record_annotation_provenance(params, status)
    return summaries


def _record_annotation_provenance(params, status: dict) -> None:
    """Accumulate every MyGene batch group without losing prior failures."""
    existing = getattr(params, "annotation_provenance", None)
    batches: list[dict] = []
    if isinstance(existing, dict):
        prior_batches = existing.get("batches")
        if isinstance(prior_batches, list):
            batches.extend(item for item in prior_batches if isinstance(item, dict))
        elif existing:
            batches.append(dict(existing))
    batches.append(dict(status))
    state_rank = {"skipped": 0, "complete": 1, "partial": 2, "unavailable": 3}
    overall = max(
        (str(item.get("status") or "partial") for item in batches),
        key=lambda value: state_rank.get(value, 2),
    )
    requested_genes = sum(
        int(item.get("requested_genes") or 0) for item in batches
    )
    unavailable_genes = sum(
        int(item.get("unavailable_genes") or 0) for item in batches
    )
    annotated_genes = sum(
        int(
            item.get("annotated_genes")
            if item.get("annotated_genes") is not None
            else max(
                0,
                int(item.get("requested_genes") or 0)
                - int(item.get("unavailable_genes") or 0),
            )
        )
        for item in batches
        if str(item.get("status") or "").lower() != "skipped"
    )
    params.annotation_provenance = {
        "service": "MyGene.info",
        "status": overall,
        "requested_genes": requested_genes,
        "annotated_genes": annotated_genes,
        "unavailable_genes": unavailable_genes,
        "failures": sorted(
            {
                str(failure)
                for item in batches
                for failure in (item.get("failures") or [])
            }
        ),
        "batches": batches,
    }


def load_humannet_for_params(params, cache_dir: str | None = None):
    """Load HumanNet when the resolved organism is human; otherwise skip."""
    from coreenrich.option_specs import organism_uses_humannet

    organism = (getattr(params, "organism", None) or "auto").strip().lower()
    if organism in ("", "auto"):
        organism = "human"
    if not organism_uses_humannet(organism):
        diag(
            f"HumanNet is human-only; skipping network load for organism={organism!r}."
        )
        _record_network_provenance(
            params, "skipped", reason=f"organism={organism}"
        )
        return None
    try:
        graph = load_humannet_graph(cache_dir=cache_dir)
        _record_network_provenance(params, "complete")
        return graph
    except ResourceLimitError:
        raise
    except Exception as exc:
        diag(f"Warning: Failed to load HumanNet network: {exc}")
        _record_network_provenance(params, "unavailable", reason=str(exc))
        return None


def _record_network_provenance(params, status: str, *, reason: str = "") -> None:
    if params is None:
        return
    reason_text = reason
    if status == "complete" and not reason_text:
        reason_text = _HUMANNET_REASON
    payload = {
        "service": "HumanNet",
        "status": status,
        "reason": reason_text,
    }
    if status == "complete" and _HUMANNET_SHA256:
        payload["sha256"] = _HUMANNET_SHA256
        if _HUMANNET_PERSISTENCE:
            payload["persistence"] = _HUMANNET_PERSISTENCE
        if _HUMANNET_FETCHED_AT:
            payload["fetched_at"] = _HUMANNET_FETCHED_AT
    params.network_provenance = payload


def get_gene_summaries(
    genes,
    batch_size=100,
    taxid: int | None = 9606,
    geneinfo: str = "full",
    *,
    return_status: bool = False,
):
    """
    Fetches summaries for a list of genes from MyGene.info in batches, handling API errors gracefully.

    Args:
        genes (list): List of gene symbols to fetch summaries for.
        batch_size (int): The number of genes to process in one batch (default is 100).
        taxid (int | None): NCBI taxonomy id to restrict hits (9606=human). None skips filter.
        geneinfo (str): ``full`` stores summaries, ``short`` stores gene names.

    Returns:
        dict: A dictionary mapping each gene to its summary or an error message if fetching failed.
    """

    gene_list = [str(gene) for gene in genes]
    summaries = {}
    mode = (geneinfo or "full").strip().lower()
    if requests is None and mode != "none":
        result = {gene: ANNOTATION_UNAVAILABLE for gene in gene_list}
        status = {
            "service": "MyGene.info",
            "status": "unavailable",
            "reason": "The requests package is not installed.",
            "requested_genes": len(gene_list),
            "annotated_genes": 0,
            "unavailable_genes": len(gene_list),
            "failures": ["requests is not installed"],
        }
        return (result, status) if return_status else result
    if mode == "none":
        result = {gene: "" for gene in gene_list}
        status = {
            "service": "MyGene.info",
            "status": "skipped",
            "reason": "geneinfo=none",
            "requested_genes": len(gene_list),
            "annotated_genes": 0,
            "unavailable_genes": 0,
        }
        return (result, status) if return_status else result

    failures: list[str] = []
    fields = "name,symbol,taxid,entrezgene"
    if mode == "full":
        fields += ",summary"

    for i in range(0, len(gene_list), batch_size):
        check_run_budget()
        gene_batch = gene_list[i : i + batch_size]
        gene_batch_set = {gene.strip() for gene in gene_batch if gene.strip()}
        query = ",".join(gene_batch)
        accepted: set[str] = set()

        params = {
            "q": query,
            "scopes": "symbol,alias,entrezgene,ensembl.gene",
            "fields": fields,
            "size": 5,
        }
        if taxid is not None:
            params["species"] = str(taxid)

        headers = {"content-type": "application/x-www-form-urlencoded"}

        try:
            response = requests.post(
                MYGENE_QUERY_URL,
                data=params,
                headers=headers,
                timeout=_MYGENE_TIMEOUT_SEC,
            )

            if response.status_code == 200:
                results = response.json()
                if isinstance(results, dict):
                    results = [results]
                if not isinstance(results, list):
                    raise ValueError("MyGene.info returned a non-list JSON payload.")

                for result in results:
                    if not isinstance(result, dict) or result.get("notfound"):
                        continue
                    gene = str(result.get("query") or "").strip()
                    if not gene or gene not in gene_batch_set or gene in accepted:
                        continue
                    if taxid is not None:
                        result_taxid = result.get("taxid")
                        if result_taxid not in (taxid, str(taxid)):
                            continue
                    summaries[gene] = gene_annotation_from_hit(result, mode)
                    accepted.add(gene)
                for gene in gene_batch:
                    summaries.setdefault(gene, ANNOTATION_UNAVAILABLE)
            else:
                error_message = f"HTTP {response.status_code}"
                failures.append(error_message)
                for gene in gene_batch:
                    summaries[gene] = ANNOTATION_UNAVAILABLE

        except (requests.exceptions.RequestException, ValueError, TypeError) as e:
            failures.append(type(e).__name__)
            for gene in gene_batch:
                summaries[gene] = ANNOTATION_UNAVAILABLE

    unavailable = sum(
        1 for value in summaries.values() if value == ANNOTATION_UNAVAILABLE
    )
    if failures and unavailable == len(gene_list):
        status_name = "unavailable"
    elif failures or unavailable:
        status_name = "partial"
    else:
        status_name = "complete"
    status = {
        "service": "MyGene.info",
        "status": status_name,
        "requested_genes": len(gene_list),
        "annotated_genes": len(gene_list) - unavailable,
        "unavailable_genes": unavailable,
        "failures": sorted(set(failures)),
    }
    if failures:
        diag(
            "MyGene.info annotation was "
            f"{status_name}; {unavailable}/{len(gene_list)} genes are explicitly "
            "marked unavailable."
        )
    return (summaries, status) if return_status else summaries
