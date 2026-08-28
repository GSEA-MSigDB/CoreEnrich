"""Plot n_gpu_layers vs n_ctx from a model_fit.json entry.

Usage:
  python plot_fit_candidates.py <model_key> [json_path] [out_png]

Defaults:
  json_path -> ~/.coreenrich/model_fit.json
  out_png   -> ./fit_candidates_plot.png
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import math
from typing import Dict, List, Tuple
import numpy as np
import random

# Selection defaults (match llama_fit heuristics)
SAFETY_MARGIN = 0.06
OVERHEAD_FRAC = 0.05
FIXED_OVERHEAD = 100 * 1024 * 1024  # 100 MB


def compute_candidate_mem_fraction(candidate: dict, devices: list, safety_margin: float = SAFETY_MARGIN, overhead_frac: float = OVERHEAD_FRAC, fixed_overhead: int = FIXED_OVERHEAD) -> dict:
    """Compute per-candidate memory metrics using kv_per_token and weights.
    Returns dict with keys: mem_frac (max across devices), per_device list of tuples (index, mem_needed, available), kv_sum, n_ctx
    """
    dev_map = {int(d.get("index", 0)): int(d.get("size", 0)) for d in (devices or [])}
    num_devs = max(1, len(dev_map)) if dev_map else 1
    fixed_overhead_per_dev = max(1, int(fixed_overhead) // num_devs)

    per_dev = candidate.get("per_device", []) or []
    n_ctx = int(candidate.get("n_ctx") if candidate.get("n_ctx") is not None else candidate.get("n_ctx_max_raw") or 0)
    max_frac = 0.0
    per_dev_stats = []
    kv_sum = 0
    for pd in per_dev:
        idx = int(pd.get("index", 0))
        weights = int(pd.get("weights") or 0)
        kv = int(pd.get("kv_per_token") or 0)
        kv_sum += kv
        dev_size = int(dev_map.get(idx) or (next(iter(dev_map.values())) if dev_map else 1))
        overhead_dev = max(int(dev_size * overhead_frac), fixed_overhead_per_dev)
        available = max(1, int(dev_size * (1.0 - safety_margin)) - overhead_dev)
        mem_needed = weights + int(kv) * int(n_ctx)
        frac = float(mem_needed) / float(available) if available > 0 else float("inf")
        per_dev_stats.append({"index": idx, "mem_needed": int(mem_needed), "available": int(available), "frac": frac, "weights": weights, "kv_per_token": kv})
        if frac > max_frac:
            max_frac = frac

    return {"mem_frac": float(max_frac), "per_device": per_dev_stats, "kv_sum": int(kv_sum), "n_ctx": int(n_ctx)}


def pareto_front(points: List[dict]) -> List[dict]:
    """Return Pareto frontier for points with keys 'mem_frac' (minimize) and 'n_ctx' (maximize)."""
    frontier = []
    for p in points:
        dominated = False
        for q in points:
            if q is p:
                continue
            # q dominates p if q.mem_frac <= p.mem_frac and q.n_ctx >= p.n_ctx and at least one strict
            if (q["mem_frac"] <= p["mem_frac"] and q["n_ctx"] >= p["n_ctx"]) and (q["mem_frac"] < p["mem_frac"] or q["n_ctx"] > p["n_ctx"]):
                dominated = True
                break
        if not dominated:
            frontier.append(p)
    # sort by mem_frac ascending (x) then n_ctx descending (y)
    frontier.sort(key=lambda r: (r["mem_frac"], -r["n_ctx"]))
    return frontier


def knee_on_frontier(frontier: List[dict]) -> dict:
    """Pick knee point on Pareto frontier using max perpendicular distance to line between endpoints."""
    if not frontier:
        return None
    if len(frontier) == 1:
        return frontier[0]
    # endpoints: leftmost (min mem_frac) and the one with highest n_ctx
    p1 = frontier[0]
    p2 = max(frontier, key=lambda r: r["n_ctx"])
    x1, y1 = p1["mem_frac"], p1["n_ctx"]
    x2, y2 = p2["mem_frac"], p2["n_ctx"]
    denom = math.hypot(y2 - y1, x2 - x1)
    if denom == 0:
        return p2
    best = None
    best_dist = -1.0
    for p in frontier:
        x0, y0 = p["mem_frac"], p["n_ctx"]
        num = abs((y2 - y1) * x0 - (x2 - x1) * y0 + x2 * y1 - y2 * x1)
        dist = num / denom
        if dist > best_dist:
            best_dist = dist
            best = p
    return best


def pick_max_nctx_under_mem_frac(metrics: List[dict], threshold: float = 1.0) -> dict:
    cand = [m for m in metrics if m.get("mem_frac", float("inf")) <= threshold]
    if not cand:
        return None
    return max(cand, key=lambda r: (r["n_ctx"], r["n_gpu_layers"]))


def pick_max_layers_under_mem_frac(metrics: List[dict], threshold: float = 1.0) -> dict:
    cand = [m for m in metrics if m.get("mem_frac", float("inf")) <= threshold]
    if not cand:
        return None
    return max(cand, key=lambda r: (r["n_gpu_layers"], r["n_ctx"]))


def pick_max_efficiency(metrics: List[dict], exclude_zero: bool = False) -> dict:
    best = None
    best_eff = -1.0
    for m in metrics:
        tot = int(m.get("total_mem_needed", 0))
        if tot == 0:
            if exclude_zero:
                continue
            eff = float("inf")
        else:
            eff = float(m["n_ctx"]) / float(tot)
        if eff > best_eff:
            best_eff = eff
            best = m
    return best


def pick_on_frontier(frontier: List[dict], mode: str = "knee") -> dict:
    if not frontier:
        return None
    if mode == "knee":
        return knee_on_frontier(frontier)
    if mode == "max_layers":
        return max(frontier, key=lambda r: r["n_gpu_layers"])
    if mode == "max_nctx":
        return max(frontier, key=lambda r: r["n_ctx"])
    return frontier[0]


def pick_kneed(metrics: List[dict]) -> dict:
    """Use the `kneed` KneeLocator if available; fallback to geometric knee on Pareto frontier."""
    if not metrics:
        return None
    try:
        from kneed import KneeLocator  # optional dependency
    except Exception:
        return knee_on_frontier(pareto_front(metrics))

    # sort by mem_frac ascending
    ms = sorted(metrics, key=lambda m: m.get("mem_frac", float("inf")))
    x = [float(m.get("mem_frac", 0.0)) for m in ms]
    y = [float(m.get("n_gpu_layers", 0)) for m in ms]
    # try to detect knee; direction depends on monotonicity of y
    try:
        # attempt both curve/direction combos to be robust
        for curve in ("convex", "concave"):
            for direction in ("increasing", "decreasing"):
                try:
                    kl = KneeLocator(x, y, curve=curve, direction=direction)
                    knee_y = getattr(kl, "knee_y", None)
                    knee_x = getattr(kl, "knee", None)
                    if knee_y is not None:
                        # pick closest by n_gpu_layers
                        return min(ms, key=lambda m: abs(m.get("n_gpu_layers", 0) - knee_y))
                    if knee_x is not None:
                        return min(ms, key=lambda m: abs(m.get("mem_frac", 0.0) - knee_x))
                except Exception:
                    continue
    except Exception:
        pass
    # fallback
    return knee_on_frontier(pareto_front(metrics))


def simple_kmeans(points: np.ndarray, k: int = 3, n_iter: int = 100, seed: int = 0):
    rng = random.Random(seed)
    n, d = points.shape
    if n == 0:
        return np.array([]), np.array([])
    # choose k unique seeds
    indices = list(range(n))
    rng.shuffle(indices)
    centers = points[indices[:min(k, n)], :].astype(float)
    labels = np.zeros(n, dtype=int)
    for _ in range(n_iter):
        # assign
        dists = np.sqrt(((points[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2))
        new_labels = dists.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        # update
        for j in range(centers.shape[0]):
            members = points[labels == j]
            if len(members) > 0:
                centers[j] = members.mean(axis=0)
    return labels, centers


def pick_cluster_preferring_layers(metrics: List[dict], k: int = 3, mem_threshold: float = 1.0) -> dict:
    """Cluster candidates and pick cluster with avg mem_frac <= threshold and highest avg n_gpu_layers."""
    if not metrics:
        return None
    arr = []
    for m in metrics:
        arr.append((m.get("mem_frac", float("inf")), float(m.get("n_ctx", 0)), float(m.get("kv_sum", 0)), float(m.get("n_gpu_layers", 0))))
    pts = np.array(arr)
    # normalize each column
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    ranges = np.where(maxs - mins == 0, 1.0, maxs - mins)
    norm = (pts - mins) / ranges
    labels, centers = simple_kmeans(norm, k=k)
    if labels.size == 0:
        return None
    best_cluster = None
    best_layers = -1
    for cl in range(centers.shape[0]):
        members_idx = np.where(labels == cl)[0]
        if len(members_idx) == 0:
            continue
        mem_avg = float(np.mean(pts[members_idx, 0]))
        layers_avg = float(np.mean(pts[members_idx, 3]))
        if mem_avg <= mem_threshold and layers_avg > best_layers:
            best_layers = layers_avg
            best_cluster = cl
    if best_cluster is None:
        # relax threshold: pick cluster with max layers_avg
        best_cluster = max(range(centers.shape[0]), key=lambda cl: float(np.mean(pts[np.where(labels == cl)[0], 3])) if len(np.where(labels == cl)[0])>0 else -1)
    members_idx = np.where(labels == best_cluster)[0]
    # pick member nearest to cluster center in normalized space
    center = centers[best_cluster]
    mem = norm[members_idx]
    dists = np.sqrt(((mem - center[None, :]) ** 2).sum(axis=1))
    pick_idx = members_idx[int(dists.argmin())]
    return metrics[int(pick_idx)]


def pick_max_layers_with_ctx_drop(metrics: List[dict], max_drop: float = 0.1) -> dict:
    """Pick candidate with max layers while allowing up to `max_drop` fractional loss in n_ctx relative to best-fitting candidate."""
    viable = [m for m in metrics if m.get("mem_frac", float("inf")) <= 1.0]
    if not viable:
        return None
    max_nctx = max(m.get("n_ctx", 0) for m in viable)
    threshold = (1.0 - float(max_drop)) * float(max_nctx)
    cand = [m for m in viable if m.get("n_ctx", 0) >= threshold]
    if not cand:
        return max(viable, key=lambda r: (r["n_gpu_layers"], r["n_ctx"]))
    return max(cand, key=lambda r: (r["n_gpu_layers"], r["n_ctx"]))


def pick_eps_dominance(metrics: List[dict], eps: float = 0.05) -> dict:
    """Pick candidate that is not epsilon-dominated and has high n_gpu_layers.
    Epsilon-dominance: q eps-dominates p if q.mem_frac <= p.mem_frac*(1+eps) and q.n_ctx >= p.n_ctx*(1-eps).
    """
    if not metrics:
        return None
    best = None
    best_layers = -1
    for p in metrics:
        dominated = False
        for q in metrics:
            if q is p:
                continue
            if (q["mem_frac"] <= p["mem_frac"] * (1.0 + eps)) and (q["n_ctx"] >= p["n_ctx"] * (1.0 - eps)) and (q["n_gpu_layers"] >= p["n_gpu_layers"]):
                # q is at least as good in our epsilon sense and no worse in layers
                if q["n_gpu_layers"] > p["n_gpu_layers"] or q["mem_frac"] < p["mem_frac"] or q["n_ctx"] > p["n_ctx"]:
                    dominated = True
                    break
        if not dominated and p["n_gpu_layers"] > best_layers:
            best_layers = p["n_gpu_layers"]
            best = p
    return best

def main():
    if len(sys.argv) < 2:
        print("Usage: plot_fit_candidates.py <model_key> [json_path] [out_png_base]")
        sys.exit(2)
    model_key = sys.argv[1]
    
    # Try importing lea_paths, fallback to manual path if run standalone
    try:
        from coreenrich.lea_paths import get_model_fit_cache_path
        default_json = get_model_fit_cache_path()
    except ImportError:
        default_json = Path.home() / ".coreenrich" / "model_fit.json"

    json_path = Path(sys.argv[2]) if len(sys.argv) > 2 else default_json
    out_png_arg = Path(sys.argv[3]) if len(sys.argv) > 3 else Path.cwd() / "fit_candidates_plot.png"

    if not json_path.exists():
        print(f"JSON file not found: {json_path}")
        sys.exit(1)

    data = json.loads(json_path.read_text(encoding="utf-8"))
    if model_key not in data:
        print(f"Model key not found in cache: {model_key}")
        print("Available keys:", list(data.keys())[:20])
        sys.exit(1)

    entry = data[model_key]
    candidates = entry.get("candidates", [])

    rows_nctx = []
    rows_kv = []
    for c in candidates:
        g = c.get("n_gpu_layers")
        n = c.get("n_ctx") if c.get("n_ctx") is not None else c.get("n_ctx_max_raw")
        per_dev = c.get("per_device", []) or []
        kv_sum = sum(int(d.get("kv_per_token") or 0) for d in per_dev) if per_dev else None
        if g is None:
            continue
        if n is not None:
            rows_nctx.append((int(g), int(n)))
        if kv_sum is not None:
            rows_kv.append((int(g), int(kv_sum)))

    if not rows_nctx and not rows_kv:
        print("No candidates found to plot")
        sys.exit(1)

    rows_nctx.sort(key=lambda x: x[0])
    layers_nctx = [r[0] for r in rows_nctx]
    nctx_vals = [r[1] for r in rows_nctx]

    rows_kv.sort(key=lambda x: x[0])
    layers_kv = [r[0] for r in rows_kv]
    kv_vals = [r[1] for r in rows_kv]

    chosen_layers = entry.get("n_gpu_layers")
    chosen_nctx = entry.get("n_ctx")
    chosen_kv = None
    if chosen_layers is not None:
        for c in candidates:
            try:
                if int(c.get("n_gpu_layers", -999)) == int(chosen_layers):
                    p = c.get("per_device", []) or []
                    chosen_kv = sum(int(d.get("kv_per_token") or 0) for d in p) if p else None
                    break
            except Exception:
                continue

    # Compute memory fractions (using kv_per_token) and find Pareto knee tradeoff
    devices = entry.get("devices", []) or []
    metrics = []
    for i, c in enumerate(candidates):
        try:
            m = compute_candidate_mem_fraction(c, devices)
        except Exception:
            continue
        per_dev_stats = m.get("per_device", []) or []
        total_mem_needed = sum(int(pd.get("mem_needed", 0)) for pd in per_dev_stats)
        total_available = sum(int(pd.get("available", 0)) for pd in per_dev_stats)
        nctx_i = int(m.get("n_ctx", 0))
        metrics.append({
            "idx": i,
            "n_gpu_layers": int(c.get("n_gpu_layers", -1)),
            "n_ctx": nctx_i,
            "mem_frac": float(m.get("mem_frac", float("inf"))),
            "kv_sum": int(m.get("kv_sum", 0)),
            "per_device": per_dev_stats,
            "total_mem_needed": int(total_mem_needed),
            "total_available": int(total_available),
            "efficiency": float(nctx_i) / float(total_mem_needed) if total_mem_needed > 0 else float("inf"),
        })

    frontier = pareto_front(metrics) if metrics else []
    trade = knee_on_frontier(frontier) if frontier else None
    if trade is not None:
        trade_layers = trade["n_gpu_layers"]
        trade_nctx = trade["n_ctx"]
        trade_mem_frac = trade["mem_frac"]
        trade_kv = trade.get("kv_sum")
        print(f"Pareto-knee tradeoff pick: layers={trade_layers}, n_ctx={trade_nctx}, mem_frac={trade_mem_frac:.3f}, kv_sum={trade_kv}")
    else:
        trade_layers = trade_nctx = trade_mem_frac = trade_kv = None
    # additional selection strategies
    pick_cache = None
    if chosen_layers is not None:
        pick_cache = next((m for m in metrics if int(m.get("n_gpu_layers", -999)) == int(chosen_layers)), None)

    pick_nctx_under_mem = pick_max_nctx_under_mem_frac(metrics, threshold=1.0)
    pick_layers_under_mem = pick_max_layers_under_mem_frac(metrics, threshold=1.0)
    pick_eff_all = pick_max_efficiency(metrics, exclude_zero=False)
    pick_eff_nonzero = pick_max_efficiency(metrics, exclude_zero=True)
    frontier_max_layers = pick_on_frontier(frontier, mode="max_layers")
    frontier_max_nctx = pick_on_frontier(frontier, mode="max_nctx")
    pick_kneed_res = pick_kneed(metrics)
    pick_cluster = pick_cluster_preferring_layers(metrics, k=3, mem_threshold=1.0)
    pick_layer_drop = pick_max_layers_with_ctx_drop(metrics, max_drop=0.10)
    pick_eps_dom = pick_eps_dominance(metrics, eps=0.05)

    # Print summary
    def _summ(m):
        if not m:
            return "None"
        return f"layers={m['n_gpu_layers']}, n_ctx={m['n_ctx']}, mem_frac={m['mem_frac']:.3f}, kv_sum={m.get('kv_sum')}, total_mem={m.get('total_mem_needed')}"

    print("Selection summaries:")
    print(" - cache chosen:", _summ(pick_cache))
    print(" - pareto_knee:", _summ(trade))
    print(" - max_nctx_under_mem:", _summ(pick_nctx_under_mem))
    print(" - max_layers_under_mem:", _summ(pick_layers_under_mem))
    print(" - max_efficiency (allow zero):", _summ(pick_eff_all))
    print(" - max_efficiency (exclude zero):", _summ(pick_eff_nonzero))
    print(" - frontier_max_layers:", _summ(frontier_max_layers))
    print(" - frontier_max_nctx:", _summ(frontier_max_nctx))
    print(" - kneed_pick:", _summ(pick_kneed_res))
    print(" - cluster_pref_layers:", _summ(pick_cluster))
    print(" - max_layers_with_ctx_drop:", _summ(pick_layer_drop))
    print(" - eps_dominance_pick:", _summ(pick_eps_dom))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("matplotlib import failed:", e)
        raise

    out_png_arg.parent.mkdir(parents=True, exist_ok=True)
    out_nctx = out_png_arg.parent / (out_png_arg.stem + "_nctx.png")
    out_kv = out_png_arg.parent / (out_png_arg.stem + "_kv.png")
    out_nctx_multi = out_png_arg.parent / (out_png_arg.stem + "_multi_nctx.png")
    out_kv_multi = out_png_arg.parent / (out_png_arg.stem + "_multi_kv.png")

    if rows_nctx:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(layers_nctx, nctx_vals, marker='o', linestyle='-')
        ax.set_xlabel("n_gpu_layers")
        ax.set_ylabel("n_ctx")
        ax.set_title(f"n_gpu_layers vs n_ctx — {model_key}")
        ax.grid(True, which='both', ls='--', lw=0.5)
        ax.set_yscale('log')
        # annotate multiple selection picks
        picks = [
            ("cache", pick_cache, "*", "red"),
            ("pareto_knee", trade, "D", "green"),
            ("kneed", pick_kneed_res, "<", "lime"),
            ("max_nctx_under_mem", pick_nctx_under_mem, "X", "purple"),
            ("max_layers_under_mem", pick_layers_under_mem, "s", "orange"),
            ("max_eff_allow_zero", pick_eff_all, "^", "blue"),
            ("max_eff_nonzero", pick_eff_nonzero, "v", "cyan"),
            ("cluster_pref_layers", pick_cluster, ">", "brown"),
            ("max_layers_ctx_drop", pick_layer_drop, "p", "gold"),
            ("eps_dom", pick_eps_dom, "H", "teal"),
            ("frontier_max_layers", frontier_max_layers, "P", "magenta"),
            ("frontier_max_nctx", frontier_max_nctx, "o", "black"),
        ]

        def _mark(ax, m, marker, color, label, y_key="n_ctx"):
            if not m:
                return
            try:
                x = int(m["n_gpu_layers"])
                y = int(m[y_key])
            except Exception:
                return
            ax.plot([x], [y], marker=marker, markersize=10, color=color, label=label, linestyle="None")
            ann = f"{label}\nctx={m['n_ctx']}\nmem_frac={m['mem_frac']:.2f}"
            ax.annotate(ann, xy=(x, y), xytext=(6, 6), textcoords='offset points', fontsize=7, color=color)

        for label, m, marker, color in picks:
            _mark(ax, m, marker, color, label)

        ax.legend(loc='best', fontsize=8)
        fig.tight_layout()
        fig.savefig(out_nctx)
        fig.savefig(out_nctx_multi)
        print(f"Wrote n_ctx plot to: {out_nctx} and {out_nctx_multi}")

    if rows_kv:
        fig2, ax2 = plt.subplots(figsize=(9, 5))
        ax2.plot(layers_kv, kv_vals, marker='o', linestyle='-')
        ax2.set_xlabel("n_gpu_layers")
        ax2.set_ylabel("kv_per_token (bytes)")
        ax2.set_title(f"n_gpu_layers vs kv_per_token — {model_key}")
        ax2.grid(True, which='both', ls='--', lw=0.5)
        ax2.set_yscale('log')
        # annotate picks on kv plot (y_key = kv_sum)
        for label, m, marker, color in [
            ("cache", pick_cache, "*", "red"),
            ("pareto_knee", trade, "D", "green"),
            ("max_nctx_under_mem", pick_nctx_under_mem, "X", "purple"),
            ("max_layers_under_mem", pick_layers_under_mem, "s", "orange"),
            ("max_eff_allow_zero", pick_eff_all, "^", "blue"),
            ("max_eff_nonzero", pick_eff_nonzero, "v", "cyan"),
            ("frontier_max_layers", frontier_max_layers, "P", "magenta"),
            ("frontier_max_nctx", frontier_max_nctx, "o", "black"),
        ]:
            if not m:
                continue
            try:
                x = int(m["n_gpu_layers"])
                y = int(m.get("kv_sum") or 0)
            except Exception:
                continue
            ax2.plot([x], [y], marker=marker, markersize=10, color=color, label=label, linestyle="None")
            ax2.annotate(f"{label}\nkv={y}\nmem_frac={m['mem_frac']:.2f}", xy=(x, y), xytext=(6, 6), textcoords='offset points', fontsize=7, color=color)
        ax2.legend(loc='best', fontsize=8)
        fig2.tight_layout()
        fig2.savefig(out_kv)
        fig2.savefig(out_kv_multi)
        print(f"Wrote kv_per_token plot to: {out_kv} and {out_kv_multi}")

    # 3D scatter: n_gpu_layers (x), n_ctx (y), kv_sum (z), color by mem_frac
    out_3d = out_png_arg.parent / (out_png_arg.stem + "_3d.png")
    try:
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
        fig3 = plt.figure(figsize=(9, 6))
        ax3 = fig3.add_subplot(111, projection='3d')
        xs = [m['n_gpu_layers'] for m in metrics]
        ys = [m['n_ctx'] for m in metrics]
        zs = [m.get('kv_sum', 0) for m in metrics]
        cs = [m.get('mem_frac', float('inf')) for m in metrics]
        sc = ax3.scatter(xs, ys, zs, c=cs, cmap='viridis', s=40)
        cbar = fig3.colorbar(sc, ax=ax3, shrink=0.6)
        cbar.set_label('mem_frac')
        ax3.set_xlabel('n_gpu_layers')
        ax3.set_ylabel('n_ctx')
        ax3.set_zlabel('kv_sum')
        ax3.set_title(f'3D: layers / n_ctx / kv — {model_key}')
        # annotate picks
        for label, m, marker, color in [
            ("cache", pick_cache, "*", "red"),
            ("pareto_knee", trade, "D", "green"),
            ("kneed", pick_kneed_res, "<", "lime"),
            ("cluster_pref_layers", pick_cluster, ">", "brown"),
            ("max_layers_ctx_drop", pick_layer_drop, "p", "gold"),
        ]:
            if not m:
                continue
            try:
                x = int(m['n_gpu_layers'])
                y = int(m['n_ctx'])
                z = int(m.get('kv_sum') or 0)
            except Exception:
                continue
            ax3.scatter([x], [y], [z], marker=marker, color=color, s=120)
            ax3.text(x, y, z, f"{label}\nL={x}\nctx={y}", color=color, fontsize=7)
        fig3.tight_layout()
        fig3.savefig(out_3d)
        print(f"Wrote 3D plot to: {out_3d}")
    except Exception as e:
        print("Failed to create 3D plot:", e)

if __name__ == '__main__':
    main()
