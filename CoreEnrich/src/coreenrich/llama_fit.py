"""Utilities to compute, parse and cache llama.cpp "fit" parameters."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import psutil
from gguf import GGUFReader
from gguf.constants import GGML_QUANT_SIZES
from sklearn.cluster import KMeans
from coreenrich.lea_io import diag
from coreenrich.lea_paths import get_model_fit_cache_path
from coreenrich.model_identity import (
    normalize_immutable_revision,
    normalize_sha256,
    validate_hf_model_repo_id,
)

_DEVICE_HEAP_CACHE: dict[str, list[dict]] = {}

# Heuristic defaults
DEFAULT_MIN_CTX = 512
DEFAULT_SAFETY_MARGIN = 0.06
DEFAULT_OVERHEAD_FRAC = 0.05
DEFAULT_FIXED_OVERHEAD = 100 * 1024 * 1024
DEFAULT_KV_DTYPE_BYTES = 2
GPU_RUNTIME_RESERVE_FRAC = 0.10
GPU_MIN_RUNTIME_RESERVE = 1024 * 1024 * 1024
FIT_POLICY_VERSION = 2
FIT_CACHE_KEY_PREFIX = "artifact:v2:"
MAX_GPU_LOAD_PLANS = 8
CPU_OS_RESERVE_FRAC = 0.15
CPU_MIN_OS_RESERVE = 1536 * 1024 * 1024
CPU_RUNTIME_OVERHEAD_FRAC = 0.30
CPU_MIN_RUNTIME_OVERHEAD = 512 * 1024 * 1024
CPU_CTX_ALIGNMENT = 256

_LAYER_IDX_PATTERN = re.compile(
    r"(\.h\.|\.layers?\.|\.blocks?\.|\.L|layer_|/|\.)(?P<i>\d+)(_|\.|/)")

_SESSION_FIT_CACHE: dict[str, Any] = {}


def _get_system_memory_total_bytes() -> Optional[int]:
    """Installed RAM. Used for the hardware fingerprint, not live fit estimates."""
    try:
        vm = psutil.virtual_memory()
        return getattr(vm, "total", None)
    except Exception:
        return None


def hardware_fit_fingerprint() -> str:
    """Coarse host fingerprint so persisted fit is not reused after hardware changes.

    Uses installed RAM rather than currently available RAM. Available memory
    drops after the model is loaded, which would otherwise invalidate the
    in-process fit cache and hide larger-context candidates.
    """
    mem = _get_system_memory_total_bytes() or 0
    mem_bucket = mem // (256 * 1024 * 1024)
    machine = ""
    try:
        import platform

        machine = platform.machine() or ""
    except Exception:
        machine = ""
    backend = "metal" if sys.platform == "darwin" else "vulkan"
    try:
        devices = (
            _get_metal_device_heaps()
            if backend == "metal"
            else _get_vulkan_device_heaps()
        )
    except Exception:
        devices = []
    normalized_devices = [
        {
            "index": int(device.get("index") or 0),
            "name": str(device.get("name") or ""),
            "size": int(device.get("size") or 0),
            "unified": bool(device.get("unified")),
        }
        for device in devices
        if isinstance(device, dict)
    ]
    device_json = json.dumps(
        normalized_devices, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    device_digest = hashlib.sha256(device_json.encode("utf-8")).hexdigest()[:24]
    sizes = [int(device["size"]) for device in normalized_devices]
    library = os.path.basename(os.environ.get("LLAMA_CPP_LIB", "")).lower() or "auto"
    return (
        f"{FIT_POLICY_VERSION}:{sys.platform}:{machine}:{mem_bucket}:{backend}:"
        f"{library}:{len(sizes)}:{sum(sizes)}:{max(sizes, default=0)}:{device_digest}"
    )


def _fit_fingerprint_matches(entry: dict[str, Any]) -> bool:
    stored = str(entry.get("hardware_fingerprint") or "")
    return bool(stored) and stored == hardware_fit_fingerprint()


def apply_manual_fit_overrides(
    fit_params: dict[str, Any] | None,
    *,
    n_ctx: int | None = None,
    n_gpu_layers: int | None = None,
    model_compute: str | None = None,
) -> dict[str, Any]:
    """Merge advertised CLI compute overrides into a fit plan."""
    fit = dict(fit_params or {})
    compute = (model_compute or "automatic").strip().lower()
    if compute == "cpu_only":
        fit["n_gpu_layers"] = 0
    elif compute == "gpu_only":
        fit["n_gpu_layers"] = int(fit.get("n_gpu_layers") or 0) or 999
    if n_gpu_layers is not None:
        fit["n_gpu_layers"] = int(n_gpu_layers)
    if n_ctx is not None:
        fit["n_ctx"] = int(n_ctx)
    return fit


def default_user_fit_cache_path() -> Path:
    return get_model_fit_cache_path()


def _artifact_identity(
    repo_id: str,
    filename: object,
    revision: object,
    sha256: object,
) -> dict[str, str]:
    repo = validate_hf_model_repo_id(repo_id)
    relative = str(filename or "")
    parts = relative.split("/")
    if (
        not relative
        or "\\" in relative
        or relative.startswith("/")
        or any(part in {"", ".", ".."} for part in parts)
        or not relative.lower().endswith(".gguf")
    ):
        raise ValueError("Fit cache filename must be a relative GGUF path.")
    commit = normalize_immutable_revision(revision)
    digest = normalize_sha256(sha256)
    if commit is None or digest is None:
        raise ValueError("Fit cache requires an immutable revision and SHA-256.")
    return {
        "repo_id": repo,
        "filename": relative,
        "revision": commit,
        "sha256": digest,
    }


def fit_cache_key_for_artifact(
    repo_id: str,
    filename: object,
    revision: object,
    sha256: object,
) -> str:
    """Return a collision-free key for one exact verified GGUF artifact."""
    identity = _artifact_identity(repo_id, filename, revision, sha256)
    return FIT_CACHE_KEY_PREFIX + json.dumps(
        identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )


def _identity_from_fit_cache_key(key: str) -> dict[str, str] | None:
    text = str(key or "")
    if not text.startswith(FIT_CACHE_KEY_PREFIX):
        return None
    try:
        payload = json.loads(text[len(FIT_CACHE_KEY_PREFIX) :])
        if not isinstance(payload, dict):
            return None
        return _artifact_identity(
            payload.get("repo_id"),
            payload.get("filename"),
            payload.get("revision"),
            payload.get("sha256"),
        )
    except (TypeError, ValueError, json.JSONDecodeError):
        return None


def load_model_fit() -> dict[str, Any]:
    p = default_user_fit_cache_path()
    if not p.exists():
        return {}
    try:
        with open(p, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_model_fit(cache: dict[str, Any]) -> None:
    p = default_user_fit_cache_path()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(cache, fh, indent=2)
    except Exception as e:
        diag(f"Failed to save model fit cache {p}: {e}")


def get_cached_fit_for_model(key: str) -> dict[str, Any] | None:
    identity = _identity_from_fit_cache_key(key)
    if identity is None:
        # Repo-only entries from older releases are ambiguous and unsafe to reuse.
        return None
    hit = _SESSION_FIT_CACHE.get(key)
    if isinstance(hit, dict) and hit.get("artifact_identity") == identity:
        # Session-local entries were computed in this process; do not
        # re-check the fingerprint. Available RAM (and thus a fingerprint
        # that used it) changes after the model is loaded.
        return hit
    disk = load_model_fit()
    entry = disk.get(key)
    if (
        not isinstance(entry, dict)
        or entry.get("artifact_identity") != identity
        or not _fit_fingerprint_matches(entry)
    ):
        return None
    _SESSION_FIT_CACHE[key] = entry
    return entry


def set_cached_fit_for_model(key: str, params: dict[str, Any]) -> None:
    identity = _identity_from_fit_cache_key(key)
    if identity is None:
        raise ValueError("Fit cache keys must identify an exact verified artifact.")
    payload = {
        **params,
        "artifact_identity": identity,
        "hardware_fingerprint": hardware_fit_fingerprint(),
    }
    _SESSION_FIT_CACHE[key] = payload
    cache = load_model_fit()
    cache[key] = {**payload}
    save_model_fit(cache)


def clear_cached_fit_for_model(key: str) -> None:
    """Remove one exact artifact profile, or one legacy ambiguous key."""
    _SESSION_FIT_CACHE.pop(key, None)
    cache = load_model_fit()
    if key not in cache:
        return
    del cache[key]
    save_model_fit(cache)


def _get_system_memory_bytes() -> Optional[int]:
    try:
        vm = psutil.virtual_memory()
        return getattr(vm, "available", getattr(vm, "total", None))
    except Exception:
        return None


def _estimate_cpu_n_ctx(
    total_bytes: int, H: int, L: int, C_train: int, min_ctx: int,
    safety_margin: float, overhead_frac: float, fixed_overhead: int, kv_bytes_per_elem: int
) -> int:
    mem_avail = _get_system_memory_bytes()
    if not mem_avail or mem_avail <= 0:
        return int(min(C_train, max(DEFAULT_MIN_CTX, min_ctx)))

    overhead_cpu = max(int(mem_avail * overhead_frac), fixed_overhead)
    os_reserve = max(int(mem_avail * CPU_OS_RESERVE_FRAC), CPU_MIN_OS_RESERVE)
    runtime_overhead = max(
        int(total_bytes * CPU_RUNTIME_OVERHEAD_FRAC), CPU_MIN_RUNTIME_OVERHEAD)

    budget = int(mem_avail * (1.0 - safety_margin)) - \
        overhead_cpu - os_reserve - runtime_overhead
    if budget <= total_bytes:
        return 0

    kv_per_token_cpu = 2 * H * kv_bytes_per_elem * L
    n_ctx = (budget - total_bytes) // kv_per_token_cpu if kv_per_token_cpu > 0 else min(
        C_train, max(DEFAULT_MIN_CTX, min_ctx))

    n_ctx = min(n_ctx, C_train)
    if n_ctx > CPU_CTX_ALIGNMENT:
        n_ctx = (n_ctx // CPU_CTX_ALIGNMENT) * CPU_CTX_ALIGNMENT
    return max(0, n_ctx)


def _get_system_vram_bytes() -> Optional[int]:
    if sys.platform == "darwin":
        heaps = _get_metal_device_heaps()
    else:
        heaps = _get_vulkan_device_heaps()
    return max((d["size"] for d in heaps), default=None) if heaps else None


def _close_gguf_reader(reader) -> None:
    closer = getattr(reader, "close", None)
    if not callable(closer):
        data = getattr(reader, "data", None)
        closer = getattr(data, "close", None)
    if callable(closer):
        try:
            closer()
        except Exception:
            return


def _parse_model_metadata(model_path: str) -> tuple[dict, list[dict]]:
    reader = GGUFReader(model_path)
    try:
        return _gguf_metadata(reader)
    finally:
        _close_gguf_reader(reader)


def _gguf_metadata(reader) -> tuple[dict, list[dict]]:
    def _get_val(key: str, default: int = 0) -> int:
        if key in reader.fields:
            val = reader.fields[key].parts[-1]
            try:
                return int(val[0]) if hasattr(val, '__len__') and not isinstance(val, str) else int(val)
            except (ValueError, TypeError):
                pass
        return default

    def _find_val_by_suffix(suffix: str, default: int = 0) -> int:
        for key in reader.fields:
            if key.endswith(suffix):
                return _get_val(key, default)
        return default

    def _get_metadata_val(v) -> str:
        part = v.parts[-1]
        try:
            val_str = bytes(part).decode("utf8")
            if "\x00" not in val_str:
                return val_str
        except Exception:
            pass
        if hasattr(part, '__len__') and not isinstance(part, str):
            if len(part) > 0:
                return str(part[0])
            return ""
        return str(part)

    meta = {
        "n_layers": _find_val_by_suffix(".block_count"),
        "n_embd": _find_val_by_suffix(".embedding_length"),
        "n_ctx_train": _find_val_by_suffix(".context_length"),
        "metadata": {k: _get_metadata_val(v) for k, v in reader.fields.items()}
    }

    tensors, n_params, model_size = [], 0, 0
    for tensor in reader.tensors:
        elements = math.prod(int(d) for d in tensor.shape)
        n_params += elements

        dtype_enum = tensor.tensor_type
        block_size, type_size = GGML_QUANT_SIZES.get(dtype_enum, (1, 0))
        nbytes = math.ceil(elements / block_size) * type_size
        model_size += nbytes

        tensors.append({
            "name": tensor.name,
            "nbytes": nbytes,
            "shape": list(tensor.shape),
            "dtype": getattr(dtype_enum, "name", str(dtype_enum))
        })

    meta.update({"n_params": n_params, "model_size": model_size})
    return meta, tensors


def _get_vulkan_device_heaps() -> list[dict]:
    cached = _DEVICE_HEAP_CACHE.get("vulkan")
    if cached is not None:
        return cached
    try:
        from vulkan import (
            vkCreateInstance, vkDestroyInstance, vkEnumeratePhysicalDevices,
            vkGetPhysicalDeviceMemoryProperties, vkGetPhysicalDeviceProperties,
            VkApplicationInfo, VkInstanceCreateInfo, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT
        )

        app_info = VkApplicationInfo(
            pApplicationName=b"coreenrich", applicationVersion=1)
        instance = vkCreateInstance(
            VkInstanceCreateInfo(pApplicationInfo=app_info), None)
        devices = []

        for idx, pd in enumerate(vkEnumeratePhysicalDevices(instance)):
            prop = vkGetPhysicalDeviceProperties(pd)
            mem = vkGetPhysicalDeviceMemoryProperties(pd)

            heaps = [(int(mem.memoryHeaps[i].size), hasattr(mem.memoryHeaps[i], 'flags') and (mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT))
                     for i in range(mem.memoryHeapCount)]

            local_heaps = [s for s, is_local in heaps if is_local]
            selected_size = max(local_heaps) if local_heaps else max(
                s for s, _ in heaps)

            devices.append({
                "index": idx,
                "size": selected_size,
                "name": getattr(prop, 'deviceName', None),
                "unified": not bool(local_heaps)
            })

        vkDestroyInstance(instance, None)
        _DEVICE_HEAP_CACHE["vulkan"] = devices
        return devices
    except Exception:
        return []


def _get_metal_device_heaps() -> list[dict]:
    cached = _DEVICE_HEAP_CACHE.get("metal")
    if cached is not None:
        return cached
    try:
        import Metal
        devs = getattr(Metal, "MTLCopyAllDevices", lambda: [
                       Metal.MTLCreateSystemDefaultDevice()])()
        if not devs or not devs[0]:
            devices = []
        else:
            devices = [{
                "index": idx,
                "size": int(d.recommendedMaxWorkingSetSize()),
                "name": getattr(d, "name", getattr(d, "localizedName", "Metal Device")),
                "unified": bool(getattr(d, "hasUnifiedMemory", lambda: False)())
            } for idx, d in enumerate(devs) if hasattr(d, "recommendedMaxWorkingSetSize")]
        _DEVICE_HEAP_CACHE["metal"] = devices
        return devices
    except Exception:
        return []


def _extract_layer_index_from_name(name: str) -> Optional[int]:
    if not name:
        return None
    match = _LAYER_IDX_PATTERN.search(name)
    return int(match.group("i")) if match else None


def _guess_kv_feature_size_from_tensors(tensors: list[dict], d_model: int) -> int:
    from collections import Counter
    kv_sizes = []

    for t in tensors:
        shape = t.get("shape", [])
        if len(shape) < 2:
            continue

        name = t.get("name", "").lower()
        is_kv = any(k in name for k in ("k_proj", "key", ".k.", "_k_",
                    "_wk", "w_k", "v_proj", "value", ".v.", "_v_", "_wv", "w_v"))
        is_qkv = "qkv" in name or "q_k_v" in name or (
            "q" in name and "kv" in name)

        if is_kv and d_model in shape:
            kv_sizes.append(shape[0] if shape[1] == d_model else shape[1])
        elif is_qkv and shape[1] == d_model and shape[0] % 3 == 0:
            kv_sizes.append(shape[0] // 3)

    return Counter(kv_sizes).most_common(1)[0][0] if kv_sizes else d_model


def cpu_layer_count(n_gpu_layers: int, n_layers: int) -> int:
    """Return layers that remain on CPU after GPU offload."""
    gpu_repeating = max(
        0,
        min(int(n_gpu_layers), int(n_layers) + 1) - 1,
    )
    return max(0, int(n_layers) - gpu_repeating)


def _output_layer_bytes(tensors: list[dict]) -> tuple[int, int]:
    """Return ``(GPU allocation, file-backed bytes moved off CPU)``.

    llama.cpp treats the output layer as the first GPU layer. When the GGUF
    ties output weights to ``token_embd.weight``, it duplicates that tensor on
    the GPU while retaining the input embedding on the CPU.
    """
    by_name = {
        str(t.get("name") or "").lower(): int(t.get("nbytes") or 0)
        for t in tensors
    }
    output = by_name.get("output.weight", 0)
    output_norm = by_name.get("output_norm.weight", 0)
    if output:
        return output + output_norm, output + output_norm
    token_embedding = by_name.get("token_embd.weight", 0)
    return token_embedding + output_norm, output_norm


def _gpu_effective_budget(
    device_bytes: int,
    safety_margin: float,
    overhead_frac: float,
    fixed_overhead: int,
) -> int:
    """VRAM available to weights and KV after generation-time reserves."""
    overhead = max(int(device_bytes * overhead_frac), fixed_overhead)
    runtime_reserve = max(
        int(device_bytes * GPU_RUNTIME_RESERVE_FRAC),
        GPU_MIN_RUNTIME_RESERVE,
    )
    return max(
        0,
        int(device_bytes * (1.0 - safety_margin))
        - overhead
        - runtime_reserve,
    )


def clamp_context_to_budget(n_ctx_max, train_ctx: int, min_ctx: int) -> int:
    """Return a viable n_ctx, or 0 when the device cannot meet ``min_ctx``.

    llama.cpp allocates context in 256-token blocks. Report only the largest
    block that stays within the estimated per-device budget.
    """
    if n_ctx_max is None:
        return 0
    try:
        if n_ctx_max == float("inf"):
            n_ctx_max = train_ctx
        n_ctx_max = int(n_ctx_max)
    except (TypeError, ValueError, OverflowError):
        return 0
    if n_ctx_max <= 0 or train_ctx <= 0:
        return 0
    n_ctx = align_context_capacity(min(n_ctx_max, int(train_ctx)))
    if n_ctx < int(min_ctx):
        return 0
    return n_ctx


def align_context_capacity(n_ctx: int) -> int:
    """Round a calculated capacity down to a whole llama.cpp context block."""
    return max(0, int(n_ctx)) // CPU_CTX_ALIGNMENT * CPU_CTX_ALIGNMENT


def align_context_request(n_ctx: int) -> int:
    """Return the actual context allocation llama.cpp will make."""
    value = max(1, int(n_ctx))
    return (
        (value + CPU_CTX_ALIGNMENT - 1) // CPU_CTX_ALIGNMENT
    ) * CPU_CTX_ALIGNMENT


def _cluster_candidates(candidates: list[dict], devices: list[dict], total_bytes: int, kv_feature_size: int, kv_bytes_per_elem: int, overhead_frac: float, safety_margin: float, fixed_overhead_per_dev: int, system_mem: Optional[int], n_layers: int = 0) -> dict:
    metrics_list = []
    for c in candidates:
        if c["n_ctx"] <= 0:
            continue
        max_frac = 0.0
        kv_sum = 0

        for pd in c.get("per_device", []):
            kv_sum += pd["kv_per_token"]
            dev = next(
                (d for d in devices if d["index"] == pd["index"]), devices[0])
            available = max(
                1,
                _gpu_effective_budget(
                    int(dev["size"]),
                    safety_margin,
                    overhead_frac,
                    fixed_overhead_per_dev,
                ),
            )
            frac = (pd["weights"] + pd["kv_per_token"]
                    * c["n_ctx"]) / available
            if frac > max_frac:
                max_frac = frac

        cpu_layers = cpu_layer_count(c["n_gpu_layers"], n_layers)
        if cpu_layers > 0 and system_mem and system_mem > 0:
            cpu_kv = 2 * kv_feature_size * kv_bytes_per_elem * cpu_layers
            overhead_cpu = max(
                int(system_mem * overhead_frac), DEFAULT_FIXED_OVERHEAD)
            os_reserve = max(
                int(system_mem * CPU_OS_RESERVE_FRAC), CPU_MIN_OS_RESERVE)
            available_cpu = max(1, int(system_mem * (1.0 - safety_margin)) - overhead_cpu - os_reserve - max(
                int(c["cpu_weights"] * CPU_RUNTIME_OVERHEAD_FRAC), CPU_MIN_RUNTIME_OVERHEAD))
            frac_cpu = (c["cpu_weights"] + cpu_kv * c["n_ctx"]) / available_cpu
            if frac_cpu > max_frac:
                max_frac = frac_cpu

        metrics_list.append({"candidate": c, "mem_frac": max_frac,
                            "n_ctx": c["n_ctx"], "kv_sum": kv_sum, "n_gpu_layers": c["n_gpu_layers"]})

    if not metrics_list:
        return None

    pts = np.array([[m["mem_frac"], m["n_ctx"], m["kv_sum"],
                   m["n_gpu_layers"]] for m in metrics_list])
    mins, maxs = pts.min(axis=0), pts.max(axis=0)
    norm = (pts - mins) / np.where(maxs - mins == 0, 1.0, maxs - mins)

    k = min(3, len(metrics_list))
    km = KMeans(n_clusters=k, random_state=0, n_init=10)
    labels = km.fit_predict(norm)

    best_cluster, best_layers = None, -1
    for cl in range(k):
        m_idx = np.where(labels == cl)[0]
        if len(m_idx) == 0:
            continue
        mem_avg = np.mean(pts[m_idx, 0])
        layers_avg = np.mean(pts[m_idx, 3])
        if mem_avg <= 1.0 and layers_avg > best_layers:
            best_layers = layers_avg
            best_cluster = cl

    if best_cluster is None:
        best_cluster = int(max(range(k), key=lambda cl: np.mean(
            pts[np.where(labels == cl)[0], 3]) if len(np.where(labels == cl)[0]) > 0 else -1))

    m_idx = np.where(labels == best_cluster)[0]
    dists = np.sqrt(
        ((norm[m_idx] - km.cluster_centers_[best_cluster][None, :]) ** 2).sum(axis=1))
    return metrics_list[m_idx[dists.argmin()]]["candidate"]


def estimate_fit_for_model(
    model_path: str, vram_bytes: Optional[int] = None,
    min_ctx: int = DEFAULT_MIN_CTX, safety_margin: float = DEFAULT_SAFETY_MARGIN,
    overhead_frac: float = DEFAULT_OVERHEAD_FRAC, fixed_overhead: int = DEFAULT_FIXED_OVERHEAD,
    kv_bytes_per_elem: int = DEFAULT_KV_DTYPE_BYTES
) -> dict[str, Any]:

    meta, tensors = _parse_model_metadata(model_path)
    L, d_model = meta.get("n_layers", 0), meta.get("n_embd", 0)
    C_train, total_bytes = meta.get(
        "n_ctx_train", 0), meta.get("model_size", 0)

    if not all([L, d_model, C_train, total_bytes]):
        raise RuntimeError("Insufficient model metadata to estimate fit")

    per_layer_bytes = [0] * L
    for t in tensors:
        idx = _extract_layer_index_from_name(t.get("name"))
        if idx is not None and 0 <= idx < L:
            per_layer_bytes[idx] += t["nbytes"]

    output_gpu_bytes, output_moved_bytes = _output_layer_bytes(tensors)
    kv_feature_size = _guess_kv_feature_size_from_tensors(tensors, d_model)
    vram_bytes = vram_bytes or _get_system_vram_bytes()
    if sys.platform == "darwin":
        devices = _get_metal_device_heaps(
        ) or [{"index": 0, "size": vram_bytes or 0, "name": None}]
    else:
        devices = _get_vulkan_device_heaps(
        ) or [{"index": 0, "size": vram_bytes or 0, "name": None}]

    if not vram_bytes or vram_bytes <= 0:
        n_ctx = _estimate_cpu_n_ctx(
            total_bytes, kv_feature_size, L, C_train, min_ctx,
            safety_margin, overhead_frac, fixed_overhead, kv_bytes_per_elem,
        )
        return {
            "n_gpu_layers": 0,
            "n_ctx": n_ctx,
            "candidates": [{"n_gpu_layers": 0, "n_ctx": n_ctx}],
            "model_meta": meta,
        }

    system_mem = _get_system_memory_bytes()
    num_devs = max(1, len(devices))
    fixed_overhead_per_dev = max(1, fixed_overhead // num_devs)
    candidates = []

    for g in range(L + 1, -1, -1):
        dev_state = [
            {
                "index": d["index"],
                "vram_eff": _gpu_effective_budget(
                    int(d["size"]),
                    safety_margin,
                    overhead_frac,
                    fixed_overhead_per_dev,
                ),
                "weights": 0,
                "layers_assigned": 0,
            }
            for d in devices
        ]

        assign_ok = True
        if g > 0:
            best = max(dev_state, key=lambda s: s["vram_eff"] - s["weights"])
            if best["vram_eff"] - best["weights"] < output_gpu_bytes:
                assign_ok = False
            else:
                best["weights"] += output_gpu_bytes

        gpu_repeating = max(0, min(g, L + 1) - 1)
        for li in range(L - 1, L - gpu_repeating - 1, -1):
            if not assign_ok:
                break
            best = max(dev_state, key=lambda s: s["vram_eff"] - s["weights"])
            if best["vram_eff"] - best["weights"] < per_layer_bytes[li]:
                assign_ok = False
                break
            best["weights"] += per_layer_bytes[li]
            best["layers_assigned"] += 1

        if not assign_ok:
            candidates.append(
                {"n_gpu_layers": g, "n_ctx": 0, "per_device": []})
            continue

        per_dev_limits = []
        for s in dev_state:
            kv_per_tok = 2 * kv_feature_size * \
                kv_bytes_per_elem * s["layers_assigned"]
            n_ctx_dev = (s["vram_eff"] - s["weights"]) // max(1,
                                                              kv_per_tok) if s["layers_assigned"] > 0 else float('inf')
            per_dev_limits.append(
                {"index": s["index"], "weights": s["weights"], "kv_per_token": kv_per_tok, "n_ctx_limit": n_ctx_dev})

        n_ctx_max = min([p["n_ctx_limit"] for p in per_dev_limits if p["n_ctx_limit"] != float(
            'inf')], default=C_train)
        n_ctx_clamped = clamp_context_to_budget(n_ctx_max, C_train, min_ctx)

        gpu_repeating_bytes = sum(
            per_layer_bytes[L - gpu_repeating:]
        ) if gpu_repeating else 0
        cpu_weights = max(
            0,
            total_bytes
            - gpu_repeating_bytes
            - (output_moved_bytes if g > 0 else 0),
        )
        cpu_layers = cpu_layer_count(g, L)
        if cpu_layers > 0:
            cpu_limit = _estimate_cpu_n_ctx(cpu_weights, kv_feature_size, cpu_layers, C_train,
                                            min_ctx, safety_margin, overhead_frac, fixed_overhead, kv_bytes_per_elem)
            n_ctx_clamped = min(
                n_ctx_clamped, cpu_limit) if n_ctx_clamped > 0 else 0

        candidates.append({"n_gpu_layers": g, "n_ctx": n_ctx_clamped,
                          "per_device": per_dev_limits, "cpu_weights": cpu_weights})

    choice = _cluster_candidates(candidates, devices, total_bytes, kv_feature_size,
                                 kv_bytes_per_elem, overhead_frac, safety_margin, fixed_overhead_per_dev, system_mem, n_layers=L)
    if not choice:
        viable = sorted([c for c in candidates if c["n_ctx"] >= min_ctx], key=lambda x: (
            x["n_ctx"], x["n_gpu_layers"]), reverse=True)
        choice = viable[0] if viable else {"n_gpu_layers": 0, "n_ctx": _estimate_cpu_n_ctx(
            total_bytes, kv_feature_size, L, C_train, min_ctx, safety_margin, overhead_frac, fixed_overhead, kv_bytes_per_elem)}

    return {"n_gpu_layers": choice["n_gpu_layers"], "n_ctx": choice["n_ctx"], "model_meta": meta, "devices": devices, "candidates": candidates}


class TemporaryNctxError(RuntimeError):
    pass


def select_fallback_candidate(candidates: list[dict], required_nctx: int, cur_layers: Optional[int] = None, raise_on_insufficient_cpu: bool = False) -> Optional[dict]:
    suitable = [c for c in candidates if c.get("n_ctx", 0) >= required_nctx and (
        cur_layers is None or c.get("n_gpu_layers", 0) < cur_layers)]
    if suitable:
        return max(suitable, key=lambda x: x.get("n_gpu_layers", 0))

    cpu_candidates = [c for c in candidates if c.get("n_gpu_layers") == 0]
    if cpu_candidates:
        cpu_pick = max(cpu_candidates, key=lambda x: x.get("n_ctx", 0))
        if cpu_pick.get("n_ctx", 0) < required_nctx and raise_on_insufficient_cpu:
            raise TemporaryNctxError(
                f"Required prompt size ({required_nctx}) exceeds CPU-only n_ctx")
        return cpu_pick
    return None


def iter_load_candidates(
    fit: dict | None, *, model_compute: str | None = None
) -> list[dict[str, Any]]:
    """Return bounded constructor plans that progressively reduce allocation.

    Candidate ``n_ctx`` values are capacities, not startup targets. Fallbacks
    first halve context at the same layer count, then keep that smaller context
    fixed while reducing layer offload. Exponential layer step-downs avoid
    probing every row in a large fit table. The complete table remains
    available for later prompt-driven context expansion.
    """
    compute = (model_compute or "automatic").strip().lower()
    if not fit:
        if compute == "gpu_only":
            raise TemporaryNctxError(
                "gpu_only was requested but no GPU-backed llama.cpp plan is available."
            )
        return [{"n_gpu_layers": 0, "n_ctx": 0, "fit": True}]

    ordered: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def add(n_gpu_layers, n_ctx) -> None:
        layers = int(n_gpu_layers or 0)
        ctx = int(n_ctx or 0)
        key = (layers, ctx)
        if key in seen:
            return
        if ctx <= 0:
            return
        seen.add(key)
        ordered.append({"n_gpu_layers": layers, "n_ctx": ctx})

    primary_layers = int(fit.get("n_gpu_layers") or 0)
    primary_ctx = int(fit.get("n_ctx") or 0)
    cands = [
        c
        for c in (fit.get("candidates") or [])
        if isinstance(c, dict) and int(c.get("n_ctx") or 0) > 0
    ]

    if primary_ctx <= 0:
        primary_capacity = max(
            (
                int(c.get("n_ctx") or 0)
                for c in cands
                if int(c.get("n_gpu_layers") or 0) == primary_layers
            ),
            default=0,
        )
        primary_ctx = primary_capacity

    add(primary_layers, primary_ctx)
    halved_ctx = (primary_ctx // 2 // CPU_CTX_ALIGNMENT) * CPU_CTX_ALIGNMENT
    fallback_ctx = min(primary_ctx, max(DEFAULT_MIN_CTX, halved_ctx))
    if fallback_ctx < primary_ctx:
        add(primary_layers, fallback_ctx)

    if primary_layers > 0:
        by_layer: dict[int, dict] = {}
        for cand in cands:
            layers = int(cand.get("n_gpu_layers") or 0)
            capacity = int(cand.get("n_ctx") or 0)
            if 0 < layers < primary_layers:
                previous = by_layer.get(layers)
                if previous is None or capacity > int(previous.get("n_ctx") or 0):
                    by_layer[layers] = cand

        remaining_layers = sorted(by_layer, reverse=True)
        drop = 1
        while remaining_layers and len(
            [p for p in ordered if int(p["n_gpu_layers"]) > 0]
        ) < MAX_GPU_LOAD_PLANS:
            target = primary_layers - drop
            choices = [layers for layers in remaining_layers if layers <= target]
            if not choices:
                break
            layers = max(choices)
            add(layers, min(fallback_ctx, int(by_layer[layers]["n_ctx"])))
            remaining_layers.remove(layers)
            drop *= 2

        if remaining_layers and len(
            [p for p in ordered if int(p["n_gpu_layers"]) > 0]
        ) < MAX_GPU_LOAD_PLANS:
            layers = min(remaining_layers)
            add(layers, min(fallback_ctx, int(by_layer[layers]["n_ctx"])))

    if compute != "gpu_only":
        cpu_capacity = max(
            (
                int(c.get("n_ctx") or 0)
                for c in cands
                if int(c.get("n_gpu_layers") or 0) == 0
            ),
            default=primary_ctx,
        )
        if cpu_capacity > 0:
            add(0, min(fallback_ctx, cpu_capacity))
    gpu_plans = [plan for plan in ordered if int(plan.get("n_gpu_layers") or 0) > 0]
    if compute == "gpu_only":
        if not gpu_plans:
            raise TemporaryNctxError(
                "gpu_only was requested but no GPU-backed llama.cpp plan is available."
            )
        return gpu_plans
    return ordered or [{"n_gpu_layers": 0, "n_ctx": 0, "fit": True}]


def compute_and_log_fit_for_model(key: str, model_path: str) -> dict[str, Any]:
    try:
        res = estimate_fit_for_model(model_path)
        # Persistence is deferred until initialize_client has allocated a real
        # llama.cpp context. The estimate alone does not prove loadability.
        return res
    except Exception as e:
        diag(f"Failed to estimate fit for {model_path}: {e}")
        raise
