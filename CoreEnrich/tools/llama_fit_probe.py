#!/usr/bin/env python3
"""
Simple test runner to print llama_fit detection and estimation results.
Usage: python tools/llama_fit_probe.py [MODEL_PATH]
If no MODEL_PATH is given, this searches `model_cache/` for the first *.gguf file.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import argparse
import atexit
from datetime import datetime

# Ensure src/ is importable
repo_root = Path(__file__).resolve().parents[1]
src = repo_root / "src"
if str(src) not in sys.path:
    sys.path.insert(0, str(src))

from coreenrich import llama_fit

# Embedded, hardcoded model metadata for deterministic testing.
# These values were pulled once and are intentionally baked into
# this test runner. No fallback parsing or generation will be used.
HARD_CODED_MODEL_META = {
    r"E:\\Documents\\GitHub\\CoreEnrich\\model_cache\\models--unsloth--Qwen3.6-27B-GGUF\\snapshots\\82d411acf4a06cfb8d9b073a5211bf410bfc29bf\\Qwen3.6-27B-UD-Q4_K_XL.gguf": {
        "model_meta": {
            "n_layers": 64,
            "n_embd": 5120,
            "n_ctx_train": 262144,
            "n_params": 26895998464,
            "model_size": 17601570816,
            "metadata": {
                "general.name": "Qwen3.6-27B",
                "general.architecture": "qwen35",
                "general.size_label": "27B",
                # KV head information to help fit estimator detect GQA-style layouts
                # `num_heads` and `num_kv_heads` allow the estimator to compute
                # the KV feature size as (num_kv_heads * (n_embd / num_heads)).
                "num_heads": 24,
                "num_kv_heads": 4,
                "key_length": 256,
            },
        },
        # per_layer_bytes is computed below so the estimator will not
        # attempt to parse the GGUF tensors (no fallbacks).
        "per_layer_bytes": None,
    },
}

# Also make entries available by filename for convenience
for _pk in list(HARD_CODED_MODEL_META.keys()):
    try:
        _fname = Path(_pk).name
        if _fname not in HARD_CODED_MODEL_META:
            HARD_CODED_MODEL_META[_fname] = HARD_CODED_MODEL_META[_pk]
    except Exception:
        pass

# Compute a uniform per-layer bytes vector once so the estimator uses
# these exact values and does not call _parse_gguf_tensors.
for k, v in list(HARD_CODED_MODEL_META.items()):
    mm = v.get("model_meta") or {}
    L = int(mm.get("n_layers", 0) or 0)
    total = int(mm.get("model_size", 0) or 0)
    if L > 0 and total > 0:
        avg = int(total // L)
        v["per_layer_bytes"] = [int(avg)] * L
    else:
        v["per_layer_bytes"] = None


def find_model_arg(cli_model: str | None = None) -> Path | None:
    # If a CLI model path was provided, prefer and validate it.
    if cli_model:
        p = Path(cli_model)
        if p.exists():
            return p
        print(f"Provided model path does not exist: {p}")
        return None

    # Prefer the embedded Qwen mapping if available and present on disk.
    qwen_key = None
    for k, v in HARD_CODED_MODEL_META.items():
        try:
            mm = v.get("model_meta", {})
            name = str(mm.get("metadata", {}).get("general.name", "")).lower()
            if "qwen" in name or "qwen" in str(k).lower():
                qwen_key = k
                break
        except Exception:
            continue

    if qwen_key:
        p = Path(qwen_key)
        if p.exists():
            return p
        print(f"Preferred Qwen path from embedded metadata not found: {p}")

    # search known model_cache location (fallback)
    cand = repo_root / "model_cache"
    if cand.exists():
        # if we have a qwen filename, prefer that file if present
        if qwen_key:
            qfname = Path(qwen_key).name
            for f in cand.rglob("*.gguf"):
                if f.name == qfname:
                    return f
        for f in cand.rglob("*.gguf"):
            return f
    return None


def main():
    parser = argparse.ArgumentParser(prog="test_llama_fit.py", description="Run llama_fit estimates using embedded model metadata (dry-run writes).")
    parser.add_argument("model", nargs="?", help="path to GGUF model file (optional)")
    parser.add_argument("--write-cache", action="store_true", help="Write the estimate to the real model fit cache (disabled by default)")
    parser.add_argument("--cache-path", type=str, default=None, help="Optional custom cache path to save estimate instead of the real cache")
    args = parser.parse_args()

    # Open a run-local log file next to the test script and tee stdout/stderr
    log_path = Path(__file__).resolve().parent / "llama_fit_test.log"
    try:
        _log_fh = open(log_path, "a", encoding="utf-8")
        _log_fh.write(f"\n\n=== llama_fit_test run: {datetime.now().isoformat()} ===\n")

        class _Tee:
            def __init__(self, *streams):
                self.streams = streams

            def write(self, s):
                for st in self.streams:
                    try:
                        st.write(s)
                    except Exception:
                        pass

            def flush(self):
                for st in self.streams:
                    try:
                        st.flush()
                    except Exception:
                        pass

        _orig_stdout = sys.stdout
        _orig_stderr = sys.stderr
        sys.stdout = _Tee(_orig_stdout, _log_fh)
        sys.stderr = _Tee(_orig_stderr, _log_fh)

        def _cleanup_log():
            try:
                sys.stdout = _orig_stdout
            except Exception:
                pass
            try:
                sys.stderr = _orig_stderr
            except Exception:
                pass
            try:
                _log_fh.flush()
                _log_fh.close()
            except Exception:
                pass

        atexit.register(_cleanup_log)
    except Exception as _e:
        print(f"Warning: could not open log file {log_path}: {_e}")

    model_path = find_model_arg(args.model)
    if model_path is None:
        # Allow running the test without an actual GGUF file by falling back
        # to one of the embedded hardcoded metadata entries.
        print("No model file found; falling back to embedded hardcoded metadata (no .gguf required).")
        # Prefer a Qwen entry when present, otherwise pick the first embedded entry
        model_key_abs = None
        for k, v in HARD_CODED_MODEL_META.items():
            try:
                mm = v.get("model_meta", {})
                name = str(mm.get("metadata", {}).get("general.name", "")).lower()
                if "qwen" in name or "qwen" in str(k).lower():
                    model_key_abs = k
                    break
            except Exception:
                continue
        if model_key_abs is None:
            try:
                model_key_abs = next(iter(HARD_CODED_MODEL_META.keys()))
            except StopIteration:
                print("No embedded model metadata available. Aborting.")
                sys.exit(2)

        model_path = str(model_key_abs)
    else:
        model_path = str(model_path)

    print("Model path:", model_path)

    # Show low-level probes
    try:
        vulkan = []
        try:
            vulkan = llama_fit._get_device_heaps()
        except Exception as e:
            vulkan = {"error": str(e)}
        print("Vulkan devices:")
        print(json.dumps(vulkan, indent=2, default=str))
    except Exception as e:
        print("Vulkan probe failed:", e)

    try:
        metal = []
        try:
            metal = llama_fit._get_device_heaps()
        except Exception as e:
            metal = {"error": str(e)}
        print("Metal devices:")
        print(json.dumps(metal, indent=2, default=str))
    except Exception as e:
        print("Metal probe failed:", e)

    try:
        vram = llama_fit._get_system_vram_bytes()
        print("Detected system VRAM bytes:", vram)
    except Exception as e:
        print("_get_system_vram_bytes() failed:", e)

    # Use the embedded hardcoded metadata only — no fallbacks.
    model_key_abs = str(model_path)
    model_key_name = Path(model_path).name
    hard_entry = HARD_CODED_MODEL_META.get(model_key_abs) or HARD_CODED_MODEL_META.get(model_key_name)
    if not hard_entry:
        print("No embedded hardcoded metadata available for this model. Aborting (no fallbacks).")
        sys.exit(3)

    print("Using embedded hardcoded metadata")
    mm = hard_entry.get("model_meta")
    pl = hard_entry.get("per_layer_bytes")
    try:
        print("\nRunning estimate_fit_for_model() with embedded metadata ...")
        est = llama_fit.estimate_fit_for_model(model_path, model_meta=mm, per_layer_bytes_override=pl)
        print(json.dumps(est, indent=2, default=str))
    except Exception as e:
        print("estimate_fit_for_model() failed:", e)

    # By default do not write to the user's real cache. Explicitly opt-in with
    # `--write-cache` or provide `--cache-path` to save to a custom location.
    try:
        if args.write_cache:
            key = Path(model_path).name
            llama_fit.set_cached_fit_for_model(key, est)
            print("Saved embedded estimate to cache for key:", key)
        elif args.cache_path:
            try:
                key = Path(model_path).name
                out = {key: est}
                Path(args.cache_path).parent.mkdir(parents=True, exist_ok=True)
                Path(args.cache_path).write_text(json.dumps(out, indent=2, default=str))
                print("Saved embedded estimate to custom cache path:", args.cache_path)
            except Exception as e:
                print("Failed to save estimate to custom cache path:", e)
        else:
            print("Dry-run: not writing to model fit cache (use --write-cache to allow writing).")
    except Exception as e:
        print("Cache save handling failed:", e)


if __name__ == '__main__':
    main()
