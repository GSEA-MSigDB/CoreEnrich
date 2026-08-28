import sys
from pathlib import Path
src = Path(__file__).resolve().parents[1] / "src"
if str(src) not in sys.path:
    sys.path.insert(0, str(src))
from coreenrich import llama_fit

# Embedded metadata (from test runner)
model_meta = {
    "n_layers": 64,
    "n_embd": 5120,
    "n_ctx_train": 262144,
    "n_params": 26895998464,
    "model_size": 17601570816,
    "metadata": {
        "general.name": "Qwen3.6-27B",
        "general.architecture": "qwen35",
        "general.size_label": "27B",
        "num_heads": 24,
        "num_kv_heads": 4,
        "key_length": 256,
    },
}
L = int(model_meta.get('n_layers', 0) or 0)
total = int(model_meta.get('model_size', 0) or 0)
per_layer = [int(total // L)] * L if L and total else None

print('Estimating fit...')
res = llama_fit.estimate_fit_for_model('dummy-path.gguf', model_meta=model_meta, per_layer_bytes_override=per_layer)
print(res)

if "--write-cache" in sys.argv:
    key = 'unsloth/Qwen3.6-27B-GGUF'
    llama_fit.set_cached_fit_for_model(key, res)
    print('Saved cache entry for key:', key)
    print('Cache path:', llama_fit.default_user_fit_cache_path())
else:
    print('Skipping user cache write (pass --write-cache to persist).')
