import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coreenrich import llama_fit

print('Testing fallback for missing GGUF...')
res = llama_fit.estimate_fit_for_model('nonexistent-model-file.gguf')
print('Result:', res)

# Also test saving to cache under a sample key
llama_fit.set_cached_fit_for_model('test/repo-missing-gguf', res)
print('Saved cache to', llama_fit.default_user_fit_cache_path())
