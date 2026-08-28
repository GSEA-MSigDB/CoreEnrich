import sys
from pathlib import Path

src = Path(__file__).resolve().parents[1] / "src"
if str(src) not in sys.path:
    sys.path.insert(0, str(src))
from coreenrich import llama_fit

print("Testing fallback for missing GGUF...")
res = llama_fit.estimate_fit_for_model("nonexistent-model-file.gguf")
print("Result:", res)

if "--write-cache" in sys.argv:
    llama_fit.set_cached_fit_for_model("test/repo-missing-gguf", res)
    print("Saved cache to", llama_fit.default_user_fit_cache_path())
else:
    print("Skipping user cache write (pass --write-cache to persist).")
