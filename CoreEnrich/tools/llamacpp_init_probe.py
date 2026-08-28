from pathlib import Path
import sys, traceback
src = Path(__file__).resolve().parents[1] / "src"
if str(src) not in sys.path:
    sys.path.insert(0, str(src))
from coreenrich import runtime
p = r'E:\Documents\GitHub\CoreEnrich\model_cache\models--unsloth--Qwen3.6-27B-GGUF\snapshots\82d411acf4a06cfb8d9b073a5211bf410bfc29bf\Qwen3.6-27B-UD-Q4_K_XL.gguf'
try:
    client, is_llamacpp, model = runtime.initialize_client('qwen3.6-27b', pre_downloaded_model_path=p)
    print('Initialized:', is_llamacpp, model)
    try:
        print('client._current_fit =', getattr(client, '_current_fit', None))
    except Exception:
        pass
except Exception:
    traceback.print_exc()
