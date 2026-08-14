# Parse the Leading Edge Analysis of a GSEA Run and perform an LM based analysis of each cluster of leading edge genes

import argparse
import json
import os
import re
import shutil
import time
from pathlib import Path


# Ensure all analysis plotting stays non-interactive/headless.
os.environ.setdefault("MPLBACKEND", "Agg")

from coreenrich.gguf_utils import (
    _model_cache_dir,
    _normalize_gguf_path,
    _path_is_regular_file,
    ensure_model_available,
    get_hf_token,
    remove_cached_model_artifacts,
)

from coreenrich.lea_io import (
    begin_run_log,
    diag,
    log_timestamp,
    str_to_bool,
    transcript,
)

from coreenrich.llama_policy import (
    get_bounded_temperature,
)
import coreenrich.option_specs as option_specs
# Helpers to compute/cache llama.cpp fit parameters when needed
from coreenrich.llama_fit import (
    compute_and_log_fit_for_model,
    get_cached_fit_for_model,
    select_fallback_candidate,
    TemporaryNctxError,
)

# Directly use llama-cpp-python at initialization time instead of local wrappers.
from coreenrich.model_catalog import LLAMACPP_MODELS
from coreenrich.model_catalog import (
    resolve_model_name as resolve_model_name_from_catalog,
)
from coreenrich.promptTemplates import (
    annotation_integration_system_prompt,
    annotation_subcluster_system_prompt,
    generate_cluster_annotation_prompt,
    generate_cluster_prompt,
    generate_individual_cluster_summary_annotation_prompt,
    generate_individual_cluster_summary_prompt,
    generate_lera_cluster_prompt,
    generate_overall_themes_prompt,
    generate_self_assessment_prompt,
    self_assess_system_prompt,
    summary_system_prompt,
    system_prompt,
    themes_system_prompt,
)
from coreenrich.response_utils import extract_response_text, process_model_response
from coreenrich.reportFormat import generate_report

_LAST_RUN_SAVE_MODEL_TO_CACHE = True
_LAST_RUN_MODEL = ""


def initialize_client(
    model: str,
    api_key: str = "",
    pre_downloaded_model_path: str | None = None,
    fit_params: dict | None = None,
) -> tuple:
    """
    Initialize the client based on the model type.

    Args:
        model (str): The model name (e.g., 'phi4' or OpenAI model name).
        api_key (str): API key for OpenAI models (if applicable).

    Returns:
        tuple: A tuple containing (client, is_llamacpp, model_name).
    """
    model = resolve_model_name_from_catalog(model)


    class _LlamaProxy:
        """Thin mutable proxy around a `llama_cpp.Llama` instance.

        Purpose: allow recreating the underlying binding with different
        fit params at runtime (used for step-down OOM recovery) while
        keeping a stable object reference for callers.
        """

        def __init__(self, model_path: str, llm, repo_id: str | None = None, current_fit: dict | None = None):
            self._llm = llm
            self.model_path = model_path
            self.repo_id = repo_id
            self._current_fit = current_fit or {}

        def recreate(self, n_gpu_layers: int | None = None, n_ctx: int | None = None, n_batch: int | None = None) -> bool:
            """Attempt to recreate the underlying `Llama` instance with new fit kwargs.

            Returns True on success, False otherwise.
            """
            try:
                from llama_cpp import Llama

                kwargs = {}
                if n_ctx is not None:
                    kwargs["n_ctx"] = int(n_ctx)
                if n_gpu_layers is not None:
                    kwargs["n_gpu_layers"] = int(n_gpu_layers)
                if n_batch is not None:
                    kwargs["n_batch"] = int(n_batch)

                diag(f"Recreating Llama backend: {kwargs}")
                old_llm = self._llm
                self._llm = None
                try:
                    close = getattr(old_llm, "close", None)
                    if callable(close):
                        close()
                except Exception:
                    pass
                try:
                    if old_llm is not None and hasattr(old_llm, "__del__"):
                        old_llm.__del__()
                except Exception:
                    pass
                del old_llm
                import gc
                gc.collect()

                try:
                    new_llm = Llama(model_path=self.model_path, **kwargs)
                except TypeError:
                    sanitized = {k: v for k, v in kwargs.items() if k in ("n_ctx", "n_gpu_layers", "n_batch")}
                    new_llm = Llama(model_path=self.model_path, **sanitized)

                self._llm = new_llm
                self._current_fit = {"n_ctx": kwargs.get("n_ctx"), "n_gpu_layers": kwargs.get("n_gpu_layers"), "n_batch": kwargs.get("n_batch")}
                return True
            except Exception as e:
                diag(f"Failed to recreate Llama backend: {e}")
                return False

        def create_chat_completion(self, *args, **kwargs):
            return self._llm.create_chat_completion(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._llm, name)


    if model in LLAMACPP_MODELS:
        model_config = LLAMACPP_MODELS[model]
        repo_id = model_config.get("repo_id")
        filename = model_config.get("filename")
        model_path = None
        if pre_downloaded_model_path and _path_is_regular_file(pre_downloaded_model_path):
            model_path = _normalize_gguf_path(pre_downloaded_model_path)
            diag(f"Found model in cache: {model_path}")
        else:
            candidate = str(Path(_model_cache_dir()) / filename) if filename else None
            if candidate and _path_is_regular_file(candidate):
                model_path = _normalize_gguf_path(candidate)
                diag(f"Using cached GGUF: {model_path}")
            else:
                diag(f"GGUF not found in cache: {candidate}")
                raise FileNotFoundError(f"GGUF missing: expected at {candidate}. Callers must download the model first.")

        if not _path_is_regular_file(model_path):
            raise FileNotFoundError(f"GGUF missing after download: {model_path}")


        from llama_cpp import Llama

        if fit_params is None and repo_id:
            try:
                cached = get_cached_fit_for_model(repo_id)
                if cached is not None:
                    fit_params = cached
                    diag(f"Using cached fit for {repo_id}: {fit_params}")
                else:
                    diag(f"Computing fit for {repo_id}...")
                    try:
                        parsed = compute_and_log_fit_for_model(repo_id, model_path)
                        if parsed:
                            fit_params = parsed
                            diag(f"Cached fit for {repo_id}")
                    except Exception as _e:
                        diag(f"Failed to compute fit for {repo_id}: {_e}")
            except Exception as _e:
                diag(f"Error loading/creating fit for {repo_id}: {_e}")

        if fit_params is not None:
            kwargs = {}

            def _first_present(d: dict, keys: tuple):
                for k in keys:
                    if k in d and d[k] is not None:
                        return d[k]
                return None

            n_ctx_val = _first_present(fit_params, ("n_ctx", "n_ctx_train"))
            if n_ctx_val is not None:
                try:
                    kwargs["n_ctx"] = int(n_ctx_val)
                except Exception:
                    diag(f"Invalid cached n_ctx: {n_ctx_val}")

            n_gpu_val = _first_present(fit_params, ("n_gpu_layers", "ngl", "n_gpu"))
            if n_gpu_val is not None:
                try:
                    kwargs["n_gpu_layers"] = int(n_gpu_val)
                except Exception:
                    diag(f"Invalid cached n_gpu_layers: {n_gpu_val}")

            n_batch_val = _first_present(fit_params, ("n_batch",))
            if n_batch_val is not None:
                try:
                    kwargs["n_batch"] = int(n_batch_val)
                except Exception:
                    diag(f"Invalid cached n_batch: {n_batch_val}")

            diag(f"Instantiating Llama with cached fit: {kwargs}")
            try:
                llm = Llama(model_path=model_path, **kwargs)
            except TypeError as e:
                diag(f"Llama rejected kwargs {kwargs}: {e}; trying sanitized fallback.")
                sanitized = {k: v for k, v in kwargs.items() if k in ("n_ctx", "n_gpu_layers", "n_batch")}
                try:
                    llm = Llama(model_path=model_path, **sanitized)
                except Exception as e2:
                    diag(f"Fallback failed: {e2}; trying autofit.")
                    llm = Llama(model_path=model_path, n_ctx=0, fit=True)
        else:
            diag(f"Instantiating Llama (autofit): {model_path}")
            llm = Llama(model_path=model_path, n_ctx=0, fit=True)

        try:
            proxy = _LlamaProxy(model_path, llm, repo_id=repo_id, current_fit=kwargs if 'kwargs' in locals() else None)
            return proxy, True, model
        except Exception:
            try:
                setattr(llm, "model_path", model_path)
            except Exception:
                pass
            return llm, True, model

    if api_key:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        try:
            setattr(client, "model_path", None)
        except Exception:
            pass
        return client, False, model

    raise ValueError("Please provide an API Key to access OpenAI Models.")


def _ensure_clean_llama_client(client):
    """Ensure a llama.cpp `client` has a clean KV context before use.

    Unwraps mutable proxies exposing `_llm` and calls the safe operations:
    - `reset()` if available
    - underlying `._ctx.kv_cache_clear()` if available
    - zero `n_tokens` and clear `input_ids` arrays when present
    """
    llama = getattr(client, "_llm", client)

    reset_fn = getattr(llama, "reset", None)
    if callable(reset_fn):
        try:
            reset_fn()
        except Exception as e:
            diag(f"KV reset failed: {e}")

    ctx = getattr(llama, "_ctx", None)
    kv_clear = getattr(ctx, "kv_cache_clear", None)
    if callable(kv_clear):
        try:
            kv_clear()
        except Exception as e:
            diag(f"KV cache clear failed: {e}")

    # Zero counters and clear input buffer if present
    try:
        if hasattr(llama, "n_tokens"):
            setattr(llama, "n_tokens", 0)
    except Exception:
        pass

    try:
        input_ids = getattr(llama, "input_ids", None)
        if input_ids is not None:
            input_ids.fill(0)
    except Exception:
        pass


def _llamacpp_create_chat_completion_streaming(client, gen_kwargs: dict, stream_to_transcript: bool = True) -> dict:
    """Call `create_chat_completion` on a llama.cpp client with
    streaming support.

    Behaviour:
    - If the binding supports `stream=True`, iterate the returned stream,
      emit incremental text to `transcript()` and accumulate a final
      text blob.
    - If streaming is not supported or iteration fails, fall back to a
      single non-streaming call and return its response.

    Always return a response dict compatible with the previous
    non-streaming shape: `{'choices': [{'message': {'content': full_text}}]}`
    when streaming was used.
    """
    # Prepare kwargs and prefer streaming when possible.
    kwargs = dict(gen_kwargs or {})
    if "stream" not in kwargs:
        kwargs["stream"] = True

    try:
        stream_or_resp = client.create_chat_completion(**kwargs)
    except TypeError:
        # Binding rejected 'stream' kwarg; try non-streaming call.
        try:
            resp = client.create_chat_completion(**{k: v for k, v in gen_kwargs.items() if v is not None})
            return resp
        except Exception:
            raise

    # If the binding returned an immediate dict (non-streaming), return it.
    if isinstance(stream_or_resp, dict):
        return stream_or_resp

    # Otherwise treat it as an iterator of chunks.
    parts: list[str] = []
    try:
        for chunk in stream_or_resp:
            chunk_text = ""
            try:
                if isinstance(chunk, dict):
                    choices = chunk.get("choices") or []
                    if choices:
                        c0 = choices[0]
                        # Prefer delta content for streamed chunks
                        delta = c0.get("delta") if isinstance(c0, dict) else None
                        if isinstance(delta, dict):
                            d = delta.get("content") or delta.get("text")
                            if d:
                                chunk_text = str(d)
                        if not chunk_text:
                            message = c0.get("message") if isinstance(c0, dict) else None
                            if isinstance(message, dict):
                                d = message.get("content") or message.get("text")
                                if d:
                                    chunk_text = str(d)
                    # Fallback: top-level 'text' key
                    if not chunk_text:
                        t = chunk.get("text") if isinstance(chunk, dict) else None
                        if t:
                            chunk_text = str(t)
                else:
                    chunk_text = str(chunk)
            except Exception:
                chunk_text = ""

            if chunk_text:
                parts.append(chunk_text)
                if stream_to_transcript:
                    try:
                        transcript(chunk_text, end="", flush=True)
                    except Exception:
                        pass
        # Ensure newline after the streamed output
        if stream_to_transcript:
            try:
                transcript("", flush=True)
            except Exception:
                pass
    except Exception as e:
        diag(f"Stream iteration failed: {e}; attempting non-streaming fallback.")
        try:
            resp = client.create_chat_completion(**{k: v for k, v in gen_kwargs.items() if v is not None})
            return resp
        except Exception as e2:
            diag(f"Non-streaming fallback also failed: {e2}")
            raise

    full_text = "".join(parts)
    return {"choices": [{"message": {"content": full_text}}]}


def generate_chat_response(
    client,
    model: str,
    system_prompt: str,
    user_prompt: str,
    seed: int,
    temp: float | None,
    is_llamacpp: bool = False,
) -> dict:
    """
    Generate a chat response using the provided client.

    Args:
        client: The client object for the model (llama.cpp or OpenAI).
        model (str): The model name to use.
        system_prompt (str): The system prompt to provide context.
        user_prompt (str): The user prompt for the task.
        seed (int): The random seed for reproducibility.
        temp (float): The temperature for response generation.
        is_llamacpp (bool): Whether the client is for llama.cpp or OpenAI.

    Returns:
        dict: The response from the model.
    """
    bounded_temp = get_bounded_temperature(
        model,
        temp=temp,
    )

    def _build_messages(sys_prompt: str, usr_prompt: str) -> list:
        return [{"role": "system", "content": sys_prompt}, {"role": "user", "content": usr_prompt}]

    messages = _build_messages(system_prompt, user_prompt)

    common_kwargs = {"messages": messages, "temperature": bounded_temp, "seed": seed}

    try:
        if is_llamacpp:
            # Ensure a clean llama.cpp context before each prompt to avoid
            # stale KV cache / prefix-match fallback behaviour.
            _ensure_clean_llama_client(client)

            # Prefer a streaming call (if supported) to allow live run output
            # to be populated as tokens arrive. We aggregate the streamed
            # chunks and return a response object with the same shape as
            # the non-streaming binding so downstream code is unchanged.
            gen_kwargs = {k: v for k, v in common_kwargs.items() if v is not None}
            try:
                return _llamacpp_create_chat_completion_streaming(client, gen_kwargs, stream_to_transcript=True)
            except Exception as e:
                diag(f"Streaming failed: {e}; falling back to non-streaming.")
                return client.create_chat_completion(**gen_kwargs)
        model_name = model
        return client.chat.completions.create(
            model=model_name,
            seed=seed,
            temperature=bounded_temp,
            response_format={"type": "text"},
            messages=messages,
        )
    except Exception as exc:
        diag(f"Model generation failed: {exc}")
        if is_llamacpp:
            diag("llama.cpp runtime error.")
            try:
                resp = _attempt_stepdown_and_retry_llama(client, model, common_kwargs, exc)
                if resp is not None:
                    return resp
            except Exception as _e:
                diag(f"Step-down retry failed: {_e}")
        raise


def _attempt_stepdown_and_retry_llama(client, model: str, common_kwargs: dict, exc: Exception):
    """On runtime error (OOM or similar), attempt fallback fits from the
    cached `candidates` list by stepping down in `n_gpu_layers` and retrying.
    """
    try:
        repo_id = getattr(client, "repo_id", None)
        model_path = getattr(client, "model_path", None)
        if repo_id is None and hasattr(client, "_llm"):
            repo_id = getattr(client._llm, "repo_id", None)

        if not repo_id or not model_path:
            diag("Missing model path/repo; cannot perform step-down recovery.")
            return None

        cached = get_cached_fit_for_model(repo_id)
        if not cached:
            diag(f"No cached fit for {repo_id}; computing fresh fit...")
            try:
                cached = compute_and_log_fit_for_model(repo_id, model_path)
            except Exception as e:
                diag(f"Failed to compute fit for step-down: {e}")
                return None

        candidates = cached.get("candidates") or []
        if not candidates:
            diag(f"No fit candidates for {repo_id}")
            return None

        cur_layers = None
        if hasattr(client, "_current_fit") and client._current_fit:
            cur_layers = int(client._current_fit.get("n_gpu_layers", cached.get("n_gpu_layers", 0) or 0) or 0)
        else:
            cur_layers = int(cached.get("n_gpu_layers", 0) or 0)

        cur_idx = None
        for i, c in enumerate(candidates):
            try:
                if int(c.get("n_gpu_layers", -999)) == cur_layers:
                    cur_idx = i
                    break
            except Exception:
                continue

        start_idx = cur_idx + 1 if cur_idx is not None else 0
        to_try = list(candidates[start_idx:])

        while to_try:
            pick = select_fallback_candidate(to_try, 0, cur_layers, raise_on_insufficient_cpu=False)
            if not pick:
                break
            try:
                cand_layers = int(pick.get("n_gpu_layers", 0) or 0)
                cand_nctx = int(pick.get("n_ctx", 0) or 0)
            except Exception:
                try:
                    to_try.remove(pick)
                except Exception:
                    pass
                continue

            if cand_nctx <= 0:
                try:
                    to_try.remove(pick)
                except Exception:
                    pass
                continue

            diag(f"Trying fallback: n_gpu_layers={cand_layers}, n_ctx={cand_nctx}")

            recreated = False
            if hasattr(client, "recreate"):
                try:
                    recreated = client.recreate(n_gpu_layers=cand_layers, n_ctx=cand_nctx)
                except Exception as e:
                    diag(f"Recreation failed: {e}")
                    recreated = False

            use_temp = not recreated

            try:
                gen_kwargs = {k: v for k, v in common_kwargs.items() if v is not None}
                if not use_temp:
                    resp = _llamacpp_create_chat_completion_streaming(client, gen_kwargs, stream_to_transcript=True)
                else:
                    from llama_cpp import Llama

                    try:
                        temp_llm = Llama(model_path=model_path, n_gpu_layers=cand_layers, n_ctx=cand_nctx)
                    except TypeError:
                        temp_llm = Llama(model_path=model_path, n_ctx=cand_nctx, n_gpu_layers=cand_layers)
                    try:
                        resp = _llamacpp_create_chat_completion_streaming(temp_llm, gen_kwargs, stream_to_transcript=True)
                    finally:
                        try:
                            if hasattr(temp_llm, "__del__"):
                                temp_llm.__del__()
                        except Exception:
                            pass

                diag(f"Fallback succeeded: layers={cand_layers}, n_ctx={cand_nctx}")
                return resp
            except Exception as e2:
                diag(f"Fallback failed: {e2}; trying next candidate.")
                try:
                    to_try.remove(pick)
                except Exception:
                    pass
                continue

        diag("Exhausted fallback candidates.")
        return None
    except Exception as e:
        diag(f"Step-down exception: {e}")
        return None


def _query_and_process(
    client,
    model: str,
    is_llamacpp: bool,
    exact_model: str,
    system_prompt: str,
    user_prompt: str,
    seed: int,
    temp: float | None,
):
    """Helper: run the model, extract raw text, and process response into dict.

    Returns: processed_content (dict) and raw_response_text (str)
    """
    raw_response_obj = generate_chat_response(
        client=client,
        model=exact_model if is_llamacpp else model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        seed=seed,
        temp=temp,
        is_llamacpp=is_llamacpp,
    )

    raw_response_text = extract_response_text(raw_response_obj, is_llamacpp)
    processed_content = process_model_response(raw_response_text)
    return processed_content, raw_response_text


def _prompt_to_text_and_meta(prompt_obj):
    """Normalize a prompt object (str or dict) to a (text, meta) pair.

    If `prompt_obj` is a dict (as returned by updated promptTemplates),
    return its `prompt` string and the dict itself as meta. Otherwise
    return the original string and None for meta.
    """
    if isinstance(prompt_obj, dict):
        text = prompt_obj.get("prompt") or prompt_obj.get("text") or str(prompt_obj)
        return text, prompt_obj
    return prompt_obj, None


def _normalize_prompt_meta(meta: dict | None) -> dict:
    """Canonicalize prompt meta keys and ensure numeric token fields.

    Accepts older key names (`user_tokens`, `tokens`) and produces
    `prompt_tokens` and `total_tokens` so downstream code can rely on them.
    """
    if not meta:
        return {}
    nm = dict(meta)
    # alias user_tokens -> tokens
    if "user_tokens" in nm and "tokens" not in nm:
        nm["tokens"] = nm.get("user_tokens")
    # canonical prompt_tokens
    if "prompt_tokens" not in nm and "tokens" in nm:
        nm["prompt_tokens"] = nm.get("tokens")
    # numeric conversions with safe defaults
    try:
        nm["system_tokens"] = int(nm.get("system_tokens") or 0)
    except Exception:
        nm["system_tokens"] = 0
    try:
        nm["prompt_tokens"] = int(nm.get("prompt_tokens") or 0)
    except Exception:
        nm["prompt_tokens"] = 0
    if "total_tokens" not in nm:
        nm["total_tokens"] = int(nm["system_tokens"] + nm["prompt_tokens"])
    else:
        try:
            nm["total_tokens"] = int(nm.get("total_tokens") or 0)
        except Exception:
            nm["total_tokens"] = int(nm["system_tokens"] + nm["prompt_tokens"])
    return nm


def _ensure_temporary_nctx_for_prompts(client, repo_id, prompt_objs, margin: int = 64) -> bool:
    """Temporarily recreate `client` to accommodate prompts' token needs.

    Does NOT persist changes to the fit cache. Returns True if recreation
    succeeded (temporary), False otherwise. Raises TemporaryNctxError for
    fatal cases where CPU-only n_ctx is insufficient.
    """
    if not hasattr(client, "recreate"):
        diag("Client lacks recreate(); skipping prompt-fit override.")
        return False
    if not repo_id:
        diag("Missing repo ID; skipping prompt-fit override.")
        return False

    iterable = prompt_objs.values() if isinstance(prompt_objs, dict) else prompt_objs
    required_nctx = 0
    for item in iterable:
        cand = item
        if isinstance(item, (list, tuple)) and len(item) > 1:
            cand = item[1]
        if isinstance(cand, dict):
            norm = _normalize_prompt_meta(cand)
            t = int(norm.get("total_tokens") or 0)
            required_nctx = max(required_nctx, t)
    required_nctx_margin = int(required_nctx + margin)

    cached = get_cached_fit_for_model(repo_id) or {}
    candidates = cached.get("candidates") or []
    if not candidates:
        diag("No candidates in cached fit; skipping override.")
        return False

    cur_layers = None
    cur_nctx = None
    try:
        if hasattr(client, "_current_fit") and client._current_fit:
            cur_layers = int(client._current_fit.get("n_gpu_layers", 0) or 0)
            cur_nctx = int(client._current_fit.get("n_ctx", 0) or 0)
        else:
            cur_layers = int(cached.get("n_gpu_layers", 0) or 0)
            cur_nctx = int(cached.get("n_ctx", 0) or 0)
    except Exception:
        cur_layers = int(cached.get("n_gpu_layers", 0) or 0)
        cur_nctx = int(cached.get("n_ctx", 0) or 0)

    if cur_nctx and cur_nctx >= required_nctx_margin:
        diag(f"Current n_ctx ({cur_nctx}) satisfies required {required_nctx_margin}.")
        return False

    pick = select_fallback_candidate(candidates, required_nctx_margin, cur_layers, raise_on_insufficient_cpu=True)
    if pick is None:
        diag(f"No candidate found for required n_ctx {required_nctx_margin}.")
        return False

    cand_layers = int(pick.get("n_gpu_layers", 0) or 0)
    cand_nctx = int(pick.get("n_ctx", 0) or 0)
    diag(f"Applying override: layers={cand_layers}, n_ctx={cand_nctx} (required {required_nctx_margin})")

    try:
        ok = client.recreate(n_gpu_layers=cand_layers, n_ctx=cand_nctx)
        if ok:
            diag("Temporary context recreation succeeded.")
            return True
        diag("Temporary recreation failed; trying CPU fallback.")
    except Exception as e:
        diag(f"Temporary recreation error: {e}; trying CPU fallback.")

    cpu_candidates = [
        c for c in candidates
        if c.get("n_gpu_layers") == 0 and c.get("n_ctx", 0) > 0
    ]
    if not cpu_candidates:
        raise TemporaryNctxError(
            "No suitable override candidate (including CPU-only) available; aborting to avoid OOM.")

    cpu_pick = max(cpu_candidates, key=lambda x: x.get("n_ctx", 0))
    cpu_nctx = int(cpu_pick.get("n_ctx", 0) or 0)
    if cpu_nctx < required_nctx_margin:
        raise TemporaryNctxError(
            f"Required prompt size ({required_nctx_margin}) exceeds CPU-only n_ctx")

    diag(f"Applying CPU-only override: layers=0, n_ctx={cpu_nctx} (required {required_nctx_margin})")
    try:
        ok = client.recreate(n_gpu_layers=0, n_ctx=cpu_nctx)
        if ok:
            diag("Temporary CPU-only recreation succeeded.")
            return True
        raise RuntimeError("Temporary recreation with CPU-only candidate failed")
    except Exception as e:
        raise RuntimeError(f"CPU-only recreation failed: {e}")
    

def handle_empty_cluster(cluster_key: str, is_annotation: bool = False) -> dict:
    """
    Create a standardized empty cluster entry.

    Args:
        cluster_key (str): The cluster identifier
        is_annotation (bool): Whether this is for annotation method

    Returns:
        dict: Empty cluster analysis dictionary
    """
    result = {
        "prompt": "No prompt generated: Cluster has no genes.",
        "response": "Analysis skipped: This cluster contained no shared genes.",
        "reasoning": "",
        "summary": "This cluster contained no shared genes.",
        "summary_reasoning": "",
    }
    if is_annotation:
        result["subcluster_analyses"] = {}
    return result


def setup_output_directory(method: str, input_path: str | None = None) -> str:
    """
    Create a per-run output subfolder and return its path.

    Args:
        method (str): 'lea', 'lera', or 'annotate'
        input_path (str | None): Input dataset path used to name the run subfolder.

    Returns:
        str: Path to the run output directory
    """
    from coreenrich.lea_paths import create_run_output_dir

    if not input_path:
        raise ValueError(
            f"input_path is required to create a run output directory for method '{method}'."
        )
    return str(create_run_output_dir(method, input_path))


_EXCLUDED_RUN_PARAM_KEYS = frozenset({"key", "hf_token"})


def run_params_to_dict(params) -> dict:
    """Serialize configured run parameters for ``params.json``."""
    return {
        key: value
        for key, value in sorted(vars(params).items())
        if key not in _EXCLUDED_RUN_PARAM_KEYS
    }


def save_run_params(output_dir: str, params) -> None:
    """Write configured run parameters to ``params.json`` in the run output folder."""
    path = Path(output_dir) / "params.json"
    with open(path, "w", encoding="utf-8") as file:
        json.dump(run_params_to_dict(params), file, indent=2)
        file.write("\n")


def _resolve_run_input_path(params) -> str | None:
    method = (params.method or "").lower()
    zip_path = params.zip
    if not zip_path:
        return None
    if method == "annotate" and not str(zip_path).lower().endswith(".gmt"):
        return None
    if method in ("lea", "lera", "annotate"):
        return zip_path
    return None


def begin_run_workspace(method: str, input_path: str, params) -> str:
    """Create the per-run output folder, ``params.json``, and ``run.log``."""
    output_dir = setup_output_directory(method, input_path)
    params.output_dir = output_dir
    save_run_params(output_dir, params)
    begin_run_log(output_dir)
    diag(f"{method} output directory: {output_dir}")
    return output_dir


def extract_summary_from_response(response_text: str, cluster_key: str) -> str:
    """
    Extract clean summary by removing standard prefixes.

    Args:
        response_text (str): Raw response text
        cluster_key (str): Cluster identifier

    Returns:
        str: Cleaned summary text
    """
    summary_prefix_pattern = rf"^{re.escape(cluster_key)}\s*Summary:\s*"
    return re.sub(
        summary_prefix_pattern, "", response_text, flags=re.IGNORECASE
    ).strip()


def extract_proposed_name(response_text: str) -> tuple:
    """
    Extract proposed name and clean summary from response text.

    Args:
        response_text (str): Raw response text

    Returns:
        tuple: (cleaned_summary, proposed_name) where proposed_name is empty if not found
    """
    proposed_name = ""
    summary = response_text

    proposed_name_match = re.search(
        r"Proposed Name:\s*(.*)", response_text, re.IGNORECASE | re.DOTALL
    )
    if proposed_name_match:
        proposed_name = proposed_name_match.group(1).strip()
        summary = re.sub(
            r"Proposed Name:\s*.*", "", summary, flags=re.IGNORECASE | re.DOTALL
        ).strip()

    return summary, proposed_name


def save_analysis_results(
    output_dir: str, outfile: str, combined_results: dict
) -> None:
    """
    Save analysis results to JSON and HTML files.

    Args:
        output_dir (str): Output directory path
        outfile (str): Output filename (without extension)
        combined_results (dict): Combined analysis results
    """
    # Save JSON
    with open(str(Path(output_dir) / f"{outfile}.json"), "w") as file:
        json.dump(combined_results, file)

    # Generate and save HTML
    html_content = generate_report(combined_results)
    with open(str(Path(output_dir) / f"{outfile}.html"), "w", encoding="utf-8") as file:
        file.write(html_content)


def generate_cluster_analysis(
    client,
    model: str,
    is_llamacpp: bool,
    exact_model: str,
    current_cluster_data: dict,
    prompt: str,
    params,
) -> dict:
    """
    Generate analysis for a single cluster.

    Args:
        client: The LLM client (llama.cpp or OpenAI)
        model (str): Model name
        is_llamacpp (bool): Whether using llama.cpp
        exact_model (str): Exact model identifier
        current_cluster_data (dict): Cluster data
        prompt (str): Generated prompt for the cluster
        params: Command-line parameters

    Returns:
        dict: Cluster analysis results
    """
    # Normalize prompt (support dicts returned by promptTemplates)
    prompt_text, prompt_meta = _prompt_to_text_and_meta(prompt)

    processed_content, raw_response_text = _query_and_process(
        client,
        model,
        is_llamacpp,
        exact_model,
        system_prompt,
        prompt_text,
        params.seed,
        params.temp,
    )

    result = {"prompt": prompt_text, "response": processed_content["response"], "reasoning": processed_content["reasoning"]}
    if prompt_meta:
        try:
            result["prompt_tokens"] = int(prompt_meta.get("tokens") or 0)
            result["system_prompt"] = prompt_meta.get("system_prompt")
            result["system_tokens"] = int(prompt_meta.get("system_tokens") or 0)
            result["total_tokens"] = int(prompt_meta.get("total_tokens") or 0)
        except Exception:
            pass
    return result


def generate_self_assessment(
    client,
    model: str,
    is_llamacpp: bool,
    exact_model: str,
    cluster_key: str,
    current_cluster_data: dict,
    response_text: str,
    params,
) -> dict:
    """
    Generate self-assessment for a cluster's analysis.

    Args:
        client: The LLM client
        model (str): Model name
        is_llamacpp (bool): Whether using llama.cpp
        exact_model (str): Exact model identifier
        cluster_key (str): Cluster identifier
        current_cluster_data (dict): Cluster data
        response_text (str): Main analysis response
        params: Command-line parameters

    Returns:
        dict: Self-assessment results
    """
    cluster_self_assess_prompt_obj = generate_self_assessment_prompt(
        current_cluster_data["gene_count"],
        current_cluster_data["core_genes"],
        response_text,
    )

    prompt_text, prompt_meta = _prompt_to_text_and_meta(cluster_self_assess_prompt_obj)

    processed_content, _ = _query_and_process(
        client,
        model,
        is_llamacpp,
        exact_model,
        self_assess_system_prompt,
        prompt_text,
        params.seed,
        params.temp,
    )

    result = {"prompt": prompt_text, "response": processed_content["response"]}
    if prompt_meta:
        try:
            result["prompt_tokens"] = int(prompt_meta.get("tokens") or 0)
            result["system_prompt"] = prompt_meta.get("system_prompt")
            result["system_tokens"] = int(prompt_meta.get("system_tokens") or 0)
            result["total_tokens"] = int(prompt_meta.get("total_tokens") or 0)
        except Exception:
            pass
    return result


def generate_cluster_summary(
    client,
    model: str,
    is_llamacpp: bool,
    exact_model: str,
    cluster_key: str,
    analysis_data: dict,
    params,
) -> tuple:
    """
    Generate summary for a cluster's analysis.

    Args:
        client: The LLM client
        model (str): Model name
        is_llamacpp (bool): Whether using llama.cpp
        exact_model (str): Exact model identifier
        cluster_key (str): Cluster identifier
        analysis_data (dict): Cluster analysis data
        params: Command-line parameters

    Returns:
        tuple: (summary_text, summary_reasoning)
    """
    summary_prompt_ind_obj = generate_individual_cluster_summary_prompt(
        cluster_key, analysis_data
    )
    summary_prompt_text, _ = _prompt_to_text_and_meta(summary_prompt_ind_obj)

    processed_summary, _ = _query_and_process(
        client,
        model,
        is_llamacpp,
        exact_model,
        summary_system_prompt,
        summary_prompt_text,
        params.seed,
        params.temp,
    )

    return processed_summary["response"].strip(), processed_summary["reasoning"]


def generate_overall_themes(
    client,
    model: str,
    is_llamacpp: bool,
    exact_model: str,
    summaries: dict,
    downregulated_summaries: dict,
    pos_phen: str,
    neg_phen: str,
    params,
) -> dict:
    """
    Generate overall themes from cluster summaries.

    Args:
        client: The LLM client
        model (str): Model name
        is_llamacpp (bool): Whether using llama.cpp
        exact_model (str): Exact model identifier
        summaries (dict): Upregulated cluster summaries
        downregulated_summaries (dict): Downregulated cluster summaries
        pos_phen (str): Positive phenotype description
        neg_phen (str): Negative phenotype description
        params: Command-line parameters

    Returns:
        dict: Themes generation results with reasoning and response
    """
    overall_prompt_obj = generate_overall_themes_prompt(
        summaries, downregulated_summaries, pos_phen, neg_phen
    )
    overall_prompt_text, _ = _prompt_to_text_and_meta(overall_prompt_obj)

    overall_response_obj = generate_chat_response(
        client=client,
        model=exact_model if is_llamacpp else model,
        system_prompt=themes_system_prompt,
        user_prompt=overall_prompt_text,
        seed=params.seed,
        temp=params.temp,
        is_llamacpp=is_llamacpp,
    )

    overall_themes_raw_text = extract_response_text(overall_response_obj, is_llamacpp)
    processed_overall_themes = process_model_response(overall_themes_raw_text)

    return {
        "themes_reasoning": processed_overall_themes.get("reasoning", ""),
        "themes": processed_overall_themes["response"],
    }


def main() -> None:
    """Main function to parse arguments and perform the analysis."""
    parser = argparse.ArgumentParser(
        description="Gene Set Enrichment Analysis (GSEA) Argument Parser"
    )

    # Add arguments
    parser.add_argument(
        "--zip",
        action="store",
        help=option_specs.ZIP_INPUT_HELP,
    )
    # parser.add_argument('--msigdb_json', type=float,
    #                     default=0.5, help='JSON file of MSigDB gene sets')
    parser.add_argument(
        "--nes_mode",
        type=str,
        default=option_specs.NES_FILTER_MODE_SPEC.parser_default,
        choices=list(option_specs.NES_FILTER_MODE_SPEC.choices),
        help=option_specs.NES_FILTER_MODE_SPEC.help,
    )
    parser.add_argument(
        "--nes_percentile",
        type=float,
        default=option_specs.NES_PERCENTILE_SPEC.parser_default,
        help=option_specs.NES_PERCENTILE_SPEC.help,
    )
    parser.add_argument(
        "--nes",
        type=float,
        default=option_specs.NES_SPEC.parser_default,
        help=option_specs.NES_SPEC.help,
    )
    parser.add_argument(
        "--pval",
        type=float,
        default=option_specs.PVAL_SPEC.parser_default,
        help=option_specs.PVAL_SPEC.help,
    )
    parser.add_argument(
        "--fdr",
        type=float,
        default=option_specs.FDR_SPEC.parser_default,
        help=option_specs.FDR_SPEC.help,
    )
    parser.add_argument(
        "--cluster_max",
        type=int,
        default=option_specs.CLUSTER_MAX_SPEC.parser_default,
        help=option_specs.CLUSTER_MAX_SPEC.help,
    )
    parser.add_argument(
        "--method",
        type=str,
        default=option_specs.METHOD_SPEC.parser_default,
        choices=list(option_specs.METHOD_SPEC.choices),
        help=option_specs.METHOD_SPEC.help,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=option_specs.SEED_SPEC.parser_default,
        help=option_specs.SEED_SPEC.help,
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=option_specs.TEMP_SPEC.parser_default,
        help=option_specs.TEMP_SPEC.help,
    )
    parser.add_argument(
        "--model",
        type=str,
        default=option_specs.MODEL_DEFAULT,
        help=option_specs.MODEL_HELP,
    )
    parser.add_argument(
        "--model_compute",
        type=str,
        default=option_specs.MODEL_COMPUTE_SPEC.parser_default,
        choices=list(option_specs.MODEL_COMPUTE_SPEC.choices),
        help=option_specs.MODEL_COMPUTE_SPEC.help,
    )
    parser.add_argument(
        "--n_ctx",
        "--n-ctx",
        type=int,
        default=None,
        help=(
            "Manual context window override (optional). If set, disables automatic fitting for context size."
        ),
    )
    parser.add_argument(
        "--n_gpu_layers",
        "--n-gpu-layers",
        type=int,
        default=None,
        help=(
            "Manual GPU layer override (optional). If set, will be passed to llama.cpp; "
            "fit remains enabled unless --n_ctx is also set."
        ),
    )
    parser.add_argument(
        "--system_reserve_memory_pct",
        type=int,
        default=None,
        help=(
            "Optional manual reserve percent for local-model memory budgeting. "
            "If omitted, adaptive system-calculated reserve is used."
        ),
    )
    parser.add_argument(
        "--key",
        type=str,
        default="",
        help=option_specs.OPENAI_KEY_HELP,
    )
    parser.add_argument(
        "--hf_token",
        type=str,
        default="",
        help=option_specs.HF_TOKEN_HELP,
    )
    # fit params are computed automatically on cache miss; no CLI flag required
    parser.add_argument(
        "--geneinfo",
        type=str,
        default=option_specs.GENEINFO_SPEC.parser_default,
        choices=list(option_specs.GENEINFO_SPEC.choices),
        help=option_specs.GENEINFO_SPEC.help,
    )
    parser.add_argument(
        "--gct",
        action="store",
        help=option_specs.GCT_INPUT_HELP,
    )
    parser.add_argument(
        "--cluster_method",
        type=str,
        default=option_specs.CLUSTER_METHOD_SPEC.parser_default,
        choices=list(option_specs.CLUSTER_METHOD_SPEC.choices),
        help=option_specs.CLUSTER_METHOD_SPEC.help,
    )
    parser.add_argument(
        "--lea_core",
        type=str,
        default=option_specs.LEA_CORE_SPEC.parser_default,
        choices=list(option_specs.LEA_CORE_SPEC.choices),
        help=option_specs.LEA_CORE_SPEC.help,
    )
    parser.add_argument(
        "--self_assess",
        type=str_to_bool,
        default=option_specs.SELF_ASSESS_SPEC.parser_default,
        help=option_specs.SELF_ASSESS_SPEC.help,
    )
    parser.add_argument(
        "--save_model_to_cache",
        type=str_to_bool,
        default=option_specs.SAVE_MODEL_TO_CACHE_SPEC.parser_default,
        help=option_specs.SAVE_MODEL_TO_CACHE_SPEC.help,
    )
    parser.add_argument(
        "--pos_phen",
        type=str,
        default="",
        help=option_specs.POS_PHEN_HELP,
    )
    parser.add_argument(
        "--neg_phen",
        type=str,
        default="",
        help=option_specs.NEG_PHEN_HELP,
    )

    # Parse arguments
    params = parser.parse_args()
    global _LAST_RUN_SAVE_MODEL_TO_CACHE, _LAST_RUN_MODEL
    _LAST_RUN_SAVE_MODEL_TO_CACHE = bool(params.save_model_to_cache)
    _LAST_RUN_MODEL = str(params.model or "")

    run_input_path = _resolve_run_input_path(params)
    if run_input_path:
        begin_run_workspace(params.method, run_input_path, params)

    # Simple runtime suggestion: detect system and provide a recommended model run config.
    hf_token_sanitized = get_hf_token(params.hf_token)
    model_path = None
    repo_id = None
    try:
        # Ensure GGUF/model file is cached first (required). We only need the
        # model file for initialization; do not probe system resources or
        # compute a load plan — rely on llama.cpp's `fit` behaviour instead.
        try:
            canonical = resolve_model_name_from_catalog(params.model)
            cfg = LLAMACPP_MODELS.get(canonical) or {}
            repo_id = cfg.get("repo_id")
            filename = cfg.get("filename")
            model_path = None
            if repo_id and filename:
                candidate = str(Path(_model_cache_dir()) / filename) if filename else None
                if candidate and _path_is_regular_file(candidate):
                    model_path = _normalize_gguf_path(candidate)
                    diag(f"Using cached GGUF for required model: {model_path}")
                else:
                    diag(f"Downloading required model files for: {filename!r} from: repo={repo_id!r}")
                    try:
                        model_path = ensure_model_available(
                            repo_id, filename, token=hf_token_sanitized, cache_dir=_model_cache_dir()
                        )
                        diag(f"GGUF downloaded: {model_path}")
                    except Exception as _e:
                        diag(f"Required GGUF download failed: {_e}")
                        raise RuntimeError(f"Failed to download required model {filename} from {repo_id}: {_e}")
        except Exception:
            raise

    except Exception as _e:
        diag(f"Model download/prepare failed: {_e}")

    # Single early client initialization for the selected model/mode (fail-fast).
    is_llamacpp = False
    exact_model = params.model
    # Initialize the client; fit params are loaded from the unified cache
    # when present, otherwise they are computed once, persisted, and used.
    client, is_llamacpp, exact_model = initialize_client(
        params.model,
        params.key,
        pre_downloaded_model_path=model_path,
    )
    diag(f"Initialized client: is_llamacpp={is_llamacpp}, model={exact_model}")

    # Main Methods
    # Perform Simple Annotation
    if (
        params.zip
        and params.zip.lower().endswith(".gmt")
        and params.method == "annotate"
    ):
        from coreenrich.utils import (
            clean_gene_summaries,
            get_gene_summaries,
            subcluster_genes,
        )

        output_dir = params.output_dir

        # Build lea_results from the GMT file
        lea_results = {}
        with open(params.zip, "r") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                set_name = parts[0]
                members = parts[2:]  # discard description column

                # fetch gene info if requested
                if params.geneinfo == "full":
                    raw = get_gene_summaries(members)
                    cleaned, *_ = clean_gene_summaries(raw, threshold=0.8)
                    core = {g: cleaned.get(g, "No Summary") for g in members}
                else:
                    core = {g: "" for g in members}

                lea_results[set_name] = {
                    "gene_sets": [set_name],
                    "gene_count": len(members),
                    "core_genes": core,
                }

        # Initialize client and determine model type (applied earlier)
        start_time = time.time()

        # Load HumanNet network once for subclustering
        diag("Loading HumanNet network for subclustering...")
        try:
            from coreenrich.utils import load_humannet_graph

            humannet_graph = load_humannet_graph(cache_dir="./cache")
        except Exception as e:
            diag(f"Warning: Failed to load HumanNet network: {e}")
            diag("Proceeding without network-based subclustering")
            humannet_graph = None

        def _safe_filename(name: str) -> str:
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
            return safe if safe else "set"

        # Process each gene set (row) and write a separate report
        for current_cluster_id, current_cluster_data in lea_results.items():
            cluster_key = str(current_cluster_id)
            analysis_dict = {}

            if current_cluster_data["gene_count"] == 0:
                diag(f"Skipping analysis for {cluster_key} as it has no genes.")
                analysis_dict[cluster_key] = handle_empty_cluster(
                    cluster_key, is_annotation=True
                )
            else:
                # Step 1: Perform subclustering
                diag(f"Performing subclustering for {cluster_key}...")
                # Build a safe filename prefix that matches the annotation output naming
                safe_set_name = _safe_filename(cluster_key)
                subcluster_prefix = f"{safe_set_name}.annotate"
                subclusters = subcluster_genes(
                    cluster_id=cluster_key,
                    core_genes=current_cluster_data["core_genes"],
                    humannet_graph=humannet_graph,
                    max_subclusters=3,
                    allow_semantic_fallback=(params.geneinfo == "full"),
                    subcluster_graph_dir=output_dir,
                    subcluster_graph_prefix=subcluster_prefix,
                )

                # Step 2: Process each subcluster
                # Step 2: Precompute prompts for each subcluster so we can determine
                # whether a temporary n_ctx adjustment is necessary to avoid OOMs.
                subcluster_analyses = {}
                prompts_map = {}
                for subcluster_id, subcluster_data in subclusters.items():
                    prompts_map[subcluster_id] = generate_cluster_annotation_prompt(
                        gene_sets=current_cluster_data["gene_sets"],
                        gene_count=subcluster_data["gene_count"],
                        core_genes=subcluster_data["genes"],
                        direction=0,
                    )

                # If using a local llama.cpp client, attempt a temporary recreation
                # based on the precomputed subcluster prompts. Changes are not
                # persisted to the fit cache; they are per-run safeguards only.
                if is_llamacpp:
                    _ensure_temporary_nctx_for_prompts(client, repo_id, prompts_map, margin=64)

                # Process each subcluster using the precomputed prompts
                for subcluster_id, subcluster_data in subclusters.items():
                    transcript(
                        f"Analyzing subcluster {subcluster_id} ({subcluster_data['gene_count']} genes)..."
                    )

                    subcluster_prompt_obj = prompts_map.get(subcluster_id)
                    subcluster_prompt_text, subcluster_prompt_meta = _prompt_to_text_and_meta(subcluster_prompt_obj)

                    # Generate analysis response for subcluster
                    raw_response_obj = generate_chat_response(
                        client=client,
                        model=params.model if not is_llamacpp else exact_model,
                        system_prompt=annotation_subcluster_system_prompt,
                        user_prompt=subcluster_prompt_text,
                        seed=params.seed,
                        temp=params.temp,
                        is_llamacpp=is_llamacpp,
                    )

                    raw_response_text = extract_response_text(
                        raw_response_obj, is_llamacpp
                    )
                    processed_content = process_model_response(raw_response_text)

                    # Store subcluster analysis; preserve prompt string and include token metadata when available
                    entry = {
                        "prompt": subcluster_prompt_text,
                        "reasoning": processed_content["reasoning"],
                        "response": processed_content["response"],
                        "gene_count": subcluster_data["gene_count"],
                    }
                    if subcluster_prompt_meta:
                        try:
                            entry["prompt_tokens"] = int(subcluster_prompt_meta.get("tokens") or 0)
                            entry["system_prompt"] = subcluster_prompt_meta.get("system_prompt")
                            entry["system_tokens"] = int(subcluster_prompt_meta.get("system_tokens") or 0)
                            entry["total_tokens"] = int(subcluster_prompt_meta.get("total_tokens") or 0)
                        except Exception:
                            pass
                    subcluster_analyses[subcluster_id] = entry

                    transcript(f"Analysis for {subcluster_id}:")
                    transcript(subcluster_analyses[subcluster_id]["response"])
                    if subcluster_analyses[subcluster_id]["reasoning"]:
                        transcript(
                            f"Reasoning for {subcluster_id}:\n{subcluster_analyses[subcluster_id]['reasoning']}"
                        )

                # Step 3: Store cluster-level data with subcluster analyses
                analysis_dict[cluster_key] = {
                    "prompt": f"Cluster analyzed via {len(subclusters)} subclusters",
                    "subcluster_analyses": subcluster_analyses,
                    "reasoning": "",
                    "response": "",
                }

                diag(f"Completed subcluster analysis for {cluster_key}")

            # Generate individual cluster summary (integrating subcluster analyses)
            for cluster_key_inner, data in analysis_dict.items():
                if (
                    data.get("response")
                    == "Analysis skipped: This cluster contained no shared genes."
                ):
                    diag(
                        f"Using predefined summary for empty cluster {cluster_key_inner}."
                    )
                    continue

                if data.get("subcluster_analyses"):
                    diag(
                        f"Generating integrated summary for {cluster_key_inner} from {len(data['subcluster_analyses'])} subclusters..."
                    )
                    summary_prompt_obj = (
                        generate_individual_cluster_summary_annotation_prompt(
                            cluster_key_inner, data
                        )
                    )
                    summary_prompt_text, summary_prompt_meta = _prompt_to_text_and_meta(summary_prompt_obj)
                    indiv_summary_response_obj = generate_chat_response(
                        client=client,
                        model=params.model if not is_llamacpp else exact_model,
                        system_prompt=annotation_integration_system_prompt,
                        user_prompt=summary_prompt_text,
                        seed=params.seed,
                        temp=params.temp,
                        is_llamacpp=is_llamacpp,
                    )
                    summary_content_raw = extract_response_text(
                        indiv_summary_response_obj, is_llamacpp
                    )

                    processed_summary_full_response = process_model_response(
                        summary_content_raw
                    )["response"].strip()
                    analysis_dict[cluster_key_inner]["summary_reasoning"] = (
                        process_model_response(summary_content_raw)["reasoning"]
                    )

                    # Store the full prompt and response for HTML generation (keep prompt string and token meta)
                    analysis_dict[cluster_key_inner]["integration_prompt"] = summary_prompt_text
                    analysis_dict[cluster_key_inner]["integration_response"] = processed_summary_full_response
                    if summary_prompt_meta:
                        try:
                            analysis_dict[cluster_key_inner]["integration_prompt_tokens"] = int(summary_prompt_meta.get("tokens") or 0)
                            analysis_dict[cluster_key_inner]["integration_system_prompt"] = summary_prompt_meta.get("system_prompt")
                            analysis_dict[cluster_key_inner]["integration_system_tokens"] = int(summary_prompt_meta.get("system_tokens") or 0)
                            analysis_dict[cluster_key_inner]["integration_total_tokens"] = int(summary_prompt_meta.get("total_tokens") or 0)
                        except Exception:
                            pass

                    # Parse summary and proposed name
                    actual_summary_text, proposed_name_text = extract_proposed_name(
                        processed_summary_full_response
                    )
                    actual_summary_text = extract_summary_from_response(
                        actual_summary_text, cluster_key_inner
                    )

                    analysis_dict[cluster_key_inner]["summary"] = actual_summary_text
                    if proposed_name_text:
                        analysis_dict[cluster_key_inner][
                            "proposed_name"
                        ] = proposed_name_text

                    transcript(
                        f"Generated Summary for {cluster_key_inner}: {analysis_dict[cluster_key_inner]['summary']}"
                    )
                    if proposed_name_text:
                        transcript(
                            f"Proposed Name for {cluster_key_inner}: {proposed_name_text}"
                        )
                else:
                    analysis_dict[cluster_key_inner][
                        "summary"
                    ] = "No subcluster analyses to summarize."
                    analysis_dict[cluster_key_inner]["summary_reasoning"] = ""

            # Create a combined_results dictionary for this set only
            single_summary = analysis_dict[cluster_key].get(
                "summary", "Single gene set annotation."
            )
            combined_results = {
                "themes_reasoning": "",
                "themes": single_summary,
                "analysis": analysis_dict,
                "pos_phen": params.pos_phen,
                "neg_phen": params.neg_phen,
            }

            safe_set_name = _safe_filename(cluster_key)
            outfile = f"{safe_set_name}.annotate"
            save_analysis_results(output_dir, outfile, combined_results)
            diag(f"Saved annotation report for {cluster_key} -> {outfile}.json / .html")

        end_time = time.time()
        duration_seconds = end_time - start_time
        duration_minutes = duration_seconds / 60
        diag(
            f"Main processing for 'annotate' method took {duration_minutes:.2f} minutes."
        )

    elif params.method == "lea":
        from coreenrich import lea_lm

        output_dir = params.output_dir
        outfile = "LEA_Cluster_Analysis"
        lea_results = lea_lm.main(params)

        with open(str(Path(output_dir) / "Cluster_Data.json"), "w") as file:
            json.dump(lea_results, file)

        prompts = []
        analysis_dict = {}

        # Generate prompts for each cluster
        for cluster_id, cluster_data in lea_results.items():
            cluster_prompt = generate_cluster_prompt(
                gene_sets=cluster_data["gene_sets"],
                gene_count=cluster_data["gene_count"],
                core_genes=cluster_data["core_genes"],
                direction=cluster_data["direction"],
            )
            prompts.append(cluster_prompt)

        # If using a local llama.cpp client, attempt a temporary recreation
        # based on the generated prompts. Changes are not persisted to the
        # fit cache; they are per-run safeguards only.
        if is_llamacpp:
            _ensure_temporary_nctx_for_prompts(client, repo_id, prompts, margin=64)

        # Initialize client and determine model type (applied earlier)
        start_time = time.time()

        # Process each cluster
        for idx, (current_cluster_id, current_cluster_data) in enumerate(
            lea_results.items()
        ):
            cluster_key = str(current_cluster_id)

            if current_cluster_data["gene_count"] == 0:
                diag(f"Skipping analysis for {cluster_key} as it has no genes.")
                analysis_dict[cluster_key] = handle_empty_cluster(cluster_key)
                continue

            # Generate analysis response
            analysis_dict[cluster_key] = generate_cluster_analysis(
                client,
                params.model,
                is_llamacpp,
                exact_model,
                current_cluster_data,
                prompts[idx],
                params,
            )

            transcript(f"Analysis for {cluster_key}")
            transcript(analysis_dict[cluster_key]["response"])
            if analysis_dict[cluster_key]["reasoning"]:
                transcript(
                    f"Reasoning for {cluster_key}:\n{analysis_dict[cluster_key]['reasoning']}"
                )

            # Perform self-assessment if enabled
            if params.self_assess and current_cluster_data["gene_count"] > 0:
                analysis_dict[cluster_key]["self_assessment"] = (
                    generate_self_assessment(
                        client,
                        params.model,
                        is_llamacpp,
                        exact_model,
                        cluster_key,
                        current_cluster_data,
                        analysis_dict[cluster_key]["response"],
                        params,
                    )
                )
                transcript(f"Self Assessment for {cluster_key}")
                transcript(analysis_dict[cluster_key]["self_assessment"]["response"])

        # Generate individual cluster summaries
        for cluster_key, data in analysis_dict.items():
            if (
                data.get("response")
                == "Analysis skipped: This cluster contained no shared genes."
            ):
                diag(f"Using predefined summary for empty cluster {cluster_key}.")
                continue

            if data.get("response"):
                summary_text, summary_reasoning = generate_cluster_summary(
                    client,
                    params.model,
                    is_llamacpp,
                    exact_model,
                    cluster_key,
                    data,
                    params,
                )
                analysis_dict[cluster_key]["summary_reasoning"] = summary_reasoning
                analysis_dict[cluster_key]["summary"] = extract_summary_from_response(
                    summary_text, cluster_key
                )
                transcript(
                    f"Generated Summary for {cluster_key}: {analysis_dict[cluster_key]['summary']}"
                )
            else:
                analysis_dict[cluster_key]["summary"] = "No response to summarize."
                analysis_dict[cluster_key]["summary_reasoning"] = ""

        # Collate individual summaries into an overall themes prompt
        downregulated_summaries = {}
        summaries = {}
        for cluster_key, data in analysis_dict.items():
            cluster_data = lea_results.get(cluster_key)
            if cluster_data and cluster_data.get("direction", 0) == -1:
                downregulated_summaries[cluster_key] = data.get(
                    "summary", "No summary available."
                )
            else:
                summaries[cluster_key] = data.get("summary", "No summary available.")

        themes_result = generate_overall_themes(
            client,
            params.model,
            is_llamacpp,
            exact_model,
            summaries,
            downregulated_summaries,
            params.pos_phen,
            params.neg_phen,
            params,
        )

        # Create a combined_results dictionary
        combined_results = {
            "themes_reasoning": themes_result["themes_reasoning"],
            "themes": themes_result["themes"],
            "analysis": analysis_dict,
            "pos_phen": params.pos_phen,
            "neg_phen": params.neg_phen,
        }

        end_time = time.time()
        duration_seconds = end_time - start_time
        duration_minutes = duration_seconds / 60
        diag(f"Main processing for 'lea' method took {duration_minutes:.2f} minutes.")

        save_analysis_results(output_dir, outfile, combined_results)

    elif params.method == "lera":
        if not params.gct:
            raise ValueError(
                "The --gct argument is required when --method lera is selected."
            )

        from coreenrich import lera_lm

        output_dir = params.output_dir
        outfile = "LERA_Analysis"

        log_timestamp("LERA main function.")
        lera_pos_results, lera_neg_results = lera_lm.main(params)

        with open(
            str(Path(output_dir) / "Residual_Positive_Cluster_Data.json"), "w"
        ) as file:
            json.dump(lera_pos_results, file)

        with open(
            str(Path(output_dir) / "Residual_Negative_Cluster_Data.json"), "w"
        ) as file:
            json.dump(lera_neg_results, file)

        prompts_upregulated = []
        prompts_downregulated = []
        analysis_dict = {}

        log_timestamp("Populating Prompts.")
        for cluster_id, cluster_data in lera_pos_results.items():
            cluster_prompt = generate_lera_cluster_prompt(
                "upregulated", cluster_data.get("core_genes")
            )
            prompts_upregulated.append((cluster_id, cluster_prompt))

        for cluster_id, cluster_data in lera_neg_results.items():
            cluster_prompt = generate_lera_cluster_prompt(
                "downregulated", cluster_data.get("core_genes")
            )
            prompts_downregulated.append((cluster_id, cluster_prompt))

        # If using a local llama.cpp client, attempt a temporary recreation
        # based on the generated LERA prompts. Changes are not persisted to
        # the fit cache; they are per-run safeguards only.
        if is_llamacpp:
            # pass only prompt objects to the helper (strip ids)
            all_prompts = [p for (_id, p) in (prompts_upregulated + prompts_downregulated)]
            _ensure_temporary_nctx_for_prompts(client, repo_id, all_prompts, margin=64)

        # Initialize client and determine model type (applied earlier)
        start_time = time.time()

        # Process upregulated clusters
        log_timestamp("Starting analysis for upregulated clusters.")
        for cluster_id, prompt in prompts_upregulated:
            analysis_key = f"Upregulated_Cluster_{cluster_id}"
            current_lera_cluster_data = lera_pos_results.get(cluster_id)

            if not current_lera_cluster_data or not current_lera_cluster_data.get(
                "core_genes"
            ):
                diag(f"Skipping analysis for {analysis_key} as it has no genes.")
                analysis_dict[analysis_key] = handle_empty_cluster(analysis_key)
                log_timestamp(f"Skipped analysis for {analysis_key} (no genes).")
                continue

            analysis_dict[analysis_key] = generate_cluster_analysis(
                client,
                params.model,
                is_llamacpp,
                exact_model,
                current_lera_cluster_data,
                prompt,
                params,
            )
            log_timestamp(f"Completed analysis for Upregulated Cluster {cluster_id}.")
            transcript(f"Analysis for {analysis_key}")
            transcript(analysis_dict[analysis_key]["response"])
            if analysis_dict[analysis_key]["reasoning"]:
                transcript(
                    f"Reasoning for {analysis_key}:\n{analysis_dict[analysis_key]['reasoning']}"
                )

        # Process downregulated clusters
        log_timestamp("Starting analysis for downregulated clusters.")
        for cluster_id, prompt in prompts_downregulated:
            analysis_key = f"Downregulated_Cluster_{cluster_id}"
            current_lera_cluster_data = lera_neg_results.get(cluster_id)

            if not current_lera_cluster_data or not current_lera_cluster_data.get(
                "core_genes"
            ):
                diag(f"Skipping analysis for {analysis_key} as it has no genes.")
                analysis_dict[analysis_key] = handle_empty_cluster(analysis_key)
                log_timestamp(f"Skipped analysis for {analysis_key} (no genes).")
                continue

            analysis_dict[analysis_key] = generate_cluster_analysis(
                client,
                params.model,
                is_llamacpp,
                exact_model,
                current_lera_cluster_data,
                prompt,
                params,
            )
            log_timestamp(f"Completed analysis for Downregulated Cluster {cluster_id}.")
            transcript(f"Analysis for {analysis_key}")
            transcript(analysis_dict[analysis_key]["response"])
            if analysis_dict[analysis_key]["reasoning"]:
                transcript(
                    f"Reasoning for {analysis_key}:\n{analysis_dict[analysis_key]['reasoning']}"
                )

        # Generate individual summaries for LERA clusters
        for cluster_key, data in analysis_dict.items():
            if (
                data.get("response")
                == "Analysis skipped: This cluster contained no shared genes."
            ):
                diag(f"Using predefined summary for empty LERA cluster {cluster_key}.")
                continue

            if data.get("response"):
                summary_text, summary_reasoning = generate_cluster_summary(
                    client,
                    params.model,
                    is_llamacpp,
                    exact_model,
                    cluster_key,
                    data,
                    params,
                )
                analysis_dict[cluster_key]["summary_reasoning"] = summary_reasoning
                analysis_dict[cluster_key]["summary"] = extract_summary_from_response(
                    summary_text, cluster_key
                )
                transcript(
                    f"Generated Summary for {cluster_key}: {analysis_dict[cluster_key]['summary']}"
                )
            else:
                analysis_dict[cluster_key]["summary"] = "No response to summarize."
                analysis_dict[cluster_key]["summary_reasoning"] = ""

        # Generate overall themes
        temp_lera_summaries = {
            key_in_dict: analysis_dict[key_in_dict].get(
                "summary", "No summary available."
            )
            for key_in_dict in analysis_dict
        }
        themes_result = generate_overall_themes(
            client,
            params.model,
            is_llamacpp,
            exact_model,
            temp_lera_summaries,
            {},
            params.pos_phen,
            params.neg_phen,
            params,
        )

        # Structure for LERA JSON output
        lera_combined_results = {
            "themes_reasoning": themes_result["themes_reasoning"],
            "themes": themes_result["themes"],
            "analysis": analysis_dict,
            "pos_phen": params.pos_phen,
            "neg_phen": params.neg_phen,
        }

        end_time = time.time()
        duration_seconds = end_time - start_time
        duration_minutes = duration_seconds / 60
        diag(f"Main processing for 'lera' method took {duration_minutes:.2f} minutes.")

        save_analysis_results(output_dir, outfile, lera_combined_results)

    else:
        raise ValueError(
            "Invalid method specified. Please choose 'lea', 'lera', or 'annotate'."
        )


def run_with_cleanup() -> None:
    """Run CLI ``main()`` and apply the same teardown as ``python project/coreenrich/runtime.py`` (staging dir, cache policy)."""
    try:
        main()
    finally:
        from coreenrich.utils import (
            GSEA_STAGING_REMOVAL_PATH as _GSEA_STAGING_REMOVAL_PATH,
        )

        staging = _GSEA_STAGING_REMOVAL_PATH
        if staging and os.path.isdir(staging):
            shutil.rmtree(staging, ignore_errors=True)
        if not _LAST_RUN_SAVE_MODEL_TO_CACHE:
            removed, _errors = remove_cached_model_artifacts(_LAST_RUN_MODEL)
            if removed > 0:
                diag(
                    f"Removed {removed} cached file(s) for model "
                        f"{resolve_model_name_from_catalog(_LAST_RUN_MODEL)} (save_model_to_cache=False)."
                )


if __name__ == "__main__":
    run_with_cleanup()
