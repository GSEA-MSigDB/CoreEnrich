# Parse the Leading Edge Analysis of a GSEA Run and perform an LM based analysis of each cluster of leading edge genes

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from importlib import metadata as importlib_metadata
from pathlib import Path


# Ensure all analysis plotting stays non-interactive/headless.
os.environ.setdefault("MPLBACKEND", "Agg")

from coreenrich.gguf_utils import (
    _model_cache_dir,
    _normalize_gguf_path,
    _path_is_regular_file,
    ensure_model_available,
    find_cached_gguf_for_repo,
    get_hf_token,
    remove_cached_model_artifacts,
)

from coreenrich.lea_io import (
    begin_run_log,
    diag,
    ensure_stdio_streams,
    log_timestamp,
    safe_output_stem,
    str_to_bool,
    transcript,
)
from coreenrich.run_progress import open_phase, progress_tick

from coreenrich.llama_policy import (
    get_bounded_temperature,
)
import coreenrich.option_specs as option_specs
# Helpers to compute/cache llama.cpp fit parameters when needed
from coreenrich.llama_fit import (
    align_context_capacity,
    align_context_request,
    apply_manual_fit_overrides,
    clear_cached_fit_for_model,
    compute_and_log_fit_for_model,
    fit_cache_key_for_artifact,
    get_cached_fit_for_model,
    iter_load_candidates,
    select_fallback_candidate,
    set_cached_fit_for_model,
    TemporaryNctxError,
)

# Directly use llama-cpp-python at initialization time instead of local wrappers.
from coreenrich.model_catalog import LLAMACPP_MODELS
from coreenrich.model_catalog import (
    get_downloaded_model_record,
    is_local_catalog_model,
    is_openai_model_name,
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
    partition_lera_theme_summaries,
    self_assess_system_prompt,
    summary_system_prompt,
    system_prompt,
    themes_system_prompt,
)
from coreenrich.response_utils import (
    extract_finish_reason,
    extract_proposed_name,
    extract_response_text,
    extract_summary_from_response,
    extract_usage,
    is_length_truncated,
    mark_completion,
    process_model_response,
)
from coreenrich.reportFormat import generate_report
from coreenrich.resource_limits import (
    CANCEL_REQUEST_FILENAME,
    ResourceLimitError,
    attach_run_budget,
    check_run_budget,
    clamp_cluster_max,
    clear_run_budget,
    consume_llm_call,
    ensure_llm_token_capacity,
    ensure_stage_call_capacity,
    record_llm_usage,
)
from coreenrich.run_provenance import build_run_provenance, file_sha256
from coreenrich.lea_paths import atomic_publish_text_pair, atomic_write_json
from coreenrich.staged_inference import (
    InferenceCheckpoint,
    claim_run_directory_lease,
    release_run_directory_lease,
    verified_complete_response,
    write_run_status,
)
from coreenrich.workflow import (
    ExternalServiceError,
    InputValidationError,
    ModelSetupError,
    OutputWriteError,
    PARTIAL_EXIT_CODE,
    ResourceWorkflowError,
    WorkflowError,
    analysis_run_status,
    preflight_method_inputs,
    required_data_transmission_services,
    require_nonempty_mapping,
    validate_run_inputs,
    workflow_control_marker,
    workflow_error_marker,
)
from coreenrich.token_utils import (
    InsufficientContextError,
    completion_reserve_for_prompt_tokens,
    count_chat_prompt_tokens,
    count_tokens_with_model,
    output_token_budget,
    required_nctx_for_prompt_tokens,
)

LENGTH_TRUNCATION_MAX_RETRIES = 2
# The OpenAI SDK's own ceiling is a 600 second read. Keep that, and fail
# quickly when the connection itself cannot be opened.
OPENAI_CLIENT_TIMEOUT_SECONDS = 600.0
OPENAI_CONNECT_TIMEOUT_SECONDS = 5.0

_WINDOWS_SUBPROCESS_PATCHED = False


def _ensure_windows_subprocess_headless() -> None:
    """Force hidden Windows child-process startup for runtime-only workers.

    Some dependency probes spawn subprocesses during first-time model
    initialization (fit computation, backend warm-up). Ensure those child
    processes do not create visible console windows.
    """
    global _WINDOWS_SUBPROCESS_PATCHED
    if _WINDOWS_SUBPROCESS_PATCHED or sys.platform != "win32":
        return

    original_popen = subprocess.Popen
    create_no_window = int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    startf_use_show_window = int(getattr(subprocess, "STARTF_USESHOWWINDOW", 0x1))
    sw_hide = 0

    class _HeadlessPopen(original_popen):
        def __init__(self, *args, **kwargs):
            flags = int(kwargs.get("creationflags", 0))
            kwargs["creationflags"] = flags | create_no_window
            startup_info = kwargs.get("startupinfo")
            if startup_info is None:
                startup_info = subprocess.STARTUPINFO()
            startup_info.dwFlags = int(getattr(startup_info, "dwFlags", 0)) | startf_use_show_window
            startup_info.wShowWindow = sw_hide
            kwargs["startupinfo"] = startup_info
            super().__init__(*args, **kwargs)

    subprocess.Popen = _HeadlessPopen
    _WINDOWS_SUBPROCESS_PATCHED = True


class WorkflowArgumentParser(argparse.ArgumentParser):
    """Route CLI usage errors through the typed workflow error contract."""

    def error(self, message: str) -> None:
        raise InputValidationError(f"Invalid command line: {message}")

_LAST_RUN_SAVE_MODEL_TO_CACHE = True
_LAST_RUN_MODEL = ""
_LAST_RUN_DOWNLOADED_MODEL = False
_LAST_RUN_LLAMA = None


def _retain_llama_client(client, is_llamacpp: bool) -> None:
    """Keep the live llama.cpp instance so teardown can close its mapping."""
    global _LAST_RUN_LLAMA
    if not is_llamacpp:
        _release_llama_client()
        return
    previous = _LAST_RUN_LLAMA
    _LAST_RUN_LLAMA = client
    if previous is not None and previous is not client:
        close_llama_instance(previous)


def _release_llama_client() -> None:
    """Close the retained llama.cpp instance, if one is still open."""
    global _LAST_RUN_LLAMA
    client = _LAST_RUN_LLAMA
    _LAST_RUN_LLAMA = None
    close_llama_instance(client)


def close_llama_instance(llm) -> None:
    """Best-effort close of a llama.cpp instance.

    ``__del__`` is not called. A failed ``close()`` must not run the
    destructor a second time.
    """
    if llm is None:
        return
    close = getattr(llm, "close", None)
    if not callable(close):
        return
    try:
        close()
    except Exception:
        return


def construct_llama(model_path: str, plan: dict, llama_cls=None):
    """Construct a llama.cpp context for ``plan``. Raises on failure."""
    if llama_cls is None:
        from llama_cpp import Llama as llama_cls
    kwargs = {}
    if plan.get("n_ctx") is not None:
        kwargs["n_ctx"] = int(plan["n_ctx"])
    if plan.get("n_gpu_layers") is not None:
        kwargs["n_gpu_layers"] = int(plan["n_gpu_layers"])
    if plan.get("n_batch") is not None:
        kwargs["n_batch"] = int(plan["n_batch"])
    return llama_cls(model_path=model_path, verbose=False, **kwargs)


def try_construct_llama_plans(
    model_path: str,
    fit: dict | None,
    llama_cls=None,
    model_compute: str | None = None,
):
    """Allocate a real context for the first viable candidate plan.

    Returns ``(instance, plan)``. Failed constructor attempts leave no live
    instance; the previous plan is not half-applied.
    """
    last_exc: Exception | None = None
    for plan in iter_load_candidates(fit, model_compute=model_compute):
        diag(f"Trying llama.cpp plan: {plan}")
        try:
            instance = construct_llama(model_path, plan, llama_cls=llama_cls)
            return instance, plan
        except Exception as exc:
            last_exc = exc
            diag(f"llama.cpp constructor failed for {plan}: {exc}")
            _collect_gc()
    if last_exc is not None:
        raise RuntimeError(
            f"Failed to construct llama.cpp model after trying fit candidates: {last_exc}"
        ) from last_exc
    raise RuntimeError("Failed to construct llama.cpp model: no fit candidates.")


def _collect_gc() -> None:
    try:
        import gc

        gc.collect()
    except Exception:
        pass


def swap_llama_transactional(
    old_llm,
    model_path: str,
    plan: dict,
    llama_cls=None,
    *,
    restore_plan: dict | None = None,
):
    """Release ``old_llm`` before allocating the replacement.

    Fit plans already occupy most of device memory, so constructing the new
    instance first OOMs even when the target plan would fit alone. On failure,
    rebuild ``restore_plan`` (the previous fit) so callers keep a usable client.

    Returns ``(new_llm, True)`` on success. On failure returns
    ``(restored, False)`` when the previous plan can be rebuilt, otherwise
    ``(None, False)``. The closed instance is not handed back.
    """
    close_llama_instance(old_llm)
    _collect_gc()
    try:
        new_llm = construct_llama(model_path, plan, llama_cls=llama_cls)
        return new_llm, True
    except Exception as exc:
        diag(f"Failed to construct replacement llama.cpp instance: {exc}")
        if restore_plan:
            try:
                restored = construct_llama(
                    model_path, restore_plan, llama_cls=llama_cls
                )
                return restored, False
            except Exception as restore_exc:
                diag(
                    "Failed to restore previous llama.cpp instance: "
                    f"{restore_exc}"
                )
        return None, False


def current_nctx(client) -> int:
    nctx_fn = getattr(client, "n_ctx", None)
    if callable(nctx_fn):
        try:
            return int(nctx_fn())
        except Exception:
            pass
    inner = getattr(client, "_llm", None)
    nctx_fn = getattr(inner, "n_ctx", None) if inner is not None else None
    if callable(nctx_fn):
        try:
            return int(nctx_fn())
        except Exception:
            pass
    fit = getattr(client, "_current_fit", None) or {}
    try:
        return int(fit.get("n_ctx") or 0)
    except Exception:
        return 0


def initialize_client(
    model: str,
    api_key: str = "",
    pre_downloaded_model_path: str | None = None,
    fit_params: dict | None = None,
    n_ctx_override: int | None = None,
    n_gpu_layers_override: int | None = None,
    model_compute: str | None = None,
) -> tuple:
    """
    Initialize the client based on the model type.

    Args:
        model (str): The model name (e.g., 'phi4' or OpenAI model name).
        api_key (str): API key for OpenAI models (if applicable).

    Returns:
        tuple: A tuple containing (client, is_llamacpp, model_name).
    """
    _ensure_windows_subprocess_headless()
    model = resolve_model_name_from_catalog(model)
    if not is_local_catalog_model(model) and not is_openai_model_name(model):
        raise ValueError(
            f"Unknown model {model!r}. Choose a catalog local model or an OpenAI model."
        )


    class _LlamaProxy:
        """Thin mutable proxy around a `llama_cpp.Llama` instance.

        Purpose: allow recreating the underlying binding with different
        fit params at runtime (used for step-down OOM recovery) while
        keeping a stable object reference for callers.
        """

        def __init__(
            self,
            model_path: str,
            llm,
            repo_id: str | None = None,
            current_fit: dict | None = None,
            chat_template_kwargs: dict | None = None,
            fit_candidates: list | None = None,
            fit_cache_key: str | None = None,
        ):
            self._llm = llm
            self.model_path = model_path
            self.repo_id = repo_id
            self._current_fit = current_fit or {}
            self.chat_template_kwargs = dict(chat_template_kwargs or {})
            self.fit_cache_key = fit_cache_key
            self._fit_candidates = [
                c for c in (fit_candidates or []) if isinstance(c, dict)
            ]

        def recreate(self, n_gpu_layers: int | None = None, n_ctx: int | None = None, n_batch: int | None = None) -> bool:
            """Recreate the underlying `Llama` instance with new fit kwargs.

            Frees the live GPU context before allocating the replacement so
            scale-up does not require two full models in VRAM. On failure the
            previous plan is restored when possible. Returns True on success.
            """
            restore_plan = dict(self._current_fit or {})
            restore_plan.pop("fit", None)
            plan = dict(restore_plan)
            if n_ctx is not None:
                plan["n_ctx"] = int(n_ctx)
            if n_gpu_layers is not None:
                plan["n_gpu_layers"] = int(n_gpu_layers)
            if n_batch is not None:
                plan["n_batch"] = int(n_batch)
            plan.pop("fit", None)
            diag(f"Recreating Llama backend: {plan}")
            new_llm, ok = swap_llama_transactional(
                self._llm,
                self.model_path,
                plan,
                restore_plan=restore_plan or None,
            )
            self._llm = new_llm
            if not ok:
                return False
            self._current_fit = {
                "n_ctx": plan.get("n_ctx"),
                "n_gpu_layers": plan.get("n_gpu_layers"),
                "n_batch": plan.get("n_batch"),
            }
            return True

        def create_chat_completion(self, *args, **kwargs):
            return self._llm.create_chat_completion(*args, **kwargs)

        def tokenize(self, *args, **kwargs):
            return self._llm.tokenize(*args, **kwargs)

        def n_ctx(self):
            inner = getattr(self._llm, "n_ctx", None)
            if callable(inner):
                try:
                    return int(inner())
                except Exception:
                    pass
            try:
                return int((self._current_fit or {}).get("n_ctx") or 0)
            except Exception:
                return 0

        def __getattr__(self, name):
            return getattr(self._llm, name)


    if model in LLAMACPP_MODELS:
        model_config = LLAMACPP_MODELS[model]
        repo_id = model_config.get("repo_id")
        filename = model_config.get("filename")
        persist_validated_fit = (
            fit_params is None
            and n_ctx_override is None
            and n_gpu_layers_override is None
            and (model_compute or "automatic").strip().lower() == "automatic"
        )
        model_path = (
            find_cached_gguf_for_repo(repo_id, filename, cache_dir=_model_cache_dir())
            if repo_id and filename
            else None
        )
        if pre_downloaded_model_path and model_path:
            supplied = _normalize_gguf_path(pre_downloaded_model_path)
            if supplied != _normalize_gguf_path(model_path):
                raise ModelSetupError(
                    "The prepared model path does not match the verified artifact record."
                )
        if model_path:
            diag(f"Using verified cached GGUF: {model_path}")
        else:
            raise FileNotFoundError(
                f"GGUF missing for {repo_id}/{filename}. Callers must download the model first."
            )

        if not _path_is_regular_file(model_path):
            raise FileNotFoundError(f"GGUF missing after download: {model_path}")

        fit_cache_key = None
        if repo_id and filename:
            record = get_downloaded_model_record(repo_id, filename) or {}
            try:
                fit_cache_key = fit_cache_key_for_artifact(
                    repo_id,
                    filename,
                    record.get("revision"),
                    record.get("sha256"),
                )
            except ValueError:
                fit_cache_key = None

        if fit_params is None and fit_cache_key:
            try:
                cached = get_cached_fit_for_model(fit_cache_key)
                if cached is not None:
                    fit_params = cached
                    diag(f"Using cached fit for {repo_id}/{filename}: {fit_params}")
                else:
                    diag(f"Computing fit for {repo_id}/{filename}...")
                    try:
                        parsed = compute_and_log_fit_for_model(fit_cache_key, model_path)
                        if parsed:
                            fit_params = parsed
                            diag(f"Computed fit for {repo_id}/{filename}")
                    except Exception as _e:
                        diag(f"Failed to compute fit for {repo_id}/{filename}: {_e}")
            except Exception as _e:
                diag(f"Error loading/creating fit for {repo_id}/{filename}: {_e}")

        fit_params = apply_manual_fit_overrides(
            fit_params,
            n_ctx=n_ctx_override,
            n_gpu_layers=n_gpu_layers_override,
            model_compute=model_compute,
        )

        try:
            llm, plan = try_construct_llama_plans(
                model_path, fit_params, model_compute=model_compute
            )
        except TemporaryNctxError as exc:
            raise ModelSetupError(str(exc)) from exc
        except Exception:
            if persist_validated_fit and fit_cache_key:
                try:
                    clear_cached_fit_for_model(fit_cache_key)
                except Exception as cache_exc:
                    diag(f"Failed to clear rejected llama.cpp fit: {cache_exc}")
            raise
        if persist_validated_fit and fit_cache_key and fit_params and plan.get("n_ctx"):
            loaded_layers = int(plan.get("n_gpu_layers") or 0)
            loaded_nctx = int(plan.get("n_ctx") or 0)
            validated_fit = dict(fit_params)
            validated_fit.update(
                {"n_gpu_layers": loaded_layers, "n_ctx": loaded_nctx}
            )
            try:
                set_cached_fit_for_model(fit_cache_key, validated_fit)
                fit_params = validated_fit
                diag(
                    "Saved validated llama.cpp load plan: "
                    f"layers={loaded_layers}, n_ctx={loaded_nctx}"
                )
            except Exception as exc:
                diag(f"Failed to save validated llama.cpp load plan: {exc}")
        current_fit = {
            "n_ctx": plan.get("n_ctx"),
            "n_gpu_layers": plan.get("n_gpu_layers"),
            "n_batch": plan.get("n_batch"),
        }
        chat_template_kwargs = model_config.get("chat_template_kwargs")
        if not isinstance(chat_template_kwargs, dict):
            chat_template_kwargs = {}
        try:
            proxy = _LlamaProxy(
                model_path,
                llm,
                repo_id=repo_id,
                current_fit=current_fit,
                chat_template_kwargs=chat_template_kwargs,
                fit_candidates=list((fit_params or {}).get("candidates") or []),
                fit_cache_key=fit_cache_key,
            )
            return proxy, True, model
        except Exception:
            try:
                setattr(llm, "model_path", model_path)
            except Exception:
                pass
            try:
                setattr(llm, "chat_template_kwargs", chat_template_kwargs)
            except Exception:
                pass
            try:
                setattr(llm, "fit_cache_key", fit_cache_key)
            except Exception:
                pass
            return llm, True, model

    if api_key:
        from openai import OpenAI

        import httpx

        client = OpenAI(
            api_key=api_key,
            timeout=httpx.Timeout(
                OPENAI_CLIENT_TIMEOUT_SECONDS,
                connect=OPENAI_CONNECT_TIMEOUT_SECONDS,
            ),
        )
        try:
            setattr(client, "model_path", None)
        except Exception:
            pass
        return client, False, model

    raise ValueError("Please provide an API Key to access OpenAI Models.")


def _ensure_clean_llama_client(client):
    """Reset Python and native KV/SWA state before an independent prompt."""
    llama = getattr(client, "_llm", client)
    llama.reset()


def _llamacpp_nonstreaming_completion(client, gen_kwargs: dict):
    """Call llama.cpp once without streaming."""
    kwargs = {key: value for key, value in gen_kwargs.items() if value is not None}
    consume_llm_call()
    return client.create_chat_completion(**kwargs)


def _llamacpp_create_chat_completion_streaming(client, gen_kwargs: dict, stream_to_transcript: bool = True) -> dict:
    """Call `create_chat_completion` on a llama.cpp client with
    streaming support.

    Behaviour:
    - If the binding supports `stream=True`, iterate the returned stream,
      emit incremental text to `transcript()` and accumulate a final
      text blob.
    - If the binding rejects ``stream=True``, fall back to one non-streaming
      call.
    - If iteration fails after native generation starts, propagate the error.
      The llama context may be invalid and must be recreated before reuse.

    Always return a response dict compatible with the previous
    non-streaming shape: `{'choices': [{'message': {'content': full_text}}]}`
    when streaming was used.

    llama-cpp-python (0.3.x) follows the OpenAI stream shape: content chunks
    have ``finish_reason: None``; the last chunk has an empty delta and
    ``finish_reason`` of ``stop`` or ``length``. Drain the iterator so that
    trailing chunk is not dropped.
    """
    # Prepare kwargs and prefer streaming when possible.
    kwargs = dict(gen_kwargs or {})
    if "stream" not in kwargs:
        kwargs["stream"] = True

    try:
        consume_llm_call()
        stream_or_resp = client.create_chat_completion(**kwargs)
    except TypeError:
        # Binding rejected 'stream' kwarg; try non-streaming call.
        return _llamacpp_nonstreaming_completion(client, gen_kwargs)

    # If the binding returned an immediate dict (non-streaming), return it.
    if isinstance(stream_or_resp, dict):
        return stream_or_resp

    # Otherwise treat it as an iterator of chunks.
    parts: list[str] = []
    finish_reason = ""
    stream_usage: dict = {}
    try:
        for chunk in stream_or_resp:
            check_run_budget()
            fr = extract_finish_reason(chunk)
            if fr:
                finish_reason = fr
            chunk_usage = extract_usage(chunk)
            if chunk_usage:
                stream_usage = chunk_usage
            chunk_text = _stream_chunk_text(chunk)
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
    except ResourceLimitError:
        raise
    except Exception as e:
        diag(
            f"Stream iteration failed: {e}; "
            "discarding the context before retry."
        )
        raise

    full_text = "".join(parts)
    reason = finish_reason
    if not full_text and not reason:
        reason = "empty"
    result = {
        "choices": [{
            "message": {"content": full_text},
            "finish_reason": reason,
        }]
    }
    if stream_usage:
        result["usage"] = stream_usage
    return result


def _stream_chunk_text(chunk) -> str:
    """Visible delta/message text from one llama.cpp / OpenAI stream chunk."""
    if not isinstance(chunk, dict):
        return ""
    choices = chunk.get("choices") or []
    if choices:
        c0 = choices[0]
        if isinstance(c0, dict):
            delta = c0.get("delta")
            if isinstance(delta, dict):
                d = delta.get("content") or delta.get("text")
                if d:
                    return str(d)
            message = c0.get("message")
            if isinstance(message, dict):
                d = message.get("content") or message.get("text")
                if d:
                    return str(d)
    t = chunk.get("text")
    return str(t) if t else ""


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
    chat_template_kwargs = getattr(client, "chat_template_kwargs", None)
    if not isinstance(chat_template_kwargs, dict):
        chat_template_kwargs = {}
    prompt_tokens = count_chat_prompt_tokens(
        system_prompt,
        user_prompt,
        client=client if is_llamacpp else None,
        model=model,
        chat_template_kwargs=chat_template_kwargs,
    )

    def _finalize_response(response):
        if is_llamacpp:
            generation_fit = (
                response.get("_coreenrich_generation_fit")
                if isinstance(response, dict)
                else None
            )
            if not isinstance(generation_fit, dict):
                generation_fit = dict(
                    getattr(client, "_current_fit", None) or {}
                )
                live_nctx = current_nctx(client)
                if live_nctx:
                    generation_fit["n_ctx"] = int(live_nctx)
            try:
                setattr(client, "_last_generation_fit", dict(generation_fit))
            except Exception:
                pass
        usage = extract_usage(response)
        if not usage:
            raw_text = extract_response_text(response, is_llamacpp)
            completion_tokens = count_tokens_with_model(
                raw_text,
                client=client if is_llamacpp else None,
                model=model,
            )
            usage = {
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(completion_tokens),
                "total_tokens": int(prompt_tokens + completion_tokens),
            }
            if isinstance(response, dict):
                response["usage"] = dict(usage)
        record_llm_usage(usage)
        return response

    try:
        if is_llamacpp:
            repo_id = getattr(client, "repo_id", None)
            required_nctx = required_nctx_for_prompt_tokens(prompt_tokens)
            last_response = None
            for attempt in range(1 + LENGTH_TRUNCATION_MAX_RETRIES):
                # Ensure a clean llama.cpp context before each prompt to avoid
                # stale KV cache / prefix-match fallback behaviour.
                _ensure_clean_llama_client(client)
                try:
                    _ensure_nctx_for_required(client, repo_id, required_nctx)
                except TemporaryNctxError:
                    if last_response is not None:
                        diag(
                            "Cannot expand context after length truncation; "
                            "keeping the truncated response."
                        )
                        return last_response
                    raise
                n_ctx = current_nctx(client)
                try:
                    if n_ctx > 0:
                        output_token_budget(n_ctx, prompt_tokens)
                        capacity = int(n_ctx)
                    else:
                        capacity = required_nctx_for_prompt_tokens(prompt_tokens)
                except InsufficientContextError as exc:
                    if last_response is not None:
                        return last_response
                    raise ModelSetupError(str(exc)) from exc
                ensure_llm_token_capacity(capacity)

                # Prefer a streaming call (if supported) to allow live run output
                # to be populated as tokens arrive. We aggregate the streamed
                # chunks and return a response object with the same shape as
                # the non-streaming binding so downstream code is unchanged.
                gen_kwargs = {k: v for k, v in common_kwargs.items() if v is not None}
                response = _llamacpp_create_chat_completion_streaming(
                    client, gen_kwargs, stream_to_transcript=True
                )
                last_response = _finalize_response(response)
                if (
                    not is_length_truncated(last_response)
                    or attempt == LENGTH_TRUNCATION_MAX_RETRIES
                ):
                    return last_response
                reserve = completion_reserve_for_prompt_tokens(prompt_tokens)
                next_required = max(
                    int(required_nctx), int(n_ctx or 0) + int(reserve)
                )
                try:
                    grew = _ensure_nctx_for_required(
                        client,
                        repo_id,
                        next_required,
                        preferred_nctx=max(next_required, int(n_ctx or 0) * 2),
                    )
                except TemporaryNctxError as exc:
                    diag(
                        "Output truncated for length and no larger context "
                        f"candidate is available: {exc}"
                    )
                    return last_response
                if not grew or current_nctx(client) <= int(n_ctx or 0):
                    diag(
                        "Output truncated for length and no larger context "
                        "candidate is available."
                    )
                    return last_response
                diag(
                    "Output truncated for length; retrying with a larger context window."
                )
                required_nctx = next_required
            return last_response
        model_name = model
        completion_budget = completion_reserve_for_prompt_tokens(prompt_tokens)
        last_response = None
        for attempt in range(1 + LENGTH_TRUNCATION_MAX_RETRIES):
            ensure_llm_token_capacity(prompt_tokens + int(completion_budget))
            consume_llm_call()
            response = client.chat.completions.create(
                model=model_name,
                seed=seed,
                temperature=bounded_temp,
                response_format={"type": "text"},
                messages=messages,
                max_completion_tokens=int(completion_budget),
            )
            last_response = _finalize_response(response)
            if (
                not is_length_truncated(last_response)
                or attempt == LENGTH_TRUNCATION_MAX_RETRIES
            ):
                return last_response
            next_budget = int(completion_budget) * 2
            diag(
                "Output truncated for length "
                f"(max_completion_tokens={completion_budget}); "
                f"retrying with {next_budget}."
            )
            completion_budget = next_budget
        return last_response
    except ResourceLimitError:
        raise
    except Exception as exc:
        diag(f"Model generation failed: {exc}")
        if is_llamacpp:
            diag("llama.cpp runtime error.")
            try:
                resp = _attempt_stepdown_and_retry_llama(
                    client, model, common_kwargs, exc, prompt_tokens=prompt_tokens
                )
                if resp is not None:
                    return _finalize_response(resp)
            except ResourceLimitError:
                raise
            except Exception as _e:
                diag(f"Step-down retry failed: {_e}")
        raise


def _attempt_stepdown_and_retry_llama(
    client, model: str, common_kwargs: dict, exc: Exception, prompt_tokens: int = 0
):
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

        candidates = _fit_candidates_for_client(client, repo_id)
        if not candidates:
            diag(f"No fit candidates for {repo_id}")
            return None

        fit_cache_key = getattr(client, "fit_cache_key", None)
        cached = (
            get_cached_fit_for_model(fit_cache_key) or {}
            if fit_cache_key
            else {}
        )
        cur_layers = None
        if hasattr(client, "_current_fit") and client._current_fit:
            cur_layers = int(client._current_fit.get("n_gpu_layers", cached.get("n_gpu_layers", 0) or 0) or 0)
        else:
            cur_layers = int(cached.get("n_gpu_layers", 0) or 0)

        required_nctx = (
            required_nctx_for_prompt_tokens(prompt_tokens) if prompt_tokens else 0
        )
        target_nctx = max(
            align_context_request(required_nctx) if required_nctx else 0,
            current_nctx(client),
        )
        to_try = list(candidates)
        has_recreate = hasattr(client, "recreate")

        while to_try:
            pick = select_fallback_candidate(
                to_try, target_nctx, cur_layers, raise_on_insufficient_cpu=False
            )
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
            if target_nctx and cand_nctx < target_nctx:
                try:
                    to_try.remove(pick)
                except Exception:
                    pass
                continue

            fallback_nctx = target_nctx or cand_nctx
            diag(
                "Trying fallback: "
                f"n_gpu_layers={cand_layers}, n_ctx={fallback_nctx} "
                f"(capacity {cand_nctx})"
            )

            recreated = False
            if has_recreate:
                try:
                    recreated = client.recreate(
                        n_gpu_layers=cand_layers, n_ctx=fallback_nctx
                    )
                except Exception as e:
                    diag(f"Recreation failed: {e}")
                    recreated = False
                if not recreated:
                    diag("Fallback reconstruct failed; trying next candidate.")
                    try:
                        to_try.remove(pick)
                    except Exception:
                        pass
                    continue

            try:
                gen_kwargs = {k: v for k, v in common_kwargs.items() if v is not None}
                if has_recreate:
                    resp = _llamacpp_create_chat_completion_streaming(client, gen_kwargs, stream_to_transcript=True)
                else:
                    from llama_cpp import Llama

                    temp_llm = Llama(
                        model_path=model_path,
                        n_gpu_layers=cand_layers,
                        n_ctx=fallback_nctx,
                    )
                    try:
                        resp = _llamacpp_create_chat_completion_streaming(temp_llm, gen_kwargs, stream_to_transcript=True)
                    finally:
                        close_llama_instance(temp_llm)

                diag(
                    f"Fallback succeeded: layers={cand_layers}, n_ctx={fallback_nctx}"
                )
                if isinstance(resp, dict):
                    resp["_coreenrich_generation_fit"] = {
                        "n_gpu_layers": cand_layers,
                        "n_ctx": fallback_nctx,
                    }
                return resp
            except ResourceLimitError:
                raise
            except Exception as e2:
                diag(f"Fallback failed: {e2}; trying next candidate.")
                try:
                    to_try.remove(pick)
                except Exception:
                    pass
                continue

        diag("Exhausted fallback candidates.")
        return None
    except ResourceLimitError:
        raise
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
    try:
        raw_response_obj = generate_chat_response(
            client=client,
            model=exact_model if is_llamacpp else model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            seed=seed,
            temp=temp,
            is_llamacpp=is_llamacpp,
        )
    except (WorkflowError, ResourceLimitError):
        raise
    except Exception as exc:
        if is_llamacpp:
            raise ModelSetupError(
                "Local model generation failed after configured retries; "
                "review run.log for native runtime diagnostics."
            ) from exc
        raise ExternalServiceError(
            "Hosted model generation failed; verify network access, API "
            "credentials, model availability, and service status."
        ) from exc

    raw_response_text = extract_response_text(raw_response_obj, is_llamacpp)
    processed_content = mark_completion(
        process_model_response(raw_response_text), raw_response_obj
    )
    usage = extract_usage(raw_response_obj)
    if usage:
        processed_content["usage"] = usage
    if processed_content.get("incomplete"):
        diag(
            "Incomplete model response "
            f"(finish_reason={processed_content.get('finish_reason')!r})."
        )
    return processed_content, raw_response_text


def _copy_response_metadata(
    target: dict, processed: dict, *, prefix: str = ""
) -> None:
    finish_reason = processed.get("finish_reason")
    refusal = processed.get("refusal")
    usage = processed.get("usage")
    if finish_reason:
        target[f"{prefix}finish_reason"] = finish_reason
    if refusal:
        target[f"{prefix}refusal"] = refusal
    if isinstance(usage, dict) and usage:
        target[f"{prefix}usage"] = dict(usage)
    if processed.get("incomplete"):
        target[f"{prefix}incomplete"] = True
        if prefix:
            target["incomplete"] = True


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


def _required_nctx_from_prompt_obj(client, prompt_obj) -> int:
    text, meta = _prompt_to_text_and_meta(prompt_obj)
    system = ""
    if isinstance(meta, dict):
        system = meta.get("system_prompt") or ""
    tokens = count_chat_prompt_tokens(
        system,
        text or "",
        client=client,
        chat_template_kwargs=getattr(client, "chat_template_kwargs", None),
    )
    return required_nctx_for_prompt_tokens(tokens)


def _fit_candidates_for_client(client, repo_id) -> list[dict]:
    """Return the live candidate table, preferring the client stash over cache."""
    def normalize(candidates) -> list[dict]:
        normalized = []
        for candidate in candidates or []:
            if not isinstance(candidate, dict):
                continue
            item = dict(candidate)
            item["n_ctx"] = align_context_capacity(item.get("n_ctx", 0) or 0)
            normalized.append(item)
        return normalized

    stashed = getattr(client, "_fit_candidates", None)
    if isinstance(stashed, list) and stashed:
        return normalize(stashed)
    fit_cache_key = getattr(client, "fit_cache_key", None)
    cached = (
        get_cached_fit_for_model(fit_cache_key) or {}
        if fit_cache_key
        else {}
    )
    cands = normalize(cached.get("candidates"))
    if cands:
        return cands
    model_path = getattr(client, "model_path", None)
    if not repo_id or not model_path:
        return []
    try:
        fresh = compute_and_log_fit_for_model(repo_id, model_path) or {}
    except Exception as exc:
        diag(f"Failed to compute fit for n_ctx override: {exc}")
        return []
    return normalize(fresh.get("candidates"))


def _ensure_nctx_for_required(
    client,
    repo_id,
    required_nctx: int,
    *,
    preferred_nctx: int | None = None,
) -> bool:
    """Temporarily recreate ``client`` when current n_ctx is below ``required_nctx``.

    Does NOT persist changes to the fit cache. Returns True if recreation
    succeeded (temporary), False otherwise. Raises TemporaryNctxError for
    fatal cases where CPU-only n_ctx is insufficient. ``preferred_nctx`` may
    request additional growth after output truncation, but is always clamped
    to the selected candidate's estimated capacity.
    """
    if not required_nctx:
        return False
    if not hasattr(client, "recreate"):
        diag("Client lacks recreate(); skipping prompt-fit override.")
        return False
    if not repo_id:
        diag("Missing repo ID; skipping prompt-fit override.")
        return False

    cur_layers: int | None = None
    cur_nctx = 0
    try:
        if hasattr(client, "_current_fit") and client._current_fit:
            if client._current_fit.get("n_gpu_layers") is not None:
                cur_layers = int(client._current_fit["n_gpu_layers"])
            cur_nctx = int(client._current_fit.get("n_ctx", 0) or 0)
    except Exception:
        cur_layers = None
        cur_nctx = 0
    live_nctx = current_nctx(client)
    if live_nctx:
        cur_nctx = live_nctx
    if cur_nctx and cur_nctx >= required_nctx:
        return False

    fit_cache_key = getattr(client, "fit_cache_key", None)
    cached = (
        get_cached_fit_for_model(fit_cache_key) or {}
        if fit_cache_key
        else {}
    )
    if cur_layers is None:
        try:
            if cached.get("n_gpu_layers") is not None:
                cur_layers = int(cached["n_gpu_layers"])
        except Exception:
            cur_layers = None
    if not cur_nctx:
        try:
            cur_nctx = int(cached.get("n_ctx", 0) or 0)
        except Exception:
            cur_nctx = 0
    if cur_nctx and cur_nctx >= required_nctx:
        return False
    if cur_layers is None:
        cur_layers = 0

    candidates = _fit_candidates_for_client(client, repo_id)
    if not candidates:
        try:
            primary_ctx = int(cached.get("n_ctx") or cur_nctx or 0)
            primary_layers = int(
                cached.get("n_gpu_layers")
                if cached.get("n_gpu_layers") is not None
                else cur_layers or 0
            )
        except Exception:
            primary_ctx = int(cur_nctx or 0)
            primary_layers = int(cur_layers or 0)
        if primary_ctx > 0:
            candidates = [{"n_gpu_layers": primary_layers, "n_ctx": primary_ctx}]
        else:
            diag("No candidates in cached fit; skipping override.")
            return False

    required_nctx = align_context_request(required_nctx)
    desired_nctx = align_context_request(
        max(int(required_nctx), int(preferred_nctx or required_nctx))
    )
    eligible_capacities = [
        int(c.get("n_ctx", 0) or 0)
        for c in candidates
        if (
            int(c.get("n_gpu_layers", 0) or 0) < cur_layers
            or (
                cur_layers == 0
                and int(c.get("n_gpu_layers", 0) or 0) == 0
            )
        )
    ]
    allocation_nctx = (
        desired_nctx
        if any(capacity >= desired_nctx for capacity in eligible_capacities)
        else int(required_nctx)
    )

    to_try = list(candidates)
    while to_try:
        pick = select_fallback_candidate(
            to_try, allocation_nctx, cur_layers, raise_on_insufficient_cpu=False
        )
        if pick is None:
            diag(f"No candidate found for required n_ctx {allocation_nctx}.")
            return False
        cand_layers = int(pick.get("n_gpu_layers", 0) or 0)
        cand_nctx = int(pick.get("n_ctx", 0) or 0)
        if cand_layers == 0 or cand_nctx < allocation_nctx:
            break
        diag(
            f"Applying override: layers={cand_layers}, n_ctx={allocation_nctx} "
            f"(candidate capacity {cand_nctx})"
        )
        try:
            ok = client.recreate(
                n_gpu_layers=cand_layers, n_ctx=allocation_nctx
            )
            if ok:
                diag("Temporary context recreation succeeded.")
                return True
            diag("Temporary recreation failed; trying next candidate.")
        except Exception as e:
            diag(f"Temporary recreation error: {e}; trying next candidate.")
        try:
            to_try.remove(pick)
        except ValueError:
            break

    cpu_candidates = [
        c for c in candidates
        if c.get("n_gpu_layers") == 0 and c.get("n_ctx", 0) > 0
    ]
    if not cpu_candidates:
        raise TemporaryNctxError(
            "No suitable override candidate (including CPU-only) available; aborting to avoid OOM.")

    cpu_pick = max(cpu_candidates, key=lambda x: x.get("n_ctx", 0))
    cpu_nctx = int(cpu_pick.get("n_ctx", 0) or 0)
    if cpu_nctx < allocation_nctx:
        raise TemporaryNctxError(
            f"Required prompt size ({allocation_nctx}) exceeds CPU-only n_ctx")

    diag(
        f"Applying CPU-only override: layers=0, n_ctx={allocation_nctx} "
        f"(candidate capacity {cpu_nctx})"
    )
    try:
        ok = client.recreate(n_gpu_layers=0, n_ctx=allocation_nctx)
        if ok:
            diag("Temporary CPU-only recreation succeeded.")
            return True
        raise RuntimeError("Temporary recreation with CPU-only candidate failed")
    except Exception as e:
        raise RuntimeError(f"CPU-only recreation failed: {e}")


def _ensure_temporary_nctx_for_prompts(client, repo_id, prompt_objs) -> bool:
    """Temporarily recreate `client` to accommodate prompts' token needs.

    Token counts prefer the loaded GGUF tokenizer when the client exposes
    ``tokenize``. Does NOT persist changes to the fit cache.
    """
    iterable = prompt_objs.values() if isinstance(prompt_objs, dict) else prompt_objs
    required_nctx = 0
    for item in iterable:
        cand = item
        if isinstance(item, (list, tuple)) and len(item) > 1:
            cand = item[1]
        required_nctx = max(required_nctx, _required_nctx_from_prompt_obj(client, cand))
    return _ensure_nctx_for_required(client, repo_id, required_nctx)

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
        "analysis_status": "not_applicable",
        "self_assessment": {"status": "not_applicable"},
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


def resolve_runtime_secrets(params) -> None:
    """Fill empty --key / --hf_token from environment variables."""
    key = (getattr(params, "key", None) or "").strip()
    if not key:
        params.key = (
            os.environ.get(option_specs.OPENAI_KEY_ENV)
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
    else:
        params.key = key
    hf_token = (getattr(params, "hf_token", None) or "").strip()
    if not hf_token:
        params.hf_token = (
            os.environ.get(option_specs.HF_TOKEN_ENV)
            or os.environ.get("HF_TOKEN")
            or ""
        ).strip()
    else:
        params.hf_token = hf_token


_EXCLUDED_RUN_PARAM_KEYS = frozenset(
    {"key", "hf_token", "run_budget", "model_identity", "resume"}
)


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
    atomic_write_json(path, run_params_to_dict(params))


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


def begin_run_workspace(
    method: str,
    input_path: str,
    params,
    *,
    resume_dir: str | Path | None = None,
    lease_already_claimed: bool = False,
) -> str:
    """Create a fresh workspace or exclusively reuse one validated run directory."""
    if resume_dir is None:
        try:
            output_dir = setup_output_directory(method, input_path)
        except OSError as exc:
            raise OutputWriteError(
                f"Could not create the {method} run directory: {exc}"
            ) from exc
    else:
        path = Path(resume_dir).expanduser().resolve()
        if not path.is_dir():
            raise InputValidationError(f"Resume directory does not exist: {path}")
        output_dir = str(path)
    if not lease_already_claimed:
        claim_run_directory_lease(
            output_dir,
            resume=resume_dir is not None,
        )
    params.output_dir = output_dir
    cancel_path = Path(output_dir) / CANCEL_REQUEST_FILENAME
    try:
        cancel_path.unlink(missing_ok=True)
    except OSError as exc:
        raise OutputWriteError(
            f"Could not clear a stale cancellation request in {output_dir}: {exc}"
        ) from exc
    attach_run_budget(params, cancel_path=cancel_path)
    try:
        begin_run_log(output_dir, append=resume_dir is not None)
        if resume_dir is None:
            save_run_params(output_dir, params)
    except OSError as exc:
        raise OutputWriteError(
            f"Could not initialize run artifacts in {output_dir}: {exc}"
        ) from exc
    diag(workflow_control_marker("output_dir", path=str(Path(output_dir).resolve())))
    diag(f"{method} output directory: {output_dir}")
    return output_dir


def restore_resume_params(params) -> Path | None:
    """Load the original non-secret CLI parameters for ``--resume``."""
    raw = getattr(params, "resume", None)
    if not raw:
        return None
    run_dir = Path(raw).expanduser().resolve()
    if not run_dir.is_dir():
        raise InputValidationError(f"Resume directory does not exist: {run_dir}")
    params_path = run_dir / "params.json"
    try:
        saved = json.loads(params_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise InputValidationError(
            f"Resume requires the original params.json in {run_dir}."
        ) from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise InputValidationError(
            f"Could not read resume parameters {params_path}: {exc}"
        ) from exc
    if not isinstance(saved, dict):
        raise InputValidationError(f"Malformed resume parameters: {params_path}")

    key = getattr(params, "key", "") or ""
    hf_token = getattr(params, "hf_token", "") or ""
    for name, value in saved.items():
        if name in {"key", "hf_token", "run_budget", "model_identity", "resume"}:
            continue
        setattr(params, name, value)
    params.key = key
    params.hf_token = hf_token
    params.resume = str(run_dir)
    params.output_dir = str(run_dir)
    return run_dir


def _installed_version(distribution: str) -> str | None:
    try:
        return importlib_metadata.version(distribution)
    except importlib_metadata.PackageNotFoundError:
        return None


def _build_model_identity(
    params,
    *,
    is_llamacpp: bool,
    exact_model: str,
    repo_id: str | None,
    model_path: str | None,
    client,
) -> dict:
    identity = {
        "requested": str(getattr(params, "model", "") or ""),
        "canonical": str(resolve_model_name_from_catalog(params.model) or ""),
        "exact_model": str(exact_model or ""),
        "backend": "llama.cpp" if is_llamacpp else "openai",
        "seed": int(getattr(params, "seed", 0)),
        "temperature": float(getattr(params, "temp", 0.0)),
    }
    if is_llamacpp:
        catalog_cfg = LLAMACPP_MODELS.get(identity["canonical"]) or {}
        record = get_downloaded_model_record(
            str(repo_id or ""),
            str(catalog_cfg.get("filename") or "") or None,
        ) or {}
        revision = str(record.get("revision") or "")
        digest = str(record.get("sha256") or "")
        if not revision or len(digest) != 64:
            raise ModelSetupError(
                "Local model identity is missing an immutable revision or SHA-256; "
                "refusing an unreproducible run."
            )
        try:
            stat_result = Path(str(model_path or "")).stat()
            stored_size = int(record.get("size"))
            stored_mtime = int(record.get("mtime_ns"))
        except (OSError, TypeError, ValueError):
            stat_result = None
            stored_size = None
            stored_mtime = None
        unchanged = (
            stat_result is not None
            and stored_size == int(stat_result.st_size)
            and stored_mtime == int(stat_result.st_mtime_ns)
        )
        if unchanged:
            actual_digest = digest
        else:
            try:
                actual_digest = file_sha256(str(model_path or ""))
            except OSError as exc:
                raise ModelSetupError(
                    f"Could not hash the local model artifact {model_path}: {exc}"
                ) from exc
        if actual_digest.lower() != digest.lower():
            raise ModelSetupError(
                "Local model content no longer matches its recorded SHA-256; "
                "remove the cached model and download it again."
            )
        active_fit = dict(getattr(client, "_current_fit", None) or {})
        generation_fit = dict(
            getattr(client, "_last_generation_fit", None) or active_fit
        )
        identity.update(
            {
                "repo_id": str(repo_id or ""),
                "filename": str(record.get("filename") or Path(model_path or "").name),
                "revision": revision,
                "sha256": actual_digest,
                "size": record.get("size"),
                "llama_cpp_python": _installed_version("llama-cpp-python"),
                "fit": generation_fit,
                "active_fit": active_fit,
            }
        )
    else:
        identity.update(
            {
                "provider": "OpenAI",
                "openai_python": _installed_version("openai"),
                "identity_note": (
                    "Hosted model identity is the provider model identifier; "
                    "weights and serving revision are not exposed."
                ),
            }
        )
    return identity


def save_analysis_results(
    output_dir: str, outfile: str, combined_results: dict, params=None
) -> str:
    """
    Save analysis results to JSON and HTML files.

    Args:
        output_dir (str): Output directory path
        outfile (str): Output filename (without extension)
        combined_results (dict): Combined analysis results
    """
    try:
        payload = dict(combined_results)
        run_status = analysis_run_status(payload)
        payload["run_status"] = run_status
        if run_status == "partial":
            payload["incomplete"] = True
        if params is not None and "provenance" not in payload:
            payload["provenance"] = build_run_provenance(
                params,
                [
                    getattr(params, "zip", None),
                    getattr(params, "gct", None),
                ],
                analysis_payload=payload,
            )
        payload["generation_id"] = uuid.uuid4().hex
        json_content = json.dumps(payload, indent=2) + "\n"
        html_content = generate_report(payload)
        atomic_publish_text_pair(
            Path(output_dir) / f"{outfile}.json",
            json_content,
            Path(output_dir) / f"{outfile}.html",
            html_content,
        )
    except Exception as exc:
        raise OutputWriteError(
            f"Could not write report {outfile!r} in {output_dir}: {exc}"
        ) from exc
    return run_status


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
    _copy_response_metadata(result, processed_content)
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
    core_genes = current_cluster_data.get("core_genes") or {}
    gene_count = current_cluster_data.get("gene_count")
    if gene_count is None:
        gene_count = len(core_genes)
    cluster_self_assess_prompt_obj = generate_self_assessment_prompt(
        int(gene_count),
        core_genes,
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
    _copy_response_metadata(result, processed_content)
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
    result = generate_cluster_summary_result(
        client,
        model,
        is_llamacpp,
        exact_model,
        cluster_key,
        analysis_data,
        params,
    )
    _copy_response_metadata(analysis_data, result, prefix="summary_")
    return result["response"].strip(), result["reasoning"]


def generate_cluster_summary_result(
    client,
    model: str,
    is_llamacpp: bool,
    exact_model: str,
    cluster_key: str,
    analysis_data: dict,
    params,
) -> dict:
    """Return a normalized, checkpointable summary response."""
    summary_prompt_ind_obj = generate_individual_cluster_summary_prompt(
        cluster_key, analysis_data
    )
    summary_prompt_text, prompt_meta = _prompt_to_text_and_meta(
        summary_prompt_ind_obj
    )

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

    result = _normalized_processed_result(
        processed_summary,
        prompt=summary_prompt_text,
    )
    if prompt_meta:
        normalized = _normalize_prompt_meta(prompt_meta)
        result["prompt_tokens"] = normalized["prompt_tokens"]
        result["system_prompt"] = prompt_meta.get("system_prompt")
        result["system_tokens"] = normalized["system_tokens"]
        result["total_tokens"] = normalized["total_tokens"]
    return result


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
    undirected_summaries: dict | None = None,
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
        summaries,
        downregulated_summaries,
        pos_phen,
        neg_phen,
        undirected_summaries or {},
    )
    overall_prompt_text, _ = _prompt_to_text_and_meta(overall_prompt_obj)

    processed_overall_themes, _ = _query_and_process(
        client,
        model,
        is_llamacpp,
        exact_model,
        themes_system_prompt,
        overall_prompt_text,
        params.seed,
        params.temp,
    )

    result = _normalized_processed_result(
        processed_overall_themes,
        prompt=overall_prompt_text,
    )
    result.update({
        "themes_reasoning": processed_overall_themes.get("reasoning", ""),
        "themes": processed_overall_themes["response"],
    })
    _copy_response_metadata(result, processed_overall_themes, prefix="themes_")
    return result


def prepare_lera_theme_request(analysis_dict, params) -> dict:
    """Partition LERA summaries by residual direction for the themes call."""
    upregulated, downregulated = partition_lera_theme_summaries(analysis_dict)
    return {
        "upregulated": upregulated,
        "downregulated": downregulated,
        "pos_phen": getattr(params, "pos_phen", "") or "",
        "neg_phen": getattr(params, "neg_phen", "") or "",
    }


def _run_checkpointed_response(
    checkpoint: InferenceCheckpoint,
    params,
    *,
    stage: str,
    item_key: str,
    system_prompt_text: str,
    user_prompt_text: str,
    producer,
) -> dict:
    cached = checkpoint.completed_result(
        stage,
        item_key,
        system_prompt=system_prompt_text,
        user_prompt=user_prompt_text,
    )
    if cached is not None:
        diag(f"Resuming completed {stage} item {item_key}.")
        return cached
    try:
        result = producer()
    except Exception as exc:
        checkpoint.record_failure(
            stage,
            item_key,
            exc,
            budget=getattr(params, "run_budget", None),
        )
        raise
    checkpoint.record_result(
        stage,
        item_key,
        system_prompt=system_prompt_text,
        user_prompt=user_prompt_text,
        result=result,
        budget=getattr(params, "run_budget", None),
    )
    return result


def _pending_stage_jobs(
    checkpoint: InferenceCheckpoint,
    jobs: list[dict],
) -> list[dict]:
    pending: list[dict] = []
    for job in jobs:
        cached = checkpoint.completed_result(
            job["stage"],
            job["item_key"],
            system_prompt=job["system_prompt"],
            user_prompt=job["user_prompt"],
        )
        if cached is None:
            pending.append(job)
        else:
            job["cached_result"] = cached
    return pending


def _gate_materialized_stage(stage: str, pending_jobs: list[dict]) -> None:
    if pending_jobs:
        ensure_stage_call_capacity(stage, len(pending_jobs))


def _normalized_processed_result(processed: dict, *, prompt: str = "") -> dict:
    result = {
        "prompt": prompt,
        "response": processed.get("response") or "",
        "reasoning": processed.get("reasoning") or "",
    }
    _copy_response_metadata(result, processed)
    return result


def is_verified_annotate_integration(entry: object) -> bool:
    """Require explicit complete integration metadata before assessment."""
    if not isinstance(entry, dict):
        return False
    normalized = {
        "response": entry.get("integration_response"),
        "finish_reason": entry.get("integration_finish_reason"),
        "refusal": entry.get("integration_refusal"),
        "incomplete": (
            entry.get("integration_incomplete") is True
            or entry.get("incomplete") is True
        ),
    }
    return verified_complete_response(normalized)


def _refresh_final_model_identity(
    params,
    *,
    client,
    is_llamacpp: bool,
    exact_model: str,
    repo_id: str | None,
    model_path: str | None,
) -> None:
    """Refresh final local fit after prompt-driven context recreation/fallback."""
    prior = getattr(params, "model_identity", None)
    if isinstance(prior, dict):
        repo_id = repo_id or prior.get("repo_id")
        model_path = model_path or getattr(client, "model_path", None)
    params.model_identity = _build_model_identity(
        params,
        is_llamacpp=is_llamacpp,
        exact_model=exact_model,
        repo_id=repo_id,
        model_path=model_path,
        client=client,
    )


def _partial_directional_results(
    analysis_dict: dict,
    params,
    *,
    stage: str,
    message: str,
) -> dict:
    return {
        "themes_reasoning": "",
        "themes": f"Analysis stopped during {stage}; resume this run to continue.",
        "analysis": analysis_dict,
        "pos_phen": params.pos_phen,
        "neg_phen": params.neg_phen,
        "incomplete": True,
        "inference_status": {
            "status": "partial",
            "stage": stage,
            "message": " ".join(str(message).splitlines()).strip(),
        },
    }


def _publish_partial_directional(
    output_dir: str,
    outfile: str,
    analysis_dict: dict,
    params,
    *,
    stage: str,
    pending_items: list[str],
    message: str,
) -> None:
    save_analysis_results(
        output_dir,
        outfile,
        _partial_directional_results(
            analysis_dict,
            params,
            stage=stage,
            message=message,
        ),
        params,
    )
    write_run_status(
        output_dir,
        method=params.method,
        status="partial",
        stage=stage,
        pending_items=pending_items,
        message=message,
    )


def _publish_annotate_reports(
    output_dir: str,
    clusters: dict,
    analysis_by_set: dict,
    output_stems: dict[str, str],
    params,
    *,
    partial: bool,
    stage: str,
    pending_items: list[str] | None = None,
    message: str = "",
) -> list[dict]:
    records: list[dict] = []
    for set_name, cluster in clusters.items():
        entry = analysis_by_set.get(set_name)
        if not isinstance(entry, dict):
            entry = {
                "prompt": "",
                "response": "",
                "reasoning": "",
                "summary": "Analysis has not completed.",
                "summary_reasoning": "",
                "subcluster_analyses": {},
                "incomplete": True,
            }
        combined = {
            "themes_reasoning": "",
            "themes": entry.get("summary") or "Single gene set annotation.",
            "analysis": {set_name: entry},
            "set_name": set_name,
            "set_description": cluster.get("description", ""),
            "pos_phen": params.pos_phen,
            "neg_phen": params.neg_phen,
        }
        if partial:
            combined["incomplete"] = True
            combined["inference_status"] = {
                "status": "partial",
                "stage": stage,
                "message": " ".join(str(message).splitlines()).strip(),
            }
        outfile = f"{output_stems[set_name]}.annotate"
        report_status = save_analysis_results(
            output_dir,
            outfile,
            combined,
            params,
        )
        records.append(
            {
                "set_name": set_name,
                "description": cluster.get("description", ""),
                "html": f"{outfile}.html",
                "json": f"{outfile}.json",
                "status": report_status,
            }
        )
    manifest_status = (
        "partial"
        if partial or any(record["status"] == "partial" for record in records)
        else "complete"
    )
    atomic_write_json(
        Path(output_dir) / "annotate-reports.json",
        {
            "schema_version": 1,
            "run_status": manifest_status,
            "expected_reports": len(clusters),
            "reports": records,
        },
    )
    write_run_status(
        output_dir,
        method=params.method,
        status=manifest_status,
        stage=stage,
        pending_items=pending_items,
        message=message,
    )
    return records


def build_argument_parser() -> WorkflowArgumentParser:
    """Return the analysis CLI parser."""
    parser = WorkflowArgumentParser(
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
        "--nes-mode",
        "--nes_mode",
        dest="nes_mode",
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
        "--temperature",
        "--temp",
        dest="temp",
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
        "--organism",
        type=str,
        default=option_specs.ORGANISM_SPEC.parser_default,
        choices=list(option_specs.ORGANISM_SPEC.choices),
        help=option_specs.ORGANISM_SPEC.help,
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
    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help=(
            "Resume an existing run directory after validating its checkpoint, "
            "inputs, and original scientific parameters."
        ),
    )
    return parser


def main() -> int:
    """Main function to parse arguments and perform the analysis."""
    ensure_stdio_streams()
    from coreenrich.lea_paths import begin_network_session

    begin_network_session()
    parser = build_argument_parser()

    # Parse arguments
    params = parser.parse_args()
    resume_dir = restore_resume_params(params)
    if resume_dir is not None:
        claim_run_directory_lease(resume_dir, resume=True)
    resolve_runtime_secrets(params)
    validation_phase = open_phase("Input validation", "checking files and settings")
    try:
        validate_run_inputs(params)
        preflight = preflight_method_inputs(params)
        from coreenrich.option_specs import ensure_organism

        ensure_organism(params, preflight.get("genes", []))
        params.external_data_services = list(
            required_data_transmission_services(params)
        )
        params.cluster_max = clamp_cluster_max(params.cluster_max)
    except Exception:
        validation_phase.fail()
        raise
    else:
        validation_phase.succeed()
    global _LAST_RUN_SAVE_MODEL_TO_CACHE, _LAST_RUN_MODEL, _LAST_RUN_DOWNLOADED_MODEL
    _LAST_RUN_SAVE_MODEL_TO_CACHE = bool(params.save_model_to_cache)
    _LAST_RUN_MODEL = str(params.model or "")
    _LAST_RUN_DOWNLOADED_MODEL = False

    run_partial = False
    checkpoint: InferenceCheckpoint | None = None

    init_phase = open_phase("Initialization", "configuration loaded")
    try:
        run_input_path = _resolve_run_input_path(params)
        if run_input_path:
            if resume_dir is not None:
                checkpoint = InferenceCheckpoint.resume(resume_dir, params)
            begin_run_workspace(
                params.method,
                run_input_path,
                params,
                resume_dir=resume_dir,
                lease_already_claimed=resume_dir is not None,
            )
            if checkpoint is None:
                checkpoint = InferenceCheckpoint.create(
                    params.output_dir,
                    params,
                    budget=params.run_budget,
                )
            else:
                checkpoint.restore_budget(params.run_budget)
    except Exception:
        init_phase.fail()
        raise
    else:
        init_phase.succeed()

    # Simple runtime suggestion: detect system and provide a recommended model run config.
    hf_token_sanitized = get_hf_token(params.hf_token)
    model_path = None
    repo_id = None
    model_phase = open_phase("Model availability", str(params.model or "model"))
    try:
        # Ensure GGUF/model file is cached first (required). We only need the
        # model file for initialization; do not probe system resources or
        # compute a load plan — rely on llama.cpp's `fit` behaviour instead.
        canonical = resolve_model_name_from_catalog(params.model)
        cfg = LLAMACPP_MODELS.get(canonical) or {}
        repo_id = cfg.get("repo_id")
        filename = cfg.get("filename")
        model_path = None
        if repo_id and filename:
            model_path = find_cached_gguf_for_repo(
                repo_id, filename, cache_dir=_model_cache_dir()
            )
            if model_path:
                diag(f"Using cached GGUF for required model: {model_path}")
            else:
                diag(f"Downloading required model files for: {filename!r} from: repo={repo_id!r}")
                try:
                    from coreenrich.model_download import format_transfer

                    def _download_progress(done: int, total: int | None) -> None:
                        progress_tick(
                            format_transfer(done, total),
                            completed=done if total else None,
                            total=total,
                        )

                    from coreenrich.resource_limits import run_cancellation_event

                    model_path = ensure_model_available(
                        repo_id,
                        filename,
                        token=hf_token_sanitized,
                        cache_dir=_model_cache_dir(),
                        on_event=lambda _event, line: diag(line),
                        on_progress=_download_progress,
                        cancel_event=run_cancellation_event(),
                    )
                    _LAST_RUN_DOWNLOADED_MODEL = True
                    diag(f"GGUF downloaded: {model_path}")
                except Exception as _e:
                    diag(f"Required GGUF download failed: {_e}")
                    raise ModelSetupError(
                        f"Failed to download required model {filename} from {repo_id}: {_e}"
                    ) from _e
    except WorkflowError:
        model_phase.fail()
        raise
    except Exception as _e:
        model_phase.fail()
        diag(f"Model download/prepare failed: {_e}")
        diag(traceback.format_exc())
        raise ModelSetupError(f"Model download/prepare failed: {_e}") from _e
    else:
        model_phase.succeed()

    # Single early client initialization for the selected model/mode (fail-fast).
    is_llamacpp = False
    exact_model = params.model
    # Initialize the client; fit params are loaded from the unified cache
    # when present, otherwise they are computed once, persisted, and used.
    init_model_phase = open_phase("Model initialization", str(params.model or ""))
    try:
        client, is_llamacpp, exact_model = initialize_client(
            params.model,
            params.key,
            pre_downloaded_model_path=model_path,
            n_ctx_override=getattr(params, "n_ctx", None),
            n_gpu_layers_override=getattr(params, "n_gpu_layers", None),
            model_compute=getattr(params, "model_compute", None),
        )
        _retain_llama_client(client, is_llamacpp)
    except WorkflowError:
        init_model_phase.fail()
        raise
    except Exception as exc:
        init_model_phase.fail()
        diag(traceback.format_exc())
        raise ModelSetupError(
            f"Could not initialize model {params.model!r}: {exc}"
        ) from exc
    else:
        init_model_phase.succeed()
    model_identity = _build_model_identity(
        params,
        is_llamacpp=is_llamacpp,
        exact_model=exact_model,
        repo_id=repo_id,
        model_path=model_path,
        client=client,
    )
    params.model_identity = model_identity
    diag(f"Initialized client: is_llamacpp={is_llamacpp}, model={exact_model}")

    # Main Methods
    # Perform Simple Annotation
    if (
        params.zip
        and params.zip.lower().endswith(".gmt")
        and params.method == "annotate"
    ):
        from coreenrich.gsea_parse import parse_gmt_file
        from coreenrich.option_specs import ensure_organism, geneinfo_fetches_annotations
        from coreenrich.utils import (
            annotation_or_unavailable,
            clean_gene_summaries,
            get_gene_summaries_for_params,
            load_humannet_for_params,
            subcluster_genes,
        )

        output_dir = params.output_dir

        gmt_rows = parse_gmt_file(params.zip)
        all_members = [gene for _, _, members in gmt_rows for gene in members]
        ensure_organism(params, all_members)

        lea_results = {}
        for set_name, description, members in gmt_rows:
            if geneinfo_fetches_annotations(params.geneinfo):
                raw = get_gene_summaries_for_params(members, params)
                if (getattr(params, "geneinfo", "full") or "").strip().lower() == "short":
                    core = {
                        g: annotation_or_unavailable(raw, g) for g in members
                    }
                else:
                    cleaned, *_ = clean_gene_summaries(raw, threshold=0.8)
                    core = {
                        g: annotation_or_unavailable(cleaned, g) for g in members
                    }
            else:
                core = {g: "" for g in members}

            lea_results[set_name] = {
                "gene_sets": [set_name],
                "description": description,
                "gene_count": len(members),
                "core_genes": core,
            }
        # Persist gene context for post-hoc self-assessment (temp GMT may be gone).
        atomic_write_json(Path(output_dir) / "Cluster_Data.json", lea_results)

        # Initialize client and determine model type (applied earlier)
        start_time = time.time()

        # Load HumanNet network once for subclustering
        diag("Loading HumanNet network for subclustering...")
        humannet_graph = load_humannet_for_params(params)

        output_stems: dict[str, str] = {}
        stem_owners: dict[str, str] = {}
        for set_name in lea_results:
            stem = safe_output_stem(set_name)
            prior = stem_owners.get(stem)
            if prior is not None and prior != set_name:
                raise OutputWriteError(
                    "Distinct gene-set names produced the same report filename "
                    f"stem: {prior!r} and {set_name!r}."
                )
            stem_owners[stem] = set_name
            output_stems[set_name] = stem

        if checkpoint is None:
            raise WorkflowError("Inference checkpoint was not initialized.")

        analysis_by_set: dict[str, dict] = {}
        subcluster_jobs: list[dict] = []

        def publish_annotate_partial(stage, pending, message):
            checkpoint.mark_partial(
                stage=stage,
                pending_items=pending,
                message=message,
                budget=params.run_budget,
            )
            _refresh_final_model_identity(
                params,
                client=client,
                is_llamacpp=is_llamacpp,
                exact_model=exact_model,
                repo_id=repo_id,
                model_path=model_path,
            )
            _publish_annotate_reports(
                output_dir,
                lea_results,
                analysis_by_set,
                output_stems,
                params,
                partial=True,
                stage=stage,
                pending_items=pending,
                message=message,
            )

        for set_name, cluster_data in lea_results.items():
            cluster_key = str(set_name)
            if cluster_data["gene_count"] == 0:
                analysis_by_set[cluster_key] = handle_empty_cluster(
                    cluster_key,
                    is_annotation=True,
                )
                continue
            diag(f"Performing subclustering for {cluster_key}...")
            subclusters = subcluster_genes(
                cluster_id=cluster_key,
                core_genes=cluster_data["core_genes"],
                humannet_graph=humannet_graph,
                max_subclusters=getattr(params, "cluster_max", 3),
                allow_semantic_fallback=(params.geneinfo == "full"),
                seed=getattr(params, "seed", 42),
                subcluster_graph_dir=output_dir,
                subcluster_graph_prefix=f"{output_stems[cluster_key]}.annotate",
            )
            analysis_by_set[cluster_key] = {
                "prompt": f"Cluster analyzed via {len(subclusters)} subclusters",
                "subcluster_analyses": {},
                "reasoning": "",
                "response": "",
            }
            if not subclusters:
                analysis_by_set[cluster_key]["summary"] = (
                    "No subcluster analyses to summarize."
                )
                analysis_by_set[cluster_key]["summary_reasoning"] = ""
                continue
            for subcluster_id, subcluster_data in subclusters.items():
                prompt_obj = generate_cluster_annotation_prompt(
                    gene_sets=cluster_data["gene_sets"],
                    gene_count=subcluster_data["gene_count"],
                    core_genes=subcluster_data["genes"],
                    direction=0,
                )
                prompt_text, prompt_meta = _prompt_to_text_and_meta(prompt_obj)
                subcluster_jobs.append(
                    {
                        "stage": "subcluster",
                        "item_key": json.dumps(
                            [cluster_key, str(subcluster_id)],
                            separators=(",", ":"),
                        ),
                        "system_prompt": annotation_subcluster_system_prompt,
                        "user_prompt": prompt_text,
                        "prompt_obj": prompt_obj,
                        "prompt_meta": prompt_meta,
                        "set_name": cluster_key,
                        "subcluster_id": str(subcluster_id),
                        "gene_count": int(subcluster_data["gene_count"]),
                    }
                )

        def produce_subcluster(job):
            processed, _ = _query_and_process(
                client,
                params.model,
                is_llamacpp,
                exact_model,
                annotation_subcluster_system_prompt,
                job["user_prompt"],
                params.seed,
                params.temp,
            )
            result = _normalized_processed_result(
                processed,
                prompt=job["user_prompt"],
            )
            result["gene_count"] = job["gene_count"]
            if job["prompt_meta"]:
                normalized = _normalize_prompt_meta(job["prompt_meta"])
                result["prompt_tokens"] = normalized["prompt_tokens"]
                result["system_prompt"] = job["prompt_meta"].get("system_prompt")
                result["system_tokens"] = normalized["system_tokens"]
                result["total_tokens"] = normalized["total_tokens"]
            return result

        pending_subclusters = _pending_stage_jobs(checkpoint, subcluster_jobs)
        annotation_phase = open_phase(
            "Cluster annotation", f"{len(subcluster_jobs)} subclusters"
        )
        try:
            _gate_materialized_stage(
                "Annotate subcluster analysis",
                pending_subclusters,
            )
            if is_llamacpp and pending_subclusters:
                _ensure_temporary_nctx_for_prompts(
                    client,
                    repo_id,
                    [job["prompt_obj"] for job in pending_subclusters],
                )
            for index, job in enumerate(subcluster_jobs, start=1):
                progress_tick(
                    f"{job['set_name']} / {job['subcluster_id']}",
                    completed=index,
                    total=len(subcluster_jobs),
                )
                result = job.get("cached_result")
                if result is None:
                    result = _run_checkpointed_response(
                        checkpoint,
                        params,
                        stage="subcluster",
                        item_key=job["item_key"],
                        system_prompt_text=job["system_prompt"],
                        user_prompt_text=job["user_prompt"],
                        producer=lambda job=job: produce_subcluster(job),
                    )
                analysis_by_set[job["set_name"]]["subcluster_analyses"][
                    job["subcluster_id"]
                ] = result
                if not verified_complete_response(result):
                    annotation_phase.fail()
                    publish_annotate_partial(
                        "subcluster",
                        [job["item_key"]],
                        "A subcluster response was incomplete.",
                    )
                    return PARTIAL_EXIT_CODE
        except Exception as exc:
            annotation_phase.fail()
            publish_annotate_partial(
                "subcluster",
                [job["item_key"] for job in pending_subclusters],
                str(exc),
            )
            raise
        else:
            annotation_phase.succeed()

        integration_jobs: list[dict] = []
        for cluster_key, entry in analysis_by_set.items():
            if entry.get("analysis_status") == "not_applicable" or entry.get("summary"):
                continue
            if not entry.get("subcluster_analyses"):
                entry["summary"] = "No subcluster analyses to summarize."
                entry["summary_reasoning"] = ""
                continue
            prompt_obj = generate_individual_cluster_summary_annotation_prompt(
                cluster_key,
                entry,
                params.pos_phen,
                params.neg_phen,
            )
            prompt_text, prompt_meta = _prompt_to_text_and_meta(prompt_obj)
            integration_jobs.append(
                {
                    "stage": "integration",
                    "item_key": cluster_key,
                    "system_prompt": annotation_integration_system_prompt,
                    "user_prompt": prompt_text,
                    "prompt_meta": prompt_meta,
                }
            )

        def produce_integration(job):
            processed, _ = _query_and_process(
                client,
                params.model,
                is_llamacpp,
                exact_model,
                annotation_integration_system_prompt,
                job["user_prompt"],
                params.seed,
                params.temp,
            )
            result = _normalized_processed_result(
                processed,
                prompt=job["user_prompt"],
            )
            if job["prompt_meta"]:
                normalized = _normalize_prompt_meta(job["prompt_meta"])
                result["prompt_tokens"] = normalized["prompt_tokens"]
                result["system_prompt"] = job["prompt_meta"].get("system_prompt")
                result["system_tokens"] = normalized["system_tokens"]
                result["total_tokens"] = normalized["total_tokens"]
            return result

        pending_integrations = _pending_stage_jobs(checkpoint, integration_jobs)
        integration_phase = open_phase(
            "Set integration", f"{len(integration_jobs)} gene sets"
        )
        try:
            _gate_materialized_stage(
                "Annotate integration",
                pending_integrations,
            )
            for index, job in enumerate(integration_jobs, start=1):
                cluster_key = job["item_key"]
                progress_tick(
                    cluster_key,
                    completed=index,
                    total=len(integration_jobs),
                )
                result = job.get("cached_result")
                if result is None:
                    result = _run_checkpointed_response(
                        checkpoint,
                        params,
                        stage="integration",
                        item_key=cluster_key,
                        system_prompt_text=job["system_prompt"],
                        user_prompt_text=job["user_prompt"],
                        producer=lambda job=job: produce_integration(job),
                    )
                entry = analysis_by_set[cluster_key]
                entry["integration_prompt"] = job["user_prompt"]
                entry["integration_response"] = result.get("response") or ""
                entry["summary_reasoning"] = result.get("reasoning") or ""
                _copy_response_metadata(entry, result, prefix="integration_")
                if job["prompt_meta"]:
                    entry["integration_prompt_tokens"] = result.get(
                        "prompt_tokens", 0
                    )
                    entry["integration_system_prompt"] = result.get(
                        "system_prompt", ""
                    )
                    entry["integration_system_tokens"] = result.get(
                        "system_tokens", 0
                    )
                    entry["integration_total_tokens"] = result.get(
                        "total_tokens", 0
                    )
                if not verified_complete_response(result):
                    entry["summary"] = "Integration response is incomplete."
                    integration_phase.fail()
                    publish_annotate_partial(
                        "integration",
                        [cluster_key],
                        f"Integration for {cluster_key} was incomplete.",
                    )
                    return PARTIAL_EXIT_CODE
                summary_text, proposed_name = extract_proposed_name(
                    result["response"].strip()
                )
                entry["summary"] = extract_summary_from_response(
                    summary_text,
                    cluster_key,
                )
                if proposed_name:
                    entry["proposed_name"] = proposed_name
        except Exception as exc:
            integration_phase.fail()
            publish_annotate_partial(
                "integration",
                [job["item_key"] for job in pending_integrations],
                str(exc),
            )
            raise
        else:
            integration_phase.succeed()

        assessment_jobs: list[dict] = []
        if params.self_assess:
            for cluster_key, entry in analysis_by_set.items():
                if not is_verified_annotate_integration(entry):
                    continue
                integration_response = entry["integration_response"]
                cluster_data = lea_results[cluster_key]
                prompt_obj = generate_self_assessment_prompt(
                    int(cluster_data["gene_count"]),
                    cluster_data.get("core_genes") or {},
                    integration_response,
                )
                prompt_text, _ = _prompt_to_text_and_meta(prompt_obj)
                assessment_jobs.append(
                    {
                        "stage": "assessment",
                        "item_key": cluster_key,
                        "system_prompt": self_assess_system_prompt,
                        "user_prompt": prompt_text,
                        "cluster_data": cluster_data,
                    }
                )

        pending_assessments = _pending_stage_jobs(checkpoint, assessment_jobs)
        if assessment_jobs:
            assessment_phase = open_phase(
                "Self-assessment", f"{len(assessment_jobs)} gene sets"
            )
            try:
                _gate_materialized_stage(
                    "Annotate assessment",
                    pending_assessments,
                )
                for index, job in enumerate(assessment_jobs, start=1):
                    cluster_key = job["item_key"]
                    progress_tick(
                        f"self-assessment {cluster_key}",
                        completed=index,
                        total=len(assessment_jobs),
                    )
                    result = job.get("cached_result")
                    if result is None:
                        result = _run_checkpointed_response(
                            checkpoint,
                            params,
                            stage="assessment",
                            item_key=cluster_key,
                            system_prompt_text=job["system_prompt"],
                            user_prompt_text=job["user_prompt"],
                            producer=lambda job=job: generate_self_assessment(
                                client,
                                params.model,
                                is_llamacpp,
                                exact_model,
                                job["item_key"],
                                job["cluster_data"],
                                analysis_by_set[job["item_key"]][
                                    "integration_response"
                                ],
                                params,
                            ),
                        )
                    analysis_by_set[cluster_key]["self_assessment"] = result
                    if not verified_complete_response(result):
                        assessment_phase.fail()
                        publish_annotate_partial(
                            "assessment",
                            [cluster_key],
                            f"Self-assessment for {cluster_key} was incomplete.",
                        )
                        return PARTIAL_EXIT_CODE
            except Exception as exc:
                assessment_phase.fail()
                publish_annotate_partial(
                    "assessment",
                    [job["item_key"] for job in pending_assessments],
                    str(exc),
                )
                raise
            else:
                assessment_phase.succeed()

        _refresh_final_model_identity(
            params,
            client=client,
            is_llamacpp=is_llamacpp,
            exact_model=exact_model,
            repo_id=repo_id,
            model_path=model_path,
        )
        report_records = _publish_annotate_reports(
            output_dir,
            lea_results,
            analysis_by_set,
            output_stems,
            params,
            partial=False,
            stage="complete",
        )
        checkpoint.finalize(params.run_budget)
        if any(record["status"] == "partial" for record in report_records):
            run_partial = True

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
        lea_results = require_nonempty_mapping(lea_lm.main(params), what="LEA")
        atomic_write_json(Path(output_dir) / "Cluster_Data.json", lea_results)

        if checkpoint is None:
            raise WorkflowError("Inference checkpoint was not initialized.")
        analysis_dict = {}
        lea_context_by_key = {
            str(cluster_id): cluster_data
            for cluster_id, cluster_data in lea_results.items()
        }
        start_time = time.time()

        def publish_lea_partial(stage, pending, message):
            checkpoint.mark_partial(
                stage=stage,
                pending_items=pending,
                message=message,
                budget=params.run_budget,
            )
            _refresh_final_model_identity(
                params,
                client=client,
                is_llamacpp=is_llamacpp,
                exact_model=exact_model,
                repo_id=repo_id,
                model_path=model_path,
            )
            _publish_partial_directional(
                output_dir,
                outfile,
                analysis_dict,
                params,
                stage=stage,
                pending_items=pending,
                message=message,
            )

        analysis_jobs: list[dict] = []
        for cluster_id, cluster_data in lea_results.items():
            cluster_key = str(cluster_id)
            if cluster_data["gene_count"] == 0:
                analysis_dict[cluster_key] = handle_empty_cluster(cluster_key)
                continue
            prompt_obj = generate_cluster_prompt(
                gene_sets=cluster_data["gene_sets"],
                gene_count=cluster_data["gene_count"],
                core_genes=cluster_data["core_genes"],
                direction=cluster_data["direction"],
            )
            prompt_text, _ = _prompt_to_text_and_meta(prompt_obj)
            analysis_jobs.append(
                {
                    "stage": "analysis",
                    "item_key": cluster_key,
                    "system_prompt": system_prompt,
                    "user_prompt": prompt_text,
                    "prompt_obj": prompt_obj,
                    "cluster_data": cluster_data,
                }
            )

        pending_analysis = _pending_stage_jobs(checkpoint, analysis_jobs)
        annotation_phase = open_phase(
            "Cluster annotation", f"{len(analysis_jobs)} clusters"
        )
        try:
            _gate_materialized_stage("LEA analysis", pending_analysis)
            if is_llamacpp and pending_analysis:
                _ensure_temporary_nctx_for_prompts(
                    client,
                    repo_id,
                    [job["prompt_obj"] for job in pending_analysis],
                )
            for idx, job in enumerate(analysis_jobs, start=1):
                cluster_key = job["item_key"]
                progress_tick(
                    cluster_key,
                    completed=idx,
                    total=len(analysis_jobs),
                )
                result = job.get("cached_result")
                if result is None:
                    result = _run_checkpointed_response(
                        checkpoint,
                        params,
                        stage="analysis",
                        item_key=cluster_key,
                        system_prompt_text=job["system_prompt"],
                        user_prompt_text=job["user_prompt"],
                        producer=lambda job=job: generate_cluster_analysis(
                            client,
                            params.model,
                            is_llamacpp,
                            exact_model,
                            job["cluster_data"],
                            job["prompt_obj"],
                            params,
                        ),
                    )
                analysis_dict[cluster_key] = result
                if not verified_complete_response(result):
                    annotation_phase.fail()
                    publish_lea_partial(
                        "analysis",
                        [cluster_key],
                        f"Model response for {cluster_key} was incomplete.",
                    )
                    return PARTIAL_EXIT_CODE

                transcript(f"Analysis for {cluster_key}")
                transcript(result["response"])
                if result.get("reasoning"):
                    transcript(
                        f"Reasoning for {cluster_key}:\n{result['reasoning']}"
                    )
        except Exception as exc:
            annotation_phase.fail()
            publish_lea_partial(
                "analysis",
                [job["item_key"] for job in pending_analysis],
                str(exc),
            )
            raise
        else:
            annotation_phase.succeed()

        assessment_jobs: list[dict] = []
        if params.self_assess:
            for cluster_key, data in analysis_dict.items():
                cluster_data = lea_context_by_key.get(cluster_key) or {}
                if not cluster_data.get("gene_count") or data.get(
                    "analysis_status"
                ) == "not_applicable":
                    continue
                prompt_obj = generate_self_assessment_prompt(
                    int(cluster_data["gene_count"]),
                    cluster_data.get("core_genes") or {},
                    data["response"],
                )
                prompt_text, _ = _prompt_to_text_and_meta(prompt_obj)
                assessment_jobs.append(
                    {
                        "stage": "assessment",
                        "item_key": cluster_key,
                        "system_prompt": self_assess_system_prompt,
                        "user_prompt": prompt_text,
                        "cluster_data": cluster_data,
                    }
                )

        pending_assessments = _pending_stage_jobs(checkpoint, assessment_jobs)
        if assessment_jobs:
            assessment_phase = open_phase(
                "Self-assessment", f"{len(assessment_jobs)} clusters"
            )
            try:
                _gate_materialized_stage("LEA assessment", pending_assessments)
                for index, job in enumerate(assessment_jobs, start=1):
                    cluster_key = job["item_key"]
                    progress_tick(
                        f"self-assessment {cluster_key}",
                        completed=index,
                        total=len(assessment_jobs),
                    )
                    result = job.get("cached_result")
                    if result is None:
                        result = _run_checkpointed_response(
                            checkpoint,
                            params,
                            stage="assessment",
                            item_key=cluster_key,
                            system_prompt_text=job["system_prompt"],
                            user_prompt_text=job["user_prompt"],
                            producer=lambda job=job: generate_self_assessment(
                                client,
                                params.model,
                                is_llamacpp,
                                exact_model,
                                job["item_key"],
                                job["cluster_data"],
                                analysis_dict[job["item_key"]]["response"],
                                params,
                            ),
                        )
                    analysis_dict[cluster_key]["self_assessment"] = result
                    if not verified_complete_response(result):
                        assessment_phase.fail()
                        publish_lea_partial(
                            "assessment",
                            [cluster_key],
                            f"Self-assessment for {cluster_key} was incomplete.",
                        )
                        return PARTIAL_EXIT_CODE
                    transcript(f"Self Assessment for {cluster_key}")
                    transcript(result["response"])
            except Exception as exc:
                assessment_phase.fail()
                publish_lea_partial(
                    "assessment",
                    [job["item_key"] for job in pending_assessments],
                    str(exc),
                )
                raise
            else:
                assessment_phase.succeed()

        summary_jobs: list[dict] = []
        for cluster_key, data in analysis_dict.items():
            if data.get("analysis_status") == "not_applicable" or data.get("summary"):
                continue
            prompt_obj = generate_individual_cluster_summary_prompt(cluster_key, data)
            prompt_text, _ = _prompt_to_text_and_meta(prompt_obj)
            summary_jobs.append(
                {
                    "stage": "summary",
                    "item_key": cluster_key,
                    "system_prompt": summary_system_prompt,
                    "user_prompt": prompt_text,
                }
            )
        pending_summaries = _pending_stage_jobs(checkpoint, summary_jobs)
        summary_phase = open_phase(
            "LLM summarization", f"{len(summary_jobs)} clusters"
        )
        try:
            _gate_materialized_stage("LEA summary", pending_summaries)
            for summary_index, job in enumerate(summary_jobs, start=1):
                cluster_key = job["item_key"]
                progress_tick(
                    cluster_key,
                    completed=summary_index,
                    total=len(summary_jobs),
                )
                result = job.get("cached_result")
                if result is None:
                    result = _run_checkpointed_response(
                        checkpoint,
                        params,
                        stage="summary",
                        item_key=cluster_key,
                        system_prompt_text=job["system_prompt"],
                        user_prompt_text=job["user_prompt"],
                        producer=lambda cluster_key=cluster_key: (
                            generate_cluster_summary_result(
                                client,
                                params.model,
                                is_llamacpp,
                                exact_model,
                                cluster_key,
                                analysis_dict[cluster_key],
                                params,
                            )
                        ),
                    )
                data = analysis_dict[cluster_key]
                _copy_response_metadata(data, result, prefix="summary_")
                data["summary_reasoning"] = result.get("reasoning") or ""
                data["summary"] = extract_summary_from_response(
                    result.get("response") or "",
                    cluster_key,
                )
                if not verified_complete_response(result):
                    summary_phase.fail()
                    publish_lea_partial(
                        "summary",
                        [cluster_key],
                        f"Summary for {cluster_key} was incomplete.",
                    )
                    return PARTIAL_EXIT_CODE
                transcript(
                    f"Generated Summary for {cluster_key}: {data['summary']}"
                )
        except Exception as exc:
            summary_phase.fail()
            publish_lea_partial(
                "summary",
                [job["item_key"] for job in pending_summaries],
                str(exc),
            )
            raise
        else:
            summary_phase.succeed()

        downregulated_summaries = {}
        summaries = {}
        undirected_summaries = {}
        for cluster_key, data in analysis_dict.items():
            cluster_data = lea_context_by_key.get(cluster_key)
            direction = cluster_data.get("direction", 0) if cluster_data else 0
            summary = data.get("summary", "No summary available.")
            if direction == -1:
                downregulated_summaries[cluster_key] = summary
            elif direction == 1:
                summaries[cluster_key] = summary
            else:
                undirected_summaries[cluster_key] = summary

        themes_prompt_obj = generate_overall_themes_prompt(
            summaries,
            downregulated_summaries,
            params.pos_phen,
            params.neg_phen,
            undirected_summaries,
        )
        themes_prompt_text, _ = _prompt_to_text_and_meta(themes_prompt_obj)
        themes_jobs = [
            {
                "stage": "themes",
                "item_key": "overall",
                "system_prompt": themes_system_prompt,
                "user_prompt": themes_prompt_text,
            }
        ]
        pending_themes = _pending_stage_jobs(checkpoint, themes_jobs)
        themes_phase = open_phase("High-level summary", "overall themes")
        try:
            _gate_materialized_stage("LEA themes", pending_themes)
            themes_result = themes_jobs[0].get("cached_result")
            if themes_result is None:
                themes_result = _run_checkpointed_response(
                    checkpoint,
                    params,
                    stage="themes",
                    item_key="overall",
                    system_prompt_text=themes_system_prompt,
                    user_prompt_text=themes_prompt_text,
                    producer=lambda: generate_overall_themes(
                        client,
                        params.model,
                        is_llamacpp,
                        exact_model,
                        summaries,
                        downregulated_summaries,
                        params.pos_phen,
                        params.neg_phen,
                        params,
                        undirected_summaries,
                    ),
                )
            if not verified_complete_response(themes_result):
                themes_phase.fail()
                publish_lea_partial(
                    "themes",
                    ["overall"],
                    "Overall themes response was incomplete.",
                )
                return PARTIAL_EXIT_CODE
        except Exception as exc:
            themes_phase.fail()
            publish_lea_partial("themes", ["overall"], str(exc))
            raise
        else:
            themes_phase.succeed()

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

        _refresh_final_model_identity(
            params,
            client=client,
            is_llamacpp=is_llamacpp,
            exact_model=exact_model,
            repo_id=repo_id,
            model_path=model_path,
        )
        output_phase = open_phase("Output generation", outfile)
        try:
            report_status = save_analysis_results(
                output_dir, outfile, combined_results, params
            )
            write_run_status(
                output_dir,
                method=params.method,
                status=report_status,
                stage="complete",
            )
            checkpoint.finalize(params.run_budget)
        except Exception:
            output_phase.fail()
            raise
        else:
            output_phase.succeed()
        if report_status == "partial":
            run_partial = True

    elif params.method == "lera":
        if not params.gct:
            raise InputValidationError(
                "The --gct argument is required when --method lera is selected."
            )

        from coreenrich import lera_lm

        output_dir = params.output_dir
        outfile = "LERA_Analysis"

        log_timestamp("LERA main function.")
        lera_pos_results, lera_neg_results = lera_lm.main(params)
        if not lera_pos_results and not lera_neg_results:
            raise WorkflowError(
                "LERA produced no residual clusters; refusing empty success."
            )

        atomic_write_json(
            Path(output_dir) / "Residual_Positive_Cluster_Data.json",
            lera_pos_results,
        )
        atomic_write_json(
            Path(output_dir) / "Residual_Negative_Cluster_Data.json",
            lera_neg_results,
        )

        if checkpoint is None:
            raise WorkflowError("Inference checkpoint was not initialized.")
        analysis_dict = {}
        start_time = time.time()

        def publish_lera_partial(stage, pending, message):
            checkpoint.mark_partial(
                stage=stage,
                pending_items=pending,
                message=message,
                budget=params.run_budget,
            )
            _refresh_final_model_identity(
                params,
                client=client,
                is_llamacpp=is_llamacpp,
                exact_model=exact_model,
                repo_id=repo_id,
                model_path=model_path,
            )
            _publish_partial_directional(
                output_dir,
                outfile,
                analysis_dict,
                params,
                stage=stage,
                pending_items=pending,
                message=message,
            )

        analysis_jobs: list[dict] = []
        for direction, prefix, results in (
            ("upregulated", "Upregulated", lera_pos_results),
            ("downregulated", "Downregulated", lera_neg_results),
        ):
            for cluster_id, cluster_data in results.items():
                analysis_key = f"{prefix}_Cluster_{cluster_id}"
                if not cluster_data or not cluster_data.get("core_genes"):
                    analysis_dict[analysis_key] = handle_empty_cluster(analysis_key)
                    continue
                prompt_obj = generate_lera_cluster_prompt(
                    direction,
                    cluster_data.get("core_genes"),
                )
                prompt_text, _ = _prompt_to_text_and_meta(prompt_obj)
                analysis_jobs.append(
                    {
                        "stage": "analysis",
                        "item_key": analysis_key,
                        "system_prompt": system_prompt,
                        "user_prompt": prompt_text,
                        "prompt_obj": prompt_obj,
                        "cluster_data": cluster_data,
                    }
                )

        pending_analysis = _pending_stage_jobs(checkpoint, analysis_jobs)
        lera_phase = open_phase(
            "Cluster annotation", f"{len(analysis_jobs)} clusters"
        )
        try:
            _gate_materialized_stage("LERA analysis", pending_analysis)
            if is_llamacpp and pending_analysis:
                _ensure_temporary_nctx_for_prompts(
                    client,
                    repo_id,
                    [job["prompt_obj"] for job in pending_analysis],
                )
            for index, job in enumerate(analysis_jobs, start=1):
                analysis_key = job["item_key"]
                progress_tick(
                    analysis_key,
                    completed=index,
                    total=len(analysis_jobs),
                )
                result = job.get("cached_result")
                if result is None:
                    result = _run_checkpointed_response(
                        checkpoint,
                        params,
                        stage="analysis",
                        item_key=analysis_key,
                        system_prompt_text=job["system_prompt"],
                        user_prompt_text=job["user_prompt"],
                        producer=lambda job=job: generate_cluster_analysis(
                            client,
                            params.model,
                            is_llamacpp,
                            exact_model,
                            job["cluster_data"],
                            job["prompt_obj"],
                            params,
                        ),
                    )
                analysis_dict[analysis_key] = result
                if not verified_complete_response(result):
                    lera_phase.fail()
                    publish_lera_partial(
                        "analysis",
                        [analysis_key],
                        f"Model response for {analysis_key} was incomplete.",
                    )
                    return PARTIAL_EXIT_CODE
                transcript(f"Analysis for {analysis_key}")
                transcript(result["response"])
        except Exception as exc:
            lera_phase.fail()
            publish_lera_partial(
                "analysis",
                [job["item_key"] for job in pending_analysis],
                str(exc),
            )
            raise
        else:
            lera_phase.succeed()

        cluster_context = {
            f"Upregulated_Cluster_{cluster_id}": data
            for cluster_id, data in lera_pos_results.items()
        }
        cluster_context.update(
            {
                f"Downregulated_Cluster_{cluster_id}": data
                for cluster_id, data in lera_neg_results.items()
            }
        )

        assessment_jobs: list[dict] = []
        if params.self_assess:
            for cluster_key, data in analysis_dict.items():
                context = cluster_context.get(cluster_key) or {}
                if not context.get("core_genes") or data.get(
                    "analysis_status"
                ) == "not_applicable":
                    continue
                gene_count = context.get("gene_count")
                if gene_count is None:
                    gene_count = len(context.get("core_genes") or {})
                prompt_obj = generate_self_assessment_prompt(
                    int(gene_count),
                    context.get("core_genes") or {},
                    data["response"],
                )
                prompt_text, _ = _prompt_to_text_and_meta(prompt_obj)
                assessment_jobs.append(
                    {
                        "stage": "assessment",
                        "item_key": cluster_key,
                        "system_prompt": self_assess_system_prompt,
                        "user_prompt": prompt_text,
                        "cluster_data": context,
                    }
                )

        pending_assessments = _pending_stage_jobs(checkpoint, assessment_jobs)
        if assessment_jobs:
            assessment_phase = open_phase(
                "Self-assessment", f"{len(assessment_jobs)} clusters"
            )
            try:
                _gate_materialized_stage("LERA assessment", pending_assessments)
                for index, job in enumerate(assessment_jobs, start=1):
                    cluster_key = job["item_key"]
                    progress_tick(
                        f"self-assessment {cluster_key}",
                        completed=index,
                        total=len(assessment_jobs),
                    )
                    result = job.get("cached_result")
                    if result is None:
                        result = _run_checkpointed_response(
                            checkpoint,
                            params,
                            stage="assessment",
                            item_key=cluster_key,
                            system_prompt_text=job["system_prompt"],
                            user_prompt_text=job["user_prompt"],
                            producer=lambda job=job: generate_self_assessment(
                                client,
                                params.model,
                                is_llamacpp,
                                exact_model,
                                job["item_key"],
                                job["cluster_data"],
                                analysis_dict[job["item_key"]]["response"],
                                params,
                            ),
                        )
                    analysis_dict[cluster_key]["self_assessment"] = result
                    if not verified_complete_response(result):
                        assessment_phase.fail()
                        publish_lera_partial(
                            "assessment",
                            [cluster_key],
                            f"Self-assessment for {cluster_key} was incomplete.",
                        )
                        return PARTIAL_EXIT_CODE
            except Exception as exc:
                assessment_phase.fail()
                publish_lera_partial(
                    "assessment",
                    [job["item_key"] for job in pending_assessments],
                    str(exc),
                )
                raise
            else:
                assessment_phase.succeed()

        summary_jobs: list[dict] = []
        for cluster_key, data in analysis_dict.items():
            if data.get("analysis_status") == "not_applicable" or data.get("summary"):
                continue
            prompt_obj = generate_individual_cluster_summary_prompt(cluster_key, data)
            prompt_text, _ = _prompt_to_text_and_meta(prompt_obj)
            summary_jobs.append(
                {
                    "stage": "summary",
                    "item_key": cluster_key,
                    "system_prompt": summary_system_prompt,
                    "user_prompt": prompt_text,
                }
            )
        pending_summaries = _pending_stage_jobs(checkpoint, summary_jobs)
        summary_phase = open_phase(
            "LLM summarization", f"{len(summary_jobs)} clusters"
        )
        try:
            _gate_materialized_stage("LERA summary", pending_summaries)
            for index, job in enumerate(summary_jobs, start=1):
                cluster_key = job["item_key"]
                progress_tick(
                    cluster_key,
                    completed=index,
                    total=len(summary_jobs),
                )
                result = job.get("cached_result")
                if result is None:
                    result = _run_checkpointed_response(
                        checkpoint,
                        params,
                        stage="summary",
                        item_key=cluster_key,
                        system_prompt_text=job["system_prompt"],
                        user_prompt_text=job["user_prompt"],
                        producer=lambda cluster_key=cluster_key: (
                            generate_cluster_summary_result(
                                client,
                                params.model,
                                is_llamacpp,
                                exact_model,
                                cluster_key,
                                analysis_dict[cluster_key],
                                params,
                            )
                        ),
                    )
                data = analysis_dict[cluster_key]
                _copy_response_metadata(data, result, prefix="summary_")
                data["summary_reasoning"] = result.get("reasoning") or ""
                data["summary"] = extract_summary_from_response(
                    result.get("response") or "",
                    cluster_key,
                )
                if not verified_complete_response(result):
                    summary_phase.fail()
                    publish_lera_partial(
                        "summary",
                        [cluster_key],
                        f"Summary for {cluster_key} was incomplete.",
                    )
                    return PARTIAL_EXIT_CODE
        except Exception as exc:
            summary_phase.fail()
            publish_lera_partial(
                "summary",
                [job["item_key"] for job in pending_summaries],
                str(exc),
            )
            raise
        else:
            summary_phase.succeed()

        theme_request = prepare_lera_theme_request(analysis_dict, params)
        upregulated_summaries = theme_request["upregulated"]
        downregulated_summaries = theme_request["downregulated"]
        themes_prompt_obj = generate_overall_themes_prompt(
            upregulated_summaries,
            downregulated_summaries,
            theme_request["pos_phen"],
            theme_request["neg_phen"],
        )
        themes_prompt_text, _ = _prompt_to_text_and_meta(themes_prompt_obj)
        themes_jobs = [
            {
                "stage": "themes",
                "item_key": "overall",
                "system_prompt": themes_system_prompt,
                "user_prompt": themes_prompt_text,
            }
        ]
        pending_themes = _pending_stage_jobs(checkpoint, themes_jobs)
        lera_themes = open_phase("High-level summary", "overall themes")
        try:
            _gate_materialized_stage("LERA themes", pending_themes)
            themes_result = themes_jobs[0].get("cached_result")
            if themes_result is None:
                themes_result = _run_checkpointed_response(
                    checkpoint,
                    params,
                    stage="themes",
                    item_key="overall",
                    system_prompt_text=themes_system_prompt,
                    user_prompt_text=themes_prompt_text,
                    producer=lambda: generate_overall_themes(
                        client,
                        params.model,
                        is_llamacpp,
                        exact_model,
                        upregulated_summaries,
                        downregulated_summaries,
                        theme_request["pos_phen"],
                        theme_request["neg_phen"],
                        params,
                    ),
                )
            if not verified_complete_response(themes_result):
                lera_themes.fail()
                publish_lera_partial(
                    "themes",
                    ["overall"],
                    "Overall themes response was incomplete.",
                )
                return PARTIAL_EXIT_CODE
        except Exception as exc:
            lera_themes.fail()
            publish_lera_partial("themes", ["overall"], str(exc))
            raise
        else:
            lera_themes.succeed()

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

        _refresh_final_model_identity(
            params,
            client=client,
            is_llamacpp=is_llamacpp,
            exact_model=exact_model,
            repo_id=repo_id,
            model_path=model_path,
        )
        lera_output = open_phase("Output generation", outfile)
        try:
            report_status = save_analysis_results(
                output_dir, outfile, lera_combined_results, params
            )
            write_run_status(
                output_dir,
                method=params.method,
                status=report_status,
                stage="complete",
            )
            checkpoint.finalize(params.run_budget)
        except Exception:
            lera_output.fail()
            raise
        else:
            lera_output.succeed()
        if report_status == "partial":
            run_partial = True

    else:
        raise ValueError(
            "Invalid method specified. Please choose 'lea', 'lera', or 'annotate'."
        )
    if run_partial:
        diag(
            "Run completed with incomplete model output; reports were saved as partial."
        )
        return PARTIAL_EXIT_CODE
    return 0


def _discard_ephemeral_model_cache() -> None:
    """Delete a model only when this run downloaded it and the user opted out of keeping it."""
    _release_llama_client()
    if _LAST_RUN_SAVE_MODEL_TO_CACHE or not _LAST_RUN_DOWNLOADED_MODEL:
        return
    removed, errors = remove_cached_model_artifacts(_LAST_RUN_MODEL)
    for error in errors:
        diag(f"Could not remove cached model file: {error}")
    if removed > 0:
        diag(
            f"Removed {removed} cached file(s) for model "
            f"{resolve_model_name_from_catalog(_LAST_RUN_MODEL)} "
            "(save_model_to_cache=False)."
        )
    elif errors:
        diag(
            "Cached model files could not be removed "
            "(save_model_to_cache=False)."
        )


def run_with_cleanup() -> None:
    """Run the CLI and apply teardown.

    Exit 0 means complete, 2 means partial, and typed expected failures use
    stable nonzero codes documented in ``workflow.py``.
    """
    try:
        exit_code = main()
        if exit_code:
            raise SystemExit(exit_code)
    except ResourceLimitError as exc:
        wrapped = ResourceWorkflowError(str(exc))
        diag(traceback.format_exc())
        diag(workflow_error_marker(wrapped))
        from coreenrich.run_progress import fail_open_phases

        fail_open_phases()
        raise SystemExit(wrapped.exit_code) from exc
    except WorkflowError as exc:
        diag(traceback.format_exc())
        diag(workflow_error_marker(exc))
        from coreenrich.run_progress import fail_open_phases

        fail_open_phases()
        raise SystemExit(exc.exit_code) from exc
    except Exception as exc:
        wrapped = WorkflowError(f"Unexpected worker failure: {exc}")
        diag(workflow_error_marker(wrapped))
        diag(traceback.format_exc())
        from coreenrich.run_progress import fail_open_phases

        fail_open_phases()
        raise SystemExit(wrapped.exit_code) from exc
    finally:
        try:
            clear_run_budget()
            from coreenrich.utils import (
                GSEA_STAGING_REMOVAL_PATH as _GSEA_STAGING_REMOVAL_PATH,
            )

            staging = _GSEA_STAGING_REMOVAL_PATH
            if staging and os.path.isdir(staging):
                shutil.rmtree(staging, ignore_errors=True)
            _discard_ephemeral_model_cache()
        finally:
            release_run_directory_lease()


if __name__ == "__main__":
    run_with_cleanup()
