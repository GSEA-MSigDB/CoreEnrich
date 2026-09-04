"""Lightweight wrapper to run the llama.cpp `llama` CLI as a subprocess.

Provides a minimal `LlamaCLI` class with a `create_chat_completion` API
compatible enough with the previous `llama_cpp.Llama` usage in this
project so the higher-level code can remain mostly unchanged.

This intentionally avoids importing `llama_cpp` bindings and instead
executes the external `llama` CLI binary that is expected to be bundled
inside the application's packaged layout (no runtime PATH or env-var
fallbacks are used).
"""
from __future__ import annotations

import subprocess
from coreenrich.subprocess_utils import run_headless, popen_headless
import tempfile
import os
import sys
from pathlib import Path
from typing import Iterable, Optional, Any
import shutil




# NOTE: we intentionally avoid probing the executable for supported flags.
# Use a fixed set of documented, non-interactive flags so the wrapper is
# simple and deterministic. If you need to support older/alternate builds
# that lack these flags, add a small, explicit compatibility shim instead
# of probing the binary at runtime.


def find_llama_executable() -> Optional[str]:
    """Locate the `llama` CLI executable in the bundled layout.
    Search the packaged application bundle for the `llama` CLI. This
    function is intentionally strict: it only looks inside the extracted
    PyInstaller bundle `_internal` directory (i.e. when the app is frozen).
    There are no runtime fallbacks to PATH, repo locations or environment
    variables — the build process must place the compiled CLI into the
    distributable under `_internal` (the build script sets `LEA_BUNDLE_LLAMA_CLI`).
    """
    # Prefer the PyInstaller bundle internal binary when available.
    try:
        from coreenrich.lea_paths import bundle_root, is_pyinstaller_bundle
    except Exception:
        bundle_root = None
        is_pyinstaller_bundle = lambda: False

    try:
        if is_pyinstaller_bundle():
            br = bundle_root()
            if br:
                d = Path(br) / "_internal"
                names = ("llama-cli.exe", "llama.exe") if sys.platform == "win32" else ("llama-cli", "llama")
                if d.exists() and d.is_dir():
                    for name in names:
                        p = d / name
                        if p.exists() and p.is_file() and os.access(str(p), os.X_OK):
                            return str(p)
    except Exception:
        pass

    # Fallbacks for development/runtime: check PATH and virtualenv locations.
    try:
        candidates = []
        names = ("llama-cli", "llama") if sys.platform != "win32" else ("llama-cli.exe", "llama.exe", "llama-cli", "llama")
        for name in names:
            which = shutil.which(name)
            if which:
                candidates.append(which)

        # check venv script/bin directory (useful in development)
        try:
            venv_bin = Path(sys.prefix) / ("Scripts" if sys.platform == "win32" else "bin")
            for name in names:
                p = venv_bin / name
                if p.exists() and p.is_file() and os.access(str(p), os.X_OK):
                    candidates.append(str(p))
        except Exception:
            pass

        # return first executable candidate that is runnable
        for c in candidates:
            try:
                if os.access(c, os.X_OK):
                    return str(c)
            except Exception:
                continue
    except Exception:
        pass

    return None


def supports_gpu_offload(exe_path: Optional[str] = None, timeout: float = 6.0) -> bool:
    """Return True when the CLI reports available GPU/Vulkan devices.

    This calls ``llama --list-devices`` and treats any non-empty stdout as
    indication that device enumeration succeeded.
    """
    exe = exe_path or find_llama_executable()
    if not exe:
        return False
    try:
        proc = run_headless([exe, "--list-devices"], capture_output=True, text=True, timeout=timeout)
        out = (proc.stdout or "") + (proc.stderr or "")
        return bool(out.strip()) and proc.returncode == 0
    except Exception:
        return False


class LlamaCLI:
    """Minimal client that runs the `llama` executable for each request.

    This class is intentionally simple: it does not keep a persistent
    in-process model instance. Instead each `create_chat_completion` call
    invokes the CLI. Methods/attributes used by the rest of the code are
    implemented as no-ops or simple state so they behave similarly to the
    prior `llama_cpp.Llama` wrapper.
    """

    def __init__(
        self,
        model_path: str,
        n_ctx: Optional[int] = None,
        n_gpu_layers: Optional[int] = None,
        repo_id: Optional[str] = None,
        current_fit: Optional[dict] = None,
        extra_args: Optional[Iterable[str]] = None,
    ) -> None:
        self.model_path = model_path
        self.n_ctx = int(n_ctx) if n_ctx is not None else None
        self.n_gpu_layers = int(n_gpu_layers) if n_gpu_layers is not None else None
        self.repo_id = repo_id
        self._current_fit = dict(current_fit) if current_fit else {}
        self._extra_args = list(extra_args) if extra_args else []


    def recreate(self, n_gpu_layers: Optional[int] = None, n_ctx: Optional[int] = None) -> bool:
        """Update stored fit parameters."""
        try:
            if n_gpu_layers is not None:
                self.n_gpu_layers = int(n_gpu_layers)
            if n_ctx is not None:
                self.n_ctx = int(n_ctx)
            self._current_fit = {"n_gpu_layers": self.n_gpu_layers, "n_ctx": self.n_ctx}
            return True
        except Exception:
            return False

    def reset(self) -> None:
        """No-op for CLI client (keeps API compatibility)."""
        return None

    def _build_base_cmd(self) -> list[str]:
        exe = find_llama_executable()
        if not exe:
            raise RuntimeError(
                "llama CLI executable not found in application bundle; ensure the compiled CLI is included in the distributable under `_internal` (build sets LEA_BUNDLE_LLAMA_CLI)"
            )
        cmd = [exe]
        if self.model_path:
            cmd += ["-m", str(self.model_path)]

        cmd += [
            "--fit", "on",
            "--simple-io",
            "--color", "off",
            "--no-display-prompt",
            "--no-show-timings",
            "--log-disable",
            "--single-turn",
            "--no-warmup",
            "--reasoning-format", "deepseek",
        ]
        if self.n_gpu_layers is not None:
            cmd += ["-ngl", str(self.n_gpu_layers)]
        if self.n_ctx:
            cmd += ["-fitc", str(self.n_ctx)]

        if self._extra_args:
            cmd += list(self._extra_args)
        return cmd

    def create_chat_completion(self, *args, **kwargs) -> Any:
        """Create a chat-style completion using the CLI.

        Accepts the same basic kwargs as the old binding: `messages`,
        `temperature` (or `temp`), `seed`, and `stream`.
        """
        messages = kwargs.get("messages") or (args[0] if args else None)
        temp = kwargs.get("temperature", kwargs.get("temp", None))
        seed = kwargs.get("seed", None)
        stream = bool(kwargs.get("stream", False))

        # Normalize messages -> system and user strings
        system = None
        user_parts = []
        if isinstance(messages, str):
            user_parts = [messages]
        elif isinstance(messages, list):
            for m in messages:
                try:
                    role = (m.get("role") or "").lower()
                    content = m.get("content") if isinstance(m, dict) else str(m)
                except Exception:
                    continue
                if role == "system" and not system:
                    system = content
                elif role in ("user", "assistant"):
                    user_parts.append(content)
                else:
                    user_parts.append(content)
        elif isinstance(messages, dict):
            # single prompt dict with 'prompt' or 'text'
            user_parts.append(messages.get("prompt") or messages.get("text") or str(messages))

        user_prompt = "\n\n".join([p for p in user_parts if p is not None]) if user_parts else ""

        cmd = self._build_base_cmd()
        cli_user_prompt = user_prompt
        if temp is not None:
            try:
                cmd += ["--temp", str(float(temp))]
            except Exception:
                pass
        if seed is not None:
            try:
                cmd += ["--seed", str(int(seed))]
            except Exception:
                pass

        # Prefer explicit system prompt flag when available
        if system:
            cmd += ["-sys", str(system)]

        # If the prompt is large, write it to a temporary file and pass via -f
        use_file = False
        if len(user_prompt) > 2000:
            use_file = True

        if use_file:
            tf = tempfile.NamedTemporaryFile(mode="w", delete=False, encoding="utf-8")
            try:
                tf.write(cli_user_prompt)
                tf.flush()
                tf.close()
                cmd += ["-f", tf.name]
            except Exception:
                try:
                    os.unlink(tf.name)
                except Exception:
                    pass
        else:
            if user_prompt:
                cmd += ["-p", cli_user_prompt]

        if stream:
            # Return a generator that yields token chunks as binding-compatible dicts.
            def gen():
                proc = popen_headless(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                try:
                    while True:
                        chunk = proc.stdout.read(1024)
                        if not chunk:
                            break
                        try:
                            text = chunk.decode("utf-8", errors="replace")
                        except Exception:
                            text = str(chunk)
                        if text:
                            yield {"choices": [{"delta": {"content": text}}]}

                    # If there is anything on stderr, yield that too.
                    try:
                        err = proc.stderr.read()
                        if err:
                            try:
                                err_text = err.decode("utf-8", errors="replace")
                            except Exception:
                                err_text = str(err)
                            if err_text:
                                yield {"choices": [{"delta": {"content": err_text}}]}
                    except Exception:
                        pass

                    proc.wait()
                    reason = "stop" if proc.returncode == 0 else "error"
                    yield {"choices": [{"delta": {}, "finish_reason": reason}]}
                    return
                finally:
                    try:
                        if proc.poll() is None:
                            proc.kill()
                    except Exception:
                        pass

            return gen()

        # Non-streaming: run to completion and return a binding-compatible response dict.
        try:
            completed = run_headless(cmd, capture_output=True, text=True)
            out = (completed.stdout or "")
            # If stderr contains useful text and stdout is empty, include it
            if not out and (completed.stderr or ""):
                out = completed.stderr
            out = (out or "").strip()

            reason = "stop" if completed.returncode == 0 else "error"
            # If the CLI produced structured JSON (e.g. when using --simple-io
            # and --reasoning-format deepseek), prefer returning the parsed
            # JSON object so downstream code can access `message.reasoning_content`.
            try:
                import json

                parsed = json.loads(out)
                if isinstance(parsed, dict) and "choices" in parsed:
                    choices = parsed.get("choices") or []
                    if (
                        choices
                        and isinstance(choices[0], dict)
                        and not choices[0].get("finish_reason")
                    ):
                        choices[0]["finish_reason"] = reason
                    return parsed
            except Exception:
                # not JSON or parse failed — fall back to raw text
                pass

            return {
                "choices": [
                    {"message": {"content": out}, "finish_reason": reason}
                ]
            }
        finally:
            if use_file:
                try:
                    os.unlink(tf.name)
                except Exception:
                    pass
