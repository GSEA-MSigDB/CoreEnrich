"""Single-writer staged inference checkpoints and strict resume validation."""

from __future__ import annotations

import copy
import errno
import hashlib
import json
import math
import os
import secrets
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil

from coreenrich.lea_paths import atomic_write_json
from coreenrich.run_provenance import (
    build_input_identities,
    canonical_run_params,
)
from coreenrich.workflow import (
    InputValidationError,
    OutputWriteError,
    RunActiveError,
)

CHECKPOINT_SCHEMA_VERSION = 2
CHECKPOINT_FILENAME = "inference-checkpoint.json"
RUN_STATUS_SCHEMA_VERSION = 1
RUN_STATUS_FILENAME = "run-status.json"
RUN_LEASE_SCHEMA_VERSION = 1
RUN_LEASE_FILENAME = ".inference-lease.json"
RUN_LEASE_LOCK_FILENAME = ".inference-lease.lock"

_ACTIVE_RUN_LEASE: "RunDirectoryLease | None" = None

_COMPLETE_FINISH_REASONS = frozenset(
    {
        "stop",
        "complete",
        "completed",
        "end_turn",
        "end_of_turn",
        "eos",
        "success",
    }
)
_INCOMPLETE_FINISH_REASONS = frozenset(
    {
        "",
        "missing",
        "length",
        "max_tokens",
        "length_capped",
        "content_filter",
        "error",
        "abort",
        "aborted",
        "cancelled",
        "canceled",
        "empty",
    }
)


def _local_host_identity() -> str:
    return socket.gethostname().strip().casefold()


def _current_process_identity() -> dict:
    process = psutil.Process(os.getpid())
    return {
        "pid": int(process.pid),
        "process_create_time": float(process.create_time()),
        "host": _local_host_identity(),
    }


def _read_lease_metadata(path: Path) -> tuple[dict | None, bool]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, False
    except (OSError, UnicodeError):
        return None, True
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None, True
    return (payload if isinstance(payload, dict) else None), True


def _lease_record_is_well_formed(payload: object) -> bool:
    if not isinstance(payload, dict):
        return False
    if payload.get("schema_version") != RUN_LEASE_SCHEMA_VERSION:
        return False
    try:
        pid = payload.get("pid")
        create_time = payload.get("process_create_time")
        token = str(payload.get("token") or "")
        host = str(payload.get("host") or "").strip()
        return (
            not isinstance(pid, bool)
            and isinstance(pid, int)
            and pid > 0
            and not isinstance(create_time, bool)
            and isinstance(create_time, (int, float))
            and math.isfinite(float(create_time))
            and bool(host)
            and len(token) == 32
            and all(char in "0123456789abcdef" for char in token)
        )
    except (TypeError, ValueError):
        return False


def _recorded_process_state(payload: object) -> str:
    """Return alive/dead/unknown for one recorded local process identity."""
    if not isinstance(payload, dict):
        return "unknown"
    if payload.get("schema_version") != RUN_LEASE_SCHEMA_VERSION:
        return "unknown"
    if str(payload.get("host") or "").strip().casefold() != _local_host_identity():
        return "unknown"
    try:
        pid = int(payload.get("pid"))
        recorded_create_time = float(payload.get("process_create_time"))
    except (TypeError, ValueError):
        return "unknown"
    if pid <= 0 or not math.isfinite(recorded_create_time):
        return "unknown"
    try:
        process = psutil.Process(pid)
        actual_create_time = float(process.create_time())
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return "dead"
    except (psutil.AccessDenied, OSError, ValueError):
        return "unknown"
    if not math.isclose(
        actual_create_time,
        recorded_create_time,
        rel_tol=0.0,
        abs_tol=0.001,
    ):
        return "dead"
    try:
        if not process.is_running() or process.status() == psutil.STATUS_ZOMBIE:
            return "dead"
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return "dead"
    except (psutil.AccessDenied, OSError):
        return "unknown"
    return "alive"


def _prepare_lock_file(handle) -> None:
    if os.fstat(handle.fileno()).st_size > 0:
        return
    handle.seek(0)
    handle.write(b"\0")
    handle.flush()
    os.fsync(handle.fileno())


def _try_lock_file(handle) -> bool:
    handle.seek(0)
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
            return False
        raise
    return True


def _unlock_file(handle) -> None:
    try:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except (OSError, ValueError):
        pass


def _active_run_message(output_dir: Path, payload: dict | None = None) -> str:
    pid = payload.get("pid") if isinstance(payload, dict) else None
    owner = f" (PID {pid})" if pid else ""
    return (
        f"Run directory {output_dir} is already active{owner}. Wait for that "
        "process to finish, or stop it before retrying --resume."
    )


@dataclass
class RunDirectoryLease:
    """Cross-process single-writer lease for one run directory."""

    output_dir: Path
    handle: Any
    token: str
    owner: dict

    @property
    def metadata_path(self) -> Path:
        return self.output_dir / RUN_LEASE_FILENAME

    @classmethod
    def acquire(
        cls,
        output_dir: str | Path,
        *,
        resume: bool,
    ) -> "RunDirectoryLease":
        output = Path(output_dir).expanduser().resolve()
        if resume and not output.is_dir():
            raise InputValidationError(
                f"Resume directory does not exist: {output}"
            )
        output.mkdir(parents=True, exist_ok=True)
        lock_path = output / RUN_LEASE_LOCK_FILENAME
        fd: int | None = None
        handle = None
        try:
            fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
            handle = os.fdopen(fd, "r+b", buffering=0)
            fd = None
            _prepare_lock_file(handle)
            locked = _try_lock_file(handle)
        except Exception as exc:
            try:
                if handle is not None:
                    handle.close()
                elif fd is not None:
                    os.close(fd)
            except OSError:
                pass
            raise OutputWriteError(
                f"Could not acquire the run-directory lease in {output}: {exc}"
            ) from exc

        metadata_path = output / RUN_LEASE_FILENAME
        prior, metadata_exists = _read_lease_metadata(metadata_path)
        if not locked:
            handle.close()
            raise RunActiveError(_active_run_message(output, prior))

        reclaim: dict | None = None
        if metadata_exists:
            if not _lease_record_is_well_formed(prior):
                _unlock_file(handle)
                handle.close()
                raise RunActiveError(
                    f"Cannot safely claim run directory {output}: its lease "
                    "metadata is malformed, so the prior owner cannot be proven "
                    "inactive."
                )
            status = str(prior.get("status") or "")
            if status == "active":
                owner_state = _recorded_process_state(prior)
                if owner_state == "alive":
                    _unlock_file(handle)
                    handle.close()
                    raise RunActiveError(_active_run_message(output, prior))
                if owner_state != "dead":
                    _unlock_file(handle)
                    handle.close()
                    raise RunActiveError(
                        f"Cannot safely reclaim run directory {output}: the "
                        "recorded owner identity cannot be proven inactive."
                    )
                reclaim = {
                    "pid": prior.get("pid"),
                    "process_create_time": prior.get("process_create_time"),
                    "host": prior.get("host"),
                    "token": prior.get("token"),
                }
            elif status != "released":
                _unlock_file(handle)
                handle.close()
                raise RunActiveError(
                    f"Cannot safely claim run directory {output}: unsupported "
                    f"lease status {status!r}."
                )
        elif resume:
            _unlock_file(handle)
            handle.close()
            raise RunActiveError(
                f"Cannot safely resume {output}: no run lease metadata exists, "
                "so an active prior writer cannot be excluded."
            )

        try:
            owner = _current_process_identity()
            token = secrets.token_hex(16)
            payload = {
                "schema_version": RUN_LEASE_SCHEMA_VERSION,
                "status": "active",
                **owner,
                "token": token,
                "acquired_at_unix": time.time(),
            }
            if reclaim is not None:
                payload["reclaimed_from"] = reclaim
            atomic_write_json(metadata_path, payload)
        except Exception as exc:
            _unlock_file(handle)
            handle.close()
            raise OutputWriteError(
                f"Could not publish the run-directory lease in {output}: {exc}"
            ) from exc
        return cls(output, handle, token, owner)

    def release(self) -> None:
        handle = self.handle
        if handle is None:
            return
        self.handle = None
        try:
            current, _exists = _read_lease_metadata(self.metadata_path)
            if isinstance(current, dict) and current.get("token") == self.token:
                released = dict(current)
                released["status"] = "released"
                released["released_at_unix"] = time.time()
                atomic_write_json(self.metadata_path, released)
        except Exception:
            pass
        finally:
            _unlock_file(handle)
            try:
                handle.close()
            except OSError:
                pass


def claim_run_directory_lease(
    output_dir: str | Path,
    *,
    resume: bool,
) -> RunDirectoryLease:
    global _ACTIVE_RUN_LEASE
    if _ACTIVE_RUN_LEASE is not None:
        raise RunActiveError(
            _active_run_message(_ACTIVE_RUN_LEASE.output_dir)
        )
    lease = RunDirectoryLease.acquire(output_dir, resume=resume)
    _ACTIVE_RUN_LEASE = lease
    return lease


def release_run_directory_lease() -> None:
    global _ACTIVE_RUN_LEASE
    lease = _ACTIVE_RUN_LEASE
    _ACTIVE_RUN_LEASE = None
    if lease is not None:
        lease.release()


def canonical_digest(value: object) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def prompt_digest(system_prompt: str, user_prompt: str) -> str:
    return canonical_digest(
        {
            "system_prompt": str(system_prompt or ""),
            "user_prompt": str(user_prompt or ""),
        }
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            return _jsonable(tolist())
        except Exception:
            pass
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _jsonable(item())
        except Exception:
            pass
    return str(value)


def response_completion_metadata(result: dict) -> dict:
    """Return explicit completion evidence for a normalized response result."""
    finish_reason = str(result.get("finish_reason") or "").strip()
    refusal = str(result.get("refusal") or "").strip()
    response = result.get("response")
    response_present = isinstance(response, str) and bool(response.strip())
    incomplete = result.get("incomplete") is True
    normalized_reason = finish_reason.lower()
    complete = (
        response_present
        and not refusal
        and not incomplete
        and normalized_reason in _COMPLETE_FINISH_REASONS
        and normalized_reason not in _INCOMPLETE_FINISH_REASONS
    )
    return {
        "finish_reason": finish_reason,
        "refusal": refusal,
        "incomplete": incomplete,
        "response_present": response_present,
        "complete": complete,
    }


def verified_complete_response(result: object) -> bool:
    """True only when explicit metadata proves a non-empty response completed."""
    if not isinstance(result, dict):
        return False
    metadata = response_completion_metadata(result)
    return metadata["complete"] is True


def verified_checkpoint_item(
    item: object,
    *,
    method: str,
    stage: str,
    item_key: str,
    expected_prompt_digest: str,
) -> bool:
    """Validate one item without trusting legacy or malformed checkpoint data."""
    if not isinstance(item, dict):
        return False
    if item.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        return False
    if str(item.get("method") or "") != str(method):
        return False
    if str(item.get("stage") or "") != str(stage):
        return False
    if str(item.get("item_key") or "") != str(item_key):
        return False
    if str(item.get("prompt_sha256") or "") != expected_prompt_digest:
        return False
    result = item.get("result")
    completion = item.get("completion")
    if not isinstance(result, dict) or not isinstance(completion, dict):
        return False
    if canonical_digest(result) != str(item.get("result_sha256") or ""):
        return False
    expected_completion = response_completion_metadata(result)
    if completion != expected_completion or completion.get("complete") is not True:
        return False
    return verified_complete_response(result)


def _checkpoint_item_id(stage: str, item_key: str) -> str:
    return canonical_digest({"stage": str(stage), "item_key": str(item_key)})


def _canonical_inputs(params) -> list[dict]:
    return sorted(
        (_jsonable(item) for item in build_input_identities(params)),
        key=lambda item: (str(item.get("role") or ""), str(item.get("path") or "")),
    )


def _budget_payload(budget) -> dict:
    if budget is None:
        return {"calls": 0, "total_tokens": 0, "elapsed_runtime_sec": 0.0}
    return {
        "calls": int(getattr(budget, "calls", 0)),
        "total_tokens": int(getattr(budget, "total_tokens", 0)),
        "elapsed_runtime_sec": float(
            getattr(budget, "elapsed_runtime_sec", 0.0)
        ),
    }


def _validated_budget_usage(value: object, *, label: str) -> dict:
    if not isinstance(value, dict):
        raise InputValidationError(f"Malformed {label} budget metadata.")
    raw_calls = value.get("calls")
    raw_tokens = value.get("total_tokens")
    raw_elapsed = value.get("elapsed_runtime_sec")
    if (
        isinstance(raw_calls, bool)
        or not isinstance(raw_calls, int)
        or isinstance(raw_tokens, bool)
        or not isinstance(raw_tokens, int)
        or isinstance(raw_elapsed, bool)
        or not isinstance(raw_elapsed, (int, float))
    ):
        raise InputValidationError(f"Malformed {label} budget metadata.")
    calls = raw_calls
    total_tokens = raw_tokens
    elapsed = float(raw_elapsed)
    if calls < 0 or total_tokens < 0 or elapsed < 0 or not math.isfinite(elapsed):
        raise InputValidationError(f"Malformed {label} budget metadata.")
    return {
        "calls": calls,
        "total_tokens": total_tokens,
        "elapsed_runtime_sec": elapsed,
    }


def _validated_budget_history(value: object) -> list[dict]:
    if not isinstance(value, list):
        raise InputValidationError("Malformed checkpoint budget history.")
    history: list[dict] = []
    for expected_index, record in enumerate(value, start=1):
        if not isinstance(record, dict):
            raise InputValidationError("Malformed checkpoint budget history.")
        session_index = record.get("session_index")
        if isinstance(session_index, bool) or not isinstance(session_index, int):
            raise InputValidationError("Malformed checkpoint budget history.")
        if session_index != expected_index:
            raise InputValidationError("Malformed checkpoint budget history.")
        normalized = dict(record)
        normalized["session_index"] = session_index
        normalized["usage"] = _validated_budget_usage(
            record.get("usage"),
            label=f"session {session_index}",
        )
        history.append(normalized)
    return history


def _cumulative_budget_payload(history: list[dict], active: dict) -> dict:
    prior_calls = sum(int(record["usage"]["calls"]) for record in history)
    prior_tokens = sum(
        int(record["usage"]["total_tokens"]) for record in history
    )
    prior_elapsed = sum(
        float(record["usage"]["elapsed_runtime_sec"]) for record in history
    )
    return {
        "session_count": len(history) + 1,
        "calls": prior_calls + int(active["calls"]),
        "total_tokens": prior_tokens + int(active["total_tokens"]),
        "elapsed_runtime_sec": prior_elapsed
        + float(active["elapsed_runtime_sec"]),
    }


def _cumulative_matches(stored: object, expected: dict) -> bool:
    if not isinstance(stored, dict):
        return False
    session_count = stored.get("session_count")
    calls = stored.get("calls")
    total_tokens = stored.get("total_tokens")
    elapsed = stored.get("elapsed_runtime_sec")
    if (
        isinstance(session_count, bool)
        or not isinstance(session_count, int)
        or isinstance(calls, bool)
        or not isinstance(calls, int)
        or isinstance(total_tokens, bool)
        or not isinstance(total_tokens, int)
        or isinstance(elapsed, bool)
        or not isinstance(elapsed, (int, float))
    ):
        return False
    try:
        return (
            session_count == expected["session_count"]
            and calls == expected["calls"]
            and total_tokens == expected["total_tokens"]
            and math.isclose(
                float(elapsed),
                expected["elapsed_runtime_sec"],
                rel_tol=0.0,
                abs_tol=1e-6,
            )
        )
    except (TypeError, ValueError):
        return False


def _set_budget_metadata(payload: dict, budget) -> None:
    active = _validated_budget_usage(
        _budget_payload(budget),
        label="active session",
    )
    history = _validated_budget_history(payload.get("budget_history"))
    payload["budget"] = active
    payload["budget_history"] = history
    payload["budget_cumulative"] = _cumulative_budget_payload(history, active)


@dataclass
class InferenceCheckpoint:
    """Atomic checkpoint for one sequential run directory."""

    output_dir: Path
    method: str
    payload: dict

    @property
    def path(self) -> Path:
        return self.output_dir / CHECKPOINT_FILENAME

    @classmethod
    def create(cls, output_dir: str | Path, params, *, budget=None) -> "InferenceCheckpoint":
        output = Path(output_dir).expanduser().resolve()
        method = str(getattr(params, "method", "") or "").strip().lower()
        scientific_params = _jsonable(canonical_run_params(params))
        inputs = _canonical_inputs(params)
        active_budget = _validated_budget_usage(
            _budget_payload(budget),
            label="active session",
        )
        payload = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "status": "in_progress",
            "method": method,
            "inputs": inputs,
            "inputs_sha256": canonical_digest(inputs),
            "scientific_params": scientific_params,
            "scientific_params_sha256": canonical_digest(scientific_params),
            "items": {},
            "budget_session_index": 1,
            "budget": active_budget,
            "budget_history": [],
            "budget_cumulative": _cumulative_budget_payload([], active_budget),
            "updated_at_unix": time.time(),
        }
        checkpoint = cls(output, method, payload)
        checkpoint._write()
        return checkpoint

    @classmethod
    def resume(cls, output_dir: str | Path, params) -> "InferenceCheckpoint":
        output = Path(output_dir).expanduser().resolve()
        path = output / CHECKPOINT_FILENAME
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise InputValidationError(
                f"Resume requires a {CHECKPOINT_FILENAME} file in {output}."
            ) from exc
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise InputValidationError(
                f"Could not read inference checkpoint {path}: {exc}"
            ) from exc
        if not isinstance(payload, dict):
            raise InputValidationError(f"Malformed inference checkpoint: {path}")
        if payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise InputValidationError(
                f"Unsupported inference checkpoint schema in {path}."
            )
        items = payload.get("items")
        if not isinstance(items, dict):
            raise InputValidationError(
                f"Malformed inference checkpoint items in {path}."
            )
        method = str(getattr(params, "method", "") or "").strip().lower()
        if str(payload.get("method") or "") != method:
            raise InputValidationError(
                "Resume method does not match the checkpoint "
                f"({method!r} != {payload.get('method')!r})."
            )
        try:
            current_inputs = _canonical_inputs(params)
        except (OSError, ValueError) as exc:
            raise InputValidationError(
                f"Could not validate original resume inputs: {exc}"
            ) from exc
        stored_inputs = payload.get("inputs")
        if (
            not isinstance(stored_inputs, list)
            or str(payload.get("inputs_sha256") or "")
            != canonical_digest(stored_inputs)
            or stored_inputs != current_inputs
        ):
            raise InputValidationError(
                "Resume input identities or SHA-256 digests do not match the "
                "original run."
            )
        scientific_params = _jsonable(canonical_run_params(params))
        stored_params = payload.get("scientific_params")
        stored_digest = str(payload.get("scientific_params_sha256") or "")
        if (
            not isinstance(stored_params, dict)
            or stored_digest != canonical_digest(stored_params)
            or stored_params != scientific_params
        ):
            raise InputValidationError(
                "Resume scientific parameters do not match the original run."
            )
        return cls(output, method, payload)

    def restore_budget(self, budget) -> None:
        """Archive prior usage and start a fresh bounded resume session."""
        saved = _validated_budget_usage(
            self.payload.get("budget"),
            label="checkpoint",
        )
        history = _validated_budget_history(
            self.payload.get("budget_history")
        )
        session_index = self.payload.get("budget_session_index")
        if isinstance(session_index, bool) or not isinstance(session_index, int):
            raise InputValidationError(
                "Malformed checkpoint budget session metadata."
            )
        if session_index != len(history) + 1:
            raise InputValidationError(
                "Malformed checkpoint budget session metadata."
            )
        expected_cumulative = _cumulative_budget_payload(history, saved)
        if not _cumulative_matches(
            self.payload.get("budget_cumulative"),
            expected_cumulative,
        ):
            raise InputValidationError(
                "Checkpoint cumulative budget metadata is inconsistent."
            )

        archived_session = {
            "session_index": session_index,
            "usage": saved,
            "status": str(self.payload.get("status") or ""),
            "archived_at_unix": time.time(),
        }
        for key in (
            "partial_stage",
            "pending_items",
            "partial_message",
            "last_failure",
        ):
            if key in self.payload:
                archived_session[key] = copy.deepcopy(self.payload[key])
        history.append(archived_session)
        budget.calls = 0
        budget.total_tokens = 0
        budget.elapsed_before_sec = 0.0
        budget.started_at = time.monotonic()
        active = _validated_budget_usage(
            _budget_payload(budget),
            label="active session",
        )
        self.payload["budget_session_index"] = session_index + 1
        self.payload["budget_history"] = history
        self.payload["budget"] = active
        self.payload["budget_cumulative"] = _cumulative_budget_payload(
            history,
            active,
        )
        self.payload["status"] = "in_progress"
        self.payload.pop("partial_stage", None)
        self.payload.pop("pending_items", None)
        self.payload.pop("partial_message", None)
        self.payload.pop("last_failure", None)
        self.payload["resumed_at_unix"] = time.time()
        self.payload["updated_at_unix"] = self.payload["resumed_at_unix"]
        self._write()

    def completed_result(
        self,
        stage: str,
        item_key: str,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> dict | None:
        digest = prompt_digest(system_prompt, user_prompt)
        item = (self.payload.get("items") or {}).get(
            _checkpoint_item_id(stage, item_key)
        )
        if not verified_checkpoint_item(
            item,
            method=self.method,
            stage=stage,
            item_key=item_key,
            expected_prompt_digest=digest,
        ):
            return None
        return copy.deepcopy(item["result"])

    def record_result(
        self,
        stage: str,
        item_key: str,
        *,
        system_prompt: str,
        user_prompt: str,
        result: dict,
        budget=None,
    ) -> bool:
        normalized = _jsonable(result)
        if not isinstance(normalized, dict):
            raise OutputWriteError("Checkpoint result must be a JSON object.")
        completion = response_completion_metadata(normalized)
        item = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "method": self.method,
            "stage": str(stage),
            "item_key": str(item_key),
            "prompt_sha256": prompt_digest(system_prompt, user_prompt),
            "completion": completion,
            "result": normalized,
            "result_sha256": canonical_digest(normalized),
        }
        self.payload["items"][_checkpoint_item_id(stage, item_key)] = item
        _set_budget_metadata(self.payload, budget)
        self.payload["status"] = (
            "in_progress" if completion["complete"] is True else "partial"
        )
        if completion["complete"] is True:
            self.payload.pop("partial_stage", None)
            self.payload.pop("pending_items", None)
            self.payload.pop("partial_message", None)
        self.payload["updated_at_unix"] = time.time()
        self.payload.pop("last_failure", None)
        self._write()
        return completion["complete"] is True

    def record_failure(
        self,
        stage: str,
        item_key: str,
        exc: BaseException,
        *,
        budget=None,
    ) -> None:
        _set_budget_metadata(self.payload, budget)
        self.payload["status"] = "partial"
        self.payload["last_failure"] = {
            "stage": str(stage),
            "item_key": str(item_key),
            "type": type(exc).__name__,
            "message": " ".join(str(exc).splitlines()).strip(),
        }
        self.payload["updated_at_unix"] = time.time()
        self._write()

    def sync_budget(self, budget) -> None:
        _set_budget_metadata(self.payload, budget)
        self.payload["updated_at_unix"] = time.time()
        self._write()

    def mark_partial(
        self,
        *,
        stage: str,
        pending_items: list[str] | None = None,
        message: str = "",
        budget=None,
    ) -> None:
        _set_budget_metadata(self.payload, budget)
        self.payload["status"] = "partial"
        self.payload["partial_stage"] = str(stage)
        self.payload["pending_items"] = [
            str(item) for item in (pending_items or [])
        ]
        self.payload["partial_message"] = " ".join(
            str(message).splitlines()
        ).strip()
        self.payload["updated_at_unix"] = time.time()
        self._write()

    def finalize(self, budget=None) -> None:
        _set_budget_metadata(self.payload, budget)
        self.payload["status"] = "complete"
        self.payload["completed_at_unix"] = time.time()
        self.payload["updated_at_unix"] = self.payload["completed_at_unix"]
        self.payload.pop("last_failure", None)
        self.payload.pop("partial_stage", None)
        self.payload.pop("pending_items", None)
        self.payload.pop("partial_message", None)
        self._write()

    def _write(self) -> None:
        try:
            atomic_write_json(self.path, self.payload)
        except Exception as exc:
            raise OutputWriteError(
                f"Could not write inference checkpoint {self.path}: {exc}"
            ) from exc


def write_run_status(
    output_dir: str | Path,
    *,
    method: str,
    status: str,
    stage: str,
    pending_items: list[str] | None = None,
    message: str = "",
) -> None:
    payload = {
        "schema_version": RUN_STATUS_SCHEMA_VERSION,
        "method": str(method),
        "status": str(status),
        "stage": str(stage),
        "pending_items": [str(item) for item in (pending_items or [])],
        "message": " ".join(str(message).splitlines()).strip(),
    }
    try:
        atomic_write_json(Path(output_dir) / RUN_STATUS_FILENAME, payload)
    except Exception as exc:
        raise OutputWriteError(
            f"Could not write run status in {output_dir}: {exc}"
        ) from exc
