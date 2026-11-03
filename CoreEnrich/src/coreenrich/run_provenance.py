"""Input hashing and report provenance for a completed run."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from coreenrich.resource_limits import (
    DIR_HASH_MAX_BYTES,
    DIR_HASH_MAX_DEPTH,
    DIR_HASH_MAX_FILES,
    ResourceLimitError,
)
from coreenrich.version import __version__ as COREENRICH_VERSION
from coreenrich.workflow import InputValidationError

_FINGERPRINT_PARAM_KEYS = (
    "method",
    "model",
    "model_compute",
    "n_ctx",
    "n_gpu_layers",
    "system_reserve_memory_pct",
    "geneinfo",
    "organism",
    "nes_mode",
    "nes_percentile",
    "nes",
    "pval",
    "fdr",
    "cluster_max",
    "seed",
    "temp",
    "cluster_method",
    "lea_core",
    "self_assess",
    "pos_phen",
    "neg_phen",
)


def file_sha256(path: str | Path, max_bytes: int | None = None) -> str:
    """Hash a complete file by default.

    ``max_bytes`` is retained only for callers that explicitly request a
    bounded diagnostic hash. Run identity and provenance never pass it.
    """
    digest = hashlib.sha256()
    remaining = None if max_bytes is None else int(max_bytes)
    with open(path, "rb") as handle:
        while remaining is None or remaining > 0:
            read_size = 4 * 1024 * 1024
            if remaining is not None:
                read_size = min(read_size, remaining)
            chunk = handle.read(read_size)
            if not chunk:
                break
            digest.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    return digest.hexdigest()


def _directory_sha256(path: Path) -> tuple[str, int, int]:
    digest = hashlib.sha256()
    total_size = 0
    file_count = 0
    for child in sorted(
        (item for item in path.rglob("*") if item.is_file()),
        key=lambda item: item.relative_to(path).as_posix(),
    ):
        if child.is_symlink():
            raise InputValidationError(
                f"Input directory contains a symbolic-link file: {child}"
            )
        relative = child.relative_to(path).as_posix()
        depth = relative.count("/")
        if depth > DIR_HASH_MAX_DEPTH:
            raise ResourceLimitError(
                f"Input directory exceeds maximum depth ({DIR_HASH_MAX_DEPTH}): {child}"
            )
        if file_count >= DIR_HASH_MAX_FILES:
            raise ResourceLimitError(
                f"Input directory exceeds the {DIR_HASH_MAX_FILES} file hash limit."
            )
        stat_result = child.stat()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(int(stat_result.st_size)).encode("ascii"))
        digest.update(b"\0")
        with open(child, "rb") as handle:
            while True:
                chunk = handle.read(4 * 1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        total_size += int(stat_result.st_size)
        if total_size > DIR_HASH_MAX_BYTES:
            raise ResourceLimitError(
                f"Input directory exceeds the {DIR_HASH_MAX_BYTES} byte hash limit."
            )
        file_count += 1
    if not file_count:
        raise InputValidationError(f"Input directory contains no files: {path}")
    return digest.hexdigest(), total_size, file_count


def path_identity(path: str | Path, *, role: str) -> dict:
    """Return a full content identity for an input file or directory."""
    supplied = Path(path).expanduser()
    if supplied.is_symlink():
        raise InputValidationError(
            f"Input path must not be a symbolic link: {supplied}"
        )
    source = supplied.resolve(strict=True)
    if source.is_file():
        stat_result = source.stat()
        return {
            "role": role,
            "path": str(source),
            "kind": "file",
            "size": int(stat_result.st_size),
            "sha256": file_sha256(source),
        }
    if source.is_dir():
        digest, total_size, file_count = _directory_sha256(source)
        return {
            "role": role,
            "path": str(source),
            "kind": "directory",
            "size": total_size,
            "file_count": file_count,
            "sha256": digest,
        }
    raise InputValidationError(
        f"Input path is not a regular file or directory: {source}"
    )


def canonical_run_params(params) -> dict:
    """Return the stable, non-secret parameters that can affect run results."""
    return {
        key: getattr(params, key, None)
        for key in _FINGERPRINT_PARAM_KEYS
        if hasattr(params, key)
    }


def _canonical_digest(payload: object) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def run_params_fingerprint(params) -> str:
    return _canonical_digest(canonical_run_params(params))


def build_input_identities(params) -> list[dict]:
    identities: list[dict] = []
    for role in ("zip", "gct"):
        raw = getattr(params, role, None)
        if raw:
            identities.append(path_identity(raw, role=role))
    return identities


def _collect_response_metadata(value, *, finish: list[str], usage: list[dict]) -> None:
    if isinstance(value, dict):
        for key, metadata_value in value.items():
            if key.endswith("finish_reason") and metadata_value:
                finish.append(str(metadata_value))
            if (
                key.endswith("usage")
                and isinstance(metadata_value, dict)
                and metadata_value
            ):
                usage.append(dict(metadata_value))
        for nested in value.values():
            _collect_response_metadata(nested, finish=finish, usage=usage)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            _collect_response_metadata(nested, finish=finish, usage=usage)


def build_run_provenance(
    params,
    input_paths: list[str] | None = None,
    analysis_payload: dict | None = None,
) -> dict:
    hashes: dict[str, str] = {}
    for raw in input_paths or []:
        if not raw:
            continue
        path = Path(raw)
        if path.is_file():
            try:
                hashes[path.name] = file_sha256(path)
            except OSError:
                continue
    budget = getattr(params, "run_budget", None)
    finish_reasons: list[str] = []
    usage_records: list[dict] = []
    if analysis_payload:
        _collect_response_metadata(
            analysis_payload, finish=finish_reasons, usage=usage_records
        )
    try:
        inputs = build_input_identities(params)
    except (OSError, InputValidationError, ResourceLimitError):
        inputs = []
    annotation = getattr(params, "annotation_provenance", None)
    if not isinstance(annotation, (dict, list)):
        annotation = None
    network = getattr(params, "network_provenance", None)
    if not isinstance(network, dict):
        network = None
    return {
        "coreenrich_version": COREENRICH_VERSION,
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "model": getattr(params, "model", "") or "",
        "method": getattr(params, "method", "") or "",
        "input_sha256": hashes,
        "llm_calls": getattr(budget, "calls", None),
        "llm_budget": (
            {
                "calls": int(getattr(budget, "calls", 0)),
                "total_tokens": int(getattr(budget, "total_tokens", 0)),
                "elapsed_runtime_sec": float(
                    getattr(budget, "elapsed_runtime_sec", 0.0)
                ),
            }
            if budget is not None
            else None
        ),
        "resolved_organism": getattr(params, "organism", "") or "",
        "finish_reasons": sorted(set(finish_reasons)),
        "usage": usage_records,
        "run_params": canonical_run_params(params),
        "run_params_sha256": run_params_fingerprint(params),
        "inputs": inputs,
        "model_identity": getattr(params, "model_identity", None),
        "external_data_services": list(
            getattr(params, "external_data_services", []) or []
        ),
        "annotation": annotation,
        "network": network,
    }
