"""Post-run self-assessment: critique a finished LEA/LERA/Annotate report.

Writes a new output directory; never modifies the source report.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from coreenrich.gguf_utils import (
    _model_cache_dir,
    ensure_model_available,
    find_cached_gguf_for_repo,
    get_hf_token,
    remove_cached_model_artifacts,
)
from coreenrich.lea_io import (
    begin_run_log,
    diag,
    ensure_stdio_streams,
    str_to_bool,
    transcript,
)
from coreenrich.lea_paths import (
    atomic_write_json,
    create_run_output_dir,
)
from coreenrich.model_catalog import LLAMACPP_MODELS, resolve_model_name as resolve_model_name_from_catalog
import coreenrich.option_specs as option_specs
from coreenrich.resource_limits import (
    CANCEL_REQUEST_FILENAME,
    ResourceLimitError,
    attach_run_budget,
    clear_run_budget,
)
from coreenrich.run_provenance import build_run_provenance, file_sha256
from coreenrich.workflow import (
    InputValidationError,
    ModelSetupError,
    OutputWriteError,
    WorkflowError,
    workflow_control_marker,
    workflow_error_marker,
)

SELF_ASSESS_OUTFILE = "Self_Assessment"

_LAST_RUN_SAVE_MODEL_TO_CACHE = True
_LAST_RUN_MODEL = ""
_LAST_RUN_DOWNLOADED_MODEL = False


def resolve_report_json(path: str | Path) -> Path:
    """Accept a .json or .html report path and return the sibling .json."""
    report = Path(path)
    if not report.is_file():
        raise InputValidationError(f"Results file not found: {report}")
    if report.suffix.lower() == ".json":
        return report.resolve()
    if report.suffix.lower() == ".html":
        json_path = report.with_suffix(".json")
        if not json_path.is_file():
            raise InputValidationError(
                f"No sibling JSON report for {report.name} at {json_path}"
            )
        return json_path.resolve()
    raise InputValidationError(
        f"Results path must be a .json or .html report, got: {report}"
    )


def load_json_file(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise OutputWriteError(f"Could not read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise InputValidationError(f"Invalid JSON in {path}: {exc}") from exc


def detect_source_method(
    report_json: Path,
    payload: dict,
    source_dir: Path,
) -> str:
    """Detect lea / lera / annotate from filename, params, or provenance."""
    name = report_json.name.lower()
    if name == "lea_cluster_analysis.json":
        return "lea"
    if name == "lera_analysis.json":
        return "lera"
    if ".annotate" in name:
        return "annotate"

    params_path = source_dir / "params.json"
    if params_path.is_file():
        params_payload = load_json_file(params_path)
        if isinstance(params_payload, dict):
            method = str(params_payload.get("method") or "").strip().lower()
            if method in {"lea", "lera", "annotate"}:
                return method

    provenance = payload.get("provenance") if isinstance(payload, dict) else None
    if isinstance(provenance, dict):
        method = str(provenance.get("method") or "").strip().lower()
        if method in {"lea", "lera", "annotate"}:
            return method
        run_params = provenance.get("run_params")
        if isinstance(run_params, dict):
            method = str(run_params.get("method") or "").strip().lower()
            if method in {"lea", "lera", "annotate"}:
                return method

    raise InputValidationError(
        "Could not determine source method (lea/lera/annotate) for "
        f"{report_json.name}. Place the report in its original run folder "
        "with params.json, or use a standard report filename."
    )


def analysis_response_text(cluster: dict) -> str:
    """Prefer integrated annotate response, then the primary analysis response."""
    for key in ("integration_response", "response"):
        value = cluster.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def has_usable_self_assessment(cluster: dict) -> bool:
    sa = cluster.get("self_assessment")
    if not isinstance(sa, dict):
        return False
    if sa.get("status") == "not_applicable":
        return False
    if sa.get("incomplete") is True:
        return False
    response = sa.get("response")
    return isinstance(response, str) and bool(response.strip())


def _cluster_gene_entry(raw: Any) -> dict | None:
    if not isinstance(raw, dict):
        return None
    core_genes = raw.get("core_genes")
    if core_genes is None:
        return None
    gene_count = raw.get("gene_count")
    if gene_count is None:
        if isinstance(core_genes, dict):
            gene_count = len(core_genes)
        elif isinstance(core_genes, list):
            gene_count = len(core_genes)
        else:
            return None
    return {
        "gene_count": int(gene_count),
        "core_genes": core_genes,
        "gene_sets": raw.get("gene_sets") or [],
    }


def _load_mapping(path: Path) -> dict:
    if not path.is_file():
        return {}
    payload = load_json_file(path)
    return payload if isinstance(payload, dict) else {}


def rebuild_annotate_cluster_data_from_gmt(source_dir: Path) -> dict[str, dict]:
    """Rebuild Annotate gene context when Cluster_Data.json is missing."""
    params_path = source_dir / "params.json"
    if not params_path.is_file():
        return {}
    params_payload = load_json_file(params_path)
    if not isinstance(params_payload, dict):
        return {}
    gmt_path = params_payload.get("zip")
    if not gmt_path or not str(gmt_path).lower().endswith(".gmt"):
        return {}
    gmt = Path(str(gmt_path))
    if not gmt.is_file():
        return {}

    from coreenrich.gsea_parse import parse_gmt_file
    from coreenrich.utils import ANNOTATION_UNAVAILABLE

    rows = parse_gmt_file(str(gmt))
    rebuilt: dict[str, dict] = {}
    for set_name, description, members in rows:
        rebuilt[set_name] = {
            "gene_sets": [set_name],
            "description": description,
            "gene_count": len(members),
            "core_genes": {g: ANNOTATION_UNAVAILABLE for g in members},
        }
    return rebuilt


def load_gene_context(method: str, source_dir: Path) -> dict[str, dict]:
    """Map analysis cluster keys -> {gene_count, core_genes, ...}."""
    method = method.lower().strip()
    if method in {"lea", "annotate"}:
        cluster_path = source_dir / "Cluster_Data.json"
        data = _load_mapping(cluster_path)
        if not data and method == "annotate":
            data = rebuild_annotate_cluster_data_from_gmt(source_dir)
        if not data:
            raise InputValidationError(
                f"Missing gene context for {method} report in {source_dir}. "
                "Expected Cluster_Data.json "
                + (
                    "(or a still-present GMT referenced by params.json)."
                    if method == "annotate"
                    else "."
                )
            )
        out: dict[str, dict] = {}
        for key, raw in data.items():
            entry = _cluster_gene_entry(raw)
            if entry is not None:
                out[str(key)] = entry
        return out

    if method == "lera":
        pos = _load_mapping(source_dir / "Residual_Positive_Cluster_Data.json")
        neg = _load_mapping(source_dir / "Residual_Negative_Cluster_Data.json")
        if not pos and not neg:
            raise InputValidationError(
                f"Missing LERA residual cluster gene files in {source_dir}."
            )
        out = {}
        for cid, raw in pos.items():
            entry = _cluster_gene_entry(raw)
            if entry is not None:
                out[f"Upregulated_Cluster_{cid}"] = entry
        for cid, raw in neg.items():
            entry = _cluster_gene_entry(raw)
            if entry is not None:
                out[f"Downregulated_Cluster_{cid}"] = entry
        return out

    raise InputValidationError(f"Unsupported method for self-assessment: {method}")


def gene_sidecar_basenames(method: str) -> list[str]:
    method = method.lower().strip()
    if method in {"lea", "annotate"}:
        return ["Cluster_Data.json"]
    if method == "lera":
        return [
            "Residual_Positive_Cluster_Data.json",
            "Residual_Negative_Cluster_Data.json",
        ]
    return []


def copy_gene_sidecars(
    method: str, source_dir: Path, dest_dir: Path, gene_context: dict[str, dict]
) -> None:
    """Copy or synthesize gene sidecars into the new output directory."""
    method = method.lower().strip()
    if method in {"lea", "annotate"}:
        src = source_dir / "Cluster_Data.json"
        dest = dest_dir / "Cluster_Data.json"
        if src.is_file():
            shutil.copy2(src, dest)
        else:
            # Synthesize from resolved gene_context (annotate GMT rebuild).
            payload = {
                key: {
                    "gene_sets": value.get("gene_sets") or [key],
                    "gene_count": value["gene_count"],
                    "core_genes": value["core_genes"],
                }
                for key, value in gene_context.items()
            }
            atomic_write_json(dest, payload)
        return

    if method == "lera":
        for name in gene_sidecar_basenames(method):
            src = source_dir / name
            if src.is_file():
                shutil.copy2(src, dest_dir / name)


def select_clusters_for_assessment(
    analysis: dict,
    gene_context: dict[str, dict],
    *,
    force: bool,
) -> list[tuple[str, dict, dict]]:
    """Return (cluster_key, cluster_dict, gene_entry) triples to assess."""
    selected: list[tuple[str, dict, dict]] = []
    for key, cluster in analysis.items():
        if not isinstance(cluster, dict):
            continue
        if cluster.get("analysis_status") == "not_applicable":
            continue
        text = analysis_response_text(cluster)
        if not text:
            continue
        if text.startswith("Analysis skipped:"):
            continue
        if has_usable_self_assessment(cluster) and not force:
            continue
        gene_entry = gene_context.get(str(key))
        if gene_entry is None or int(gene_entry.get("gene_count") or 0) <= 0:
            continue
        selected.append((str(key), cluster, gene_entry))
    return selected


def apply_self_assessments(
    payload: dict,
    assessments: dict[str, dict],
    *,
    source_report: Path,
    source_method: str,
    assessment_provenance: dict | None = None,
) -> dict:
    """Return a deep-copied payload with self_assessment fields filled in."""
    updated = copy.deepcopy(payload)
    analysis = updated.get("analysis")
    if not isinstance(analysis, dict):
        raise InputValidationError("Report JSON is missing an analysis mapping.")
    for key, assessment in assessments.items():
        cluster = analysis.get(key)
        if isinstance(cluster, dict):
            cluster["self_assessment"] = assessment

    source_provenance = updated.get("provenance")
    updated["source_provenance"] = (
        copy.deepcopy(source_provenance)
        if isinstance(source_provenance, dict)
        else {}
    )
    provenance = (
        copy.deepcopy(assessment_provenance)
        if isinstance(assessment_provenance, dict)
        else {"method": "self_assess"}
    )
    updated["provenance"] = provenance
    try:
        source_hash = file_sha256(source_report)
    except OSError:
        source_hash = ""
    source_record = {
        "path": str(source_report),
        "sha256": source_hash,
        "method": source_method,
        "tool": "self_assess",
    }
    provenance["source_report"] = dict(source_record)
    provenance["self_assess_source"] = dict(source_record)
    return updated


def _simple_params_namespace(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        model=args.model,
        seed=args.seed,
        temp=args.temp,
        key=getattr(args, "key", "") or "",
        hf_token=getattr(args, "hf_token", "") or "",
        save_model_to_cache=bool(args.save_model_to_cache),
        n_ctx=getattr(args, "n_ctx", None),
        n_gpu_layers=getattr(args, "n_gpu_layers", None),
        model_compute=getattr(args, "model_compute", None),
        method="self_assess",
        self_assess=True,
        force=bool(getattr(args, "force", False)),
        results=str(args.results),
        output_dir=None,
        run_budget=None,
        model_identity=None,
        zip=None,
        gct=None,
        external_data_services=[],
    )


def _prepare_model_client(params: SimpleNamespace):
    from coreenrich.runtime import (
        _build_model_identity,
        initialize_client,
        resolve_runtime_secrets,
    )

    global _LAST_RUN_SAVE_MODEL_TO_CACHE, _LAST_RUN_MODEL, _LAST_RUN_DOWNLOADED_MODEL
    _LAST_RUN_SAVE_MODEL_TO_CACHE = bool(params.save_model_to_cache)
    _LAST_RUN_MODEL = str(params.model or "")
    _LAST_RUN_DOWNLOADED_MODEL = False

    resolve_runtime_secrets(params)
    hf_token_sanitized = get_hf_token(params.hf_token)
    model_path = None
    repo_id = None
    try:
        canonical = resolve_model_name_from_catalog(params.model)
        cfg = LLAMACPP_MODELS.get(canonical) or {}
        repo_id = cfg.get("repo_id")
        filename = cfg.get("filename")
        if repo_id and filename:
            model_path = find_cached_gguf_for_repo(
                repo_id, filename, cache_dir=_model_cache_dir()
            )
            if model_path:
                diag(f"Using cached GGUF for required model: {model_path}")
            else:
                diag(
                    f"Downloading required model files for: {filename!r} "
                    f"from: repo={repo_id!r}"
                )
                try:
                    from coreenrich.resource_limits import run_cancellation_event

                    model_path = ensure_model_available(
                        repo_id,
                        filename,
                        token=hf_token_sanitized,
                        cache_dir=_model_cache_dir(),
                        cancel_event=run_cancellation_event(),
                    )
                    _LAST_RUN_DOWNLOADED_MODEL = True
                    diag(f"GGUF downloaded: {model_path}")
                except Exception as exc:
                    raise ModelSetupError(
                        f"Failed to download required model {filename} "
                        f"from {repo_id}: {exc}"
                    ) from exc
    except WorkflowError:
        raise
    except Exception as exc:
        raise ModelSetupError(f"Model download/prepare failed: {exc}") from exc

    try:
        client, is_llamacpp, exact_model = initialize_client(
            params.model,
            params.key,
            pre_downloaded_model_path=model_path,
            n_ctx_override=getattr(params, "n_ctx", None),
            n_gpu_layers_override=getattr(params, "n_gpu_layers", None),
            model_compute=getattr(params, "model_compute", None),
        )
    except WorkflowError:
        raise
    except Exception as exc:
        raise ModelSetupError(
            f"Could not initialize model {params.model!r}: {exc}"
        ) from exc

    params.model_identity = _build_model_identity(
        params,
        is_llamacpp=is_llamacpp,
        exact_model=exact_model,
        repo_id=repo_id,
        model_path=model_path,
        client=client,
    )
    diag(f"Initialized client: is_llamacpp={is_llamacpp}, model={exact_model}")
    from coreenrich.runtime import _retain_llama_client

    _retain_llama_client(client, is_llamacpp)
    return client, is_llamacpp, exact_model


def run_self_assessment(args: argparse.Namespace) -> int:
    """Assess clusters in a finished report; write a new output directory."""
    from coreenrich.runtime import (
        _refresh_final_model_identity,
        generate_self_assessment,
        save_analysis_results,
    )

    report_json = resolve_report_json(args.results)
    source_dir = report_json.parent
    payload = load_json_file(report_json)
    if not isinstance(payload, dict):
        raise InputValidationError("Report JSON root must be an object.")
    analysis = payload.get("analysis")
    if not isinstance(analysis, dict) or not analysis:
        raise InputValidationError("Report JSON has no analysis clusters to assess.")

    source_method = detect_source_method(report_json, payload, source_dir)
    gene_context = load_gene_context(source_method, source_dir)
    force = bool(getattr(args, "force", False))
    selected = select_clusters_for_assessment(analysis, gene_context, force=force)
    if not selected:
        raise InputValidationError(
            "No clusters need self-assessment "
            "(empty responses, missing gene context, or already assessed; "
            "pass --force to redo existing assessments)."
        )

    params = _simple_params_namespace(args)
    try:
        output_dir = create_run_output_dir("self_assess", str(report_json))
    except OSError as exc:
        raise OutputWriteError(
            f"Could not create the self_assess run directory: {exc}"
        ) from exc
    params.output_dir = str(output_dir)
    cancel_path = output_dir / CANCEL_REQUEST_FILENAME
    try:
        cancel_path.unlink(missing_ok=True)
    except OSError as exc:
        raise OutputWriteError(
            f"Could not clear a stale cancellation request in {output_dir}: {exc}"
        ) from exc
    attach_run_budget(params, cancel_path=cancel_path)
    try:
        begin_run_log(str(output_dir))
        from coreenrich.runtime import save_run_params

        save_run_params(str(output_dir), params)
    except OSError as exc:
        raise OutputWriteError(
            f"Could not initialize self-assess run artifacts: {exc}"
        ) from exc

    diag(
        workflow_control_marker(
            "output_dir", path=str(Path(output_dir).resolve())
        )
    )
    diag(f"self_assess output directory: {output_dir}")
    copy_gene_sidecars(source_method, source_dir, output_dir, gene_context)

    client, is_llamacpp, exact_model = _prepare_model_client(params)

    assessments: dict[str, dict] = {}
    for cluster_key, cluster, gene_entry in selected:
        response_text = analysis_response_text(cluster)
        diag(f"Self-assessing {cluster_key}...")
        assessment = generate_self_assessment(
            client,
            params.model,
            is_llamacpp,
            exact_model,
            cluster_key,
            gene_entry,
            response_text,
            params,
        )
        assessments[cluster_key] = assessment
        transcript(f"Self Assessment for {cluster_key}")
        transcript(assessment.get("response") or "")

    # Preserve already-present assessments for clusters we skipped.
    for key, cluster in analysis.items():
        if key in assessments:
            continue
        if isinstance(cluster, dict) and has_usable_self_assessment(cluster):
            assessments[str(key)] = copy.deepcopy(cluster["self_assessment"])

    identity = (
        params.model_identity
        if isinstance(params.model_identity, dict)
        else {}
    )
    _refresh_final_model_identity(
        params,
        client=client,
        is_llamacpp=is_llamacpp,
        exact_model=exact_model,
        repo_id=identity.get("repo_id"),
        model_path=getattr(client, "model_path", None),
    )
    assessment_provenance = build_run_provenance(
        params,
        [],
        analysis_payload={"analysis": assessments},
    )
    updated = apply_self_assessments(
        payload,
        assessments,
        source_report=report_json,
        source_method=source_method,
        assessment_provenance=assessment_provenance,
    )
    report_status = save_analysis_results(
        str(output_dir), SELF_ASSESS_OUTFILE, updated, params
    )
    diag(
        f"Wrote {SELF_ASSESS_OUTFILE}.json / .html "
        f"(status={report_status}) in {output_dir}"
    )
    from coreenrich.workflow import PARTIAL_EXIT_CODE

    return PARTIAL_EXIT_CODE if report_status == "partial" else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run self-assessment on a finished CoreEnrich report "
            "(LEA, LERA, or Annotate). Writes a new output directory."
        )
    )
    parser.add_argument(
        "--results",
        required=True,
        help="Path to a finished .json or .html analysis report.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=option_specs.MODEL_DEFAULT,
        help=option_specs.MODEL_HELP,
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
    parser.add_argument(
        "--save_model_to_cache",
        type=str_to_bool,
        default=option_specs.SAVE_MODEL_TO_CACHE_SPEC.parser_default,
        help=option_specs.SAVE_MODEL_TO_CACHE_SPEC.help,
    )
    parser.add_argument(
        "--n_ctx",
        type=int,
        default=None,
        help="Optional llama.cpp context-size override.",
    )
    parser.add_argument(
        "--n_gpu_layers",
        type=int,
        default=None,
        help="Optional llama.cpp GPU-layer override.",
    )
    parser.add_argument(
        "--model_compute",
        type=str,
        default=None,
        help="Optional local-model compute preference.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run assessment even when clusters already have one.",
    )
    return parser


def _discard_ephemeral_model_cache() -> None:
    from coreenrich.runtime import _release_llama_client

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
    """CLI entry with teardown matching runtime.run_with_cleanup."""
    try:
        ensure_stdio_streams()
        args = build_parser().parse_args()
        exit_code = run_self_assessment(args)
        if exit_code:
            raise SystemExit(exit_code)
    except ResourceLimitError as exc:
        from coreenrich.workflow import ResourceWorkflowError

        wrapped = ResourceWorkflowError(str(exc))
        diag(traceback.format_exc())
        diag(workflow_error_marker(wrapped))
        raise SystemExit(wrapped.exit_code) from exc
    except WorkflowError as exc:
        diag(traceback.format_exc())
        diag(workflow_error_marker(exc))
        raise SystemExit(exc.exit_code) from exc
    except Exception as exc:
        wrapped = WorkflowError(f"Unexpected self-assess worker failure: {exc}")
        diag(workflow_error_marker(wrapped))
        diag(traceback.format_exc())
        raise SystemExit(wrapped.exit_code) from exc
    finally:
        clear_run_budget()
        _discard_ephemeral_model_cache()


def main() -> int:
    ensure_stdio_streams()
    args = build_parser().parse_args()
    return run_self_assessment(args)


if __name__ == "__main__":
    run_with_cleanup()
