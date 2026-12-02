"""Typed workflow failures and preflight checks for analysis runs."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path


PARTIAL_EXIT_CODE = 2
INPUT_ERROR_EXIT_CODE = 3
RESOURCE_ERROR_EXIT_CODE = 4
MODEL_ERROR_EXIT_CODE = 5
EXTERNAL_SERVICE_ERROR_EXIT_CODE = 6
OUTPUT_ERROR_EXIT_CODE = 7
ERROR_MARKER_PREFIX = "COREENRICH_CONTROL"
CONTROL_TOKEN_ENV = "COREENRICH_CONTROL_TOKEN"
_CONTROL_TOKEN_RE = re.compile(r"^[a-f0-9]{32,128}$")


class WorkflowError(Exception):
    """Expected, user-facing analysis failure."""

    exit_code = 1
    kind = "workflow"


class InputValidationError(WorkflowError):
    """The configured scientific input is missing or malformed."""

    exit_code = INPUT_ERROR_EXIT_CODE
    kind = "input"


class ResourceWorkflowError(WorkflowError):
    """A configured input or run exceeds a resource ceiling."""

    exit_code = RESOURCE_ERROR_EXIT_CODE
    kind = "resource"


class RunActiveError(WorkflowError):
    """Another process still owns the selected run directory."""

    exit_code = RESOURCE_ERROR_EXIT_CODE
    kind = "run-active"


class ModelSetupError(WorkflowError):
    """The requested model could not be resolved, downloaded, or loaded."""

    exit_code = MODEL_ERROR_EXIT_CODE
    kind = "model"


class ExternalServiceError(WorkflowError):
    """An external scientific-data or model service failed."""

    exit_code = EXTERNAL_SERVICE_ERROR_EXIT_CODE
    kind = "external-service"


class OutputWriteError(WorkflowError):
    """A run artifact could not be persisted safely."""

    exit_code = OUTPUT_ERROR_EXIT_CODE
    kind = "output"


def _control_token() -> str:
    token = os.environ.get(CONTROL_TOKEN_ENV, "").strip().lower()
    return token if _CONTROL_TOKEN_RE.fullmatch(token) else ""


def workflow_control_marker(marker_type: str, **payload) -> str:
    """Return one authenticated, JSON-framed worker-to-GUI control line."""
    body = {"type": str(marker_type), **payload}
    encoded = json.dumps(body, ensure_ascii=True, separators=(",", ":"))
    return f"{ERROR_MARKER_PREFIX}|{_control_token()}|{encoded}"


def workflow_error_marker(exc: WorkflowError) -> str:
    """Return a stable, single-line worker-to-GUI error marker."""
    return workflow_control_marker(
        "error",
        kind=exc.kind,
        exit_code=int(exc.exit_code),
        message=" ".join(str(exc).splitlines()).strip(),
    )


def _require_number_in_range(params, name: str, minimum: float, maximum: float) -> None:
    if not hasattr(params, name):
        return
    raw = getattr(params, name)
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise InputValidationError(f"{name} must be numeric.") from exc
    if not minimum <= value <= maximum:
        raise InputValidationError(
            f"{name} must be between {minimum:g} and {maximum:g}; got {raw!r}."
        )


def _validate_numeric_options(params) -> None:
    _require_number_in_range(params, "pval", 0.0, 1.0)
    _require_number_in_range(params, "fdr", 0.0, 1.0)
    _require_number_in_range(params, "nes_percentile", 0.0, 100.0)
    _require_number_in_range(params, "nes", 0.0, 100.0)
    _require_number_in_range(params, "temp", 0.0, 1.0)

    for name, minimum in (("cluster_max", 1), ("seed", 0), ("n_ctx", 1)):
        if not hasattr(params, name) or getattr(params, name) is None:
            continue
        try:
            value = int(getattr(params, name))
        except (TypeError, ValueError) as exc:
            raise InputValidationError(f"{name} must be an integer.") from exc
        if value < minimum:
            raise InputValidationError(f"{name} must be at least {minimum}; got {value}.")
        if name == "cluster_max" and value > 200:
            raise InputValidationError(
                f"cluster_max must be at most 200; got {value}."
            )

    if hasattr(params, "n_gpu_layers") and getattr(params, "n_gpu_layers") is not None:
        try:
            value = int(getattr(params, "n_gpu_layers"))
        except (TypeError, ValueError) as exc:
            raise InputValidationError("n_gpu_layers must be an integer.") from exc
        if value < -1:
            raise InputValidationError(
                f"n_gpu_layers must be -1 or greater; got {value}."
            )


def validate_run_inputs(params) -> None:
    """Reject missing/invalid method inputs before workspace or model work."""
    method = (getattr(params, "method", None) or "").strip().lower()
    if method not in ("lea", "lera", "annotate"):
        raise InputValidationError(f"Unsupported method: {method!r}")

    zip_path = getattr(params, "zip", None)
    if not zip_path:
        raise InputValidationError(
            "Please provide --zip with a GSEA ZIP/directory or a GMT file."
        )
    zip_path = Path(str(zip_path))
    if not zip_path.exists():
        raise InputValidationError(f"Input path does not exist: {zip_path}")

    if method == "annotate" and zip_path.suffix.lower() != ".gmt":
        raise InputValidationError("Annotate requires a .gmt file for --zip.")
    if method in ("lea", "lera") and zip_path.is_file():
        if zip_path.suffix.lower() != ".zip":
            raise InputValidationError(
                "LEA/LERA --zip must be a GSEA .zip archive or an extracted directory."
            )

    if method == "lera":
        gct = getattr(params, "gct", None)
        if not gct:
            raise InputValidationError(
                "The --gct argument is required when --method lera is selected."
            )
        gct_path = Path(str(gct))
        if not gct_path.exists():
            raise InputValidationError(f"GCT file does not exist: {gct_path}")
        if not gct_path.is_file() or gct_path.suffix.lower() != ".gct":
            raise InputValidationError("LERA --gct must name a .gct file.")

    _validate_numeric_options(params)


def preflight_method_inputs(params) -> dict:
    """Parse method inputs before creating a run workspace or loading a model.

    The returned dictionary contains the gene identifiers needed for organism
    resolution. No archive extraction, model download, network request, or run
    artifact write occurs here.
    """
    validate_run_inputs(params)
    method = (getattr(params, "method", "") or "").strip().lower()
    try:
        if method == "annotate":
            from coreenrich.gsea_parse import parse_gmt_file

            rows = parse_gmt_file(str(params.zip))
            if not rows:
                raise InputValidationError("GMT input contains no gene sets.")
            return {
                "method": method,
                "genes": [gene for _, _, members in rows for gene in members],
                "set_count": len(rows),
            }

        from coreenrich.gsea_parse import filter_gsea_results, inspect_gsea_input

        inspected = inspect_gsea_input(str(params.zip))
        filtered = filter_gsea_results(
            inspected["results"],
            params.pval,
            params.fdr,
            nes_mode=getattr(params, "nes_mode", "percentile"),
            nes=params.nes,
            nes_percentile=getattr(params, "nes_percentile", 15),
        )
        if filtered.empty:
            raise InputValidationError(
                "No gene sets pass the configured NES, p-value, and FDR filters."
            )
        inspected["filtered_set_count"] = int(len(filtered))
        inspected["method"] = method

        if method == "lera":
            from coreenrich.lera_lm import gct_identifier_coverage, parse_gct
            from coreenrich.resource_limits import LERA_MIN_GCT_COVERAGE

            _, _, gct_data = parse_gct(str(params.gct))
            coverage, missing = gct_identifier_coverage(
                inspected.get("genes") or [], gct_data
            )
            inspected["gct_coverage"] = coverage
            inspected["gct_missing_count"] = len(missing)
            if coverage < LERA_MIN_GCT_COVERAGE:
                raise InputValidationError(
                    "GCT covers only "
                    f"{coverage:.0%} of ranked-list genes "
                    f"({len(missing)} missing); minimum is "
                    f"{LERA_MIN_GCT_COVERAGE:.0%}."
                )
        return inspected
    except WorkflowError:
        raise
    except Exception as exc:
        from coreenrich.gsea_parse import GmtParseError, GseaPairingError
        from coreenrich.resource_limits import ResourceLimitError

        if isinstance(exc, ResourceLimitError):
            raise ResourceWorkflowError(str(exc)) from exc
        if isinstance(
            exc,
            (
                GmtParseError,
                GseaPairingError,
                FileNotFoundError,
                OSError,
                UnicodeError,
                ValueError,
            ),
        ):
            raise InputValidationError(str(exc)) from exc
        raise


def required_data_transmission_services(params) -> tuple[str, ...]:
    """Return services selected by geneinfo and model for this run."""
    from coreenrich.model_catalog import is_openai_model_name
    from coreenrich.option_specs import geneinfo_fetches_annotations

    services: list[str] = []
    if is_openai_model_name(getattr(params, "model", "")):
        services.append("OpenAI (analysis prompts and prior model output)")
    if geneinfo_fetches_annotations(getattr(params, "geneinfo", "full")):
        services.append("MyGene.info (gene identifiers)")
    return tuple(services)


def require_nonempty_mapping(result, *, what: str):
    if not result:
        raise WorkflowError(f"{what} produced no clusters; refusing empty success.")
    return result


def analysis_has_incomplete(value) -> bool:
    """Return whether an analysis payload contains an explicit incomplete result.

    Reasoning text and other metadata do not affect completion. Only an
    ``incomplete`` flag set to ``True`` at any nested result level does.
    """
    if isinstance(value, dict):
        if value.get("incomplete") is True:
            return True
        return any(analysis_has_incomplete(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(analysis_has_incomplete(item) for item in value)
    return False


def analysis_run_status(value) -> str:
    """Return the persisted run status for an analysis payload."""
    return "partial" if analysis_has_incomplete(value) else "complete"
