"""CoreEnrich session runner for a Claude Agent Skill.

Deterministic steps (parse, filter, cluster, gene lookup, prompt construction,
and HTML rendering) stay in this package. The hosting Claude model writes each
interpretation into ``response.md``. This module does not import the local
GGUF stack or the GUI.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import coreenrich.option_specs as option_specs
from coreenrich.lea_io import (
    begin_run_log,
    clear_run_log,
    safe_output_stem,
    str_to_bool,
)
from coreenrich.lea_paths import (
    atomic_publish_text_pair,
    atomic_write_json,
    atomic_write_text,
    begin_network_session,
    create_run_output_dir,
)
from coreenrich.promptTemplates import (
    generate_cluster_annotation_prompt,
    generate_cluster_prompt,
    generate_individual_cluster_summary_annotation_prompt,
    generate_individual_cluster_summary_prompt,
    generate_lera_cluster_prompt,
    generate_overall_themes_prompt,
    generate_self_assessment_prompt,
    partition_lera_theme_summaries,
)
from coreenrich.reportFormat import generate_report
from coreenrich.resource_limits import (
    CANCEL_REQUEST_FILENAME,
    attach_run_budget,
    clear_run_budget,
)
from coreenrich.response_utils import (
    extract_proposed_name,
    extract_summary_from_response,
)
from coreenrich.run_provenance import build_run_provenance
from coreenrich.workflow import (
    INPUT_ERROR_EXIT_CODE,
    InputValidationError,
    OutputWriteError,
    WorkflowError,
    analysis_run_status,
    preflight_method_inputs,
    require_nonempty_mapping,
    required_data_transmission_services,
    validate_run_inputs,
)

SESSION_FILENAME = "skill_session.json"
STATUS_FILENAME = "skill_status.txt"
TASK_DIRNAME = "skill_task"
STATUS_MARKER = "COREENRICH_SKILL_STATUS"
SCHEMA_VERSION = 1
MAX_RESPONSE_CHARS = 400_000
SKIPPED_RESPONSE = "Analysis skipped: This cluster contained no shared genes."

_SNAPSHOT_KEYS = (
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
    "zip",
    "gct",
    "output_dir",
)


def _jsonable(value):
    """Convert cluster payloads to JSON-safe values."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if value != value:  # NaN
            return None
        return float(value)
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            converted = tolist()
        except Exception:
            converted = value
        else:
            if converted is not value:
                return _jsonable(converted)
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _jsonable(item())
        except Exception:
            pass
    return str(value)


def _model_identity(params) -> dict:
    seed = getattr(params, "seed", 0)
    temperature = getattr(params, "temp", 0.0)
    return {
        "requested": "claude",
        "canonical": "claude",
        "exact_model": "hosting-claude",
        "backend": "claude",
        "seed": int(0 if seed is None else seed),
        "temperature": float(0.0 if temperature is None else temperature),
        "identity_note": (
            "Interpretation is written by the hosting Claude skill. "
            "CoreEnrich does not call a local GGUF model or the OpenAI API."
        ),
    }


def _snapshot(params) -> dict:
    return {
        key: _jsonable(getattr(params, key))
        for key in _SNAPSHOT_KEYS
        if hasattr(params, key)
    }


def _empty_cluster(annotation: bool) -> dict:
    result = {
        "prompt": "No prompt generated: Cluster has no genes.",
        "response": SKIPPED_RESPONSE,
        "reasoning": "",
        "summary": "This cluster contained no shared genes.",
        "summary_reasoning": "",
        "analysis_status": "not_applicable",
        "self_assessment": {"status": "not_applicable"},
    }
    if annotation:
        result["subcluster_analyses"] = {}
    return result


def _make_task(session: dict, kind: str, cluster_key: str, prompt_obj, **extra) -> dict:
    session["task_seq"] = int(session.get("task_seq") or 0) + 1
    if isinstance(prompt_obj, dict):
        user = str(prompt_obj.get("prompt") or "")
        system = str(prompt_obj.get("system_prompt") or "")
        meta = prompt_obj
    else:
        user, system, meta = str(prompt_obj), "", {}
    task = {
        "id": f"t{session['task_seq']:04d}",
        "kind": kind,
        "cluster_key": cluster_key,
        "system_prompt": system,
        "user_prompt": user,
    }
    if isinstance(meta, dict):
        if meta.get("tokens") is not None:
            task["prompt_tokens"] = int(meta["tokens"])
        if meta.get("system_tokens") is not None:
            task["system_tokens"] = int(meta["system_tokens"])
        if meta.get("total_tokens") is not None:
            task["total_tokens"] = int(meta["total_tokens"])
    task.update(extra)
    return task


def _stamp_prompt_meta(target: dict, task: dict, prefix: str = "") -> None:
    target[f"{prefix}system_prompt"] = task.get("system_prompt") or ""
    for source in ("prompt_tokens", "system_tokens", "total_tokens"):
        if source in task:
            target[f"{prefix}{source}"] = task[source]


def _analysis_entry(task: dict, text: str) -> dict:
    entry = {"prompt": task["user_prompt"], "response": text, "reasoning": ""}
    _stamp_prompt_meta(entry, task)
    return entry


def _apply_subcluster(session: dict, task: dict, text: str) -> None:
    key = task["cluster_key"]
    sub_id = task["subcluster_id"]
    entry = session["analysis"].setdefault(
        key,
        {
            "prompt": "",
            "subcluster_analyses": {},
            "reasoning": "",
            "response": "",
        },
    )
    subs = entry.setdefault("subcluster_analyses", {})
    sub_entry = {
        "prompt": task["user_prompt"],
        "response": text,
        "reasoning": "",
        "gene_count": int(task.get("gene_count") or 0),
    }
    _stamp_prompt_meta(sub_entry, task)
    subs[sub_id] = sub_entry
    entry["prompt"] = f"Cluster analyzed via {len(subs)} subclusters"


def _apply(session: dict, task: dict, text: str) -> None:
    kind = task["kind"]
    key = task.get("cluster_key") or ""
    if kind == "cluster_analysis":
        session["analysis"][key] = _analysis_entry(task, text)
        return
    if kind == "subcluster_analysis":
        _apply_subcluster(session, task, text)
        return
    if kind == "self_assessment":
        assessment = {"prompt": task["user_prompt"], "response": text}
        _stamp_prompt_meta(assessment, task)
        session["analysis"][key]["self_assessment"] = assessment
        return
    if kind == "cluster_summary":
        entry = session["analysis"][key]
        entry["summary_reasoning"] = ""
        entry["summary"] = extract_summary_from_response(text, key)
        return
    if kind == "set_integration":
        entry = session["analysis"][key]
        summary, proposed = extract_proposed_name(text)
        entry["summary_reasoning"] = ""
        entry["integration_prompt"] = task["user_prompt"]
        entry["integration_response"] = text
        entry["summary"] = extract_summary_from_response(summary, key)
        if proposed:
            entry["proposed_name"] = proposed
        _stamp_prompt_meta(entry, task, prefix="integration_")
        return
    if kind == "themes":
        session["themes"] = text
        session["themes_reasoning"] = ""
        return
    raise WorkflowError(f"Unknown skill task: {kind}")


def _seed_lea(session: dict, clusters: dict) -> None:
    for key, cluster in clusters.items():
        if int(cluster.get("gene_count") or 0) == 0:
            session["analysis"][key] = _empty_cluster(False)
            continue
        prompt = generate_cluster_prompt(
            gene_sets=cluster.get("gene_sets") or [],
            gene_count=int(cluster.get("gene_count") or 0),
            core_genes=cluster.get("core_genes"),
            direction=int(cluster.get("direction") or 0),
        )
        session["queue"].append(_make_task(session, "cluster_analysis", key, prompt))


def _seed_lera(session: dict, clusters: dict) -> None:
    for key, cluster in clusters.items():
        if not cluster.get("core_genes"):
            session["analysis"][key] = _empty_cluster(False)
            continue
        label = "downregulated" if str(key).startswith("Downregulated_") else "upregulated"
        prompt = generate_lera_cluster_prompt(label, cluster.get("core_genes"))
        session["queue"].append(_make_task(session, "cluster_analysis", key, prompt))


def _seed_annotate(session: dict, clusters: dict, subclusters_by_set: dict) -> None:
    for key, cluster in clusters.items():
        if int(cluster.get("gene_count") or 0) == 0:
            session["analysis"][key] = _empty_cluster(True)
            continue
        subclusters = subclusters_by_set.get(key) or {}
        if not subclusters:
            session["analysis"][key] = {
                "prompt": "Cluster analyzed via 0 subclusters",
                "subcluster_analyses": {},
                "reasoning": "",
                "response": "",
                "summary": "No subcluster analyses to summarize.",
                "summary_reasoning": "",
            }
            continue
        for sub_id, sub in subclusters.items():
            prompt = generate_cluster_annotation_prompt(
                gene_sets=cluster.get("gene_sets") or [key],
                gene_count=int(sub.get("gene_count") or 0),
                core_genes=sub.get("genes"),
                direction=0,
            )
            session["queue"].append(
                _make_task(
                    session,
                    "subcluster_analysis",
                    key,
                    prompt,
                    subcluster_id=str(sub_id),
                    gene_count=int(sub.get("gene_count") or 0),
                )
            )


def _self_assess_tasks(session: dict) -> list:
    tasks = []
    method = session["method"]
    for key, entry in session["analysis"].items():
        if entry.get("response") == SKIPPED_RESPONSE or not entry.get("response"):
            continue
        cluster = session["clusters"].get(key) or {}
        if method == "lea" and int(cluster.get("gene_count") or 0) <= 0:
            continue
        if method == "lera" and not cluster.get("core_genes"):
            continue
        gene_count = cluster.get("gene_count")
        if gene_count is None:
            core = cluster.get("core_genes") or {}
            gene_count = len(core)
        prompt = generate_self_assessment_prompt(
            int(gene_count),
            cluster.get("core_genes") or {},
            entry["response"],
        )
        tasks.append(_make_task(session, "self_assessment", key, prompt))
    return tasks


def _summary_tasks(session: dict) -> list:
    tasks = []
    pos = session["params"].get("pos_phen") or ""
    neg = session["params"].get("neg_phen") or ""
    for key, entry in session["analysis"].items():
        if entry.get("response") == SKIPPED_RESPONSE or entry.get("summary"):
            continue
        if session["method"] == "annotate":
            if not entry.get("subcluster_analyses"):
                entry["summary"] = "No subcluster analyses to summarize."
                entry["summary_reasoning"] = ""
                continue
            prompt = generate_individual_cluster_summary_annotation_prompt(
                key, entry, pos, neg
            )
            tasks.append(_make_task(session, "set_integration", key, prompt))
            continue
        if not entry.get("response"):
            entry["summary"] = "No response to summarize."
            entry["summary_reasoning"] = ""
            continue
        prompt = generate_individual_cluster_summary_prompt(key, entry)
        tasks.append(_make_task(session, "cluster_summary", key, prompt))
    return tasks


def _lea_theme_inputs(session: dict) -> tuple[dict, dict, dict]:
    upregulated: dict = {}
    downregulated: dict = {}
    undirected: dict = {}
    for key, entry in session["analysis"].items():
        summary = entry.get("summary", "No summary available.")
        direction = int((session["clusters"].get(key) or {}).get("direction") or 0)
        if direction == -1:
            downregulated[key] = summary
        elif direction == 1:
            upregulated[key] = summary
        else:
            undirected[key] = summary
    return upregulated, downregulated, undirected


def _theme_tasks(session: dict) -> list:
    pos = session["params"].get("pos_phen") or ""
    neg = session["params"].get("neg_phen") or ""
    if session["method"] == "lera":
        upregulated, downregulated = partition_lera_theme_summaries(session["analysis"])
        prompt = generate_overall_themes_prompt(
            upregulated, downregulated, pos, neg
        )
    else:
        upregulated, downregulated, undirected = _lea_theme_inputs(session)
        prompt = generate_overall_themes_prompt(
            upregulated, downregulated, pos, neg, undirected
        )
    return [_make_task(session, "themes", "themes", prompt)]


def _params_namespace(session: dict) -> SimpleNamespace:
    params = SimpleNamespace(**dict(session.get("params") or {}))
    params.annotation_provenance = session.get("annotation_provenance")
    params.network_provenance = session.get("network_provenance")
    params.external_data_services = list(session.get("external_data_services") or [])
    params.model_identity = session.get("model_identity")
    params.output_dir = session["output_dir"]
    if not hasattr(params, "pos_phen"):
        params.pos_phen = ""
    if not hasattr(params, "neg_phen"):
        params.neg_phen = ""
    return params


def _write_report(output_dir: str, outfile: str, combined: dict, params) -> str:
    payload = dict(combined)
    run_status = analysis_run_status(payload)
    payload["run_status"] = run_status
    if run_status == "partial":
        payload["incomplete"] = True
    if "provenance" not in payload:
        payload["provenance"] = build_run_provenance(
            params,
            [getattr(params, "zip", None), getattr(params, "gct", None)],
            analysis_payload=payload,
        )
    try:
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
    return str(Path(output_dir) / f"{outfile}.html")


def _render_directional(session: dict) -> None:
    params = _params_namespace(session)
    combined = {
        "themes_reasoning": session.get("themes_reasoning") or "",
        "themes": session.get("themes") or "",
        "analysis": session["analysis"],
        "pos_phen": params.pos_phen,
        "neg_phen": params.neg_phen,
    }
    outfile = "LERA_Analysis" if session["method"] == "lera" else "LEA_Cluster_Analysis"
    session["reports"] = [
        _write_report(session["output_dir"], outfile, combined, params)
    ]


def _render_annotate(session: dict) -> None:
    params = _params_namespace(session)
    stems: dict[str, str] = {}
    owners: dict[str, str] = {}
    for name in session["analysis"]:
        stem = safe_output_stem(name)
        prior = owners.get(stem)
        if prior is not None and prior != name:
            raise OutputWriteError(
                "Distinct gene-set names produced the same report filename "
                f"stem: {prior!r} and {name!r}."
            )
        owners[stem] = name
        stems[name] = stem
    reports = []
    for name, entry in session["analysis"].items():
        cluster = (session.get("clusters") or {}).get(name, {})
        combined = {
            "themes_reasoning": "",
            "themes": entry.get("summary") or "Single gene set annotation.",
            "analysis": {name: entry},
            "set_name": name,
            "set_description": cluster.get("description", ""),
            "pos_phen": params.pos_phen,
            "neg_phen": params.neg_phen,
        }
        reports.append(
            _write_report(
                session["output_dir"],
                f"{stems[name]}.annotate",
                combined,
                params,
            )
        )
    session["reports"] = reports


def _fill_forward(session: dict) -> None:
    while not session["queue"] and session["stage"] != "complete":
        stage = session["stage"]
        method = session["method"]
        if stage == "analysis":
            if session.get("self_assess") and method in {"lea", "lera"}:
                tasks = _self_assess_tasks(session)
                if tasks:
                    session["stage"] = "self_assess"
                    session["queue"] = tasks
                    continue
            session["stage"] = "summary"
            session["queue"] = _summary_tasks(session)
            continue
        if stage == "self_assess":
            session["stage"] = "summary"
            session["queue"] = _summary_tasks(session)
            continue
        if stage == "summary":
            if method == "annotate":
                _render_annotate(session)
                session["stage"] = "complete"
                continue
            session["stage"] = "themes"
            session["queue"] = _theme_tasks(session)
            continue
        if stage == "themes":
            _render_directional(session)
            session["stage"] = "complete"
            continue
        raise WorkflowError(f"Unknown skill stage: {stage}")


def _module_present(name: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def environment_adjustments(
    params,
    *,
    have_requests: bool,
    have_igraph: bool,
) -> list[str]:
    """Record sandbox limits and keep the run on a method this interpreter can execute."""
    notes: list[str] = []
    if not have_requests and option_specs.geneinfo_fetches_annotations(
        getattr(params, "geneinfo", "full")
    ):
        params.geneinfo = "none"
        notes.append(
            "Gene info is none because this environment cannot call MyGene.info. "
            "The report uses gene symbols only."
        )
    method = (getattr(params, "method", "") or "").strip().lower()
    if not have_igraph and getattr(params, "cluster_method", "") == "network":
        params.cluster_method = "jaccard"
        notes.append(
            "Clustering is jaccard because python-igraph is not installed."
        )
    elif not have_igraph and method == "annotate":
        notes.append(
            "HumanNet communities are unavailable because python-igraph is not installed. "
            "Annotation uses the semantic or single-cluster fallback."
        )
    return notes


def _prepare_params(params) -> None:
    if not hasattr(params, "pos_phen") or params.pos_phen is None:
        params.pos_phen = ""
    if not hasattr(params, "neg_phen") or params.neg_phen is None:
        params.neg_phen = ""
    if not hasattr(params, "self_assess"):
        params.self_assess = False
    params.model = "claude"
    params.model_identity = _model_identity(params)


def _directory(path) -> Path:
    return Path(path).expanduser().resolve()


def start_session(
    output_dir,
    params,
    clusters: dict,
    subclusters_by_set: dict | None = None,
) -> dict:
    """Queue the first interpretation tasks for an already-built cluster map."""
    output_dir = _directory(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _prepare_params(params)
    params.output_dir = str(output_dir)
    clusters = _jsonable(clusters)
    if subclusters_by_set is not None:
        subclusters_by_set = _jsonable(subclusters_by_set)
    method = (getattr(params, "method", "") or "").strip().lower()
    if method not in {"lea", "lera", "annotate"}:
        raise InputValidationError(f"Unsupported method: {method!r}")
    session = {
        "schema_version": SCHEMA_VERSION,
        "stage": "analysis",
        "method": method,
        "output_dir": str(output_dir),
        "self_assess": bool(getattr(params, "self_assess", False)),
        "task_seq": 0,
        "params": _snapshot(params),
        "model_identity": _jsonable(params.model_identity),
        "annotation_provenance": _jsonable(getattr(params, "annotation_provenance", None)),
        "network_provenance": _jsonable(getattr(params, "network_provenance", None)),
        "external_data_services": _jsonable(
            list(getattr(params, "external_data_services", []) or [])
        ),
        "clusters": clusters,
        "analysis": {},
        "queue": [],
        "themes": "",
        "themes_reasoning": "",
        "reports": [],
        "notes": list(getattr(params, "skill_notes", []) or []),
    }
    if method == "lea":
        _seed_lea(session, clusters)
        atomic_write_json(output_dir / "Cluster_Data.json", clusters)
    elif method == "lera":
        _seed_lera(session, clusters)
    else:
        _seed_annotate(session, clusters, subclusters_by_set or {})
        atomic_write_json(output_dir / "Cluster_Data.json", clusters)
    _fill_forward(session)
    # New sessions reuse task IDs (t0001…). Clear any leftover skill_task files so
    # --force cannot submit a stale response.md against the restarted queue.
    _clear_task_dir(session)
    save_session(session)
    publish_status(session)
    return session


def session_path(output_dir) -> Path:
    return Path(output_dir) / SESSION_FILENAME


def save_session(session: dict) -> None:
    atomic_write_json(session_path(session["output_dir"]), _jsonable(session))


def load_session(output_dir) -> dict:
    output_dir = _directory(output_dir)
    path = session_path(output_dir)
    if not path.is_file():
        raise InputValidationError(f"No skill session at {path}.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise InputValidationError(f"Could not read skill session {path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        raise InputValidationError(f"Unsupported skill session: {path}")
    payload["output_dir"] = str(Path(output_dir))
    return payload


def ensure_session_available(output_dir, force: bool) -> None:
    path = session_path(output_dir)
    if path.exists() and not force:
        raise InputValidationError(
            f"A skill session already exists at {path}. Choose another --session "
            "directory, or pass --force to replace the interpretation state."
        )


def format_status(session: dict) -> str:
    lines = [
        STATUS_MARKER,
        f"session: {session['output_dir']}",
        f"method: {session['method']}",
        f"stage: {session['stage']}",
    ]
    for note in session.get("notes") or []:
        lines.append(f"note: {note}")
    if session["stage"] == "complete":
        lines.append("status: complete")
        for report in session.get("reports") or []:
            lines.append(f"report: {report}")
        return "\n".join(lines) + "\n"
    if not session.get("queue"):
        raise WorkflowError("The skill session has no pending task and is not complete.")
    task = session["queue"][0]
    task_dir = Path(session["output_dir"]) / TASK_DIRNAME
    lines.append(f"pending: {len(session['queue'])}")
    lines.append(f"task: {task['id']}")
    lines.append(f"kind: {task['kind']}")
    if task["kind"] != "themes" and task.get("cluster_key"):
        lines.append(f"cluster: {task['cluster_key']}")
    if task.get("subcluster_id"):
        lines.append(f"subcluster: {task['subcluster_id']}")
    lines.append(f"system: {task_dir / 'system.md'}")
    lines.append(f"user: {task_dir / 'user.md'}")
    lines.append(f"response: {task_dir / 'response.md'}")
    return "\n".join(lines) + "\n"


def _task_dir(session: dict) -> Path:
    return Path(session["output_dir"]) / TASK_DIRNAME


def _write_exact(path: Path, text: str) -> None:
    if text and not text.endswith("\n"):
        text = text + "\n"
    atomic_write_text(path, text)


def _clear_task_dir(session: dict) -> None:
    task_dir = _task_dir(session)
    task_dir.mkdir(parents=True, exist_ok=True)
    for name in ("system.md", "user.md", "response.md", "task_id.txt"):
        path = task_dir / name
        if path.exists():
            path.unlink()


def _materialize_task(session: dict) -> None:
    if session["stage"] == "complete" or not session.get("queue"):
        _clear_task_dir(session)
        return
    task = session["queue"][0]
    task_dir = _task_dir(session)
    task_dir.mkdir(parents=True, exist_ok=True)
    _write_exact(task_dir / "system.md", task.get("system_prompt") or "")
    _write_exact(task_dir / "user.md", task.get("user_prompt") or "")
    id_path = task_dir / "task_id.txt"
    response_path = task_dir / "response.md"
    previous = id_path.read_text(encoding="utf-8").strip() if id_path.is_file() else ""
    if previous != task["id"] or not response_path.exists():
        _write_exact(response_path, "")
    _write_exact(id_path, task["id"])


def publish_status(session: dict) -> str:
    if session["stage"] == "complete":
        _clear_task_dir(session)
    else:
        _materialize_task(session)
    status = format_status(session)
    atomic_write_text(Path(session["output_dir"]) / STATUS_FILENAME, status)
    return status


def _read_response(session: dict, task: dict) -> str:
    task_dir = _task_dir(session)
    id_path = task_dir / "task_id.txt"
    response_path = task_dir / "response.md"
    if not id_path.is_file() or not response_path.is_file():
        raise InputValidationError(
            "Task files are missing. Run the next command, then write response.md."
        )
    recorded = id_path.read_text(encoding="utf-8").strip()
    if recorded != task["id"]:
        raise InputValidationError(
            "response.md does not match the current task. Run the next command "
            "and write the answer for that task."
        )
    text = response_path.read_text(encoding="utf-8").lstrip("\ufeff").strip()
    if not text:
        raise InputValidationError(
            "response.md is empty. Write the scientific answer, then submit again."
        )
    if len(text) > MAX_RESPONSE_CHARS:
        raise InputValidationError(
            f"response.md is larger than {MAX_RESPONSE_CHARS} characters."
        )
    lowered = text.lower()
    if "<untrusted_data" in lowered or "</untrusted_data" in lowered:
        raise InputValidationError(
            "response.md contains an untrusted_data block. Write the analysis, "
            "not a copy of the prompt."
        )
    return text


def submit_session(output_dir) -> dict:
    session = load_session(output_dir)
    if session["stage"] == "complete":
        raise InputValidationError("This session is already complete.")
    if not session.get("queue"):
        raise WorkflowError("This session has no pending task.")
    task = session["queue"][0]
    text = _read_response(session, task)
    _apply(session, task, text)
    session["queue"].pop(0)
    _fill_forward(session)
    save_session(session)
    publish_status(session)
    return session


def refresh_session(output_dir) -> dict:
    session = load_session(output_dir)
    publish_status(session)
    return session


def _prepare_annotate(params) -> tuple[dict, dict]:
    from coreenrich.gsea_parse import parse_gmt_file
    from coreenrich.lea_io import diag
    from coreenrich.utils import (
        annotation_or_unavailable,
        clean_gene_summaries,
        get_gene_summaries_for_params,
        load_humannet_for_params,
        subcluster_genes,
    )

    gmt_rows = parse_gmt_file(params.zip)
    clusters = {}
    for set_name, description, members in gmt_rows:
        if option_specs.geneinfo_fetches_annotations(params.geneinfo):
            raw = get_gene_summaries_for_params(members, params)
            if (getattr(params, "geneinfo", "full") or "").strip().lower() == "short":
                core = {gene: annotation_or_unavailable(raw, gene) for gene in members}
            else:
                cleaned, *_ = clean_gene_summaries(raw, threshold=0.8)
                core = {gene: annotation_or_unavailable(cleaned, gene) for gene in members}
        else:
            core = {gene: "" for gene in members}
        clusters[set_name] = {
            "gene_sets": [set_name],
            "description": description,
            "gene_count": len(members),
            "core_genes": core,
        }
    diag("Loading HumanNet network for subclustering...")
    humannet_graph = load_humannet_for_params(params)
    stems: dict[str, str] = {}
    owners: dict[str, str] = {}
    for set_name in clusters:
        stem = safe_output_stem(set_name)
        prior = owners.get(stem)
        if prior is not None and prior != set_name:
            raise OutputWriteError(
                "Distinct gene-set names produced the same report filename "
                f"stem: {prior!r} and {set_name!r}."
            )
        owners[stem] = set_name
        stems[set_name] = stem
    subclusters = {}
    for set_name, cluster in clusters.items():
        if cluster["gene_count"] == 0:
            subclusters[set_name] = {}
            continue
        subclusters[set_name] = subcluster_genes(
            cluster_id=set_name,
            core_genes=cluster["core_genes"],
            humannet_graph=humannet_graph,
            max_subclusters=getattr(params, "cluster_max", 3),
            allow_semantic_fallback=(params.geneinfo == "full"),
            seed=getattr(params, "seed", 42),
            subcluster_graph_dir=params.output_dir,
            subcluster_graph_prefix=f"{stems[set_name]}.annotate",
        )
    return clusters, subclusters


def prepare_session(params, *, force: bool = False) -> dict:
    """Cluster an input and open a skill session. Does not call a model."""
    validate_run_inputs(params)
    preflight = preflight_method_inputs(params)
    option_specs.ensure_organism(params, preflight.get("genes") or [])
    _prepare_params(params)
    params.skill_notes = environment_adjustments(
        params,
        have_requests=_module_present("requests"),
        have_igraph=_module_present("igraph"),
    )
    params.external_data_services = list(required_data_transmission_services(params))
    if getattr(params, "output_dir", None):
        output_dir = _directory(params.output_dir)
        if output_dir.exists() and not output_dir.is_dir():
            raise InputValidationError(f"Session path is not a directory: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = create_run_output_dir(params.method, params.zip)
    params.output_dir = str(output_dir)
    ensure_session_available(output_dir, force)
    attach_run_budget(params, cancel_path=output_dir / CANCEL_REQUEST_FILENAME)
    begin_network_session()
    begin_run_log(output_dir)
    try:
        method = params.method
        if method == "lea":
            from coreenrich import lea_lm

            clusters = require_nonempty_mapping(lea_lm.main(params), what="LEA")
            return start_session(output_dir, params, clusters)
        if method == "lera":
            from coreenrich import lera_lm

            positive, negative = lera_lm.main(params)
            positive = _jsonable(positive)
            negative = _jsonable(negative)
            atomic_write_json(output_dir / "Residual_Positive_Cluster_Data.json", positive)
            atomic_write_json(output_dir / "Residual_Negative_Cluster_Data.json", negative)
            merged = {}
            for cluster_id, data in positive.items():
                merged[f"Upregulated_Cluster_{cluster_id}"] = data
            for cluster_id, data in negative.items():
                merged[f"Downregulated_Cluster_{cluster_id}"] = data
            if not merged:
                raise WorkflowError(
                    "LERA produced no residual clusters; refusing empty success."
                )
            return start_session(output_dir, params, merged)
        if method == "annotate":
            clusters, subclusters = _prepare_annotate(params)
            return start_session(
                output_dir,
                params,
                clusters,
                subclusters_by_set=subclusters,
            )
        raise InputValidationError(f"Unsupported method: {method!r}")
    finally:
        clear_run_budget()
        clear_run_log()


def parse_gene_text(text: str) -> list[str]:
    genes: list[str] = []
    seen: set[str] = set()
    for part in re.split(r"[\s,;]+", (text or "").strip()):
        if not part or part in seen:
            continue
        seen.add(part)
        genes.append(part)
    if not genes:
        raise InputValidationError("No gene symbols were found.")
    return genes


def write_gmt_file(path, name: str, genes_text: str, description: str = "") -> Path:
    """Write one GMT gene set and reject it if CoreEnrich cannot parse it."""
    from coreenrich.gsea_parse import GmtParseError, parse_gmt_file

    set_name = (name or "").strip()
    if not set_name:
        raise InputValidationError("Gene set name is required.")
    set_description = (description or "").strip() or set_name
    genes = parse_gene_text(genes_text)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        destination,
        "\t".join([set_name, set_description, *genes]) + "\n",
    )
    try:
        parse_gmt_file(str(destination))
    except (GmtParseError, OSError, UnicodeError, ValueError) as exc:
        destination.unlink(missing_ok=True)
        raise InputValidationError(f"Could not write a valid GMT file: {exc}") from exc
    return destination


def _add_prepare_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--zip", required=True, help="GSEA .zip, results directory, or .gmt file")
    parser.add_argument(
        "--session",
        default="",
        help="Directory for the skill session. Default: a new folder under ~/.coreenrich",
    )
    parser.add_argument("--force", action="store_true", help="Replace an existing skill session")
    parser.add_argument(
        "--method",
        default=option_specs.METHOD_SPEC.parser_default,
        choices=list(option_specs.METHOD_SPEC.choices),
    )
    parser.add_argument("--gct", default="", help="Expression .gct file (required for lera)")
    parser.add_argument(
        "--nes-mode",
        "--nes_mode",
        dest="nes_mode",
        default=option_specs.NES_FILTER_MODE_SPEC.parser_default,
        choices=list(option_specs.NES_FILTER_MODE_SPEC.choices),
    )
    parser.add_argument(
        "--nes-percentile",
        "--nes_percentile",
        dest="nes_percentile",
        type=float,
        default=option_specs.NES_PERCENTILE_SPEC.parser_default,
    )
    parser.add_argument("--nes", type=float, default=option_specs.NES_SPEC.parser_default)
    parser.add_argument("--pval", type=float, default=option_specs.PVAL_SPEC.parser_default)
    parser.add_argument("--fdr", type=float, default=option_specs.FDR_SPEC.parser_default)
    parser.add_argument(
        "--cluster-max",
        "--cluster_max",
        dest="cluster_max",
        type=int,
        default=option_specs.CLUSTER_MAX_SPEC.parser_default,
    )
    parser.add_argument(
        "--cluster-method",
        "--cluster_method",
        dest="cluster_method",
        default=option_specs.CLUSTER_METHOD_SPEC.parser_default,
        choices=list(option_specs.CLUSTER_METHOD_SPEC.choices),
    )
    parser.add_argument(
        "--lea-core",
        "--lea_core",
        dest="lea_core",
        default=option_specs.LEA_CORE_SPEC.parser_default,
        choices=list(option_specs.LEA_CORE_SPEC.choices),
    )
    parser.add_argument(
        "--geneinfo",
        default=option_specs.GENEINFO_SPEC.parser_default,
        choices=list(option_specs.GENEINFO_SPEC.choices),
    )
    parser.add_argument(
        "--organism",
        default=option_specs.ORGANISM_SPEC.parser_default,
        choices=list(option_specs.ORGANISM_SPEC.choices),
    )
    parser.add_argument("--seed", type=int, default=option_specs.SEED_SPEC.parser_default)
    parser.add_argument(
        "--temperature",
        "--temp",
        dest="temp",
        type=float,
        default=option_specs.TEMP_SPEC.parser_default,
        help="Recorded for provenance. The hosting model is not sampled with this value.",
    )
    parser.add_argument("--pos-phen", "--pos_phen", dest="pos_phen", default="")
    parser.add_argument("--neg-phen", "--neg_phen", dest="neg_phen", default="")
    parser.add_argument(
        "--self-assess",
        "--self_assess",
        dest="self_assess",
        type=str_to_bool,
        default=False,
    )


def namespace_from_prepare_args(args) -> SimpleNamespace:
    session = str(Path(args.session).expanduser()) if args.session else ""
    gct = str(Path(args.gct).expanduser()) if args.gct else ""
    return SimpleNamespace(
        method=args.method,
        model="claude",
        model_compute=None,
        n_ctx=None,
        n_gpu_layers=None,
        system_reserve_memory_pct=None,
        geneinfo=args.geneinfo,
        organism=args.organism,
        nes_mode=args.nes_mode,
        nes_percentile=args.nes_percentile,
        nes=args.nes,
        pval=args.pval,
        fdr=args.fdr,
        cluster_max=args.cluster_max,
        seed=args.seed,
        temp=args.temp,
        cluster_method=args.cluster_method,
        lea_core=args.lea_core,
        self_assess=bool(args.self_assess),
        pos_phen=args.pos_phen or "",
        neg_phen=args.neg_phen or "",
        zip=str(Path(args.zip).expanduser()),
        gct=gct,
        output_dir=session,
        save_model_to_cache=False,
        key="",
        hf_token="",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coreenrich-skill",
        description=(
            "Run CoreEnrich clustering and collect Claude interpretations. "
            "Does not load a local GGUF model."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Cluster an input and open a skill session")
    _add_prepare_arguments(prepare)
    submit = sub.add_parser("submit", help="Store response.md and publish the next task")
    submit.add_argument("--session", required=True)
    nxt = sub.add_parser("next", help="Reprint the current task without discarding response.md")
    nxt.add_argument("--session", required=True)
    gmt = sub.add_parser("write-gmt", help="Write a one-set GMT file from a gene list")
    gmt.add_argument("--name", default="input_genes")
    gmt.add_argument("--description", default="")
    gmt.add_argument("--genes-file", required=True)
    gmt.add_argument("--out", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return int(code) if isinstance(code, int) else 1
    try:
        if args.command == "write-gmt":
            gene_text = Path(args.genes_file).expanduser().read_text(encoding="utf-8")
            written = write_gmt_file(args.out, args.name, gene_text, args.description)
            sys.stdout.write(f"gmt: {written}\n")
            return 0
        if args.command == "prepare":
            session = prepare_session(
                namespace_from_prepare_args(args),
                force=bool(args.force),
            )
        elif args.command == "submit":
            session = submit_session(Path(args.session).expanduser())
        elif args.command == "next":
            session = refresh_session(Path(args.session).expanduser())
        else:
            raise InputValidationError(f"Unknown command: {args.command}")
    except WorkflowError as exc:
        sys.stderr.write(f"{exc}\n")
        return int(exc.exit_code)
    except (OSError, UnicodeError) as exc:
        sys.stderr.write(f"{exc}\n")
        return INPUT_ERROR_EXIT_CODE
    status = (Path(session["output_dir"]) / STATUS_FILENAME).read_text(encoding="utf-8")
    sys.stdout.write(status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
