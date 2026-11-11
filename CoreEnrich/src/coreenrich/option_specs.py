from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ChoiceOptionSpec:
    label: str
    choices: tuple[str, ...]
    parser_default: str
    gui_default: str
    help: str


@dataclass(frozen=True)
class NumericOptionSpec:
    label: str
    parser_default: int | float | None
    gui_default: int | float
    minimum: int | float
    maximum: int | float
    help: str
    step: int | float | None = None
    decimals: int | None = None


@dataclass(frozen=True)
class ToggleOptionSpec:
    label: str
    parser_default: bool
    gui_default: bool
    help: str


METHOD_SPEC = ChoiceOptionSpec(
    label="Method",
    choices=("lea", "lera", "annotate"),
    parser_default="lea",
    gui_default="lea",
    help=(
        "Method to use for analysis: lea (explain leading edge), lera "
        "(explain unexplained genes), or annotate (annotate GMT gene sets)."
    ),
)

CORE_METHOD_SPEC = ChoiceOptionSpec(
    label=METHOD_SPEC.label,
    choices=tuple(c for c in METHOD_SPEC.choices if c != "annotate"),
    parser_default=METHOD_SPEC.parser_default,
    gui_default=METHOD_SPEC.gui_default,
    help=(
        "Method to use for analysis: lea (explain leading edge) or lera "
        "(explain unexplained genes)."
    ),
)

GENEINFO_SPEC = ChoiceOptionSpec(
    label="Gene info",
    choices=("full", "short", "none"),
    parser_default="full",
    gui_default="full",
    help=(
        'Get gene descriptions from MyGene.info. Use "full" '
        "(descriptive gene names and functional summaries), "
        '"short" (descriptive gene names only), or "none" '
        "(gene symbols only; identifiers are not sent to MyGene.info)."
    ),
)

ORGANISM_SPEC = ChoiceOptionSpec(
    label="Organism",
    choices=("auto", "human", "mouse", "rat", "other"),
    parser_default="auto",
    gui_default="auto",
    help=(
        "Organism for gene annotation. auto infers human/mouse/rat from "
        "identifier namespaces (ENSG/ENSMUSG/ENSRNOG, HGNC/MGI/RGD) and "
        "otherwise from gene-symbol case (TP53 vs Tp53). Rat cannot be "
        "separated from mouse by case alone; set rat explicitly. HumanNet "
        "is used only for human."
    ),
)

ORGANISM_TAXID = {
    "human": 9606,
    "mouse": 10090,
    "rat": 10116,
}

OPENAI_KEY_ENV = "COREENRICH_OPENAI_KEY"
HF_TOKEN_ENV = "COREENRICH_HF_TOKEN"


def taxid_for_organism(organism: str | None) -> int | None:
    """Return NCBI taxid for a known organism, or None to skip species filter."""
    key = (organism or "human").strip().lower()
    if key in ("auto", ""):
        return 9606
    if key == "other":
        return None
    return ORGANISM_TAXID.get(key, 9606)


def organism_uses_humannet(organism: str | None) -> bool:
    return (organism or "human").strip().lower() == "human"


def geneinfo_fetches_annotations(geneinfo: str | None) -> bool:
    """True when MyGene names (short) or names+summaries (full) are requested."""
    return (geneinfo or "full").strip().lower() in ("full", "short")


@dataclass(frozen=True)
class OrganismInference:
    organism: str
    confidence: str
    reason: str
    ambiguous: bool = False


# HGNC human open-reading-frame symbols look title-case (C9orf72) and would
# otherwise be counted as rodent by the symbol-case heuristic.
_ORF_SYMBOL = re.compile(r"^C(?:\d+|X|Y)ORF\d+$", re.IGNORECASE)


def classify_gene_identifier(symbol: str) -> str | None:
    """Return organism for a known identifier namespace, else None."""
    text = str(symbol or "").strip()
    if not text:
        return None
    upper = text.upper()
    if upper.startswith("ENSMUSG"):
        return "mouse"
    if upper.startswith("ENSRNOG"):
        return "rat"
    # Require a digit so chicken ENSGALG… is not treated as human ENSG….
    if re.match(r"^ENSG\d", upper):
        return "human"
    if upper.startswith("HGNC:"):
        return "human"
    if upper.startswith("MGI:"):
        return "mouse"
    if upper.startswith("RGD:"):
        return "rat"
    return None


def infer_organism_details(genes) -> OrganismInference:
    """Infer organism with confidence from namespaces, then symbol case."""
    namespace_votes: dict[str, int] = {}
    human_case = 0
    rodent_case = 0
    unknown_ensembl = 0
    for raw in genes or []:
        symbol = str(raw).strip()
        namespaced = classify_gene_identifier(symbol)
        if namespaced:
            namespace_votes[namespaced] = namespace_votes.get(namespaced, 0) + 1
            continue
        # Ensembl ids we do not recognize (chicken, transcript, protein)
        # are all capitals and must not be counted as human by symbol case.
        if symbol.upper().startswith("ENS") and len(symbol) > 4:
            unknown_ensembl += 1
            continue
        if _ORF_SYMBOL.fullmatch(symbol):
            human_case += 1
            continue
        letters = [ch for ch in symbol if ch.isalpha()]
        if not letters:
            continue
        if all(ch.isupper() for ch in letters):
            human_case += 1
        elif letters[0].isupper() and any(ch.islower() for ch in letters):
            rodent_case += 1

    if namespace_votes:
        ranked = sorted(namespace_votes.items(), key=lambda item: item[1], reverse=True)
        top_organism, top_count = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0
        if second > 0 and second >= top_count:
            return OrganismInference(
                organism="human",
                confidence="low",
                reason="conflicting identifier namespaces",
                ambiguous=True,
            )
        return OrganismInference(
            organism=top_organism,
            confidence="high",
            reason=f"identifier namespace votes {dict(namespace_votes)}",
            ambiguous=False,
        )

    if human_case == 0 and rodent_case == 0:
        if unknown_ensembl:
            return OrganismInference(
                organism="human",
                confidence="low",
                reason="unrecognized Ensembl identifiers",
                ambiguous=True,
            )
        return OrganismInference(
            organism="human",
            confidence="low",
            reason="no classifiable identifiers; defaulting to human",
            ambiguous=True,
        )
    if rodent_case > human_case:
        ambiguous = human_case > 0 and rodent_case < (human_case * 2)
        return OrganismInference(
            organism="mouse",
            confidence="low" if ambiguous else "medium",
            reason=(
                "title-case majority treated as mouse; set --organism rat if needed"
            ),
            ambiguous=ambiguous,
        )
    ambiguous = rodent_case > 0 and human_case < (rodent_case * 2)
    return OrganismInference(
        organism="human",
        confidence="low" if ambiguous else "medium",
        reason="uppercase-majority gene symbols",
        ambiguous=ambiguous,
    )


def infer_organism_from_symbols(genes) -> str:
    """Infer human vs mouse/rat from identifier namespaces or symbol case."""
    return infer_organism_details(genes).organism


def ensure_organism(params, genes) -> str:
    """Resolve ``params.organism``, inferring from ``genes`` when set to auto."""
    current = (getattr(params, "organism", None) or "auto").strip().lower()
    if current not in ("", "auto"):
        return current
    details = infer_organism_details(genes)
    if details.ambiguous:
        from coreenrich.workflow import InputValidationError

        raise InputValidationError(
            "Organism auto-detection is ambiguous "
            f"({details.reason}). Pass --organism human, mouse, or rat."
        )
    params.organism = details.organism
    try:
        from coreenrich.lea_io import diag

        diag(
            f"Detected organism={details.organism} "
            f"(confidence={details.confidence}; {details.reason})."
        )
    except Exception:
        pass
    return details.organism


CLUSTER_METHOD_SPEC = ChoiceOptionSpec(
    label="Clustering method",
    choices=("jaccard", "kmeans", "network"),
    parser_default="jaccard",
    gui_default="jaccard",
    help=(
        'Clustering method to use for analysis: "jaccard", "kmeans", '
        'or "network" (HumanNet-based).'
    ),
)

LEA_CORE_SPEC = ChoiceOptionSpec(
    label="LEA core",
    choices=("intersection", "union"),
    parser_default="intersection",
    gui_default="intersection",
    help=(
        'When using Jaccard clustering for LEA, determine cluster core genes '
        'by the "intersection" (default) or the "union" of leading edge genes.'
    ),
)

MODEL_COMPUTE_SPEC = ChoiceOptionSpec(
    label="Model compute mode",
    choices=("automatic", "gpu_only", "cpu_only"),
    parser_default="automatic",
    gui_default="automatic",
    help="Model compute mode: automatic (llama-native), gpu_only, or cpu_only.",
)

MODEL_DEFAULT = "gemma4-12b"

NES_FILTER_MODE_SPEC = ChoiceOptionSpec(
    label="NES filter",
    choices=("percentile", "value"),
    parser_default="percentile",
    gui_default="percentile",
    help=(
        'How to filter by NES: "percentile" keeps the top percent of sets by '
        "NES within each sign independently (default), or \"value\" keeps sets "
        "with absolute NES at or above a fixed threshold. Only one mode is "
        "active at a time. P-value and FDR thresholds always apply on top. "
        "CLI: --nes-mode. --nes_mode is an accepted alias."
    ),
)

NES_PERCENTILE_SPEC = NumericOptionSpec(
    label="NES top percent",
    parser_default=15,
    gui_default=15,
    minimum=0,
    maximum=100,
    step=1,
    decimals=0,
    help=(
        "Keep the top percent of gene sets by NES within each enrichment sign "
        "independently (positive and negative). For example, 15 keeps the "
        "strongest 15 percent of positive-NES sets and the strongest 15 "
        "percent of negative-NES sets. Used only when NES filter mode is percentile."
    ),
)

NES_SPEC = NumericOptionSpec(
    label="NES threshold",
    parser_default=0.5,
    gui_default=0.5,
    minimum=0,
    maximum=100,
    help=(
        "Absolute NES threshold applied equally to positive and negative NES "
        "gene sets. Used only when NES filter mode is value."
    ),
)

PVAL_SPEC = NumericOptionSpec(
    label="P-value threshold",
    parser_default=0.05,
    gui_default=0.05,
    minimum=0,
    maximum=1,
    step=0.01,
    decimals=2,
    help=(
        "Nominal p-value threshold applied equally to positive and negative "
        "NES gene sets (always applied, on top of the NES filter)."
    ),
)

FDR_SPEC = NumericOptionSpec(
    label="FDR threshold",
    parser_default=0.25,
    gui_default=0.25,
    minimum=0,
    maximum=1,
    step=0.01,
    decimals=2,
    help=(
        "FDR threshold applied equally to positive and negative NES gene sets "
        "(always applied, on top of the NES filter)."
    ),
)

FILTER_PREVIEW_HELP = (
    "After a GSEA results ZIP or folder is selected, shows how many gene sets "
    "pass the current NES filter (top percent or absolute value) plus p-value "
    "and FDR thresholds for positive NES (+) and negative NES (-). NES "
    "percentile is computed independently per sign."
)

CLUSTER_MAX_SPEC = NumericOptionSpec(
    label="Max clusters",
    parser_default=100,
    gui_default=100,
    minimum=1,
    maximum=200,
    help="Maximum number of clusters to consider during clustering (hard cap 200).",
)

SEED_SPEC = NumericOptionSpec(
    label="Random seed",
    parser_default=42,
    gui_default=42,
    minimum=0,
    maximum=1000000,
    help="Random seed used for clustering and prompting.",
)

TEMP_SPEC = NumericOptionSpec(
    label="Temperature",
    parser_default=0.01,
    gui_default=0.01,
    minimum=0.0,
    maximum=1.0,
    step=0.01,
    decimals=2,
    help=(
        "Sampling temperature for model prompting (0.0–1.0). "
        "The CLI option is --temperature. --temp is a deprecated alias."
    ),
)

SELF_ASSESS_SPEC = ToggleOptionSpec(
    label="Run self-assessment",
    parser_default=False,
    gui_default=False,
    help=(
        "Run an additional self-assessment prompt after the analysis is complete "
        "to evaluate the quality of the response."
    ),
)

SAVE_MODEL_TO_CACHE_SPEC = ToggleOptionSpec(
    label="Save model to cache",
    parser_default=True,
    gui_default=True,
    help=(
        "If this run has to download a local model, keep it after the run. "
        "Models already in the Model Manager are left alone."
    ),
)

MODEL_HELP = (
    "Model to use for analysis: gemma4-12b (Gemma 4 12B via llama.cpp; "
    "default), glm47flash (GLM-4.7-Flash via llama.cpp), qwen36 "
    "(Qwen3.6-27B via llama.cpp), or an OpenAI chat model id "
    "(requires an API key)."
)
MODEL_GUI_HELP = (
    MODEL_HELP
    + " Enter an API key and click Get Models to add that account's "
    "current chat models."
)

ZIP_INPUT_LABEL = "GSEA results"

GCT_INPUT_LABEL = "GCT file"

RESULTS_FILE_LABEL = "Results file"

ANNOTATE_GMT_LABEL = "GMT file"

ANNOTATE_GENES_LABEL = "Genes"

ANNOTATE_SET_NAME_LABEL = "Gene set name"

MODEL_LABEL = "Model"

OPENAI_KEY_LABEL = "OpenAI API key"

HF_TOKEN_LABEL = "Hugging Face token"

POS_PHEN_LABEL = "Positive phenotype"

NEG_PHEN_LABEL = "Negative phenotype"

OPENAI_KEY_HELP = (
    "API key for OpenAI models (required if using OpenAI models). "
    "Prefer the COREENRICH_OPENAI_KEY or OPENAI_API_KEY environment variable "
    "instead of passing --key on the command line."
)

HF_TOKEN_HELP = (
    "Hugging Face token (optional). Prefer COREENRICH_HF_TOKEN or HF_TOKEN "
    "instead of passing --hf_token on the command line."
)

ZIP_INPUT_HELP = (
    "ZIP archive of GSEA output, or path to an extracted GSEA output directory "
    "(results.edb tree)."
)

GCT_INPUT_HELP = (
    "Output GCT file from the Collapse Dataset tool run with the same chip file "
    "as the GSEA analysis, or the original GCT file if the GSEA Collapse Dataset "
    "parameter was not used. Required for LERA."
)

RESULTS_FILE_HELP = "Saved CoreEnrich results report to load into the Results Viewer."

ANNOTATE_GMT_HELP = (
    "Optional GMT file for annotate. When present, pasted genes are ignored."
)

ANNOTATE_GENES_HELP = "Paste genes separated by commas, spaces, tabs, or new lines."

ANNOTATE_SET_NAME_HELP = (
    "Optional output name for pasted genes. If blank, input_genes is used."
)

POS_PHEN_HELP = (
    "Optional description or name of the positive phenotype for the final summary report."
)

NEG_PHEN_HELP = (
    "Optional description or name of the negative phenotype for the final summary report."
)

CORE_ZIP_PICKER_PLACEHOLDER = (
    "Select GSEA results (.zip or extracted folder)."
)

CORE_GCT_PICKER_PLACEHOLDER = "Required only when Method is lera."

RESULTS_FILE_PLACEHOLDER = "Select a CoreEnrich .json or .html report."

SELF_ASSESS_RESULTS_BUTTON_LABEL = "Run self-assessment"
SELF_ASSESS_RESULTS_BUTTON_HELP = (
    "Run self-assessment on the selected finished report and write a new "
    "report under ~/.coreenrich/self_assess_results. Uses the model and "
    "runtime settings in this Self-assessment section. Does not modify the "
    "original report."
)
SELF_ASSESS_MODEL_HELP = (
    "Model used only for post-run self-assessment of the selected report. "
    "Independent of the CoreEnrich and Annotate analysis model settings. "
    "Enter an API key and click Get Models to add that account's current "
    "chat models."
)

ANNOTATE_GMT_PLACEHOLDER = "Optional: choose a .gmt file instead of pasting genes."

ANNOTATE_GENES_PLACEHOLDER = (
    "Paste genes separated by commas, spaces, tabs, or new lines."
)

ANNOTATE_SET_NAME_PLACEHOLDER = "Optional output name; defaults to input_genes."