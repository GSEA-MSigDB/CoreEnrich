from __future__ import annotations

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
        'Get gene descriptions using mygene.info api. Use "full" '
        "(descriptive gene names and functional summaries), "
        '"short" (descriptive gene names only), or "none" '
        "(just gene symbols)."
    ),
)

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

MODEL_DEFAULT = "phi4"

NES_FILTER_MODE_SPEC = ChoiceOptionSpec(
    label="NES filter",
    choices=("percentile", "value"),
    parser_default="percentile",
    gui_default="percentile",
    help=(
        'How to filter by NES: "percentile" keeps the top percent of sets by '
        "NES within each sign independently (default), or \"value\" keeps sets "
        "with absolute NES at or above a fixed threshold. Only one mode is "
        "active at a time. P-value and FDR thresholds always apply on top."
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
        "strongest 15% of positive-NES sets and the strongest 15% of "
        "negative-NES sets. Used only when NES filter mode is percentile."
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
    maximum=10000,
    help="Maximum number of clusters to consider during clustering.",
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
    help="Temperature for model prompting (0.0–1.0).",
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
    label="Save Model to Cache",
    parser_default=True,
    gui_default=True,
    help=(
        "Keep the used local model in the app model_cache folder after analysis exits."
    ),
)

MODEL_HELP = (
    "Model to use for analysis: phi4 (Phi-4-mini-reasoning via llama.cpp; "
    "default), glm47flash (GLM-4.7-Flash via llama.cpp), qwen36 "
    "(Qwen3.6-27B via llama.cpp), or OpenAI models per API doc "
    "(gpt-5.5, gpt-5.4, gpt-5.4-mini; requires API key)."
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

OPENAI_KEY_HELP = "API key for OpenAI models (required if using OpenAI models)."

HF_TOKEN_HELP = "Hugging Face token (optional)."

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

ANNOTATE_GMT_PLACEHOLDER = "Optional: choose a .gmt file instead of pasting genes."

ANNOTATE_GENES_PLACEHOLDER = (
    "Paste genes separated by commas, spaces, tabs, or new lines."
)

ANNOTATE_SET_NAME_PLACEHOLDER = "Optional output name; defaults to input_genes."