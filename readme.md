# MSigDB CoreEnrich

CoreEnrich leverages the annotation and data summarization capabilities of
Large Language Models (LLMs) to provide a systematic interpretation of the 
leading-edge genes from a GSEA results report.

CoreEnrich reads a GSEA result, extracts the leading-edge genes as selected by
the user-defined statistical parameters, clusters those genes, optionally looks 
up detailed functional descriptions, and asks a language model to interpret the
clusters in a multi-step gene extraction, annotation, summarization, and reporting 
process. You can provide GMT file or a pasted gene list to a simplified 
"annotation-only" workflow.

Download the app for Windows or macOS from the GitHub releases page.
See [INSTALL.md](INSTALL.md).

## Quick start

1. Open the **CoreEnrich** tab.
2. **Browse…** for your GSEA `.zip` or results folder.
3. Check the filter preview line for the number of sets that pass thresholds for inclusion
  and tune the NES, p-value, or FDR parameters as needed.
4. Pick a **Model** from the available options that will be used to perform model inference.
  Enter an **OpenAI API key** only if you chose a `gpt-…` model. CoreEnrich is designed
  primarily to function with local models and OpenAI api queries are not fully validated.
5. Click **Run LEA**. The report opens in the **Results** viewer when the run finishes.


## Menus and panels

| Item | What it does |
|---|---|
| **Live run output** | Show or hide the panel where model text streams during a run |
| **Backend log** | Show or hide diagnostics, downloads, and errors. The footer **Log** button does the same thing |
| **Model Manager** | Download, remove, or import local GGUF models |
| **Help** | CoreEnrich Version and contact link |
| **Live run output** | The model’s analysis narrative as it is generated. |
| **Backend log** | Diagnostic messages for debugging. It stays collapsed until opened from the footer or the View menu |

Only one analysis can be run at a time.

Run outputs, reports, and settings are stored under `~/.coreenrich` under your system user profile.

### Input files

**GSEA results** — a GSEA output `.zip` or an extracted folder containing
`results.edb` and its paired gene `.rnk` file. After you pick a valid GSEA 
result, the preview line below the filters shows how many gene sets pass for
positive NES (+) and negative NES (−) separately.

### Analysis settings

| Option | Default | What it does |
|---|---|---|
| **Gene info** | `full` | `full` — gene names and summaries from MyGene.info. `short` — names only. `none` — symbols only; nothing sent to MyGene.info. |
| **Organism** | `auto` | Species for annotation. `auto` infers human or mouse from ID namespaces or symbol case; It is recommended to set this to the species version of the MSigDB files used in the GSEA run rather than the species of the input dataset. HumanNet clustering applies only to human-namespace results. |
| **NES filter** | `percentile` | `percentile` — keep the strongest sets by rank within each sign. `value` — keep sets whose \|NES\| meets a fixed cutoff. |
| **NES top percent** | 15 | Used when NES filter is `percentile`. Top 15% of positive sets and top 15% of negative sets, independently. |
| **NES threshold** | 0.5 | Used when NES filter is `value`. Absolute NES cutoff for both signs. |
| **P-value threshold** | 0.05 | Nominal p-value; always applied on top of the NES filter. |
| **FDR threshold** | 0.25 | FDR cutoff; always applied on top of the NES filter. |
| **Max clusters** | 100 | Upper limit on clusters to build (hard maximum 200). Lower this if runs are slow or noisy. |
| **Clustering method** | `jaccard` | `jaccard` — overlap of leading-edge genes. `kmeans` — text features from gene descriptions. `network` — HumanNet communities (human only). |
| **LEA core** | `intersection` | For Jaccard clustering only: define cluster cores as the `intersection` or `union` of leading-edge genes in a set. |

Hover any control for the same text in a tooltip.

### Model and runtime

| Option | What it does |
|---|---|
| **Model** | Default: `gemma4-12b`. Local GGUF models (`gemma4-e2b`, `gemma4-e4b`, `gemma4-12b`, `gemma4-26b-a4b`, `gemma4-31b`, `phi4-mini`, `glm-4.7-flash`, `qwen3.6-27b`, plus any you import) run on this computer. OpenAI chat models need an API key: enter it and click **Get Models** to add that account's current chat models. Prompts for those models are sent to OpenAI. |
| **Hugging Face token** | Optional; helps with gated or rate-limited model downloads. |
| **OpenAI API key** | Required for hosted models. Optional otherwise. |
| **Remember API keys/tokens** | Off by default. When on, Windows stores credentials with DPAPI; macOS uses Keychain. |
| **Clear saved keys/tokens** | Asks first, then removes stored credentials and the “remember” preference. |

The first use of a local model downloads its GGUF from Hugging Face (often
several gigabytes). The **Model Manager** can be used to download and save models prior to analysis runtime.

### Advanced (CoreEnrich)

| Option | Default | What it does |
|---|---|---|
| **Run self-assessment** | off | After the main analysis, ask the model to critique its own answer. |
| **Save model to cache** | on | Keep a model file after a run that had to download it. |
| **Random seed** | 42 | Fixes clustering and sampling for repeatability. |
| **Temperature** | 0.01 | Model randomness (0 = most deterministic). |
| **Positive phenotype** | empty | Optional label for the positive phenotype that will be used to provide additional context to the model during the summary construction (e.g. your treatment name). |
| **Negative phenotype** | empty | Optional contrast label for the negative phenotype, used the same as the positive phenotype label. |

## Annotate tab

Interpret a GMT file or a pasted gene list — not a full GSEA leading-edge run.

### Input set

| Option | What it does |
|---|---|
| **GMT file** | One or more gene sets in standard GMT format. If set, pasted genes are ignored. |
| **Genes** | Paste symbols separated by commas, spaces, tabs, or new lines. |
| **Gene set name** | Output name for pasted genes; default `input_genes`. |

### Model and runtime

Same **Model**, credentials, **Gene info**, and **Organism** fields as on the
CoreEnrich tab.

### Advanced (Annotate)

Same as CoreEnrich **Advanced**, except there are no phenotype fields.

Click **Annotate set**. Each gene set in a GMT produces its own report tab.

## Results tab

Completed runs open here automatically. To load an older report:

1. Set **Results file** to a `.html` or `.json` under `~/.coreenrich`.
2. Click **Load results**.

Each report opens in its own closable tab. **Font size** − / + adjusts zoom
(50–200%).

### Post-run self-assessment

To critique a finished LEA, LERA, or Annotate report without re-running the full analysis:

1. Load or select the report on the **Results** tab.
2. Expand **Self-assessment** and set **Model**, credentials, seed,
   temperature, and cache options (model choice is independent of CoreEnrich /
   Annotate; credentials stay shared across tabs).
3. Click **Run self-assessment**.
4. A **new** report is written under `~/.coreenrich/self_assess_results/…`;
   the original report is left unchanged and the assessed report opens in Results.

From the CLI (dev install):

```bash
python -m coreenrich.self_assess --results path/to/LEA_Cluster_Analysis.json --model gemma4-12b
```

Use `--force` to redo clusters that already have a self-assessment. The source
run folder must still contain gene context (`Cluster_Data.json` for LEA/Annotate,
or the LERA residual cluster JSON files).

## Claude skill

This repository includes a Claude Agent Skill at `.claude/skills/coreenrich/`.
Claude Code loads that skill from the checkout. CoreEnrich parses, filters,
clusters, and renders the HTML report. Claude writes each cluster interpretation.
The prepare, answer, and submit loop is in `.claude/skills/coreenrich/SKILL.md`.
The first run installs the scientific packages into `~/.coreenrich/skill-venv`
when they are missing and PyPI is reachable.

## Model Manager

**Model Manager → Manage Cached Models…** opens a dialog where you can:

- **Download Model**, **Resume Download**, or **Retry Download** — fetch the
  selected catalog model into `~/.coreenrich/model_cache`. A model is **Ready**
  only after the download finishes and its size and checksum checks pass.
  Interrupted downloads stay in the cache and can be resumed.
- **Cancel Download** — stop an active transfer and keep the partial file
- **Remove Download** — delete an interrupted, failed, or invalid download
- **Delete Cached Model** — remove a ready model that is not in use by a run
- **Import Hugging Face Model…** — add a custom GGUF by repo id and filename
- **Remove Custom** — delete an imported catalog entry
- **Refresh** — reload model status from the cache

Catalog models are downloaded at a fixed Hugging Face commit. A slim footer
shows the current analysis phase without blocking the rest of the window.
While a run is active, that run's settings cannot be edited and Stop stays available.

From the CLI, `--nes-mode percentile` (the default) reproduces the publication
setting, and `--temperature` sets the sampling temperature. `--temp` is a
deprecated alias for `--temperature`.

API fields in this dialog are the same ones on the analysis tabs.

## What leaves the computer

Gene identifiers go to MyGene.info when Gene info is `full` or `short`.
Analysis prompts go to OpenAI only with a hosted model. Hugging Face may be
contacted for model files. Each launch tries to download a current HumanNet
file. That download replaces the saved copy only after it finishes. If the
HumanNet server cannot be reached, CoreEnrich keeps using the last saved copy.
Those requests do not include your gene lists. See [PRIVACY.md](PRIVACY.md).

CoreEnrich is distributed under the BSD-style terms in [LICENSE](LICENSE).
Third-party licenses for bundled libraries are in [THIRD-PARTY.md](THIRD-PARTY.md).
