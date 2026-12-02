# CoreEnrich skill methods

## Contents

- Commands
- Defaults
- Methods
- What leaves the computer
- Where this skill runs

## Commands

Run `${CLAUDE_SKILL_DIR}/scripts/coreenrich_skill.py`. Claude Code sets `CLAUDE_SKILL_DIR` to this skill's directory, whether the skill is project, personal, or plugin-installed. `python -m coreenrich.claude_skill` is the same CLI when the package is already on `PYTHONPATH`.

| Command | Role |
|---|---|
| `prepare` | Parse, filter, cluster, and write the first task |
| `submit` | Store `response.md` and publish the next task or the report |
| `next` | Reprint the current task without clearing an in-progress `response.md` |
| `write-gmt` | Turn a symbol list into a one-set GMT file |

`prepare` accepts the same scientific flags as the CoreEnrich CLI: `--method`, `--zip`, `--gct`, `--nes-mode`, `--nes-percentile`, `--nes`, `--pval`, `--fdr`, `--cluster-max`, `--cluster-method`, `--lea-core`, `--geneinfo`, `--organism`, `--seed`, `--pos-phen`, `--neg-phen`, and `--self-assess`.

`--temperature` is stored in the report provenance. This skill records it and does not send it to a sampling API. Write the most specific reading the supplied descriptions support.

`--force` replaces the interpretation state in an existing `--session` directory.

## Defaults

| Setting | Default |
|---|---|
| Method | `lea` |
| Gene info | `full` (names and summaries) |
| Organism | `auto` (human, mouse, or rat from the identifiers) |
| NES filter | `percentile`, top 15% of positive sets and top 15% of negative sets |
| P-value | 0.05 |
| FDR | 0.25 |
| Clustering | `jaccard`, core `intersection`, max 100 clusters |
| Seed | 42 |
| Self-assessment | off |

These match the CoreEnrich application and CLI defaults. `geneinfo` `short` keeps names only. `none` keeps symbols only and does not call MyGene.info. Set `--organism` to the MSigDB species used for the GSEA collections when that differs from the expression sample's species.

## Methods

**lea.** A standard GSEA output `.zip` or extracted results folder that contains exactly one `results.edb` and its sibling `.rnk` ranked list in the same directory. Ambiguous multi-EDB or multi-RNK trees are rejected. Leading-edge genes are filtered, clustered, and interpreted. Direction comes from the majority sign of the ranks. The report is `LEA_Cluster_Analysis.html`.

**lera.** The same GSEA input plus a `.gct` expression table. Residual genes that are strongly differential and not explained by the leading edge are clustered. The report is `LERA_Analysis.html`.

**annotate.** A GMT file, or a pasted list converted with `write-gmt`. Each set is subclustered, interpreted, and written to its own `.annotate.html` report. The integration answer must include `Proposed Name:` when `system.md` requires it.

Task order is fixed: cluster or subcluster analyses, optional self-assessment, per-cluster summaries or set integration, then themes for LEA and LERA. Later prompts are built from the submitted answers.

## What leaves the computer

Gene symbols go to MyGene.info when gene info is `full` or `short`. HumanNet is downloaded for annotate runs and for `--cluster-method network`. Those requests are the same ones the CoreEnrich app makes. Interpretation stays in this Claude session. Prepare does not download a GGUF model and does not call the OpenAI API.

Both lookups are ordinary HTTPS calls, and they run whenever this environment can open them:

- MyGene.info: `https://mygene.info/v3/query`
- HumanNet: `https://www.inetbio.org/humannet/networks/HumanNet-FN.symbol.tsv.gz`

On Claude Code with the sandbox enabled, add `mygene.info` and `www.inetbio.org` to `sandbox.network.allowedDomains`. On claude.ai, turn on network egress and allow those two hosts. Package-manager-only egress is not enough. The skill installs `requests` and `python-igraph` into `~/.coreenrich/skill-venv` when PyPI is reachable; those libraries are what perform the lookups. The Claude API code-execution container has no outbound network, and that cannot be turned on.

Reports, `skill_session.json`, and `skill_task/` stay in the `--session` directory. If `--session` is omitted, prepare creates a run folder under `~/.coreenrich`.

## Where this skill runs

Claude Code loads this folder from `.claude/skills/` in the project or from `~/.claude/skills/` for the current user. From a checkout, the script adds `CoreEnrich/src` to the import path. The first command creates `~/.coreenrich/skill-venv` and installs the hash-locked scientific packages when they are not already importable. That install needs Python 3.11 or 3.12 and a network path to PyPI. The full CoreEnrich package remains CPython 3.11-only. The skill bootstrap does not install the local GGUF stack or the desktop UI.

claude.ai can run the same install when its network access is enabled. When `python-igraph` cannot be installed, annotation continues without HumanNet communities.

The Claude API code-execution container cannot install packages and has no network. Prepare still runs there on the preinstalled pandas, numpy, matplotlib, and scikit-learn libraries. Gene info falls back to symbols only, and HumanNet is skipped. MyGene.info and HumanNet downloads are impossible in that container.
