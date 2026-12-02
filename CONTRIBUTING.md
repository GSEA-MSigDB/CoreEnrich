# Contributing to CoreEnrich

Thank you for improving CoreEnrich. This document describes how to set up a
development environment, run the application from source, and send a change.

CoreEnrich 0.1 is the GSEA-MSigDB line (desktop bundle id
`org.gsea-msigdb.coreenrich`). Release publication steps and holds are in
[RELEASE.md](RELEASE.md).

## Development environment

CoreEnrich targets CPython 3.11. `llama-cpp-python` builds from source, so a
C/C++ toolchain is required:

- Windows: Visual Studio Build Tools with the Desktop C++ workload
- macOS: Xcode Command Line Tools
- Linux: GCC or Clang, plus CMake

From a checkout of this repository:

```console
cd CoreEnrich
python -m venv .venv
```

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m coreenrich.lea_gui
```

macOS and Linux:

```console
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m coreenrich.lea_gui
```

The GUI command above runs CoreEnrich from the source tree. Packaged Windows
and macOS builds are documented in [INSTALL.md](INSTALL.md). User data,
including the model cache and run outputs, is stored under `~/.coreenrich`.

## Tests and local verification

Run the suite from the `CoreEnrich` project directory (the directory that
contains `pyproject.toml`):

```console
# Windows PowerShell
$env:OMP_NUM_THREADS = "1"
python -m pytest tests -o addopts= -q

# macOS / Linux
OMP_NUM_THREADS=1 python -m pytest tests -o addopts= -q
```

Lint changed or relevant Python with Ruff:

```console
python -m ruff check src tests build_scripts
```

Packaging and release-integrity checks that do not need signing secrets:

```console
python build_scripts/release_integrity.py verify-versions --repository-root ..
python build_scripts/release_integrity.py verify-lock-metadata \
  --project-root . \
  --metadata build_scripts/release-lock-metadata.json
python -m pytest tests/test_packaging.py tests/test_release_integrity.py -o addopts= -q
```

Signed archive and notarization verification stay release-environment only.
See [RELEASE.md](RELEASE.md) for lock regeneration and draft publication.

## Reporting bugs and requesting features

Open a GitHub issue and include:

- the CoreEnrich version and whether you used a packaged app or a source checkout
- the operating system
- the analysis settings, especially model, NES filter mode, and clustering method
- what you expected and what happened
- the backend log or `run.log` from the run directory, with API keys and tokens removed

Feature requests should describe the scientific workflow the change would
support. Security-sensitive reports follow [SECURITY.md](SECURITY.md).

## Pull requests

- Make one focused change per pull request.
- Keep `readme.md` as the canonical product README text. Before opening a
  pull request, sync `CoreEnrich/README.md` to match so package metadata and
  repository docs stay consistent.
- Keep the public CLI compatible. `--temperature` is the temperature option;
  `--temp` remains a deprecated alias. `--nes-mode` selects `percentile` or
  `value`.
- Local catalog models are pinned to immutable Hugging Face commit SHAs and,
  when available, authoritative file SHA-256 digests in `model_catalog.py`.
  Hub repository ids must be strict `owner/name` forms. To move a model
  forward, replace that SHA only after checking that the GGUF filename still
  exists at the new commit. Do not pin a branch name such as `main`. Ready
  cache state requires finished download plus size/checksum verification.
- Preserve the single-active-run and exclusive run-directory lease. Do not add
  concurrent writers. Stage-aware budget gates reserve capacity only for the
  next materialized stage; do not precompute whole-run call budgets for later
  stages. Resume may accept only verified-complete checkpoint items—never
  truncated responses.
- GSEA input discovery expects a standard results tree or zip with exactly one
  `results.edb` and its sibling `.rnk`. Do not invent extra layout assumptions.
- Add or update tests for behavior changes, including failure paths when the
  change involves downloads, run state, or saved parameters.
- Do not commit API keys, tokens, or local run outputs.
- Run the test suite above before requesting review.

## Analysis progress

A run reports these phases, in order, when that stage actually runs:

1. Initialization
2. Model availability, including download progress when a model is fetched
3. Model initialization
4. GSEA processing
5. Leading-edge extraction, counted by gene set
6. Similarity calculations, for Jaccard clustering
7. Clustering, for k-means, Jaccard selection, and network subclustering
8. Cluster annotation, counted by cluster or gene set. When self-assessment
   is enabled, the operation line switches to that cluster's self-assessment
   while the extra prompt runs
9. LLM summarization, for leading-edge analysis and LERA, counted by cluster
10. High-level summary
11. Output generation

Phases without a known total, including model initialization and a blocked
download read, emit a UTC activity line about every 30 seconds instead of a
percentage. Log timestamps use `YYYY-MM-DDTHH:MM:SSZ`.

## Code quality

Match the surrounding Python style. Keep user-facing errors specific and
actionable, and keep stack traces in the diagnostic log rather than in dialog
text. Do not log secrets. Timestamps in new log messages use UTC in the form
`YYYY-MM-DDTHH:MM:SSZ`.
