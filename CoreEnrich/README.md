# MSigDB CoreEnrich

CoreEnrich leverages the annotation and data summarization capabilities of
Large Language Models (LLMs) to provide a systematic interpretation of the 
leading-edge genes from a GSEA results report.

CoreEnrich reads a GSEA result, extracts the leading-edge genes as selected by
the user-defined statistical parameters, clusters those genes, optionally looks
up detailed functional descriptions, and asks a language model to interpret the
clusters in a multi-step gene extraction, annotation, summarization, and reporting
process. You can provide a GMT file or a pasted gene list to a simplified
"annotation-only" workflow.

Download the signed Windows or macOS archives from a published GitHub Release
(draft staging is not a public install channel). See [INSTALL.md](INSTALL.md)
and [RELEASE.md](RELEASE.md).

## Quick start

### LEA

1. Open the **CoreEnrich** tab.
2. Select a GSEA `.zip` or extracted results folder.
3. Set thresholds (NES mode, p-value, FDR).
4. Choose a model.
5. Click **Run LEA**.

### Annotate

1. Open the **Annotate** tab.
2. Provide a GMT file or paste genes.
3. Choose model/settings.
4. Click **Annotate set**.

## Required inputs

- GSEA runs require exactly one `results.edb` and its sibling `.rnk` file.
- LERA requires a `.gct` file in addition to GSEA input.
- Annotate accepts a GMT file or pasted genes.

## Key settings

- **Gene info**: `full`, `short`, `none`
  - `full`: names + summaries from MyGene.info
  - `short`: names only
  - `none`: symbols only (no MyGene request)
- **Organism**: `auto`, `human`, `mouse`, `rat`, `other`
  - `auto` infers from identifier namespace/case and can fail if ambiguous.
  - HumanNet-based `network` clustering works only for human.
- **NES filter**: `percentile` or `value`
  - p-value and FDR thresholds always apply on top.
- **Clustering method**: `jaccard`, `kmeans`, `network`

## Models and credentials

- Local models run on-device.
- Hosted models (`gpt-*`) require an OpenAI API key.
- Default model is `gemma4-12b`.
- Model cache path: `~/.coreenrich/model_cache`.
- Optional credential storage uses DPAPI on Windows and Keychain on macOS.

## Model Manager

Use **Model Manager -> Manage Cached Models...** to:

- download/resume/retry models,
- cancel/remove incomplete downloads,
- remove ready cached models,
- import/remove custom Hugging Face GGUF entries.

Built-in model entries are pinned to immutable Hugging Face commit SHAs
(and SHA-256 when available).

## Runtime and outputs

- One run per output directory at a time.
- Resume occurs only from verified-complete checkpoints.
- Incomplete model responses are never treated as complete output.
- Reports open in the **Results** tab.
- You can load existing `.json` or `.html` reports via **Results file**.

### Self-assessment

- UI: use **Run self-assessment** in the Results tab.
- Output: new report under `~/.coreenrich/self_assess_results`.
- CLI:

```bash
python -m coreenrich.self_assess --results path/to/LEA_Cluster_Analysis.json --model gemma4-12b
```

## Data handling

- MyGene.info is contacted when Gene info is `full` or `short`.
- OpenAI is contacted only for hosted-model runs.
- Hugging Face is contacted for model downloads.
- HumanNet updates are fetched without sending gene lists.

See [PRIVACY.md](PRIVACY.md).

## CLI entry points

- `coreenrich` / `coreenrich-runtime`
- `coreenrich-gui`
- `coreenrich-self-assess`
- `coreenrich-skill`

## Known limitations

- LERA is experimental.
- Local GGUF models are the primary validated path.
- Partial reports may be written if a provider fails mid-run.

## License and notices

CoreEnrich is distributed under [LICENSE](LICENSE).
Third-party notice inventory is documented in [THIRD-PARTY.md](THIRD-PARTY.md).
