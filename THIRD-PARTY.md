# Third-party notices

CoreEnrich redistributes or depends on third-party software declared in
`CoreEnrich/pyproject.toml` and pinned by `CoreEnrich/uv.lock` plus the
hash-locked files under `CoreEnrich/build_scripts/`.

## Exact inventory bundle

Desktop release archives ship a generated notice/license bundle at
`third_party_notices/`:

| Path | Contents |
|---|---|
| `third_party_notices/inventory.json` | Exact package names, versions, license expressions, recovered texts, and gaps |
| `third_party_notices/licenses/` | License/notice texts recovered from the locked installed packages |
| `third_party_notices/NOTICES.txt` | Human-readable inventory summary |

Generate or refresh the bundle from a freeze/build environment:

```console
python CoreEnrich/build_scripts/release_integrity.py write-notices \
  --out CoreEnrich/third_party_notices \
  --requirements CoreEnrich/build_scripts/requirements-runtime-no-llama.lock
```

The generated bundle covers direct runtime dependencies and locked transitive
dependencies used in the desktop freeze. Missing license texts are reported as gaps.

## External services

When Gene info is `full`/`short` or a hosted model is used, CoreEnrich may send
identifiers/prompts to MyGene.info or OpenAI. See [PRIVACY.md](PRIVACY.md).
