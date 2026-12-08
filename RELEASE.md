# CoreEnrich release runbook

Publish only the signed Windows/macOS archives. Do not distribute raw PyInstaller output.

## 1. Version and pins

1. Set version in `CoreEnrich/pyproject.toml` and `CoreEnrich/src/coreenrich/version.py`.
2. Keep version fields aligned in:
   `CoreEnrich/build_scripts/CoreEnrich.spec`,
   `CoreEnrich/build_scripts/file_version_info.txt`,
   `.claude/skills/coreenrich/SKILL.md`.
3. If `llama-cpp-python` changes, update URL/version/SHA-256 in `build_scripts/release_pins.json`.
4. If macOS standalone Python changes, update assets and SHA-256 values in `build_scripts/release_pins.json`.
5. Signed Windows builds use the committed Vulkan installer pin in `build_scripts/release_pins.json`.
Use CPython 3.11 for Windows freeze. macOS uses the pinned standalone Python from `build_scripts/release_pins.json`.

### Lock regeneration

After changing `CoreEnrich/pyproject.toml`, `CoreEnrich/uv.lock`, `build_scripts/release_pins.json`,
or exported requirement lock files, refresh lock metadata:

```console
python CoreEnrich/build_scripts/release_integrity.py write-lock-metadata \
  --project-root CoreEnrich \
  --out CoreEnrich/build_scripts/release-lock-metadata.json
```

CI runs `verify-lock-metadata`. Skill packages are hash-locked separately in
`.claude/skills/coreenrich/scripts/requirements.txt`.

## 2. Build

From `CoreEnrich/`:

```powershell
./build_scripts/build_release_windows.ps1
```

```console
bash build_scripts/build_release_macos.sh
```

Each script creates a venv, installs dependencies, builds `llama-cpp-python`
with Vulkan (Windows) or Metal (macOS), and runs PyInstaller.

Release provenance files are written under `dist/release_meta/` (SBOM,
manifest, notices, pins, lockfiles, freeze, optional source metadata).

Optional packaging + prune workflow:

```console
COREENRICH_PACKAGE_DIST=1 COREENRICH_PRUNE_DIST_AFTER_PACKAGING=1 \
bash build_scripts/build_release_macos.sh
```

```powershell
$env:COREENRICH_PACKAGE_DIST = "1"
$env:COREENRICH_PRUNE_DIST_AFTER_PACKAGING = "1"
./build_scripts/build_release_windows.ps1
```

This writes unsigned archives under `CoreEnrich/artifacts/` and removes
`CoreEnrich/dist/` afterward.

Local checks without signing secrets:
`verify-versions`, `verify-lock-metadata`, `write-notices`, and packaging tests in `CoreEnrich/tests/`.

## 3. Stage a draft release (manual publish)

1. Create an **annotated** tag that matches the version (for example `v0.1` for `0.1`).
2. Push the tag. The release workflow tests that commit SHA, builds/signs both platforms,
   verifies archives and `.sha256`, and stages desktop archives, wheel/sdist, and the skill archive on a **draft** release.
3. Publish the draft manually after QA.

## 4. Check the published apps

On clean machines, download the public archives and follow `INSTALL.md`.
Confirm `.sha256`, app startup, one short local-model run, and one hosted or `geneinfo=full` run.
