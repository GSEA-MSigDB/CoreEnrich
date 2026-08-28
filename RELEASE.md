# CoreEnrich release runbook

Ship only signed Windows and macOS application archives. Do not distribute
unsigned PyInstaller output.

## 1. Version and pins

1. Set the version in `CoreEnrich/pyproject.toml` and
   `CoreEnrich/src/coreenrich/version.py`.
2. Change runtime dependencies in `pyproject.toml`. The frozen build installs
   from the requirement files under `CoreEnrich/build_scripts/` with pip.
3. If `llama-cpp-python` changes, update the sdist URL, version, and SHA-256
   in `build_scripts/release_pins.json`.
4. If the macOS standalone Python changes, update both architecture assets
   and SHA-256 values in `release_pins.json`.
5. Windows builds use a local Vulkan SDK if present; otherwise they download
   the installer URL/SHA-256 from repository variables or `release_pins.json`.

Use CPython 3.11 for the Windows freeze. macOS downloads the pinned
standalone 3.11 from `release_pins.json`.

## 2. Build

From `CoreEnrich/`:

```powershell
./build_scripts/build_release_windows.ps1
```

```console
bash build_scripts/build_release_macos.sh
```

Each script creates a venv, installs dependencies with pip, builds
`llama-cpp-python` with Vulkan (Windows) or Metal (macOS), and runs
PyInstaller. The macOS app must contain both `arm64` and `x86_64` slices.

## 3. Sign

Required GitHub Actions secrets:

- `WINDOWS_CERTIFICATE_PFX_BASE64`
- `WINDOWS_CERTIFICATE_PASSWORD`
- `APPLE_CERTIFICATE_P12_BASE64`
- `APPLE_CERTIFICATE_PASSWORD`
- `APPLE_CODESIGN_IDENTITY`
- `APPLE_ID`
- `APPLE_TEAM_ID`
- `APPLE_APP_SPECIFIC_PASSWORD`

Missing credentials must fail the publish workflow. Do not publish unsigned
or unnotarized artifacts.

## 4. Publish

1. Push an annotated `v*` tag for the commit you built.
2. The `signed release publish` workflow builds from that tag, signs Windows
   binaries, and signs, notarizes, and staples the macOS app.
3. After both platform jobs succeed, it attaches
   `CoreEnrich-windows-signed.zip` and `CoreEnrich-macos-signed.tar.gz` (and
   their `.sha256` files) to a GitHub release.

## 5. Check the published apps

On clean machines, download the public archives and follow `INSTALL.md`.
Confirm signatures, that the application starts, and that a short local-model
run and a hosted or `geneinfo=full` run both complete.
