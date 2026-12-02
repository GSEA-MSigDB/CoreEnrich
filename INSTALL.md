# Installing CoreEnrich

See [THIRD-PARTY.md](THIRD-PARTY.md) for bundled dependency notices.

## Application (recommended)

Published GitHub Releases include:

- `CoreEnrich-windows-signed.zip` for Windows x86-64
- `CoreEnrich-macos-signed.tar.gz` for macOS 13+ (Intel and Apple silicon)

Draft releases are staging only. Use published releases.
Download the archive, verify its `.sha256`, extract, and run:

- Windows: `CoreEnrich\CoreEnrich.exe`
- macOS: `CoreEnrich.app`

## Source checkout

Use this only for development from source. CPython 3.11 is required.

`llama-cpp-python` builds from source, so a C/C++ toolchain is required:
Visual Studio 2026 Build Tools with the Desktop C++ workload on Windows,
Xcode Command Line Tools on macOS, or GCC/Clang plus CMake on Linux.

On Windows, install the toolchain first:

```powershell
winget install --id Microsoft.VisualStudio.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

Create a venv:

```console
cd CoreEnrich
python -m venv .venv
```

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install .
python -m coreenrich.lea_gui
```

macOS and Linux:

```console
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
python -m coreenrich.lea_gui
```

Dependencies are in `pyproject.toml`.
Installed entry points: `coreenrich`, `coreenrich-runtime`, `coreenrich-self-assess`,
`coreenrich-skill`, `coreenrich-gui`.

## Runtime storage

User data lives under `~/.coreenrich` (model cache, network cache, run outputs, settings).
Local models can take several gigabytes.

If credential remembrance is enabled: Windows uses DPAPI, macOS uses Keychain.
Other platforms do not store credentials on disk.
