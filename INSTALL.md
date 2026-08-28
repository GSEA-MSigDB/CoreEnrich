# Installing CoreEnrich

See [THIRD-PARTY.md](THIRD-PARTY.md) for notices covering bundled
dependencies.

## Application (recommended)

GitHub releases provide:

- `CoreEnrich-windows-signed.zip` for Windows x86-64
- `CoreEnrich-macos-signed.tar.gz` for macOS 13+ (Intel and Apple silicon)

Download the archive for your platform, extract it, and run:

- Windows: `CoreEnrich\CoreEnrich.exe`
- macOS: `CoreEnrich.app`

On Windows, Authenticode should report `Valid`:

```powershell
Get-AuthenticodeSignature .\CoreEnrich\CoreEnrich.exe
```

On macOS the app should be signed, notarized, and stapled:

```console
codesign --verify --deep --strict --verbose=2 CoreEnrich.app
spctl --assess --type execute --verbose=2 CoreEnrich.app
xcrun stapler validate CoreEnrich.app
```

## Source checkout

Use this only to run or develop from the git tree. It is not how the
application is packaged. CPython 3.11 is required.

`llama-cpp-python` builds from source, so a C/C++ toolchain is required:
Visual Studio 2026 Build Tools with the Desktop C++ workload on Windows,
Xcode Command Line Tools on macOS, or GCC/Clang plus CMake on Linux.

On Windows, install the toolchain first:

```powershell
winget install --id Microsoft.VisualStudio.2026.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

Then:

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

Dependencies are listed in `pyproject.toml`.

## Runtime storage

User data lives under `~/.coreenrich` (model cache, network cache, run
outputs, and small settings files). Local models can take several gigabytes.
Run folders can contain scientific inputs, prompts, and reports.

When credential remembrance is enabled, Windows uses DPAPI and macOS uses
Keychain. Other platforms do not store credentials on disk.
