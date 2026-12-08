<#
.SYNOPSIS
Windows release
#>

$ErrorActionPreference = 'Stop'

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$RootDir = $ScriptDir
while ($RootDir -and -not (Test-Path (Join-Path $RootDir "pyproject.toml"))) {
    $Parent = Split-Path -Parent $RootDir
    if ($Parent -eq $RootDir) { break }
    $RootDir = $Parent
}
if (-not (Test-Path (Join-Path $RootDir "pyproject.toml"))) {
    Write-Error "Could not find pyproject.toml (searched upward from $ScriptDir)"
}
$VenvPath = Join-Path $RootDir ".venv-release"
$RepositoryRoot = Split-Path -Parent $RootDir
$SpecPath = Join-Path $ScriptDir "CoreEnrich.spec"
$CleanScript = Join-Path $ScriptDir "clean_build_artifacts.py"
$IntegrityScript = Join-Path $ScriptDir "release_integrity.py"
$ReleaseRequirements = Join-Path $ScriptDir "requirements-release-no-llama.lock"
$RuntimeRequirements = Join-Path $ScriptDir "requirements-runtime-no-llama.lock"
$LockMetadata = Join-Path $ScriptDir "release-lock-metadata.json"
$UvLock = Join-Path $RootDir "uv.lock"
$PinsPath = Join-Path $ScriptDir "release_pins.json"

function Invoke-Native {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Label,
        [Parameter(Mandatory = $true)]
        [scriptblock]$Command
    )
    Write-Host $Label
    & $Command
    if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) {
        Write-Error "$Label failed with exit code $LASTEXITCODE"
    }
}

function Get-PythonVersion {
    param([Parameter(Mandatory = $true)][string]$PythonExe)
    $Version = & $PythonExe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
    if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) {
        Write-Error "Failed to read Python version from $PythonExe (exit $LASTEXITCODE)"
    }
    return "$Version".Trim()
}

function Resolve-PinnedPython {
    param([Parameter(Mandatory = $true)][string]$ExpectedVersion)
    $Uv = Get-Command uv -ErrorAction SilentlyContinue
    if (-not $Uv) {
        Write-Error "uv is required for release builds. Install uv, then re-run."
    }
    Invoke-Native "uv python install $ExpectedVersion" {
        & $Uv.Source python install $ExpectedVersion
    }

    $ManagedPythonDir = "$(& $Uv.Source python dir)".Trim()
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($ManagedPythonDir) -or -not (Test-Path $ManagedPythonDir)) {
        Write-Error "uv python dir failed."
    }

    $ManagedCandidates = Get-ChildItem -Path $ManagedPythonDir -Directory -Filter "cpython-$ExpectedVersion-windows-*" -ErrorAction SilentlyContinue |
        ForEach-Object { Join-Path $_.FullName "python.exe" } |
        Where-Object { Test-Path $_ }
    $HostPython = @($ManagedCandidates | Select-Object -First 1)[0]

    if ([string]::IsNullOrWhiteSpace($HostPython) -or -not (Test-Path $HostPython)) {
        Write-Error "uv managed Python $ExpectedVersion was not found under $ManagedPythonDir."
    }
    $Found = Get-PythonVersion $HostPython
    if ($Found -ne $ExpectedVersion) {
        Write-Error "Expected Python $ExpectedVersion, uv provided $Found ($HostPython)."
    }
    return $HostPython
}

function Get-PinnedPythonSha256 {
    param([Parameter(Mandatory = $true)][string]$PythonExe)
    return (Get-FileHash -LiteralPath $PythonExe -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Invoke-BuildCleanup {
    Write-Host "Cleaning build artifacts..."
    Invoke-Native "clean_build_artifacts.py" { & $HostPython $CleanScript --project-root $RootDir }
}

function Find-Vswhere {
    $Candidates = @(
        "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe",
        "${env:ProgramFiles}\Microsoft Visual Studio\Installer\vswhere.exe"
    )
    foreach ($Candidate in $Candidates) {
        if (Test-Path $Candidate) {
            return $Candidate
        }
    }
    $OnPath = Get-Command vswhere -ErrorAction SilentlyContinue
    if ($OnPath) {
        return $OnPath.Source
    }
    return $null
}

function Require-VisualStudio2026 {
    $InstallHint = @"
Install Visual Studio 2026 Build Tools with the C++ workload, then reopen this
terminal and re-run the release script:

  winget install --id Microsoft.VisualStudio.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"

The Desktop development with C++ workload (MSVC x64, Windows SDK, CMake) is required.
"@
    $Vswhere = Find-Vswhere
    if ([string]::IsNullOrWhiteSpace($Vswhere)) {
        Write-Error @"
Visual Studio 2026 is required to build the pinned llama-cpp-python Vulkan wheel.
CMake generator 'Visual Studio 18 2026' found no install on this machine.

$InstallHint
"@
    }
    $InstallPath = & $Vswhere -latest -products * -version "[18.0,19.0)" `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
        -property installationPath
    if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) {
        Write-Error "vswhere failed with exit code $LASTEXITCODE"
    }
    $InstallPath = "$InstallPath".Trim()
    if ([string]::IsNullOrWhiteSpace($InstallPath) -or -not (Test-Path $InstallPath)) {
        Write-Error @"
Visual Studio 2026 with the MSVC x64 C++ toolchain is required.
CMake generator 'Visual Studio 18 2026' found no usable install on this machine.

$InstallHint
"@
    }
    Write-Host "Using Visual Studio 2026 C++ toolchain: $InstallPath"
}

function Test-WritableDirectory {
    param([Parameter(Mandatory = $true)][string]$Path)
    try {
        New-Item -ItemType Directory -Force -Path $Path -ErrorAction Stop | Out-Null
        $Probe = Join-Path $Path ".ce-write-probe"
        [System.IO.File]::WriteAllText($Probe, "ok")
        Remove-Item -LiteralPath $Probe -Force -ErrorAction Stop
        return $true
    }
    catch {
        return $false
    }
}

function Initialize-ShortNativeBuildTemp {
    # llama-cpp-python Vulkan builds vulkan-shaders-gen as a nested CMake
    # ExternalProject. Under the Visual Studio generator that tree plus
    # MSBuild TryCompile tlogs exceeds MAX_PATH (260) when TEMP is the user
    # profile path. MSBuild still enforces 260 even if long paths are enabled.
    $State = [ordered]@{
        TEMP       = $env:TEMP
        TMP        = $env:TMP
        TMPDIR     = $env:TMPDIR
        SubstDrive = $null
    }
    $ShortDir = Join-Path $env:SystemDrive "ce-b"
    if (Test-WritableDirectory $ShortDir) {
        $env:TEMP = $ShortDir
        $env:TMP = $ShortDir
        $env:TMPDIR = $ShortDir
        Write-Host "Using short native-build TEMP (avoids Windows MAX_PATH): $ShortDir"
        return $State
    }
    $Used = @(Get-PSDrive -PSProvider FileSystem | ForEach-Object { $_.Name.ToUpperInvariant() })
    $OriginalTemp = $env:TEMP
    foreach ($Letter in @("B", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z")) {
        if ($Used -contains $Letter) { continue }
        & subst "$Letter`:" $OriginalTemp
        if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) { continue }
        $Mapped = "${Letter}:\"
        $env:TEMP = $Mapped
        $env:TMP = $Mapped
        $env:TMPDIR = $Mapped
        $State.SubstDrive = $Letter
        Write-Host "Using subst ${Letter}: -> $OriginalTemp for native-build TEMP (avoids Windows MAX_PATH)"
        return $State
    }
    Write-Error @"
Cannot create a short TEMP for the llama-cpp-python Vulkan wheel.
MSBuild fails when nested vulkan-shaders-gen paths exceed 260 characters.
Create a writable C:\ce-b directory (or free a drive letter for subst) and re-run.
"@
}

function Restore-ShortNativeBuildTemp {
    param($State)
    if ($null -eq $State) { return }
    $env:TEMP = $State.TEMP
    $env:TMP = $State.TMP
    if ([string]::IsNullOrWhiteSpace($State.TMPDIR)) {
        Remove-Item Env:TMPDIR -ErrorAction SilentlyContinue
    }
    else {
        $env:TMPDIR = $State.TMPDIR
    }
    if (-not [string]::IsNullOrWhiteSpace($State.SubstDrive)) {
        & subst "$($State.SubstDrive):" /d
    }
}

function Get-IsolatedWindowsPath {
    param([string[]]$Prepend)
    $system = @(
        (Join-Path $env:SystemRoot "System32"),
        $env:SystemRoot,
        (Join-Path $env:SystemRoot "System32\Wbem"),
        (Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0")
    )
    $parts = @()
    foreach ($item in (@($Prepend) + $system)) {
        if ([string]::IsNullOrWhiteSpace($item)) { continue }
        if (-not (Test-Path $item)) { continue }
        $resolved = [System.IO.Path]::GetFullPath($item)
        if ($parts -notcontains $resolved) {
            $parts += $resolved
        }
    }
    return ($parts -join ";")
}

Set-Location -Path $RootDir
Write-Host "Project root: $RootDir"

$PackageDist = ($env:COREENRICH_PACKAGE_DIST -eq "1")
$PruneDistAfterPackaging = ($env:COREENRICH_PRUNE_DIST_AFTER_PACKAGING -eq "1")
if ($PruneDistAfterPackaging -and -not $PackageDist) {
    Write-Error "COREENRICH_PRUNE_DIST_AFTER_PACKAGING=1 requires COREENRICH_PACKAGE_DIST=1."
}

$ReleasePins = Get-Content -Raw $PinsPath | ConvertFrom-Json
$ExpectedPythonVersion = $ReleasePins.python_standalone.version
$LlamaPin = $ReleasePins.llama_cpp_python
$HostPython = Resolve-PinnedPython -ExpectedVersion $ExpectedPythonVersion
$HostPythonVersion = Get-PythonVersion $HostPython
$HostPythonHash = Get-PinnedPythonSha256 $HostPython
$ExpectedPythonHash = "$($ReleasePins.windows_python.sha256)".Trim().ToLowerInvariant()
if ($HostPythonHash -ne $ExpectedPythonHash) {
    Write-Error "uv python find returned $HostPython with SHA-256 $HostPythonHash, which does not match release_pins.json windows_python.sha256."
}
Write-Host "Using pinned host Python $HostPythonVersion ($HostPythonHash) : $HostPython"
Require-VisualStudio2026

$Uv = Get-Command uv -ErrorAction Stop
Invoke-Native "refresh release lock metadata" {
    & $HostPython $IntegrityScript refresh-lock-metadata --project-root $RootDir --metadata $LockMetadata --uv $Uv.Source
}

Invoke-Native "verify release lock metadata" {
    & $HostPython $IntegrityScript verify-lock-metadata --project-root $RootDir --metadata $LockMetadata
}

Write-Host "Removing leftover artifacts from previous builds..."
Invoke-Native "clean leftover artifacts" { & $HostPython $CleanScript --project-root $RootDir }

Write-Host "Re-creating virtual environment: $VenvPath (host Python $HostPythonVersion)"
if (Test-Path $VenvPath) {
    Remove-Item -Recurse -Force $VenvPath
}
Invoke-Native "python -m venv" { & $HostPython -m venv $VenvPath }

$PythonBin = Join-Path $VenvPath "Scripts\python.exe"
Invoke-Native "assert pinned venv Python" {
    & $PythonBin -c "import platform; assert platform.python_version() == '$ExpectedPythonVersion', platform.python_version()"
}
Invoke-Native "bootstrap bundled pip" { & $PythonBin -m ensurepip --upgrade }

function Find-LocalVulkanSdk {
    $Candidates = @()
    if (-not [string]::IsNullOrWhiteSpace($env:VULKAN_SDK)) {
        $Candidates += $env:VULKAN_SDK
    }
    foreach ($BaseDir in @("C:\VulkanSDK", "${env:ProgramFiles}\VulkanSDK")) {
        if (-not (Test-Path $BaseDir)) { continue }
        $Candidates += Get-ChildItem -Path $BaseDir -Directory -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending |
            ForEach-Object { $_.FullName }
        $Candidates += $BaseDir
    }
    foreach ($Candidate in $Candidates) {
        if ([string]::IsNullOrWhiteSpace($Candidate)) { continue }
        $Header = Join-Path $Candidate "Include\vulkan\vulkan.h"
        if (Test-Path $Header) {
            return $Candidate
        }
    }
    return $null
}

$RequirePinnedVulkan = ($env:COREENRICH_REQUIRE_PINNED_VULKAN -eq "1")
$VulkanSdkDir = $null
if (-not $RequirePinnedVulkan) {
    $VulkanSdkDir = Find-LocalVulkanSdk
}
if ($RequirePinnedVulkan -or [string]::IsNullOrWhiteSpace($VulkanSdkDir)) {
    $VulkanUrl = $env:VULKAN_SDK_URL
    $VulkanSha = $env:VULKAN_SDK_SHA256
    if ($RequirePinnedVulkan) {
        $VulkanUrl = [string]$ReleasePins.vulkan_windows.url
        $VulkanSha = [string]$ReleasePins.vulkan_windows.sha256
        Invoke-Native "require committed Vulkan download pin" {
            & $HostPython $IntegrityScript require-vulkan-pin `
                --url="$($env:VULKAN_SDK_URL)" `
                --sha256="$($env:VULKAN_SDK_SHA256)" `
                --committed-only
        }
    }
    elseif ([string]::IsNullOrWhiteSpace($VulkanUrl)) {
        $VulkanUrl = [string]$ReleasePins.vulkan_windows.url
    }
    if (-not $RequirePinnedVulkan -and [string]::IsNullOrWhiteSpace($VulkanSha)) {
        $VulkanSha = [string]$ReleasePins.vulkan_windows.sha256
    }
    if (-not $RequirePinnedVulkan) {
        Invoke-Native "require pinned Vulkan download" {
            & $HostPython $IntegrityScript require-vulkan-pin --url="$VulkanUrl" --sha256="$VulkanSha"
        }
    }
    Write-Host "Downloading pinned Vulkan SDK installer..."
    $InstallerPath = Join-Path $env:TEMP "vulkan-sdk-pinned.exe"
    Invoke-WebRequest -Uri $VulkanUrl -OutFile $InstallerPath
    Invoke-Native "verify Vulkan installer digest" {
        & $HostPython $IntegrityScript verify-file --path $InstallerPath --sha256 $VulkanSha
    }

    Write-Host "Running Vulkan SDK installer (unattended)..."
    $InstallDir = "C:\VulkanSDK\pinned"
    $InstallerArgs = @(
        "--root", $InstallDir,
        "--accept-licenses",
        "--default-answer",
        "--confirm-command",
        "install",
        "copy_only=1"
    )
    $Process = Start-Process -FilePath $InstallerPath -ArgumentList $InstallerArgs -Wait -NoNewWindow -PassThru
    if ($Process.ExitCode -ne 0) {
        Write-Error "Vulkan SDK installer failed with exit code $($Process.ExitCode)"
    }
    $VulkanSdkDir = $InstallDir
}

$env:VULKAN_SDK = $VulkanSdkDir
$env:LEA_BUNDLE_VULKAN = "1"
$env:FORCE_CMAKE = "1"
# GitHub-hosted runners may expose AVX-512. GGML_NATIVE=ON would bake those
# instructions into ggml-cpu.dll, which crashes with STATUS_ILLEGAL_INSTRUCTION
# on supported AVX2-only CPUs such as Ryzen 5000. Build the portable AVX2 path.
$env:CMAKE_ARGS = @(
    "-DGGML_VULKAN=ON",
    "-DGGML_METAL=OFF",
    "-DGGML_NATIVE=OFF",
    "-DGGML_AVX=ON",
    "-DGGML_AVX2=ON",
    "-DGGML_BMI2=ON",
    "-DGGML_AVX512=OFF",
    "-DGGML_AVX512_VBMI=OFF",
    "-DGGML_AVX512_VNNI=OFF",
    "-DGGML_AVX512_BF16=OFF"
) -join " "
$env:CMAKE_GENERATOR = "Visual Studio 18 2026"
$env:CMAKE_GENERATOR_PLATFORM = "x64"

try {
    Write-Host "Installing hash-locked dependencies and building llama-cpp-python from source (Vulkan SDK: $VulkanSdkDir)..."
    Invoke-Native "pip install locked release dependencies" {
        & $PythonBin -m pip install --require-hashes --only-binary=:all: `
            --no-cache-dir -r $ReleaseRequirements
    }
    $NativeTempState = Initialize-ShortNativeBuildTemp
    try {
        $LlamaSource = Join-Path $env:TEMP $LlamaPin.filename
        if (-not (Test-Path $LlamaSource)) {
            Invoke-WebRequest -Uri $LlamaPin.url -OutFile $LlamaSource
        }
        Invoke-Native "verify llama-cpp-python source digest" {
            & $HostPython $IntegrityScript verify-file --path $LlamaSource --sha256 $LlamaPin.sha256
        }
        $LlamaWheelDir = Join-Path $env:TEMP "coreenrich-llama-wheel"
        if (Test-Path $LlamaWheelDir) { Remove-Item -Recurse -Force $LlamaWheelDir }
        New-Item -ItemType Directory -Force -Path $LlamaWheelDir | Out-Null
        Invoke-Native "build pinned llama-cpp-python Vulkan wheel" {
            & $PythonBin -m pip wheel --no-build-isolation --no-deps --no-cache-dir `
                -w $LlamaWheelDir $LlamaSource
        }
        $LlamaWheel = Get-ChildItem -Path $LlamaWheelDir -Filter "llama_cpp_python-$($LlamaPin.version)-*.whl"
        if ($null -eq $LlamaWheel -or @($LlamaWheel).Count -ne 1) {
            Write-Error "Expected exactly one pinned llama-cpp-python wheel; found $(@($LlamaWheel).Count)."
        }
        Invoke-Native "install pinned llama-cpp-python wheel" {
            & $PythonBin -m pip install --no-deps $LlamaWheel.FullName
        }
        Invoke-Native "verify llama-cpp-python version" {
            & $PythonBin -c "import importlib.metadata as m; assert m.version('llama-cpp-python') == '$($LlamaPin.version)'"
        }
    }
    finally {
        Restore-ShortNativeBuildTemp $NativeTempState
    }
    Invoke-Native "pip install CoreEnrich without dependency resolution" {
        & $PythonBin -m pip install --no-deps --no-build-isolation .
    }
    Invoke-Native "pip dependency check" {
        & $PythonBin -m pip check
    }

    $DistDir = Join-Path $RootDir "dist"
    $ReleaseMetaDir = Join-Path $DistDir "release_meta"
    if (Test-Path $DistDir) { Remove-Item -Recurse -Force $DistDir }

    $OriginalPath = $env:PATH
    $env:PATH = Get-IsolatedWindowsPath -Prepend @(
        (Split-Path -Parent $PythonBin),
        (Split-Path -Parent $HostPython)
    )
    $env:MPLBACKEND = "Agg"
    Write-Host "Isolated PATH for PyInstaller (excludes Anaconda/conda Qt): $env:PATH"
    try {
        Invoke-Native "PyInstaller" { & $PythonBin -m PyInstaller --noconfirm --clean $SpecPath }
    }
    finally {
        $env:PATH = $OriginalPath
    }

    $ExePath = Join-Path $DistDir "CoreEnrich\CoreEnrich.exe"
    if (-not (Test-Path $ExePath)) {
        Write-Error "PyInstaller did not produce $ExePath"
    }
    Invoke-Native "frozen llama and I/O smoke" {
        & $PythonBin $IntegrityScript smoke-frozen --exe $ExePath
    }
    Invoke-Native "frozen GUI startup smoke" {
        & $PythonBin $IntegrityScript smoke-frozen-gui --exe $ExePath
    }
    foreach ($DocName in @("LICENSE", "readme.md", "INSTALL.md", "PRIVACY.md", "RELEASE.md", "THIRD-PARTY.md")) {
        $DocPath = Join-Path $RepositoryRoot $DocName
        if (-not (Test-Path $DocPath)) {
            Write-Error "Required release documentation is missing: $DocPath"
        }
        Copy-Item -Force $DocPath (Join-Path $DistDir $DocName)
    }
    New-Item -ItemType Directory -Force -Path $ReleaseMetaDir | Out-Null
    Copy-Item -Force $IntegrityScript (Join-Path $DistDir "verify_release.py")
    Copy-Item -Force $PinsPath (Join-Path $ReleaseMetaDir "release_pins.json")
    Copy-Item -Force $UvLock (Join-Path $ReleaseMetaDir "uv.lock")
    Copy-Item -Force $RuntimeRequirements (Join-Path $ReleaseMetaDir "runtime-requirements.lock")

    $FreezePath = Join-Path $ReleaseMetaDir "pip-freeze.txt"
    Invoke-Native "write pip freeze provenance" {
        & $PythonBin $IntegrityScript write-freeze --python $PythonBin --out $FreezePath
    }
    $SbomPath = Join-Path $ReleaseMetaDir "sbom.cdx.json"
    Invoke-Native "write CycloneDX SBOM" {
        & $PythonBin $IntegrityScript write-sbom --out $SbomPath `
            --requirements $RuntimeRequirements --lock $UvLock
    }
    Invoke-Native "verify CycloneDX SBOM" {
        & $PythonBin $IntegrityScript verify-sbom --sbom $SbomPath `
            --lock $UvLock --requirements $RuntimeRequirements
    }
    $NoticesDir = Join-Path $ReleaseMetaDir "third_party_notices"
    Invoke-Native "write third-party notices bundle" {
        & $PythonBin $IntegrityScript write-notices --out $NoticesDir `
            --requirements $RuntimeRequirements
    }
    if (-not [string]::IsNullOrWhiteSpace($env:COREENRICH_RELEASE_SHA)) {
        if ([string]::IsNullOrWhiteSpace($env:COREENRICH_RELEASE_TAG)) {
            Write-Error "COREENRICH_RELEASE_TAG is required when COREENRICH_RELEASE_SHA is set."
        }
        $SourceMeta = Join-Path $ReleaseMetaDir "release-source.json"
        Invoke-Native "write immutable release source metadata" {
            & $PythonBin $IntegrityScript write-source-metadata `
                --out $SourceMeta `
                --commit-sha $env:COREENRICH_RELEASE_SHA `
                --tag $env:COREENRICH_RELEASE_TAG
        }
    }
    $ManifestPath = Join-Path $ReleaseMetaDir "release-manifest.json"
    Invoke-Native "write release manifest" {
        & $PythonBin $IntegrityScript write-manifest --root $DistDir --out $ManifestPath
    }
    Invoke-Native "verify release manifest" {
        & $PythonBin $IntegrityScript verify-manifest --root $DistDir --manifest $ManifestPath
    }

    if ($PackageDist) {
        $ArtifactsDir = Join-Path $RootDir "artifacts"
        New-Item -ItemType Directory -Force -Path $ArtifactsDir | Out-Null
        $ArchivePath = Join-Path $ArtifactsDir "CoreEnrich-windows-unsigned.zip"
        if (Test-Path $ArchivePath) { Remove-Item -Force $ArchivePath }
        Invoke-Native "package Windows release archive" {
            Compress-Archive -Path (Join-Path $DistDir "*") -DestinationPath $ArchivePath -Force
        }
        $ArchiveHash = (Get-FileHash -LiteralPath $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
        Set-Content -Path "$ArchivePath.sha256" -Value "$ArchiveHash  CoreEnrich-windows-unsigned.zip" -NoNewline
        Write-Host "Packaged archive: $ArchivePath"
        if ($PruneDistAfterPackaging) {
            Remove-Item -Recurse -Force $DistDir
            Write-Host "Pruned dist after packaging: $DistDir"
        }
    }

    Write-Host "Windows release build complete. Output: $DistDir"
}
finally {
    Invoke-BuildCleanup
}
