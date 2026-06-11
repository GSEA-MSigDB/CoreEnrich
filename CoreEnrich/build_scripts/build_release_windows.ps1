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
$SpecPath = Join-Path $ScriptDir "CoreEnrich.spec"
$CleanScript = Join-Path $ScriptDir "clean_build_artifacts.py"

function Invoke-BuildCleanup {
    Write-Host "Cleaning build artifacts..."
    & python $CleanScript --project-root $RootDir
}

Set-Location -Path $RootDir
Write-Host "Project root: $RootDir"

Write-Host "Removing leftover artifacts from previous builds..."
& python $CleanScript --project-root $RootDir

$HostPythonVersion = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ([version]$HostPythonVersion -lt [version]"3.11") {
    Write-Error "Python 3.11+ is required for release builds (found $HostPythonVersion)."
}

Write-Host "Re-creating virtual environment: $VenvPath (host Python $HostPythonVersion)"
if (Test-Path $VenvPath) {
    Remove-Item -Recurse -Force $VenvPath
}
python -m venv $VenvPath

$PythonBin = Join-Path $VenvPath "Scripts\python.exe"
& $PythonBin -c "import sys; assert sys.version_info[:2]>=(3,11), sys.version"

& $PythonBin -m pip install -U pip setuptools wheel

$VulkanSdkDir = $env:VULKAN_SDK
if ([string]::IsNullOrWhiteSpace($VulkanSdkDir) -or -not (Test-Path $VulkanSdkDir)) {
    $BaseDir = "C:\VulkanSDK"
    if (Test-Path $BaseDir) {
        $Versions = Get-ChildItem -Path $BaseDir -Directory |
            Where-Object Name -match '^\d+\.\d+\.\d+\.\d+$' |
            Sort-Object Name -Descending
        if ($Versions) {
            $VulkanSdkDir = $Versions[0].FullName
        }
    }
}

if ([string]::IsNullOrWhiteSpace($VulkanSdkDir) -or -not (Test-Path $VulkanSdkDir)) {
    Write-Host "Downloading Vulkan SDK for Windows..."
    $VulkanUrl = "https://sdk.lunarg.com/sdk/download/latest/windows/vulkan-sdk.exe"
    $InstallerPath = Join-Path $env:TEMP "vulkan-sdk.exe"
    Invoke-WebRequest -Uri $VulkanUrl -OutFile $InstallerPath

    Write-Host "Running Vulkan SDK installer (unattended)..."
    $InstallDir = "C:\VulkanSDK\latest"
    $InstallerArgs = @("--root", $InstallDir, "--accept-licenses", "--default-answer", "--confirm-command")
    $Process = Start-Process -FilePath $InstallerPath -ArgumentList $InstallerArgs -Wait -NoNewWindow -PassThru
    if ($Process.ExitCode -ne 0) {
        Write-Error "Vulkan SDK installer failed with exit code $($Process.ExitCode)"
    }
    $VulkanSdkDir = $InstallDir
}

$env:VULKAN_SDK = $VulkanSdkDir
$env:LEA_BUNDLE_VULKAN = "1"
$env:FORCE_CMAKE = "1"
$env:CMAKE_ARGS = "-DGGML_VULKAN=ON -DGGML_METAL=OFF"

try {
    Write-Host "Installing project + building llama-cpp-python from source (Vulkan SDK: $VulkanSdkDir)..."
    & $PythonBin -m pip install -U --no-cache-dir --no-binary llama-cpp-python ".[build]"

    $DistDir = Join-Path $RootDir "dist"
    if (Test-Path $DistDir) { Remove-Item -Recurse -Force $DistDir }

    Write-Host "Running PyInstaller..."
    & $PythonBin -m PyInstaller --noconfirm --clean $SpecPath

    Write-Host "Windows release build complete. Output: $DistDir"
}
finally {
    Invoke-BuildCleanup
}
