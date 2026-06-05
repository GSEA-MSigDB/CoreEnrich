<#
.SYNOPSIS
Windows release prep for build.py: creates/updates .venv-release, installs deps,
and optionally builds llama-cpp-python with Vulkan enabled.
#>

$ErrorActionPreference = 'Stop'

# Initialize variables
$Vulkan = $true
$RefreshDeps = $false
$RebuildLlama = $false
$SkipPyInstaller = $false
$NoCleanPyInstaller = $false
$NoAutoVulkanInstall = $false
$VenvPath = ""

for ($i = 0; $i -lt $args.Count; $i++) {
    switch -regex ($args[$i]) {
        # Vulkan build is always enabled; '--vulkan' flag removed
        '^--?refresh-deps$' { $RefreshDeps = $true }
        '^--?rebuild-llama$' { $RebuildLlama = $true }
        '^--?skip-pyinstaller$' { $SkipPyInstaller = $true }
        '^--?no-clean-pyinstaller$' { $NoCleanPyInstaller = $true }
        '^--?no-auto-vulkan-install$' { $NoAutoVulkanInstall = $true }
        '^--?venv$' { $VenvPath = $args[++$i] }
    }
}

# Resolve paths
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$RootDir = Split-Path -Parent $ScriptDir
Set-Location -Path $RootDir

if ([string]::IsNullOrWhiteSpace($VenvPath)) {
    $VenvPath = Join-Path $RootDir ".venv-release"
}

# Ensure Python Virtual Environment
if (-not (Test-Path (Join-Path $VenvPath "Scripts\python.exe"))) {
    Write-Host "Creating venv at $VenvPath"
    python -m venv $VenvPath
}

$PythonBin = Join-Path $VenvPath "Scripts\python.exe"

# Base packaging tools
& $PythonBin -m pip install -U pip setuptools wheel

# Install Requirements
if ($RefreshDeps) {
    & $PythonBin -m pip install -U --no-cache-dir ".[build]"
} else {
    & $PythonBin -m pip install -U ".[build]"
}

# Handle Llama Rebuild Request
if ($RebuildLlama) {
    & $PythonBin -m pip uninstall -y llama-cpp-python
}

# Handle Vulkan and Llama-cpp-python installation
if ($Vulkan) {
    $VulkanSdkDir = $env:VULKAN_SDK

    # Attempt to discover Vulkan SDK if not in environment
    if ([string]::IsNullOrWhiteSpace($VulkanSdkDir) -or -not (Test-Path $VulkanSdkDir)) {
        $BaseDir = "C:\VulkanSDK"
        if (Test-Path $BaseDir) {
            $Versions = Get-ChildItem -Path $BaseDir -Directory | Where-Object Name -match '^\d+\.\d+\.\d+\.\d+$' | Sort-Object Name -Descending
            if ($Versions) {
                $VulkanSdkDir = $Versions[0].FullName
            }
        }
    }

    # Auto-install Vulkan SDK if missing
    if ([string]::IsNullOrWhiteSpace($VulkanSdkDir) -or -not (Test-Path $VulkanSdkDir)) {
        if ($NoAutoVulkanInstall) {
            Write-Error "Vulkan SDK not found and auto-install is disabled."
        }
        
        Write-Host "Downloading Vulkan SDK for Windows..."
        $VulkanUrl = "https://sdk.lunarg.com/sdk/download/latest/windows/vulkan-sdk.exe"
        $InstallerPath = Join-Path $env:TEMP "vulkan-sdk.exe"
        Invoke-WebRequest -Uri $VulkanUrl -OutFile $InstallerPath
        
        Write-Host "Running Vulkan SDK Installer (unattended)..."
        $InstallDir = "C:\VulkanSDK\latest"
        $ArgsList = @("--root", $InstallDir, "--accept-licenses", "--default-answer", "--confirm-command")
        $Process = Start-Process -FilePath $InstallerPath -ArgumentList $ArgsList -Wait -NoNewWindow -PassThru
        
        if ($Process.ExitCode -ne 0) {
            Write-Error "Vulkan SDK installer failed with exit code $($Process.ExitCode)"
        }
        $VulkanSdkDir = $InstallDir
    }

    $env:VULKAN_SDK = $VulkanSdkDir
    $env:LEA_BUNDLE_VULKAN = "1"
    $env:CMAKE_ARGS = "-DGGML_VULKAN=ON -DGGML_METAL=OFF"
    $env:FORCE_CMAKE = "1"
    
    Write-Host "Using Vulkan SDK: $VulkanSdkDir"
    & $PythonBin -m pip install -U --ignore-installed --no-cache-dir --no-binary llama-cpp-python llama-cpp-python
} else {
    # This branch should be unreachable because Vulkan is always enabled.
    & $PythonBin -m pip install -U llama-cpp-python
}

# Run PyInstaller
if ($SkipPyInstaller) {
    Write-Host "Skipping PyInstaller packaging (--SkipPyInstaller)."
} else {
    $SpecPath = Join-Path $ScriptDir "CoreEnrich.spec"
    if (-not (Test-Path $SpecPath)) {
        Write-Error "PyInstaller spec not found: $SpecPath"
    }

    Write-Host "Running PyInstaller ($PythonBin) ..."
    if ($NoCleanPyInstaller) {
        & $PythonBin -m PyInstaller --noconfirm $SpecPath
    } else {
        & $PythonBin -m PyInstaller --noconfirm --clean $SpecPath
    }
}

Write-Host "Windows release build complete. venv=$VenvPath"