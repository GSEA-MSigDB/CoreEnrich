<#
.SYNOPSIS
Authenticode-sign every executable module in a frozen Windows release.
#>

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$ArtifactRoot,
    [string]$CertificatePath = $env:WINDOWS_CERTIFICATE_PFX,
    [string]$CertificatePassword = $env:WINDOWS_CERTIFICATE_PASSWORD,
    [string]$TimestampUrl = "http://timestamp.digicert.com"
)

$ErrorActionPreference = "Stop"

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
        throw "$Label failed with exit code $LASTEXITCODE"
    }
}

if (-not (Test-Path -LiteralPath $ArtifactRoot -PathType Container)) {
    throw "Windows release directory not found: $ArtifactRoot"
}
if ([string]::IsNullOrWhiteSpace($CertificatePath) -or
    -not (Test-Path -LiteralPath $CertificatePath -PathType Leaf)) {
    throw "WINDOWS_CERTIFICATE_PFX must point to a code-signing certificate."
}
if ([string]::IsNullOrWhiteSpace($CertificatePassword)) {
    throw "WINDOWS_CERTIFICATE_PASSWORD is required; refusing an unsigned release."
}

$SignTool = (Get-Command "signtool.exe" -ErrorAction Stop).Source
$Files = Get-ChildItem -LiteralPath $ArtifactRoot -Recurse -File |
    Where-Object { $_.Extension.ToLowerInvariant() -in @(".dll", ".pyd", ".exe") } |
    Sort-Object @{ Expression = { if ($_.Extension -eq ".exe") { 1 } else { 0 } } }, FullName
if (-not $Files) {
    throw "No Windows executable modules found under $ArtifactRoot"
}

foreach ($File in $Files) {
    Invoke-Native "Signing $($File.FullName)" {
        & $SignTool sign `
            /fd SHA256 `
            /f $CertificatePath `
            /p $CertificatePassword `
            /tr $TimestampUrl `
            /td SHA256 `
            $File.FullName
    }
}

foreach ($File in $Files) {
    Invoke-Native "Verifying $($File.FullName)" {
        & $SignTool verify /pa /v $File.FullName
    }
}

Write-Host "Authenticode verification passed for $($Files.Count) files."
