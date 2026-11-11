<#
.SYNOPSIS
Authenticode-sign every executable module in a frozen Windows release.

The certificate must already be in the current user's certificate store.
Set WINDOWS_CERTIFICATE_THUMBPRINT to that certificate's thumbprint. The
PFX password is not passed to signtool.
#>

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$ArtifactRoot,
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

$Thumbprint = "$env:WINDOWS_CERTIFICATE_THUMBPRINT" -replace '\s', ''
if ([string]::IsNullOrWhiteSpace($Thumbprint)) {
    throw "WINDOWS_CERTIFICATE_THUMBPRINT is required; refusing an unsigned release."
}
if ($Thumbprint -notmatch '^[0-9A-Fa-f]{40}$') {
    throw "WINDOWS_CERTIFICATE_THUMBPRINT must be the certificate store thumbprint."
}
$Thumbprint = $Thumbprint.ToUpperInvariant()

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
            /sha1 $Thumbprint `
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
