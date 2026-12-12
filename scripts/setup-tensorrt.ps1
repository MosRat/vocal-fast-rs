#Requires -Version 7.0
# Install the pinned Windows x64 SDK in ignored storage, scoped to this shell.
[CmdletBinding()]
param([string]$Archive)
$ErrorActionPreference = 'Stop'
$pin = (Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'native-sdks.json') | ConvertFrom-Json).tensorRtRtx
$cache = Join-Path (Split-Path -Parent $PSScriptRoot) 'target/tensorrt-rtx-sdk'
$null = New-Item -ItemType Directory -Force -Path $cache
if (-not $Archive) {
    $Archive = Join-Path $cache "TensorRT-RTX-$($pin.version).zip"
    if (-not (Test-Path -LiteralPath $Archive) -or (Get-FileHash -LiteralPath $Archive).Hash -ne $pin.sha256) {
        Invoke-WebRequest -Uri $pin.windowsX64 -OutFile $Archive
    }
}
if ((Get-FileHash -LiteralPath $Archive -Algorithm SHA256).Hash -ne $pin.sha256) { throw "TensorRT-RTX checksum mismatch for $Archive" }
$root = Join-Path $cache "TensorRT-RTX-$($pin.version)"
Expand-Archive -LiteralPath $Archive -DestinationPath $cache -Force
$null = & (Join-Path $PSScriptRoot 'verify-tensorrt.ps1') -Root $root
$env:TENSORRT_RTX_ROOT = $root
Write-Output "TensorRT-RTX $($pin.version) for CUDA $($pin.cuda) ready at $root"
