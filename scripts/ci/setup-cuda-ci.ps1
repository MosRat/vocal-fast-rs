#Requires -Version 7.0
[CmdletBinding()]
param(
    [string]$CacheDirectory = (Join-Path ([IO.Path]::GetTempPath()) 'vocal-fast-cuda'),
    [switch]$ValidateOnly
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$pins = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot '../native-sdks.json') | ConvertFrom-Json
$version = $pins.cudaToolkit.version
$series = ([version]$version).ToString(2)
if ($series -ne $pins.tensorRtRtx.cuda) {
    throw "CUDA $version does not match the TensorRT-RTX SDK for CUDA $($pins.tensorRtRtx.cuda)"
}
$base = 'https://developer.download.nvidia.com/compute/cuda/redist'
$cache = [IO.Path]::GetFullPath($CacheDirectory)
$cudaRoot = Join-Path $cache "toolkit-$version"
$components = 'cccl', 'cuda_crt', 'cuda_cudart', 'cuda_nvcc', 'cuda_nvtx', 'libnvvm', 'libcufft'

function Get-VerifiedFile([string]$RelativePath, [string]$Sha256) {
    $file = Join-Path $cache (Split-Path -Leaf $RelativePath)
    if (-not (Test-Path -LiteralPath $file -PathType Leaf) -or (Get-FileHash -LiteralPath $file).Hash -ne $Sha256) {
        & curl.exe --fail --silent --show-error --location --retry 5 --retry-all-errors --output $file "$base/$RelativePath"
        if ($LASTEXITCODE -ne 0) { throw "CUDA download failed for $RelativePath" }
        if ((Get-FileHash -LiteralPath $file).Hash -ne $Sha256) { throw "CUDA SHA-256 mismatch for $RelativePath" }
    }
    return $file
}

if (-not $ValidateOnly) {
    # Pin the NVIDIA release manifest and verify each archive before extraction.
    # bsdtar handles the shared top-level include, bin and lib directories.
    $null = New-Item -ItemType Directory -Path $cudaRoot -Force
    $manifestPath = Get-VerifiedFile "redistrib_$version.json" $pins.cudaToolkit.manifestSha256
    $manifest = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
    if ($manifest.release_label -ne $version) { throw "Unexpected CUDA release in $manifestPath" }
    foreach ($name in $components) {
        $item = $manifest.$name.'windows-x86_64'
        $archive = Get-VerifiedFile $item.relative_path $item.sha256
        Write-Host "CUDA $version verified $name $($manifest.$name.version)"
        & "$env:SystemRoot/System32/tar.exe" -xf $archive -C $cudaRoot --strip-components 1
        if ($LASTEXITCODE -ne 0) { throw "CUDA extraction failed for $name" }
        # Each archive has a root LICENSE. Preserve the notices for CCCL and
        # both shipped DLLs before extracting the next component.
        if ($name -in 'cccl', 'cuda_cudart', 'libcufft') {
            Copy-Item -LiteralPath (Join-Path $cudaRoot 'LICENSE') -Destination (Join-Path $cudaRoot "$name-LICENSE.txt") -Force
        }
    }
    @(
        "CUDA Toolkit $version for Windows x64"
        "Source manifest $base/redistrib_$version.json"
        "Manifest SHA-256 $($pins.cudaToolkit.manifestSha256)"
        "CUDA Runtime $($manifest.cuda_cudart.version), cuFFT $($manifest.libcufft.version)"
    ) | Set-Content -LiteralPath (Join-Path $cudaRoot 'README') -Encoding utf8
} elseif (-not (Test-Path -LiteralPath $cudaRoot) -and $env:CUDA_PATH) {
    $cudaRoot = $env:CUDA_PATH
}

$required = @(
    'bin/nvcc.exe', 'nvvm/bin/cicc.exe', 'include/cuda_runtime.h', 'include/cufft.h',
    'include/nvtx3/nvtx3.hpp', 'lib/x64/cudart.lib', 'lib/x64/cufft.lib',
    'bin/x64/cudart64_13.dll', 'bin/x64/cufft64_12.dll'
)
foreach ($relative in $required) {
    if (-not (Test-Path -LiteralPath (Join-Path $cudaRoot $relative) -PathType Leaf)) {
        throw "CUDA SDK is missing $relative in $cudaRoot"
    }
}
$compiler = & (Join-Path $cudaRoot 'bin/nvcc.exe') --version
if ($LASTEXITCODE -ne 0 -or ($compiler -join ' ') -notlike "*release $series,*") {
    throw "Expected the CUDA $series compiler at $cudaRoot"
}
# A series-only check would also accept developer previews.
$installed = Join-Path $cudaRoot 'version.json'
if ($ValidateOnly -and (Test-Path -LiteralPath $installed)) {
    $actual = (Get-Content -LiteralPath $installed -Raw | ConvertFrom-Json).cuda.version
    if ($actual -ne $version) { throw "Expected CUDA $version, found $actual at $cudaRoot" }
} else {
    $manifestPath = Join-Path $cache "redistrib_$version.json"
    if ((Get-FileHash -LiteralPath $manifestPath).Hash -ne $pins.cudaToolkit.manifestSha256) {
        throw "CUDA manifest does not match the pinned release"
    }
    $expected = (Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json).cuda_nvcc.version
    if (($compiler -join ' ') -notlike "*V$expected *") { throw "Expected nvcc $expected for CUDA $version" }
}
$compiler
if ($ValidateOnly) { return }
$env:CUDA_PATH = $cudaRoot
$env:CUDA_NOTICE_ROOT = $cudaRoot
if ($env:GITHUB_ENV) {
    "CUDA_PATH=$cudaRoot", "CUDA_NOTICE_ROOT=$cudaRoot" | Out-File -LiteralPath $env:GITHUB_ENV -Append -Encoding utf8
}
if ($env:GITHUB_PATH) {
    (Join-Path $cudaRoot 'bin'), (Join-Path $cudaRoot 'bin/x64') | Out-File -LiteralPath $env:GITHUB_PATH -Append -Encoding utf8
}
