#Requires -Version 7.0
# Output only the two DLL names after validating the complete SDK.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Root)
$ErrorActionPreference = 'Stop'
$pin = (Get-Content -LiteralPath (Join-Path $PSScriptRoot 'native-sdks.json') -Raw | ConvertFrom-Json).tensorRtRtx
$version = [version]$pin.version
$abi = "$($version.Major)_$($version.Minor)"
$header = Get-Content -Raw -LiteralPath (Join-Path $Root 'include/NvInferVersion.h')
$actual = foreach ($part in 'MAJOR', 'MINOR', 'PATCH', 'BUILD') {
    if ($header -notmatch "(?m)^\s*#define\s+TRT_$($part)_RTX\s+(\d+)\b") { throw "Missing TRT_$($part)_RTX in $Root" }
    $Matches[1]
}
if (($actual -join '.') -ne $pin.version) {
    throw "Expected TensorRT-RTX $version, found $($actual -join '.') in $Root. Run scripts/setup-tensorrt.ps1 or pass -TensorRtRoot."
}
$libraries = @("tensorrt_rtx_$abi", "tensorrt_onnxparser_rtx_$abi")
$files = @('include/NvInfer.h', 'doc/Acknowledgements.txt', 'doc/README.txt')
foreach ($lib in $libraries) { $files += "bin/$lib.dll", "lib/$lib.lib" }
foreach ($path in $files) {
    if (-not (Test-Path -LiteralPath (Join-Path $Root $path) -PathType Leaf)) {
        throw "TensorRT-RTX SDK is missing $path in $Root"
    }
}
foreach ($lib in $libraries) { "$lib.dll" }
