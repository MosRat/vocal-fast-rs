param(
    [string]$CacheRoot = (Join-Path $env:LOCALAPPDATA 'vocal-fast/cpu-operators'),
    [string]$TorchRoot = 'target/cpu-sdk/torch',
    [int]$Jobs = 8,
    [switch]$SdkOnly,
    [switch]$Int8BenchOnly
)
$ErrorActionPreference = 'Stop'
if ($SdkOnly -and $Int8BenchOnly) { throw 'SdkOnly and Int8BenchOnly are mutually exclusive' }
$repo = Split-Path $PSScriptRoot -Parent
$cache = [IO.Path]::GetFullPath($CacheRoot)
New-Item -ItemType Directory -Path $cache -Force | Out-Null
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -property installationPath
if (-not $vs) { throw 'MSVC installation not found' }
$vcvars = Join-Path $vs.Trim() 'VC/Auxiliary/Build/vcvars64.bat'
$vcEnvironment = & cmd /d /c "`"$vcvars`" >nul && set"
if ($LASTEXITCODE -ne 0) { throw 'MSVC environment setup failed' }
foreach ($entry in $vcEnvironment) {
    if ($entry -match '^([^=]+)=(.*)$') {
        [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process')
    }
}
$pin = (Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'native-sdks.json') | ConvertFrom-Json).oneDnn
$source = Join-Path $cache "onednn-$($pin.version)"
if (-not (Test-Path (Join-Path $source 'CMakeLists.txt'))) {
    & git clone --depth 1 --branch "v$($pin.version)" https://github.com/uxlfoundation/oneDNN.git $source
    if ($LASTEXITCODE -ne 0) { throw 'oneDNN download failed' }
}
$revision = & git -C $source rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $revision -ne $pin.commit) { throw "Unexpected oneDNN revision at $source" }
# CMake caches the absolute source directory, so an upgrade needs a fresh build tree.
$build = Join-Path $cache "onednn-build-$($pin.version)"
$install = Join-Path $cache 'onednn'
& cmake -S $source -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_INSTALL_PREFIX=$install" `
    -DDNNL_CPU_RUNTIME=THREADPOOL -DDNNL_GPU_RUNTIME=NONE -DONEDNN_BUILD_GRAPH=OFF `
    -DDNNL_BUILD_TESTS=OFF -DDNNL_BUILD_EXAMPLES=OFF -DDNNL_BUILD_DOC=OFF `
    -DDNNL_ENABLE_WORKLOAD=INFERENCE -DDNNL_ENABLE_PRIMITIVE_CPU_ISA=AVX2 `
    '-DDNNL_ENABLE_PRIMITIVE=CONVOLUTION;DECONVOLUTION;MATMUL;INNER_PRODUCT;RNN;REORDER;ELTWISE;LAYER_NORMALIZATION;SOFTMAX' `
    -DDNNL_ENABLE_JIT_PROFILING=OFF -DDNNL_ENABLE_ITT_TASKS=OFF
if ($LASTEXITCODE -ne 0) { throw 'oneDNN configure failed' }
& cmake --build $build --parallel $Jobs
if ($LASTEXITCODE -ne 0) { throw 'oneDNN build failed' }
& cmake --install $build
if ($LASTEXITCODE -ne 0) { throw 'oneDNN install failed' }
$revisionHeader = Join-Path $install 'include/oneapi/dnnl/dnnl_version_hash.h'
if (-not (Select-String -LiteralPath $revisionHeader -SimpleMatch -Pattern $pin.commit -Quiet)) {
    throw "Installed oneDNN SDK does not match revision $($pin.commit)"
}
if (-not $SdkOnly) {
    $benchmarkBuild = Join-Path $cache 'benchmark-build'
    $providerArgs = @('-DVOCAL_BENCH_LEGACY_PROVIDERS=OFF')
    if (-not $Int8BenchOnly) {
        $torchSdk = (Resolve-Path (Join-Path $repo $TorchRoot)).Path
        $providerArgs = @('-DVOCAL_BENCH_LEGACY_PROVIDERS=ON', "-DTORCH_SDK=$torchSdk")
    }
    & cmake -S (Join-Path $repo 'scripts/cpu-operators') -B $benchmarkBuild -G Ninja `
        -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$install" @providerArgs
    if ($LASTEXITCODE -ne 0) { throw 'operator benchmark configure failed' }
    & cmake --build $benchmarkBuild --parallel $Jobs
    if ($LASTEXITCODE -ne 0) { throw 'operator benchmark build failed' }
    Write-Output "Benchmark libraries: $benchmarkBuild"
}
Write-Output "oneDNN SDK: $install"
