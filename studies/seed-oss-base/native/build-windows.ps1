param(
    [string]$NativeRoot = 'D:\opium-bench-local\native',
    [string]$BuildToolsRoot = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools',
    [string]$CudaRoot = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0',
    [string]$CudaArchitecture = '120',
    [int]$Parallel = 12
)
$ErrorActionPreference = 'Stop'
$commit = '926862e574617d5e5ab9e9c9bae317f98237f583'
$source = Join-Path $NativeRoot 'llama.cpp'
$build = Join-Path $NativeRoot 'build'
$cmake = Join-Path $BuildToolsRoot 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
$ninja = Join-Path $BuildToolsRoot 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja'
$vcvars = Join-Path $BuildToolsRoot 'VC\Auxiliary\Build\vcvars64.bat'
$nvcc = Join-Path $CudaRoot 'bin\nvcc.exe'
foreach ($path in @($cmake, $vcvars, $nvcc)) {
    if (!(Test-Path -LiteralPath $path)) { throw "Required build tool missing: $path" }
}
New-Item -ItemType Directory -Force -Path $NativeRoot, (Join-Path $NativeRoot 'temp') | Out-Null
if (!(Test-Path -LiteralPath (Join-Path $source '.git'))) {
    git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git $source
    if ($LASTEXITCODE) { throw 'llama.cpp clone failed' }
    git -C $source checkout --detach $commit
    if ($LASTEXITCODE) { throw 'Pinned commit checkout failed' }
}
$actual = git -C $source rev-parse HEAD
if ($LASTEXITCODE -or $actual -ne $commit) { throw 'Existing source is not at the pinned commit; use a new NativeRoot' }
if ((git -C $source status --porcelain)) { throw 'Pinned upstream source has local changes; use a clean source directory' }
$batch = @"
@echo off
call "$vcvars" >nul
set "PATH=$([IO.Path]::GetDirectoryName($cmake));$ninja;%PATH%"
set "TEMP=$(Join-Path $NativeRoot 'temp')"
set "TMP=$(Join-Path $NativeRoot 'temp')"
"$cmake" -S "$PSScriptRoot" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_SOURCE_DIR="$source" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$CudaArchitecture -DCMAKE_CUDA_COMPILER="$nvcc" -DGGML_NATIVE=ON
if errorlevel 1 exit /b %errorlevel%
"$cmake" --build "$build" --target opium_native --parallel $Parallel
"@
$batchPath = Join-Path $NativeRoot 'build-opium.cmd'
[IO.File]::WriteAllText($batchPath, $batch)
& $batchPath
if ($LASTEXITCODE) { throw "Native build failed ($LASTEXITCODE)" }
$bin = Join-Path $build 'bin'
$hashes = @{}
Get-ChildItem -LiteralPath $bin -Filter '*.dll' | ForEach-Object {
    $hashes[$_.Name] = (Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName).Hash.ToLower()
}
$manifest = [ordered]@{
    bridge='opium-native-v1'; llama_cpp_repository='https://github.com/ggml-org/llama.cpp';
    llama_cpp_commit=$commit; cuda_root=$CudaRoot; cuda_architecture=$CudaArchitecture;
    configuration='Release'; gpu_layers='all'; input_embedding='explicit CUDA buffer override token_embd.weight';
    n_ubatch='equals n_batch; Python chunks inputs'; weights='unchanged GGUF';
    dll_directory=$bin; dll_sha256=$hashes;
    source_files=@{
        cpp=(Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $PSScriptRoot 'opium_native.cpp')).Hash.ToLower();
        python=(Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $PSScriptRoot 'native_opium.py')).Hash.ToLower()
    };
    callback_api='ggml_backend_sched_eval_callback'; capture_tensor='l_out-{zero_based_layer}';
    tensor_transport='ggml_backend_tensor_get/set, F32 last position only'
}
$manifestPath = Join-Path $PSScriptRoot 'build-manifest.json'
$manifestText = ($manifest | ConvertTo-Json -Depth 8) + "`n"
[IO.File]::WriteAllText($manifestPath, $manifestText, [Text.UTF8Encoding]::new($false))
Write-Host "Built $bin\opium_native.dll"
Write-Host "Set OPIUM_NATIVE_PATH=$PSScriptRoot and OPIUM_NATIVE_DLL=$bin\opium_native.dll"
