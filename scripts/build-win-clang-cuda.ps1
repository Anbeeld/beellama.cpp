param(
    [Parameter(Mandatory = $true)]
    [string]$CudaPackage,
    [Parameter(Mandatory = $true)]
    [string]$CudaRevision,
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_.-]*$')]
    [string]$PackageName = 'build-win-clang-cuda',
    [ValidateRange(1, 256)]
    [int]$Parallel = 8,
    [switch]$Zen4,
    [string[]]$CMakeArgs = @()
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$buildName = if ($Zen4) { 'build-win-clang-cuda-zen4' } else { 'build-win-clang-cuda' }
$buildDir = Join-Path $repoRoot $buildName
$packageRoot = Join-Path $repoRoot 'release-packages'
$packageDir = Join-Path $packageRoot $PackageName
$binDir = Join-Path $buildDir 'bin'
if (Test-Path -LiteralPath $packageDir) {
    throw "Package already exists at $packageDir. Choose a fresh -PackageName."
}

if ($env:VSCMD_ARG_TGT_ARCH -ne 'x64') {
    throw 'Run this script from the Visual Studio x64 Developer PowerShell.'
}
$cmake = Get-Command cmake.exe -CommandType Application | Select-Object -First 1 -ExpandProperty Source
$ninja = Get-Command ninja.exe -CommandType Application | Select-Object -First 1 -ExpandProperty Source
$clang = Get-Command clang.exe -CommandType Application | Select-Object -First 1 -ExpandProperty Source
$readobj = Join-Path (Split-Path -Parent $clang) 'llvm-readobj.exe'
if (-not (Test-Path -LiteralPath $readobj -PathType Leaf)) {
    throw 'Put the standalone LLVM bin directory on PATH for clang.exe and llvm-readobj.exe.'
}

$cudaCommit = & git -C $repoRoot rev-parse --verify --end-of-options "$CudaRevision^{commit}"
if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve -CudaRevision to a local Git commit.' }
$hostCommit = & git -C $repoRoot rev-parse --verify HEAD
if ($LASTEXITCODE -ne 0) { throw 'Cannot read the host build revision.' }
$cudaInputs = @(
    'ggml/CMakeLists.txt', 'ggml/src/CMakeLists.txt', 'ggml/cmake', 'ggml/include',
    'ggml/src/ggml-cuda', ':(glob)ggml/src/*.h', ':(glob)ggml/src/*.hpp'
)
& git -C $repoRoot diff --quiet $cudaCommit -- @cudaInputs
if ($LASTEXITCODE -ne 0) {
    throw 'CUDA sources, build rules, or shared headers differ from -CudaRevision. Rebuild the CUDA package from this checkout.'
}
$newCudaInputs = & git -C $repoRoot ls-files --others --exclude-standard -- @cudaInputs
if ($LASTEXITCODE -ne 0 -or $newCudaInputs) { throw 'The checkout has unverified CUDA build inputs.' }

$cudaDir = (Resolve-Path -LiteralPath $CudaPackage).Path
$cudaDll = Get-Item -LiteralPath (Join-Path $cudaDir 'ggml-cuda.dll')
$cudaFiles = @($cudaDll)
foreach ($pattern in 'cublas64_*.dll', 'cublasLt64_*.dll', 'cudart64_*.dll') {
    $vendorFiles = @(Get-ChildItem -LiteralPath $cudaDir -Filter $pattern -File)
    if ($vendorFiles.Count -ne 1) { throw "Expected one $pattern in the CUDA package." }
    $cudaFiles += $vendorFiles[0]
}

$cudaImports = & $readobj --coff-imports --coff-exports $cudaDll.FullName
if ($LASTEXITCODE -ne 0 -or $cudaImports -notcontains 'Format: COFF-x86-64' -or
    $cudaImports -notcontains '  Name: ggml_backend_init') {
    throw 'The CUDA package does not contain an x64 dynamic GGML CUDA backend.'
}
$vendorNames = $cudaFiles | Select-Object -Skip 1 -ExpandProperty Name
$cudaDependencies = $cudaImports | ForEach-Object {
    if ($_ -match '^  Name: ((?:cublas(?:Lt)?|cudart)64_\d+\.dll)$') { $Matches[1] }
}
if ($cudaDependencies | Where-Object { $_ -notin $vendorNames }) {
    throw 'The supplied CUDA runtime DLLs do not match the CUDA backend imports.'
}

$configure = @(
    '-S', $repoRoot, '-B', $buildDir, '-G', 'Ninja',
    "-DCMAKE_MAKE_PROGRAM=$ninja", '-DCMAKE_BUILD_TYPE=Release',
    "-DCMAKE_TOOLCHAIN_FILE=$repoRoot/cmake/x64-windows-llvm.cmake",
    '-DBUILD_SHARED_LIBS=ON', '-DGGML_BACKEND_DL=ON', '-DGGML_CUDA=OFF',
    '-DGGML_CPU=ON', '-DGGML_NATIVE=OFF', '-DGGML_OPENMP=ON', '-DGGML_OPENMP_FETCH=ON',
    '-DGGML_RPC=ON', '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF',
    '-DLLAMA_BUILD_COMMON=ON', '-DLLAMA_BUILD_TOOLS=ON', '-DLLAMA_BUILD_SERVER=ON',
    '-DLLAMA_BUILD_APP=OFF', '-DLLAMA_BUILD_UI=OFF', '-DLLAMA_USE_PREBUILT_UI=OFF',
    '-DLLAMA_BUILD_BORINGSSL=ON'
)
if ($Zen4) {
    $configure += '-DGGML_CPU_ALL_VARIANTS=OFF'
    foreach ($feature in 'SSE42', 'AVX', 'F16C', 'FMA', 'AVX2', 'BMI2', 'AVX512', 'AVX512_VBMI', 'AVX512_VNNI', 'AVX512_BF16') {
        $configure += "-DGGML_$feature=ON"
    }
    $configure += @('-DGGML_AVX_VNNI=OFF', '-DGGML_AMX_TILE=OFF', '-DGGML_AMX_INT8=OFF', '-DGGML_AMX_BF16=OFF')
} else {
    $configure += '-DGGML_CPU_ALL_VARIANTS=ON'
}

& $cmake @CMakeArgs @configure
if ($LASTEXITCODE -ne 0) { throw "Clang configure failed with exit code $LASTEXITCODE." }
& $cmake --build $buildDir --parallel $Parallel --target llama-server llama-bench llama-perplexity
if ($LASTEXITCODE -ne 0) { throw "Clang build failed with exit code $LASTEXITCODE." }

$baseExports = & $readobj --coff-exports (Join-Path $binDir 'ggml-base.dll')
if ($LASTEXITCODE -ne 0) { throw 'Cannot read the Clang GGML base exports.' }
$baseSymbols = $baseExports | ForEach-Object {
    if ($_ -match '^  Name: (\S+)$') { $Matches[1] }
}
$inBaseImports = $false
$baseImports = foreach ($line in $cudaImports) {
    if ($line -match '^  Name: (.+)$') {
        $inBaseImports = $Matches[1] -eq 'ggml-base.dll'
    } elseif ($inBaseImports -and $line -match '^  Symbol: (\S+) ') {
        $Matches[1]
    }
}
if (-not $baseImports -or ($baseImports | Where-Object { $_ -cnotin $baseSymbols })) {
    throw 'The CUDA backend imports do not match the Clang GGML base exports.'
}

$hostFiles = foreach ($pattern in 'ggml.dll', 'ggml-base.dll', 'ggml-cpu*.dll', 'ggml-rpc.dll', 'llama.dll',
    'llama-common.dll', 'mtmd.dll', 'llama-server*.dll', 'llama-bench*.dll', 'llama-perplexity*.dll',
    'llama-server.exe', 'llama-bench.exe', 'llama-perplexity.exe', 'libomp.dll', 'LICENSE-LLVM-OpenMP') {
    Get-ChildItem -LiteralPath $binDir -Filter $pattern -File
}
$manifest = [ordered]@{
    host_revision = $hostCommit
    cuda_revision = $cudaCommit
    cpu_profile = if ($Zen4) { 'zen4' } else { 'all-variants' }
    files = [ordered]@{}
}

New-Item -ItemType Directory -Path $packageRoot -Force | Out-Null
New-Item -ItemType Directory -Path $packageDir | Out-Null
foreach ($file in @($hostFiles) + $cudaFiles) {
    $manifest.files[$file.Name] = (Get-FileHash -LiteralPath $file.FullName).Hash
    Copy-Item -LiteralPath $file.FullName -Destination $packageDir
}
foreach ($license in 'LICENSE', 'licenses/LICENSE-SINQ', 'licenses/NOTICE-SINQ') {
    Copy-Item -LiteralPath (Join-Path $repoRoot $license) -Destination $packageDir
}
$manifest | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $packageDir 'build-manifest.json') -Encoding UTF8
Write-Host "Clang CUDA package: $packageDir"
