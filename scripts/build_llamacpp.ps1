param(
    [string]$LlamaCppDir = $(if ($env:LLAMACPP_DIR) { $env:LLAMACPP_DIR } else { ".\llamacpp" }),
    [string]$BuildDir = $(if ($env:LLAMACPP_BUILD_DIR) { $env:LLAMACPP_BUILD_DIR } else { ".\llamacpp\build-cuda" }),
    [string]$OutDir = (Join-Path (Split-Path -Parent $PSScriptRoot) "lib\llamacpp"),
    [string]$Archs = "86-real;89-real;90-virtual;120a-real",
    [switch]$ApplyPatch,
    [switch]$StaticCudaRuntime
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $LlamaCppDir)) {
    throw "llama.cpp source directory not found: $LlamaCppDir"
}

$RepoRoot = Split-Path -Parent $PSScriptRoot
$PatchFile = Join-Path $RepoRoot "patches\llamacpp_sparse_output.patch"

if ($ApplyPatch) {
    if (-not (Test-Path $PatchFile)) {
        throw "Patch file not found: $PatchFile"
    }
    Write-Host "[build_llamacpp] Applying patch $PatchFile to $LlamaCppDir ..."
    $check = & git -C $LlamaCppDir apply --reverse --check $PatchFile 2>$null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[build_llamacpp] Patch already applied."
    } else {
        & git -C $LlamaCppDir apply $PatchFile
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to apply $PatchFile"
        }
    }
}

$VcVarsCandidates = @(
    "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
)
$VcVars = $VcVarsCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $VcVars) {
    throw "Could not locate vcvars64.bat (Visual Studio 2022 C++ toolchain required)."
}

$StaticRuntimeArg = if ($StaticCudaRuntime) { "-DCMAKE_CUDA_RUNTIME_LIBRARY=Static" } else { "" }

# Write a temporary .cmd script so cmd.exe executes every step and propagates failures reliably
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
$TmpCmd = Join-Path $BuildDir "_run_build.cmd"
$CmdContent = @"
@echo off
call "$VcVars"
if errorlevel 1 exit /b %errorlevel%
cmake -S "$LlamaCppDir" -B "$BuildDir" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON -DGGML_OPENMP=OFF -DCMAKE_CUDA_ARCHITECTURES="$Archs" -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=ON $StaticRuntimeArg
if errorlevel 1 exit /b %errorlevel%
cmake --build "$BuildDir" --target llama mtmd ggml ggml-base ggml-cpu ggml-cuda
if errorlevel 1 exit /b %errorlevel%
"@
Set-Content -Path $TmpCmd -Value $CmdContent -Encoding Ascii

Write-Host "[build_llamacpp] Configuring & building llama.cpp ($Archs) in $BuildDir ..."
cmd /c "`"$TmpCmd`""
$BuildExit = $LASTEXITCODE
Remove-Item -Force -ErrorAction SilentlyContinue $TmpCmd
if ($BuildExit -ne 0) {
    throw "CMake configure/build failed with exit code $BuildExit"
}

$BinDir = Join-Path $BuildDir "bin"
if (-not (Test-Path $BinDir)) {
    throw "Expected build output directory missing: $BinDir"
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$RequiredDlls = @("llama.dll", "mtmd.dll", "ggml.dll", "ggml-base.dll", "ggml-cpu.dll", "ggml-cuda.dll")
foreach ($dll in $RequiredDlls) {
    $src = Join-Path $BinDir $dll
    if (-not (Test-Path $src)) {
        throw "Built DLL missing: $src"
    }
    Copy-Item -Force $src (Join-Path $OutDir $dll)
    Write-Host "[build_llamacpp] Copied $dll -> $OutDir"
}

$SitePackages = Join-Path $RepoRoot ".venv\Lib\site-packages"
$VendorLlamaDir = Join-Path $RepoRoot "vendor\llama_cpp_python"
if ((Test-Path $SitePackages) -and (Test-Path $VendorLlamaDir)) {
    $PthFile = Join-Path $SitePackages "_gevva0_vendor_llamacpp.pth"
    $PthLine = "import os, sys; p = os.path.abspath(r`"$VendorLlamaDir`"); sys.path.insert(0, p) if os.path.isdir(p) and p not in sys.path else None"
    Set-Content -Path $PthFile -Value $PthLine -Encoding Ascii
    Write-Host "[build_llamacpp] Wrote $PthFile"
}

Write-Host "[build_llamacpp] Done. DLLs ready in $OutDir"
