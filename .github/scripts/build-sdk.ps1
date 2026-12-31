# Builds DEEPX's runtime (dx_rt) from its public source on Windows: headers, dxrt.lib and dxrt.dll in -Into.
# For build machines without an NPU, and to try a new version before installing it: no driver, no service.
#
#   .\build-sdk.ps1 -Version 3.5.1 -Into C:\try\dxrt-3.5.1
#   $env:DEEPX_SDK_DIR = 'C:\try\dxrt-3.5.1'; $env:PATH = "$env:DEEPX_SDK_DIR\bin;$env:PATH"; .\setup.ps1 -Clean
param([Parameter(Mandatory)][string]$Version, [Parameter(Mandatory)][string]$Into)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
if ($Version -notmatch '^\d+\.\d+\.\d+$') { throw "not a version: $Version" }
function Assert-Ok([string]$What) { if ($LASTEXITCODE -ne 0) { throw "$What failed ($LASTEXITCODE)" } }

$work = Join-Path ([IO.Path]::GetTempPath()) "dxrt-build-$PID"
New-Item -ItemType Directory $work | Out-Null
try {
    # the source without packages, pictures and documents (they are over 90 % of the repository)
    $src = Join-Path $work 'src'
    git -c advice.detachedHead=false clone -q --depth 1 --branch "v$Version" --filter=blob:none --no-checkout https://github.com/DEEPX-AI/dx_rt.git $src
    Assert-Ok 'git clone'
    git -C $src sparse-checkout set --no-cone '/*' '!/release/' '!/assets/' '!/img/' '!/docs/' '!/dx_report/'
    Assert-Ok 'git sparse-checkout'
    git -C $src checkout -q
    Assert-Ok 'git checkout'

    # the ONNX Runtime version this dx_rt was made for
    $presets = Get-Content (Join-Path $src 'CMakePresets.json') -Raw
    if ($presets -notmatch 'onnxruntime-win-x64-(\d+\.\d+\.\d+)') { throw 'CMakePresets.json names no ONNX Runtime version' }
    $ort = "onnxruntime-win-x64-$($Matches[1])"
    Write-Host "dx_rt $Version with $ort"
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest "https://github.com/microsoft/onnxruntime/releases/download/v$($Matches[1])/$ort.zip" -OutFile "$work\ort.zip" -UseBasicParsing
    & "$env:SystemRoot\System32\tar.exe" -xf "$work\ort.zip" -C $work
    Assert-Ok 'unpacking ONNX Runtime'
    $ort = Join-Path $work $ort

    $vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -products * -version '[17.0,18.0)' -latest `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vs) { throw 'Visual Studio 2022 with C++ not found' }
    $cmake = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
    & $cmake -S $src -B "$work\build" -G 'Visual Studio 17 2022' -A x64 "-DCMAKE_INSTALL_PREFIX=$Into" `
        "-DONNXRUNTIME_ROOTDIR=$ort" "-Donnxruntime_LIB_DIRS=$ort\lib" "-Donnxruntime_INCLUDE_DIRS=$ort\include" `
        "-DONNXLIB_DIRS=$ort\lib\onnxruntime.lib" -DUSE_ORT=ON -DUSE_SERVICE=ON -DUSE_PYTHON=OFF -DUSE_DXRT_TEST=OFF
    Assert-Ok 'configuring dx_rt'
    & $cmake --build "$work\build" --config Release --parallel -- /nologo /verbosity:minimal
    Assert-Ok 'building dx_rt'
    & $cmake --install "$work\build" --config Release
    Assert-Ok 'installing dx_rt'
    foreach ($f in 'include\dxrt\dxrt_cxx_api.h', 'lib\dxrt.lib', 'bin\dxrt.dll') {
        if (-not (Test-Path (Join-Path $Into $f))) { throw "dx_rt $Version did not install $f" }
    }
} finally {
    Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
}
