# Build dxinfer on Windows: checks the tools, fetches the libraries, builds everything, runs the host tests.
#
#   .\setup.ps1            build (Release) and test
#   .\setup.ps1 -Clean     the same from scratch (deletes build\ first; deps\ is kept)
#   .\setup.ps1 -NoTest    build only
#
# Needs: Visual Studio 2022 or its Build Tools ("Desktop development with C++"), git, and the DEEPX SDK.
# Libraries go to deps\ (not in git); every download is checked against a fixed SHA-256 or commit.
param([switch]$Clean, [switch]$NoTest)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest is many times slower with its progress bar
$root = $PSScriptRoot
$deps = Join-Path $root 'deps'
$build = Join-Path $root 'build'

function Stop-Setup([string]$Message) { Write-Host "error: $Message" -ForegroundColor Red; exit 1 }

# ---- tools
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = $null
if (Test-Path $vswhere) {
    $vs = & $vswhere -products * -version '[17.0,18.0)' -latest -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
}
if (-not $vs) { Stop-Setup 'Visual Studio 2022 with "Desktop development with C++" not found (the Build Tools edition is enough)' }
$cmake = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
if (-not (Test-Path $cmake)) {
    $found = Get-Command cmake -ErrorAction SilentlyContinue
    if (-not $found) { Stop-Setup 'CMake not found (Visual Studio Installer: "C++ CMake tools for Windows")' }
    $cmake = $found.Source
}
if (-not $env:DEEPX_SDK_DIR -or -not (Test-Path "$env:DEEPX_SDK_DIR\include\dxrt")) {
    Stop-Setup 'DEEPX SDK not found: DEEPX_SDK_DIR is not set or has no include\dxrt. Install the SDK, then open a new terminal'
}
Write-Host "Visual Studio: $vs`nDEEPX SDK:     $env:DEEPX_SDK_DIR"

# ---- libraries
function Get-Archive([string]$Url, [string]$Sha256, [string]$Member, [string]$Into) {
    if (Test-Path $Into) { return }
    $dl = Join-Path $deps 'dl'
    New-Item -ItemType Directory -Force $dl | Out-Null
    $file = Join-Path $dl ($Url -split '/')[-1]
    if (-not (Test-Path $file)) {
        Write-Host "downloading $Url"
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest $Url -OutFile "$file.part" -UseBasicParsing
        Move-Item "$file.part" $file
    }
    $have = (Get-FileHash $file -Algorithm SHA256).Hash
    if ($have -ne $Sha256) { Stop-Setup "$file has SHA-256 $have, expected $Sha256. Delete it and try again" }
    $tmp = "$Into.tmp"
    if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
    New-Item -ItemType Directory $tmp | Out-Null
    # Windows 11's tar also unpacks OpenCV's self-extracting .exe, without running it. Older ones cannot: then 7-Zip.
    & "$env:SystemRoot\System32\tar.exe" -xf $file -C $tmp
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path (Join-Path $tmp $Member))) {
        $7z = Get-Command 7z -ErrorAction SilentlyContinue
        if (-not $7z) { Stop-Setup "cannot unpack $file. Install 7-Zip (7z must be on the PATH) and try again" }
        Remove-Item $tmp -Recurse -Force
        & $7z.Source x -y -bd -bso0 "-o$tmp" $file
        if ($LASTEXITCODE -ne 0) { Stop-Setup "cannot unpack $file" }
    }
    Move-Item (Join-Path $tmp $Member) $Into
    Remove-Item $tmp -Recurse -Force
}
$opencv = Join-Path $deps 'opencv-4.10.0'
$ort = Join-Path $deps 'onnxruntime-win-x64-1.20.1'
$imgui = Join-Path $deps 'imgui-1.91.6'
Get-Archive 'https://github.com/opencv/opencv/releases/download/4.10.0/opencv-4.10.0-windows.exe' `
    'BFF38466091C313DAC21A0B73EEA8278316A89C1D434C6F0B10697E087670168' 'opencv' $opencv
Get-Archive 'https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/onnxruntime-win-x64-1.20.1.zip' `
    '78D447051E48BD2E1E778BBA378BEC4ECE11191C9E538CF7B2C4A4565E8F5581' 'onnxruntime-win-x64-1.20.1' $ort
$imguiCommit = '993fa347495860ed44b83574254ef2a317d0c14f'
if (-not (Test-Path $imgui)) {
    git -c advice.detachedHead=false clone -q --depth 1 --branch v1.91.6 https://github.com/ocornut/imgui.git $imgui
    if ($LASTEXITCODE -ne 0) { Stop-Setup 'cannot fetch Dear ImGui' }
}
if ((git -C $imgui rev-parse HEAD) -ne $imguiCommit) { Stop-Setup "$imgui is not at commit $imguiCommit. Delete it and try again" }

# ---- build
if ($Clean -and (Test-Path $build)) { Remove-Item $build -Recurse -Force }
& $cmake -S $root -B $build -G 'Visual Studio 17 2022' -A x64 "-DOpenCV_DIR=$opencv\build" `
    "-DDXINFER_ONNXRUNTIME_DIR=$ort" "-DDXINFER_IMGUI_DIR=$imgui"
if ($LASTEXITCODE -ne 0) { Stop-Setup 'CMake configuration failed' }
& $cmake --build $build --config Release --parallel -- /nologo /verbosity:minimal
if ($LASTEXITCODE -ne 0) { Stop-Setup 'build failed' }
if (-not $NoTest) {
    & (Join-Path (Split-Path $cmake) 'ctest.exe') --test-dir $build -C Release --output-on-failure -j 8
    if ($LASTEXITCODE -ne 0) { Stop-Setup 'tests failed' }
}
Write-Host "done: $build\bin\Release" -ForegroundColor Green
