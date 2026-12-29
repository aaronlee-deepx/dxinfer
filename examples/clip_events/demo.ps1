# Start clip_events with the demo set: five sample videos, one camera, and prompts that were checked on them.
#
#   .\demo.ps1                          sample videos from assets\ (else $HOME\dx_assets\videos), first camera
#   .\demo.ps1 -Videos D:\videos        another folder
#   .\demo.ps1 -Reset                   back to the original videos and prompts
#
# Changes made in the window are kept in demo-data\, apart from your own settings in data\.
param([string]$Videos, [string]$Camera = '0', [switch]$Reset)
$ErrorActionPreference = 'Stop'
if (-not $Videos) {
    $Videos = Join-Path $PSScriptRoot 'assets'
    if (-not (Test-Path (Join-Path $Videos 'dogs.mp4'))) { $Videos = "$HOME\dx_assets\videos" }
}
$exe = Join-Path $PSScriptRoot '..\..\build\bin\Release\clip_events.exe'
if (-not (Test-Path $exe)) { Write-Host 'error: build first: setup.ps1 in the dxinfer folder' -ForegroundColor Red; exit 1 }
$data = Join-Path $PSScriptRoot 'demo-data'
$file = Join-Path $data 'settings.json'
if ($Reset -or -not (Test-Path $file)) {
    $names = 'dogs.mp4', 'snowboard.mp4', 'dance-group.mov', 'blackbox-city-road.mp4', 'drone-city-road.mov'
    $missing = @($names | Where-Object { -not (Test-Path (Join-Path $Videos $_)) })
    if ($missing) { Write-Host "error: not in ${Videos}: $($missing -join ', ')" -ForegroundColor Red; exit 1 }
    $prompts = 'dogs playing on grass', 'a snowboarder on a ski slope', 'a group of people dancing',
               'cars driving on a city road',        # two videos
               'an aerial view of city streets',
               'a person sitting in an office', 'a person showing thumbs up', 'a person holding a phone to the ear',   # camera
               'a fire with smoke'                   # in none of them; the 10th place is free for a prompt typed live
    $settings = @{
        threshold = 0.05
        streams   = @($names | ForEach-Object { (Resolve-Path (Join-Path $Videos $_)).Path }) + $Camera
        events    = @($prompts | ForEach-Object { @{ prompt = $_; opposite = '' } })
    }
    New-Item -ItemType Directory -Force $data | Out-Null
    [IO.File]::WriteAllText($file, ($settings | ConvertTo-Json -Depth 5))
}
Start-Process $exe -ArgumentList '--start', '--data', "`"$data`""
