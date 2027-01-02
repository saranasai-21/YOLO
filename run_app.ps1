# Launches Traffic CCTV Vehicle Counter with ephemeral session cache.
# Redirects temp/cache/bytecode to a temporary folder and deletes all runtime
# caches, converted video cache, .log files, and __pycache__ on exit or Ctrl+C.
# Also sweeps any leftover cache folders if a previous terminal was force-closed (X).

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Root

# A second copy would delete the cache of the one that is running and disturb its counting
$PortLine = Select-String -LiteralPath (Join-Path $Root "config.yaml") -Pattern '^\s+port:\s*(\d+)' | Select-Object -First 1
$Port = if ($PortLine) { [int]$PortLine.Matches[0].Groups[1].Value } else { 8000 }
$Probe = New-Object System.Net.Sockets.TcpClient
try { $Probe.Connect("127.0.0.1", $Port); $Open = $true } catch { $Open = $false } finally { $Probe.Close() }
if ($Open) {
    Write-Host "The app is already open at http://127.0.0.1:$Port. Use the window that is already running." -ForegroundColor Yellow
    Start-Process "http://127.0.0.1:$Port"
    Start-Sleep -Seconds 5
    exit 0
}

$TempRoot = [System.IO.Path]::GetTempPath()
$SessionCache = Join-Path $TempRoot "yolo_session_cache_$PID"

function Remove-RuntimeCaches {
    param([string]$CurrentCache)

    # 1. Remove this session's cache folder and any stale folders from force-closed terminals
    Get-ChildItem -LiteralPath $TempRoot -Directory -Filter "yolo_session_cache_*" -ErrorAction SilentlyContinue |
        ForEach-Object {
            Remove-Item -LiteralPath $_.FullName -Recurse -Force -ErrorAction SilentlyContinue
        }
    if ($CurrentCache -and (Test-Path -LiteralPath $CurrentCache)) {
        Remove-Item -LiteralPath $CurrentCache -Recurse -Force -ErrorAction SilentlyContinue
    }

    # 2. Remove converted video cache inside project (Excel reports/models are kept)
    $ConvCache = Join-Path $Root "data\converted_cache"
    if (Test-Path -LiteralPath $ConvCache) {
        Remove-Item -LiteralPath $ConvCache -Recurse -Force -ErrorAction SilentlyContinue
    }

    # 3. Remove any __pycache__ folders created under code dirs & .venv during run
    foreach ($Sub in @("backend", "scripts", ".venv")) {
        $SubPath = Join-Path $Root $Sub
        if (Test-Path -LiteralPath $SubPath) {
            Get-ChildItem -LiteralPath $SubPath -Recurse -Directory -Force -Filter "__pycache__" -ErrorAction SilentlyContinue |
                ForEach-Object {
                    Remove-Item -LiteralPath $_.FullName -Recurse -Force -ErrorAction SilentlyContinue
                }
        }
    }

    # 4. Remove any *.log files under the project root (not .venv package data)
    Get-ChildItem -LiteralPath $Root -File -Force -Filter "*.log" -ErrorAction SilentlyContinue |
        ForEach-Object { Remove-Item -LiteralPath $_.FullName -Force -ErrorAction SilentlyContinue }
    foreach ($Sub in @("backend", "scripts", "data")) {
        $SubPath = Join-Path $Root $Sub
        if (Test-Path -LiteralPath $SubPath) {
            Get-ChildItem -LiteralPath $SubPath -Recurse -File -Force -Filter "*.log" -ErrorAction SilentlyContinue |
                ForEach-Object { Remove-Item -LiteralPath $_.FullName -Force -ErrorAction SilentlyContinue }
        }
    }
}

# Sweep stale caches from any previously force-closed terminal before starting
Get-ChildItem -LiteralPath $TempRoot -Directory -Filter "yolo_session_cache_*" -ErrorAction SilentlyContinue |
    ForEach-Object { Remove-Item -LiteralPath $_.FullName -Recurse -Force -ErrorAction SilentlyContinue }

# Create fresh ephemeral cache directories for this run
New-Item -ItemType Directory -Path $SessionCache -Force | Out-Null
$SubDirs = @("tmp", "pycache", "matplotlib", "cuda", "inductor")
foreach ($sd in $SubDirs) {
    New-Item -ItemType Directory -Path (Join-Path $SessionCache $sd) -Force | Out-Null
}

# Prevent permanent bytecode / cache / log writes
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONPYCACHEPREFIX = Join-Path $SessionCache "pycache"
$env:TEMP = Join-Path $SessionCache "tmp"
$env:TMP = Join-Path $SessionCache "tmp"
$env:TMPDIR = Join-Path $SessionCache "tmp"
$env:MPLCONFIGDIR = Join-Path $SessionCache "matplotlib"
$env:CUDA_CACHE_PATH = Join-Path $SessionCache "cuda"
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $SessionCache "inductor"
$env:YOLO_RUNTIME_CACHE_DIR = $SessionCache

# Also register PowerShell exit cleanup hook
$ExitAction = {
    if ($env:YOLO_RUNTIME_CACHE_DIR -and (Test-Path -LiteralPath $env:YOLO_RUNTIME_CACHE_DIR)) {
        Remove-Item -LiteralPath $env:YOLO_RUNTIME_CACHE_DIR -Recurse -Force -ErrorAction SilentlyContinue
    }
}
Register-EngineEvent -SourceIdentifier PowerShell.Exiting -Action $ExitAction | Out-Null

$PythonExe = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $PythonExe)) {
    Write-Host "ERROR: Virtual environment not found at $PythonExe" -ForegroundColor Red
    Remove-RuntimeCaches -CurrentCache $SessionCache
    exit 1
}

Write-Host "Starting Traffic CCTV Vehicle Counter (ephemeral cache: $SessionCache)" -ForegroundColor Cyan
Write-Host "Press Ctrl+C to stop. All runtime caches & temp logs will be deleted on exit." -ForegroundColor Gray

try {
    & $PythonExe -B -m backend.main
} finally {
    Write-Host "`nCleaning up session caches, temp logs, and __pycache__..." -ForegroundColor Yellow
    Remove-RuntimeCaches -CurrentCache $SessionCache
    Write-Host "Cleanup complete." -ForegroundColor Green
}
