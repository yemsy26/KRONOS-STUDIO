<#
.SYNOPSIS
    Unified launcher for KRONOS STUDIO (V1).
.EXAMPLE
    .\start_kronos.ps1
    .\start_kronos.ps1 -OpenBrowser
    .\start_kronos.ps1 -RebuildUI
    .\start_kronos.ps1 -Dev
#>
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8090,
    [switch]$RebuildUI,
    [switch]$OpenBrowser,
    [switch]$Dev
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    Write-Host "[KRONOS] Creando entorno virtual con uv..." -ForegroundColor Yellow
    uv sync --python 3.12
}

$FrontendDir = Join-Path $Root "frontend"
$DistIndex = Join-Path $FrontendDir "dist\index.html"

if (-not $Dev) {
    if ($RebuildUI -or -not (Test-Path $DistIndex)) {
        Write-Host "[KRONOS] Compilando interfaz web (React + Vite)..." -ForegroundColor Yellow
        Push-Location $FrontendDir
        try {
            if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
                npm install --no-audit --no-fund
            }
            npm run build
        } finally {
            Pop-Location
        }
    }
}

$Url = "http://${BindHost}:${Port}"
Write-Host ""
Write-Host "==========================================================" -ForegroundColor DarkYellow
Write-Host "  KRONOS STUDIO (V1) · Local Image Studio" -ForegroundColor Yellow
Write-Host "  URL     : $Url" -ForegroundColor Cyan
Write-Host "  Engine  : ComfyUI FLUX.1 Kontext Dev (Q4_K_M, --lowvram)" -ForegroundColor Gray
Write-Host "  Brains  : LM Studio (ctx 8192) / Ollama (keep_alive 0)" -ForegroundColor Gray
Write-Host "==========================================================" -ForegroundColor DarkYellow
Write-Host ""

if ($OpenBrowser) {
    Start-Process $Url
}

if ($Dev) {
    Write-Host "[KRONOS] Modo DEV: API en $Url | Vite HMR en http://127.0.0.1:5173" -ForegroundColor Cyan
    $viteProc = Start-Process -FilePath "cmd.exe" -ArgumentList "/c", "npm run dev" -WorkingDirectory $FrontendDir -PassThru
    try {
        & $Python -m uvicorn backend.main:app --host $BindHost --port $Port --reload
    } finally {
        if ($viteProc -and -not $viteProc.HasExited) {
            Stop-Process -Id $viteProc.Id -Force -ErrorAction SilentlyContinue
        }
    }
} else {
    & $Python -m uvicorn backend.main:app --host $BindHost --port $Port
}
