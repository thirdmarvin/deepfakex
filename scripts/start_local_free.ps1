# 100% Free Local DeepfakeX Launcher (0.00 USD -- Zero Modal GPU calls)
# Runs real local neural models (FTCN + Wav2Vec2 + XLSR-SLS) on your PC CPU when refs/weights are present.
param(
    [int]$Port = 8001,
    [string]$RefsDir = "C:\Users\iMile.DXBIMILE00424\Downloads\refs"
)

$ErrorActionPreference = "Stop"

# Guarantee ZERO Modal GPU calls and ZERO HTTP 503 GPU-required errors
$env:DEEPFAKEX_GPU_BACKEND_URL = ""
$env:DEEPFAKEX_REQUIRE_GPU = "0"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

if (Test-Path $RefsDir) {
    $env:DEEPFAKEX_REFS_DIR = $RefsDir
    $env:DEEPFAKEX_LOCAL_NEURAL = "1"
    Write-Host "[DeepfakeX] Local FREE Neural Mode ENABLED (0.00 USD CPU) using refs: $RefsDir" -ForegroundColor Cyan
} else {
    $env:DEEPFAKEX_LOCAL_NEURAL = "0"
    Write-Host "[DeepfakeX] Local FREE CPU Baseline Mode (0.00 USD) -- refs dir not found at $RefsDir" -ForegroundColor Yellow
}

Write-Host "[DeepfakeX] Open in browser: http://127.0.0.1:$Port" -ForegroundColor Green
Write-Host '[DeepfakeX] Modal GPU is DISCONNECTED ($0.00 cost). Press Ctrl+C to stop.' -ForegroundColor Green

& .\.venv\Scripts\python.exe -m uvicorn deepfakex.app:app --app-dir src --host 127.0.0.1 --port $Port
