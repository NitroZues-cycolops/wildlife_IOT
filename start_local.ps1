# Start both the local ML inference service (port 8001) and the main backend (port 8000)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not $env:ML_SERVICE_URL) {
    $env:ML_SERVICE_URL = "http://127.0.0.1:8001"
}
if (-not $env:CONFIDENCE_THRESHOLD) {
    $env:CONFIDENCE_THRESHOLD = "0.60"
}

Write-Host "Starting ML Inference Service on http://127.0.0.1:8001 ..."
$mlProc = Start-Process -FilePath "python" -ArgumentList "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8001" -WorkingDirectory (Join-Path $Root "ml_service") -PassThru

Write-Host "Starting Wildlife Camera Trap Backend on http://0.0.0.0:8000 ..."
try {
    Push-Location (Join-Path $Root "backend")
    python -m uvicorn main:app --host 0.0.0.0 --port 8000
}
finally {
    Pop-Location
    if ($mlProc -and -not $mlProc.HasExited) {
        Stop-Process -Id $mlProc.Id -Force
    }
}
