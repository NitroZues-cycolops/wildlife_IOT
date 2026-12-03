# Start the local ML inference service (port 8001), autonomous capture bridge, and main backend (port 8000)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not $env:ML_SERVICE_URL) {
    $env:ML_SERVICE_URL = "http://127.0.0.1:8001"
}
if (-not $env:CONFIDENCE_THRESHOLD) {
    $env:CONFIDENCE_THRESHOLD = "0.60"
}
if (-not $env:WILDLIFE_SERVER_URL) {
    $env:WILDLIFE_SERVER_URL = "http://127.0.0.1:8000"
}

Write-Host "Starting ML Inference Service on http://127.0.0.1:8001 ..."
$mlProc = Start-Process -FilePath "python" -ArgumentList "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8001" -WorkingDirectory (Join-Path $Root "ml_service") -PassThru

Write-Host "Starting Autonomous Capture & Upload Bridge (watching captures/) ..."
$capProc = Start-Process -FilePath "python" -ArgumentList "capture.py" -WorkingDirectory $Root -PassThru

Write-Host "Starting Wildlife Camera Trap Backend on http://0.0.0.0:8000 ..."
try {
    Push-Location (Join-Path $Root "backend")
    python -m uvicorn main:app --host 0.0.0.0 --port 8000
}
finally {
    Pop-Location
    if ($capProc -and -not $capProc.HasExited) {
        Stop-Process -Id $capProc.Id -Force
    }
    if ($mlProc -and -not $mlProc.HasExited) {
        Stop-Process -Id $mlProc.Id -Force
    }
}
