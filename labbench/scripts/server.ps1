# Starts the LabBench local Python server on http://127.0.0.1:8765 (local only).
$root = Split-Path -Parent $PSScriptRoot
$server = Join-Path $root "apps\server"
$py = Join-Path $server ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
  Write-Host "Server environment not found. Run scripts\setup-server.ps1 first." -ForegroundColor Red
  exit 1
}
Push-Location $server
& $py -m uvicorn main:app --host 127.0.0.1 --port 8765
Pop-Location
