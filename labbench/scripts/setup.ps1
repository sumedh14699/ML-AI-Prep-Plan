# One-time setup for LabBench (Windows PowerShell)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

if (-not (Get-Command node -ErrorAction SilentlyContinue)) {
  Write-Host "Node.js 20+ is required. Install it from https://nodejs.org and re-run." -ForegroundColor Red
  exit 1
}
$major = [int]((node -v).TrimStart("v").Split(".")[0])
if ($major -lt 20) { Write-Host "Node $major found; need 20 or newer." -ForegroundColor Red; exit 1 }

Push-Location "$root\apps\web"
npm install
Pop-Location
Write-Host "Setup complete. Start the app with scripts\run.ps1" -ForegroundColor Green
