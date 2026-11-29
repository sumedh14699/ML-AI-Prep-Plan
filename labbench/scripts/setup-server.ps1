# Creates a Python virtual environment for the LabBench local server and installs core packages.
# Usage:  .\scripts\setup-server.ps1            (core packages)
#         .\scripts\setup-server.ps1 -Extra     (also PyTorch, transformers, YOLO, Whisper... several GB)
param([switch]$Extra)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$server = Join-Path $root "apps\server"

function Find-Python {
  foreach ($v in @("3.12", "3.13", "3.11", "3.14", "3.10")) {
    try {
      $out = & py "-$v" -c "import sys; print(sys.executable)" 2>$null
      if ($LASTEXITCODE -eq 0 -and $out) { return $out.Trim() }
    } catch {}
  }
  try {
    $ver = & python -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
    if ($ver -and [version]$ver -ge [version]"3.10") { return (& python -c "import sys; print(sys.executable)").Trim() }
  } catch {}
  return $null
}

$py = Find-Python
if (-not $py) {
  Write-Host "Python 3.10+ not found (3.11 or 3.12 recommended)." -ForegroundColor Red
  Write-Host "Install it with:  winget install Python.Python.3.12   then re-run this script." -ForegroundColor Yellow
  exit 1
}
Write-Host "Using $py"
Push-Location $server
& $py -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
if ($Extra) { & .\.venv\Scripts\python.exe -m pip install -r requirements-extra.txt }
Pop-Location
Write-Host "Server environment ready. Start it with scripts\server.ps1" -ForegroundColor Green
