# Start LabBench dev server at http://localhost:5173
$root = Split-Path -Parent $PSScriptRoot
Push-Location "$root\apps\web"
if (-not (Test-Path node_modules)) { npm install }
npx vite --port 5173 --open
Pop-Location
