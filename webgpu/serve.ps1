# Serve the pure-WebGPU tester statically on http://localhost:8020/
# Usage: powershell -ExecutionPolicy Bypass -File .\serve.ps1 [-NoBrowser]
param([switch]$NoBrowser)

$Root = $PSScriptRoot
if (-not $Root) { $Root = (Get-Location).Path }

$Python = $env:PYTHON_EXE
if (-not $Python -or -not (Test-Path $Python)) {
    $venvPy = 'C:\Users\User\AppData\Local\Temp\opencode\pypi-venv2\Scripts\python.exe'
    if (Test-Path $venvPy) { $Python = $venvPy }
    else {
        $cmd = Get-Command python -ErrorAction SilentlyContinue
        if ($cmd) { $Python = $cmd.Source }
    }
}
if (-not $Python) {
    $cmd = Get-Command python3 -ErrorAction SilentlyContinue
    if ($cmd) { $Python = $cmd.Source }
}
if (-not $Python) { Write-Error 'python not found. Set PYTHON_EXE.'; exit 1 }

Write-Host "Serving $Root on http://localhost:8020/ (Ctrl+C to stop)"
if (-not $NoBrowser) { Start-Process 'http://localhost:8020/' }
& $Python -m http.server 8020 --directory $Root
