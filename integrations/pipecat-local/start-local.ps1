# One-command local start for the Kuih Pipecat cascade tester.
#
#   powershell -ExecutionPolicy Bypass -File .\start-local.ps1
#
# Starts llama.cpp (Qwen2.5-1.5B default, if found) on 8080 and the tester server
# (fe_server) on 8001 as detached processes, waits until both answer, then
# opens http://127.0.0.1:8001/ in your browser.
#
# Stop everything:  .\start-local.ps1 -Stop
# No browser:       .\start-local.ps1 -NoBrowser
#
# Overrides (environment variables):
#   PYTHON_EXE   python used for fe_server (default: known venv, else PATH python)
#   LLAMA_EXE    llama-server.exe path (default: known temp install, else PATH)
#   LLM_GGUF     GGUF file to serve (default: temp Qwen, else models\llm\*.gguf)
#   LLM_ALIAS    model alias to serve (derived from the GGUF filename; default qwen2.5-1.5b-instruct)
param(
    [switch]$Stop,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Continue'

function Stop-Port([int]$Port) {
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($conn) {
        Stop-Process -Id $conn.OwningProcess -Force
        Write-Host "Stopped port $Port (pid $($conn.OwningProcess))"
    }
}

if ($Stop) {
    Stop-Port 8001
    Stop-Port 8080
    exit 0
}

$Root = $PSScriptRoot
if (-not $Root) { $Root = (Get-Location).Path }

Stop-Port 8001
Stop-Port 8080
Start-Sleep -Seconds 2

# --- locate python ---
$Python = $env:PYTHON_EXE
if (-not $Python -or -not (Test-Path $Python)) {
    $venvPy = 'C:\Users\User\AppData\Local\Temp\opencode\pypi-venv2\Scripts\python.exe'
    if (Test-Path $venvPy) { $Python = $venvPy }
    else {
        $cmd = Get-Command python -ErrorAction SilentlyContinue
        if ($cmd) { $Python = $cmd.Source }
    }
}
if (-not $Python) { Write-Host 'ERROR: python not found. Set PYTHON_EXE.'; exit 1 }

# --- locate llama.cpp + GGUF (optional: Friendly provider works without) ---
$Llama = $env:LLAMA_EXE
if (-not $Llama -or -not (Test-Path $Llama)) {
    $known = 'C:\Users\User\AppData\Local\Temp\opencode\llama-cpp\llama-server.exe'
    if (Test-Path $known) { $Llama = $known }
    else {
        $cmd = Get-Command llama-server -ErrorAction SilentlyContinue
        if ($cmd) { $Llama = $cmd.Source }
    }
}
$Gguf = $env:LLM_GGUF
if (-not $Gguf -or -not (Test-Path $Gguf)) {
    $candidates = @(
        (Join-Path $Root 'models\llm\qwen2.5-1.5b-instruct-q4_k_m.gguf'),
        'C:\Users\User\AppData\Local\Temp\opencode\models\qwen15\qwen2.5-1.5b-instruct-q4_k_m.gguf',
        'C:\Users\User\AppData\Local\Temp\opencode\models\qwen\qwen2.5-0.5b-instruct-q4_k_m.gguf'
    )
    foreach ($cand in $candidates) {
        if (Test-Path $cand) { $Gguf = $cand; break }
    }
    if (-not $Gguf) {
        $local = Get-ChildItem (Join-Path $Root 'models\llm\*.gguf') -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($local) { $Gguf = $local.FullName }
    }
}
$Alias = $env:LLM_ALIAS
if (-not $Alias) {
    $Alias = 'qwen2.5-1.5b-instruct'
    if ($Gguf) {
        $fn = [System.IO.Path]::GetFileName($Gguf).ToLowerInvariant()
        if ($fn -match '1\.5b') { $Alias = 'qwen2.5-1.5b-instruct' }
        elseif ($fn -match '0\.6b') { $Alias = 'qwen3-0.6b' }
        elseif ($fn -match 'gemma-4') { $Alias = 'gemma-4-e2b-it' }
        elseif ($fn -match 'gemma-3-1b') { $Alias = 'gemma-3-1b-it' }
        elseif ($fn -match 'gemma-3-270') { $Alias = 'gemma-3-270m-it' }
        elseif ($fn -match '0\.5b') { $Alias = 'qwen2.5-0.5b-instruct' }
    }
}

if ($Llama -and $Gguf) {
    Write-Host "Starting llama.cpp: $Gguf (alias $Alias) on 8080"
    Start-Process -FilePath $Llama -WindowStyle Hidden -ArgumentList @(
        '-m', $Gguf, '--host', '127.0.0.1', '--port', '8080', '--alias', $Alias, '-c', '2048'
    ) -RedirectStandardOutput "$env:TEMP\kuih-llama.out.log" -RedirectStandardError "$env:TEMP\kuih-llama.err.log"
    $deadline = (Get-Date).AddSeconds(30)
    $ok = $false
    while ((Get-Date) -lt $deadline) {
        try {
            $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/models' -TimeoutSec 3
            if ($r.data) { $ok = $true; break }
        } catch {}
        Start-Sleep -Seconds 2
    }
    if ($ok) { Write-Host 'llama.cpp ready on http://127.0.0.1:8080/v1' }
    else { Write-Warning 'llama.cpp did not answer in 30s (see %TEMP%\kuih-llama.err.log). Friendly provider still works.' }
} else {
    Write-Host 'llama.cpp/GGUF not found: starting tester only (use Friendly provider, or serve an LLM yourself on 8080).'
}

# --- start tester server ---
$env:PYTHONIOENCODING = 'utf-8'
Write-Host "Starting tester server (fe_server) on 8001 with $Python"
Start-Process -FilePath $Python -WindowStyle Hidden -WorkingDirectory $Root -ArgumentList @(
    '-m', 'uvicorn', 'fe_server:app', '--host', '127.0.0.1', '--port', '8001'
) -RedirectStandardOutput "$env:TEMP\kuih-fe.out.log" -RedirectStandardError "$env:TEMP\kuih-fe.err.log"

$deadline = (Get-Date).AddSeconds(30)
$ok = $false
while ((Get-Date) -lt $deadline) {
    try {
        $h = Invoke-RestMethod -Uri 'http://127.0.0.1:8001/health' -TimeoutSec 3
        if ($h.status -eq 'ok') { $ok = $true; break }
    } catch {}
    Start-Sleep -Seconds 2
}

if ($ok) {
    Write-Host ''
    Write-Host 'READY: http://127.0.0.1:8001/  (click the kuih or Start live conversation)'
    Write-Host 'Stop anytime:  .\start-local.ps1 -Stop'
    if (-not $NoBrowser) { Start-Process 'http://127.0.0.1:8001/' }
} else {
    Write-Error 'Tester server did not answer in 30s. Check %TEMP%\kuih-fe.err.log'
    exit 1
}
