# book-finder launcher for Windows (native, no WSL needed).
# Mirrors run.sh: creates the venv on first run, keeps dependencies current
# after a git pull, checks the Python version, detects port conflicts,
# then serves the app.
#
# Usage:  powershell -ExecutionPolicy Bypass -File .\run.ps1
#   (-ExecutionPolicy Bypass also covers files from a ZIP download, which
#    arrive marked as coming from the internet.)
# Requires: Python 3.10-3.13, via the py launcher or on PATH.

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Find-Python {
    # Prefer the py launcher's versioned interpreters (newest first), then
    # whatever "python" resolves to on PATH.
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($v in @("3.12", "3.11", "3.10")) {
            $p = & py -$v -c "import sys, os; print(os.path.realpath(sys.executable))" 2>$null
            if ($LASTEXITCODE -eq 0 -and $p) { return ($p | Out-String).Trim() }
        }
    }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

function Test-PythonVersion {
    param([string]$Py)
    $ver = & $Py -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $ver) {
        Write-Host "Cannot run $Py - cannot determine its Python version."
        return $false
    }
    $ver = ($ver | Out-String).Trim()
    $parts = $ver.Split(".")
    $major = [int]$parts[0]
    $minor = [int]$parts[1]
    if ($major -lt 3 -or ($major -eq 3 -and $minor -lt 10)) {
        Write-Host "Python 3.10-3.13 required (found $ver). Install one from python.org"
        Write-Host "(tick 'Add to PATH'), then re-run."
        return $false
    }
    return $true
}

function Get-FileMd5 {
    param([string]$Path)
    # .NET MD5 directly: the Get-FileHash cmdlet (Microsoft.PowerShell.Utility)
    # was not available in every launch context - observed missing in a
    # Start-Process'ed Windows PowerShell session on a CI runner. Core .NET
    # types load everywhere, in every PowerShell edition.
    $md5 = [System.Security.Cryptography.MD5]::Create()
    try {
        $bytes = [System.IO.File]::ReadAllBytes((Resolve-Path $Path).ProviderPath)
        return ([BitConverter]::ToString($md5.ComputeHash($bytes)) -replace '-', '').ToLower()
    } finally {
        $md5.Dispose()
    }
}

function Test-PortListening {
    param([int]$Port)
    # System.Net.Sockets for the same reason as Get-FileMd5: no module
    # auto-load dependency in the port-conflict check
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $iar = $client.BeginConnect("127.0.0.1", $Port, $null, $null)
        if ($iar.AsyncWaitHandle.WaitOne(2000)) {
            try { $client.EndConnect($iar); return $true } catch { return $false }
        }
        return $false
    } finally {
        $client.Close()
    }
}

function Get-UrlBody {
    param([string]$Url)
    # System.Net.Http.HttpClient - core .NET, see Test-PortListening
    $http = New-Object System.Net.Http.HttpClient
    $http.Timeout = [TimeSpan]::FromSeconds(2)
    try { return $http.GetStringAsync($Url).GetAwaiter().GetResult() }
    catch { return $null }
    finally { $http.Dispose() }
}

$VenvPy = ".\.venv\Scripts\python.exe"

if (-not (Test-Path ".venv")) {
    $PY = Find-Python
    if (-not $PY) {
        Write-Host "No Python found. Install Python 3.10-3.13 from python.org"
        Write-Host "(tick 'Add to PATH'), then re-run."
        exit 1
    }
    if (-not (Test-PythonVersion $PY)) { exit 1 }
    Write-Host "Creating virtualenv with $PY ..."
    & $PY -m venv .venv
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $VenvPy -m pip install --upgrade pip -q
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $VenvPy -m pip install -q -r requirements.txt
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    # stamp the fingerprint so the check below doesn't reinstall right away
    Get-FileMd5 "requirements.txt" | Set-Content ".venv\requirements.hash" -NoNewline
} else {
    if (-not (Test-Path $VenvPy)) {
        Write-Host ".venv exists but has no Scripts\python.exe - delete .venv and re-run."
        exit 1
    }
    # the venv interpreter is what actually runs the app - re-check it every
    # start (a .venv created by an older run.ps1 could hold a bad Python)
    if (-not (Test-PythonVersion $VenvPy)) { exit 1 }
}

# A git pull that changed requirements.txt was silently ignored on an existing
# .venv - the app then crashed on the missing import and the fix was to
# manually delete .venv, which users don't know about.
$REQ_HASH = Get-FileMd5 "requirements.txt"
$STORED_HASH = ""
if (Test-Path ".venv\requirements.hash") {
    $STORED_HASH = [System.IO.File]::ReadAllText(
        (Resolve-Path ".venv\requirements.hash").ProviderPath).Trim()
}
if ($REQ_HASH -ne $STORED_HASH) {
    Write-Host "Requirements changed - updating dependencies..."
    & $VenvPy -m pip install -q -r requirements.txt
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $REQ_HASH | Set-Content ".venv\requirements.hash" -NoNewline
}

if (-not (Test-Path "config.yaml")) {
    Copy-Item "config.example.yaml" "config.yaml"
    Write-Host "Created config.yaml - set books_dir to your library path, then re-run .\run.ps1"
    exit 1
}

$PORT = (& $VenvPy -c "from app.config import PORT; print(PORT)").Trim()
$BindHost = (& $VenvPy -c "from app.config import HOST; print(HOST)").Trim()

# A stale instance (or a squatter) on the port used to surface as a raw
# "[Errno 10048] Address already in use" with no recovery path; detect it
# first and only call it book-finder when /api/status actually answers.
if (Test-PortListening $PORT) {
    $body = Get-UrlBody "http://127.0.0.1:$PORT/api/status"
    if ($body -and $body -match '"books_dir"') {
        Write-Host "book-finder is already running on port $PORT - open http://${BindHost}:$PORT"
    } else {
        Write-Host "Port $PORT is in use by another program."
        Write-Host "To use a different port, set 'port' in config.yaml (or the PORT env var)."
    }
    exit 1
}

Write-Host "-> http://${BindHost}:$PORT"
& $VenvPy -m uvicorn app.main:app --host $BindHost --port $PORT
exit $LASTEXITCODE