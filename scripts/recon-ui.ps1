# recon-ui.ps1 - thin one-click launcher for the local recon web UI (127.0.0.1 only).
# Usage: recon-ui.ps1 [-Port 8765] [-NoOpen]
param(
    [int]$Port = 8765,
    [switch]$NoOpen
)

$ErrorActionPreference = "Stop"
$recon = Get-Command recon -ErrorAction SilentlyContinue
if (-not $recon) {
    Write-Error ("recon is not installed on PATH. Install it first with: " +
        "pip install -e C:\PR\pottery-photogrammetry")
    exit 1
}

$reconArgs = @("ui", "--port", "$Port")
if ($NoOpen) { $reconArgs += "--no-open" }

try {
    & $recon.Source @reconArgs
    exit $LASTEXITCODE
}
catch {
    Write-Error ("Failed to launch recon ui: " + $_.Exception.Message)
    exit 1
}
