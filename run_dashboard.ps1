$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $root

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Python environment not found at $python"
}

$frontend = Join-Path $root "frontend"
if (-not (Test-Path -LiteralPath (Join-Path $frontend "node_modules"))) {
    npm --prefix $frontend install
}

npm --prefix $frontend run build
if ($LASTEXITCODE -ne 0) {
    throw "Frontend build failed."
}

$url = "http://127.0.0.1:8000"

Start-Job -ScriptBlock {
    param($target)
    for ($attempt = 0; $attempt -lt 120; $attempt++) {
        try {
            Invoke-WebRequest -UseBasicParsing -Uri "$target/api/videos" -TimeoutSec 1 | Out-Null
            Start-Process -FilePath $target
            return
        }
        catch {
            Start-Sleep -Milliseconds 500
        }
    }
} -ArgumentList $url | Out-Null

Write-Host ""
Write-Host "PPE Guard is starting at $url"
Write-Host "The dashboard will open automatically when the server is ready."
Write-Host "Press Ctrl+C to stop."
Write-Host ""

& $python -m backend.server
