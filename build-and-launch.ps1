$ErrorActionPreference = "Stop"
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) { throw "Cargo was not found. Install Rust using rustup." }
Write-Host "Building Dragon in release mode..." -ForegroundColor Cyan
cargo build --release
if ($LASTEXITCODE -ne 0) { throw "Dragon build failed. See compiler output above." }
$exe = Join-Path $PSScriptRoot "target\release\dragon.exe"
if (-not (Test-Path $exe)) { throw "Build succeeded but dragon.exe was not found: $exe" }
$marker = Join-Path (Split-Path $exe) "portable"
$answer = Read-Host "Enable portable mode (store data beside executable)? [Y/N]"
if ($answer -match "^(Y|y)") { New-Item -ItemType File -Path $marker -Force | Out-Null }
elseif (Test-Path $marker) { Remove-Item $marker -Force }
Start-Process -FilePath $exe -WorkingDirectory (Split-Path $exe)
