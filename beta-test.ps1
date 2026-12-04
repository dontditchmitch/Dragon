$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$backupRoot = Join-Path $PSScriptRoot "test-backups"
New-Item -ItemType Directory -Force -Path $backupRoot | Out-Null
if ($env:LOCALAPPDATA) {
  $data = Join-Path $env:LOCALAPPDATA "Dragon"
  if (Test-Path $data) { Copy-Item $data (Join-Path $backupRoot "pretest-$stamp-Dragon") -Recurse -Force }
}
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) { throw "Cargo not found. Install stable Rust from https://www.rust-lang.org/tools/install" }
cargo check --all-targets
if ($LASTEXITCODE -ne 0) { throw "cargo check failed; Dragon was not launched." }
cargo test --all-targets
if ($LASTEXITCODE -ne 0) { throw "cargo test failed; Dragon was not launched." }
cargo build --release
if ($LASTEXITCODE -ne 0) { throw "Release build failed; Dragon was not launched." }
$exe = Join-Path $PSScriptRoot "target\release\dragon.exe"
if (-not (Test-Path $exe)) { throw "Executable not found: $exe" }
Start-Process -FilePath $exe -WorkingDirectory (Split-Path $exe)
Write-Host "Dragon launched. Backup folder: $backupRoot" -ForegroundColor Green
