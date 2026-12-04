$ErrorActionPreference = "Stop"
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$outDir = Join-Path $env:TEMP ("Dragon-Diagnostics-" + $stamp)
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$report = Join-Path $outDir "system-report.txt"
"Dragon Beta Diagnostic Report" | Set-Content $report
"Generated UTC: $([DateTime]::UtcNow.ToString('o'))" | Add-Content $report
Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,OSArchitecture,BuildNumber | Format-List | Out-String | Add-Content $report
Get-CimInstance Win32_ComputerSystem | Select-Object Manufacturer,Model,TotalPhysicalMemory,NumberOfLogicalProcessors | Format-List | Out-String | Add-Content $report
foreach ($tool in @(@("rustc","--version"),@("cargo","--version"),@("git","--version"))) {
  $output = & $tool[0] $tool[1] 2>&1
  "$($tool[0]): $output" | Add-Content $report
}
if (Test-Path (Join-Path $PSScriptRoot ".git")) { git -C $PSScriptRoot status --short --branch 2>&1 | Add-Content $report }
Select-String -Path (Join-Path $PSScriptRoot "Cargo.toml") -Pattern '^name\s*=|^version\s*=' | ForEach-Object { $_.Line } | Add-Content $report
$logDir = Join-Path $env:LOCALAPPDATA "Dragon\logs"
if (Test-Path $logDir) {
  $dest = Join-Path $outDir "logs"
  New-Item -ItemType Directory -Force -Path $dest | Out-Null
  Get-ChildItem $logDir -File | Where-Object { $_.Name -match '^dragon|^crash-' } | ForEach-Object { Copy-Item $_.FullName $dest -Force }
}
Write-Host "Databases, identity files, and configuration are excluded."
Write-Host "Logs may contain private text. Review before sharing."
$choice = Read-Host "Include available logs/crash reports? [Y/N]"
if ($choice -notmatch '^(Y|y)$') { Remove-Item (Join-Path $outDir "logs") -Recurse -Force -ErrorAction SilentlyContinue }
$zip = Join-Path ([Environment]::GetFolderPath("Desktop")) ("Dragon-Diagnostics-" + $stamp + ".zip")
Compress-Archive -Path (Join-Path $outDir "*") -DestinationPath $zip -Force
Write-Host "Created: $zip" -ForegroundColor Green
