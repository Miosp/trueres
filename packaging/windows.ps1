# Builds the Windows zip from already built release binaries.
# Usage: packaging/windows.ps1 <release-bin-dir> <out-dir>
param([string]$BinDir, [string]$OutDir)
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$version = (& bash "$PSScriptRoot/version.sh").Trim()
$name = "trures-$version-windows-x86_64"
$stage = Join-Path ([System.IO.Path]::GetTempPath()) $name
Remove-Item -Recurse -Force $stage -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $stage, $OutDir | Out-Null

Copy-Item "$BinDir/trures-gui.exe", "$BinDir/trures.exe" $stage
Copy-Item "$root/LICENSE-MIT", "$root/LICENSE-APACHE", "$root/README.md" $stage
Compress-Archive -Path $stage -DestinationPath "$OutDir/$name.zip" -Force
