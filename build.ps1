# Builds dist\NeuralTelemetry: a folder that runs on a PC without Python or .NET.
# Needs the .NET 9 SDK (or newer) and: pip install -r backend\requirements-dev.txt
param([string]$Version = '1.0.0-beta.2')
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$out = 'dist\NeuralTelemetry'
if (Test-Path $out) { Remove-Item $out -Recurse -Force }

python -m PyInstaller --noconfirm --clean --onefile --noconsole --name NeuralTelemetryServer `
    --paths backend --icon "$PSScriptRoot\app\app.ico" --distpath $out --workpath build --specpath build backend\server.py
if ($LASTEXITCODE) { throw 'PyInstaller failed' }

dotnet publish app -c Release -r win-x64 --self-contained -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true `
    -p:EnableCompressionInSingleFile=true -p:DebugType=none -p:Version=$Version -o $out --nologo
if ($LASTEXITCODE) { throw 'dotnet publish failed' }

Copy-Item LICENSE, README.md $out
Compress-Archive $out "dist\NeuralTelemetry-$Version-win-x64.zip" -Force
