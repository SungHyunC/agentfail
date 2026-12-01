# Activates the toolchain installed by setup_windows.ps1 for the current shell only.
# Usage (note the leading dot):   . .\scripts\env.ps1
param([string]$Root = (Join-Path $env:USERPROFILE '.agentfail'))

$RepoRoot = Split-Path -Parent $PSScriptRoot
$jdk = Get-ChildItem -Path $Root -Directory -Filter 'jdk-*' -ErrorAction SilentlyContinue | Select-Object -First 1
if ($null -eq $jdk) { throw "No JDK under $Root - run scripts\setup_windows.ps1 first." }

$env:JAVA_HOME = $jdk.FullName
$env:PYSPARK_PYTHON = Join-Path $Root 'venv\Scripts\python.exe'
$env:PYSPARK_DRIVER_PYTHON = $env:PYSPARK_PYTHON
$env:PYTHONPATH = $RepoRoot
$env:PYTHONUTF8 = '1'   # UTF-8 console/file I/O (avoids mojibake on Korean Windows code pages)
$env:PYTHONUNBUFFERED = '1'   # progress lines appear immediately, also when output is redirected
$env:UV_CACHE_DIR = Join-Path $Root 'uv-cache'
$env:PATH = (Join-Path $Root 'venv\Scripts') + ';' + (Join-Path $env:JAVA_HOME 'bin') + ';' + (Join-Path $Root 'bin') + ';' + $env:PATH

# GPU policy for this machine: only the second GPU (nvidia-smi index 1) may be used.
# PCI_BUS_ID makes CUDA number devices like nvidia-smi does.
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '1'

Write-Host "agentfail env: python=$env:PYSPARK_PYTHON"
Write-Host "               JAVA_HOME=$env:JAVA_HOME"
