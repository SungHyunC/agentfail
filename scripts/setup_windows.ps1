<#
.SYNOPSIS
    Self-contained Windows toolchain for the agentfail pipeline.

.DESCRIPTION
    Installs uv, the official signed CPython build, Eclipse Temurin JDK and the Python dependencies into one
    folder (default: %USERPROFILE%\.agentfail). Needs no admin rights and changes
    neither PATH nor the registry. Every download is SHA-256 verified. Re-running
    is safe: finished steps are skipped.

    The default deliberately avoids AppData: packaged (MSIX) apps, such as some
    terminals and IDE hosts, silently redirect AppData writes to a private
    folder, which breaks uv's directory links and hides the toolchain from
    other shells.

    It also compiles tools\winfs\WinLocalFileSystem.java into a small jar inside
    pyspark/jars so Spark can write files on Windows without winutils.exe.

    Afterwards, dot-source scripts\env.ps1 in every new shell:
        . .\scripts\env.ps1
#>
[CmdletBinding()]
param(
    [string]$Root = (Join-Path $env:USERPROFILE '.agentfail'),
    [string]$PythonVersion = '3.12',
    [int]$JavaVersion = 17
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$RepoRoot = Split-Path -Parent $PSScriptRoot
$BinDir = Join-Path $Root 'bin'
$DownloadDir = Join-Path $Root 'downloads'
New-Item -ItemType Directory -Force -Path $BinDir, $DownloadDir | Out-Null

function Invoke-VerifiedDownload {
    param([string]$Url, [string]$OutFile, [string]$Sha256)
    if (-not (Test-Path $OutFile)) {
        Write-Host "  downloading $Url"
        & curl.exe -fsSL --retry 3 -o $OutFile $Url
        if ($LASTEXITCODE -ne 0) { throw "download failed: $Url" }
    }
    $actual = (Get-FileHash -Algorithm SHA256 -Path $OutFile).Hash.ToLower()
    if ($actual -ne $Sha256.ToLower()) {
        Remove-Item -Force $OutFile
        throw "SHA-256 mismatch for $OutFile (expected $Sha256, got $actual)"
    }
    Write-Host "  verified $([IO.Path]::GetFileName($OutFile)) (sha256 $actual)"
}

# ------------------------------------------------------------------ 1. uv
$Uv = Join-Path $BinDir 'uv.exe'
if (-not (Test-Path $Uv)) {
    Write-Host '[1/6] uv'
    $asset = 'uv-x86_64-pc-windows-msvc.zip'
    $base = 'https://github.com/astral-sh/uv/releases/latest/download'
    $sha = ((& curl.exe -fsSL "$base/$asset.sha256") -split '\s+')[0]
    $zip = Join-Path $DownloadDir $asset
    Invoke-VerifiedDownload -Url "$base/$asset" -OutFile $zip -Sha256 $sha
    & tar.exe -xf $zip -C $BinDir
    if (-not (Test-Path $Uv)) { throw "uv.exe not found after extracting $zip" }
} else { Write-Host '[1/6] uv: already installed' }

# ------------------------------------------------------------------ 2. JDK
$JdkDir = Join-Path $Root "jdk-$JavaVersion"
if (-not (Test-Path (Join-Path $JdkDir 'bin\java.exe'))) {
    Write-Host "[2/6] Eclipse Temurin JDK $JavaVersion"
    $api = "https://api.adoptium.net/v3/assets/latest/$JavaVersion/hotspot?os=windows&architecture=x64&image_type=jdk&vendor=eclipse"
    $pkg = (Invoke-RestMethod -Uri $api)[0].binary.package
    $zip = Join-Path $DownloadDir $pkg.name
    Invoke-VerifiedDownload -Url $pkg.link -OutFile $zip -Sha256 $pkg.checksum
    $tmp = Join-Path $Root 'jdk-unpack'
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
    New-Item -ItemType Directory -Path $tmp | Out-Null
    & tar.exe -xf $zip -C $tmp
    $inner = Get-ChildItem -Path $tmp -Directory | Select-Object -First 1
    Move-Item -Path $inner.FullName -Destination $JdkDir
    Remove-Item -Recurse -Force $tmp
} else { Write-Host '[2/6] JDK: already installed' }

# ------------------------------------------------------------------ 3. Python + venv
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Root 'python'
$env:UV_CACHE_DIR = Join-Path $Root 'uv-cache'
# The official CPython build on nuget.org (published by the Python Software Foundation)
# ships Authenticode-signed python.exe and venv launcher. Windows Smart App Control trusts
# signed binaries by signature; unsigned builds are judged by cloud reputation and are
# sometimes refused (os error 4551) - fatal when Spark launches Python workers.
$PyHome = Join-Path $Root "python-$PythonVersion"
$BasePy = Join-Path $PyHome 'tools\python.exe'
if (-not (Test-Path $BasePy)) {
    Write-Host "[3/6] Python $PythonVersion (official signed build from nuget.org)"
    $versions = (Invoke-RestMethod 'https://api.nuget.org/v3-flatcontainer/python/index.json').versions
    $ver = $versions | Where-Object { $_ -match ('^' + [regex]::Escape($PythonVersion) + '\.\d+$') } |
        Sort-Object { [version]$_ } | Select-Object -Last 1
    if (-not $ver) { throw "no NuGet python package for $PythonVersion" }
    $catalog = Invoke-RestMethod (Invoke-RestMethod "https://api.nuget.org/v3/registration5-semver1/python/$ver.json").catalogEntry
    $pkg = Join-Path $DownloadDir "python.$ver.nupkg"
    if (-not (Test-Path $pkg)) {
        Write-Host "  downloading python.$ver.nupkg"
        & curl.exe -fsSL --retry 3 -o $pkg "https://api.nuget.org/v3-flatcontainer/python/$ver/python.$ver.nupkg"
        if ($LASTEXITCODE -ne 0) { throw 'download failed' }
    }
    $hex = (Get-FileHash -Algorithm SHA512 -Path $pkg).Hash
    $bytes = New-Object byte[] ($hex.Length / 2)
    for ($i = 0; $i -lt $bytes.Length; $i++) { $bytes[$i] = [Convert]::ToByte($hex.Substring(2 * $i, 2), 16) }
    if ([Convert]::ToBase64String($bytes) -ne $catalog.packageHash) {
        Remove-Item -Force $pkg
        throw "SHA-512 mismatch for python.$ver.nupkg"
    }
    Write-Host "  verified python.$ver.nupkg (sha512 matches the NuGet catalog)"
    New-Item -ItemType Directory -Force -Path $PyHome | Out-Null
    & tar.exe -xf $pkg -C $PyHome
    $sig = Get-AuthenticodeSignature $BasePy
    Write-Host "  python.exe signature: $($sig.Status) ($($sig.SignerCertificate.Subject))"
} else { Write-Host "[3/6] Python $PythonVersion`: already installed" }

$Venv = Join-Path $Root 'venv'
$Py = Join-Path $Venv 'Scripts\python.exe'
$VenvCfg = Join-Path $Venv 'pyvenv.cfg'
$recreate = -not (Test-Path $Py)
if (-not $recreate) {
    $venvHome = ((Get-Content $VenvCfg | Where-Object { $_ -match '^home\s*=' }) -replace '^home\s*=\s*', '').Trim()
    $recreate = $venvHome -ne (Split-Path $BasePy)      # venv built on another interpreter
}
if ($recreate) {
    Write-Host '  creating venv (python -m venv: signed launcher)'
    if (Test-Path $Venv) { Remove-Item -Recurse -Force $Venv }
    & $BasePy -m venv --without-pip $Venv
    if ($LASTEXITCODE -ne 0) { throw 'venv creation failed' }
}

# ------------------------------------------------------------------ 4. Python packages
Write-Host '[4/6] Python packages'
# pyspark is published only as an sdist. Build it with the venv's own interpreter
# (--no-build-isolation): Windows Smart App Control may block the fresh launcher
# executables that uv creates for throwaway build environments.
& $Uv pip install --python $Py setuptools wheel
if ($LASTEXITCODE -ne 0) { throw 'uv pip install (build tools) failed' }
& $Uv pip install --python $Py --no-build-isolation -r (Join-Path $RepoRoot 'requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'uv pip install failed' }

# ------------------------------------------------------------------ 5. winutils-free filesystem shim
Write-Host '[5/6] Windows local-filesystem shim (replaces winutils.exe)'
$SparkJars = (& $Py -c "import os, pyspark; print(os.path.join(os.path.dirname(pyspark.__file__), 'jars'))").Trim()
$Src = Join-Path $RepoRoot 'tools\winfs\WinLocalFileSystem.java'
$Build = Join-Path $Root 'winfs-build'
if (Test-Path $Build) { Remove-Item -Recurse -Force $Build }
New-Item -ItemType Directory -Path $Build | Out-Null
& (Join-Path $JdkDir 'bin\javac.exe') --release 17 -nowarn -cp "$SparkJars\*" -d $Build $Src
if ($LASTEXITCODE -ne 0) { throw 'javac failed' }
& (Join-Path $JdkDir 'bin\jar.exe') --create --file (Join-Path $SparkJars 'agentfail-winfs.jar') -C $Build .
if ($LASTEXITCODE -ne 0) { throw 'jar failed' }

# ------------------------------------------------------------------ 6. Smart App Control warm-up
# First loads of new unsigned DLLs may be refused while their reputation check is
# pending; load each native library once now so later imports do not fail.
Write-Host '[6/6] Pre-loading native libraries (Smart App Control warm-up)'
& $Py (Join-Path $RepoRoot 'tools\windows\warm_dlls.py')
if ($LASTEXITCODE -ne 0) { Write-Warning 'Some libraries were still refused; re-run: python tools\windows\warm_dlls.py' }

Write-Host ''
Write-Host "Toolchain ready in $Root"
Write-Host 'In every new shell run:  . .\scripts\env.ps1'
