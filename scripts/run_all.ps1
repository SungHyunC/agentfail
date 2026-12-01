<#
.SYNOPSIS
    Full study on the real corpora, step by step (Windows). Every step is resumable:
    re-running skips finished ingestion shards and overwrites only what it recomputes.

.EXAMPLE
    . .\scripts\env.ps1
    $env:AGENTFAIL_CONFIG = (Resolve-Path configs\workstation.yaml).Path   # large machine (optional)
    .\scripts\run_all.ps1                       # everything
    .\scripts\run_all.ps1 -Datasets labeled     # only the three labeled corpora (faster first pass)
#>
param(
    [string[]]$Datasets = @('all'),
    [string]$Master = '',          # e.g. 'local[8]'; default: spark.master from the config
    [switch]$SkipPerf
)
$ErrorActionPreference = 'Stop'
$MasterArgs = @()
if ($Master) { $MasterArgs = @('--master', $Master) }

function Invoke-Step([string]$Name, [string[]]$CliArgs) {
    Write-Host "`n==== $Name ====" -ForegroundColor Cyan
    $t0 = Get-Date
    & python -m agentfail @MasterArgs @CliArgs
    if ($LASTEXITCODE -ne 0) { throw "step '$Name' failed (exit $LASTEXITCODE)" }
    Write-Host ("==== {0} done in {1:n1} min ====" -f $Name, ((Get-Date) - $t0).TotalMinutes) -ForegroundColor Cyan
}

Invoke-Step 'survey'   @('survey')
Invoke-Step 'ingest'   (@('ingest', '--datasets') + $Datasets)       # ~23 GB download, one shard at a time
Invoke-Step 'etl'      (@('etl', '--datasets') + $Datasets)
Invoke-Step 'features' (@('features', '--datasets') + $Datasets)
Invoke-Step 'train'    @('train')
Invoke-Step 'transfer' @('transfer')
Invoke-Step 'monitor'  @('monitor')
Invoke-Step 'restart'  @('restart')
Invoke-Step 'learning-curve' @('learning-curve')
Invoke-Step 'signals'  @('signals')
Invoke-Step 'issues'   @('issues')
Invoke-Step 'savings-check' @('savings-check')
Invoke-Step 'preflight' @('preflight')
Invoke-Step 'export'   @('export-hdf5')
Invoke-Step 'mast'     @('mast')
if (-not $SkipPerf) { Invoke-Step 'perf' @('perf', 'all') }
Invoke-Step 'plots'    @('plots')
