# Novelty tests (2026-10-31). Resumable: finished runs are skipped.
#   Lane 1: gating feasibility (delta 0.5 and 1.0, all 24 patients), then
#           4-channel CNN on Busia's 9 patients, seed 0, saving per-window outputs.
#   Lane 2: 18-channel CNN, all 24 patients, seed 0, saving per-window outputs
#           (the same runs as baseline_all_<p>_seed0; folds.csv must match them exactly).
#   pwsh -File run_novelty_tests.ps1 -Lane 1    (and -Lane 2 in a second process)
# Log: ../results/logs/novelty_lane<N>.log
param([Parameter(Mandatory)][ValidateSet(1, 2)][int]$Lane)
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
$py = '..\.venv\Scripts\python.exe'
$log = "..\results\logs\novelty_lane$Lane.log"
New-Item -ItemType Directory -Force ..\results\logs | Out-Null
$all = 1..24 | ForEach-Object { 'chb{0:D2}' -f $_ }
$busia = 'chb01', 'chb02', 'chb03', 'chb05', 'chb07', 'chb08', 'chb09', 'chb10', 'chb11'
$temporal = 'F7-T7', 'T7-P7', 'F8-T8', 'T8-P8'

function Log($msg) { Add-Content -Path $log -Value $msg }

function Run($name, [string[]]$cmd) {
    if (Test-Path "..\results\$name\summary.json") { Log "--- skip $name (done)"; return }
    if (Test-Path "..\results\$name") { Remove-Item -Recurse -Force "..\results\$name" }
    Log "=== $name $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    & $py -u @cmd --run-name $name 2>&1 | ForEach-Object { Add-Content -Path $log -Value "$_" }
    if ($LASTEXITCODE -ne 0) { Log "!!! $name exited $LASTEXITCODE" }
}

Log "=== start lane $Lane $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
if ($Lane -eq 1) {
    Run 'gate_d05' @('gate_feasibility.py', '--delta', '0.5')
    Run 'gate_d10' @('gate_feasibility.py', '--delta', '1.0')
    foreach ($p in $busia) {
        Run "cnnp4_${p}_seed0" (@('train_baseline.py', '--patient', $p, '--seed', '0', '--threads', '4',
                                  '--save-probs', '--channels') + $temporal)
    }
} else {
    foreach ($p in $all) {
        Run "cnnp_${p}_seed0" @('train_baseline.py', '--patient', $p, '--seed', '0', '--threads', '4', '--save-probs')
    }
}
Log "=== lane $Lane done $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
