# Main SNN configuration (h128 + delta 1.0) on all 24 patients, with the activity gate
# evaluated at q0 and q1 and per-window outputs saved. Resumable: finished runs are skipped.
#   pwsh -File run_snn_main.ps1 -Seed 0
# Log: ../results/logs/snn_main_seed<S>.log
param([int]$Seed = 0)
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
# All SNN training moved to the lab GPU PC (2026-11-03): the laptop queue skips new seeds when this marker exists.
if (Test-Path ..\results\logs\SNN_ON_LAB_GPU) { Write-Output 'SNN_ON_LAB_GPU marker found: skipping'; exit 0 }
$py = '..\.venv\Scripts\python.exe'
$log = "..\results\logs\snn_main_seed$Seed.log"
New-Item -ItemType Directory -Force ..\results\logs | Out-Null

function Log($msg) { Add-Content -Path $log -Value $msg }

Log "=== start seed $Seed $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
foreach ($p in (1..24 | ForEach-Object { 'chb{0:D2}' -f $_ })) {
    $name = "snnm_${p}_seed$Seed"
    if (Test-Path "..\results\$name\summary.json") { Log "--- skip $name (done)"; continue }
    if (Test-Path "..\results\$name") { Remove-Item -Recurse -Force "..\results\$name" }
    Log "=== $name $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    & $py -u train_snn.py --patient $p --seed $Seed --delta 1.0 --hidden 128 64 --gate-qs 0 1 --save-probs `
        --run-name $name 2>&1 | ForEach-Object { Add-Content -Path $log -Value "$_" }
    if ($LASTEXITCODE -ne 0) { Log "!!! $name exited $LASTEXITCODE" }
}
Log "=== seed $Seed done $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
