# QAT SNN (h128 + delta 1.0, gate q0/q1, outputs saved) on all 24 patients for the given weight bit-widths.
# Waits until the float seed runs (run_snn_seeds.ps1 / run_snn_main.ps1) have finished. Resumable.
#   pwsh -File run_snn_qat.ps1 -Bits "8 6 4" -Seed 0   (bits as one string, see run_snn_seeds.ps1)
# Log: ../results/logs/snn_qat<B>_seed<S>.log
param([string]$Bits = "8", [int]$Seed = 0)
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
# QAT runs on the lab GPU instead when this marker exists (laptop queue then skips them).
if (Test-Path ..\results\logs\QAT_ON_LAB_GPU) { Write-Output 'QAT_ON_LAB_GPU marker found: skipping laptop QAT'; exit 0 }
$py = '..\.venv\Scripts\python.exe'
New-Item -ItemType Directory -Force ..\results\logs | Out-Null
while (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run_snn_seeds\.ps1|run_snn_main\.ps1' }) { Start-Sleep -Seconds 60 }
foreach ($b in ($Bits -split '[\s,]+' | Where-Object { $_ } | ForEach-Object { [int]$_ })) {
    $log = "..\results\logs\snn_qat${b}_seed$Seed.log"
    Add-Content $log "=== start qat$b seed $Seed $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    foreach ($p in (1..24 | ForEach-Object { 'chb{0:D2}' -f $_ })) {
        $name = "snnq${b}_${p}_seed$Seed"
        if (Test-Path "..\results\$name\summary.json") { Add-Content $log "--- skip $name (done)"; continue }
        if (Test-Path "..\results\$name") { Remove-Item -Recurse -Force "..\results\$name" }
        Add-Content $log "=== $name $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
        & $py -u train_snn_qat.py --patient $p --seed $Seed --wbits $b --delta 1.0 --hidden 128 64 --gate-qs 0 1 --save-probs `
            --run-name $name 2>&1 | ForEach-Object { Add-Content -Path $log -Value "$_" }
        if ($LASTEXITCODE -ne 0) { Add-Content $log "!!! $name exited $LASTEXITCODE" }
    }
    Add-Content $log "=== qat$b seed $Seed done $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
}
