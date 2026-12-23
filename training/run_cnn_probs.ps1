# CNN 18-channel baseline with per-window outputs saved (cnnp_*), for cross-fold threshold calibration.
# Same arguments as baseline_all_* and cnnp_*_seed0 (laptop CPU, 4 threads), so each run must reproduce
# the folds.csv of baseline_all_<p>_seed<S>; analyze_labgpu.py / a diff checks this afterwards.
# Resumable: finished runs are skipped, partial runs are restarted.
#   powershell -File run_cnn_probs.ps1 -Seeds "1 2 3 4" -Parallel 2
# Logs: ../results/logs/cnnp/<run>.log, progress in ../results/logs/cnnp_queue.log
param([string]$Seeds = "1 2 3 4", [int]$Parallel = 2)
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
$py = (Resolve-Path '..\.venv\Scripts\python.exe').Path
New-Item -ItemType Directory -Force ..\results\logs\cnnp | Out-Null
$qlog = '..\results\logs\cnnp_queue.log'
function Log($m) { Add-Content $qlog "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" }

$jobs = foreach ($s in ($Seeds -split '[\s,]+' | Where-Object { $_ } | ForEach-Object { [int]$_ })) {
    foreach ($p in (1..24 | ForEach-Object { 'chb{0:D2}' -f $_ })) { "cnnp_${p}_seed$s|train_baseline.py --patient $p --seed $s --threads 4 --save-probs" } }

Log "=== start: $(@($jobs).Count) runs, parallel $Parallel"
$running = @()
foreach ($j in $jobs) {
    $name, $args_ = $j -split '\|'
    if (Test-Path "..\results\$name\summary.json") { continue }
    if (Test-Path "..\results\$name") { Remove-Item -Recurse -Force "..\results\$name" }
    while (@($running | Where-Object { -not $_.HasExited }).Count -ge $Parallel) { Start-Sleep -Seconds 20 }
    $running = @($running | Where-Object { -not $_.HasExited })
    Log "start $name"
    try {
        $running += Start-Process -FilePath $py -ArgumentList "-u $args_ --run-name $name" -WindowStyle Hidden -PassThru -ErrorAction Stop `
            -RedirectStandardOutput "..\results\logs\cnnp\$name.log" -RedirectStandardError "..\results\logs\cnnp\$name.err"
    } catch { Log "!!! could not start ${name}: $_" }
}
$running | ForEach-Object { $_.WaitForExit() }
foreach ($j in $jobs) { $name = ($j -split '\|')[0]; if (-not (Test-Path "..\results\$name\summary.json")) { Log "!!! missing $name" } }
Log "=== done"
