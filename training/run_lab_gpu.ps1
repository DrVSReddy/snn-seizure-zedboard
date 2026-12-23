# Lab GPU PC: all SNN training (float seeds and QAT), several runs in parallel on one GPU.
# Each run is one patient with the same arguments as run_snn_main.ps1 / run_snn_qat.ps1 plus --device cuda.
# Resumable: runs with a summary.json are skipped, partial runs are restarted.
#   powershell -File run_lab_gpu.ps1 -Parallel 4 -Threads 4
# Logs: ../results/logs/lab/<run>.log, progress in ../results/logs/lab_queue.log
#   CNN baseline with saved outputs (cnnp_*):  -FloatSeeds "" -QatBits "" -CnnSeeds "0 1 2 3 4"
param([int]$Parallel = 4, [int]$Threads = 4, [string]$FloatSeeds = "0 1 2 3 4", [string]$QatBits = "8 6 4", [int]$QatSeed = 0,
      [string]$CnnSeeds = "")
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
$py = (Resolve-Path '..\.venv\Scripts\python.exe').Path
New-Item -ItemType Directory -Force ..\results\logs\lab | Out-Null
$qlog = '..\results\logs\lab_queue.log'
function Log($m) { Add-Content $qlog "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" }
function Ints($s) { $s -split '[\s,]+' | Where-Object { $_ } | ForEach-Object { [int]$_ } }

$patients = 1..24 | ForEach-Object { 'chb{0:D2}' -f $_ }
$common = "--delta 1.0 --hidden 128 64 --gate-qs 0 1 --save-probs --device cuda --threads $Threads"
$jobs = @()
foreach ($s in (Ints $FloatSeeds)) { foreach ($p in $patients) {
    $jobs += [pscustomobject]@{ Name = "snnm_${p}_seed$s"; Args = "train_snn.py --patient $p --seed $s $common" } } }
foreach ($b in (Ints $QatBits)) { foreach ($p in $patients) {
    $jobs += [pscustomobject]@{ Name = "snnq${b}_${p}_seed$QatSeed"; Args = "train_snn_qat.py --patient $p --seed $QatSeed --wbits $b $common" } } }
foreach ($s in (Ints $CnnSeeds)) { foreach ($p in $patients) {
    $jobs += [pscustomobject]@{ Name = "cnnp_${p}_seed$s"; Args = "train_baseline.py --patient $p --seed $s --save-probs --device cuda --threads $Threads" } } }

Log "=== start: $($jobs.Count) runs, parallel $Parallel, threads $Threads"
$running = @()
foreach ($j in $jobs) {
    if (Test-Path "..\results\$($j.Name)\summary.json") { continue }
    if (Test-Path "..\results\$($j.Name)") { Remove-Item -Recurse -Force "..\results\$($j.Name)" }
    while (@($running | Where-Object { -not $_.HasExited }).Count -ge $Parallel) { Start-Sleep -Seconds 20 }
    $running = @($running | Where-Object { -not $_.HasExited })
    Log "start $($j.Name)"
    try {
        $running += Start-Process -FilePath $py -ArgumentList "-u $($j.Args) --run-name $($j.Name)" -WindowStyle Hidden -PassThru -ErrorAction Stop `
            -RedirectStandardOutput "..\results\logs\lab\$($j.Name).log" -RedirectStandardError "..\results\logs\lab\$($j.Name).err"
    } catch { Log "!!! could not start $($j.Name): $_" }
}
$running | ForEach-Object { $_.WaitForExit() }
foreach ($j in $jobs) { if (-not (Test-Path "..\results\$($j.Name)\summary.json")) { Log "!!! missing $($j.Name)" } }
Log "=== done"
