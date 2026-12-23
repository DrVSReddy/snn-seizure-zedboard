# Reviewer R1.8: does the SNN keep its results when trained with the CNN's optimiser settings?
# Same runs as the main float SNN (run_lab_gpu.ps1, snnm_*), except --lr 1e-3 --batch 64 (the CNN's values).
# Outputs: ../results/snnlr_<patient>_seed<s>. Resumable: runs with a summary.json are skipped.
#   powershell -File run_lab_r18.ps1 -Seeds "0" -Parallel 3 -Threads 2
# Logs: ../results/logs/lab/<run>.log, progress in ../results/logs/lab_r18_queue.log
param([int]$Parallel = 3, [int]$Threads = 2, [string]$Seeds = "0")
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
$py = (Resolve-Path '..\.venv\Scripts\python.exe').Path
New-Item -ItemType Directory -Force ..\results\logs\lab | Out-Null
$qlog = '..\results\logs\lab_r18_queue.log'
function Log($m) { Add-Content $qlog "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" }
function Ints($s) { $s -split '[\s,]+' | Where-Object { $_ } | ForEach-Object { [int]$_ } }

# largest patients first, so the long runs do not end up alone at the tail
$patients = 'chb15','chb24','chb12','chb13','chb14','chb03','chb06','chb10','chb01','chb02','chb04','chb05',
            'chb07','chb08','chb09','chb11','chb16','chb17','chb18','chb19','chb20','chb21','chb22','chb23'
$common = "--lr 1e-3 --batch 64 --delta 1.0 --hidden 128 64 --gate-qs 0 1 --save-probs --device cuda --threads $Threads"
$jobs = @()
foreach ($s in (Ints $Seeds)) { foreach ($p in $patients) {
    $jobs += [pscustomobject]@{ Name = "snnlr_${p}_seed$s"; Args = "train_snn.py --patient $p --seed $s $common" } } }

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
