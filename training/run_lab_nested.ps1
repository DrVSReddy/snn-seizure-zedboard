# Lab GPU PC: pair models for nested threshold calibration (reviewer R1.1), seed 0 pilot.
# 433 pair models per network type; resumable (finished pairs are skipped, partial runs continue).
#   powershell -File run_lab_nested.ps1 -Parallel 2 -Threads 2 -Seeds "0" -Models "snn cnn"
#   optional: -Patients "chb13 chb01" runs only those patients
# Logs: ..\results\logs\lab\nested_*.log, queue progress in ..\results\logs\lab_nested_queue.log
param([int]$Parallel = 2, [int]$Threads = 2, [string]$Seeds = "0", [string]$Models = "snn cnn", [string]$Patients = "")
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
$py = (Resolve-Path '..\.venv\Scripts\python.exe').Path
New-Item -ItemType Directory -Force ..\results\logs\lab | Out-Null
$qlog = '..\results\logs\lab_nested_queue.log'
function Log($m) { Add-Content $qlog "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" }
function Toks($s) { $s -split '[\s,]+' | Where-Object { $_ } }

# largest patients first so the queue ends evenly
$order = 'chb15','chb24','chb12','chb13','chb01','chb03','chb06','chb10','chb14','chb16','chb18','chb20','chb05','chb08','chb21',
         'chb02','chb04','chb07','chb09','chb11','chb17','chb19','chb22','chb23'
# optional subset (keeps the order above), used to split one seed across two PCs
if ($Patients) { $want = @(Toks $Patients); $order = @($order | Where-Object { $want -contains $_ }) }
$jobs = @()
foreach ($s in (Toks $Seeds)) { foreach ($m in (Toks $Models)) { foreach ($p in $order) {
    $jobs += [pscustomobject]@{ Name = "nested_${m}_${p}_seed$s"; Args = "train_nested_pairs.py --model $m --patient $p --seed $s --device cuda --threads $Threads" } } } }

Log "=== start: $($jobs.Count) runs, parallel $Parallel, threads $Threads"
$running = @()
foreach ($j in $jobs) {
    if (Test-Path "..\results\$($j.Name)\summary.json") { continue }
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
