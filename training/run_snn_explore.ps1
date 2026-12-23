# Step 3 SNN design-space exploration, seed 0, development subset of 6 patients.
# PowerShell port of run_snn_explore.sh: Git-Bash fork() failed under memory pressure
# on 2026-10-30 17:02 and stopped both lanes. Resumable: finished runs are skipped.
#   pwsh -File run_snn_explore.ps1 -Lane 1     (and -Lane 2 in a second process)
# Log: ../results/logs/snn_explore_lane<N>.log
param([Parameter(Mandatory)][ValidateSet(1, 2)][int]$Lane)
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
$py = '..\.venv\Scripts\python.exe'
$log = "..\results\logs\snn_explore_lane$Lane.log"
New-Item -ItemType Directory -Force ..\results\logs | Out-Null
$dev = 'chb01', 'chb05', 'chb06', 'chb14', 'chb16', 'chb22'

$configs = @{
    1 = @(@('base'), @('d10', '--delta', '1.0'), @('d025', '--delta', '0.25'))
    2 = @(@('h128', '--hidden', '128', '64'), @('b2', '--beta-shift', '2'), @('b4', '--beta-shift', '4'))
}

function Log($msg) { Add-Content -Path $log -Value $msg }

Log "=== start lane $Lane $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
foreach ($cfg in $configs[$Lane]) {
    $tag, $extra = $cfg[0], @($cfg | Select-Object -Skip 1)
    foreach ($p in $dev) {
        $name = "snnx_${tag}_$p"
        if (Test-Path "..\results\$name\summary.json") { Log "--- skip $name (done)"; continue }
        if (Test-Path "..\results\$name") { Remove-Item -Recurse -Force "..\results\$name" }
        Log "=== $name $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
        & $py -u train_snn.py --patient $p --seed 0 --threads 4 @extra --run-name $name 2>&1 |
            ForEach-Object { Add-Content -Path $log -Value "$_" }
        if ($LASTEXITCODE -ne 0) { Log "!!! $name exited $LASTEXITCODE" }
    }
}
Log "=== lane $Lane done $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
