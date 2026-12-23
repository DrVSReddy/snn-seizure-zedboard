# Runs run_snn_main.ps1 for several seeds in sequence, after any seed already running has finished.
#   pwsh -File run_snn_seeds.ps1 -Seeds "2 3 4"
# Seeds are passed as one space-separated string: with pwsh -File, "-Seeds 2,3,4" arrives as the
# single string "2,3,4", which an [int[]] parameter turns into the one seed 234.
param([string]$Seeds = "1 2 3 4")
Set-Location $PSScriptRoot
while (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'run_snn_main\.ps1' }) { Start-Sleep -Seconds 60 }
foreach ($s in ($Seeds -split '[\s,]+' | Where-Object { $_ } | ForEach-Object { [int]$_ })) {
    & pwsh -NoProfile -File .\run_snn_main.ps1 -Seed $s
}
