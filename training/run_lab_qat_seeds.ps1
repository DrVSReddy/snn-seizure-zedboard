# Reviewer R2.6: 6-bit QAT SNN for further seeds (seed 0 already exists), all 24 patients.
# Runs run_lab_gpu.ps1 once per seed (float runs off, QAT 6-bit only). Resumable.
#   powershell -File run_lab_qat_seeds.ps1 -Seeds "1 2" -Parallel 3 -Threads 2
param([string]$Seeds = "1 2", [int]$Parallel = 3, [int]$Threads = 2)
Set-Location $PSScriptRoot
foreach ($s in ($Seeds -split '[\s,]+' | Where-Object { $_ })) {
    & .\run_lab_gpu.ps1 -Parallel $Parallel -Threads $Threads -FloatSeeds '' -QatBits '6' -QatSeed ([int]$s)
    Set-Location $PSScriptRoot
}
