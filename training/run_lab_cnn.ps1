# Lab GPU PC: CNN 18-channel baseline, seeds 0-4, per-window outputs saved (cnnp_*). Started by Task Scheduler.
& "$PSScriptRoot\run_lab_gpu.ps1" -FloatSeeds "" -QatBits "" -CnnSeeds "0 1 2 3 4" -Parallel 4 -Threads 4
