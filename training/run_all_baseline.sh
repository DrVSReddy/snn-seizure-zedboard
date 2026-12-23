#!/usr/bin/env bash
# All-patient float baseline: patient-specific leave-one-seizure-recording-out, seeds 0-4.
# Resumable: a run whose summary.json already exists is skipped.
# Log: ../results/logs/all_baseline.log
set -u
cd "$(dirname "$0")"
PY=../.venv/Scripts/python
LOG=../results/logs/all_baseline.log
mkdir -p ../results/logs
PATIENTS=$(for i in $(seq 1 24); do printf "chb%02d " $i; done)
{
  echo "=== start $(date '+%F %T')"
  for s in 0 1 2 3 4; do
    for p in $PATIENTS; do
      run=baseline_all_${p}_seed$s
      if [ -f ../results/$run/summary.json ]; then echo "--- skip $run (done)"; continue; fi
      rm -rf ../results/$run  # interrupted run: start that patient again from scratch
      echo "=== $run $(date '+%F %T')"
      $PY -u train_baseline.py --patient $p --seed $s --threads 4 --run-name $run || echo "!!! $run exited $?"
    done
  done
  echo "=== all done $(date '+%F %T')"
} >> "$LOG" 2>&1
