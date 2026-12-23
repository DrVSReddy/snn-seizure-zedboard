#!/usr/bin/env bash
# Overnight job 2: determinism proof (seed 0 repeated) + seeds 1-4 on chb01.
# Waits for run A to finish first. Log: ../results/logs/overnight_train.log
set -u
cd "$(dirname "$0")"
PY=../.venv/Scripts/python
LOG=../results/logs/overnight_train.log
mkdir -p ../results/logs
{
  echo "=== waiting for run A $(date '+%F %T')"
  while [ ! -f ../results/baseline_chb01_seed0_runA/summary.json ]; do sleep 60; done
  echo "=== run A done, starting run B $(date '+%F %T')"
  $PY -u train_baseline.py --patient chb01 --seed 0 --threads 4 --run-name baseline_chb01_seed0_runB
  for s in 1 2 3 4; do
    echo "=== seed $s $(date '+%F %T')"
    $PY -u train_baseline.py --patient chb01 --seed $s --threads 4 --run-name baseline_chb01_seed$s
  done
  echo "=== all done $(date '+%F %T')"
} >> "$LOG" 2>&1
