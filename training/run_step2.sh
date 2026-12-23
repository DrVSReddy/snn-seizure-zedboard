#!/usr/bin/env bash
# Step 2 comparison runs (resumable: finished runs are skipped, interrupted ones restart).
#   A) 4 temporal channels on Busia et al. 2025's 9 patients, patient-specific, seeds 0-4
#   B) cross-patient leave-one-patient-out, 18 channels, seeds 0-4
# Log: ../results/logs/step2.log
set -u
cd "$(dirname "$0")"
PY=../.venv/Scripts/python
LOG=../results/logs/step2.log
mkdir -p ../results/logs
BUSIA="chb01 chb02 chb03 chb05 chb07 chb08 chb09 chb10 chb11"
TEMPORAL="F7-T7 T7-P7 F8-T8 T8-P8"

run() {  # run <name> <command...>
  local name=$1; shift
  if [ -f ../results/$name/summary.json ]; then echo "--- skip $name (done)"; return; fi
  rm -rf ../results/$name
  echo "=== $name $(date '+%F %T')"
  "$@" --run-name $name || echo "!!! $name exited $?"
}

{
  echo "=== start $(date '+%F %T')"
  for s in 0 1 2 3 4; do
    for p in $BUSIA; do
      run ch4_${p}_seed$s $PY -u train_baseline.py --patient $p --seed $s --threads 4 --channels $TEMPORAL
    done
  done
  for s in 0 1 2 3 4; do
    run lopo_seed$s $PY -u train_lopo.py --seed $s --threads 4
  done
  echo "=== all done $(date '+%F %T')"
} >> "$LOG" 2>&1
