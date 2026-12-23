#!/usr/bin/env bash
# Step 3 SNN design-space exploration, seed 0, development subset of 6 patients
# (resumable: finished runs are skipped, interrupted ones restart).
# Two lanes run in parallel, 4 threads each (8 cores). Log: ../results/logs/snn_explore.log
# The development patients are disclosed in the paper; the chosen configuration is
# then confirmed on all 24 patients over 5 seeds (run_snn_final.sh).
set -u
cd "$(dirname "$0")"
PY=../.venv/Scripts/python
LOG=../results/logs/snn_explore.log
mkdir -p ../results/logs
DEV="chb01 chb05 chb06 chb14 chb16 chb22"

run() {  # run <name> <command...>
  local name=$1; shift
  if [ -f ../results/$name/summary.json ]; then echo "--- skip $name (done)"; return; fi
  rm -rf ../results/$name
  echo "=== $name $(date '+%F %T')"
  "$@" --run-name $name || echo "!!! $name exited $?"
}

config() {  # config <tag> <snn args...>: all dev patients, seed 0
  local tag=$1; shift
  for p in $DEV; do
    run snnx_${tag}_${p} $PY -u train_snn.py --patient $p --seed 0 --threads 4 "$@"
  done
}

lane1() {
  config base                      # delta 0.5, bin 8, hidden 64 32, beta 1-2^-3
  config d10    --delta 1.0
  config d025   --delta 0.25
}
lane2() {
  config h128   --hidden 128 64
  config b2     --beta-shift 2
  config b4     --beta-shift 4
}

{
  echo "=== start $(date '+%F %T')"
  lane1 > >(sed -u 's/^/[1] /') 2>&1 &
  lane2 > >(sed -u 's/^/[2] /') 2>&1 &
  wait
  echo "=== all done $(date '+%F %T')"
} >> "$LOG" 2>&1
