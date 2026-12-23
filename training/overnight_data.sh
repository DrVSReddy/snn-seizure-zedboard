#!/usr/bin/env bash
# Overnight job 1: download all CHB-MIT cases, verify against PhysioNet SHA-256, preprocess.
# Log: ../results/logs/overnight_data.log
set -u
cd "$(dirname "$0")"
PY=../.venv/Scripts/python
LOG=../results/logs/overnight_data.log
mkdir -p ../results/logs
{
  echo "=== start $(date '+%F %T')"
  $PY -u prepare_chbmit.py --download --patients all || echo "!!! download step exited $?"
  echo "=== download done $(date '+%F %T')"
  $PY -u prepare_chbmit.py --verify --patients all || { echo "!!! VERIFY FAILED, not preprocessing"; exit 1; }
  echo "=== verify done $(date '+%F %T')"
  $PY -u prepare_chbmit.py --preprocess --patients all || echo "!!! preprocess exited $?"
  echo "=== all done $(date '+%F %T')"
} >> "$LOG" 2>&1
