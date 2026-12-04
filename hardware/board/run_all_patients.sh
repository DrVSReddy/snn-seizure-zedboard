#!/bin/sh
# Board test of the 6-bit gated SNN for every patient: fold 0 (held-out seizure recording) of one seed.
#   sh hardware/board/run_all_patients.sh          # seed 0 (log: runs/all_patients.log)
#   sh hardware/board/run_all_patients.sh 3        # seed 3 (log: runs/all_patients_seed3.log)
# Exports vectors (export_vectors.py) if missing, runs run_board.sh, and appends one line per patient
# to the log. board_check.json of each run is kept in its run folder. Finished runs are skipped.
P1=$(cd "$(dirname "$0")/../.." && pwd)
cd "$P1"
SEED=${1:-0}
if [ "$SEED" = 0 ]; then LOG=hardware/board/runs/all_patients.log; else LOG=hardware/board/runs/all_patients_seed$SEED.log; fi
for p in $(seq -w 1 24); do
    run=snnq6_chb${p}_seed$SEED
    [ -f results_labgpu/results/$run/summary.json ] || { echo "$run MISSING_RUN" >> $LOG; continue; }
    rec=$(sed -n 2p results_labgpu/results/$run/folds.csv | cut -d, -f2)
    vec=${run}_f0_${rec}
    if [ ! -f hardware/board/runs/$vec/board_check.json ]; then
        [ -f hardware/sim/vectors/$vec/expected.mem ] || .venv/Scripts/python.exe hardware/sim/export_vectors.py --run $run --fold 0 --rec $rec > /dev/null 2>&1 || { echo "$vec EXPORT_FAILED" >> $LOG; continue; }
        sh hardware/board/run_board.sh $vec > /dev/null 2>&1 || echo "$vec BOARD_SCRIPT_FAILED" >> $LOG
    fi
    echo "$vec done" >> $LOG
done
echo ALL_DONE >> $LOG
