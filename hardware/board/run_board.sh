#!/bin/sh
# Full board test: blob -> program FPGA + run ARM app (xsdb) -> compare with the software model.
#   sh hardware/board/run_board.sh [vector-folder-name]
# Needs: hardware/vivado/out/system.bit and system.xsa (build_board.tcl), sw/snn_app/snn_app.elf.
set -e
P1=$(cd "$(dirname "$0")/../.." && pwd)
VEC=${1:-snnq6_chb01_seed0_f0_chb01_03}
VECDIR="$P1/hardware/sim/vectors/$VEC"
OUT="$P1/hardware/board/runs/$VEC"
PY="$P1/.venv/Scripts/python.exe"
XSDB=${XSDB:-/c/Xilinx/2025.1/Vitis/bin/xsdb.bat}
mkdir -p "$OUT/xsa"
(cd "$OUT/xsa" && unzip -o -q "$P1/hardware/vivado/out/system.xsa")
N_WIN=$(head -n 1 "$VECDIR/params.mem")
N_WIN=$((16#$N_WIN))
"$PY" "$P1/hardware/board/board_io.py" blob "$VECDIR" "$OUT/blob.bin"
"$XSDB" "$P1/hardware/board/run_board.tcl" "$P1/hardware/vivado/out/system.bit" "$OUT/xsa/ps7_init.tcl" \
    "$P1/sw/snn_app/snn_app.elf" "$OUT/blob.bin" "$OUT" "$N_WIN" "$N_WIN" | tee "$OUT/xsdb.log" | tail -n 5
"$PY" "$P1/hardware/board/board_io.py" check "$VECDIR" "$OUT"
