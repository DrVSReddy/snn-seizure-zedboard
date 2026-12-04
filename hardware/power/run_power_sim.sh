#!/bin/sh
# Gate-level simulation of the routed snn_core with SAIF recording.
#   sh hardware/power/run_power_sim.sh <bypass 0|1> [n_windows, 0 = all] [vector-folder-name] [idle_cycles]
# Output: hardware/power/work_b<bypass>_n<n>/activity.saif and sim.log
set -e
VIV=${VIVADO_BIN:-/c/Xilinx/2025.1/Vivado/bin}
PW=$(cd "$(dirname "$0")" && pwd)
BYP=$1; NW=${2:-0}; VEC=${3:-snnq6_chb01_seed0_f0_chb01_03}; IDLE=${4:-0}
W="$PW/work_b${BYP}_n${NW}"; [ "$IDLE" != 0 ] && W="$PW/work_idle${IDLE}"
mkdir -p "$W" && cd "$W"
rm -rf vec && cp -r "$PW/../sim/vectors/$VEC" vec && printf "%x\n%x\n%x\n" "$BYP" "$NW" "$IDLE" > vec/mode.mem
"$VIV/xvlog.bat" ../core_funcsim.v ../tb_power.v "$VIV/../data/verilog/src/glbl.v" > xvlog.log
"$VIV/xelab.bat" -debug typical -L unisims_ver -L secureip tb_power glbl -s tbp > xelab.log
"$VIV/xsim.bat" tbp -tclbatch ../power_sim.tcl > sim.log
py -I "$PW/fix_saif.py" activity.saif activity_fixed.saif
grep -E "RESULT|LOAD_DONE|ERROR|Error" sim.log || tail -n 20 sim.log
