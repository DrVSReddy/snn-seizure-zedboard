#!/bin/sh
# XSim regression of snn_core against the integer software model.
#   sh hardware/sim/run_xsim.sh [vector-folder-name] [bypass 0|1]
# Works in hardware/sim/work/ (the chosen vector folder is copied to work/vec/). Vivado 2025.1 (XSim).
set -e
VIV=${VIVADO_BIN:-/c/Xilinx/2025.1/Vivado/bin}
SIM=$(cd "$(dirname "$0")" && pwd)
VEC=${1:-snnq6_chb01_seed0_f0_chb01_03}
BYP=${2:-1}
mkdir -p "$SIM/work" && cd "$SIM/work"
rm -rf vec && cp -r "../vectors/$VEC" vec && echo "$BYP" > vec/mode.mem
"$VIV/xvlog.bat" ../../rtl/clk_gate.v ../../rtl/lif_layer.v ../../rtl/snn_core.v ../tb_snn_core.v > xvlog.log
"$VIV/xelab.bat" -debug off -O3 tb_snn_core -s tb_snn > xelab.log
"$VIV/xsim.bat" tb_snn -R > "xsim_${VEC}_b${BYP}.log"
cp -f hw_out_*.txt "../vectors/$VEC/" 2>/dev/null || true
grep -E "RESULT|^window|ERROR|Error" "xsim_${VEC}_b${BYP}.log" || tail -n 20 "xsim_${VEC}_b${BYP}.log"
