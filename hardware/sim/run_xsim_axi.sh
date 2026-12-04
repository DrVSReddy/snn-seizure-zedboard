#!/bin/sh
# XSim test of the AXI-Lite wrapper (snn_axi) with register-level weight loading.
#   sh hardware/sim/run_xsim_axi.sh [vector-folder-name]
set -e
VIV=${VIVADO_BIN:-/c/Xilinx/2025.1/Vivado/bin}
SIM=$(cd "$(dirname "$0")" && pwd)
VEC=${1:-snnq6_chb01_seed0_f0_chb01_03}
mkdir -p "$SIM/work_axi" && cd "$SIM/work_axi"
rm -rf vec && cp -r "../vectors/$VEC" vec
"$VIV/xvlog.bat" ../../rtl/clk_gate.v ../../rtl/lif_layer.v ../../rtl/snn_core.v ../../rtl/snn_axi.v ../tb_snn_axi.v > xvlog.log
"$VIV/xelab.bat" -debug off -O3 tb_snn_axi -s tb_axi > xelab.log
"$VIV/xsim.bat" tb_axi -R > "xsim_axi_${VEC}.log"
grep -E "RESULT_AXI|ERROR|Error|^pass" "xsim_axi_${VEC}.log" || tail -n 20 "xsim_axi_${VEC}.log"
