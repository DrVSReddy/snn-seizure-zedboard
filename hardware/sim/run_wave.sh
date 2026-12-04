#!/bin/sh
# RTL waveform run for fig_wave: sh hardware/sim/run_wave.sh  -> hardware/sim/work_wave/wave.vcd
set -e
VIV=${VIVADO_BIN:-/c/Xilinx/2025.1/Vivado/bin}
SIM=$(cd "$(dirname "$0")" && pwd)
VEC=${1:-snnq6_chb01_seed0_f0_chb01_03}
mkdir -p "$SIM/work_wave" && cd "$SIM/work_wave"
rm -rf vec && cp -r "../vectors/$VEC" vec
"$VIV/xvlog.bat" ../../rtl/clk_gate.v ../../rtl/lif_layer.v ../../rtl/snn_core.v ../tb_wave.v > xvlog.log
"$VIV/xelab.bat" -debug typical tb_wave -s tbw > xelab.log
"$VIV/xsim.bat" tbw -R > sim.log
grep -E "WINDOW|ERROR|Error" sim.log
ls -la wave.vcd
