#!/bin/sh
# Ablation (clock gate off, BRAM read enables kept): build, idle gate-level simulation, power, summary.
#   sh hardware/power/ablation_nocg/run_all.sh
set -e
VIV=${VIVADO_BIN:-/c/Xilinx/2025.1/Vivado/bin}
A=$(cd "$(dirname "$0")" && pwd)
cd "$A" && "$VIV/vivado.bat" -mode batch -nojournal -nolog -source synth_nocg.tcl > build.log 2>&1
grep -q NOCG_BUILD_DONE build.log
W="$A/work_idle200000"; mkdir -p "$W" && cd "$W"
rm -rf vec && cp -r "$A/../../sim/vectors/snnq6_chb01_seed0_f0_chb01_03" vec && printf "%x\n%x\n%x\n" 0 0 200000 > vec/mode.mem
"$VIV/xvlog.bat" ../core_funcsim.v ../tb_power.v "$VIV/../data/verilog/src/glbl.v" > xvlog.log
"$VIV/xelab.bat" -debug typical -L unisims_ver -L secureip tb_power glbl -s tbp > xelab.log
"$VIV/xsim.bat" tbp -tclbatch ../power_sim.tcl > sim.log
py -I "$A/fix_saif.py" activity.saif activity_fixed.saif
cd "$A" && "$VIV/vivado.bat" -mode batch -nojournal -nolog -source power_idle.tcl > power.log 2>&1
grep -q NOCG_POWER_DONE power.log
py -I - "$A" <<'PY'
import json, re, sys
from pathlib import Path
a = Path(sys.argv[1]); s = (a / "reports" / "core_power_saif_idle.xpe").read_text()
src = re.findall(r'<SOURCE name="(\w+)" voltage="([\d.]+)" icc="([\d.]+)" iccq="([\d.]+)" power="([\d.]+)"', s)
r = (a / "reports" / "core_power_saif_idle.rpt").read_text()
out = {"P_dynamic_W": sum(float(v) * float(i) for _, v, i, _, _ in src),
       "P_static_W": sum(float(v) * float(q) for _, v, _, q, _ in src),
       "confidence": re.search(r"Confidence Level\s*\|\s*([^|]+?)\s*\|", r).group(1),
       "nets_matched": re.search(r"Design Nets Matched\s*\|\s*([^|]+?)\s*\|", r).group(1),
       "build": "snn_core CLOCK_GATING=0, BRAM read enables kept, idle 200,000 cycles"}
(a / "core_power_summary_idle.json").write_text(json.dumps(out, indent=2)); print(out)
PY
