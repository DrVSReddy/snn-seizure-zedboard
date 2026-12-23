"""Controlled ablation of the accelerator's mechanisms (round-2 review, R2 comment 3), all on the same workload:
the 32,403 board windows of seed 0 (one held-out recording of each of the 24 cases), 100 MHz.

Mechanisms: activity gate, sparse event traversal, clock gate, BRAM read enables.
  * core cycles: measured on the board (gate active / gate bypassed); dense traversal from the exact cycle
    model (paper/scripts/hw_figures.py, integer coefficients, zero error on all windows) with every input,
    layer-1 neuron and layer-2 neuron visited at every step;
  * power while running: Vivado with simulated switching activity (gated and bypassed runs on chb01_03);
  * power while waiting between windows: Vivado idle runs of three builds: this design (clock stopped),
    the build without clock gate (CLOCK_GATING=0, BRAM read enables kept; hardware/power/ablation_nocg/) and
    the earlier design without clock gate and BRAM read enables (hardware/power/v1_nocg/).
PL dynamic energy per 4-s window = P_run * t_busy + P_idle * (4 s - t_busy). Dense traversal uses the bypass
running power (an estimate: denser activity would raise it further).

    python hardware/power/ablation_estimates.py    -> hardware/vivado/reports/ablation_estimates.json
"""
import json
import re
from pathlib import Path

import numpy as np

P1 = Path(__file__).resolve().parents[2]
REP = P1 / "hardware" / "vivado" / "reports"
RUNS = P1 / "hardware" / "board" / "runs"
F_CLK, T_WIN = 100e6, 4.0

mac = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", (P1 / "paper" / "generated" / "numbers_hwfig.tex").read_text()))
c = {k: int(mac[k]) for k in ("CycEvOne", "CycZeroOne", "CycEvTwo", "CycZeroTwo", "CycRo", "CycConst")}
N_IN, H1, H2, T = 36, 128, 64, 128
dense = c["CycEvOne"] * N_IN * T + c["CycEvTwo"] * H1 * T + c["CycRo"] * H2 * T + c["CycConst"]

cb, cg, on = [], [], []
for d in sorted(RUNS.glob("snnq6_chb*_seed0_f0_*")):
    r0 = np.frombuffer((d / "results_pass0.bin").read_bytes(), dtype="<u4").astype(np.int64).reshape(-1, 8)
    r1 = np.frombuffer((d / "results_pass1.bin").read_bytes(), dtype="<u4").astype(np.int64).reshape(-1, 8)
    cb.append(r0[:, 6]); cg.append(r1[:, 6]); on.append(r1[:, 1].astype(bool))
cb, cg, on = np.concatenate(cb), np.concatenate(cg), np.concatenate(on)
assert len(cb) == 32403, len(cb)

P = json.loads((REP / "core_power_summary.json").read_text())
p_g, p_b = P["gated"]["P_dynamic_run_W"], P["bypass"]["P_dynamic_run_W"]
ovh = P["gated_all24_approx"]["overhead_cycles"]
idle = {"clock gate + BRAM enables (this design)": P["idle_clock_stopped"]["P_dynamic_W"]}
nocg = P1 / "hardware" / "power" / "ablation_nocg" / "core_power_summary_idle.json"
if nocg.exists():
    idle["no clock gate, BRAM enables kept"] = json.loads(nocg.read_text())["P_dynamic_W"]
v1 = json.loads((P1 / "hardware" / "power" / "v1_nocg" / "core_power_summary.json").read_text())
idle["no clock gate, no BRAM enables (earlier design)"] = v1["idle"]["P_dynamic_W"]


def energy(cycles, p_run, p_idle):
    t = (cycles + ovh) / F_CLK
    return float(np.mean(p_run * t + p_idle * (T_WIN - t)))


cyc_dense_gated = np.where(on, dense, cg)      # gate passes -> dense window; gate rejects -> measured cycles
rows = {
    "full design (gate, sparse, clock gate, BRAM enables)": (cg, p_g),
    "without activity gate": (cb, p_b),
    "without sparse traversal (dense), gate kept": (cyc_dense_gated, p_b),
    "without gate and without sparse traversal": (np.full_like(cb, dense), p_b),
}
out = {"workload": "seed 0 board windows, 24 cases (23 subjects), 32,403 windows",
       "dense_cycles_per_window": dense, "overhead_cycles": ovh, "gate_pass_fraction": float(on.mean()),
       "P_run_W": {"gated": p_g, "bypass": p_b}, "P_idle_W": idle, "rows": {}}
p0 = idle["clock gate + BRAM enables (this design)"]
for name, (cyc, p) in rows.items():
    out["rows"][name] = {"core_cycles_mean": float(cyc.mean()), "core_cycles_max": int(cyc.max()),
                         "E_PL_dyn_uJ": energy(cyc, p, p0) * 1e6}
for name, pi in idle.items():
    if pi == p0:
        continue
    out["rows"][f"full design, {name}"] = {"core_cycles_mean": float(cg.mean()), "core_cycles_max": int(cg.max()),
                                           "E_PL_dyn_uJ": energy(cg, p_g, pi) * 1e6}
# gated conventional classifier: CosCNN's reported chip energy per window, run only on the windows the gate passes
cos = P["coscnn_reported"]["E_chip_per_window_J"]
out["gated_cnn_estimate"] = {"E_chip_per_window_J": cos * float(on.mean()), "basis": "CosCNN 1.82 J x gate pass fraction",
                             "E_chip_gated_snn_J": P["gated"]["E_chip_per_window_J_all24"]}
(REP / "ablation_estimates.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
