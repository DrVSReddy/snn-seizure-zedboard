"""Energy per window of the clock-gated accelerator from the SAIF-based Vivado power reports.

    python hardware/power/summarize_power.py
Writes hardware/vivado/reports/core_power_summary.json.

Inputs (all tool outputs):
  vivado/reports/core_power_saif_{gated,bypass,idle_ce0}.xpe  Vivado power, per supply rail, 6 decimals
      gated    : chb01_03, all 900 windows, gate active (gate-level simulation of the routed core)
      bypass   : chb01_03, first 100 windows, gate bypassed
      idle_ce0 : 2 ms idle, clock-gate enable held at 0 (set_case_analysis; Vivado ignores simulated
                 activity on the enable of a global clock buffer)
  power/work_*/sim.log                     processing interval of each simulation (RESULT line)
  sim/vectors/.../hw_out_bypass.txt         core cycles of all 900 windows (RTL = board, bit-exact)
  board/runs/board_summary.json             per-window processing time measured on the board (ARM timer)
  vivado/reports/board_power_vectorless.rpt PS7 power of the full board design (vectorless Vivado estimate)

Definitions
  t_busy   time with the core clock running, per window (back-to-back simulation = busy cycles only)
  E_PL,dyn = P_dyn,run * t_busy + P_dyn,stopped * (4 s - t_busy)   dynamic PL energy per 4-s window
  E_chip   = (P_PS7 + P_static,device + P_dyn,run) * t_board               CosCNN's definition: total on-chip
             power times the processing time of one window, with t_board measured on the board
"""
import json
import re
from pathlib import Path

HW = Path(__file__).resolve().parents[1]
REP = HW / "vivado" / "reports"
T_WIN = 4.0
F_CLK = 100e6


def xpe(tag):
    s = (REP / f"core_power_saif_{tag}.xpe").read_text()
    src = re.findall(r'<SOURCE name="(\w+)" voltage="([\d.]+)" icc="([\d.]+)" iccq="([\d.]+)" power="([\d.]+)"', s)
    dyn = sum(float(v) * float(i) for _, v, i, _, _ in src)
    sta = sum(float(v) * float(q) for _, v, _, q, _ in src)
    return dyn, sta


def rpt_field(tag, name):
    r = (REP / f"core_power_saif_{tag}.rpt").read_text()
    return re.search(re.escape(name) + r"\s*\|\s*([^|]+?)\s*\|", r).group(1)


def sim_result(wdir):
    line = re.search(r"RESULT (.*)", (HW / "power" / wdir / "sim.log").read_text()).group(1)
    return dict(kv.split("=") for kv in line.split())


out = {}
dyn_stop, sta_stop = xpe("idle_ce0")
out["idle_clock_stopped"] = {"P_dynamic_W": dyn_stop, "P_static_W": sta_stop,
                             "confidence": rpt_field("idle_ce0", "Confidence Level"),
                             "nets_matched": rpt_field("idle_ce0", "Design Nets Matched")}

hw900 = [l.split() for l in (HW / "sim" / "vectors" / "snnq6_chb01_seed0_f0_chb01_03" / "hw_out_bypass.txt").read_text().split("\n") if l.strip()]
cyc900 = sum(int(r[7]) for r in hw900) / len(hw900)
board = json.loads((HW / "board" / "runs" / "board_summary.json").read_text())
rows = board["per_recording"]
wsum = sum(r["windows"] for r in rows)
t_board = {"gated": sum(r["ms_per_window_gated"] * r["windows"] for r in rows) / wsum * 1e-3,
           "bypass": sum(r["ms_per_window_bypass"] * r["windows"] for r in rows) / wsum * 1e-3}
b01 = next(r for r in rows if r["vector"].endswith("chb01_03"))
t_board_chb01 = {"gated": b01["ms_per_window_gated"] * 1e-3, "bypass": b01["ms_per_window_bypass"] * 1e-3}
brd = (REP / "board_power_vectorless.rpt").read_text()
ps7 = float(re.search(r"\|\s*PS7\s*\|\s*([\d.]+)", brd).group(1))
board_static = float(re.search(r"Device Static \(W\)\s*\|\s*([\d.]+)", brd).group(1))   # whole die, PS + PL

for tag, wdir in (("gated", "work_b0_n0"), ("bypass", "work_b1_n100")):
    res = sim_result(wdir)
    n = int(res["windows"])
    t_sim = (int(res["t_end_ps"]) - int(res["t_start_ps"])) * 1e-12
    t_busy = t_sim / n
    if tag == "bypass":   # activity of 100 windows; busy time scaled to the all-900 mean core cycles
        overhead = t_busy * F_CLK - int(res["cyc_mean"])
        t_busy = (cyc900 + overhead) / F_CLK
    dyn, sta = xpe(tag)
    e_pl = dyn * t_busy + dyn_stop * (T_WIN - t_busy)
    out[tag] = {
        "sim_windows": n, "sim_mismatched_windows": int(res["mismatched_windows"]),
        "P_dynamic_run_W": dyn, "P_static_W": sta, "P_total_run_W": dyn + sta,
        "confidence": rpt_field(tag, "Confidence Level"), "nets_matched": rpt_field(tag, "Design Nets Matched"),
        "t_busy_per_window_s": t_busy,
        "E_PL_dynamic_per_window_J": e_pl,
        "E_PL_static_per_window_J": sta * T_WIN,
        "t_board_per_window_s_all24": t_board[tag], "t_board_per_window_s_chb01_03": t_board_chb01[tag],
        "P_PS7_W_vectorless": ps7, "P_device_static_board_W": board_static,
        "P_chip_W": ps7 + board_static + dyn,
        "E_chip_per_window_J_all24": (ps7 + board_static + dyn) * t_board[tag],
    }
# All 24 board recordings: busy time from their measured mean core cycles (gated) plus the per-window
# load/handshake overhead seen in the gated simulation; power per busy cycle taken from the gated run
# (chb01_03) and, as an upper bound, from the bypass run. Stated in the paper as an approximation.
res_g = sim_result("work_b0_n0")
ovh_g = out["gated"]["t_busy_per_window_s"] * F_CLK - int(res_g["cyc_mean"])
cyc24 = sum(r["cyc_mean_gated"] * r["windows"] for r in rows) / wsum
t24 = (cyc24 + ovh_g) / F_CLK
out["gated_all24_approx"] = {"core_cycles_mean": cyc24, "overhead_cycles": ovh_g, "t_busy_per_window_s": t24,
                             "E_PL_dynamic_per_window_J": out["gated"]["P_dynamic_run_W"] * t24,
                             "E_PL_dynamic_per_window_J_upper": out["bypass"]["P_dynamic_run_W"] * t24}
# Same scope for the bypassed design (round-2 review): all 24 board recordings, their measured mean core
# cycles with the gate bypassed plus the per-window overhead of the bypass simulation, at the bypass power.
res_b = sim_result("work_b1_n100")
ovh_b = out["bypass"]["t_busy_per_window_s"] * F_CLK - cyc900
cyc24_b = sum(r["cyc_mean_bypass"] * r["windows"] for r in rows) / wsum
t24_b = (cyc24_b + ovh_b) / F_CLK
out["bypass_all24_approx"] = {"core_cycles_mean": cyc24_b, "overhead_cycles": ovh_b, "t_busy_per_window_s": t24_b,
                              "E_PL_dynamic_per_window_J": out["bypass"]["P_dynamic_run_W"] * t24_b}
out["scopes"] = {"chb01_03": {"gated_core_cycles_mean": int(res_g["cyc_mean"]), "bypass_core_cycles_mean": cyc900},
                 "note": "E_PL of gated/bypass entries is chb01_03; *_all24_approx entries use all 24 board recordings"}
out["coscnn_reported"] = {"t_window_s": 1.04, "P_total_W": 1.762, "P_PS_W": 1.546, "P_PL_W": 0.071,
                          "E_chip_per_window_J": 1.82, "E_PL_dynamic_per_window_J": 0.071 * 1.04,
                          "source": "Liu et al., Neural Networks 174 (2024) 106267, Section 5.4"}
g, c = out["gated"], out["coscnn_reported"]
out["ratios"] = {"E_chip_coscnn_over_gated": c["E_chip_per_window_J"] / g["E_chip_per_window_J_all24"],
                 "E_chip_coscnn_over_bypass": c["E_chip_per_window_J"] / out["bypass"]["E_chip_per_window_J_all24"],
                 "E_PL_dyn_bypass_over_gated": out["bypass"]["E_PL_dynamic_per_window_J"] / g["E_PL_dynamic_per_window_J"],
                 "E_PL_dyn_bypass_over_gated_all24": out["bypass"]["E_PL_dynamic_per_window_J"] / out["gated_all24_approx"]["E_PL_dynamic_per_window_J"],
                 "E_PL_dyn_bypass_over_gated_all24_same_scope": out["bypass_all24_approx"]["E_PL_dynamic_per_window_J"] / out["gated_all24_approx"]["E_PL_dynamic_per_window_J"],
                 "E_PL_dyn_coscnn_over_gated_all24": c["E_PL_dynamic_per_window_J"] / out["gated_all24_approx"]["E_PL_dynamic_per_window_J_upper"],
                 "latency_coscnn_over_board_gated": c["t_window_s"] / g["t_board_per_window_s_all24"]}
(REP / "core_power_summary.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
