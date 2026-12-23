"""Hardware numbers for the paper: writes paper/generated/numbers_hw.tex (LaTeX macros).

    python paper/scripts/hw_results.py

Sources (all produced by tools, nothing typed by hand):
  hardware/board/runs/board_summary.json        board runs, all patients (hardware/board/summarize_board.py)
  hardware/vivado/reports/core_impl_util.rpt    post-route utilization of the accelerator (OOC)
  hardware/vivado/reports/core_impl_timing.rpt  post-route timing
  hardware/vivado/reports/core_ooc.xdc          clock period
  hardware/vivado/reports/core_power_summary.json  SAIF-based power (hardware/power/summarize_power.py)
"""
import json
import re
from pathlib import Path

P1 = Path(__file__).resolve().parents[2]
REP = P1 / "hardware" / "vivado" / "reports"
BOARD = P1 / "hardware" / "board" / "runs" / "board_summary.json"
OUT = P1 / "paper" / "generated" / "numbers_hw.tex"


def util(rpt, name):
    m = re.search(r"\|\s*" + re.escape(name) + r"\s*\|\s*([\d.]+)\s*\|.*?\|\s*([\d.]+)\s*\|\s*$", rpt, re.M)
    return float(m.group(1)), float(m.group(2))


def fmt_int(x):
    return f"{int(round(x)):,}"


macros = {}
u = (REP / "core_impl_util.rpt").read_text()
lut, lut_pct = util(u, "Slice LUTs")
ff, ff_pct = util(u, "Slice Registers")
lutram, _ = util(u, "LUT as Memory")
bram, bram_pct = util(u, "Block RAM Tile")
dsp, dsp_pct = util(u, "DSPs")
macros.update(HwLUT=fmt_int(lut), HwLUTPct=f"{lut_pct:.1f}", HwFF=fmt_int(ff), HwFFPct=f"{ff_pct:.1f}",
              HwLUTRAM=fmt_int(lutram), HwBRAM=f"{bram:g}", HwBRAMPct=f"{bram_pct:.1f}",
              HwDSP=f"{dsp:g}", HwDSPPct=f"{dsp_pct:.1f}")

t = (REP / "core_impl_timing.rpt").read_text()
row = t[t.index("WNS(ns)"):].splitlines()[2].split()
macros.update(HwWNS=f"{float(row[0]):.3f}", HwWHS=f"{float(row[4]):.3f}")
period = float(re.search(r"-period\s+([\d.]+)", (REP / "core_ooc.xdc").read_text()).group(1))
f_hz = 1e9 / period
macros["HwFreq"] = f"{f_hz / 1e6:g}"

b = json.loads(BOARD.read_text())
tot, rows = b["total"], b["per_recording"]
macros.update(HwWindows=fmt_int(tot["windows"]), HwRecs=str(tot["recordings"]),
              HwMismatch=str(tot["mismatched_windows"]), HwOverflow=str(tot["overflow_windows"]),
              HwDuty=f"{100 * tot['duty']:.1f}", HwCycMax=fmt_int(tot["max_core_cycles"]),
              HwLatMaxMs=f"{tot['max_core_cycles'] / f_hz * 1e3:.2f}")
wsum = sum(r["windows"] for r in rows)
cyc_byp = sum(r["cyc_mean_bypass"] * r["windows"] for r in rows) / wsum
cyc_gat = sum(r["cyc_mean_gated"] * r["windows"] for r in rows) / wsum
ms_byp = sum(r["ms_per_window_bypass"] * r["windows"] for r in rows) / wsum
ms_gat = sum(r["ms_per_window_gated"] * r["windows"] for r in rows) / wsum
macros.update(HwCycBypass=fmt_int(cyc_byp), HwCycGated=fmt_int(cyc_gat),
              HwLatBypassMs=f"{cyc_byp / f_hz * 1e3:.3f}", HwLatGatedMs=f"{cyc_gat / f_hz * 1e3:.3f}",
              HwBoardBypassMs=f"{ms_byp:.2f}", HwBoardGatedMs=f"{ms_gat:.2f}",
              HwDutyMin=f"{100 * min(r['duty'] for r in rows):.1f}",
              HwDutyMax=f"{100 * max(r['duty'] for r in rows):.1f}")

p = json.loads((REP / "core_power_summary.json").read_text())
g, by, st, g24, cos, rt = p["gated"], p["bypass"], p["idle_clock_stopped"], p["gated_all24_approx"], p["coscnn_reported"], p["ratios"]
match = re.search(r"\((\d+)/(\d+)\)", g["nets_matched"])
macros.update(
    PwrMatchPct=f"{100 * int(match.group(1)) / int(match.group(2)):.1f}",
    PwrGatedDyn=f"{g['P_dynamic_run_W'] * 1e3:.1f}", PwrBypassDyn=f"{by['P_dynamic_run_W'] * 1e3:.1f}",
    PwrGatedTot=f"{g['P_total_run_W'] * 1e3:.0f}", PwrBypassTot=f"{by['P_total_run_W'] * 1e3:.0f}",
    PwrStatic=f"{g['P_static_W'] * 1e3:.0f}", PwrStopDyn=f"{st['P_dynamic_W'] * 1e6:.0f}",
    PwrPS=f"{g['P_PS7_W_vectorless']:.3f}", PwrBoardStatic=f"{g['P_device_static_board_W'] * 1e3:.0f}",
    EBoardStaticJ=f"{g['P_device_static_board_W'] * 4.0:.2f}",
    PwrChipGated=f"{g['P_chip_W']:.3f}", PwrChipBypass=f"{by['P_chip_W']:.3f}",
    TBusyGatedUs=f"{g['t_busy_per_window_s'] * 1e6:.1f}", TBusyBypassUs=f"{by['t_busy_per_window_s'] * 1e6:.0f}",
    TBusyGatedAllUs=f"{g24['t_busy_per_window_s'] * 1e6:.1f}",
    EPLGatedUJ=f"{g['E_PL_dynamic_per_window_J'] * 1e6:.2f}", EPLBypassUJ=f"{by['E_PL_dynamic_per_window_J'] * 1e6:.1f}",
    EPLGatedAllUJ=f"{g24['E_PL_dynamic_per_window_J'] * 1e6:.2f}", EPLGatedAllUpUJ=f"{g24['E_PL_dynamic_per_window_J_upper'] * 1e6:.2f}",
    EStaticMJ=f"{g['E_PL_static_per_window_J'] * 1e3:.0f}",
    EChipGatedMJ=f"{g['E_chip_per_window_J_all24'] * 1e3:.2f}", EChipBypassMJ=f"{by['E_chip_per_window_J_all24'] * 1e3:.2f}",
    ECosPLMJ=f"{cos['E_PL_dynamic_per_window_J'] * 1e3:.1f}",
    RatioChipGated=fmt_int(rt["E_chip_coscnn_over_gated"]), RatioChipBypass=fmt_int(rt["E_chip_coscnn_over_bypass"]),
    RatioPLGate=f"{rt['E_PL_dyn_bypass_over_gated_all24']:.1f}", RatioPLGateChb=f"{rt['E_PL_dyn_bypass_over_gated']:.1f}",
    RatioPLCos=fmt_int(rt["E_PL_dyn_coscnn_over_gated_all24"]), RatioLatCos=fmt_int(rt["latency_coscnn_over_board_gated"]),
)
# Earlier design without clock gate and BRAM read enables (archived in hardware/power/v1_nocg/)
v1 = json.loads((P1 / "hardware" / "power" / "v1_nocg" / "core_power_summary.json").read_text())
macros["PwrIdleNoCgDyn"] = f"{v1['idle']['P_dynamic_W'] * 1e3:.0f}"

# Per-recording board table for the supplement
tb = ["% generated by paper/scripts/hw_results.py -- do not edit",
      r"\begin{tabular}{lrrrrrr}", r"\toprule",
      r"Recording & Windows & Mismatches & Gate on (\%) & Mean cycles (bypass) & Max cycles & ms/window (gated) \\",
      r"\midrule"]
for r in rows:
    rec = re.sub(r"chb(\d\d)", r"chb~\1", r["vector"].split("_f0_")[1].replace("_", r"\_"))
    tb.append(f"{rec} & {r['windows']:,} & {r['bypass_mismatch'] + r['gated_mismatch']} & {100 * r['duty']:.1f} & "
              f"{r['cyc_mean_bypass']:,.0f} & {r['cyc_max_bypass']:,} & {r['ms_per_window_gated']:.3f} \\\\")
tb += [r"\midrule", f"All & {tot['windows']:,} & {tot['mismatched_windows']} & {100 * tot['duty']:.1f} & "
       f"{cyc_byp:,.0f} & {tot['max_core_cycles']:,} & {ms_gat:.3f} \\\\", r"\bottomrule", r"\end{tabular}"]
(OUT.parent / "tab_board.tex").write_text("\n".join(tb) + "\n")

lines = ["% generated by paper/scripts/hw_results.py -- do not edit"]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
OUT.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
