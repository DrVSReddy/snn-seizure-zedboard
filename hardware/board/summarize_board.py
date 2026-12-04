"""Collect board_check.json of every board run into one table.

    python hardware/board/summarize_board.py            # seed 0 -> board_summary.csv/.json
    python hardware/board/summarize_board.py --seed 3   # seed 3 -> board_summary_seed3.csv/.json
Only runs of the chosen seed are collected. Timer ticks are at CPU/2 =
333.33 MHz (global timer of the Cortex-A9, CPU clock 666.67 MHz from the ZedBoard PS7 preset).
"""
import argparse, csv, json
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"
TICK_HZ = 666.6666e6 / 2
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
SEED = ap.parse_args().seed
TAG = "" if SEED == 0 else f"_seed{SEED}"
rows = []
for f in sorted(RUNS.glob(f"snnq6_chb*_seed{SEED}_f*/board_check.json")):
    r = json.loads(f.read_text())
    info = json.loads((RUNS.parent.parent / "sim" / "vectors" / f.parent.name / "info.json").read_text())
    p0, p1 = r.get("pass0", {}), r.get("pass1", {})
    rows.append({
        "vector": f.parent.name, "finished": r["finished"], "windows": p1.get("windows"),
        "bypass_mismatch": p0.get("mismatched_windows"), "gated_mismatch": p1.get("mismatched_windows"),
        "overflow": (p0.get("overflow_flag_windows") or 0) + (p1.get("overflow_flag_windows") or 0),
        "gate_on": p1.get("gate_on"), "duty": p1["gate_on"] / p1["windows"] if p1 else None,
        "cyc_mean_bypass": p0.get("core_cycles_mean_all"), "cyc_max_bypass": p0.get("core_cycles_max"),
        "cyc_mean_gated": p1.get("core_cycles_mean_all"),
        "ms_per_window_bypass": p0["global_timer_ticks"] / TICK_HZ / p0["windows"] * 1e3 if p0 else None,
        "ms_per_window_gated": p1["global_timer_ticks"] / TICK_HZ / p1["windows"] * 1e3 if p1 else None,
        "weights_sha256": info.get("weights_sha256", "")[:12],
    })
keys = list(rows[0])
with open(RUNS / f"board_summary{TAG}.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
tot = {
    "recordings": len(rows), "all_finished": all(r["finished"] for r in rows),
    "windows": sum(r["windows"] for r in rows),
    "mismatched_windows": sum(r["bypass_mismatch"] + r["gated_mismatch"] for r in rows),
    "overflow_windows": sum(r["overflow"] for r in rows),
    "gate_on": sum(r["gate_on"] for r in rows),
    "max_core_cycles": max(r["cyc_max_bypass"] for r in rows),
}
tot["duty"] = tot["gate_on"] / tot["windows"]
(RUNS / f"board_summary{TAG}.json").write_text(json.dumps({"total": tot, "per_recording": rows}, indent=2))
for r in rows:
    print(f"{r['vector']:34s} win {r['windows']:5d} mis {r['bypass_mismatch']}/{r['gated_mismatch']} ovf {r['overflow']} on {r['gate_on']:4d} "
          f"cyc {r['cyc_mean_bypass']:.0f}/{r['cyc_max_bypass']} ms {r['ms_per_window_bypass']:.3f}/{r['ms_per_window_gated']:.3f}")
print(json.dumps(tot, indent=2))
