"""Reviewer R2.6: 6-bit QAT gated SNN (q = 1) over five seeds, against the floating-point SNN.

Uses the metric code of paper/scripts/snn_results.py (cross-fold calibrated threshold, 2-of-3 alarms),
so seed 0 reproduces Section 3.4 of the paper (169 of 185 seizures, 0.48 FA/h).
Board results (hardware/board/runs/board_summary*.json) are added for completeness.
    .venv/Scripts/python.exe training/qat6_multiseed.py   ->  results/qat6_multiseed.json
"""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper" / "scripts"))
import snn_results as sr  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
out = {"seeds": {}}
for s in SEEDS:
    q6 = sr.seed_group("snnq6", s, "q1")
    fl = sr.seed_group("snnm", s, "q1")
    rr = [r for p in sr.PATIENTS for r in q6["per"][p]["rows"]]
    u = max(max(int(x) for x in r["u_max"].split()) for r in rr)
    tag = "" if s == 0 else f"_seed{s}"
    board = json.load(open(ROOT / "hardware" / "board" / "runs" / f"board_summary{tag}.json"))["total"]
    out["seeds"][s] = dict(
        q6_det=q6["cal"]["det"], sz=q6["cal"]["sz"], q6_sens=q6["cal"]["sens"], q6_fah=q6["cal"]["fa_h"],
        q6_auc=q6["auc"], q6_duty=q6["duty"], q6_umax=u,
        fl_det=fl["cal"]["det"], fl_sens=fl["cal"]["sens"], fl_fah=fl["cal"]["fa_h"],
        board_windows=board["windows"], board_mismatch=board["mismatched_windows"],
        board_overflow=board["overflow_windows"], board_duty=board["duty"])


def msd(k):
    v = [out["seeds"][s][k] for s in SEEDS]
    return [st.mean(v), st.stdev(v)]


out["mean_sd"] = {k: msd(k) for k in ("q6_sens", "q6_fah", "q6_auc", "q6_duty", "fl_sens", "fl_fah", "q6_det", "fl_det")}
out["max_umax"] = max(out["seeds"][s]["q6_umax"] for s in SEEDS)
out["board_total"] = dict(windows=sum(out["seeds"][s]["board_windows"] for s in SEEDS),
                          mismatch=sum(out["seeds"][s]["board_mismatch"] for s in SEEDS),
                          overflow=sum(out["seeds"][s]["board_overflow"] for s in SEEDS))
json.dump(out, open(ROOT / "results" / "qat6_multiseed.json", "w"), indent=1)
for s in SEEDS:
    d = out["seeds"][s]
    print(f"seed {s}: 6-bit {d['q6_det']}/{d['sz']} {100*d['q6_sens']:.1f}% {d['q6_fah']:.2f} FA/h AUC {d['q6_auc']:.3f} "
          f"umax {d['q6_umax']} | float {d['fl_det']} {100*d['fl_sens']:.1f}% {d['fl_fah']:.2f} FA/h | "
          f"board {d['board_windows']} win mis {d['board_mismatch']} ovf {d['board_overflow']}")
m = out["mean_sd"]
print(f"mean: 6-bit {100*m['q6_sens'][0]:.1f}+-{100*m['q6_sens'][1]:.1f}% at {m['q6_fah'][0]:.2f}+-{m['q6_fah'][1]:.2f} FA/h, "
      f"float {100*m['fl_sens'][0]:.1f}+-{100*m['fl_sens'][1]:.1f}% at {m['fl_fah'][0]:.2f}+-{m['fl_fah'][1]:.2f}; "
      f"max |u| {out['max_umax']}; board {out['board_total']}")
