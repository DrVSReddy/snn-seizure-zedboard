"""Cross-fold calibration of the alarm threshold from saved per-window outputs (no retraining).

For test fold k of a patient, the threshold is chosen only from the outputs of the other folds
of the same patient (their held-out recordings, scored by their own models). Those recordings are
part of fold k's training data, so fold k's test recordings never influence its threshold.

Rule (fixed before looking at results): the highest threshold on the grid that detects as many
calibration seizures as the default threshold 0.5. The 2-of-3 alarm rule and strict any-overlap
scoring are unchanged. The same rule is applied to the SNN (ungated and gated) and to the CNN.

    python threshold_calibration.py            # all 24 patients, seed 0
    python threshold_calibration.py --verify   # threshold 0.5 must reproduce folds.csv
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from train_baseline import alarms_from_probs, event_metrics

ROOT = Path(__file__).resolve().parents[1]
INDEX = json.loads((ROOT / "data" / "processed" / "index.json").read_text())
GRID = [round(0.5 + 0.05 * i, 2) for i in range(10)] + [0.97, 0.99]
WINDOW_S, K, N = 4.0, 2, 3
PATIENTS = [f"chb{i:02d}" for i in range(1, 25)]


def load_folds(run, gate_q=None):
    """fold -> list of (p, t_start, seizures); gated outputs are zeroed where the gate is off."""
    rows = {int(r["fold"]): r for r in csv.DictReader(open(run / "folds.csv"))}
    folds = defaultdict(list)
    for f in sorted((run / "probs").glob("fold*.npz")):
        fold = int(f.stem[4:6])
        z = np.load(f)
        p = z["p"].astype(np.float64)
        if gate_q is not None:
            p = np.where(z["gate"] >= float(rows[fold][f"gate_thr_{gate_q}"]), p, 0.0)
        folds[fold].append((p, z["t_start"], INDEX[f.stem.split("_", 1)[1]]["seizures_s"]))
    return folds


def score(recs, thr):
    det = n_sz = fa = 0
    hours = 0.0
    for p, t, sz in recs:
        d, _, a = event_metrics(alarms_from_probs(p, thr, K, N), t, WINDOW_S, sz)
        det += d; fa += a; n_sz += len(sz); hours += len(p) * WINDOW_S / 3600
    return det, n_sz, fa, hours


def calibrate(folds):
    """Per-fold threshold from the other folds; returns pooled (det, n_sz, fa, hours) and thresholds."""
    tot = np.zeros(4)
    thrs = {}
    for k, test in folds.items():
        cal = [r for j, recs in folds.items() if j != k for r in recs]
        if cal:
            ref = score(cal, 0.5)[0]
            thrs[k] = max(t for t in GRID if score(cal, t)[0] >= ref)
        else:
            thrs[k] = 0.5  # single-fold patient: nothing to calibrate on
        tot += score(test, thrs[k])
    return tot, thrs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    models = [("SNN no gate", "snnm", "_seed0", None, ("detected", "false_alarms")),
              ("SNN gate q0", "snnm", "_seed0", "q0", ("gated_detected_q0", "gated_false_alarms_q0")),
              ("SNN gate q1", "snnm", "_seed0", "q1", ("gated_detected_q1", "gated_false_alarms_q1")),
              ("CNN 18 ch", "cnnp", "_seed0", None, ("detected", "false_alarms"))]
    out = []
    for name, prefix, suffix, q, cols in models:
        fixed, cal = np.zeros(4), np.zeros(4)
        per_pt = []
        for pt in PATIENTS:
            run = ROOT / "results" / f"{prefix}_{pt}{suffix}"
            folds = load_folds(run, q)
            f = np.sum([score(r, 0.5) for r in folds.values()], axis=0)
            if args.verify:
                rows = list(csv.DictReader(open(run / "folds.csv")))
                ref = (sum(int(r[cols[0]]) for r in rows), sum(int(r[cols[1]]) for r in rows))
                assert (int(f[0]), int(f[2])) == ref, (name, pt, f, ref)
                continue
            c, thrs = calibrate(folds)
            fixed += f; cal += c
            per_pt.append((pt, f, c, np.median(list(thrs.values()))))
        if args.verify:
            print(f"{name}: threshold 0.5 reproduces folds.csv for all 24 patients")
            continue
        print(f"\n{name}")
        print(f"  {'pat':6} {'0.5 det':>8} {'FA/h':>6} | {'cal det':>8} {'FA/h':>6} {'med thr':>7}")
        for pt, f, c, mt in per_pt:
            print(f"  {pt:6} {int(f[0]):>3}/{int(f[1]):<4} {f[2]/f[3]:6.2f} | {int(c[0]):>3}/{int(c[1]):<4} {c[2]/c[3]:6.2f} {mt:7.2f}")
        for label, v in (("threshold 0.5", fixed), ("calibrated", cal)):
            line = f"{name:12} {label:14} detected {int(v[0])}/{int(v[1])} ({100*v[0]/v[1]:.1f}%)  FA {int(v[2])} in {v[3]:.1f} h = {v[2]/v[3]:.3f} FA/h"
            print("  " + line); out.append(line)
    if not args.verify:
        print("\nSUMMARY"); print("\n".join(out))


if __name__ == "__main__":
    main()
