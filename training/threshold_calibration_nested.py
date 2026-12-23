"""Nested threshold calibration: compare with the original cross-fold calibration (reviewer R1.1).

Outer results (per-window outputs of the fold models) come from --outer-root, pair-model outputs from
--pair-root (train_nested_pairs.py). For outer fold k the calibration set is, for every j != k, the test
recordings of fold j scored by the pair model that excludes the test recordings of both j and k.
The rule is the one of threshold_calibration.py: the highest grid threshold that detects as many
calibration seizures as the threshold 0.5.

    python threshold_calibration_nested.py --outer-root ../results_labgpu/results --pair-root ../results_labgpu/results --seed 0
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import threshold_calibration as tc

ROOT = Path(__file__).resolve().parents[1]
INDEX = tc.INDEX


def load_pairs(run, gate_q):
    """outer fold k -> list of (p, t_start, seizures) from pair models, scored on the other folds' recordings."""
    cal = defaultdict(list)
    for f in sorted((run / "pairs").glob("pair*_on*_*.npz")):
        stem = f.stem
        ab, rest = stem.split("_on", 1)
        a, b = int(ab[4:6]), int(ab[7:9])
        j, rec = int(rest[:2]), rest[3:]
        k = b if j == a else a  # the other fold of the pair: this prediction calibrates fold k
        z = np.load(f)
        p = z["p"].astype(np.float64)
        if gate_q is not None:
            p = np.where(z["gate"] >= float(z[f"gate_thr_{gate_q}"]), p, 0.0)
        cal[k].append((p, z["t_start"], INDEX[rec]["seizures_s"]))
    return cal


def run_patient(outer, pairs, gate_q):
    folds = tc.load_folds(outer, gate_q)
    cal_sets = load_pairs(pairs, gate_q)
    fixed = np.sum([tc.score(r, 0.5) for r in folds.values()], axis=0)
    orig, _ = tc.calibrate(folds)
    nested = np.zeros(4)
    thrs = {}
    for k, test in folds.items():
        cal = cal_sets.get(k, [])
        if cal:
            ref = tc.score(cal, 0.5)[0]
            thrs[k] = max(t for t in tc.GRID if tc.score(cal, t)[0] >= ref)
        else:
            thrs[k] = 0.5
        nested += tc.score(test, thrs[k])
    return fixed, orig, nested


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outer-root", default=str(ROOT / "results"))
    ap.add_argument("--pair-root", default=str(ROOT / "results"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patients", nargs="*", default=tc.PATIENTS)
    ap.add_argument("--out", default=str(ROOT / "results" / "threshold_calibration_nested_seed0.json"))
    args = ap.parse_args()
    outer_root, pair_root = Path(args.outer_root), Path(args.pair_root)
    models = [("SNN no gate", "snnm", "nested_snn", None), ("SNN gate q0", "snnm", "nested_snn", "q0"),
              ("SNN gate q1", "snnm", "nested_snn", "q1"), ("CNN 18 ch", "cnnp", "nested_cnn", None)]
    result = {}
    for name, op, pp, q in models:
        tot = {k: np.zeros(4) for k in ("fixed", "orig", "nested")}
        used = []
        for pt in args.patients:
            o, p = outer_root / f"{op}_{pt}_seed{args.seed}", pair_root / f"{pp}_{pt}_seed{args.seed}"
            if not (p / "summary.json").exists():
                continue
            for key, v in zip(("fixed", "orig", "nested"), run_patient(o, p, q)):
                tot[key] += v
            used.append(pt)
        if not used:
            continue
        print(f"\n{name}  ({len(used)} patients)")
        result[name] = {"patients": used}
        for key, label in (("fixed", "threshold 0.5"), ("orig", "calibrated (original)"), ("nested", "calibrated (nested)")):
            d, n, fa, h = tot[key]
            result[name][key] = {"detected": int(d), "seizures": int(n), "false_alarms": int(fa), "hours": float(h),
                                 "sens_pct": 100 * d / n, "fa_per_h": fa / h}
            print(f"  {label:24} detected {int(d)}/{int(n)} ({100 * d / n:.1f}%)  FA {int(fa)} in {h:.1f} h = {fa / h:.3f} FA/h")
    Path(args.out).write_text(json.dumps(result, indent=2))
    print("->", args.out)


if __name__ == "__main__":
    main()
