"""Reviewer R1.8: SNN trained with the CNN's optimiser settings (lr 1e-3, batch 64; runs snnlr_*)
against the main SNN (lr 2e-3, batch 128; runs snnm_*), same seeds, same folds, same rules.

Scored with threshold_calibration.py (cross-fold calibration, 2-of-3 alarm rule, any-overlap scoring).

    python compare_r18.py --root ../results_labgpu/results --seeds 0 1
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import threshold_calibration as tc

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = [("SNN no gate", None), ("SNN gate q0", "q0"), ("SNN gate q1", "q1")]
RUNS = [("main (lr 2e-3, batch 128)", "snnm"), ("CNN settings (lr 1e-3, batch 64)", "snnlr")]


def mean_auc(run):
    vals = [float(r["auc"]) for r in csv.DictReader(open(run / "folds.csv")) if r.get("auc") not in (None, "", "nan")]
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "results_labgpu" / "results"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out", default=str(ROOT / "results" / "r18_optimiser_comparison.json"))
    args = ap.parse_args()
    root = Path(args.root)
    out = {}
    for label, prefix in RUNS:
        out[label] = {}
        for s in args.seeds:
            runs = [root / f"{prefix}_{p}_seed{s}" for p in tc.PATIENTS]
            for r in runs:
                assert (r / "summary.json").exists(), r
            entry = {}
            aucs = [a for r in runs for a in mean_auc(r)]
            entry["fold_auc_mean"] = float(np.mean(aucs)) if aucs else None
            entry["n_folds"] = len(aucs)
            for name, q in VARIANTS:
                fixed = np.zeros(4); cal = np.zeros(4)
                for r in runs:
                    folds = tc.load_folds(r, q)
                    fixed += np.sum([tc.score(v, 0.5) for v in folds.values()], axis=0)
                    cal += tc.calibrate(folds)[0]
                entry[name] = {}
                for key, (d, n, fa, h) in (("threshold 0.5", fixed), ("calibrated", cal)):
                    entry[name][key] = {"detected": int(d), "seizures": int(n), "false_alarms": int(fa),
                                        "hours": round(float(h), 2), "sens_pct": 100 * d / n, "fa_per_h": fa / h}
            out[label][f"seed{s}"] = entry
    Path(args.out).write_text(json.dumps(out, indent=2))
    for name, _ in VARIANTS:
        print(f"\n{name} (calibrated)")
        for label, _ in RUNS:
            rows = [out[label][f"seed{s}"][name]["calibrated"] for s in args.seeds]
            per = ", ".join(f"seed{s}: {r['detected']}/{r['seizures']} ({r['sens_pct']:.1f}%) {r['fa_per_h']:.2f} FA/h"
                            for s, r in zip(args.seeds, rows))
            print(f"  {label:34} mean {np.mean([r['sens_pct'] for r in rows]):.1f}% at "
                  f"{np.mean([r['fa_per_h'] for r in rows]):.2f} FA/h   [{per}]")
    print("\nmean fold AUC:", {label: [round(out[label][f'seed{s}']['fold_auc_mean'] or float('nan'), 4) for s in args.seeds]
                                for label, _ in RUNS})
    print("->", args.out)


if __name__ == "__main__":
    main()
