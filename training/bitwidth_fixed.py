"""Bit-width comparison at the fixed threshold 0.5 (no calibration, so independent of the test recordings).

Seed 0, gated SNN (q = 1), floating point and 8-, 6- and 4-bit QAT models (runs snnm, snnq8, snnq6, snnq4),
all 24 cases, 2-of-3 alarm rule and event scoring as in threshold_calibration.py.

    python training/bitwidth_fixed.py   -> results/bitwidth_fixed.txt
"""
from pathlib import Path

import numpy as np

import nested_primary as P
import threshold_calibration as tc

ROOT = Path(__file__).resolve().parents[1]
lines = []
for name, prefix in (("floating point", "snnm"), ("8-bit", "snnq8"), ("6-bit", "snnq6"), ("4-bit", "snnq4")):
    tot = np.zeros(4)
    for pt in tc.PATIENTS:
        for recs in P.outer_folds(pt, 0, prefix, "q1", None).values():
            tot += tc.score(recs, 0.5)
    lines.append(f"{name:15} seed 0, threshold 0.5: detected {int(tot[0])}/{int(tot[1])} ({100 * tot[0] / tot[1]:.1f}%), "
                 f"{int(tot[2])} false alarms in {tot[3]:.1f} h = {tot[2] / tot[3]:.2f} FA/h")
    print(lines[-1])
(ROOT / "results" / "bitwidth_fixed.txt").write_text("\n".join(lines) + "\n")
