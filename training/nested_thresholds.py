"""Per-fold nested calibration thresholds and counts of every variant (reproduction package, round-3 review).

For each variant of nested_primary.py, case, seed and outer fold: the nested threshold (highest grid value that detects
as many calibration seizures as 0.5, from pair models that excluded both test recordings), and the detections,
seizures, false alarms and test hours of that fold at that threshold. Summing the counts over cases and folds
reproduces results/nested_primary.txt.

    python training/nested_thresholds.py   -> results/nested_thresholds.csv
"""
import csv
from pathlib import Path

import nested_primary as P
import threshold_calibration as tc

ROOT = Path(__file__).resolve().parents[1]
rows = []
for name, prefix, pprefix, q, gsnn in P.VARIANTS:
    for seed in P.SEEDS:
        for pt in tc.PATIENTS:
            folds = P.outer_folds(pt, seed, prefix, q, gsnn)
            cal = P.pair_sets(pt, seed, pprefix, q, gsnn)
            for k in sorted(folds):
                c = cal.get(k, [])
                thr = max(t for t in tc.GRID if tc.score(c, t)[0] >= tc.score(c, 0.5)[0]) if c else 0.5
                d, n, fa, h = tc.score(folds[k], thr)
                rows.append({"variant": name, "case": pt, "subject": P.SUBJECT[pt], "development_case": pt in P.DEV,
                             "seed": seed, "fold": k, "calibration_recordings": len(c), "nested_threshold": thr,
                             "detected": d, "seizures": n, "false_alarms": fa, "test_hours": round(h, 6)})
with open(ROOT / "results" / "nested_thresholds.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "rows -> results/nested_thresholds.csv")
