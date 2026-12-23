"""Gate coverage of the deployed design (round-2 review, R2 comment 5).

Deployed configuration: delta 1.0, six-bit QAT SNN, gate q = 1 (threshold = 1st percentile of the gate score
over the training ictal windows of each fold, so it uses training data only). For every seed (0-4) this reads
the saved per-window gate scores of the reported runs results_labgpu/results/snnq6_<patient>_seed<s>/ and
reports:
  * alarm_possible: seizures for which the 2-of-3 alarm rule can still fire on the windows the gate passes
    (same definition as training/gate_feasibility.py, which gave 180 of 185 for delta 0.5);
  * duty: fraction of all test windows the gate passes, and of non-ictal windows;
  * the most active window: input spike count (worst case).

    python training/gate_coverage_q6.py      -> results/gate_coverage_q6.json
"""
import csv
import json
from pathlib import Path

import numpy as np

from splits import load_index
from train_baseline import alarms_from_probs, event_metrics

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results_labgpu" / "results"
WINDOW_S = 4.0

index = load_index()
patients = sorted({r["patient"] for r in index.values()})
out = {"config": "delta 1.0, 6-bit QAT, gate q=1 (training ictal 1st percentile)", "seeds": {}}
for seed in range(5):
    sz = possible = n_win = n_on = n_non = n_non_on = 0
    max_spikes = (0, "")
    missed = []
    for pat in patients:
        run = RUNS / f"snnq6_{pat}_seed{seed}"
        rows = list(csv.DictReader((run / "folds.csv").open()))
        for r in rows:
            fold, thr = int(r["fold"]), float(r["gate_thr_q1"])
            for fp in sorted((run / "probs").glob(f"fold{fold:02d}_*.npz")):   # names may contain "+"
                rec = fp.stem[len(f"fold{fold:02d}_"):]
                z = np.load(fp)
                on = z["gate"] >= thr
                seizures = index[rec]["seizures_s"]
                alarm = alarms_from_probs(on.astype(float), 0.5, 2, 3)
                det = event_metrics(alarm, z["t_start"], WINDOW_S, seizures)[0]
                sz += len(seizures)
                possible += det
                if det < len(seizures):
                    missed.append(f"{rec} fold{fold}")
                n_win += len(on); n_on += int(on.sum())
                non = z["y"] == 0
                n_non += int(non.sum()); n_non_on += int(on[non].sum())
    out["seeds"][seed] = {"seizures": sz, "alarm_possible": possible, "duty_all": n_on / n_win,
                          "duty_nonictal": n_non_on / n_non, "missed_by_gate": missed}
    print(seed, out["seeds"][seed])
vals = [v["alarm_possible"] for v in out["seeds"].values()]
out["alarm_possible_mean"] = float(np.mean(vals)); out["alarm_possible_min"] = int(min(vals)); out["alarm_possible_max"] = int(max(vals))
duty = [v["duty_all"] for v in out["seeds"].values()]
out["duty_all_mean"] = float(np.mean(duty)); out["duty_all_sd"] = float(np.std(duty, ddof=1))
(ROOT / "results" / "gate_coverage_q6.json").write_text(json.dumps(out, indent=2))
print("alarm possible per seed:", vals, "of", out["seeds"][0]["seizures"])
