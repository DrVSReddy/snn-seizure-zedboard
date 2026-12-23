"""How much do common evaluation shortcuts inflate seizure-detection results?

Uses the saved per-window CNN outputs (train_baseline.py --save-probs); no retraining.
The same models are scored under progressively looser rules, as used in parts of the
literature (e.g. Busia et al., TBioCAS 2025):

  R0  strict (ours): seizure recording + one held-out seizure-free recording,
      threshold 0.5, 2-of-3 windows, every alarm outside a seizure is a false alarm
  R1  R0, but only recordings that contain a seizure are tested
  R2  R1 + alarms starting within 15 min after a seizure ends are not false alarms,
      and alarm events less than 10 s apart are merged
  R3  R2 + per-recording threshold calibrated on the first 5 min of the test recording:
      threshold = max(0.5, highest output in that interval), seizure windows excluded.
      This is our approximation of test-record calibration, not a reimplementation.
  SzCORE  R0 recordings scored with the SzCORE event rules (Dan et al., Epilepsia 2024):
      any overlap, 30 s before onset and 60 s after offset tolerated, alarm events less
      than 90 s apart merged, events longer than 5 min split into 5-min events.

Each rule is also applied alone to R0 to isolate its effect.
The script first checks that the reruns reproduce the original runs (folds.csv).

    python protocol_inflation.py
"""

import csv
import json
from pathlib import Path

import numpy as np

from train_baseline import alarms_from_probs

ROOT = Path(__file__).resolve().parents[1]
INDEX = json.loads((ROOT / "data" / "processed" / "index.json").read_text())
WINDOW_S = 4.0
BUSIA9 = ["chb01", "chb02", "chb03", "chb05", "chb07", "chb08", "chb09", "chb10", "chb11"]
ALL24 = [f"chb{i:02d}" for i in range(1, 25)]

RULES = {  # name: (seizure records only, post-ictal tolerance + merge, test-record calibration, SzCORE scoring)
    "R0 strict": (False, False, False, False),
    "R0 + post-ictal tolerance/merge": (False, True, False, False),
    "R0 + test-record calibration": (False, False, True, False),
    "R1 = seizure records only": (True, False, False, False),
    "R2 = R1 + tolerance/merge": (True, True, False, False),
    "R3 = R2 + calibration": (True, True, True, False),
    "R0 + SzCORE scoring": (False, False, False, True),
}


def events_from_alarm(alarm, t_start, merge_s):
    t_end = t_start + WINDOW_S
    events, start = [], None
    for i, a in enumerate(alarm):
        if a and start is None:
            start = i
        if start is not None and (not a or i == len(alarm) - 1):
            last = i if a else i - 1
            events.append([t_end[start], t_end[last]])
            start = None
    merged = []
    for e in events:
        if merged and e[0] - merged[-1][1] < merge_s:
            merged[-1][1] = e[1]
        else:
            merged.append(e)
    return merged


def score_szcore(p, t_start, seizures):
    """SzCORE event scoring of the R0 alarm sequence."""
    events = []
    for a, b in events_from_alarm(alarms_from_probs(p, 0.5, 2, 3), t_start, 90.0):
        while b - a > 300.0:
            events.append([a, a + 300.0])
            a += 300.0
        events.append([a, b])
    near = lambda e, s: e[0] <= s[1] + 60.0 and e[1] >= s[0] - 30.0
    detected = sum(any(near(e, s) for e in events) for s in seizures)
    fa = sum(not any(near(e, s) for s in seizures) for e in events)
    return detected, fa


def score(p, y, t_start, seizures, tolerant, calibrate):
    thr = 0.5
    if calibrate:
        first = (t_start < 300) & (y == 0)
        if first.any():
            thr = max(0.5, float(p[first].max()) + 1e-9)
    alarm = alarms_from_probs(p, thr, 2, 3)
    events = events_from_alarm(alarm, t_start, 10.0 if tolerant else 0.0)
    detected, used = 0, set()
    for onset, offset in seizures:
        hits = [j for j, (a, b) in enumerate(events) if a <= offset and b >= onset]
        if hits:
            detected += 1
            used.update(hits)
    fa = 0
    for j, (a, _) in enumerate(events):
        if j in used:
            continue
        if tolerant and any(offset < a <= offset + 900 for _, offset in seizures):
            continue
        fa += 1
    return detected, fa


def evaluate(prefix, patients, rule):
    sz_only, tolerant, calibrate, szcore = rule
    det = n_sz = fa = 0
    hours = 0.0
    for pt in patients:
        run = ROOT / "results" / f"{prefix}_{pt}_seed0"
        for f in sorted((run / "probs").glob("fold*.npz")):
            rec = f.stem.split("_", 1)[1]
            seizures = INDEX[rec]["seizures_s"]
            if sz_only and not seizures:
                continue
            z = np.load(f)
            if szcore:
                d, a = score_szcore(z["p"], z["t_start"], seizures)
            else:
                d, a = score(z["p"], z["y"], z["t_start"], seizures, tolerant, calibrate)
            det += d
            n_sz += len(seizures)
            fa += a
            hours += len(z["p"]) * WINDOW_S / 3600
    return det, n_sz, fa, hours


def verify(prefix, ref_prefix, patients):
    """Rerun must reproduce the original folds.csv exactly (all columns except time)."""
    bad = []
    for pt in patients:
        a = list(csv.DictReader(open(ROOT / "results" / f"{prefix}_{pt}_seed0" / "folds.csv")))
        b = list(csv.DictReader(open(ROOT / "results" / f"{ref_prefix}_{pt}_seed0" / "folds.csv")))
        strip = lambda rows: [{k: v for k, v in r.items() if k != "train_time_s"} for r in rows]
        if strip(a) != strip(b):
            bad.append(pt)
    return bad


def main():
    sets = [("18 ch, all 24", "cnnp", "baseline_all", ALL24),
            ("18 ch, Busia 9", "cnnp", "baseline_all", BUSIA9),
            ("4 ch, Busia 9", "cnnp4", "ch4", BUSIA9)]
    out = []
    for label, prefix, ref, patients in sets:
        ready = [p for p in patients if (ROOT / "results" / f"{prefix}_{p}_seed0" / "summary.json").exists()]
        if len(ready) < len(patients):
            print(f"## {label}: {len(ready)}/{len(patients)} runs finished, skipped")
            continue
        bad = verify(prefix, ref, patients)
        print(f"## {label} (seed 0) — reproduces original runs: {'yes' if not bad else 'NO: ' + ', '.join(bad)}")
        for name, rule in RULES.items():
            det, n_sz, fa, hours = evaluate(prefix, patients, rule)
            row = {"set": label, "rule": name, "detected": det, "seizures": n_sz,
                   "sensitivity_pct": 100 * det / n_sz, "false_alarms": fa,
                   "test_hours": hours, "fa_per_hour": fa / hours}
            out.append(row)
            print(f"  {name:34} {det:>3}/{n_sz:<3} = {row['sensitivity_pct']:6.2f}%   "
                  f"FA {fa:>4} / {hours:6.1f} h = {row['fa_per_hour']:.3f} /h")
    if out:
        path = ROOT / "results" / "protocol_inflation_seed0.csv"
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        print(f"-> {path}")


if __name__ == "__main__":
    main()
