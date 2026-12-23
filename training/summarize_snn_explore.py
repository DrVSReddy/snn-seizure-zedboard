"""Summary of the SNN design-space exploration (seed 0, development patients).

    python summarize_snn_explore.py

Pooled over the development patients: detected/seizures, false alarms per test hour,
mean input spikes per window. Configurations with missing patients are marked.
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV = ["chb01", "chb05", "chb06", "chb14", "chb16", "chb22"]
TAGS = ["base", "d10", "d025", "h128", "b2", "b4"]


def main():
    print(f"{'config':6} {'pat':>4} {'detected':>9} {'FA/h':>6} {'spikes':>7}  per patient (sens % / FA/h)")
    for tag in TAGS:
        det = sz = fa = 0
        hours, spikes, per = 0.0, [], []
        for p in DEV:
            run = ROOT / "results" / f"snnx_{tag}_{p}"
            if not (run / "summary.json").exists():
                continue
            s = json.loads((run / "summary.json").read_text())
            rows = list(csv.DictReader(open(run / "folds.csv")))
            det += sum(int(r["detected"]) for r in rows)
            sz += sum(int(r["seizures"]) for r in rows)
            fa += sum(int(r["false_alarms"]) for r in rows)
            hours += s["test_hours"]
            spikes.append(s["input_spikes_per_window"])
            per.append(f"{p[3:]}:{100 * s['event_sensitivity']:.0f}/{s['fa_per_hour']:.2f}")
        if not per:
            continue
        mark = "" if len(per) == len(DEV) else " (incomplete)"
        print(f"{tag:6} {len(per):>4} {det:>4}/{sz:<4} {fa / hours:6.2f} {sum(spikes) / len(spikes):7.0f}  "
              + " ".join(per) + mark)


if __name__ == "__main__":
    main()
