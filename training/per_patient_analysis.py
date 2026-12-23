"""Per-patient results of the calibrated gated SNN and the CNN reference (reviewer R2.5).

Reads only saved lab-GPU outputs (results_labgpu/results, seeds 0-4), uses the cross-fold calibration of
threshold_calibration.py, and writes results/per_patient_labgpu.{csv,txt} and a figure.

    python per_patient_analysis.py
"""
import csv
from pathlib import Path

import numpy as np

from threshold_calibration import PATIENTS, calibrate, load_folds

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "results_labgpu" / "results"
SEEDS = [0, 1, 2, 3, 4]
MODELS = {"SNN": ("snnm", "q1"), "CNN": ("cnnp", None)}  # gated SNN (q = 1) and CNN, both calibrated


def per_patient(prefix, q):
    res = {}
    for pt in PATIENTS:
        v = np.array([calibrate(load_folds(LAB / f"{prefix}_{pt}_seed{s}", q))[0] for s in SEEDS])
        res[pt] = v  # seeds x (detected, seizures, false alarms, hours)
    return res


def main():
    data = {m: per_patient(*spec) for m, spec in MODELS.items()}
    rows, lines = [], []
    lines.append("Per patient, calibrated (cross-fold), mean +- SD over seeds 0-4, lab GPU")
    lines.append(f"{'pat':6}{'sz':>4}{'hours':>7} | {'SNN sens %':>14}{'SNN FA/h':>16} | {'CNN sens %':>14}{'CNN FA/h':>16}")
    stats = {m: {"sens": [], "fa": [], "fa_count": []} for m in MODELS}
    for pt in PATIENTS:
        row = {"patient": pt}
        txt = ""
        for m in MODELS:
            v = data[m][pt]
            sens = 100 * v[:, 0] / v[:, 1]
            fa = v[:, 2] / v[:, 3]
            row.update({"seizures": int(v[0, 1]), "hours": round(float(v[0, 3]), 1),
                        f"{m}_sens_mean": sens.mean(), f"{m}_sens_sd": sens.std(ddof=1),
                        f"{m}_fa_mean": fa.mean(), f"{m}_fa_sd": fa.std(ddof=1),
                        f"{m}_fa_min": fa.min(), f"{m}_fa_max": fa.max(), f"{m}_fa_count_mean": v[:, 2].mean()})
            stats[m]["sens"].append(sens.mean()); stats[m]["fa"].append(fa.mean()); stats[m]["fa_count"].append(v[:, 2].mean())
            txt += f" | {sens.mean():6.1f}+-{sens.std(ddof=1):4.1f}{fa.mean():9.2f}+-{fa.std(ddof=1):5.2f}"
        rows.append(row)
        lines.append(f"{pt:6}{row['seizures']:>4}{row['hours']:>7}{txt}")
    lines.append("")
    for m in MODELS:
        s, f, c = (np.array(stats[m][k]) for k in ("sens", "fa", "fa_count"))
        i4 = PATIENTS.index("chb04")
        top3 = np.sort(c)[::-1][:3].sum() / c.sum()
        hours = np.array([r["hours"] for r in rows])
        lines.append(f"{m}: patient-level median sensitivity {np.median(s):.1f}% (IQR {np.percentile(s, 25):.1f}-{np.percentile(s, 75):.1f}); "
                     f"median FA/h {np.median(f):.2f} (IQR {np.percentile(f, 25):.2f}-{np.percentile(f, 75):.2f}); "
                     f"patients with sensitivity <80%: {int((s < 80).sum())}; FA/h >1: {int((f > 1).sum())}; "
                     f"chb04 share of false alarms {100 * c[i4] / c.sum():.1f}%; top-3 patients {100 * top3:.1f}%; "
                     f"pooled FA/h without chb04 {(np.delete(c, i4).sum() / np.delete(hours, i4).sum()):.3f}")
    out = ROOT / "results"
    with open(out / "per_patient_labgpu.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / "per_patient_labgpu.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
