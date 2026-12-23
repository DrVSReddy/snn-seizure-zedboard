"""Analysis of the lab GPU runs (results_labgpu/results): 5 float SNN seeds and QAT 8/6/4 bit.

Reads only saved files; no retraining. Threshold calibration uses the same cross-fold rule as
threshold_calibration.py (imported, not copied). Mean +- SD across seeds uses the sample SD (ddof 1).
Every group is first rescored at threshold 0.5 and asserted to reproduce its folds.csv.

    python analyze_labgpu.py            # writes results/labgpu_analysis.txt
"""
import csv
import json
from pathlib import Path

import numpy as np

from threshold_calibration import PATIENTS, calibrate, load_folds, score

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "results_labgpu" / "results"
LAPTOP = ROOT / "results"
SEEDS = [0, 1, 2, 3, 4]
BITS = [8, 6, 4]
GATES = [("no gate", None, ("detected", "false_alarms")),
         ("gate q0", "q0", ("gated_detected_q0", "gated_false_alarms_q0")),
         ("gate q1", "q1", ("gated_detected_q1", "gated_false_alarms_q1"))]
lines = []


def out(s=""):
    print(s, flush=True); lines.append(s)


def rows(run):
    return list(csv.DictReader(open(run / "folds.csv")))


def group(prefix, seed, q=None, cols=GATES[0][2], base=LAB):
    """Pooled metrics of one 24-patient group: threshold 0.5, calibrated, per patient, AUC, duty."""
    fixed, cal, per_pt, thrs = np.zeros(4), np.zeros(4), {}, []
    auc, duty_h, hours = [], 0.0, 0.0
    for pt in PATIENTS:
        run = base / f"{prefix}_{pt}_seed{seed}"
        folds = load_folds(run, q)
        f = np.sum([score(r, 0.5) for r in folds.values()], axis=0)
        rr = rows(run)
        ref = (sum(int(r[cols[0]]) for r in rr), sum(int(r[cols[1]]) for r in rr))
        assert (int(f[0]), int(f[2])) == ref, (run.name, q, f, ref)
        c, t = calibrate(folds)
        fixed += f; cal += c; per_pt[pt] = c; thrs += list(t.values())
        auc += [float(r["auc"]) for r in rr]
        if q:
            duty_h += sum(float(r[f"gate_duty_{q}"]) * float(r["test_hours"]) for r in rr)
        hours += sum(float(r["test_hours"]) for r in rr)
    return dict(fixed=fixed, cal=cal, per_pt=per_pt, auc=float(np.mean(auc)),
                duty=100 * duty_h / hours if q else 100.0, thr=float(np.median(thrs)))


def fmt(v):
    return f"{int(v[0])}/{int(v[1])} ({100*v[0]/v[1]:.1f}%) {v[2]/v[3]:.3f} FA/h"


def msd(x):
    x = np.asarray(x, float)
    return f"{x.mean():.3f} +- {x.std(ddof=1):.3f} [{x.min():.3f}, {x.max():.3f}]"


def main():
    # 1. provenance
    cfgs = [json.loads((d / "config.json").read_text()) for d in sorted(LAB.iterdir())
            if (d / "summary.json").exists()]
    env = lambda k: sorted({c["environment"].get(k, "-") for c in cfgs})
    out(f"Lab GPU runs: {len(cfgs)}  device {env('device')}")
    out(f"  processed data sha256 {[h[:12] for h in env('processed_data_sha256')]}")
    out(f"  snn script sha256 {[h[:12] for h in env('snn_script_sha256')]}")
    out(f"  torch {sorted({c['environment']['packages']['torch'] for c in cfgs})}")
    out("  threshold 0.5 rescoring reproduces every folds.csv used below (asserted)")

    # 2. float SNN, 5 seeds
    res = {(s, g): group("snnm", s, q, cols) for s in SEEDS for g, q, cols in GATES}
    out("\nFloat SNN, lab GPU, per seed (24 patients)")
    for g, _, _ in GATES:
        out(f"  {g}")
        for s in SEEDS:
            r = res[s, g]
            out(f"    seed {s}: thr 0.5 {fmt(r['fixed'])} | calibrated {fmt(r['cal'])} (median thr {r['thr']:.2f})"
                f" | AUC {r['auc']:.3f} | SNN on {r['duty']:.1f}%")
    out("\nFloat SNN, mean +- SD [min, max] over 5 seeds")
    for g, _, _ in GATES:
        for label, name in (("fixed", "thr 0.5"), ("cal", "calibrated")):
            v = [res[s, g][label] for s in SEEDS]
            out(f"  {g:8} {name:10} sensitivity % {msd([100*x[0]/x[1] for x in v])}  FA/h {msd([x[2]/x[3] for x in v])}")
        out(f"  {g:8} AUC {msd([res[s, g]['auc'] for s in SEEDS])}  SNN on % {msd([res[s, g]['duty'] for s in SEEDS])}")

    out("\nPer patient, gate q1 calibrated: detected/seizures FA/h for seeds 0..4")
    for pt in PATIENTS:
        cells = [res[s, "gate q1"]["per_pt"][pt] for s in SEEDS]
        out(f"  {pt}  " + "  ".join(f"{int(c[0])}/{int(c[1])} {c[2]/c[3]:5.2f}" for c in cells))

    # 3. QAT vs float, seed 0
    out("\nQAT (integer model) vs float, seed 0, lab GPU")
    for g, q, cols in GATES:
        out(f"  {g}")
        out(f"    float : thr 0.5 {fmt(res[0, g]['fixed'])} | calibrated {fmt(res[0, g]['cal'])} | AUC {res[0, g]['auc']:.3f} | on {res[0, g]['duty']:.1f}%")
        for b in BITS:
            r = group(f"snnq{b}", 0, q, cols)
            out(f"    {b}-bit : thr 0.5 {fmt(r['fixed'])} | calibrated {fmt(r['cal'])} | AUC {r['auc']:.3f} | on {r['duty']:.1f}%")
    for b in BITS:
        rr = [r for pt in PATIENTS for r in rows(LAB / f"snnq{b}_{pt}_seed0")]
        umax = max(int(x) for r in rr for x in r["u_max"].split())
        dp = max(float(r["float_int_max_abs_dp"]) for r in rr)
        exps = sorted({int(x) for r in rr for x in r["w_exponents"].split()})
        out(f"  {b}-bit: max |u| {umax} (int16 limit 32767), max |p_float - p_int| {dp:.2e}, weight exponents {exps}")

    # 4. lab GPU vs laptop CPU (different hardware: close, not bit-identical)
    out("\nCross-check: lab GPU vs laptop CPU (float SNN, no gate, threshold 0.5)")
    for s in (0, 1):
        lab, lap = res[s, "no gate"], group("snnm", s, base=LAPTOP)
        out(f"  seed {s}: lab {fmt(lab['fixed'])} AUC {lab['auc']:.3f} | laptop {fmt(lap['fixed'])} AUC {lap['auc']:.3f}")

    # 5. CNN reference (laptop CPU)
    out("\nCNN 18 ch reference (laptop CPU)")
    cnn = []
    for s in SEEDS:
        rr = [r for pt in PATIENTS for r in rows(LAPTOP / f"baseline_all_{pt}_seed{s}")]
        v = (sum(int(r["detected"]) for r in rr), sum(int(r["seizures"]) for r in rr),
             sum(float(r["false_alarms"]) for r in rr), sum(float(r["test_hours"]) for r in rr))
        cnn.append((v, np.mean([float(r["auc"]) for r in rr])))
        out(f"  seed {s}: thr 0.5 {fmt(v)}  AUC {cnn[-1][1]:.3f}")
    out(f"  mean +- SD thr 0.5: sensitivity % {msd([100*v[0]/v[1] for v, _ in cnn])}"
        f"  FA/h {msd([v[2]/v[3] for v, _ in cnn])}  AUC {msd([a for _, a in cnn])}")
    c = group("cnnp", 0, base=LAPTOP)
    out(f"  seed 0 (cnnp, saved outputs): thr 0.5 {fmt(c['fixed'])} | calibrated {fmt(c['cal'])} (median thr {c['thr']:.2f})")

    # 6. CNN on the lab GPU (cnnp_*, outputs saved): same device as the SNN rows above
    cseeds = [s for s in SEEDS if all((LAB / f"cnnp_{pt}_seed{s}" / "summary.json").exists() for pt in PATIENTS)]
    out(f"\nCNN 18 ch, lab GPU, seeds with all 24 patients: {cseeds}")
    cp = {s: group("cnnp", s) for s in cseeds}
    for s in cseeds:
        out(f"  seed {s}: thr 0.5 {fmt(cp[s]['fixed'])} | calibrated {fmt(cp[s]['cal'])} (median thr {cp[s]['thr']:.2f})"
            f" | AUC {cp[s]['auc']:.3f}")
    if len(cseeds) > 1:
        for label, name in (("fixed", "thr 0.5"), ("cal", "calibrated")):
            v = [cp[s][label] for s in cseeds]
            out(f"  mean +- SD {name:10} sensitivity % {msd([100*x[0]/x[1] for x in v])}  FA/h {msd([x[2]/x[3] for x in v])}")
        out(f"  AUC {msd([cp[s]['auc'] for s in cseeds])}")

    (LAPTOP / "labgpu_analysis.txt").write_text("\n".join(lines) + "\n")
    print("\nwritten results/labgpu_analysis.txt")


if __name__ == "__main__":
    main()
