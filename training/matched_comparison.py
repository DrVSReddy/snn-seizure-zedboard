"""Reviewer R2.4 and R2.3 analyses from saved lab-GPU outputs (results_labgpu/results, seeds 0-4); no retraining.

1. Operating curves of the gated SNN (q = 1) and the CNN from one global threshold swept per network,
   and matched-sensitivity / matched-false-alarm points on those curves.
2. Alarm duration and time in warning at the calibrated operating points.
3. Patient-level paired bootstrap of the SNN-CNN difference (patients resampled with replacement).
4. Gated CNN: the gate of the SNN of the same seed applied to the CNN outputs.

    python matched_comparison.py
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from threshold_calibration import PATIENTS, WINDOW_S, K, N, INDEX, calibrate, load_folds, score
from train_baseline import alarms_from_probs

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "results_labgpu" / "results"
SEEDS = [0, 1, 2, 3, 4]
GRID = 1 / (1 + np.exp(-np.linspace(-3, 9, 49)))
out = {}
lines = []


def log(s=""):
    print(s, flush=True); lines.append(s)


def runs(prefix, q):
    return {(pt, s): LAB / f"{prefix}_{pt}_seed{s}" for pt in PATIENTS for s in SEEDS}, q


def load_all(prefix, q):
    return {(pt, s): load_folds(LAB / f"{prefix}_{pt}_seed{s}", q) for pt in PATIENTS for s in SEEDS}


def load_gated_cnn():
    """CNN outputs zeroed where the gate of the same-seed SNN (q = 1) is off."""
    data = {}
    for pt in PATIENTS:
        for s in SEEDS:
            cnn, snn = LAB / f"cnnp_{pt}_seed{s}", LAB / f"snnm_{pt}_seed{s}"
            rows = {int(r["fold"]): r for r in csv.DictReader(open(snn / "folds.csv"))}
            folds, on_h, tot_h = {}, 0.0, 0.0
            for f in sorted((cnn / "probs").glob("fold*.npz")):
                fold = int(f.stem[4:6])
                zc, zs = np.load(f), np.load(snn / "probs" / f.name)
                assert len(zc["p"]) == len(zs["gate"]) and np.allclose(zc["t_start"], zs["t_start"]), f.name
                on = zs["gate"] >= float(rows[fold]["gate_thr_q1"])
                p = np.where(on, zc["p"].astype(np.float64), 0.0)
                folds.setdefault(fold, []).append((p, zc["t_start"], INDEX[f.stem.split("_", 1)[1]]["seizures_s"]))
                on_h += on.sum(); tot_h += len(on)
            data[(pt, s)] = (folds, on_h / tot_h)
    return data


def pooled(data, thr):
    v = np.zeros(4)
    for folds in data.values():
        for recs in folds.values():
            v += score(recs, thr)
    return v  # detected, seizures, false alarms, hours (summed over seeds)


def curve(data):
    c = []
    for t in GRID:
        d, n, fa, h = pooled(data, t)
        c.append((100 * d / n, fa / h))
    return np.array(c)  # sensitivity %, FA/h (means over seeds, pooled over patients)


def fa_at_sens(c, sens):
    o = np.argsort(c[:, 0]); return float(np.interp(sens, c[o, 0], c[o, 1]))


def sens_at_fa(c, fa):
    o = np.argsort(c[:, 1]); return float(np.interp(fa, c[o, 1], c[o, 0]))


def calibrated_counts(data):
    """(patient, seed) -> calibrated (detected, seizures, false alarms, hours), plus warning statistics."""
    cnt, warn_w, warn_h, ev_dur = {}, 0.0, 0.0, []
    for key, folds in data.items():
        v, thrs = calibrate(folds)
        cnt[key] = v
        for k, recs in folds.items():
            for p, t, sz in recs:
                a = alarms_from_probs(p, thrs[k], K, N)
                warn_w += a.sum(); warn_h += len(a)
                i = 0
                while i < len(a):
                    if a[i]:
                        j = i
                        while j + 1 < len(a) and a[j + 1]:
                            j += 1
                        ev_dur.append((j - i + 1) * WINDOW_S); i = j + 1
                    else:
                        i += 1
    return cnt, 100 * warn_w / warn_h, float(np.mean(ev_dur))


def per_patient(cnt):
    d = np.array([[cnt[(pt, s)] for s in SEEDS] for pt in PATIENTS])  # patients x seeds x 4
    return d.mean(axis=1)  # patients x (det, n, fa, h), mean over seeds


def main():
    models = {"SNN": load_all("snnm", "q1"), "CNN": load_all("cnnp", None)}
    gc = load_gated_cnn()
    models["Gated CNN"] = {k: v[0] for k, v in gc.items()}
    duty = {"Gated CNN": 100 * float(np.mean([v[1] for v in gc.values()]))}

    cal = {}
    log("Calibrated operating points (cross-fold calibration), mean over seeds 0-4")
    for m, data in models.items():
        cnt, warn, dur = calibrated_counts(data)
        cal[m] = cnt
        pp = per_patient(cnt)
        d, n, fa, h = pp.sum(axis=0)
        seeds_sens = [100 * sum(cnt[(pt, s)][0] for pt in PATIENTS) / sum(cnt[(pt, s)][1] for pt in PATIENTS) for s in SEEDS]
        seeds_fa = [sum(cnt[(pt, s)][2] for pt in PATIENTS) / sum(cnt[(pt, s)][3] for pt in PATIENTS) for s in SEEDS]
        out[m] = {"sens": 100 * d / n, "sens_sd": float(np.std(seeds_sens, ddof=1)), "fa_h": fa / h,
                  "fa_sd": float(np.std(seeds_fa, ddof=1)), "warning_pct": warn, "mean_alarm_s": dur}
        log(f"  {m:10} sens {100*d/n:5.1f}+-{np.std(seeds_sens, ddof=1):.1f}%  FA/h {fa/h:.3f}+-{np.std(seeds_fa, ddof=1):.3f}  "
            f"time in warning {warn:.2f}%  mean alarm duration {dur:.1f} s")
    log(f"  gate duty (share of windows passing the q = 1 gate): {duty['Gated CNN']:.1f}%")

    log("\nOperating curves from one global threshold (mean over seeds, pooled over patients)")
    curves = {m: curve(d) for m, d in models.items()}
    out["curves"] = {m: c.tolist() for m, c in curves.items()}
    out["matched"] = {}
    for sens in (90.0, 85.0):
        r = {m: fa_at_sens(curves[m], sens) for m in curves}
        out["matched"][f"sens{sens:g}"] = r
        log(f"  matched sensitivity {sens:g}%: FA/h  SNN {r['SNN']:.3f}  CNN {r['CNN']:.3f}  gated CNN {r['Gated CNN']:.3f}")
    for fa in (0.25, 0.5, 1.0):
        r = {m: sens_at_fa(curves[m], fa) for m in curves}
        out["matched"][f"fa{fa:g}"] = r
        log(f"  matched FA {fa:g}/h: sensitivity  SNN {r['SNN']:.1f}  CNN {r['CNN']:.1f}  gated CNN {r['Gated CNN']:.1f}")
    for m in curves:
        log(f"  max sensitivity of {m} on its curve: {curves[m][:, 0].max():.1f}% at FA/h {curves[m][np.argmax(curves[m][:, 0]), 1]:.2f}")

    log("\nPatient-level paired bootstrap, SNN minus CNN (24 patients, 10,000 resamples, 95% interval)")
    rng = np.random.default_rng(0)
    ps, pc = per_patient(cal["SNN"]), per_patient(cal["CNN"])
    n_p = len(PATIENTS)
    B = []
    for _ in range(10000):
        i = rng.integers(0, n_p, n_p)
        a, b = ps[i].sum(axis=0), pc[i].sum(axis=0)
        B.append((100 * a[0] / a[1] - 100 * b[0] / b[1], a[2] / a[3] - b[2] / b[3], (a[2] / a[3]) / (b[2] / b[3])))
    B = np.array(B)
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    out["paired"] = {"sens_diff": [float(np.mean(B[:, 0])), float(lo[0]), float(hi[0])],
                     "fa_diff": [float(np.mean(B[:, 1])), float(lo[1]), float(hi[1])],
                     "fa_ratio": [float(np.median(B[:, 2])), float(lo[2]), float(hi[2])]}
    log(f"  sensitivity difference {np.mean(B[:,0]):+.1f} points (95% interval {lo[0]:+.1f} to {hi[0]:+.1f})")
    log(f"  false-alarm difference {np.mean(B[:,1]):+.3f} FA/h (95% interval {lo[1]:+.3f} to {hi[1]:+.3f})")
    log(f"  false-alarm ratio, median {np.median(B[:,2]):.2f} (95% interval {lo[2]:.2f} to {hi[2]:.2f})")
    s_sens, c_sens = 100 * ps[:, 0] / ps[:, 1], 100 * pc[:, 0] / pc[:, 1]
    s_fa, c_fa = ps[:, 2] / ps[:, 3], pc[:, 2] / pc[:, 3]
    w1 = wilcoxon(s_sens, c_sens, zero_method="wilcox"); w2 = wilcoxon(s_fa, c_fa, zero_method="wilcox")
    out["wilcoxon"] = {"sens_p": float(w1.pvalue), "fa_p": float(w2.pvalue)}
    log(f"  Wilcoxon signed-rank over patients: sensitivity p = {w1.pvalue:.3f}, false alarms p = {w2.pvalue:.4f}")
    log(f"  patients where the SNN has the higher sensitivity {int((s_sens > c_sens).sum())}, equal {int((s_sens == c_sens).sum())}, lower {int((s_sens < c_sens).sum())}; "
        f"lower FA/h {int((s_fa < c_fa).sum())}, equal {int((s_fa == c_fa).sum())}, higher {int((s_fa > c_fa).sum())}")

    (ROOT / "results" / "matched_comparison_labgpu.json").write_text(json.dumps(out, indent=2))
    (ROOT / "results" / "matched_comparison_labgpu.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
