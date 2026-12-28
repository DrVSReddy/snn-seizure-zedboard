"""Details of the nested-calibration evaluation used in paper v18 (round-2 review).

Uses the nested thresholds of nested_primary.py (calibration predictions of outer fold k from pair models that
excluded both test recordings) and reports, per variant over seeds 0-4:
  per-seed sensitivity and false-alarm rate (range over seeds), mean detection latency, time in warning and
  mean alarm duration, results at the fixed threshold 0.5, per-case means (for the per-case figure), and
  retrospective operating curves (one global threshold swept on the test outputs; these use the test labels
  to place the threshold and are not deployable operating points).
Check: the same code with the original cross-fold calibration must reproduce the published v17 values.

    python training/nested_details.py   -> results/nested_details.json, .txt and results/per_patient_nested.csv
"""
import csv
import json
from pathlib import Path

import numpy as np

import nested_primary as P
import threshold_calibration as tc
from train_baseline import alarms_from_probs, event_metrics

ROOT = Path(__file__).resolve().parents[1]
SEEDS = P.SEEDS
GRID = 1 / (1 + np.exp(-np.linspace(-3, 9, 49)))   # as matched_comparison.py
V = {v[0]: v for v in P.VARIANTS}
lines = []


def log(s=""):
    print(s, flush=True); lines.append(s)


def thresholds(pt, seed, v, mode):
    _, prefix, pprefix, q, gsnn = v
    folds = P.outer_folds(pt, seed, prefix, q, gsnn)
    if mode == "fixed":
        return folds, {k: 0.5 for k in folds}
    if mode == "original":
        return folds, tc.calibrate(folds)[1]
    cal = P.pair_sets(pt, seed, pprefix, q, gsnn)
    thr = {}
    for k in folds:
        c = cal.get(k, [])
        thr[k] = max(t for t in tc.GRID if tc.score(c, t)[0] >= tc.score(c, 0.5)[0]) if c else 0.5
    return folds, thr


def evaluate(v, mode):
    """(patient, seed) -> counts; per seed: latencies, warning windows, alarm durations."""
    cnt, lat, warn, dur = {}, {}, {s: [0, 0] for s in SEEDS}, {s: [] for s in SEEDS}
    for seed in SEEDS:
        for pt in tc.PATIENTS:
            folds, thr = thresholds(pt, seed, v, mode)
            tot = np.zeros(4)
            lat[(pt, seed)] = []
            for k, recs in folds.items():
                for p, t, sz in recs:
                    a = alarms_from_probs(p, thr[k], tc.K, tc.N)
                    d, l, fa = event_metrics(a, t, tc.WINDOW_S, sz)
                    tot += (d, len(sz), fa, len(p) * tc.WINDOW_S / 3600)
                    lat[(pt, seed)].extend(l)
                    warn[seed][0] += int(a.sum()); warn[seed][1] += len(a)
                    i = 0
                    while i < len(a):
                        if a[i]:
                            j = i
                            while j + 1 < len(a) and a[j + 1]:
                                j += 1
                            dur[seed].append((j - i + 1) * tc.WINDOW_S); i = j + 1
                        else:
                            i += 1
            cnt[(pt, seed)] = tot
    return cnt, lat, warn, dur


def summary(cnt, lat, warn, dur):
    sens = [100 * sum(cnt[(p, s)][0] for p in tc.PATIENTS) / sum(cnt[(p, s)][1] for p in tc.PATIENTS) for s in SEEDS]
    fah = [sum(cnt[(p, s)][2] for p in tc.PATIENTS) / sum(cnt[(p, s)][3] for p in tc.PATIENTS) for s in SEEDS]
    # latency as in v17 (paper/scripts/make_figures.py): mean of the per-case mean latencies, then over seeds
    la = [float(np.mean([np.mean(lat[(p, s)]) for p in tc.PATIENTS if lat[(p, s)]])) for s in SEEDS]
    w = 100 * sum(warn[s][0] for s in SEEDS) / sum(warn[s][1] for s in SEEDS)
    d = float(np.mean([x for s in SEEDS for x in dur[s]]))
    return {"sens": [float(np.mean(sens)), float(np.std(sens, ddof=1))], "fah": [float(np.mean(fah)), float(np.std(fah, ddof=1))],
            "sens_per_seed": sens, "fah_per_seed": fah, "latency_s": [float(np.mean(la)), float(np.std(la, ddof=1))],
            "warning_pct": w, "mean_alarm_s": d}


def curve(v):
    """Retrospective curve: one global threshold on the test outputs, pooled over cases and seeds."""
    data = [P.outer_folds(pt, s, v[1], v[3], v[4]) for pt in tc.PATIENTS for s in SEEDS]
    c = []
    for t in GRID:
        x = np.zeros(4)
        for folds in data:
            for recs in folds.values():
                x += tc.score(recs, t)
        c.append((100 * x[0] / x[1], x[2] / x[3]))
    return np.array(c)


def fa_at_sens(c, s):
    o = np.argsort(c[:, 0]); return float(np.interp(s, c[o, 0], c[o, 1]))


def sens_at_fa(c, f):
    o = np.argsort(c[:, 1]); return float(np.interp(f, c[o, 1], c[o, 0]))


def main():
    out = {"check_original": {}, "nested": {}, "fixed": {}, "retrospective": {}, "per_case": {}}
    log("Check: original cross-fold calibration (must match v17: SNN q1 latency 14.1+-0.4 s, warning 0.87%, alarm 25.4 s;"
        " CNN 12.7+-0.6 s, 0.70%, 32.0 s)")
    for name in ("SNN gate q1", "CNN"):
        s = summary(*evaluate(V[name], "original"))
        out["check_original"][name] = s
        log(f"  {name:18} {s['sens'][0]:.1f}+-{s['sens'][1]:.1f}% {s['fah'][0]:.2f}+-{s['fah'][1]:.2f} FA/h  latency "
            f"{s['latency_s'][0]:.1f}+-{s['latency_s'][1]:.1f} s  warning {s['warning_pct']:.2f}%  alarm {s['mean_alarm_s']:.1f} s")

    log("\nNested calibration (deployable thresholds), mean +- s.d. over seeds 0-4, all 24 cases")
    nested_cnt = {}
    for name in V:
        cnt, lat, warn, dur = evaluate(V[name], "nested")
        nested_cnt[name] = cnt
        s = summary(cnt, lat, warn, dur)
        out["nested"][name] = s
        log(f"  {name:18} {s['sens'][0]:.1f}+-{s['sens'][1]:.1f}% {s['fah'][0]:.2f}+-{s['fah'][1]:.2f} FA/h  "
            f"seed range {min(s['fah_per_seed']):.2f}-{max(s['fah_per_seed']):.2f} FA/h  latency {s['latency_s'][0]:.1f}+-"
            f"{s['latency_s'][1]:.1f} s  warning {s['warning_pct']:.2f}%  alarm {s['mean_alarm_s']:.1f} s")
    for a in ("SNN gate q1", "SNN 6-bit gate q1"):
        more = sum(x > y for x, y in zip(out["nested"][a]["sens_per_seed"], out["nested"]["CNN"]["sens_per_seed"]))
        out["nested"][a]["seeds_more_det_than_cnn"] = int(more)
        log(f"  {a}: more detections than the CNN in {more} of 5 seeds")
    ng, gq = out["nested"]["SNN no gate"]["fah"][0], out["nested"]["SNN gate q1"]["fah"][0]
    out["gate_fa_cut_pct"] = 100 * (1 - gq / ng)
    log(f"  gate q1 removes {out['gate_fa_cut_pct']:.0f}% of the false alarms of the ungated SNN (nested)")

    log("\nFixed threshold 0.5 (no calibration)")
    for name in ("SNN 6-bit gate q1",):
        s = summary(*evaluate(V[name], "fixed"))
        out["fixed"][name] = s
        log(f"  {name:18} {s['sens'][0]:.1f}+-{s['sens'][1]:.1f}% {s['fah'][0]:.2f}+-{s['fah'][1]:.2f} FA/h")

    log("\nPer case, nested, mean +- s.d. over seeds (6-bit gated SNN and CNN)")
    rows = []
    for pt in tc.PATIENTS:
        r = {"patient": pt}
        for lab, name in (("SNN", "SNN 6-bit gate q1"), ("CNN", "CNN")):
            c = np.array([nested_cnt[name][(pt, s)] for s in SEEDS])
            se, fa = 100 * c[:, 0] / c[:, 1], c[:, 2] / c[:, 3]
            r.update({f"{lab}_sens_mean": se.mean(), f"{lab}_sens_sd": se.std(ddof=1), f"{lab}_fa_mean": fa.mean(),
                      f"{lab}_fa_sd": fa.std(ddof=1), f"{lab}_fa_count": c[:, 2].mean()})
        rows.append(r)
        log(f"  {pt}  SNN {r['SNN_sens_mean']:5.1f}+-{r['SNN_sens_sd']:4.1f}% {r['SNN_fa_mean']:.2f}+-{r['SNN_fa_sd']:.2f}  "
            f"CNN {r['CNN_sens_mean']:5.1f}+-{r['CNN_sens_sd']:4.1f}% {r['CNN_fa_mean']:.2f}+-{r['CNN_fa_sd']:.2f}")
    with open(ROOT / "results" / "per_patient_nested.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for lab in ("SNN", "CNN"):
        se = np.array([r[f"{lab}_sens_mean"] for r in rows]); fa = np.array([r[f"{lab}_fa_mean"] for r in rows])
        tot_fa = sum(r[f"{lab}_fa_count"] for r in rows)
        chb04 = rows[3][f"{lab}_fa_count"] / tot_fa * 100
        d = {"median_sens": float(np.median(se)), "median_fah": float(np.median(fa)),
             "below80": [r["patient"] for r in rows if r[f"{lab}_sens_mean"] < 80],
             "above1fah": [r["patient"] for r in rows if r[f"{lab}_fa_mean"] > 1],
             "chb04_share_of_fa_pct": chb04}
        out["per_case"][lab] = d
        log(f"  {lab}: median case {d['median_sens']:.1f}% at {d['median_fah']:.2f} FA/h; <80%: {d['below80']}; "
            f">1 FA/h: {d['above1fah']}; chb04 share of false alarms {chb04:.1f}%")

    log("\nRetrospective operating curves (global threshold on test outputs; not deployable), all seeds pooled")
    for name in ("SNN gate q1", "SNN 6-bit gate q1", "CNN", "gated CNN"):
        c = curve(V[name])
        r = {"fa_at_sens90": fa_at_sens(c, 90.0), "sens_at_fa0.5": sens_at_fa(c, 0.5), "curve": c.tolist()}
        out["retrospective"][name] = r
        log(f"  {name:18} FA/h at 90% sensitivity {r['fa_at_sens90']:.2f}; sensitivity at 0.5 FA/h {r['sens_at_fa0.5']:.1f}%")

    (ROOT / "results" / "nested_details.json").write_text(json.dumps(out, indent=1))
    (ROOT / "results" / "nested_details.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
