"""Nested calibration as the primary evaluation (round-2 review, R1 comment 1, R2 comments 1, 4, 5).

Every compared variant, seeds 0-4, thresholds from the nested design only (threshold_calibration_nested.py:
the calibration predictions of outer fold k come from pair models that excluded both test recordings).
  SNN no gate, SNN gate q0, SNN gate q1 (floating point), SNN 6-bit gate q1 (deployed, integer readout),
  CNN, gated CNN (CNN outputs zeroed where the SNN gate of the same seed and fold is off).
Reported for all 24 cases, for the 18 non-development cases, and for the 17 cases that also exclude chb21
(same subject as the development case chb01).

Patient-level comparison: subjects resampled with replacement (chb01 and chb21 grouped, 23 subjects),
10,000 resamples, on the nested-calibrated counts (independent of the test recordings).

Retrospective operating curves (one global threshold swept on the test outputs) are also given; they use
the test labels to place the threshold and are labelled as retrospective, not deployable.

    python training/nested_primary.py      -> results/nested_primary.json and results/nested_primary.txt
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import threshold_calibration as tc

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "results_labgpu" / "results"
SEEDS = [0, 1, 2, 3, 4]
DEV = ["chb01", "chb05", "chb06", "chb14", "chb16", "chb22"]
SUBJECT = {p: ("chb01" if p == "chb21" else p) for p in tc.PATIENTS}
SETS = {"all 24 cases": tc.PATIENTS,
        "18 non-development cases": [p for p in tc.PATIENTS if p not in DEV],
        "17 cases (non-development, chb21 also excluded)": [p for p in tc.PATIENTS if p not in DEV + ["chb21"]]}
VARIANTS = [("SNN no gate", "snnm", "nested_snn", None, None), ("SNN gate q0", "snnm", "nested_snn", "q0", None),
            ("SNN gate q1", "snnm", "nested_snn", "q1", None), ("SNN 6-bit gate q1", "snnq6", "nested_snnq6", "q1", None),
            ("CNN", "cnnp", "nested_cnn", None, None), ("gated CNN", "cnnp", "nested_cnn", None, "q1")]
lines = []


def log(s=""):
    print(s, flush=True); lines.append(s)


def outer_folds(pt, seed, prefix, q, gate_from_snn):
    run = LAB / f"{prefix}_{pt}_seed{seed}"
    folds = tc.load_folds(run, q)
    if gate_from_snn:   # gate the CNN with the SNN gate of the same seed and fold
        snn = LAB / f"snnm_{pt}_seed{seed}"
        rows = {int(r["fold"]): r for r in tc.csv.DictReader(open(snn / "folds.csv"))}
        out = defaultdict(list)
        for f in sorted((run / "probs").glob("fold*.npz")):
            fold = int(f.stem[4:6])
            p = np.load(f)["p"].astype(np.float64)
            g = np.load(snn / "probs" / f.name)
            on = g["gate"] >= float(rows[fold][f"gate_thr_{gate_from_snn}"])
            out[fold].append((np.where(on, p, 0.0), g["t_start"], tc.INDEX[f.stem.split("_", 1)[1]]["seizures_s"]))
        return out
    return folds


def pair_sets(pt, seed, prefix, q, gate_from_snn):
    run = LAB / f"{prefix}_{pt}_seed{seed}"
    if not (run / "summary.json").exists():
        return None
    cal = defaultdict(list)
    for f in sorted((run / "pairs").glob("pair*_on*_*.npz")):
        ab, rest = f.stem.split("_on", 1)
        a, b = int(ab[4:6]), int(ab[7:9])
        j, rec = int(rest[:2]), rest[3:]
        k = b if j == a else a
        z = np.load(f)
        p = z["p"].astype(np.float64)
        if q is not None:
            p = np.where(z["gate"] >= float(z[f"gate_thr_{q}"]), p, 0.0)
        if gate_from_snn:
            g = np.load(LAB / f"nested_snn_{pt}_seed{seed}" / "pairs" / f.name)
            p = np.where(g["gate"] >= float(g[f"gate_thr_{gate_from_snn}"]), p, 0.0)
        cal[k].append((p, z["t_start"], tc.INDEX[rec]["seizures_s"]))
    return cal


def nested_counts(pt, seed, v):
    _, prefix, pprefix, q, gsnn = v
    folds = outer_folds(pt, seed, prefix, q, gsnn)
    cal = pair_sets(pt, seed, pprefix, q, gsnn)
    if cal is None:
        return None
    tot = np.zeros(4)
    for k, test in folds.items():
        c = cal.get(k, [])
        thr = max(t for t in tc.GRID if tc.score(c, t)[0] >= tc.score(c, 0.5)[0]) if c else 0.5
        tot += tc.score(test, thr)
    return tot   # detected, seizures, false alarms, hours


def main():
    res = {"sets": {k: v for k, v in SETS.items()}, "variants": {}}
    counts = {}
    for v in VARIANTS:
        name = v[0]
        c = {}
        for seed in SEEDS:
            for pt in tc.PATIENTS:
                r = nested_counts(pt, seed, v)
                if r is None:
                    break
                c[(pt, seed)] = r
        if len(c) < len(SEEDS) * len(tc.PATIENTS):
            log(f"{name}: nested pair models incomplete ({len(c)} of {len(SEEDS) * len(tc.PATIENTS)} patient-seeds), skipped")
            continue
        counts[name] = c
        res["variants"][name] = {}
        log(f"\n{name} (nested calibration, mean +/- s.d. over seeds 0-4)")
        for sname, pts in SETS.items():
            sens, fah = [], []
            for seed in SEEDS:
                d, n, fa, h = np.sum([c[(pt, seed)] for pt in pts], axis=0)
                sens.append(100 * d / n); fah.append(fa / h)
            n_sz = int(np.sum([c[(pt, 0)][1] for pt in pts])); hrs = float(np.sum([c[(pt, 0)][3] for pt in pts]))
            res["variants"][name][sname] = {"sens_mean": float(np.mean(sens)), "sens_sd": float(np.std(sens, ddof=1)),
                                            "fah_mean": float(np.mean(fah)), "fah_sd": float(np.std(fah, ddof=1)),
                                            "seizures": n_sz, "hours": hrs, "sens_per_seed": sens, "fah_per_seed": fah}
            log(f"  {sname:48s} {np.mean(sens):5.1f} +/- {np.std(sens, ddof=1):.1f} %   "
                f"{np.mean(fah):.2f} +/- {np.std(fah, ddof=1):.2f} FA/h   ({n_sz} seizures, {hrs:.1f} h)")

    # subject-level paired bootstrap on nested-calibrated counts (chb01 + chb21 grouped)
    subjects = sorted(set(SUBJECT.values()))
    # one fixed set of resamples (seed 0) shared by every comparison, so each result does not depend on the others
    idx = np.random.default_rng(0).integers(0, len(subjects), size=(10000, len(subjects)))
    res["bootstrap"] = {}
    for a, b in (("SNN 6-bit gate q1", "CNN"), ("SNN gate q1", "CNN")):
        if a not in counts or b not in counts:
            continue
        per = {}
        for nm in (a, b):
            m = np.zeros((len(subjects), 4))
            for pt in tc.PATIENTS:
                m[subjects.index(SUBJECT[pt])] += np.mean([counts[nm][(pt, s)] for s in SEEDS], axis=0)
            per[nm] = m
        A, B = per[a][idx].sum(axis=1), per[b][idx].sum(axis=1)
        ds = 100 * A[:, 0] / A[:, 1] - 100 * B[:, 0] / B[:, 1]
        dfa = A[:, 2] / A[:, 3] - B[:, 2] / B[:, 3]
        ratio = (A[:, 2] / A[:, 3]) / (B[:, 2] / B[:, 3])
        pa, pb = per[a].sum(axis=0), per[b].sum(axis=0)
        point = {"sens_diff": 100 * pa[0] / pa[1] - 100 * pb[0] / pb[1], "fa_diff": pa[2] / pa[3] - pb[2] / pb[3],
                 "fa_ratio": (pa[2] / pa[3]) / (pb[2] / pb[3])}
        ci = {k: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
              for k, x in (("sens_diff", ds), ("fa_diff", dfa), ("fa_ratio", ratio))}
        res["bootstrap"][f"{a} minus {b}"] = {"point": point, "ci95": ci, "subjects": len(subjects)}
        log(f"\nSubject-level paired bootstrap, {a} minus {b} ({len(subjects)} subjects, 10,000 resamples, nested):")
        log(f"  sensitivity {point['sens_diff']:+.1f} points ({ci['sens_diff'][0]:+.1f} to {ci['sens_diff'][1]:+.1f}); "
            f"false alarms {point['fa_diff']:+.2f} FA/h ({ci['fa_diff'][0]:+.2f} to {ci['fa_diff'][1]:+.2f}); "
            f"ratio {point['fa_ratio']:.1f} ({ci['fa_ratio'][0]:.1f} to {ci['fa_ratio'][1]:.1f})")
    (ROOT / "results" / "nested_primary.json").write_text(json.dumps(res, indent=2))
    (ROOT / "results" / "nested_primary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
