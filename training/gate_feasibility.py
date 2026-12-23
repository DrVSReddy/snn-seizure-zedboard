"""Can the delta encoder's spike count gate the SNN off during non-seizure EEG?

For every patient-specific fold (same folds and random draws as train_snn.py, so the
encoder thresholds are identical to the SNN runs):
  1. gate threshold G = q-th percentile of the per-window total spike count over the
     training seizure windows (training data only);
  2. on the held-out recordings, a window "passes" if its spike count >= G;
     the SNN only runs on passing windows.
Reported per fold: fraction of non-seizure test windows gated off (SNN work saved),
fraction of seizure test windows that pass, and seizures for which the 2-of-3 alarm
rule is still possible on passing windows (a necessary condition for detection).

Gate statistics (--gates), all computed from the per-channel spike counts f (UP + DOWN,
18 values per window):
  total   sum of f                                   (17 adds)
  max     max of f                                   (17 compares)
  linear  w . f, w = logistic regression on the training windows (class-balanced),
          standardisation folded into w, w quantised to signed 8-bit (18 MACs)

    python gate_feasibility.py --delta 0.5 --run-name gate_d05
    python gate_feasibility.py --delta 0.5 --gates max linear --run-name gate2_d05
"""

import argparse
import csv
import json
import time

import numpy as np
from sklearn.linear_model import LogisticRegression

from splits import assert_disjoint, leave_one_seizure_recording_out, load_index
from train_baseline import PROC, ROOT, alarms_from_probs, build_train_set, event_metrics, load_recording
from train_snn import encode

QS = (0, 1, 5)  # percentiles of training seizure-window spike counts


def channel_counts(x, thr, bin_len):
    """(n, ch, win) -> (n, ch) int64 spikes per channel (UP + DOWN) over the window."""
    s = encode(x, thr, bin_len).sum(axis=1, dtype=np.int64)
    c = s.shape[1] // 2
    return s[:, :c] + s[:, c:]


def linear_weights(f, y):
    """Class-balanced logistic regression on counts; returns signed 8-bit integer weights."""
    mu, sd = f.mean(axis=0), f.std(axis=0) + 1e-9
    lr = LogisticRegression(class_weight="balanced", max_iter=2000).fit((f - mu) / sd, y)
    w = lr.coef_[0] / sd  # bias and mean offset drop out: the gate threshold is a percentile
    return np.round(127 * w / np.abs(w).max()).astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", type=float, default=0.5)
    ap.add_argument("--bin", type=int, default=8)
    ap.add_argument("--neg-ratio", type=int, default=5)
    ap.add_argument("--seizure-stride", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patients", nargs="+", default=None)
    ap.add_argument("--gates", nargs="+", default=["total"], choices=["total", "max", "linear"])
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()

    meta = json.loads((PROC / "meta.json").read_text())
    fs, window_s = meta["fs"], meta["window_s"]
    win = int(fs * window_s)
    full = load_index()
    patients = args.patients or sorted({r["patient"] for r in full.values()})
    run_dir = ROOT / "results" / args.run_name
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps({"args": vars(args), "qs": QS}, indent=2))

    rows = []
    for patient in patients:
        index = {k: r for k, r in full.items() if r["patient"] == patient}
        rng = np.random.default_rng(args.seed)  # same stream as train_snn.py --seed
        for fold, (held, train_keys, test_keys) in enumerate(leave_one_seizure_recording_out(index, patient)):
            assert_disjoint(train_keys, test_keys)
            t0 = time.time()
            x, y = build_train_set(index, train_keys, args.seizure_stride, args.neg_ratio, fs, win, rng)
            thr = args.delta * (x.std(axis=(0, 2)) + 1e-6)
            if "linear" not in args.gates:
                x, y = x[y == 1], y[y == 1]
            f_train = channel_counts(x, thr, args.bin)
            del x
            w = linear_weights(f_train, y) if "linear" in args.gates else None
            stat = {"total": lambda f: f.sum(axis=1), "max": lambda f: f.max(axis=1), "linear": lambda f: f @ w}
            gates = {(g, q): np.percentile(stat[g](f_train[y == 1]), q) for g in args.gates for q in QS}

            counts, labels, recs = [], [], []
            for k in test_keys:
                rec = load_recording(index, k)
                f = channel_counts(rec["x"], thr, args.bin)
                c = {g: stat[g](f) for g in {"total", *args.gates}}
                counts.append(c)
                labels.append(rec["y"])
                recs.append((k, rec["t_start"], c))
            lab = np.concatenate(labels)
            c_all = {g: np.concatenate([c[g] for c in counts]) for g in counts[0]}
            tot = c_all["total"]

            row = {"patient": patient, "fold": fold, "held_out": held,
                   "test_windows": len(lab), "test_seizure_windows": int(lab.sum()),
                   "seizures": sum(len(index[k]["seizures_s"]) for k in test_keys),
                   "median_count_nonseizure": float(np.median(tot[lab == 0])),
                   "median_count_seizure": float(np.median(tot[lab == 1])) if lab.any() else float("nan")}
            if w is not None:
                row["linear_weights"] = " ".join(map(str, w))
            for (gname, q), g in gates.items():
                tag = f"q{q}" if gname == "total" else f"{gname}_q{q}"  # "total" keeps the original column names
                passed = c_all[gname] >= g
                possible = 0
                for k, t_start, c in recs:
                    # 2-of-3 rule fed with "pass" as a probability of 1: can an alarm still fire?
                    alarm = alarms_from_probs((c[gname] >= g).astype(float), 0.5, 2, 3)
                    possible += event_metrics(alarm, t_start, window_s, index[k]["seizures_s"])[0]
                row[f"gate_{tag}"] = float(g)
                row[f"gated_off_nonseizure_{tag}"] = float((~passed[lab == 0]).mean())
                row[f"pass_seizure_{tag}"] = float(passed[lab == 1].mean()) if lab.any() else float("nan")
                row[f"alarm_possible_{tag}"] = possible
            rows.append(row)
            tags = [f"q{q}" if g == "total" else f"{g}_q{q}" for g in args.gates for q in QS]
            print(f"{patient} fold {fold} {held}: median count non-sz {row['median_count_nonseizure']:.0f} "
                  f"sz {row['median_count_seizure']:.0f} | "
                  + " | ".join(f"{t}: off {row[f'gated_off_nonseizure_{t}']:.3f} "
                               f"pass {row[f'pass_seizure_{t}']:.3f} "
                               f"alarm-ok {row[f'alarm_possible_{t}']}/{row['seizures']}" for t in tags)
                  + f"  ({time.time() - t0:.0f}s)", flush=True)

    with open(run_dir / "folds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    n_nonsz = sum(r["test_windows"] - r["test_seizure_windows"] for r in rows)
    n_sz = sum(r["test_seizure_windows"] for r in rows)
    summary = {"folds": len(rows), "seizures": sum(r["seizures"] for r in rows)}
    for t in tags:
        summary[t] = {
            "gated_off_nonseizure": sum(r[f"gated_off_nonseizure_{t}"] * (r["test_windows"] - r["test_seizure_windows"])
                                        for r in rows) / n_nonsz,
            "pass_seizure": sum(r[f"pass_seizure_{t}"] * r["test_seizure_windows"]
                                for r in rows if r["test_seizure_windows"]) / n_sz,
            "alarm_possible": sum(r[f"alarm_possible_{t}"] for r in rows),
        }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
