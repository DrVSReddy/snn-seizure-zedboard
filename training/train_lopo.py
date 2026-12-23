"""Float32 1-D CNN baseline with cross-patient leave-one-patient-out (LOPO) evaluation.

    python train_lopo.py --seed 0

Each fold trains on every other subject and tests on all recordings of the held-out
subject (chb01 and chb21 are the same child and are always held out together).
Same model, optimizer, smoothing and event metrics as train_baseline.py.

Memory: all patients do not fit in RAM, so a fixed training pool is built once per run:
  - seizure windows re-cut at --seizure-stride (training-only augmentation), and
  - up to --neg-per-rec seizure-free windows per recording, drawn with --pool-seed.
Each fold then samples neg_ratio x positives from the training subjects' pool with the run seed.
"""

import argparse
import csv
import json
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from splits import assert_disjoint, leave_one_patient_out, load_index
from train_baseline import (
    PROC,
    ROOT,
    alarms_from_probs,
    channel_indices,
    continuous,
    environment,
    event_metrics,
    load_recording,
    make_deterministic,
    predict,
    train_fold,
)


def build_pool(index, seizure_stride_s, neg_per_rec, fs, win, pool_seed, ch_idx):
    """Per recording: augmented seizure windows + a fixed sample of seizure-free windows (float16)."""
    rng = np.random.default_rng(pool_seed)
    stride = int(seizure_stride_s * fs)
    pool = {}
    for k in sorted(index):
        rec = load_recording(index, k, ch_idx)
        sig = continuous(rec)
        pos = [sig[:, s : s + win]
               for start_s, end_s in index[k]["seizures_s"]
               for s in range(int(start_s * fs), int(end_s * fs) - win + 1, stride)]
        neg = np.flatnonzero(rec["seizure_frac"] == 0)
        neg = np.sort(rng.choice(neg, min(neg_per_rec, len(neg)), replace=False))
        pool[k] = (np.stack(pos) if pos else None, rec["x"][neg])
    return pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--neg-ratio", type=int, default=5, help="non-seizure : seizure windows in training")
    ap.add_argument("--seizure-stride", type=float, default=2.0, help="s, training augmentation only")
    ap.add_argument("--neg-per-rec", type=int, default=60, help="seizure-free windows kept per recording")
    ap.add_argument("--pool-seed", type=int, default=12345, help="fixed seed for the negative pool")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4, help="fixed CPU threads (part of reproducibility)")
    ap.add_argument("--channels", nargs="+", default=None,
                    help="channel subset, e.g. F7-T7 T7-P7 F8-T8 T8-P8 (default: all 18)")
    ap.add_argument("--run-name", default=None, help="results/<run-name>; default is timestamped")
    ap.add_argument("--max-folds", type=int, default=None, help="smoke test only: stop after N folds")
    args = ap.parse_args()

    make_deterministic(args.threads)
    meta = json.loads((PROC / "meta.json").read_text())
    fs, window_s = meta["fs"], meta["window_s"]
    ch_idx = channel_indices(meta, args.channels)
    win, n_ch = int(fs * window_s), len(ch_idx) if ch_idx else len(meta["channels"])
    index = load_index()

    run_name = args.run_name or f"lopo_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = ROOT / "results" / run_name
    run_dir.mkdir(parents=True)
    config = {"args": vars(args), "data": meta, "environment": environment(index)}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    t0 = time.time()
    pool = build_pool(index, args.seizure_stride, args.neg_per_rec, fs, win, args.pool_seed, ch_idx)
    print(f"pool built in {time.time() - t0:.0f}s", flush=True)

    rows = []
    rng = np.random.default_rng(args.seed)
    for fold, (subject, train_keys, test_keys) in enumerate(leave_one_patient_out(index)):
        if args.max_folds is not None and fold >= args.max_folds:
            break
        assert_disjoint(train_keys, test_keys)
        t0 = time.time()
        x_pos = np.concatenate([pool[k][0] for k in train_keys if pool[k][0] is not None])
        x_neg = np.concatenate([pool[k][1] for k in train_keys])
        n_neg = min(len(x_neg), args.neg_ratio * len(x_pos))
        x_neg = x_neg[rng.choice(len(x_neg), n_neg, replace=False)]
        x = np.concatenate([x_pos, x_neg]).astype(np.float32)
        y = np.concatenate([np.ones(len(x_pos)), np.zeros(len(x_neg))]).astype(np.int64)
        del x_pos, x_neg
        # per-channel normalization from training data only (in place to save memory)
        mean = x.mean(axis=(0, 2), keepdims=True)[0]
        std = x.std(axis=(0, 2), keepdims=True)[0] + 1e-6
        x -= mean
        x /= std
        model = train_fold(x, y, n_ch, args, args.seed + fold)
        del x

        probs, labels = [], []
        detected = n_seizures = false_alarms = 0
        latencies, hours = [], 0.0
        for k in sorted(test_keys):
            rec = load_recording(index, k, ch_idx)
            p = predict(model, rec["x"], mean, std)
            probs.append(p)
            labels.append(rec["y"])
            alarm = alarms_from_probs(p, args.threshold, args.k, args.n)
            d, lat, fa = event_metrics(alarm, rec["t_start"], window_s, index[k]["seizures_s"])
            detected += d
            n_seizures += len(index[k]["seizures_s"])
            latencies += lat
            false_alarms += fa
            hours += len(p) * window_s / 3600

        p, lab = np.concatenate(probs), np.concatenate(labels)
        pred = p >= args.threshold
        row = {
            "fold": fold,
            "held_out": subject,
            "test_recordings": len(test_keys),
            "train_pos": int(y.sum()),
            "train_neg": int((y == 0).sum()),
            "win_sensitivity": float(pred[lab == 1].mean()) if (lab == 1).any() else float("nan"),
            "win_specificity": float((~pred[lab == 0]).mean()),
            "auc": float(roc_auc_score(lab, p)) if 0 < lab.sum() < len(lab) else float("nan"),
            "seizures": n_seizures,
            "detected": detected,
            "latency_s": float(np.mean(latencies)) if latencies else float("nan"),
            "false_alarms": false_alarms,
            "test_hours": hours,
            "fa_per_hour": false_alarms / hours,
            "train_time_s": time.time() - t0,
        }
        rows.append(row)
        print(
            f"fold {fold} {subject}: AUC {row['auc']:.3f}  sens {row['win_sensitivity']:.2f}  "
            f"spec {row['win_specificity']:.4f}  detected {detected}/{n_seizures}  "
            f"latency {row['latency_s']:.1f}s  FA/h {row['fa_per_hour']:.2f}  ({row['train_time_s']:.0f}s)",
            flush=True,
        )
        # write after every fold so an interrupted run still shows progress
        with open(run_dir / "folds.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    total_hours = sum(r["test_hours"] for r in rows)
    lat = [r["latency_s"] for r in rows if not np.isnan(r["latency_s"])]
    summary = {
        "protocol": "leave-one-patient-out",
        "folds": len(rows),
        "event_sensitivity": sum(r["detected"] for r in rows) / sum(r["seizures"] for r in rows),
        "fa_per_hour": sum(r["false_alarms"] for r in rows) / total_hours,
        "mean_latency_s": float(np.mean(lat)) if lat else None,
        "mean_auc": float(np.nanmean([r["auc"] for r in rows])),
        "mean_win_sensitivity": float(np.nanmean([r["win_sensitivity"] for r in rows])),
        "mean_win_specificity": float(np.mean([r["win_specificity"] for r in rows])),
        "test_hours": total_hours,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"results -> {run_dir}")


if __name__ == "__main__":
    main()
