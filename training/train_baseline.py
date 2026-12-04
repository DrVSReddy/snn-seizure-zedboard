"""Float32 1-D CNN baseline with patient-specific leave-one-seizure-out evaluation.

This is the accuracy reference for the SNN/quantized models (EVALUATION_PROTOCOL.md).

    python train_baseline.py --patient chb01

Each fold holds out one seizure recording plus one seizure-free recording.
Training-only augmentation: seizure windows are re-cut from the continuous
signal with a small stride (overlap is allowed only inside the training set).
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from splits import assert_disjoint, leave_one_seizure_recording_out, load_index

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


# ---------------------------------------------------------------- reproducibility

def make_deterministic(threads):
    """Same inputs + same seed + same thread count -> bit-identical results on CPU."""
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def environment(index):
    """Everything needed to re-run this experiment and get the same numbers."""
    pkgs = {}
    for name in ("numpy", "scipy", "mne", "scikit-learn", "torch"):
        try:
            pkgs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pkgs[name] = None
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    data_hash = hashlib.sha256()
    for key in sorted(index):
        data_hash.update((PROC / index[key]["file"]).read_bytes())
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "packages": pkgs,
        "torch_threads": torch.get_num_threads(),
        "train_script_sha256": script_hash,
        "processed_data_sha256": data_hash.hexdigest(),
    }


# ---------------------------------------------------------------- data

def load_recording(index, key, ch_idx=None):
    with np.load(PROC / index[key]["file"]) as z:
        rec = {k: z[k] for k in z.files}
    if ch_idx is not None:  # channel subset, e.g. the 4 temporal channels of a wearable
        rec["x"] = rec["x"][:, ch_idx]
    return rec


def channel_indices(meta, channels):
    """Indices of the requested channel names in the processed data, or None for all channels."""
    if not channels:
        return None
    missing = [c for c in channels if c not in meta["channels"]]
    if missing:
        raise ValueError(f"unknown channels {missing}; available: {meta['channels']}")
    return [meta["channels"].index(c) for c in channels]


def continuous(rec):
    """Undo windowing: (n_win, ch, win) -> (ch, n_win*win)."""
    x = rec["x"]
    return x.transpose(1, 0, 2).reshape(x.shape[1], -1)


def build_train_set(index, keys, seizure_stride_s, neg_ratio, fs, win, rng, ch_idx=None):
    xs_pos, xs_neg = [], []
    for k in keys:
        rec = load_recording(index, k, ch_idx)
        sig = continuous(rec)
        # dense re-cut of seizure segments (training-only augmentation)
        stride = int(seizure_stride_s * fs)
        for start_s, end_s in index[k]["seizures_s"]:
            for s in range(int(start_s * fs), int(end_s * fs) - win + 1, stride):
                xs_pos.append(sig[:, s : s + win])
        neg = np.flatnonzero(rec["seizure_frac"] == 0)
        xs_neg.append(rec["x"][neg])
    x_pos = np.stack(xs_pos)
    x_neg = np.concatenate(xs_neg)
    n_neg = min(len(x_neg), neg_ratio * len(x_pos))
    x_neg = x_neg[rng.choice(len(x_neg), n_neg, replace=False)]
    x = np.concatenate([x_pos, x_neg]).astype(np.float32)
    y = np.concatenate([np.ones(len(x_pos)), np.zeros(len(x_neg))]).astype(np.int64)
    return x, y


# ---------------------------------------------------------------- model

class CNN1D(nn.Module):
    """Small, hardware-friendly 1-D CNN (conv + BN + ReLU + max-pool only)."""

    def __init__(self, n_ch, widths=(32, 32, 64, 64)):
        super().__init__()
        layers, c_in = [], n_ch
        for c_out in widths:
            layers += [
                nn.Conv1d(c_in, c_out, kernel_size=7, padding=3, bias=False),
                nn.BatchNorm1d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(4),
            ]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(c_in, 2)

    def forward(self, x):
        return self.head(self.features(x).mean(dim=-1))


def train_fold(x, y, n_ch, args, seed):
    torch.manual_seed(seed)
    dev = torch.device(args.device)
    model = CNN1D(n_ch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    pos_weight = (y == 0).sum() / max((y == 1).sum(), 1)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([1.0, float(pos_weight)], device=dev))
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    model.train()
    for _ in range(args.epochs):
        perm = torch.randperm(len(xt))  # CPU generator: same order on CPU and GPU
        for i in range(0, len(xt), args.batch):
            idx = perm[i : i + args.batch]
            opt.zero_grad()
            loss_fn(model(xt[idx].to(dev)), yt[idx].to(dev)).backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict(model, x, mean, std, batch=512):
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(x), batch):
        xb = torch.from_numpy(((x[i : i + batch].astype(np.float32)) - mean) / std).to(dev)
        out.append(torch.softmax(model(xb), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- event metrics

def alarms_from_probs(prob, threshold, k, n):
    """k-of-n smoothing: window i alarms if >= k of the last n windows exceed threshold."""
    hit = (prob >= threshold).astype(int)
    csum = np.concatenate([[0], np.cumsum(hit)])
    idx = np.arange(len(hit))
    count = csum[idx + 1] - csum[np.maximum(idx + 1 - n, 0)]
    return count >= k


def event_metrics(alarm, t_start, window_s, seizures):
    """Detections, latency and false-alarm events for one recording."""
    t_end = t_start + window_s
    events = []  # contiguous alarm runs -> (t_first_alarm_end, t_last_end)
    run_start = None
    for i, a in enumerate(alarm):
        if a and run_start is None:
            run_start = i
        if run_start is not None and (not a or i == len(alarm) - 1):
            last = i if a else i - 1
            events.append((t_end[run_start], t_end[last]))
            run_start = None

    detected, latencies = 0, []
    used = set()
    for onset, offset in seizures:
        hits = [j for j, (t0, t1) in enumerate(events) if t0 <= offset and t1 >= onset]
        if hits:
            detected += 1
            used.update(hits)
            latencies.append(max(0.0, events[hits[0]][0] - onset))
    false_alarms = len(events) - len(used)
    return detected, latencies, false_alarms


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", default="chb01")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--neg-ratio", type=int, default=5, help="non-seizure : seizure windows in training")
    ap.add_argument("--seizure-stride", type=float, default=0.5, help="s, training augmentation only")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4, help="fixed CPU threads (part of reproducibility)")
    ap.add_argument("--run-name", default=None, help="results/<run-name>; default is timestamped")
    ap.add_argument("--save-probs", action="store_true", help="save per-window test probabilities")
    ap.add_argument("--channels", nargs="+", default=None,
                    help="channel subset, e.g. F7-T7 T7-P7 F8-T8 T8-P8 (default: all 18)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda; the device is recorded in config.json")
    args = ap.parse_args()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic cuBLAS
    make_deterministic(args.threads)
    meta = json.loads((PROC / "meta.json").read_text())
    fs, window_s = meta["fs"], meta["window_s"]
    ch_idx = channel_indices(meta, args.channels)
    win, n_ch = int(fs * window_s), len(ch_idx) if ch_idx else len(meta["channels"])
    index = {k: r for k, r in load_index().items() if r["patient"] == args.patient}

    run_name = args.run_name or f"baseline_{args.patient}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = ROOT / "results" / run_name
    run_dir.mkdir(parents=True)
    env = environment(index)
    env["device"] = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu"
    config = {"args": vars(args), "data": meta, "environment": env}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    rows = []
    rng = np.random.default_rng(args.seed)
    for fold, (held, train_keys, test_keys) in enumerate(leave_one_seizure_recording_out(index, args.patient)):
        assert_disjoint(train_keys, test_keys)
        t0 = time.time()
        x, y = build_train_set(index, train_keys, args.seizure_stride, args.neg_ratio, fs, win, rng, ch_idx)
        # per-channel normalization from training data only
        mean = x.mean(axis=(0, 2), keepdims=True)[0]
        std = x.std(axis=(0, 2), keepdims=True)[0] + 1e-6
        model = train_fold((x - mean) / std, y, n_ch, args, args.seed + fold)

        probs, labels = [], []
        detected = n_seizures = false_alarms = 0
        latencies, hours = [], 0.0
        for k in test_keys:
            rec = load_recording(index, k, ch_idx)
            p = predict(model, rec["x"], mean, std)
            if args.save_probs:  # per-window outputs, for post-hoc protocol analysis
                (run_dir / "probs").mkdir(exist_ok=True)
                np.savez_compressed(run_dir / "probs" / f"fold{fold:02d}_{k}.npz",
                                    p=p, y=rec["y"], t_start=rec["t_start"])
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
            "held_out": held,
            "test_recordings": "+".join(test_keys),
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
            f"fold {fold} {held}: AUC {row['auc']:.3f}  sens {row['win_sensitivity']:.2f}  "
            f"spec {row['win_specificity']:.4f}  detected {detected}/{n_seizures}  "
            f"latency {row['latency_s']:.1f}s  FA/h {row['fa_per_hour']:.2f}  ({row['train_time_s']:.0f}s)",
            flush=True,
        )

    with open(run_dir / "folds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    total_hours = sum(r["test_hours"] for r in rows)
    lat = [r["latency_s"] for r in rows if not np.isnan(r["latency_s"])]
    summary = {
        "patient": args.patient,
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
