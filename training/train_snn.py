"""Event-driven SNN with patient-specific leave-one-seizure-out evaluation.

Same folds, training-set construction, alarm rule and metrics as train_baseline.py,
so the only difference from the CNN reference is the model (see SNN_DESIGN.md).

    python train_snn.py --patient chb01

Pipeline per 4-s window (all choices map directly to hardware):
  1. delta modulator per channel (threshold = delta * channel std from training data)
     -> UP / DOWN spike per sample, at most one per sample, 2*C input lines;
  2. spikes counted in bins of `bin` samples -> T = win / bin time steps;
  3. LIF layers, u[t] = beta*u[t-1] + W s_in[t] - theta*s[t-1], beta = 1 - 2^-k (shift);
  4. readout: logits = W_out (spike count of last layer) / T.

Activity gate (--gate-qs, see gate_feasibility.py): per window, g = w . f with f the 18
per-channel spike counts and w signed 8-bit weights from a class-balanced logistic
regression on the training windows; the SNN output is used only if g >= the q-th
percentile of g over the training seizure windows (otherwise the window counts as
non-seizure). Ungated metrics stay the primary columns; gated ones are added per q.
"""

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from splits import assert_disjoint, leave_one_seizure_recording_out, load_index
from train_baseline import (PROC, ROOT, alarms_from_probs, build_train_set, channel_indices, environment,
                            event_metrics, load_recording, make_deterministic)


# ---------------------------------------------------------------- spike encoder

def delta_encode(x, thr, bin_len):
    """Delta modulator (hardware semantics).

    x: (n, ch, win) float, thr: (ch,) positive thresholds.
    The reference starts at the first sample; per sample, if x - ref >= thr an UP spike
    is emitted and ref += thr, else if ref - x >= thr a DOWN spike and ref -= thr.
    Returns spike counts per bin, uint8 (n, 2*ch, win // bin_len): UP lines then DOWN lines.
    """
    n, c, w = x.shape
    thr = thr.reshape(1, c).astype(np.float32)
    ref = x[:, :, 0].astype(np.float32).copy()
    up = np.zeros((n, c, w), dtype=np.uint8)
    dn = np.zeros((n, c, w), dtype=np.uint8)
    for t in range(1, w):
        xt = x[:, :, t]
        u = xt - ref >= thr
        d = (ref - xt >= thr) & ~u
        ref += thr * u - thr * d
        up[:, :, t] = u
        dn[:, :, t] = d
    s = np.concatenate([up, dn], axis=1)
    return s.reshape(n, 2 * c, w // bin_len, bin_len).sum(axis=3, dtype=np.uint8)


# ---------------------------------------------------------------- model

class SpikeFn(torch.autograd.Function):
    """Heaviside forward, fast-sigmoid surrogate gradient backward."""

    slope = 10.0

    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v >= 0).to(v.dtype)

    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors
        return g / (SpikeFn.slope * v.abs() + 1.0) ** 2


class SNN(nn.Module):
    """Feed-forward LIF network, no biases, threshold 1, reset by subtraction."""

    def __init__(self, n_in, hidden=(64, 32), beta_shift=3):
        super().__init__()
        sizes = (n_in,) + tuple(hidden)
        self.fc = nn.ModuleList(nn.Linear(a, b, bias=False) for a, b in zip(sizes[:-1], sizes[1:]))
        self.out = nn.Linear(sizes[-1], 2, bias=False)
        self.beta = 1.0 - 2.0 ** -beta_shift

    def forward(self, s, return_rates=False):
        """s: (batch, T, n_in) spike counts. Returns logits (and mean spikes per neuron per step)."""
        rates = []
        for fc in self.fc:
            cur = fc(s)  # input current for all steps at once
            u = torch.zeros_like(cur[:, 0])
            prev = torch.zeros_like(u)
            out = []
            for t in range(cur.shape[1]):
                u = self.beta * u + cur[:, t] - prev.detach()
                prev = SpikeFn.apply(u - 1.0)
                out.append(prev)
            s = torch.stack(out, dim=1)
            rates.append(s.mean())
        logits = self.out(s.mean(dim=1))
        return (logits, rates) if return_rates else logits


def train_fold(s, y, args, seed):
    torch.manual_seed(seed)
    dev = torch.device(args.device)
    model = SNN(s.shape[2], tuple(args.hidden), args.beta_shift).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    pos_weight = (y == 0).sum() / max((y == 1).sum(), 1)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([1.0, float(pos_weight)], device=dev))
    st, yt = torch.from_numpy(s), torch.from_numpy(y)
    model.train()
    for _ in range(args.epochs):
        perm = torch.randperm(len(st))  # CPU generator: same order on CPU and GPU
        for i in range(0, len(st), args.batch):
            idx = perm[i : i + args.batch]
            opt.zero_grad()
            loss_fn(model(st[idx].float().to(dev)), yt[idx].to(dev)).backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict(model, s, batch=1024):
    dev = next(model.parameters()).device
    probs, rates = [], []
    for i in range(0, len(s), batch):
        logits, r = model(torch.from_numpy(s[i : i + batch]).float().to(dev), return_rates=True)
        probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        rates.append([float(v) * len(logits) for v in r])
    rates = np.sum(rates, axis=0) / len(s)
    return np.concatenate(probs), rates


def encode(x, thr, bin_len):
    """(n, ch, win) -> (n, T, 2*ch) uint8 spike counts, encoded in chunks to bound memory."""
    out = [delta_encode(x[i : i + 2048], thr, bin_len) for i in range(0, len(x), 2048)]
    return np.ascontiguousarray(np.concatenate(out).transpose(0, 2, 1))


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", default="chb01")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--neg-ratio", type=int, default=5, help="non-seizure : seizure windows in training")
    ap.add_argument("--seizure-stride", type=float, default=0.5, help="s, training augmentation only")
    ap.add_argument("--delta", type=float, default=0.5, help="delta threshold in channel std units")
    ap.add_argument("--bin", type=int, default=8, help="samples per SNN time step")
    ap.add_argument("--hidden", type=int, nargs="+", default=[64, 32])
    ap.add_argument("--beta-shift", type=int, default=3, help="beta = 1 - 2^-k")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4, help="fixed CPU threads (part of reproducibility)")
    ap.add_argument("--max-folds", type=int, default=None, help="smoke tests only")
    ap.add_argument("--run-name", default=None, help="results/<run-name>; default is timestamped")
    ap.add_argument("--gate-qs", type=float, nargs="*", default=[], help="activity-gate percentiles, e.g. 0 1")
    ap.add_argument("--save-probs", action="store_true", help="save per-window outputs and gate scores")
    ap.add_argument("--channels", nargs="+", default=None,
                    help="channel subset, e.g. F7-T7 T7-P7 F8-T8 T8-P8 (default: all 18)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda; the device is recorded in config.json")
    args = ap.parse_args()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic cuBLAS
    make_deterministic(args.threads)
    meta = json.loads((PROC / "meta.json").read_text())
    fs, window_s = meta["fs"], meta["window_s"]
    ch_idx = channel_indices(meta, args.channels)
    win = int(fs * window_s)
    assert win % args.bin == 0, "window length must be a multiple of --bin"
    index = {k: r for k, r in load_index().items() if r["patient"] == args.patient}

    run_name = args.run_name or f"snn_{args.patient}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = ROOT / "results" / run_name
    run_dir.mkdir(parents=True)
    env = environment(index)
    env["snn_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    env["device"] = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu"
    config = {"args": vars(args), "data": meta, "environment": env}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    rows = []
    rng = np.random.default_rng(args.seed)
    for fold, (held, train_keys, test_keys) in enumerate(leave_one_seizure_recording_out(index, args.patient)):
        if args.max_folds is not None and fold >= args.max_folds:
            break
        assert_disjoint(train_keys, test_keys)
        t0 = time.time()
        x, y = build_train_set(index, train_keys, args.seizure_stride, args.neg_ratio, fs, win, rng, ch_idx)
        thr = args.delta * (x.std(axis=(0, 2)) + 1e-6)  # per-channel encoder threshold, training data only
        s = encode(x, thr, args.bin)
        del x
        if args.gate_qs:
            from gate_feasibility import linear_weights
            c = s.shape[2] // 2
            f_train = s.sum(axis=1, dtype=np.int64)
            f_train = f_train[:, :c] + f_train[:, c:]
            gate_w = linear_weights(f_train, y)
            g_train = f_train[y == 1] @ gate_w
            gate_thr = {q: float(np.percentile(g_train, q)) for q in args.gate_qs}
            gated = {q: [0, 0, [], 0] for q in args.gate_qs}  # detected, false alarms, latencies, passed windows
        model = train_fold(s, y, args, args.seed + fold)

        probs, labels = [], []
        detected = n_seizures = false_alarms = 0
        latencies, hours, in_spikes, rate_sum, n_win = [], 0.0, 0.0, None, 0
        for k in test_keys:
            rec = load_recording(index, k, ch_idx)
            st = encode(rec["x"], thr, args.bin)
            p, r = predict(model, st)
            in_spikes += float(st.sum(dtype=np.int64))
            rate_sum = r * len(p) if rate_sum is None else rate_sum + r * len(p)
            n_win += len(p)
            probs.append(p)
            labels.append(rec["y"])
            if args.gate_qs:
                c = st.shape[2] // 2
                f = st.sum(axis=1, dtype=np.int64)
                g = (f[:, :c] + f[:, c:]) @ gate_w
                for q, acc in gated.items():
                    on = g >= gate_thr[q]
                    a = alarms_from_probs(np.where(on, p, 0.0), args.threshold, args.k, args.n)
                    d, lat, fa = event_metrics(a, rec["t_start"], window_s, index[k]["seizures_s"])
                    acc[0] += d; acc[1] += fa; acc[2] += lat; acc[3] += int(on.sum())
            if args.save_probs:
                (run_dir / "probs").mkdir(exist_ok=True)
                np.savez_compressed(run_dir / "probs" / f"fold{fold:02d}_{k}.npz", p=p, y=rec["y"], t_start=rec["t_start"],
                                    **({"gate": g} if args.gate_qs else {}))
            alarm = alarms_from_probs(p, args.threshold, args.k, args.n)
            d, lat, fa = event_metrics(alarm, rec["t_start"], window_s, index[k]["seizures_s"])
            detected += d
            n_seizures += len(index[k]["seizures_s"])
            latencies += lat
            false_alarms += fa
            hours += len(p) * window_s / 3600

        p, lab = np.concatenate(probs), np.concatenate(labels)
        pred = p >= args.threshold
        rates = rate_sum / n_win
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
            "input_spikes_per_window": in_spikes / n_win,
            **{f"rate_l{i + 1}": float(v) for i, v in enumerate(rates)},
            "train_time_s": time.time() - t0,
        }
        if args.gate_qs:
            row["gate_weights"] = " ".join(map(str, gate_w))
            for q, (d, fa, lat, on) in gated.items():
                t = f"q{q:g}"
                row[f"gate_thr_{t}"] = gate_thr[q]
                row[f"gate_duty_{t}"] = on / n_win
                row[f"gated_detected_{t}"] = d
                row[f"gated_false_alarms_{t}"] = fa
                row[f"gated_latency_s_{t}"] = float(np.mean(lat)) if lat else float("nan")
        rows.append(row)
        print(
            f"fold {fold} {held}: AUC {row['auc']:.3f}  sens {row['win_sensitivity']:.2f}  "
            f"spec {row['win_specificity']:.4f}  detected {detected}/{n_seizures}  "
            f"latency {row['latency_s']:.1f}s  FA/h {row['fa_per_hour']:.2f}  "
            f"in-spikes/win {row['input_spikes_per_window']:.0f}  "
            f"rates {' '.join(f'{v:.3f}' for v in rates)}  ({row['train_time_s']:.0f}s)",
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
        "input_spikes_per_window": float(np.mean([r["input_spikes_per_window"] for r in rows])),
        "test_hours": total_hours,
    }
    for q in args.gate_qs:
        t = f"q{q:g}"
        summary[f"gated_{t}"] = {
            "event_sensitivity": sum(r[f"gated_detected_{t}"] for r in rows) / sum(r["seizures"] for r in rows),
            "fa_per_hour": sum(r[f"gated_false_alarms_{t}"] for r in rows) / total_hours,
            "duty": sum(r[f"gate_duty_{t}"] * r["test_hours"] for r in rows) / total_hours,
        }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"results -> {run_dir}")


if __name__ == "__main__":
    main()
