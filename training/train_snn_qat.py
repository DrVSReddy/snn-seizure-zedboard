"""Quantization-aware training (QAT) of the SNN, with a bit-exact integer reference model.

Same folds, training set, encoder, gate, alarm rule and metrics as train_snn.py; only the
arithmetic of the network changes. Output columns match train_snn.py, so
threshold_calibration.py and aggregate scripts work on these runs too.

    python train_snn_qat.py --patient chb01 --delta 1.0 --hidden 128 64 --wbits 8

Integer arithmetic (what the RTL implements), per layer l:
  * weights   W_int = clip(round(W * 2^m), -(2^(b-1)-1), 2^(b-1)-1), b = --wbits;
              m = floor(log2(qmax / max|W|)), so the scale is a power of two;
  * threshold theta_int = 2^m (theta = 1 in float units), i.e. a fixed bit position;
  * membrane  u[t] = u[t-1] - (u[t-1] >> k) + sum_j W_int[:, j] * s_j[t] - theta_int * s_out[t-1]
              (>> is an arithmetic shift, i.e. floor division by 2^k);
  * spike     s_out[t] = (u[t] >= theta_int);
  * readout   d = sum_i (Wo_int[1, i] - Wo_int[0, i]) * count_i, count_i = spikes of neuron i in the
              window; p = sigmoid(d / (2^m_out * T)). An alarm threshold on p maps to an integer
              threshold on d, so the hardware never computes the sigmoid.

During training the same forward pass runs in floating point on values that are exact multiples
of 2^-m (powers of two are exact in float32), with straight-through estimators for round() and
floor(). After training, the integer model (numpy, int64) is run on the test data and its outputs
are the reported results; the float QAT forward is compared with it window by window.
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
from train_snn import SpikeFn, encode


# ---------------------------------------------------------------- quantization

def pow2_exponent(w, qmax):
    """m such that max|w| * 2^m <= qmax with m as large as possible."""
    return int(np.floor(np.log2(qmax / max(float(w.abs().max()), 1e-12))))


def ste_round(x):
    return x + (torch.round(x) - x).detach()


def ste_floor(x):
    return x + (torch.floor(x) - x).detach()


class QLinear(nn.Linear):
    """Bias-free linear layer with power-of-two fake quantization of the weights."""

    def __init__(self, a, b, qmax):
        super().__init__(a, b, bias=False)
        self.qmax = qmax

    def exponent(self):
        return pow2_exponent(self.weight.detach(), self.qmax)

    def qweight(self):
        m = self.exponent()
        scale = 2.0 ** m
        return torch.clamp(ste_round(self.weight * scale), -self.qmax, self.qmax) / scale, m

    def forward(self, x):
        w, _ = self.qweight()
        return x @ w.t()

    def int_weights(self):
        m = self.exponent()
        w = torch.clamp(torch.round(self.weight.detach() * 2.0 ** m), -self.qmax, self.qmax)
        return w.cpu().numpy().astype(np.int64), m


class QSNN(nn.Module):
    """LIF network whose float forward equals the integer model (see module docstring)."""

    def __init__(self, n_in, hidden, beta_shift, wbits):
        super().__init__()
        qmax = 2 ** (wbits - 1) - 1
        sizes = (n_in,) + tuple(hidden)
        self.fc = nn.ModuleList(QLinear(a, b, qmax) for a, b in zip(sizes[:-1], sizes[1:]))
        self.out = QLinear(sizes[-1], 2, qmax)
        self.k = beta_shift

    def forward(self, s, return_rates=False):
        rates = []
        for fc in self.fc:
            cur = fc(s)
            scale = 2.0 ** fc.exponent()  # theta_int; u * scale is the integer membrane
            u = torch.zeros_like(cur[:, 0])
            prev = torch.zeros_like(u)
            out = []
            for t in range(cur.shape[1]):
                leak = ste_floor(u * scale / 2 ** self.k) / scale
                u = u - leak + cur[:, t] - prev.detach()
                prev = SpikeFn.apply(u - 1.0)
                out.append(prev)
            s = torch.stack(out, dim=1)
            rates.append(s.mean())
        logits = self.out(s.mean(dim=1))
        return (logits, rates) if return_rates else logits

    def export(self):
        """Integer weights and exponents for the reference model and the RTL."""
        layers = [fc.int_weights() for fc in self.fc]
        wo, mo = self.out.int_weights()
        return {"W": [w for w, _ in layers], "m": [m for _, m in layers], "Wo": wo, "mo": mo, "k": self.k}


def int_forward(q, s, batch=4096):
    """Bit-exact integer model. s: (n, T, n_in) uint8 spike counts.

    Returns the readout difference d (int64), p = sigmoid(d / (2^mo * T)), the maximum |u| seen
    in each layer (for register sizing) and the mean spikes per neuron per step of each layer.
    """
    n, T, _ = s.shape
    wd = (q["Wo"][1] - q["Wo"][0]).astype(np.int64)
    d_all, umax, spikes = [], np.zeros(len(q["W"]), dtype=np.int64), np.zeros(len(q["W"]))
    for i in range(0, n, batch):
        x = s[i : i + batch].astype(np.int64)
        for l, (W, m) in enumerate(zip(q["W"], q["m"])):
            cur = x @ W.T  # (b, T, out): one weight add per input spike
            theta = 1 << m
            u = np.zeros(cur[:, 0].shape, dtype=np.int64)
            prev = np.zeros_like(u)
            out = np.zeros(cur.shape, dtype=np.int64)
            for t in range(T):
                u = u - (u >> q["k"]) + cur[:, t] - theta * prev
                prev = (u >= theta).astype(np.int64)
                out[:, t] = prev
                umax[l] = max(umax[l], int(np.abs(u).max()))
            spikes[l] += out.mean(axis=(1, 2)).sum()
            x = out
        d_all.append(x.sum(axis=1) @ wd)
    d = np.concatenate(d_all)
    p = 1.0 / (1.0 + np.exp(-d / (2.0 ** q["mo"] * T)))
    return d, p, umax, spikes / n


def train_fold(s, y, args, seed):
    torch.manual_seed(seed)
    dev = torch.device(args.device)
    model = QSNN(s.shape[2], tuple(args.hidden), args.beta_shift, args.wbits).to(dev)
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
def float_probs(model, s, batch=1024):
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(s), batch):
        x = torch.from_numpy(s[i : i + batch]).float().to(dev)
        out.append(torch.softmax(model(x), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", default="chb01")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--neg-ratio", type=int, default=5)
    ap.add_argument("--seizure-stride", type=float, default=0.5)
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--bin", type=int, default=8)
    ap.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
    ap.add_argument("--beta-shift", type=int, default=3)
    ap.add_argument("--wbits", type=int, default=8, help="signed weight bits (incl. sign)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-folds", type=int, default=None, help="smoke tests only")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--gate-qs", type=float, nargs="*", default=[])
    ap.add_argument("--save-probs", action="store_true")
    ap.add_argument("--channels", nargs="+", default=None)
    ap.add_argument("--device", default="cpu", help="cpu or cuda; record of the device is kept in config.json")
    args = ap.parse_args()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic cuBLAS
    make_deterministic(args.threads)
    meta = json.loads((PROC / "meta.json").read_text())
    fs, window_s = meta["fs"], meta["window_s"]
    ch_idx = channel_indices(meta, args.channels)
    win = int(fs * window_s)
    index = {k: r for k, r in load_index().items() if r["patient"] == args.patient}

    run_name = args.run_name or f"snnq{args.wbits}_{args.patient}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = ROOT / "results" / run_name
    run_dir.mkdir(parents=True)
    env = environment(index)
    env["snn_qat_script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    env["device"] = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu"
    (run_dir / "config.json").write_text(json.dumps({"args": vars(args), "data": meta, "environment": env}, indent=2))

    rows = []
    rng = np.random.default_rng(args.seed)
    for fold, (held, train_keys, test_keys) in enumerate(leave_one_seizure_recording_out(index, args.patient)):
        if args.max_folds is not None and fold >= args.max_folds:
            break
        assert_disjoint(train_keys, test_keys)
        t0 = time.time()
        x, y = build_train_set(index, train_keys, args.seizure_stride, args.neg_ratio, fs, win, rng, ch_idx)
        thr = args.delta * (x.std(axis=(0, 2)) + 1e-6)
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
            gated = {q: [0, 0, [], 0] for q in args.gate_qs}
        model = train_fold(s, y, args, args.seed + fold)
        q = model.export()
        (run_dir / "weights").mkdir(exist_ok=True)
        np.savez_compressed(run_dir / "weights" / f"fold{fold:02d}.npz", **{f"W{i}": w for i, w in enumerate(q["W"])},
                            m=np.array(q["m"]), Wo=q["Wo"], mo=q["mo"], k=q["k"], enc_thr=thr,
                            **({"gate_w": gate_w} if args.gate_qs else {}))

        probs, labels = [], []
        detected = n_seizures = false_alarms = 0
        latencies, hours, in_spikes, n_win = [], 0.0, 0.0, 0
        rate_sum, umax, max_dp = None, np.zeros(len(q["W"]), dtype=np.int64), 0.0
        for key in test_keys:
            rec = load_recording(index, key, ch_idx)
            st = encode(rec["x"], thr, args.bin)
            d, p, um, r = int_forward(q, st)
            max_dp = max(max_dp, float(np.abs(float_probs(model, st) - p).max()))
            umax = np.maximum(umax, um)
            in_spikes += float(st.sum(dtype=np.int64))
            rate_sum = r * len(p) if rate_sum is None else rate_sum + r * len(p)
            n_win += len(p)
            probs.append(p)
            labels.append(rec["y"])
            if args.gate_qs:
                c = st.shape[2] // 2
                f = st.sum(axis=1, dtype=np.int64)
                g = (f[:, :c] + f[:, c:]) @ gate_w
                for qq, acc in gated.items():
                    on = g >= gate_thr[qq]
                    a = alarms_from_probs(np.where(on, p, 0.0), args.threshold, args.k, args.n)
                    dd, lat, fa = event_metrics(a, rec["t_start"], window_s, index[key]["seizures_s"])
                    acc[0] += dd; acc[1] += fa; acc[2] += lat; acc[3] += int(on.sum())
            if args.save_probs:
                (run_dir / "probs").mkdir(exist_ok=True)
                np.savez_compressed(run_dir / "probs" / f"fold{fold:02d}_{key}.npz", p=p, d=d, y=rec["y"],
                                    t_start=rec["t_start"], **({"gate": g} if args.gate_qs else {}))
            alarm = alarms_from_probs(p, args.threshold, args.k, args.n)
            dd, lat, fa = event_metrics(alarm, rec["t_start"], window_s, index[key]["seizures_s"])
            detected += dd
            n_seizures += len(index[key]["seizures_s"])
            latencies += lat
            false_alarms += fa
            hours += len(p) * window_s / 3600

        p, lab = np.concatenate(probs), np.concatenate(labels)
        pred = p >= args.threshold
        rates = rate_sum / n_win
        row = {
            "fold": fold, "held_out": held, "test_recordings": "+".join(test_keys),
            "train_pos": int(y.sum()), "train_neg": int((y == 0).sum()),
            "win_sensitivity": float(pred[lab == 1].mean()) if (lab == 1).any() else float("nan"),
            "win_specificity": float((~pred[lab == 0]).mean()),
            "auc": float(roc_auc_score(lab, p)) if 0 < lab.sum() < len(lab) else float("nan"),
            "seizures": n_seizures, "detected": detected,
            "latency_s": float(np.mean(latencies)) if latencies else float("nan"),
            "false_alarms": false_alarms, "test_hours": hours, "fa_per_hour": false_alarms / hours,
            "input_spikes_per_window": in_spikes / n_win,
            **{f"rate_l{i + 1}": float(v) for i, v in enumerate(rates)},
            "train_time_s": time.time() - t0,
            "w_exponents": " ".join(map(str, q["m"] + [q["mo"]])),
            "u_max": " ".join(map(str, umax)),
            "float_int_max_abs_dp": max_dp,
        }
        if args.gate_qs:
            row["gate_weights"] = " ".join(map(str, gate_w))
            for qq, (dd, fa, lat, on) in gated.items():
                t = f"q{qq:g}"
                row[f"gate_thr_{t}"] = gate_thr[qq]
                row[f"gate_duty_{t}"] = on / n_win
                row[f"gated_detected_{t}"] = dd
                row[f"gated_false_alarms_{t}"] = fa
                row[f"gated_latency_s_{t}"] = float(np.mean(lat)) if lat else float("nan")
        rows.append(row)
        print(f"fold {fold} {held}: AUC {row['auc']:.3f}  detected {detected}/{n_seizures}  "
              f"FA/h {row['fa_per_hour']:.2f}  m {row['w_exponents']}  |u|max {row['u_max']}  "
              f"float-int max|dp| {max_dp:.2e}  ({row['train_time_s']:.0f}s)", flush=True)

    with open(run_dir / "folds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    total_hours = sum(r["test_hours"] for r in rows)
    summary = {
        "patient": args.patient, "wbits": args.wbits, "folds": len(rows),
        "event_sensitivity": sum(r["detected"] for r in rows) / sum(r["seizures"] for r in rows),
        "fa_per_hour": sum(r["false_alarms"] for r in rows) / total_hours,
        "mean_auc": float(np.nanmean([r["auc"] for r in rows])),
        "float_int_max_abs_dp": max(r["float_int_max_abs_dp"] for r in rows),
        "test_hours": total_hours,
    }
    for qq in args.gate_qs:
        t = f"q{qq:g}"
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
