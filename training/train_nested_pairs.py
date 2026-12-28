"""Pair models for nested threshold calibration (reviewer R1.1).

For outer fold k of a patient, the threshold must come from predictions of models that saw neither
test recording of fold k. For every pair of folds (a, b) this script trains one model on all recordings
of the patient except the test recordings of a and b, and scores it on the test recordings of both.
Fold k's calibration set is then {pair(j,k) scored on fold j : j != k}.

    python train_nested_pairs.py --model snn --patient chb01 --seed 0 --device cuda
    python train_nested_pairs.py --model cnn --patient chb01 --seed 0 --device cuda
    python train_nested_pairs.py --model snnq6 --patient chb01 --seed 0 --device cuda   (6-bit QAT, integer readout)

Same hyper-parameters and training-set construction as train_snn.py (delta 1.0, hidden 128 64, gate q0/q1)
and train_baseline.py. Output: results/<run-name>/pairs/pair<a>_<b>_<recording>.npz with p, y, t_start
(and the gate score g and the gate thresholds for the SNN). Resumable: finished pairs are skipped.
"""
import argparse
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

import train_baseline as tb
import train_snn as ts
from splits import assert_disjoint, leave_one_seizure_recording_out, load_index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["snn", "cnn", "snnq6"], required=True)
    ap.add_argument("--patient", default="chb01")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--neg-ratio", type=int, default=5)
    ap.add_argument("--seizure-stride", type=float, default=0.5)
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--bin", type=int, default=8)
    ap.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
    ap.add_argument("--beta-shift", type=int, default=3)
    ap.add_argument("--gate-qs", type=float, nargs="*", default=[0, 1])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-pairs", type=int, default=None, help="smoke tests only")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--pair-start", type=int, default=0, help="run only pairs[start:stop], to split one patient across PCs")
    ap.add_argument("--pair-stop", type=int, default=None)
    args = ap.parse_args()
    # optimizer settings identical to the outer-fold runs of each model
    args.lr, args.batch = (1e-3, 64) if args.model == "cnn" else (2e-3, 128)
    args.wbits = 6  # used by the snnq6 model only (as the reported snnq6_* runs)
    if args.model == "snnq6":
        import train_snn_qat as tq

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    tb.make_deterministic(args.threads)
    meta = json.loads((tb.PROC / "meta.json").read_text())
    fs, window_s = meta["fs"], meta["window_s"]
    win, n_ch = int(fs * window_s), len(meta["channels"])
    index = {k: r for k, r in load_index().items() if r["patient"] == args.patient}
    folds = list(leave_one_seizure_recording_out(index, args.patient))
    all_pairs = list(itertools.combinations(range(len(folds)), 2))
    pairs = all_pairs[: args.max_pairs] if args.max_pairs else all_pairs
    pairs = pairs[args.pair_start: args.pair_stop]  # each pair has its own seed, so the split does not change results

    name = args.run_name or f"nested_{args.model}_{args.patient}_seed{args.seed}"
    out = tb.ROOT / "results" / name / "pairs"
    out.mkdir(parents=True, exist_ok=True)
    (out.parent / "config.json").write_text(json.dumps({"args": vars(args), "n_folds": len(folds)}, indent=2))

    for a, b in pairs:
        done = out / f"pair{a:02d}_{b:02d}.done"
        if done.exists():
            continue
        t0 = time.time()
        test_keys = folds[a][2] + folds[b][2]
        train_keys = [k for k in index if k not in test_keys]
        assert_disjoint(train_keys, test_keys)
        seed = args.seed + 1000 * (a + 1) + b
        rng = np.random.default_rng(seed)
        x, y = tb.build_train_set(index, train_keys, args.seizure_stride, args.neg_ratio, fs, win, rng)
        if args.model == "cnn":
            mean = x.mean(axis=(0, 2), keepdims=True)[0]
            std = x.std(axis=(0, 2), keepdims=True)[0] + 1e-6
            model = tb.train_fold((x - mean) / std, y, n_ch, args, seed)
        else:
            thr = args.delta * (x.std(axis=(0, 2)) + 1e-6)
            s = ts.encode(x, thr, args.bin)
            del x
            from gate_feasibility import linear_weights
            c = s.shape[2] // 2
            f_train = s.sum(axis=1, dtype=np.int64)
            f_train = f_train[:, :c] + f_train[:, c:]
            gate_w = linear_weights(f_train, y)
            g_train = f_train[y == 1] @ gate_w
            gate_thr = {q: float(np.percentile(g_train, q)) for q in args.gate_qs}
            model = tq.train_fold(s, y, args, seed) if args.model == "snnq6" else ts.train_fold(s, y, args, seed)
            qexp = model.export() if args.model == "snnq6" else None
        for k in test_keys:
            rec = tb.load_recording(index, k)
            extra = {}
            if args.model == "cnn":
                p = tb.predict(model, rec["x"], mean, std)
            else:
                st = ts.encode(rec["x"], thr, args.bin)
                if args.model == "snnq6":
                    d_int, p, _, _ = tq.int_forward(qexp, st)   # bit-exact integer model, as deployed
                else:
                    p, _ = ts.predict(model, st)
                f = st.sum(axis=1, dtype=np.int64)
                extra = {"gate": (f[:, :c] + f[:, c:]) @ gate_w,
                         **{f"gate_thr_q{q:g}": gate_thr[q] for q in args.gate_qs}}
            fold_of = a if k in folds[a][2] else b
            np.savez_compressed(out / f"pair{a:02d}_{b:02d}_on{fold_of:02d}_{k}.npz",
                                p=p, y=rec["y"], t_start=rec["t_start"], **extra)
        done.write_text(f"{time.time() - t0:.1f}s")
        print(f"{args.patient} pair ({a},{b}) of {len(folds)} folds: {time.time() - t0:.0f}s", flush=True)
    full = all_pairs[: args.max_pairs] if args.max_pairs else all_pairs
    if all((out / f"pair{a:02d}_{b:02d}.done").exists() for a, b in full):
        (out.parent / "summary.json").write_text(json.dumps({"patient": args.patient, "pairs": len(full)}))


if __name__ == "__main__":
    main()
