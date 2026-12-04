"""Export weights and test vectors for the RTL simulation of the integer SNN core.

    python hardware/sim/export_vectors.py --run snnq6_chb01_seed0 --fold 0 --rec chb01_03

Source of truth: the saved run in results_labgpu/results/<run>/ (weights/foldXX.npz and
probs/foldXX_<rec>.npz, i.e. the numbers behind the paper). The script
  1. re-encodes the held-out recording with the same encoder as training (train_snn.encode);
  2. runs the bit-exact integer model (train_snn_qat.int_forward) and a per-window copy of it
     that also counts spikes per layer; both must reproduce the saved readout d exactly;
  3. writes $readmemh files for the testbench (two's complement, one value or word per line).

Output folder: hardware/sim/vectors/<run>_f<fold>_<rec>/
  w1.mem, w2.mem  layer weights, one word per (input j, lane group g) at address j*GROUPS+g,
                  lane i (neuron g*LANES+i) in bits [6i+5:6i]
  wd.mem          readout difference Wo[1]-Wo[0], 8 bit, one per layer-2 neuron
  gw.mem          activity-gate weights, 8 bit, one per channel
  steps.mem       per window 128 lines of 36 x 4-bit spike counts (line 35 in the top digit)
  expected.mem    per window: gate score g, readout d, layer-1 spikes, layer-2 spikes (32 bit each)
  params.mem      n_windows, theta1, theta2, gate threshold (integer), k
  info.json       provenance (run, fold, recording, hashes, gate threshold)
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
from train_baseline import load_recording  # noqa: E402
from train_snn import encode  # noqa: E402
from train_snn_qat import int_forward  # noqa: E402
from splits import load_index  # noqa: E402

LANES = 16
WBITS = 6
T = 128


def hexw(v, bits):
    return format(int(v) & ((1 << bits) - 1), f"0{(bits + 3) // 4}x")


def weight_words(W, lanes, wbits):
    """W: (n_out, n_in) -> list of words, address j*groups+g."""
    n_out, n_in = W.shape
    groups = n_out // lanes
    words = []
    for j in range(n_in):
        for g in range(groups):
            word = 0
            for i in range(lanes):
                word |= (int(W[g * lanes + i, j]) & ((1 << wbits) - 1)) << (wbits * i)
            words.append(format(word, f"0{(lanes * wbits + 3) // 4}x"))
    return words


def per_window(q, s):
    """Integer model, one window at a time, with spike totals per layer (for debugging the RTL)."""
    wd = (q["Wo"][1] - q["Wo"][0]).astype(np.int64)
    out = []
    for w in s.astype(np.int64):
        x, tot = w, []
        for W, m in zip(q["W"], q["m"]):
            theta = 1 << int(m)
            u = np.zeros(W.shape[0], dtype=np.int64)
            prev = np.zeros_like(u)
            sp = np.zeros((T, W.shape[0]), dtype=np.int64)
            for t in range(T):
                u = u - (u >> int(q["k"])) + W @ x[t] - theta * prev
                prev = (u >= theta).astype(np.int64)
                sp[t] = prev
            tot.append(int(sp.sum()))
            x = sp
        out.append((int(x.sum(axis=0) @ wd), *tot))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="snnq6_chb01_seed0")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--rec", default="chb01_03")
    ap.add_argument("--results", default=str(ROOT / "results_labgpu" / "results"))
    args = ap.parse_args()

    run = Path(args.results) / args.run
    wz = np.load(run / "weights" / f"fold{args.fold:02d}.npz")
    pz = np.load(run / "probs" / f"fold{args.fold:02d}_{args.rec}.npz")
    cfg = json.loads((run / "config.json").read_text())["args"]
    assert cfg["wbits"] == WBITS and cfg["bin"] * T == 1024, "export assumes 6-bit weights, bin 8, T 128"
    with open(run / "folds.csv") as f:
        row = [r for r in csv.DictReader(f) if int(r["fold"]) == args.fold][0]
    gate_thr = float(row["gate_thr_q1"])

    q = {"W": [wz["W0"], wz["W1"]], "m": [int(v) for v in wz["m"]], "Wo": wz["Wo"], "mo": int(wz["mo"]),
         "k": int(wz["k"])}
    index = load_index()
    rec = load_recording(index, args.rec)
    s = encode(rec["x"], wz["enc_thr"], cfg["bin"])
    assert s.shape[1:] == (T, 36) and s.max() <= 15

    # Check 1: the integer model on the re-encoded data reproduces the saved d.
    d, _, umax, _ = int_forward(q, s)
    assert np.array_equal(d, pz["d"]), "re-encoded recording does not reproduce the saved readout"
    c = s.shape[2] // 2
    f = s.sum(axis=1, dtype=np.int64)
    g = (f[:, :c] + f[:, c:]) @ wz["gate_w"]
    assert np.array_equal(g, pz["gate"]), "gate score differs from the saved one"
    # Check 2: the per-window model (what the RTL mirrors) gives the same d.
    pw = per_window(q, s)
    assert np.array_equal(np.array([r[0] for r in pw]), d)
    assert all(int(v) < 2 ** 15 for v in umax), f"membrane exceeds 16 bit: {umax}"

    out = ROOT / "hardware" / "sim" / "vectors" / f"{args.run}_f{args.fold}_{args.rec}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "w1.mem").write_text("\n".join(weight_words(q["W"][0], LANES, WBITS)) + "\n")
    (out / "w2.mem").write_text("\n".join(weight_words(q["W"][1], LANES, WBITS)) + "\n")
    wd = q["Wo"][1] - q["Wo"][0]
    (out / "wd.mem").write_text("\n".join(hexw(v, 8) for v in wd) + "\n")
    (out / "gw.mem").write_text("\n".join(hexw(v, 8) for v in wz["gate_w"]) + "\n")
    lines = []
    for w in s:
        for t in range(T):
            lines.append("".join(format(int(v), "x") for v in w[t][::-1]))
    (out / "steps.mem").write_text("\n".join(lines) + "\n")
    (out / "expected.mem").write_text(
        "\n".join(" ".join(hexw(v, 32) for v in (gi, *r)) for gi, r in zip(g, pw)) + "\n")
    gate_thr_int = math.ceil(gate_thr)  # g is an integer, so g >= thr  <=>  g >= ceil(thr)
    params = [len(s), 1 << q["m"][0], 1 << q["m"][1], gate_thr_int, q["k"]]
    (out / "params.mem").write_text("\n".join(hexw(v, 32) for v in params) + "\n")
    on = g >= gate_thr
    info = {
        "run": args.run, "fold": args.fold, "recording": args.rec, "windows": len(s),
        "exponents_m": q["m"], "mo": q["mo"], "k": q["k"], "gate_thr": gate_thr, "gate_thr_int": gate_thr_int,
        "gate_on_windows": int(on.sum()), "u_max": [int(v) for v in umax],
        "input_spikes_total": int(s.sum(dtype=np.int64)),
        "l1_spikes_total": int(sum(r[1] for r in pw)), "l2_spikes_total": int(sum(r[2] for r in pw)),
        "weights_sha256": hashlib.sha256((run / "weights" / f"fold{args.fold:02d}.npz").read_bytes()).hexdigest(),
        "lanes": LANES, "wbits": WBITS, "T": T,
    }
    (out / "info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    print("vectors ->", out)


if __name__ == "__main__":
    main()
