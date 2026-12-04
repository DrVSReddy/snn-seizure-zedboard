"""Laptop side of the ZedBoard test: build the input blob, then check the results read back by xsdb.

    python hardware/board/board_io.py blob  <vector-folder> <blob.bin> [--n-bypass N]
    python hardware/board/board_io.py check <vector-folder> <outdir>

Blob layout and result layout are documented in sw/snn_app/main.c. The check compares every window
with expected.mem (the integer software model) and writes <outdir>/board_check.json.
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np

T = 128


def read_hex(path):
    return [int(line, 16) for line in Path(path).read_text().split()]


def words(v, n):
    return [(v >> (32 * i)) & 0xFFFFFFFF for i in range(n)]


def to_signed(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >> 31 else v


def make_blob(vec, blob, n_bypass):
    vec = Path(vec)
    params = read_hex(vec / "params.mem")
    n_win = params[0]
    n_bypass = n_win if n_bypass is None else min(n_bypass, n_win)
    out = [0x534E4E31, n_win, params[1], params[2], params[3], n_bypass]
    for name, n_words in (("w1.mem", 3), ("w2.mem", 3), ("wd.mem", 1), ("gw.mem", 1)):
        for v in read_hex(vec / name):
            out += words(v, n_words)
    steps = read_hex(vec / "steps.mem")
    assert len(steps) == n_win * T
    for v in steps:
        out += words(v, 5)
    Path(blob).write_bytes(struct.pack(f"<{len(out)}I", *out))
    print(f"blob {blob}: {len(out) * 4} bytes, {n_win} windows, {n_bypass} in the bypass pass")


def check(vec, outdir):
    vec, outdir = Path(vec), Path(outdir)
    params = read_hex(vec / "params.mem")
    n_win, gate_thr = params[0], to_signed(params[3])
    exp = np.array([to_signed(v) for v in read_hex(vec / "expected.mem")], dtype=np.int64).reshape(-1, 4)
    stat = np.frombuffer((outdir / "status.bin").read_bytes(), dtype="<u4")
    report = {"status_word": hex(int(stat[0])), "finished": int(stat[0]) == 0x444F4E45}
    for p in (0, 1):
        f = outdir / f"results_pass{p}.bin"
        if not f.exists():
            continue
        r = np.frombuffer(f.read_bytes(), dtype="<u4").astype(np.int64).reshape(-1, 8)
        r[:, [0, 2]] = np.where(r[:, [0, 2]] >= 2 ** 31, r[:, [0, 2]] - 2 ** 32, r[:, [0, 2]])
        n = len(r)
        e = exp[:n]
        on_exp = np.ones(n, dtype=bool) if p == 0 else e[:, 0] >= gate_thr
        d_exp = np.where(on_exp, e[:, 1], 0)
        bad = ((r[:, 0] != e[:, 0]) | (r[:, 1].astype(bool) != on_exp) | (r[:, 2] != d_exp) |
               (on_exp & ((r[:, 3] != e[:, 2]) | (r[:, 4] != e[:, 3]))))
        ticks = int(stat[3 + 2 * p]) | (int(stat[4 + 2 * p]) << 32)
        cyc = r[:, 6]
        report[f"pass{p}"] = {
            "mode": "gate bypass" if p == 0 else "gated", "windows": n, "gate_on": int(r[:, 1].sum()),
            "mismatched_windows": int(bad.sum()), "first_mismatches": [int(i) for i in np.flatnonzero(bad)[:5]],
            "overflow_flag_windows": int(((r[:, 7] >> 2) & 1).sum()),
            "core_cycles_mean_all": float(cyc.mean()),
            "core_cycles_mean_on": float(cyc[r[:, 1] == 1].mean()) if r[:, 1].any() else None,
            "core_cycles_max": int(cyc.max()),
            "global_timer_ticks": ticks,
        }
    (outdir / "board_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["blob", "check"])
    ap.add_argument("vec")
    ap.add_argument("path")
    ap.add_argument("--n-bypass", type=int, default=None)
    a = ap.parse_args()
    if a.cmd == "blob":
        make_blob(a.vec, a.path, a.n_bypass)
    else:
        check(a.vec, a.path)


if __name__ == "__main__":
    main()
