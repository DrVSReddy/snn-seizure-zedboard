"""Full-screen display of a real ZedBoard run, for the photo of the experimental setup.

Runs the 6-bit gated SNN on the board for held-out recording chb01_03 (fold 0, seed 0) into a separate
folder (hardware/board/runs/demo_chb01_03), so the paper's run folders are not touched, then shows:
  top    : the 18-channel input EEG around the annotated seizure
  middle : the gate score g of every 4-s window, as read back from the board, with the gate threshold
  bottom : the readout d of the board for the windows the gate passed (d > 0: seizure class)
The title states the board check (windows compared with the integer software model, mismatches).

    .venv/Scripts/python.exe hardware/board/show_board_run.py            # run on the board, then show
    .venv/Scripts/python.exe hardware/board/show_board_run.py --no-run   # show the last demo run
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

P1 = Path(__file__).resolve().parents[2]
SRC_VEC = "snnq6_chb01_seed0_f0_chb01_03"
DEMO = "demo_chb01_03"
CHANNELS = ["FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4",
            "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2", "FZ-CZ", "CZ-PZ"]
FS, WIN_S = 256, 4.0

ap = argparse.ArgumentParser()
ap.add_argument("--no-run", action="store_true")
ap.add_argument("--save", help="also save the figure to this file")
a = ap.parse_args()

vec_dir = P1 / "hardware" / "sim" / "vectors" / DEMO
out_dir = P1 / "hardware" / "board" / "runs" / DEMO
if not a.no_run:
    if not vec_dir.exists():
        shutil.copytree(P1 / "hardware" / "sim" / "vectors" / SRC_VEC, vec_dir)
    for f in ("status.bin", "results_pass0.bin", "results_pass1.bin", "board_check.json"):
        (out_dir / f).unlink(missing_ok=True)
    print("running on the ZedBoard ...")
    subprocess.run(["sh", "hardware/board/run_board.sh", DEMO], cwd=P1, check=True)

chk = json.loads((out_dir / "board_check.json").read_text())
r = np.frombuffer((out_dir / "results_pass1.bin").read_bytes(), dtype="<u4").astype(np.int64).reshape(-1, 8)
r[:, [0, 2]] = np.where(r[:, [0, 2]] >= 2 ** 31, r[:, [0, 2]] - 2 ** 32, r[:, [0, 2]])
g, on, d = r[:, 0], r[:, 1].astype(bool), r[:, 2]
info = json.loads((vec_dir / "info.json").read_text())
eeg = np.load(P1 / "data" / "processed" / "chb01" / "chb01_03.npz")
x, t0 = eeg["x"].astype(np.float32), eeg["t_start"]
sz = json.loads((P1 / "data" / "processed" / "index.json").read_text())["chb01_03"]["seizures_s"]
tw = (t0 + WIN_S) / 60  # window end, minutes

plt.style.use("dark_background")
fig = plt.figure(figsize=(16, 9))
gs = fig.add_gridspec(3, 1, height_ratios=[3.2, 1.2, 1.2], hspace=0.45)
p1 = chk["pass1"]
fig.suptitle(f"ZedBoard (Zynq-7020, 100 MHz PL): 6-bit gated SNN on held-out EEG recording chb01_03 (CHB-MIT)\n"
             f"Board run: {p1['windows']} windows, gate on {p1['gate_on']}, "
             f"{p1['mismatched_windows']} mismatches with the integer software model, "
             f"{p1['global_timer_ticks'] / 333.333e6 / p1['windows'] * 1e3:.2f} ms per window",
             fontsize=14, color="white")

# EEG around the seizure: 40 s before onset to 30 s after its end
s0, s1 = sz[0]
a0, a1 = s0 - 40, s1 + 30
i0, i1 = int(a0 // WIN_S), int(np.ceil(a1 / WIN_S))
seg = np.concatenate(list(x[i0:i1]), axis=1)  # (18, samples)
ts = a0 // WIN_S * WIN_S + np.arange(seg.shape[1]) / FS
ax = fig.add_subplot(gs[0])
sc = 3 * np.median(np.abs(seg))
for c in range(18):
    ax.plot(ts, np.clip(seg[c] / sc, -1.05, 1.05) - 2.2 * c, lw=0.5, color="#7fd3ff")
ax.axvspan(s0, s1, color="#ff7f50", alpha=0.25, lw=0)
ax.text(s0 + 1, 1.6, "annotated seizure", color="#ffb08a", fontsize=11, va="bottom")
ax.set_yticks([-2.2 * c for c in range(18)]); ax.set_yticklabels(CHANNELS, fontsize=8)
ax.set_xlim(ts[0], ts[-1]); ax.set_ylim(-2.2 * 17 - 1.5, 3.6)
ax.set_xlabel("time (s)"); ax.set_title("Input: 18-channel scalp EEG (band-pass filtered)", fontsize=12, loc="left")

ax = fig.add_subplot(gs[1])
ax.plot(tw, g, lw=0.8, color="#c3e88d")
ax.axhline(info["gate_thr_int"], color="white", lw=0.8, ls="--")
ax.axvspan(s0 / 60, s1 / 60, color="#ff7f50", alpha=0.35, lw=0)
ax.set_xlim(tw[0] - 0.5, tw[-1] + 0.5); ax.set_ylabel("gate score g")
ax.set_title(f"Board: gate score per 4-s window (dashed: gate threshold; gate on in {100 * on.mean():.1f}% of windows)",
             fontsize=12, loc="left")

ax = fig.add_subplot(gs[2])
ax.vlines(tw[on], 0, d[on], color=np.where(d[on] > 0, "#ff5370", "#82aaff"), lw=1.6)
ax.axhline(0, color="white", lw=0.6)
ax.axvspan(s0 / 60, s1 / 60, color="#ff7f50", alpha=0.35, lw=0)
ax.set_xlim(tw[0] - 0.5, tw[-1] + 0.5); ax.set_ylabel("readout d"); ax.set_xlabel("time (min)")
ax.set_title("Board: SNN readout of the windows passed by the gate (red: seizure class)", fontsize=12, loc="left")

if a.save:
    fig.savefig(a.save, dpi=150)
mng = plt.get_current_fig_manager()
try:
    mng.window.state("zoomed")
except Exception:
    pass
plt.show()
