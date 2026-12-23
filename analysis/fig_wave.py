"""Figure fig_wave.pdf: RTL signal waveforms of the clock-gated accelerator (XSim, hardware/sim/run_wave.sh).

    sh hardware/sim/run_wave.sh            # writes hardware/sim/work_wave/wave.vcd
    python paper/scripts/fig_wave.py [preview.png]

Two windows of chb01_03 with 6 idle cycles between steps: window 485 (rejected by the gate) and window 756
(processed). (a) start of a window: the gated clock runs only on the cycles that accept a step.
(b) end of window 485 and start of 756: gate decision and result. (c) two time steps of window 756:
layer 1, layer 2 and readout. Writes paper/generated/numbers_wave.tex.
"""
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
VCD = ROOT / "hardware" / "sim" / "work_wave" / "wave.vcd"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "pdf.fonttype": 42,
                     "savefig.bbox": "tight"})
BLUE, ORANGE = "#1f4e79", "#c55a11"
PERIOD = 10.0     # ns


def parse_vcd(path):
    txt = path.read_text()
    scale = re.search(r"\$timescale\s+(\d+)\s*(\w+)", txt)
    mult = {"s": 1e9, "ms": 1e6, "us": 1e3, "ns": 1.0, "ps": 1e-3, "fs": 1e-6}[scale.group(2)] * int(scale.group(1))
    ids = {}
    for m in re.finditer(r"\$var\s+\w+\s+(\d+)\s+(\S+)\s+(\w+)", txt):
        ids[m.group(2)] = m.group(3)
    body = txt[txt.index("$enddefinitions"):]
    sig = {n: [] for n in ids.values()}
    t = 0.0
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith("$"):
            continue
        if line[0] == "#":
            t = int(line[1:]) * mult
        elif line[0] in "01xz":
            if line[1:] in ids:
                sig[ids[line[1:]]].append((t, 1 if line[0] == "1" else 0))
        elif line[0] == "b":
            v, i = line[1:].split()
            if i in ids:
                sig[ids[i]].append((t, int(v.replace("x", "0").replace("z", "0"), 2)))
    return {k: np.array(v) for k, v in sig.items() if v}


S = parse_vcd(VCD)


def at(name, t):
    tv = S[name]
    i = np.searchsorted(tv[:, 0], t, side="right") - 1
    return tv[max(i, 0), 1]


def trace(ax, name, t0, t1, y, label, color=BLUE, h=0.7):
    tv = S[name]
    tt = np.r_[t0, tv[(tv[:, 0] > t0) & (tv[:, 0] < t1), 0], t1]
    vv = np.r_[at(name, t0), tv[(tv[:, 0] > t0) & (tv[:, 0] < t1), 1], at(name, t1)]
    ax.step((tt - t0) / PERIOD, y + h * vv, where="post", color=color, lw=0.8)
    ax.text(-0.01, y + h / 2, label, ha="right", va="center", transform=ax.get_yaxis_transform(), fontsize=7)


STATE = {0: "load", 1: "gate", 2: "addr", 3: "L1", 4: "L2", 5: "readout", 6: "done"}


def bus(ax, name, t0, t1, y, label, names, h=0.7):
    tv = S[name]
    edges = np.r_[t0, tv[(tv[:, 0] > t0) & (tv[:, 0] < t1), 0], t1]
    for a, b in zip(edges[:-1], edges[1:]):
        v = int(at(name, a))
        xa, xb = (a - t0) / PERIOD, (b - t0) / PERIOD
        ax.add_patch(plt.Rectangle((xa, y), xb - xa, h, fc="white" if v == 0 else "#dce6f2", ec=BLUE, lw=0.6, clip_on=True))
        if xb - xa > 0.04 * (t1 - t0) / PERIOD:
            ax.text((xa + xb) / 2, y + h / 2, names.get(v, str(v)), ha="center", va="center", fontsize=7)
    ax.text(-0.01, y + h / 2, label, ha="right", va="center", transform=ax.get_yaxis_transform(), fontsize=7)


# window boundaries from res_valid pulses
rv = S["res_valid"]
res_t = rv[rv[:, 1] == 1, 0]
sv = S["step_valid"]
step_t = sv[sv[:, 1] == 1, 0]
t_a_start = step_t[0]
t_b_first = step_t[step_t > res_t[0]][0]
t_b_last = step_t[step_t > res_t[0]][-1]
st = S["st"]
t_b_proc = st[(st[:, 0] > t_b_last) & (st[:, 1] == 2), 0][0]            # first C_ADDR of window 756

fig, ax = plt.subplots(3, 1, figsize=(5.42, 5.0), gridspec_kw={"height_ratios": [1.0, 1.0, 1.0]})
# (a) step acceptance with idle cycles
t0 = t_a_start - 3 * PERIOD
t1 = t0 + 40 * PERIOD
trace(ax[0], "clk", t0, t1, 4.0, "clk", color="0.45")
trace(ax[0], "ce", t0, t1, 3.0, "clock enable", color=ORANGE)
trace(ax[0], "gclk", t0, t1, 2.0, "gated clock")
trace(ax[0], "step_valid", t0, t1, 1.0, "step valid")
bus(ax[0], "st", t0, t1, 0.0, "controller", STATE)
ax[0].set_title("(a) Window 485 loads; the clock runs only when a step arrives", loc="left")
# (b) last step of window 485, gate, result, first steps of window 756
t0 = res_t[0] - 30 * PERIOD
t1 = t0 + 60 * PERIOD
trace(ax[1], "gclk", t0, t1, 3.0, "gated clock")
trace(ax[1], "step_valid", t0, t1, 2.0, "step valid")
bus(ax[1], "st", t0, t1, 1.0, "controller", STATE)
trace(ax[1], "res_valid", t0, t1, 0.0, "result valid", color=ORANGE)
ax[1].set_title("(b) End of window 485: gate (18 MACs), gate off, result", loc="left")
# (c) processing of window 756
t0 = t_b_proc - 2 * PERIOD
t1 = t0 + 900 * PERIOD
L = {0: "idle", 1: "", 2: "", 3: ""}   # shaded segments: leak, input events, write-back (see caption)
bus(ax[2], "st", t0, t1, 2.0, "controller", STATE)
bus(ax[2], "l1_state", t0, t1, 1.0, "LIF layer 1", L)
bus(ax[2], "l2_state", t0, t1, 0.0, "LIF layer 2", L)
ax[2].set_title("(c) Window 756 (gate on): layer 1, layer 2 and readout", loc="left")
spans = (40, 60, 900)
for a, ylim, span in zip(ax, (4.9, 3.9, 2.9), spans):
    a.set_xlim(0, span)
    a.set_ylim(-0.2, ylim)
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.set_xlabel("clock cycles (10 ns)")
fig.subplots_adjust(left=0.2, right=0.96, top=0.95, bottom=0.08, hspace=0.8)
fig.savefig(ROOT / "paper" / "figures" / "fig_wave.pdf", bbox_inches=fig.bbox_inches)   # exact printed size
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], dpi=120, bbox_inches=fig.bbox_inches)

# gate duration of window 485 read from the waveform: gated-clock edges between its last step and its result
g = S["gclk"]
rise_t = g[1:, 0][(g[1:, 1] == 1) & (g[:-1, 1] == 0)]
last_a = step_t[step_t < res_t[0]][-1]
gate_edges = int(((rise_t > last_a + PERIOD / 2) & (rise_t <= res_t[0])).sum())
gap = int(re.search(r"GAP\s*=\s*(\d+)", (ROOT / "hardware" / "sim" / "tb_wave.v").read_text()).group(1))
lines = ["% generated by paper/scripts/fig_wave.py -- do not edit",
         f"\\newcommand{{\\WaveGap}}{{{gap}}}",
         f"\\newcommand{{\\WaveGateEdges}}{{{gate_edges}}}"]
(ROOT / "paper" / "generated" / "numbers_wave.tex").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

from figcheck import check  # noqa: E402
check(fig, "fig_wave")
