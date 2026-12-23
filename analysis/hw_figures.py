"""Hardware figures from the board runs and the integer model.

    python paper/scripts/hw_figures.py [preview_dir]

  fig_cycles.pdf  core cycles per window measured on the board (gate bypassed, all 24 recordings) against
                  input events, and against the exact cycle model fitted from per-step event counts
  fig_raster.pdf  input, layer-1 and layer-2 spikes of one ictal and one non-ictal window of chb01_03
  fig_power.pdf   Vivado power by component for the accelerator: idle (clock running / stopped),
                  gated recording, gate bypassed; and the idle power of the design without clock gating
Writes paper/generated/numbers_hwfig.tex.

Checks (the script stops if one fails):
  - the per-step integer model reproduces the readout d and the spike totals in expected.mem for every
    window of every recording (same model as training/train_snn_qat.int_forward, kept per time step);
  - the fitted cycle model has integer coefficients and reproduces every measured cycle count exactly.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import figcheck  # noqa: E402
figcheck.install()

ROOT = Path(__file__).resolve().parents[2]
HW = ROOT / "hardware"
VEC = HW / "sim" / "vectors"
RUNS = HW / "board" / "runs"
REP = HW / "vivado" / "reports"
FIG = ROOT / "paper" / "figures"
GEN = ROOT / "paper" / "generated"
T, N_IN = 128, 36
PREVIEW = Path(sys.argv[1]) if len(sys.argv) > 1 else None
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
BLUE, ORANGE = "#1f4e79", "#c55a11"
macros = {}


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    if PREVIEW:
        fig.savefig(PREVIEW / f"{name}.png", dpi=110)
    plt.close(fig)


def read_hex(path):
    return [int(v, 16) for v in Path(path).read_text().split()]


def signed32(v):
    return v - (1 << 32) if v >> 31 else v


def load_steps(vec):
    vals = read_hex(vec / "steps.mem")
    s = np.zeros((len(vals), N_IN), dtype=np.int64)
    for i, v in enumerate(vals):
        for j in range(N_IN):
            s[i, j] = (v >> (4 * j)) & 0xF
    return s.reshape(-1, T, N_IN)


def per_step(q, s):
    """Integer model of train_snn_qat.int_forward, keeping the spikes of every time step."""
    outs, x = [], s
    for W, m in zip(q["W"], q["m"]):
        cur = x @ W.T
        theta = 1 << m
        u = np.zeros(cur[:, 0].shape, dtype=np.int64)
        prev = np.zeros_like(u)
        out = np.zeros(cur.shape, dtype=np.int64)
        for t in range(T):
            u = u - (u >> q["k"]) + cur[:, t] - theta * prev
            prev = (u >= theta).astype(np.int64)
            out[:, t] = prev
        outs.append(out)
        x = out
    wd = (q["Wo"][1] - q["Wo"][0]).astype(np.int64)
    d = outs[-1].sum(axis=1) @ wd
    return outs[0], outs[1], d


# ------------------------------------------------------------------ per-window features, all recordings
feats, cycles, recs = [], [], []
keep = {}
for run_dir in sorted(RUNS.glob("snnq6_*_seed0_*")):   # seed 0 (the figure and the cycle model); seeds 1-4 have their own weights
    vec = VEC / run_dir.name
    info = json.loads((vec / "info.json").read_text())
    patient = run_dir.name.split("_")[1]
    w = np.load(ROOT / "results_labgpu" / "results" / f"snnq6_{patient}_seed0" / "weights" / "fold00.npz")
    q = {"W": [w["W0"], w["W1"]], "m": [int(v) for v in w["m"]], "Wo": w["Wo"], "k": int(w["k"])}
    s = load_steps(vec)
    s1, s2, d = per_step(q, s)
    exp = np.array([signed32(v) for v in read_hex(vec / "expected.mem")], dtype=np.int64).reshape(-1, 4)
    assert np.array_equal(d, exp[:, 1]), f"{run_dir.name}: readout differs from expected.mem"
    assert np.array_equal(s1.sum(axis=(1, 2)), exp[:, 2]) and np.array_equal(s2.sum(axis=(1, 2)), exp[:, 3]), \
        f"{run_dir.name}: spike totals differ from expected.mem"
    e1 = (s > 0).sum(axis=2)          # input events per step (non-zero input lines)
    e2 = s1.sum(axis=2)               # layer-2 input events per step = layer-1 spikes
    r = s2.sum(axis=2)                # readout events per step = layer-2 spikes
    f = np.stack([e1.sum(1), (e1 == 0).sum(1), e2.sum(1), (e2 == 0).sum(1), r.sum(1)], axis=1)
    b = np.fromfile(run_dir / "results_pass0.bin", dtype="<u4").reshape(-1, 8).astype(np.int64)
    assert np.array_equal(b[:, 5], f[:, 0]), f"{run_dir.name}: board input-event counter differs"
    feats.append(f)
    cycles.append(b[:, 6])
    recs.append(run_dir.name)
    if run_dir.name.endswith("chb01_03"):
        keep = {"s": s, "s1": s1, "s2": s2, "y": None, "d": d, "vec": vec}
F = np.concatenate(feats)
C = np.concatenate(cycles)

# ------------------------------------------------------------------ exact cycle model
X = np.c_[F, np.ones(len(F))]
coef, *_ = np.linalg.lstsq(X.astype(float), C.astype(float), rcond=None)
ci = np.rint(coef).astype(np.int64)
pred = X.astype(np.int64) @ ci
err = int(np.abs(pred - C).max())
assert err == 0, f"cycle model not exact: max error {err}, coefficients {coef}"
names = ["CycEvOne", "CycZeroOne", "CycEvTwo", "CycZeroTwo", "CycRo", "CycConst"]
for n_, v in zip(names, ci):
    macros[n_] = str(int(v))
macros["CycFitWindows"] = f"{len(C):,}"
macros["CycZeroOneAbs"] = str(abs(int(ci[1])))     # the two step-without-events terms are negative
macros["CycZeroTwoAbs"] = str(abs(int(ci[3])))
assert ci[1] < 0 and ci[3] < 0
print("cycle model:", dict(zip(names, ci.tolist())), "windows", len(C))

fig, ax = plt.subplots(1, 2, figsize=(5.42, 2.5))
ax[0].scatter(F[:, 0], C / 1e3, s=1.5, color=BLUE, alpha=0.25, lw=0, rasterized=True)
ax[0].set_xlabel("input events per window")
ax[0].set_ylabel("core cycles per window ($\\times 10^3$)")
ax[0].set_title("(a) measured on the board, gate bypassed", loc="left")
lim = [0, C.max() / 1e3 * 1.05]
ax[1].plot(lim, lim, color="0.6", lw=0.7, ls="--")
ax[1].scatter(pred / 1e3, C / 1e3, s=1.5, color=ORANGE, alpha=0.25, lw=0, rasterized=True)
ax[1].set_xlim(lim)
ax[1].set_ylim(lim)
ax[1].set_xlabel("cycle model ($\\times 10^3$)")
ax[1].set_ylabel("measured ($\\times 10^3$)")
ax[1].set_title("(b) model vs measurement", loc="left")
fig.tight_layout()
save(fig, "fig_cycles")

# ------------------------------------------------------------------ spike raster, chb01_03
idx = json.loads((ROOT / "data" / "processed" / "index.json").read_text())
z = np.load(ROOT / "data" / "processed" / idx["chb01_03"]["file"])
y = z["y"]
s, s1, s2 = keep["s"], keep["s1"], keep["s2"]
ictal = np.flatnonzero(y == 1)
w_ict = int(ictal[np.argmax(keep["d"][ictal])])                   # ictal window with the largest readout
non = np.flatnonzero(y == 0)
tot_in = (s > 0).sum(axis=(1, 2))
w_non = int(non[np.argsort(tot_in[non])[len(non) // 2]])          # non-ictal window with median input activity
fig, ax = plt.subplots(3, 2, figsize=(5.42, 4.4), sharex=True, gridspec_kw={"height_ratios": [36, 128, 64]})
for col, (wi, title) in enumerate(((w_non, "non-ictal window"), (w_ict, "ictal window"))):
    for row, (arr, lab) in enumerate(((s[wi] > 0, "input line"), (s1[wi] > 0, "layer 1"), (s2[wi] > 0, "layer 2"))):
        tt, nn = np.nonzero(arr)
        ax[row, col].scatter(tt, nn, s=0.6, marker="s", color=BLUE if row else ORANGE, lw=0)
        ax[row, col].set_ylim(-1, arr.shape[1])
        if col == 0:
            ax[row, col].set_ylabel(lab)
    ax[0, col].set_title(f"({'ab'[col]}) {title}", loc="left")
    ax[2, col].set_xlabel("time step")
fig.tight_layout()
save(fig, "fig_raster")
macros.update(RastNonWin=str(w_non), RastIctWin=str(w_ict),
              RastNonIn=str(int(tot_in[w_non])), RastIctIn=str(int(tot_in[w_ict])),
              RastNonLOne=str(int(s1[w_non].sum())), RastIctLOne=str(int(s1[w_ict].sum())),
              RastNonLTwo=str(int(s2[w_non].sum())), RastIctLTwo=str(int(s2[w_ict].sum())))

# ------------------------------------------------------------------ power by component
COMP = ["Clocks", "Slice Logic", "Signals", "Block RAM", "DSPs"]


def comps(rpt):
    t = Path(rpt).read_text()
    out = []
    for c in COMP:
        m = re.search(r"^\|\s*" + re.escape(c) + r"\s*\|\s*(<?)([\d.]+)", t, re.M)
        out.append(0.0 if m.group(1) else float(m.group(2)) * 1e3)   # "<0.001" -> 0 (below 1 mW)
    return out


cases = [("idle, no clock gate\n(earlier design)", HW / "power" / "v1_nocg" / "core_power_saif_idle.rpt"),
         ("idle, clock\nstopped", REP / "core_power_saif_idle_ce0.rpt"),
         ("running, gate\nactive", REP / "core_power_saif_gated.rpt"),
         ("running, gate\nbypassed", REP / "core_power_saif_bypass.rpt")]
vals = np.array([comps(p) for _, p in cases])
fig, ax = plt.subplots(figsize=(5.42, 2.5))
colors = ["#1f4e79", "#5b9bd5", "#9dc3e6", "#c55a11", "#f4b183"]
left = np.zeros(len(cases))
for j, c in enumerate(COMP):
    ax.barh(range(len(cases)), vals[:, j], left=left, color=colors[j], label=c, height=0.6)
    left += vals[:, j]
ax.set_yticks(range(len(cases)), [n for n, _ in cases])
ax.invert_yaxis()
ax.set_xlabel("dynamic power of the accelerator (mW)")
ax.legend(frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1.0, 1.0))
for i, v in enumerate(left):
    ax.text(v + 0.4, i, f"{v:.0f} mW" if v >= 1 else "< 1 mW", va="center", fontsize=7)
fig.tight_layout()
save(fig, "fig_power")

lines = ["% generated by paper/scripts/hw_figures.py -- do not edit"]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
(GEN / "numbers_hwfig.tex").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
