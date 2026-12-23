"""Figure fig_arch.pdf: block diagram of the accelerator as built (hardware/rtl/snn_axi.v, snn_core.v,
lif_layer.v, clk_gate.v).

    python paper/scripts/fig_arch.py [preview.png]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
plt.rcParams.update({"font.family": "serif", "font.size": 7.0, "pdf.fonttype": 42, "savefig.bbox": "tight"})
BLUE, ORANGE, GREY = "#1f4e79", "#c55a11", "0.93"

fig, ax = plt.subplots(figsize=(5.42, 5.42 * 47 / 104))   # printed width = text width
ax.set_xlim(0, 104)
ax.set_ylim(0, 47)
ax.axis("off")


def box(x, y, w, h, text, fc="white", ec=BLUE, lw=0.9, style="round,pad=0.25,rounding_size=0.8"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", linespacing=1.25)
    return (x, y, w, h)


def arrow(x0, y0, x1, y1, text="", tx=0.0, ty=1.2, color=BLUE, style="-|>", ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, color=color, lw=0.8, linestyle=ls, shrinkA=0, shrinkB=0))
    if text:
        ax.text((x0 + x1) / 2 + tx, (y0 + y1) / 2 + ty, text, ha="center", va="bottom", fontsize=6.8)


# PL region, label in the free top-left corner
ax.add_patch(Rectangle((16.5, 0.8), 86.5, 45.2, fc="none", ec="0.45", lw=0.8, ls=(0, (4, 3))))
ax.text(17.6, 45.2, "Programmable logic (PL), 100 MHz", ha="left", va="top", fontsize=7, color="0.35")

# processing system
box(1, 19, 12, 10, "ARM\nA9\n(PS)", fc=GREY)
# top row: interface, step buffer, gate, clock gate (box width 16 leaves room for every label)
box(19.5, 28, 14, 9, "AXI4-Lite\nregisters")
box(40, 28, 16, 9, "Step buffer\n(BRAM,\none window)")
box(63, 28, 15, 9, "Gate\n$g=\\mathbf{w}^\\top\\mathbf{f}$")
box(85, 28, 14, 9, "Clock gate\n(BUFGCE)", ec=ORANGE)
# bottom row: network, raised so that the weight-memory arrows are visible
box(40, 10.5, 16, 9.5, "LIF layer 1\n128 neurons\n16 lanes")
box(63, 10.5, 15, 9.5, "LIF layer 2\n64 neurons\n16 lanes")
box(85, 10.5, 14, 9.5, "Readout\n$d$")
box(40, 2.2, 16, 4.0, "$W_1$ (BRAM)", fc=GREY, ec="0.4", style="square,pad=0.1")
box(63, 2.2, 15, 4.0, "$W_2$ (BRAM)", fc=GREY, ec="0.4", style="square,pad=0.1")

# PS <-> registers
arrow(13.3, 25.5, 19.2, 31.0, style="<|-|>")
ax.text(17.8, 24.6, "GP0", fontsize=7, ha="left", va="top")
# top row
arrow(33.8, 32.5, 39.7, 32.5, "steps")
arrow(56.3, 32.5, 62.7, 32.5, "$f_c$")
# buffered window replayed into layer 1
arrow(45, 27.7, 45, 20.3, "replay", tx=-5.4, ty=-1.6)
# gate decision starts the network
ax.plot([70.5, 70.5, 51], [27.7, 23.5, 23.5], color=BLUE, lw=0.8)
arrow(51, 23.5, 51, 20.3)
ax.text(71.5, 24.2, "$g \\geq G_q$", ha="left", va="bottom", fontsize=7)
# bottom row
arrow(56.3, 15.2, 62.7, 15.2, "$s^{(1)}$")
arrow(78.3, 15.2, 84.7, 15.2, "$s^{(2)}$")
arrow(48, 6.5, 48, 10.2, style="<|-|>")
arrow(70.5, 6.5, 70.5, 10.2, style="<|-|>")
# result back to the registers (routed right of the clock gate and above the top row)
ax.plot([99.3, 101.5, 101.5, 26.5], [15.2, 15.2, 39.6, 39.6], color=BLUE, lw=0.8)
arrow(26.5, 39.6, 26.5, 37.3)
ax.text(64, 40.0, "result per window: $g$, decision, $d$, counters",
        ha="center", va="bottom", fontsize=7)
# gated clock
ax.text(92, 26.6, "gated clock\nto all blocks", ha="center", va="top", fontsize=7, color=ORANGE)

import figcheck  # noqa: E402
figcheck.min_font(fig, 7.0)
fig.savefig(ROOT / "paper" / "figures" / "fig_arch.pdf")
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], dpi=130)
print("fig_arch.pdf written")

from figcheck import check  # noqa: E402
check(fig, "fig_arch")
