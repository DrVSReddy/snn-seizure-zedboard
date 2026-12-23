"""Figure fig_micro.pdf: micro-architecture drawn from the RTL as built, in the style of hardware papers
(circuit symbols, explicit pipeline registers, bus widths, shaded sub-units, FSM with RTL signal names).

    python paper/scripts/fig_micro.py [preview.png]

(a) one lane of the event-driven LIF layer (hardware/rtl/lif_layer.v), replicated 16 times, with the shared
    event selection and weight memory. Widths are those of layer 1 (36 inputs, 128 neurons, 8 groups);
    layer 2 has 128 inputs, 4 groups and 1-bit input counts.
(b) window controller FSM and clock-gate enable (hardware/rtl/snn_core.v, clk_gate.v); state names and
    transition conditions are the RTL names.
"""
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
plt.rcParams.update({"font.family": "serif", "font.size": 7.0, "pdf.fonttype": 42, "mathtext.fontset": "dejavuserif"})
INK, ORANGE = "#1f3f66", "#c55a11"
TINT = {"sel": "#fbe9dc", "mem": "#ececec", "lane": "#e3edf8", "mem2": "#e6f2df", "fsm": "#f4f4f4"}
FS = 6.4
LW = 0.8

# two separate figures: fig_lif.pdf (datapath) and fig_fsm.pdf (controller)
fig_a = plt.figure(figsize=(7.6, 7.6 * 58 / 104))   # landscape page: printed width 7.6 in
axa = fig_a.add_axes([0.0, 0.0, 1.0, 1.0])
fig_b = plt.figure(figsize=(7.6, 7.6 * 41 / 104))
axb = fig_b.add_axes([0.0, 0.0, 1.0, 1.0])
for ax, h in ((axa, 58), (axb, 41)):
    ax.set_xlim(0, 104)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")


# ------------------------------------------------------------------ primitives
def region(ax, x, y, w, h, tint, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=TINT[tint],
                                ec="0.65", lw=0.6, ls=(0, (3, 2)), zorder=0))
    if title:
        ax.text(x + 0.8, y + h - 0.6, title, ha="left", va="top", fontsize=6.4, color="0.25", style="italic")


def block(ax, x, y, w, h, text, fc="white", fs=6.4, ec=INK):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=LW, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.15, zorder=3)


def reg(ax, x, y, h, name, w=2.2):
    """Pipeline register: narrow box with a clock triangle at the bottom, name above."""
    ax.add_patch(Rectangle((x, y), w, h, fc="#fff3c4", ec=INK, lw=LW, zorder=2))
    ax.add_patch(Polygon([(x, y + 0.2), (x + w / 2, y + 1.3), (x + w, y + 0.2)], closed=False, fill=False,
                         ec=INK, lw=0.6, zorder=3))
    ax.text(x + w / 2, y + h + 0.4, name, ha="center", va="bottom", fontsize=FS, zorder=3)


def op(ax, x, y, sym, r=1.7):
    ax.add_patch(Circle((x, y), r, fc="white", ec=INK, lw=LW, zorder=2))
    ax.text(x, y - 0.05, sym, ha="center", va="center", fontsize=8.5, zorder=3)


def mux(ax, x, y, h, labels=(), sel="", w=2.6, sel_side="bottom"):
    ax.add_patch(Polygon([(x, y), (x + w, y + 0.9), (x + w, y + h - 0.9), (x, y + h)], closed=True, fc="white",
                         ec=INK, lw=LW, zorder=2))
    n = len(labels)
    for k, lab in enumerate(labels):
        ax.text(x + 0.35, y + h - (k + 0.5) * h / n, lab, ha="left", va="center", fontsize=5.0, zorder=3)
    if sel:
        if sel_side == "bottom":
            ax.text(x + w / 2, y - 0.4, sel, ha="center", va="top", fontsize=5.4)
        else:
            ax.text(x + w / 2, y + h + 0.3, sel, ha="center", va="bottom", fontsize=5.4)


def wire(ax, pts, arrow=True, color=INK, ls="-", lw=LW):
    xs, ys = zip(*pts)
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="butt", zorder=1)
    if arrow:
        ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=7,
                                    linestyle=ls))
    else:
        ax.plot(xs[-2:], ys[-2:], color=color, lw=lw, ls=ls, zorder=1)


def width(ax, x, y, n, vertical=False):
    if vertical:
        ax.plot([x - 0.6, x + 0.6], [y - 0.5, y + 0.5], color=INK, lw=0.6, zorder=2)
        ax.text(x + 0.8, y, str(n), ha="left", va="center", fontsize=5.2)
    else:
        ax.plot([x - 0.5, x + 0.5], [y - 0.6, y + 0.6], color=INK, lw=0.6, zorder=2)
        ax.text(x, y + 0.7, str(n), ha="center", va="bottom", fontsize=5.2)


def label(ax, x, y, text, ha="center", va="center", fs=FS, color="black", **kw):
    ax.text(x, y, text, ha=ha, va=va, fontsize=fs, color=color, zorder=4, **kw)


# ===================================================================== (a) LIF layer
a = axa
region(a, 0.5, 21.0, 28.0, 36.5, "sel", "event selection (shared)")
region(a, 30.0, 21.0, 12.5, 36.5, "mem", "weights (shared)")
region(a, 44.0, 21.0, 59.5, 36.5, "lane", "lane $i$ of 16")
region(a, 44.0, 0.5, 59.5, 18.5, "mem2", "membrane update (once per neuron group)")

# ---------------- event selection
block(a, 2.0, 43.5, 8.0, 7.0, "count\nregister\n36 × 4 b")
wire(a, [(6.0, 54.6), (6.0, 50.5)])
label(a, 6.7, 53.0, "step counts", ha="left", fs=5.6)
block(a, 13.0, 45.0, 4.5, 4.0, "$\\neq 0$")
wire(a, [(10.0, 47.0), (13.0, 47.0)])
block(a, 20.5, 43.5, 6.5, 7.0, "work\nmask\n36 b")
wire(a, [(17.5, 47.0), (20.5, 47.0)])
block(a, 20.5, 32.5, 6.5, 7.0, "find-\nfirst-\nset")
wire(a, [(23.75, 43.5), (23.75, 39.5)])
wire(a, [(27.0, 36.0), (27.8, 36.0), (27.8, 47.0), (27.0, 47.0)], ls=":", color="0.4")
# count of the selected input (36:1 mux)
mux(a, 10.5, 32.0, 8.0)
label(a, 11.8, 40.9, "36:1", va="bottom", fs=6.4)
wire(a, [(6.0, 43.5), (6.0, 36.0), (10.5, 36.0)])
wire(a, [(20.5, 33.6), (12.6, 33.6), (12.6, 32.8)], arrow=True, color="0.45", ls="--", lw=0.6)
label(a, 16.5, 32.6, "$j$", fs=5.6, color="0.35")
# address
block(a, 2.0, 23.0, 7.0, 6.0, "group\ncounter\n$g$")
block(a, 13.0, 23.0, 7.5, 6.0, "$j \\cdot G + g$")
wire(a, [(9.0, 26.0), (13.0, 26.0)])
wire(a, [(23.75, 32.5), (23.75, 30.8), (16.75, 30.8), (16.75, 29.0)])
width(a, 19.4, 30.8, 6)

# ---------------- weight memory
block(a, 31.5, 25.5, 9.5, 17.0, "weight\nBRAM\n\n288 × 96 b\n\n16 × 6 b\nper word", fc="#f9f9f9")
wire(a, [(20.5, 26.0), (31.5, 26.0)])
width(a, 26.0, 26.0, 9)
label(a, 36.25, 23.4, "EN: event issued", fs=5.2, color="0.35")
wire(a, [(41.0, 34.0), (46.5, 34.0)])

# ---------------- lane: stage labels
for name, x in (("issue", 47.5), ("multiply", 62.0), ("accumulate", 79.0)):
    label(a, x, 53.3, name, fs=6.2, color="0.3", style="italic")
# stage-1 registers: count c_j and weight word
reg(a, 46.5, 30.75, 6.5, "$w$ word")
reg(a, 46.5, 41.75, 6.5, "$c_j$")
wire(a, [(13.1, 36.0), (18.6, 36.0), (18.6, 53.5), (43.25, 53.5), (43.25, 45.0), (46.5, 45.0)])
width(a, 34.0, 53.5, 4)
# multiply
wire(a, [(48.7, 34.0), (51.5, 34.0), (51.5, 38.3), (59.3, 38.3)])
label(a, 51.0, 32.6, "$w_i$: bits $6i{+}5{:}6i$", ha="left", fs=5.0)
width(a, 55.0, 38.3, 6)
wire(a, [(48.7, 45.0), (61.0, 45.0), (61.0, 41.7)])
width(a, 55.0, 45.0, 4)
op(a, 61.0, 40.0, "×")
reg(a, 64.5, 36.75, 6.5, "prod")
wire(a, [(62.7, 40.0), (64.5, 40.0)])
# accumulate
wire(a, [(66.7, 40.0), (71.8, 40.0)])
width(a, 69.0, 40.0, 11)
op(a, 73.5, 40.0, "+")
mux(a, 77.0, 36.5, 7.0, labels=("+", "init"), sel="first cycle", sel_side="top")
wire(a, [(75.2, 40.0), (77.0, 41.75)])
reg(a, 82.0, 36.75, 6.5, "acc")
wire(a, [(79.6, 40.0), (82.0, 40.0)])
wire(a, [(84.2, 40.0), (85.5, 40.0), (85.5, 49.5), (73.5, 49.5), (73.5, 41.7)])
width(a, 86.0, 46.0, 20, vertical=True)
# compare and overflow
block(a, 88.5, 42.5, 5.5, 4.5, "$\\geq \\theta$ ?")
wire(a, [(85.5, 44.75), (88.5, 44.75)])
wire(a, [(94.0, 44.75), (98.0, 44.75), (98.0, 52.5)])
label(a, 98.0, 53.2, "spike $s_i[t]$", va="bottom", fs=6.0)
block(a, 88.5, 34.0, 5.5, 4.5, "range\ncheck", fs=5.6)
wire(a, [(85.5, 40.0), (86.5, 40.0), (86.5, 36.25), (88.5, 36.25)], arrow=True)
wire(a, [(94.0, 36.25), (96.0, 36.25), (96.0, 31.5)])
label(a, 96.0, 30.8, "overflow\n(sticky)", va="top", fs=5.2)

# ---------------- membrane update
block(a, 45.5, 3.5, 9.5, 10.0, "membrane\nLUT RAM\n$G$ × 256 b", fc="#f9f9f9")
mux(a, 58.0, 4.5, 7.0, labels=("0", "$u_i$"), sel="fresh")
wire(a, [(55.0, 6.75), (58.0, 6.75)])
width(a, 56.5, 6.75, 16)
block(a, 64.0, 11.0, 5.0, 3.6, "$\\gg k$")
wire(a, [(60.6, 8.0), (62.0, 8.0), (62.0, 12.8), (64.0, 12.8)])
op(a, 72.5, 8.0, "−", r=1.5)
wire(a, [(62.0, 8.0), (71.0, 8.0)])
wire(a, [(69.0, 12.8), (72.5, 12.8), (72.5, 9.5)])
mux(a, 76.0, 11.0, 5.5, labels=("$\\theta$", "0"), sel="$s_i[t{-}1]$", sel_side="top")
op(a, 81.5, 8.0, "−", r=1.5)
wire(a, [(74.0, 8.0), (80.0, 8.0)])
wire(a, [(78.6, 13.75), (81.5, 13.75), (81.5, 9.5)])
label(a, 81.5, 4.6, "$u - (u \\gg k) - \\theta s$", fs=5.6)
# init value up into the lane, write-back down from acc
wire(a, [(83.0, 8.0), (90.5, 8.0), (90.5, 20.0), (75.6, 20.0), (75.6, 38.2), (77.0, 38.2)])
label(a, 91.0, 15.0, "init", ha="left", fs=5.4)
wire(a, [(83.1, 36.75), (83.1, 25.5), (101.5, 25.5), (101.5, 1.8), (50.25, 1.8), (50.25, 3.5)])
label(a, 101.0, 23.4, "write-back\nacc[15:0]", ha="right", va="center", fs=5.2)

# ---------------- cycle budget
label(a, 1.0, 17.5, "Cycles per neuron group and time step:\n"
      "leak/reset 1 + issue 1 per input event\n+ pipeline drain 2 + end 1 + write-back 1\n"
      "(3 cycles if the step has no input event)", ha="left", va="top", fs=6.0, linespacing=1.4)

# ===================================================================== (b) controller
b = axb
region(b, 0.5, 0.5, 76.5, 40.0, "fsm", "")
P = {"LOAD": (11, 21), "GATE": (29, 21), "ADDR": (46, 21), "L1": (53.5, 31.5), "L2": (70.5, 31.5), "RO": (64, 12.5),
     "DONE": (29, 6.5)}
RX, RY = 5.4, 3.2
for name, (x, y) in P.items():
    b.add_patch(Ellipse((x, y), 2 * RX, 2 * RY, fc="white" if name == "LOAD" else "#dce6f2", ec=INK, lw=LW,
                        zorder=2))
    label(b, x, y, f"C_{name}", fs=6.4, weight="bold")


def border(p, q):
    (x0, y0), (x1, y1) = p, q
    ang = math.atan2(y1 - y0, x1 - x0)
    t = 1.0 / math.sqrt((math.cos(ang) / RX) ** 2 + (math.sin(ang) / RY) ** 2)
    return x0 + t * math.cos(ang), y0 + t * math.sin(ang)


def edge(p, q, text="", tx=0.0, ty=0.0, rad=0.0, fs=5.6):
    s, e = border(P[p], P[q]), border(P[q], P[p])
    b.add_patch(FancyArrowPatch(s, e, arrowstyle="-|>", mutation_scale=7, color=INK, lw=LW,
                                connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=1))
    if text:
        label(b, (s[0] + e[0]) / 2 + tx, (s[1] + e[1]) / 2 + ty, text, fs=fs)


def loop(name, text, side="top", fs=5.3, dx=0.0):
    x, y = P[name]
    sgn = 1 if side == "top" else -1
    s, e = (x - 2.0, y + sgn * RY * 0.93), (x + 2.0, y + sgn * RY * 0.93)
    if side != "top":
        s, e = e, s
    b.add_patch(FancyArrowPatch(s, e, arrowstyle="-|>", mutation_scale=6, color=INK, lw=0.7,
                                connectionstyle="arc3,rad=-1.8", shrinkA=0, shrinkB=0, zorder=1))
    label(b, x + dx, y + sgn * (RY + (4.3 if side == "top" else 6.6)), text, fs=fs)


b.add_patch(FancyArrowPatch((3.5, 31.5), border(P["LOAD"], (3.5, 31.5)), arrowstyle="-|>", mutation_scale=7,
                            color=INK, lw=LW))
label(b, 3.5, 32.6, "rst", fs=5.8)
loop("LOAD", "step_valid: store step,\n$f_c$ += step counts", side="bottom")
edge("LOAD", "GATE", "step_valid &\nt_wr = 127", ty=3.0)
loop("GATE", "gc < 18: $g$ += $f_c\\,w_c$", side="top")
edge("GATE", "ADDR", "$g \\geq G_q$\nor bypass", ty=3.0)
edge("GATE", "DONE", "$g < G_q$", tx=3.8)
edge("ADDR", "L1", "read\nstep $t$", tx=-3.4, ty=0.8)
loop("L1", "wait l1_done", side="top")
edge("L1", "L2", "l1_done", tx=0.0, ty=-3.4)
loop("L2", "wait l2_done", side="top")
edge("L2", "RO", "l2_done", tx=3.6)
loop("RO", "one layer-2 spike\nper cycle", side="bottom")
edge("RO", "ADDR", "t_rd < 127", tx=-4.4, ty=-0.8)
edge("RO", "DONE", "t_rd = 127", ty=-1.9)
edge("DONE", "LOAD", "res_valid", tx=4.2, ty=1.2)

# clock-enable OR gate -> BUFGCE
gx, gy, gh = 89.0, 19.0, 8.0
inputs = ["rst", "step_valid", "w_we", "st ≠ C_LOAD", "res_valid"]
for k, name in enumerate(inputs):
    yy = gy + 6.0 - k * 3.0
    b.plot([87.0, gx + 1.4], [yy, yy], color=INK, lw=0.7, zorder=1)
    label(b, 86.7, yy, name, ha="right", fs=5.6)
for pts in ([(gx, gy - gh), (gx + 5.5, gy - gh), (gx + 9.0, gy)], [(gx, gy + gh), (gx + 5.5, gy + gh), (gx + 9.0, gy)],
            [(gx, gy - gh), (gx + 2.8, gy), (gx, gy + gh)]):
    b.add_patch(PathPatch(MPath(pts, [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3]), fc="none", ec=INK, lw=LW,
                          zorder=2))
label(b, gx + 4.6, gy, "OR", fs=6.0)
label(b, gx + 4.5, gy + gh + 1.6, "clock enable", fs=6.0)
# BUFGCE symbol under the gate, output to the right
bx, by = 98.0, 6.0
b.add_patch(Polygon([(bx - 2.6, by + 2.8), (bx - 2.6, by - 2.8), (bx + 2.4, by)], closed=True, fc="white",
                    ec=ORANGE, lw=LW, zorder=2))
wire(b, [(gx + 9.0, gy), (bx - 0.2, gy), (bx - 0.2, by + 1.4)])
label(b, bx + 1.0, by + 2.8, "CE", fs=5.0, color=ORANGE)
wire(b, [(87.5, by), (bx - 2.6, by)], color=ORANGE)
label(b, 87.3, by, "clk", ha="right", fs=5.8, color=ORANGE)
label(b, bx - 6.0, by + 3.2, "BUFGCE", fs=5.8, color=ORANGE)
wire(b, [(bx + 2.4, by), (103.0, by), (103.0, 2.4)], color=ORANGE)
label(b, 103.5, 1.2, "gated clock to all blocks", ha="right", va="center", fs=5.4, color=ORANGE)

import figcheck  # noqa: E402
figcheck.min_font(fig_a, 7.0)
figcheck.min_font(fig_b, 7.0)
fig_a.savefig(ROOT / "paper" / "figures" / "fig_lif.pdf")
fig_b.savefig(ROOT / "paper" / "figures" / "fig_fsm.pdf")
if len(sys.argv) > 1:
    out = Path(sys.argv[1])
    fig_a.savefig(out.with_name("fig_lif.png"), dpi=140)
    fig_b.savefig(out.with_name("fig_fsm.png"), dpi=140)
print("fig_lif.pdf and fig_fsm.pdf written")

from figcheck import check  # noqa: E402
check(fig_a, "fig_lif")
check(fig_b, "fig_fsm")
