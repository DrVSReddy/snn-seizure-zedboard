"""Automatic check that no text in a matplotlib figure overlaps another text or is crossed by a drawn line.

    from figcheck import check
    issues = check(fig, "fig_lif")          # prints and returns a list of problems

For every non-empty text: its rendered bounding box (shrunk by `pad` pixels) must not overlap any other text box,
and no line, arrow, polygon, circle or box outline may pass through it. A text inside a box is allowed as long as
the box outline does not cross the text. Run at the end of every figure script; a figure is accepted only with
zero issues.
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch
from matplotlib.transforms import Bbox
from matplotlib.text import Annotation


def _texts(fig):
    """Free texts, titles, axis labels, tick labels and legend entries."""
    out = []
    for ax in fig.axes:
        cand = [t for t in ax.texts if not isinstance(t, Annotation)]
        cand += [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]
        # only tick labels of ticks inside the view limits are drawn
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lim), max(lim)
            for tick in axis.get_major_ticks():
                if lo - 1e-9 <= tick.get_loc() <= hi + 1e-9:
                    cand += [tick.label1, tick.label2]
        leg = ax.get_legend()
        if leg is not None:
            cand += leg.get_texts()
        out += [t for t in cand if t.get_visible() and t.get_text().strip()]
    out += [t for t in fig.texts if t.get_visible() and t.get_text().strip()]
    for leg in fig.legends:
        out += [t for t in leg.get_texts() if t.get_visible() and t.get_text().strip()]
    return out


def min_font(fig, pt=7.0):
    """Raise every text in the figure to at least `pt` points. Draw the figure at its printed width, so that
    this is also the printed size."""
    for t in _texts(fig):
        if t.get_fontsize() < pt:
            t.set_fontsize(pt)


def install():
    """Run check() automatically on every figure saved as PDF."""
    import matplotlib.figure as mfig
    orig = mfig.Figure.savefig
    if getattr(orig, "_figcheck", False):
        return

    def savefig(self, fname, *a, **k):
        if str(fname).endswith(".pdf"):
            check(self, str(fname).replace("\\", "/").split("/")[-1])
        return orig(self, fname, *a, **k)
    savefig._figcheck = True
    mfig.Figure.savefig = savefig


def _paths(fig):
    """(description, path in display coordinates, clip box or None) for every line, patch outline and arrow."""
    paths = []
    for ax in fig.axes:
        for ln in ax.lines:
            if ln.get_visible() and len(ln.get_xydata()) > 1:
                clip = ax.bbox if ln.get_clip_on() else None
                paths.append((f"line {ln.get_xydata()[0].round(1).tolist()}",
                              ln.get_transform().transform_path(ln.get_path()), clip))
        for p in ax.patches:
            if not p.get_visible():
                continue
            # get_path() is in the patch's own coordinates (data for most patches); map it to display
            if isinstance(p, FancyArrowPatch) or (p.get_edgecolor()[3] > 0 and p.get_linewidth() > 0):
                clip = ax.bbox if p.get_clip_on() else None
                paths.append((f"{type(p).__name__}", p.get_transform().transform_path(p.get_path()), clip))
        for t in ax.texts:
            if isinstance(t, Annotation) and t.arrow_patch is not None:
                ap = t.arrow_patch
                paths.append((f"arrow to {tuple(round(v, 1) for v in t.xy)}",
                              ap.get_transform().transform_path(ap.get_path()), None))
    return paths


def _polylines(path):
    """Open polylines of a path (curves sampled), without implicitly closing anything."""
    lines, cur = [], []
    for bez, code in path.iter_bezier():
        pts = bez(np.linspace(0, 1, 2 if bez.degree <= 1 else 16))
        if code == 1 or not cur:        # MOVETO starts a new polyline
            if len(cur) > 1:
                lines.append(np.array(cur))
            cur = [pts[0]]
            if code == 1:
                continue
        cur.extend(pts[1:])
    if len(cur) > 1:
        lines.append(np.array(cur))
    return lines


def _seg_hits_box(p, q, b):
    """Liang-Barsky clip of segment p-q against bbox b."""
    x0, y0, x1, y1 = b.x0, b.y0, b.x1, b.y1
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for pk, qk in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
        if pk == 0:
            if qk < 0:
                return False
        else:
            t = qk / pk
            if pk < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 > t1:
                return False
    return True


def _crosses(path, b):
    for pl in _polylines(path):
        for p, q in zip(pl[:-1], pl[1:]):
            if _seg_hits_box(p, q, b):
                return True
    return False


def check(fig, name, pad=1.0):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = _texts(fig)
    boxes = [(t, t.get_window_extent(r).expanded(1, 1).padded(-pad)) for t in texts]
    issues = []
    for i, (t1, b1) in enumerate(boxes):
        for t2, b2 in boxes[i + 1:]:
            if b1.overlaps(b2):
                issues.append(f"text/text: {t1.get_text()!r} overlaps {t2.get_text()!r}")
    for t, b in boxes:
        for desc, path, clip in _paths(fig):
            box = b
            if clip is not None:                      # only the drawn (clipped) part of the line counts
                box = Bbox.intersection(b, clip)
                if box is None:
                    continue
            if _crosses(path, box):
                issues.append(f"line/text: {desc} crosses {t.get_text()!r}")
    fb = fig.bbox
    for t, b in boxes:
        if b.x0 < fb.x0 - 1 or b.x1 > fb.x1 + 1 or b.y0 < fb.y0 - 1 or b.y1 > fb.y1 + 1:
            issues.append(f"outside figure: {t.get_text()!r}")
    print(f"{name}: {len(issues)} overlap issue(s)")
    for s in issues:
        print("   ", s)
    return issues
