"""Figure 2.7 - flowchart of the resampling method (Section 2.3.3).

Run:  python fig2_7_flowchart.py
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

from pysitechar.plotting import use_book_style, save

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT, exist_ok=True)
EDGE, FILL, DFILL, INK = "#2a78d6", "#ffffff", "#e8f0fb", "#0b0b0b"
FS = 7.6


def node(ax, x, y, text, kind="process", w=5.9, h=1.0):
    """Draw a node centred at (x, y); return its (top, bottom, left, right) anchors."""
    if kind == "decision":
        ax.add_patch(Polygon([(x - w / 2, y), (x, y - h / 2), (x + w / 2, y), (x, y + h / 2)],
                             closed=True, fc=DFILL, ec=EDGE, lw=1.0))
    else:
        style = "round,pad=0.02,rounding_size=%.2f" % (h / 2 if kind == "terminal" else 0.08)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=style,
                                    fc=FILL, ec=EDGE, lw=1.0))
    ax.text(x, y, text, ha="center", va="center", fontsize=FS, color=INK, wrap=True)
    return {"top": (x, y - h / 2), "bottom": (x, y + h / 2), "left": (x - w / 2, y), "right": (x + w / 2, y)}


def path(ax, pts, label=None, label_at=0, dx=0.15, dy=-0.15):
    """Poly-line with an arrow head at the last point."""
    for (x1, y1), (x2, y2) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x1, x2], [y1, y2], color=INK, lw=0.9)
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, shrinkA=0, shrinkB=0))
    if label and len(pts) == 2:              # straight down: below the diamond, beside the arrow
        x, y = pts[0]
        ax.text(x + 0.15, y + 0.3, label, fontsize=FS, color=INK, ha="left", va="center")
    elif label:                              # just above the first line segment
        x, y = pts[label_at]
        ax.text(x + dx, y + dy, label, fontsize=FS, color=INK, ha="left", va="bottom")


def panel_a(ax):
    cx = 4.2
    s = node(ax, cx, 0.4, "Start", "terminal", w=2.0, h=0.7)
    a = node(ax, cx, 1.6, "Estimate the random field parameters and\ntheir standard deviations from all the data")
    d1 = node(ax, cx, 3.2, "Is any estimated\nACD invalid?", "decision", w=4.0, h=1.4)
    b = node(ax, cx, 4.95, "Take an invalid ACD ($l_x$ first); input value\nfrom a trial resampling of the actual data", h=1.1)
    c = node(ax, cx, 6.6, "Find the optimal RP, the NCL with the\ndesired CP and the point-estimate quantile\n$q^*$ using simulated data (panel b)", h=1.3)
    r = node(ax, cx, 8.4, "Resample the actual data with the optimal RP;\nremove the invalid estimates; point estimate\n= $q^*$ quantile; CI at the calibrated NCL", h=1.4)
    d2 = node(ax, cx, 10.35, "Point estimate close\nto the input value?", "decision", w=4.2, h=1.5)
    d3 = node(ax, cx, 12.35, "Another invalid\nACD ($l_z$)?", "decision", w=4.0, h=1.4)
    e = node(ax, cx, 14.05, "End", "terminal", w=2.0, h=0.7)
    for p, q, lab in ((s, a, None), (a, d1, None), (d1, b, "Yes"), (b, c, None), (c, r, None),
                      (r, d2, None), (d2, d3, "Yes"), (d3, e, "No")):
        path(ax, [p["bottom"], q["top"]], lab)
    # loops and No branches
    path(ax, [d1["right"], (8.6, 3.2), (8.6, 14.05), e["right"]], "No", 0, dy=-0.08)
    path(ax, [d2["left"], (0.45, 10.35), (0.45, 6.6), c["left"]],
         "No: new input =\npoint estimate", 0, dx=-1.45, dy=-0.1)
    path(ax, [d3["right"], (7.75, 12.35), (7.75, 4.95), b["right"]], "Yes", 0, dx=0.1, dy=-0.08)
    ax.set_title("(a) Overall procedure", loc="left", fontsize=9)


def panel_b(ax):
    cx = 4.2
    s = node(ax, cx, 0.4, "Start", "terminal", w=2.0, h=0.7)
    a = node(ax, cx, 1.65, "Simulate $N_r$ realisations at the data locations;\nestimate the parameters and their SDs", h=1.1)
    b = node(ax, cx, 3.1, "Find the $N_{in}$ realisations with an\ninvalid ACD")
    c = node(ax, cx, 4.75, "Resample one of the $N_{in}$ realisations\n500 times with a trial RP; estimate the\nparameters and keep the valid ACDs", h=1.4)
    d = node(ax, cx, 6.45, "Compute the nominal CIs for a range\nof NCLs from the valid ACDs")
    d1 = node(ax, cx, 8.1, "All $N_{in}$ realisations\nresampled?", "decision", w=4.0, h=1.4)
    f = node(ax, cx, 9.75, "Find the NCL whose CIs have the\ndesired coverage percentage (CP)")
    d2 = node(ax, cx, 11.4, "All trial RPs\nevaluated?", "decision", w=4.0, h=1.4)
    g = node(ax, cx, 13.0, "Choose the RP with the minimum\nmean CI width (optimal RP)")
    h = node(ax, cx, 14.6, "For the optimal RP, find the quantile level of\nthe true ACD among the valid ACDs of each\nrealisation; $q^*$ = median of these levels", h=1.35)
    e = node(ax, cx, 16.05, "End", "terminal", w=2.0, h=0.7)
    for p, q, lab in ((s, a, None), (a, b, None), (b, c, None), (c, d, None), (d, d1, None),
                      (d1, f, "Yes"), (f, d2, None), (d2, g, "Yes"), (g, h, None), (h, e, None)):
        path(ax, [p["bottom"], q["top"]], lab)
    path(ax, [d1["left"], (0.5, 8.1), (0.5, 4.75), c["left"]], "No: next\nrealisation", 0, dx=-1.3, dy=-0.1)
    path(ax, [d2["right"], (8.4, 11.4), (8.4, 4.75), c["right"]], "No: next RP", 0, dx=0.08, dy=-0.08)
    ax.set_title("(b) Calibration of the RP, the NCL and $q^*$ (ACD = $l_x$ or $l_z$)", loc="left", fontsize=9)


def main():
    use_book_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 8.0))
    for ax, draw, ymax in ((axes[0], panel_a, 16.6), (axes[1], panel_b, 16.6)):
        draw(ax)
        ax.set_xlim(-1.0, 9.3)
        ax.set_ylim(ymax, -0.3)
        ax.axis("off")
    fig.tight_layout(w_pad=0.5)
    save(fig, os.path.join(OUT, "fig2_7_flowchart.png"))


if __name__ == "__main__":
    main()
