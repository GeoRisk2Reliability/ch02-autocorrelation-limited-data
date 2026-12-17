"""Section 2.4.2 - SPT data from Singapore: the complete workflow.

Steps: stationarity check -> trend selection (BIC) -> residual checks ->
ACF model selection -> MLE of the ACDs -> comparison of two borehole layouts.
Also draws Figure 2.9.

Run:  python ex2_4_2_spt.py
"""
import os
import numpy as np
import matplotlib.pyplot as plt

import pysitechar as psc
from pysitechar.plotting import use_book_style, save, COLORS, MARKERS

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT, exist_ok=True)


def main():
    data = psc.datasets.load("spt_singapore")
    x, z, n60 = data["x"].values, data["z"].values, data["value"].values
    print("%d SPT N60 values in %d boreholes\n" % (len(n60), data["borehole_no"].nunique()))

    # Step 1: is N60 stationary?  (Kendall's tau test)
    for name, c in (("x", x), ("z", z)):
        t = psc.kendall_test(n60, c)
        print("Kendall test of N60 with %s: tau = %.3f, p = %.3g, stationary: %s"
              % (name, t["tau"], t["p"], t["stationary"]))

    # Step 2: choose the trend by BIC (trend models 1-7, exponential ACF)
    print("\nTrend selection")
    ranking = psc.select_trend(x, z, n60, acf="exponential")
    best = ranking[0][2]
    print("best trend:", best.trend)

    # Step 3: residuals - no remaining trend, equal variance
    res = psc.residuals(best, x, z, n60)
    for name, c in (("x", x), ("z", z)):
        t = psc.kendall_test(res, c)
        print("Kendall test of residuals with %s: p = %.3g, stationary: %s" % (name, t["p"], t["stationary"]))
    for name, p, ok in psc.bartlett_split_test(x, z, res):
        print("Bartlett test, %s: p = %.3f, equal variance: %s" % (name, p, ok))

    # Step 4: choose the ACF model (Bayesian model class selection)
    print("\nACF model selection")
    psc.select_acf(x, z, n60, trend=best.trend)

    # Step 5: MLE with all data
    print("\nAll data")
    print(best.summary())

    # Step 6: two layouts of ten boreholes (Table 2.6)
    bh = data["borehole_no"].values
    for label, keep in (("Scheme 1 (clustered)", [1, 2, 5, 7, 9, 10, 13, 15, 17, 18]),
                        ("Scheme 2 (evenly spread)", [1, 3, 5, 7, 9, 11, 13, 15, 17, 19])):
        s = np.isin(bh, keep)
        r = psc.fit_mle(x[s], z[s], n60[s], acf="exponential", trend=best.trend)
        print("\n" + label)
        print(r.summary())

    figure_2_9(data)


def figure_2_9(data):
    use_book_style()
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 4.2], hspace=0.55)
    bhx = data.groupby("borehole_no")["x"].first()
    ax = fig.add_subplot(gs[0])
    ax.plot(bhx.values, np.zeros(len(bhx)), "o", color=COLORS[0], ms=6)
    for k, xv in bhx.items():
        ax.annotate(str(k), (xv, 0), textcoords="offset points", xytext=(0, 6 if k % 2 else -13),
                    ha="center", fontsize=7.5)
    ax.set_yticks([])
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-10, 410)
    ax.set_ylim(-1, 1)
    ax.set_xlabel("Projection distance, $x$ (m)")
    ax.set_title("(a) Borehole positions (numbered from left)", loc="left")
    ax = fig.add_subplot(gs[1])
    for k, g in data.groupby("borehole_no"):
        g = g.sort_values("z")
        ax.plot(g["x"] + 0 * g["z"], g["z"], "-", color="#c9c8c3", lw=0.6, zorder=1)
    sc = ax.scatter(data["x"], data["z"], c=data["value"], cmap="Blues", vmin=0, vmax=75,
                    s=28, edgecolors="#184f95", linewidths=0.5, zorder=2)
    cb = fig.colorbar(sc, ax=ax, pad=0.015)
    cb.set_label("Corrected blow count, $N_{60}$")
    cb.outline.set_visible(False)
    ax.set_xlim(-10, 410)
    ax.set_xlabel("Projection distance, $x$ (m)")
    ax.set_ylabel("Elevation, $z$ (m)")
    ax.set_title("(b) $N_{60}$ of sand in the Old Alluvium (131 values)", loc="left")
    save(fig, os.path.join(OUT, "fig2_9_spt_data.png"))


if __name__ == "__main__":
    main()
