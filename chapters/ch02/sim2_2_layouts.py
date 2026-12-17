"""Section 2.2 - borehole layout design (Figures 2.4-2.6, Table 2.3).

Run:  python sim2_2_layouts.py            (500 realisations, ~30 min on 10 cores)
      python sim2_2_layouts.py --quick    (100 realisations)
"""
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

import pysitechar as psc
from pysitechar.plotting import use_book_style, save, histogram, COLORS, MARKERS
from pysitechar.mle import neg_log_likelihood, trend_matrix
from pysitechar.random_field import lags

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT, exist_ok=True)


def figure_2_4(n, jobs):
    """Equally spaced boreholes: RMSRE against spacing / lx (true lx = 10 m)."""
    nsi = [0.25, 0.5, 0.75, 1, 1.5, 2.5, 5]
    layouts = {"%.2f" % r: list(np.arange(8) * 10.0 * r) for r in nsi}
    s = psc.layout_study(layouts, lx=10, n_realisations=n, seed=4, n_jobs=jobs)
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    keys = [("lx", "$l_x$"), ("lz", "$l_z$"), ("sigma", r"$\sigma$"), ("mu", r"$\mu$"), ("average", "Average")]
    for i, (k, lab) in enumerate(keys):
        y = [c["rmsre"][k] for c in s.cases]
        ax.plot(nsi, y, marker=MARKERS[i], ms=5, color=COLORS[i], lw=1.5 if k != "average" else 2.2,
                label=lab)
    ax.set_xlabel("Borehole spacing / true $l_x$")
    ax.set_ylabel("RMSRE")
    ax.legend(ncol=3, loc="upper center")
    ax.set_ylim(0, None)
    save(fig, os.path.join(OUT, "fig2_4_equal_spacing.png"))
    print(s.rmsre_table())


def figure_2_5():
    fig, axes = plt.subplots(4, 2, figsize=(7.2, 4.2), sharex=True)
    for ax, (name, xb) in zip(axes.T.ravel(), psc.SCHEMES.items()):
        for xv in xb:
            ax.plot([xv, xv], [0, 12], color=COLORS[0], lw=1.4)
        ax.plot(np.repeat(xb, 6), np.tile(psc.SCHEME_DEPTHS, 8), "o", ms=2.2, color=COLORS[0])
        ax.set_ylim(13, -1)
        ax.set_yticks([0, 12])
        ax.grid(False)
        ax.set_title("Scheme %s" % name, loc="left", fontsize=9, pad=2)
    for ax in axes[-1]:
        ax.set_xlabel("$x$ (m)")
    fig.tight_layout(rect=(0.03, 0, 1, 1))
    fig.text(0.005, 0.5, "Depth (m)", rotation=90, va="center", fontsize=9)   # works with matplotlib < 3.4
    save(fig, os.path.join(OUT, "fig2_5_layout_schemes.png"))


def table_2_3(n, jobs):
    s = psc.layout_study(psc.SCHEMES, lx=[3, 10, 15], n_realisations=n, seed=5, n_jobs=jobs)
    txt = s.rmsre_table()
    print(txt)
    with open(os.path.join(OUT, "table2_3_rmsre.txt"), "w") as f:
        f.write(txt + "\n")
    return s


def figure_2_6(study):
    """Scheme G, true lx = 3 m: histogram of lx and the likelihood profile of
    one realisation with an invalid lx."""
    case = [c for c in study.cases if c["layout"] == "G" and c["lx"] == 3][0]
    est = case["estimates"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    histogram(axes[0], est[:, 0], np.linspace(0, 12, 25), 0, pos=(0.97, 0.75))
    axes[0].axvline(3, color="#0b0b0b", lw=1, ls="--")
    axes[0].set_xlabel("Estimated $l_x$ (m)")
    axes[0].set_title("(a)", loc="left")
    # one realisation with invalid lx: regenerate it with the same seed
    x, z = psc.borehole_layout(psc.SCHEMES["G"], psc.SCHEME_DEPTHS)
    sims = psc.simulate_lognormal_field(x, z, 50, 10, 3, 2, "exponential", 200, seed=6).T
    for y in sims:
        r = psc.fit_mle(x, z, y)
        if not r.valid["lx"]:
            break
    X = trend_matrix(x, z, "1")
    dx, dz = lags(x, z)
    for ax, grid, lab in ((axes[1], np.linspace(0.001, 10, 400), "(b)"),
                          (axes[2], np.linspace(0.001, 1.0, 400), "(c) detail of (b)")):
        ll = [-neg_log_likelihood(np.r_[g, r.theta[1:]], y, dx, dz, X) for g in grid]
        ax.plot(grid, ll, color=COLORS[0])
        ax.axvline(r.theta[0], color=COLORS[1], lw=1, ls=":")
        ax.set_xlabel("$l_x$ (m)")
        ax.set_title(lab, loc="left")
    axes[1].set_ylabel("Log-likelihood")
    fig.tight_layout()
    save(fig, os.path.join(OUT, "fig2_6_loglikelihood.png"))
    print("Figure 2.6: realisation with lx = %.3f m; std of ln lx = %s" % (r.theta[0], r.std_log[0]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    n = 100 if a.quick else 500
    use_book_style()
    figure_2_5()
    figure_2_4(n, a.jobs)
    figure_2_6(table_2_3(n, a.jobs))
