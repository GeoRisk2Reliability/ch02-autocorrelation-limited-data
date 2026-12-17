"""Section 2.1 - performance of the MLE with limited data (Figures 2.1-2.3).

Run:  python sim2_1_mle_performance.py            (500 realisations, ~15 min on 10 cores)
      python sim2_1_mle_performance.py --quick    (100 realisations)
"""
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

import pysitechar as psc
from pysitechar.plotting import use_book_style, save, histogram, COLORS

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT, exist_ok=True)
DEPTHS_2_20 = np.arange(2, 21, 2)          # 10 points per borehole


def study(xb, depths, lx, acf, fit_acf, n, seed, jobs):
    s = psc.layout_study({"layout": xb}, mu=50, sigma=10, lx=lx, lz=2, depths=depths,
                         acf=acf, fit_acf=fit_acf, n_realisations=n, seed=seed, n_jobs=jobs)
    return s.cases[0]


def main(n, jobs):
    use_book_style()
    # Figure 2.1: case 1, 20 boreholes x 10 points, spacing 25 m, lx = 25 m
    case1 = {a: study(np.arange(20) * 25.0, DEPTHS_2_20, 25, a, a, n, 1, jobs)
             for a in ("exponential", "gaussian")}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for j, (p, lab, bins) in enumerate((("lx", "$l_x$", np.linspace(0, 80, 21)),
                                        ("lz", "$l_z$", np.linspace(0, 5, 21)))):
        for i, a in enumerate(("exponential", "gaussian")):
            histogram(axes[j], case1[a]["estimates"][:, j], bins, i,
                      label="Exponential" if i == 0 else "Gaussian")
        axes[j].axvline(25 if p == "lx" else 2, color="#0b0b0b", lw=1, ls="--")
        axes[j].set_xlabel("Estimated %s (m)" % lab)
        axes[j].set_title("(%s) Estimated %s" % ("ab"[j], lab), loc="left")
    for a_ in axes: a_.legend(loc="upper right", fontsize=8)
    save(fig, os.path.join(OUT, "fig2_1_sufficient_data.png"))
    for a, c in case1.items():
        e = c["estimates"]
        print("Case 1, %s: COV of lx %.2f, of lz %.2f" % (a, np.std(e[:, 0]) / np.mean(e[:, 0]),
                                                          np.std(e[:, 1]) / np.mean(e[:, 1])))

    # Figure 2.2: cases 2 and 3, 10 boreholes, spacing 25 m and 50 m
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for j, sp in enumerate((25, 50)):
        for i, a in enumerate(("exponential", "gaussian")):
            c = study(np.arange(10) * float(sp), DEPTHS_2_20, 25, a, a, n, 2 + j, jobs)
            lx = c["estimates"][:, 0]
            histogram(axes[j], np.clip(lx, 0, 100), np.linspace(0, 100, 26), i,
                      label="Exponential" if i == 0 else "Gaussian")
            far = np.mean(np.abs(np.log(lx / 25)) > np.log(3))
            print("Case %d (spacing %d m), %s: share of lx outside [25/3, 75] m = %.0f%%"
                  % (2 + j, sp, a, 100 * far))
        axes[j].axvline(25, color="#0b0b0b", lw=1, ls="--")
        axes[j].set_xlabel("Estimated $l_x$ (m)")
        axes[j].set_title("(%s) Case %d: spacing %d m" % ("ab"[j], 2 + j, sp), loc="left")
    for a_ in axes: a_.legend(loc="upper right", fontsize=8)
    save(fig, os.path.join(OUT, "fig2_2_limited_data.png"))

    # Figure 2.3: wrong estimator, 8 boreholes x 6 points, lx = 15 m
    bls = {"BLS 1": [0, 10, 50, 60, 100, 110, 150, 160], "BLS 2": [0, 20, 50, 70, 100, 120, 150, 170]}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for j, (true_acf, fit_acf) in enumerate((("gaussian", "exponential"), ("exponential", "gaussian"))):
        for i, (name, xb) in enumerate(bls.items()):
            c = study(xb, np.arange(2, 13, 2), 15, true_acf, fit_acf, n, 10 + i + 2 * j, jobs)
            lx = c["estimates"][:, 0]
            histogram(axes[j], np.clip(lx, 0, 60), np.linspace(0, 60, 25), i, label=name)
            print("Data %s, estimator %s, %s: mean lx = %.1f m (true 15 m)"
                  % (true_acf, fit_acf, name, np.mean(lx)))
        axes[j].axvline(15, color="#0b0b0b", lw=1, ls="--")
        axes[j].set_xlabel("Estimated $l_x$ (m)")
        axes[j].set_title("(%s) %s estimator, %s data" % ("ab"[j], fit_acf.capitalize(), true_acf),
                          loc="left")
    for a_ in axes: a_.legend(loc="upper right", fontsize=8)
    save(fig, os.path.join(OUT, "fig2_3_wrong_estimator.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    main(100 if a.quick else 500, a.jobs)


