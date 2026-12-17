"""Section 2.3.4 - the resampling method on simulated data (Figure 2.8, Table 2.5).

Layout: 8 boreholes at x = 0, 5, 50, 55, 100, 105, 150, 155 m, 6 values each at
2 m intervals; lognormal field mu = 50, sigma = 10, lx = 3 m, lz = 2 m.

Run:  python sim2_3_resampling.py              (Figure 2.8, ~2 min)
      python sim2_3_resampling.py --calibrate  (also Table 2.5: 500 realisations x 5 RPs
                                                x 500 resamples, several hours on 10 cores)
"""
import os
import argparse
import pickle
import numpy as np
import matplotlib.pyplot as plt

import pysitechar as psc
from pysitechar.resampling import resample_fits
from pysitechar.plotting import use_book_style, save, histogram

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT, exist_ok=True)
XB = [0, 5, 50, 55, 100, 105, 150, 155]
DEPTHS = [1, 3, 5, 7, 9, 11]


def figure_2_8(jobs):
    x, z = psc.borehole_layout(XB, DEPTHS)
    sims = psc.simulate_lognormal_field(x, z, 50, 10, 3, 2, "exponential", 100, seed=8).T
    picked = []
    for k, y in enumerate(sims):                  # first two realisations with invalid lx
        r = psc.fit_mle(x, z, y)
        if not r.valid["lx"]:
            picked.append((k, y, r.theta[0]))
        if len(picked) == 2:
            break
    use_book_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
    for row, (k, y, lx_full) in enumerate(picked):
        f = resample_fits(x, z, y, 0.8, 500, seed=100 + row, n_jobs=jobs)
        allx, v = f["lx"], f["lx"][f["valid_lx"]]
        top = max(12, np.percentile(allx, 99))
        histogram(axes[row, 0], np.clip(allx, 0, top), np.linspace(0, top, 25), 0, relative=False)
        histogram(axes[row, 1], v, np.linspace(0, top, 25), 0, relative=False)
        for ax, lab in ((axes[row, 0], "before"), (axes[row, 1], "after")):
            ax.axvline(3, color="#0b0b0b", lw=1, ls="--")
            ax.set_xlabel("$l_x$ from resampled data (m)")
            ax.set_title("(%s) Realisation %d, %s removing invalid $l_x$"
                         % ("abcd"[2 * row + (lab == "after")], row + 1, lab), loc="left", fontsize=9)
        print("Realisation %d (simulation no. %d): full-data lx = %.3f m (invalid); "
              "mean of all resampled lx = %.2f m, of valid lx = %.2f m (%d valid)"
              % (row + 1, k + 1, lx_full, np.mean(allx), np.mean(v), len(v)))
    fig.tight_layout()
    save(fig, os.path.join(OUT, "fig2_8_resampled_lx.png"))


def table_2_5(jobs):
    x, z = psc.borehole_layout(XB, DEPTHS)
    cal = psc.calibrate_resampling(x, z, 50, 10, 3, 2, rps=(0.5, 0.6, 0.7, 0.8, 0.9), param="lx",
                                   n_realisations=500, n_resample=500, rule="paper", seed=9,
                                   n_jobs=jobs)
    pickle.dump(cal, open(os.path.join(OUT, "table2_5_calibration.pkl"), "wb"))
    print(cal.table())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    figure_2_8(a.jobs)
    if a.calibrate:
        table_2_5(a.jobs)
