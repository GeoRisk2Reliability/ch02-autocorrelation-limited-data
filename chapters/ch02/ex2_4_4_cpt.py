"""Section 2.4.4 - resampling method applied to CPT data from Adelaide.

The CPT data are published by Jaksa (2017), https://doi.org/10.4225/55/59ba10ee71ad7
(licence CC BY 4.0).  Download the soundings Cd1.txt ... Cd51.txt into one folder
and pass that folder as the first command-line argument (or set CPT_FOLDER), or
adapt ``load_points`` to read your own CPT data (columns x, z, qc).

Steps (Section 2.3.3):
  1  fit all 48 points                     -> lx invalid
  2  trial resampling, RP = 60 %           -> input lx for the simulations
  3  calibration by simulation             -> optimal RP and NCL (only with --calibrate;
                                              default: RP = 50 %, NCL = 83 % from the study)
  4  resampling of the real data           -> most probable lx and its CI
  5  Figure 2.10

Run:  python ex2_4_4_cpt.py <folder>              (about 25 min on 10 cores)
      python ex2_4_4_cpt.py <folder> --calibrate  (about 1.5 h on 10 cores)
      python ex2_4_4_cpt.py <folder> --quick      (100 realisations, 200 resamples)
"""
import os
import sys
import argparse
import pickle
import numpy as np
import matplotlib.pyplot as plt

import pysitechar as psc
from pysitechar.datasets import read_jaksa_cpt, cpt_grid
from pysitechar.resampling import (resample_fits, ResamplingEstimate, calibrate_resampling,
                                   Calibration)
from pysitechar.plotting import use_book_style, save, histogram, COLORS

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT, exist_ok=True)
# default: the copy of the data in the book folder (book/chapters/chapter 2_limited data/cpt_data_jaksa)
CPT_FOLDER = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                                           "chapters", "chapter 2_limited data", "cpt_data_jaksa"))
X_SOUNDINGS = [0.5, 3.5, 10.5, 13.5, 20.5, 23.5]        # soundings 2, 8, 22, 28, 42, 48
Z_TARGETS = 0.295 + np.array([1.4, 1.8, 2.2, 2.6, 3.0, 3.4, 3.8, 4.2])   # m; nearest reading is used


def load_points(folder):
    cpt = read_jaksa_cpt(folder)
    x, z, qc = cpt_grid(cpt, X_SOUNDINGS, Z_TARGETS)
    return cpt, x, z, qc


def main(folder, quick, jobs, calibrate=False, lx_input=1.5):
    cpt, x, z, qc = load_points(folder)
    tag = "_quick" if quick else ""
    n_real, n_res = (100, 200) if quick else (500, 500)

    # Step 1: all 48 points
    full = psc.fit_mle(x, z, qc)
    print("Step 1 - all data\n" + full.summary())

    # Steps 2-6 as calibrated in the original study (Section 2.4.4): input lx = 1.5 m
    # and lz = 1.0 m, RP = 50 %, NCL with a 95 % coverage percentage = 83 %.
    rp, ncl = 0.50, 0.83
    if calibrate:
        cache = os.path.join(OUT, "cpt_calibration_lx%.2f%s.pkl" % (lx_input, tag))
        if os.path.exists(cache):
            cal = pickle.load(open(cache, "rb"))
        else:
            cal = calibrate_resampling(x, z, mu=full.params["mu"], sigma=full.params["sigma"],
                                       lx=lx_input, lz=1.0, rps=(0.4, 0.5, 0.6, 0.7, 0.8), param="lx",
                                       n_realisations=n_real, n_resample=n_res, rule="paper",
                                       seed=2, n_jobs=jobs)
            pickle.dump(cal, open(cache, "wb"))
        print("\nSteps 2-6 - calibration (input lx = %.2f m, lz = 1.0 m)\n" % lx_input + cal.table())
    else:
        print("\nSteps 2-6 - calibrated values: RP = 50%, NCL = 83%")

    # Step 4: resampling of the real data with the calibrated RP and NCL
    # NOTE - the result changes a little from run to run.  Each run draws
    # different random subsets, so the point estimate (median) and the CI
    # vary from one run (seed) to another: over five seeds the median spans
    # 2.25-2.35 m with 500 resamples and 2.22-2.37 m with 4000 resamples, while
    # the CI bounds settle only with several thousand resamples; see
    # conv2_4_4_resampling.py.  The book quotes 4000 resamples with seed 14
    # (the seed whose median is closest to the average of five seeds, 2.30 m).
    # Change the seed to see the variation.
    n_final = 200 if quick else 4000
    fits = resample_fits(x, z, qc, rp, n_final, seed=14, n_jobs=jobs)
    est = ResamplingEstimate(fits["lx"], fits["valid_lx"], ncl, "lx")    # point estimate = est.median
    print("\nStep 7 - " + est.summary())
    # Step 8: the point estimate must agree with the input of the calibration.
    # With input 1.5 m the median is 2.30 m, so the calibration is repeated with
    # an input close to it (--calibrate --lx-input 2.33): it again gives RP = 50 %
    # and NCL = 83 %, so this result stands (Section 2.4.4).
    diff = abs(est.median - lx_input) / lx_input
    print("Step 8 - point estimate %.2f m vs calibration input %.2f m (difference %.0f%%)%s"
          % (est.median, lx_input, 100 * diff,
             "" if diff <= 0.10 else " -> repeat the calibration with --lx-input %.2f" % est.median))
    pickle.dump({"fits": fits, "estimate": est}, open(os.path.join(OUT, "cpt_resampling%s.pkl" % tag), "wb"))

    figure_2_10(cpt, x, z, fits, est)


def figure_2_10(cpt, x, z, fits, est):
    use_book_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.3, 1.3]})
    ax = axes[0]
    for i, xs in enumerate([1.0, 5.0, 10.0, 15.0, 20.0, 24.5]):
        s = cpt[np.isclose(cpt[:, 0], xs)]
        ax.plot(s[:, 2], s[:, 1], lw=0.6, color=COLORS[0] if i == 0 else "#7d7c78", alpha=0.9)
    ax.set_xlim(0, 15)
    ax.set_ylim(5, 0)
    ax.set_xlabel("$q_c$ (MPa)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("(a) Six soundings", loc="left")
    ax = axes[1]
    ax.plot(x, z, "o", ms=4, color=COLORS[0])
    ax.set_ylim(5, 1)
    ax.set_xlabel("$x$ (m)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("(b) 48 data points", loc="left")
    ax = axes[2]
    v = fits["lx"][fits["valid_lx"]]
    histogram(ax, v, np.linspace(0, max(8, np.percentile(v, 99)), 25), 0, stats=False)
    for b in est.ci:
        ax.axvline(b, color=COLORS[1], lw=1, ls="--")
    ax.axvline(est.median, color="#0b0b0b", lw=1.2)
    ax.set_xlabel("Valid $l_x$ from resampled data (m)")
    ax.set_title("(c) median %.2f m, CI [%.2f, %.2f]" % (est.median, *est.ci), loc="left", fontsize=9)
    fig.tight_layout()
    save(fig, os.path.join(OUT, "fig2_10_cpt_resampling.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=CPT_FOLDER)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--calibrate", action="store_true", help="re-run Steps 2-3 (about 1.5 h)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--lx-input", type=float, default=1.5,
                    help="input lx of the calibration (Step 2), 1.5 m first, then 2.33 m (Step 8)")
    a = ap.parse_args()
    main(a.folder, a.quick, a.jobs, a.calibrate, a.lx_input)
