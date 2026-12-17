"""Section 2.4.4 - calibration of the resampling method for the CPT data,
with iteration on the input lx (Steps 2-8 of Section 2.3.3).

Calibration (calibrate_resampling_pooled): N_PROBLEM data sets giving an invalid
lx (problem realisations) are simulated; every one is resampled at every RP in
batches of 100 until it has at least MIN_VALID valid estimates (realisations
that cannot reach it within 3000 resamples are kept with what they have); then 300
resamples are added per round and the calibration (optimal RP, NCL, q*) is
recalculated until the optimal RP is unchanged and NCL and q* change by < 3 %.
Invalid resampled estimates are removed before any quantile is taken.

Step 8 (self-consistency) uses a cheap point estimate of the real data (batches
of 1000 until >= 500 valid); once it agrees with the input lx within 10 %,
the real data are resampled precisely (batches of 5000 until >= 500 valid).

Run:  python cal2_4_4_cpt_adaptive.py <folder with Cd1.txt ... Cd51.txt>
Results: output/cpt_pooled_*.pkl (checkpoints), output/cpt_adaptive_summary.txt,
         output/cpt_adaptive_results.pkl, output/fig2_12_calibration_convergence.png
"""
import os
import argparse
import pickle
import numpy as np
import matplotlib.pyplot as plt

import pysitechar as psc
from pysitechar.resampling import (resample_fits, ResamplingEstimate, calibrate_resampling_pooled,
                                   resample_until_valid, pooled_info_lines, pooled_history_line)
from pysitechar.plotting import use_book_style, save, COLORS, MARKERS
from ex2_4_4_cpt import load_points, CPT_FOLDER, OUT

RPS = (0.3, 0.35, 0.4, 0.5, 0.6, 0.7)
NCL_GRID = np.r_[np.round(np.arange(0.50, 0.995, 0.01), 2), 0.995]
TOL_INPUT = 0.10          # Step 8: stop when point estimate and input differ by <= 10 %
N_PROBLEM = 200           # problem realisations (invalid lx) per iteration
MIN_VALID = 300           # valid resampled estimates per problem realisation and RP (first round)
CHEAP_SEED, FINAL_SEED = 12345, 15


def main(folder, jobs, lx_start=None, max_outer=4):
    _, x, z, qc = load_points(folder)
    full = psc.fit_mle(x, z, qc)
    mu, sigma, lz = full.params["mu"], full.params["sigma"], full.params["lz"]
    log = open(os.path.join(OUT, "cpt_adaptive_summary.txt"), "a")

    def say(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    # Step 2: input lx from a trial resampling (median of the valid estimates at RP = 60 %)
    say("full data: mu = %.3f, sigma = %.3f, lz = %.3f, lx invalid" % (mu, sigma, lz))
    if lx_start is None:
        trial = resample_fits(x, z, qc, 0.6, 500, seed=1, n_jobs=jobs)
        lx_in = float(np.median(trial["lx"][trial["valid_lx"]]))
        say("Step 2: trial resampling (RP 60%%) -> input lx = %.2f m" % lx_in)
    else:
        lx_in = lx_start
        say("Step 2: input lx = %.2f m (given)" % lx_in)
    say("trial RPs: " + ", ".join("%.0f%%" % (100 * rp) for rp in RPS))
    results = []
    for it in range(1, max_outer + 1):
        say("\n=== iteration %d: input lx = %.2f m, lz = %.2f m ===" % (it, lx_in, lz))
        cal, hist, info = calibrate_resampling_pooled(
            x, z, mu, sigma, lx_in, lz, rps=RPS, param="lx", n_problem=N_PROBLEM, ncl=NCL_GRID,
            rule="paper", seed=100 + it, n_jobs=jobs, checkpoint=os.path.join(OUT, "cpt_pooled_lx%.2f_%drp_v%d.pkl" % (lx_in, len(RPS), MIN_VALID)),
            min_valid=MIN_VALID)
        for line in pooled_info_lines(info, RPS):
            say("  " + line)
        for h in hist:
            say("  " + pooled_history_line(h))
        say(cal.table())
        if cal.best_rp is None:
            say("no trial RP reaches the target coverage - extend the RPs or the NCL grid")
            break
        # Step 8: cheap point estimate of the real data (batches of 1000 until >= 500 valid)
        fits = resample_until_valid(x, z, qc, cal.best_rp, "lx", min_valid=500, batch=1000,
                                    seed=CHEAP_SEED, n_jobs=jobs)
        cheap = ResamplingEstimate(fits["lx"], fits["valid_lx"], cal.best_ncl, "lx",
                                   point_quantile=cal.best_point_quantile)
        change = abs(cheap.point - lx_in) / lx_in
        say("Step 8: cheap point estimate %.2f m (%d valid of %d) vs input %.2f m (difference %.0f%%)"
            % (cheap.point, cheap.n_valid, len(cheap.values), lx_in, 100 * change))
        results.append({"input": lx_in, "cal": cal, "history": hist, "info": info, "cheap": cheap})
        pickle.dump(results, open(os.path.join(OUT, "cpt_adaptive_results.pkl"), "wb"))
        if change <= TOL_INPUT:
            say("converged")
            break
        lx_in = round(cheap.point, 2)
    # Step 7: precise resampling of the real data with the calibrated recipe
    cal = results[-1]["cal"]
    fits = resample_until_valid(x, z, qc, cal.best_rp, "lx", min_valid=500, batch=5000,
                                seed=FINAL_SEED, n_jobs=jobs)
    est = ResamplingEstimate(fits["lx"], fits["valid_lx"], cal.best_ncl, "lx",
                             point_quantile=cal.best_point_quantile)
    say("\nStep 7 (final): RP %.0f%%, NCL %.1f%%, q* %.3f" % (100 * cal.best_rp, 100 * cal.best_ncl,
                                                          cal.best_point_quantile))
    say("  " + est.summary())
    results[-1]["estimate"] = est
    pickle.dump(results, open(os.path.join(OUT, "cpt_adaptive_results.pkl"), "wb"))
    figure(results)


def figure(results):
    """Convergence of the calibration (final iteration): NCL and q* of every RP
    against the number of resamples per problem realisation."""
    use_book_style()
    hist = results[-1]["history"]
    n = [h["n_resample"] for h in hist]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for j, rp in enumerate(hist[0]["rps"]):
        ncl = [np.nan if h["ncl"][j] is None else 100 * h["ncl"][j] for h in hist]
        q = [100 * h["q"][j] for h in hist]
        lab = "RP = %.0f%%" % (100 * rp)
        axes[0].plot(n, ncl, marker=MARKERS[j], color=COLORS[j], label=lab)
        axes[1].plot(n, q, marker=MARKERS[j], color=COLORS[j], label=lab)
    axes[0].set_ylabel("Calibrated NCL (%)")
    axes[1].set_ylabel("Quantile of the true $l_x$, $q^*$ (%)")
    for ax in axes:
        ax.set_xlabel("Mean resamples per problem realisation")
    axes[0].legend(fontsize=8, loc="center right", ncol=2)
    axes[0].set_title("(a) NCL for 95% coverage", loc="left")
    axes[1].set_title("(b) Point-estimate quantile $q^*$", loc="left")
    fig.tight_layout()
    save(fig, os.path.join(OUT, "fig2_12_calibration_convergence.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=CPT_FOLDER)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--lx-start", type=float, default=None,
                    help="input lx for the first iteration (default: from a trial resampling)")
    a = ap.parse_args()
    main(a.folder, a.jobs, a.lx_start)
