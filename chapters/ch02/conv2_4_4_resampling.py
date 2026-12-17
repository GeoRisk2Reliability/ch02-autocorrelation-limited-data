"""Section 2.4.4 - convergence of the resampling result with the number of resamples.

For several random seeds, draw up to 4000 random subsets (RP = 50 %) of the 48
CPT points and compute the point estimate (median of the valid estimates) and the CI (NCL = 83 %)
of lx from the first 250, 500, 1000, 2000 and 4000 subsets.  Shows how the
run-to-run (seed-to-seed) variation decreases as the number of resamples grows.

Run:  python conv2_4_4_resampling.py <folder with Cd1.txt ... Cd51.txt>   (~30-40 min on 10 cores)
"""
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

from pysitechar.resampling import resample_fits, ResamplingEstimate
from pysitechar.plotting import use_book_style, save, COLORS, MARKERS
from ex2_4_4_cpt import load_points, CPT_FOLDER, OUT

SIZES = [250, 500, 1000, 2000, 4000]
SEEDS = [11, 12, 13, 14, 15]
RP, NCL = 0.50, 0.83


def main(folder, jobs):
    cache = os.path.join(OUT, "cpt_convergence.npz")
    if os.path.exists(cache):
        c = np.load(cache)
        lx, valid = c["lx"], c["valid"]
    else:
        _, x, z, qc = load_points(folder)
        lx, valid = [], []
        for s in SEEDS:
            f = resample_fits(x, z, qc, RP, max(SIZES), seed=s, n_jobs=jobs)
            lx.append(f["lx"])
            valid.append(f["valid_lx"])
            print("seed %d done" % s, flush=True)
        lx, valid = np.array(lx), np.array(valid)
        np.savez(cache, lx=lx, valid=valid)

    res = np.zeros((len(SEEDS), len(SIZES), 4))     # median, lower, upper, share valid
    for i in range(len(SEEDS)):
        for j, n in enumerate(SIZES):
            e = ResamplingEstimate(lx[i, :n], valid[i, :n], NCL, "lx")
            res[i, j] = e.median, e.ci[0], e.ci[1], e.n_valid / n
    print("%6s | %-22s | %-22s | %-22s | %s" % ("n", "median: mean (range)", "lower CI mean (range)",
                                                 "upper CI mean (range)", "valid"))
    for j, n in enumerate(SIZES):
        cols = ["%.2f (%.2f-%.2f)" % (res[:, j, k].mean(), res[:, j, k].min(), res[:, j, k].max())
                for k in range(3)]
        print("%6d | %-22s | %-22s | %-22s | %.0f%%" % (n, *cols, 100 * res[:, j, 3].mean()))
    with open(os.path.join(OUT, "table_cpt_convergence.txt"), "w") as fh:
        for j, n in enumerate(SIZES):
            fh.write("%d %s\n" % (n, " ".join("%.4f" % v for v in res[:, j, :3].ravel())))

    use_book_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for i, s in enumerate(SEEDS):
        kw = dict(color=COLORS[0], alpha=0.55, lw=0.9, marker=MARKERS[i], ms=4)
        axes[0].plot(SIZES, res[i, :, 0], **kw)
        axes[1].plot(SIZES, res[i, :, 1], **kw)
        axes[1].plot(SIZES, res[i, :, 2], **dict(kw, color=COLORS[1]))
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(SIZES)
        ax.set_xticklabels([str(n) for n in SIZES])
        ax.set_xlabel("Number of resamples")
    axes[0].set_ylabel("Median of the valid $l_x$ (m)")
    axes[0].set_title("(a) Point estimate (median), 5 seeds", loc="left")
    axes[1].set_ylabel("CI bound of $l_x$ (m)")
    axes[1].set_title("(b) Lower (blue) and upper (orange) CI bounds", loc="left")
    fig.tight_layout()
    save(fig, os.path.join(OUT, "fig2_11_resampling_convergence.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=CPT_FOLDER)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    main(a.folder, a.jobs)
