"""Section 2.3.4 - calibration of the resampling method for lz.

Only about 5-6 % of the realisations give an invalid lz, so many realisations
are simulated (default 2700) to obtain about 150 with an invalid lz; with few
invalid realisations the coverage percentage, and hence the NCL, fluctuates.

Layout and parameters as in sim2_3_resampling.py (lx = 3 m, lz = 2 m).

Run:  python sim2_3b_lz_calibration.py [--n 2700] [--jobs 10]     (about 1-2 h on 10 cores)
"""
import os
import argparse
import pickle
import numpy as np

import pysitechar as psc
from pysitechar.resampling import Calibration

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT, exist_ok=True)
XB = [0, 5, 50, 55, 100, 105, 150, 155]
DEPTHS = [1, 3, 5, 7, 9, 11]
NCL = np.r_[np.round(np.arange(0.50, 0.995, 0.01), 2), 0.995]   # finer and lower than the lx grid
RPS = (0.3, 0.4, 0.5, 0.6, 0.7)   # the study considered RP >= 40 %; RP = 30 % leaves only 14 of 48 data
# Result (seed 21, 103 problem realisations): RP 40 % -> NCL 64 %, mean CI width 2.1 m (as in the study).
# At RP = 30 % the coverage already exceeds 95 % at the lowest NCL of the grid (50 %).


def main(n, jobs):
    x, z = psc.borehole_layout(XB, DEPTHS)
    cache = os.path.join(OUT, "lz_calibration_%d.pkl" % n)
    if os.path.exists(cache):
        cal = pickle.load(open(cache, "rb"))
    else:
        cal = psc.calibrate_resampling(x, z, 50, 10, 3, 2, rps=RPS, param="lz", ncl=NCL,
                                       n_realisations=n, n_resample=500, rule="paper",
                                       seed=21, n_jobs=jobs)
        pickle.dump(cal, open(cache, "wb"))
    print(cal.table())
    strict = Calibration(cal.rps, cal.ncl_grid, cal.cp, cal.width, cal.target, "at_least", "lz")
    print("(rule 'at_least': optimal RP = %s, NCL = %s)" % (strict.best_rp, strict.best_ncl))
    with open(os.path.join(OUT, "table_lz_calibration.txt"), "w") as f:
        f.write(cal.table() + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2700)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    main(a.n, a.jobs)
