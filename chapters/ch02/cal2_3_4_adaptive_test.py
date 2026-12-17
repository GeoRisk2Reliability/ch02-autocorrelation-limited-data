"""Section 2.3.4 - does the calibration of Table 2.5 converge?

Calibration with 200 problem realisations; the number of resamples per
realisation is increased in steps of 300 until the optimal RP is unchanged and
its NCL and q* change by < 3 % (calibrate_resampling_pooled).  Simulated
example: 8 boreholes at x = 0, 5, 50, 55, 100, 105, 150, 155 m, lx = 3 m,
lz = 2 m, mu = 50, sigma = 10.  The original study used 150 problem
realisations and 500 resamples.

Run:  python cal2_3_4_adaptive_test.py [--param lx|lz]
"""
import os
import argparse
import numpy as np

import pysitechar as psc
from pysitechar.resampling import calibrate_resampling_pooled, pooled_info_lines, pooled_history_line

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
NCL_GRID = np.r_[np.round(np.arange(0.50, 0.995, 0.01), 2), 0.995]


def main(param, jobs):
    x, z = psc.borehole_layout([0, 5, 50, 55, 100, 105, 150, 155], [1, 3, 5, 7, 9, 11])
    rps = (0.5, 0.6, 0.7, 0.8) if param == "lx" else (0.4, 0.5, 0.6, 0.7)
    cal, hist, info = calibrate_resampling_pooled(
        x, z, 50, 10, 3, 2, rps=rps, param=param, n_problem=200, ncl=NCL_GRID, rule="paper",
        seed=31, n_jobs=jobs, checkpoint=os.path.join(OUT, "sim_pooled_%s.pkl" % param))
    with open(os.path.join(OUT, "sim_adaptive_%s_summary.txt" % param), "w") as f:
        for line in pooled_info_lines(info, rps) + [pooled_history_line(h) for h in hist] + [cal.table()]:
            print(line)
            f.write(line + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--param", default="lx", choices=["lx", "lz"])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    main(a.param, a.jobs)
