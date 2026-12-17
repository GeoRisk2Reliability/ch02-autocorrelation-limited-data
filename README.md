# Chapter 2 - Estimation of the Random Field Parameters of Soil Properties Using Limited Data

Companion code for the book *Probabilistic Geotechnical Site Characterisation Using Limited Data* by Xiao-Hui Qi.

This repository contains the Python code and data for Chapter 2 of the book. The chapter estimates the autocorrelation distances of a soil property by maximum likelihood when data are limited, designs borehole layouts that make both distances estimable, and rescues a collapsed horizontal estimate with a resampling method.

## Installation

1. Install Anaconda (Python 3.8 or later). It includes numpy, scipy, pandas and matplotlib.
2. Open the Anaconda Prompt, change to this folder and run the following command.

```
pip install -e .
```

## Running the scripts

```
cd chapters/ch02
python ex2_4_2_spt.py                                   # Section 2.4.2, SPT example from Singapore (about 1 min)
python ex2_4_4_cpt.py <CPT folder>                      # Section 2.4.4, resampling of CPT data (see the note on data below)
python sim2_1_mle_performance.py                        # Section 2.1, performance of the MLE
python sim2_2_layouts.py --quick                        # Section 2.2, quick version of the layout study
python sim2_3_resampling.py                             # Section 2.3.4, resampling of simulated data
```

Results are written to `chapters/ch02/output/`. Scripts with the option `--jobs` run on several processor cores. On Windows, run them from the Anaconda Prompt, not from an interactive window. All random simulations use fixed seeds, so every run reproduces the numbers of the book.

## Data

The SPT data of Section 2.4.2 are included (`pysitechar/data/spt_singapore.csv`). The CPT data of Section 2.4.4 were published by Jaksa (2017) under the CC BY 4.0 licence at https://doi.org/10.4225/55/59ba10ee71ad7. Download the files `Cd1.txt` to `Cd51.txt` into one folder and pass that folder to `ex2_4_4_cpt.py`.

## Package

The folder `pysitechar/` contains the complete companion package. It is the same in the repositories of all chapters, so functions from other chapters are also available.

## Source

The chapter is based on the following paper.

Qi, X.-H. and Liu, H.-X. (2019). Estimation of autocorrelation distances for in-situ geotechnical properties using limited data. *Structural Safety*, 79, 26-38.

## Licence

The code is released under the MIT licence (see `LICENSE`).
