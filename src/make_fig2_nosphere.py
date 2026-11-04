#!/usr/bin/env python3
"""make_fig2_nosphere.py -- main-text Fig. 2 (five encodings, no sphere encoding) with the revised bounds.

  python make_fig2_nosphere.py --res results_q --out figures

Reads <res>/thresholds_all.json (regen_results.py sweep) and computes the bounds with make_table3.bounds.
Writes fig2a_50pct_nosphere.pdf and fig2b_99pct_nosphere.pdf (file names used by \\includegraphics).
"""
import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from make_table3 import bounds

LS = np.array([64, 128, 256])
STYLE = [("base", "channel-angle baseline", "C0"), ("II", "ball encoding", "C1"),
         ("cube", "centered RGB cube", "C2"), ("hu", "MSR-QCI cube", "C3"), ("fib", "Fibonacci pure states", "C4")]


def panel(T, j, title, with_bounds, path):
    fig, ax = plt.subplots(figsize=(6.4, 5.6))          # same size for both panels
    for key, lab, col in STYLE:
        y = [T.get(f"{key}_{L}", [None, None])[j] for L in LS]
        xs = [L for L, v in zip(LS, y) if v is not None]
        ys = [v for v in y if v is not None]
        if ys:
            ax.plot(xs, ys, "-o", color=col, ms=5, lw=1.4, label=lab)
        for L, v in zip(LS, y):
            if v is None:
                ax.annotate(r"$>2^{24}$", (L, 24.15), ha="center", va="bottom", fontsize=8, color=col)
    if with_bounds:
        B = {L: bounds(int(L)) for L in LS}
        for k, lab, col, ls in (("upper", "upper bound, ball encoding (worst case)", "C7", "--"),
                                ("matching", "lower bound, ball codebook (any measurement)", "C9", "-."),
                                ("pure", "lower bound, pure-state codes", "C5", ":"),
                                ("general", "lower bound, any single-qubit code", "C6", ":")):
            ax.plot(LS, [math.log2(B[L][k]) for L in LS], ls, color=col, marker="o", ms=4, lw=1.3, label=lab)
        ax.axhline(24, color="0.6", lw=0.8)
        ax.text(66, 24.15, r"sweep limit $2^{24}$", ha="left", va="bottom", fontsize=8, color="0.4")
    ax.set_xscale("log", base=2)
    ax.set_xticks(LS)
    ax.set_xticklabels(["64", "128", "256"])
    ax.minorticks_off()
    ax.set_xlabel("$L$")
    ax.set_ylabel(r"$\log_2 n$")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.93, bottom=0.33)   # identical axes box in both panels
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results_q")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    T = json.load(open(os.path.join(a.res, "thresholds_all.json")))
    panel(T, 0, "shots for 50% exact recovery", False, os.path.join(a.out, "fig2a_50pct_nosphere.pdf"))
    panel(T, 1, "shots for 99% exact recovery", True, os.path.join(a.out, "fig2b_99pct_nosphere.pdf"))


if __name__ == "__main__":
    main()
