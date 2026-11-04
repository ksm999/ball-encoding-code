#!/usr/bin/env python3
"""make_figs_n.py -- regenerate main-text Figs. 2 and 4 and Supplementary Fig. S2 with the shot count
written as n (the manuscript uses S for the HSL saturation). Standalone: numpy, pandas, matplotlib.

  python make_figs_n.py --results construct2_package/results --out figures_n
  python make_figs_n.py --results results --only fig_encodings          # one figure

Inputs in --results (written by the earlier sweep scripts):
  thresholds_all.json   {"<scheme>_<L>": [log2 n for 50%, log2 n for 99%]}, null if not reached
  sweep_shots.csv       scheme, L, log2S, seed, exact          (column log2S = log2 of the shot count)
  coherent.csv          scheme, kind, L, seed, eps, exact, exact_inf
Schemes: base (channel-wise angles), II (ball encoding), cube (centered RGB cube), hu (MSR-QCI cube),
fib (Fibonacci pure states), I (sphere encoding).

Outputs (file names match the \\includegraphics calls):
  fig_encodings.png   main-text Fig. 2
  fig_coherent.png    main-text Fig. 4
  fig_shots.png       Supplementary Fig. S2
"""
import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.8,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
COL = {"I": "#b2182b", "II": "#2166ac", "base": "#555555"}
LAB = {"I": "sphere encoding", "II": "ball encoding", "base": "channel-angle baseline"}
MK = {64: "o", 128: "s", 256: "^"}
LS = np.array([64, 128, 256])


def fig_encodings(res, out):
    T = json.load(open(os.path.join(res, "thresholds_all.json")))
    sty = {"base": ("channel-angle baseline (qubit + channel label)", "0.45", "s", "--"),
           "II": ("ball encoding", "#2166ac", "o", "-"),
           "cube": ("centered RGB cube", "#4dac26", "D", "-"),
           "hu": ("MSR-QCI cube (Hu et al.)", "#e08214", "v", "-"),
           "fib": ("Fibonacci pure states", "#8073ac", "^", "-"),
           "I": ("sphere encoding", "#b2182b", "P", "-")}
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.1))
    for k, (lab, c, m, ls) in sty.items():
        for j, a in enumerate(ax):
            y = [T[f"{k}_{L}"][j] for L in LS]
            xs = [L for L, v in zip(LS, y) if v is not None]
            ys = [v for v in y if v is not None]
            if ys:
                a.plot(xs, ys, ls, marker=m, color=c, ms=4, lw=1, label=lab)
    s50 = T["I_64"][0]                       # sphere encoding, 50%: extrapolated along n/L^4
    if s50 is not None:
        ax[0].plot([64, 128, 256], [s50, s50 + 4, s50 + 8], ":", color="#b2182b", lw=1)
        ax[0].plot([128, 256], [s50 + 4, s50 + 8], "P", color="#b2182b", ms=4, mfc="none")
    lnf = math.log(1 / (8 * 0.01 * (1 - 0.02)))                      # Theorem 2, delta = 0.01
    ax[1].plot(LS, np.log2(lnf / 16 * LS.astype(float) ** 3), "k:", lw=1.2, label="lower bound, pure-state codes")
    ax[1].plot(LS, np.log2(lnf / 9.26 * LS.astype(float) ** 2), "k-.", lw=1.2, label="lower bound, any single-qubit code")
    N = LS - 1.0                                                      # Theorem 3, delta = 0.01
    ax[1].plot(LS, np.log2(72 * N ** 2 * math.log(6 / 0.01)), "--", color="#2166ac", lw=1.2,
               label="upper bound, ball encoding (worst case)")
    for a, t in zip(ax, ["a  shots for 50% exact recovery", "b  shots for 99% exact recovery"]):
        a.set_xscale("log", base=2)
        a.set_xticks(LS)
        a.set_xticklabels(["64", "128", "256"])
        a.minorticks_off()
        a.set_xlabel("$L$")
        a.set_ylabel(r"$\log_2 n$")
        a.set_title(t, loc="left", fontsize=8.5)
        a.grid(alpha=.25, lw=.5)
    ax[0].set_ylim(12, 34)
    ax[1].set_ylim(5.5, 26)                     # room below the bounds for the legend
    ax[1].set_yticks(range(6, 27, 2))
    fig.subplots_adjust(wspace=0.28)
    ax[1].axhline(24, color="0.7", lw=.6)
    ax[1].text(66, 24.25, "sweep limit $2^{24}$", fontsize=6.5, color="0.4")
    ax[0].legend(fontsize=6.2, frameon=False, loc="upper left")
    h, l = ax[1].get_legend_handles_labels()
    ax[1].legend(h[-3:], l[-3:], fontsize=6.2, frameon=False, loc="lower right")
    plt.savefig(os.path.join(out, "fig_encodings.png"))
    plt.close()


def fig_shots(res, out):
    d = pd.read_csv(os.path.join(res, "sweep_shots.csv"))
    g = d.groupby(["scheme", "L", "log2S"]).exact.mean().reset_index()
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
    for s in ("I", "II", "base"):
        for L in (64, 128, 256):
            sub = g[(g.scheme == s) & (g.L == L)].sort_values("log2S")
            if sub.empty:
                continue
            x = 2.0 ** sub.log2S
            ax[0].semilogx(x, 100 * sub.exact, "-" + MK[L], color=COL[s], ms=3, lw=0.9,
                           label=(LAB[s] if L == 64 else None), base=2)
            tgt = ax[2] if s == "I" else ax[1]
            tgt.semilogx(x / L ** (4 if s == "I" else 2), 100 * sub.exact, "-" + MK[L],
                         color=COL[s], ms=3, lw=0.9, base=2)
    ax[0].set_xlabel("shots per pixel $n$")
    ax[0].set_ylabel("exact recovery (%)")
    ax[1].set_xlabel("$n/L^2$")
    ax[2].set_xlabel("$n/L^4$")
    ax[0].set_title("a", loc="left")
    ax[1].set_title("b  ball encoding and baseline", loc="left", fontsize=8)
    ax[2].set_title("c  sphere encoding", loc="left", fontsize=8)
    h, l = ax[0].get_legend_handles_labels()          # one legend above the panels
    fig.legend(h, l, fontsize=7, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.99))
    for L in (64, 128, 256):
        ax[2].plot([], [], MK[L], color="k", ms=3, label=f"$L={L}$")
    ax[2].legend(fontsize=6.5, frameon=False, loc="upper left")
    plt.savefig(os.path.join(out, "fig_shots.png"))
    plt.close()


def fig_coherent(res, out):
    c = pd.read_csv(os.path.join(res, "coherent.csv"))
    c = c[(c.kind == "theta") & (c.seed == 0) & (c.eps > 0)]
    fig, a = plt.subplots(figsize=(3.4, 2.7))
    for s, name in (("I", "sphere"), ("II", "ball")):
        for L in (64, 128, 256):
            sub = c[(c.scheme == s) & (c.L == L)].sort_values("eps")
            if sub.empty:
                continue
            a.semilogx(sub.eps, 100 * sub.exact_inf, "-" + MK[L], color=COL[s], ms=3, lw=0.9,
                       label=f"{name}, $L={L}$")
    a.axvspan(1e-4, 1e-3, color="0.9", zorder=0)
    a.text(1.1e-4, 45, "coherent error\nrange", fontsize=7)
    a.set_xlabel(r"polar rotation offset $\varepsilon$ (rad)")
    a.set_ylabel(r"exact recovery, $n\to\infty$ (%)")
    a.legend(fontsize=6, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    plt.savefig(os.path.join(out, "fig_coherent.png"))
    plt.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures_n")
    ap.add_argument("--only", nargs="+", choices=["fig_encodings", "fig_shots", "fig_coherent"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = {"fig_encodings": fig_encodings, "fig_shots": fig_shots, "fig_coherent": fig_coherent}
    for name in a.only or jobs:
        try:
            jobs[name](a.results, a.out)
            print("wrote", os.path.join(a.out, name + ".png"))
        except FileNotFoundError as e:
            print(f"skip {name}: {e}")


if __name__ == "__main__":
    main()
