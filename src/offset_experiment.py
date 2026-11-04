#!/usr/bin/env python3
"""offset_experiment.py -- coherent preparation offsets for the ball encoding (main-text Fig. 4,
Corollary 1, Supplementary Table S6).

Each sampled color is prepared with the circuit of main-text Eq. (6), whose three rotation angles are
2*alpha_c (ancilla, sets |r_c|), theta_c and phi_c (direction). An offset eps is added to
  polar         theta_c                       (displacement |r_c| eps along the meridian)
  ancilla       2*alpha_c                     (displacement up to eps*sqrt(1-|r_c|^2), radial)
  azimuth       phi_c                         (displacement |r_c| sin(theta_c) eps)
  simultaneous  2*alpha_c, theta_c and phi_c  (displacement up to sqrt(2) eps to first order)
and the offset state is decoded without sampling noise (n -> infinity), and optionally at n shots.

  python offset_experiment.py --out results                    # all grids, 20,000 colors, 3 seeds
  python offset_experiment.py --out results --shots 1048576    # also the finite-shot loss at 2^20
  python offset_experiment.py --quick                          # L=256 only, 2,000 colors, one seed

Writes <out>/offsets.csv and prints the tables used in the manuscript.
Uses ball_encode / ball_decode / tomography from regen_results.py (same folder).
"""
import argparse
import os

import numpy as np
import pandas as pd

from regen_results import ball_decode, ball_encode, tomography

EPS = [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 1.39e-3, 1.96e-3, 3e-3, 4e-3, 6e-3]
KINDS = ["polar", "ancilla", "azimuth", "simultaneous"]


def angles(R):
    n = np.linalg.norm(R, axis=1)
    two_alpha = np.arccos(np.clip(n, 0, 1))
    theta = np.where(n > 0, np.arccos(np.clip(R[:, 2] / np.maximum(n, 1e-300), -1, 1)), 0.0)
    phi = np.where(n > 0, np.arctan2(R[:, 1], R[:, 0]), 0.0)
    return two_alpha, theta, phi


def prepare(two_alpha, theta, phi):
    s = np.cos(two_alpha)
    return np.stack([s * np.sin(theta) * np.cos(phi), s * np.sin(theta) * np.sin(phi), s * np.cos(theta)], 1)


def offset_state(R, kind, eps):
    a, t, p = angles(R)
    if kind in ("ancilla", "simultaneous"):
        a = a + eps
    if kind in ("polar", "simultaneous"):
        t = t + eps
    if kind in ("azimuth", "simultaneous"):
        p = p + eps
    return prepare(a, t, p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grids", type=int, nargs="+", default=[64, 128, 256])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-colors", type=int, default=20000)
    ap.add_argument("--shots", type=int, default=0, help="also decode at this budget (0 = only n -> inf)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.grids, a.seeds, a.n_colors = [256], [0], 2000
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for L in a.grids:
        for seed in a.seeds:
            C = np.random.default_rng((L, seed, 555)).integers(0, L, (a.n_colors, 3))   # same colors as coherent.csv
            R = ball_encode(C, L)
            disp_max = {}
            for kind in KINDS:
                for eps in EPS:
                    Ro = offset_state(R, kind, eps)
                    ex_inf = np.all(ball_decode(Ro, L) == C, 1).mean()
                    ex_fin = np.nan
                    if a.shots:
                        rng = np.random.default_rng((L, seed, 9, KINDS.index(kind), int(round(eps * 1e7))))
                        ex_fin = np.all(ball_decode(tomography(Ro, a.shots, rng), L) == C, 1).mean()
                    rows.append(dict(L=L, seed=seed, kind=kind, eps=eps, exact_inf=ex_inf, exact=ex_fin,
                                     max_disp=float(np.linalg.norm(Ro - R, axis=1).max())))
            print(f"L={L} seed={seed} done", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(a.out, "offsets.csv"), index=False)
    t = (d.groupby(["L", "kind", "eps"]).exact_inf.mean() * 100).unstack("kind")[KINDS]
    print("\nexact recovery without sampling noise (%), mean over seeds")
    print(t.round(2).to_string())
    md = d.groupby(["kind", "eps"]).max_disp.max().unstack("kind")[KINDS]
    print("\nlargest displacement |r' - r_c| over all sampled colors, divided by eps")
    print((md.div(md.index.to_series().replace(0, np.nan), axis=0)).round(4).dropna().to_string())
    if a.shots:
        f = d.groupby(["L", "kind", "eps"]).exact.mean().unstack("kind")[KINDS] * 100
        base = f.xs(0.0, level="eps")
        print(f"\nloss at n={a.shots} relative to eps=0 (percentage points)")
        print((base.reindex(f.index, level="L").values - f).round(2).to_string())


if __name__ == "__main__":
    main()
