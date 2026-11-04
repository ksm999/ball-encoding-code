#!/usr/bin/env python3
"""regen_results.py -- regenerate the result files behind Figs. 2-4 and Supplementary Fig. S2.

  python regen_results.py sweep    --out results     # sweep_shots.csv, thresholds_all.json  (six encodings)
  python regen_results.py sweep --step 0.25 --schemes base II cube hu fib --out results_q
                                                      # revision: sweep in steps of 2^(1/4), main-text encodings
  python regen_results.py coherent --out results     # coherent.csv  (Fig. 4, Supplementary Table S6)
  python regen_results.py fig3 --pickle cifar-10-batches-py/test_batch --out results
                                                      # cifar_examples.npz and fig_recon_compare.png (Fig. 3)
  python make_figs_n.py --results results --out figures_n

Quick test of every command: add --quick (L = 64 only, 1,000 colors, one seed).
Requires numpy, scipy, pandas, matplotlib. Memory: the Fibonacci code at L = 256 builds a k-d tree over
16.8 million points (about 2 GB).

Encodings (scheme keys used in the files):
  II    ball encoding, main-text Eq. (1); uniform Pauli tomography; nearest codeword
  cube  RGB cube centered in the ball, r = (2c/N - 1)/sqrt(3); componentwise rounding
  hu    MSR-QCI cube, r = c/(sqrt(3) N); componentwise rounding
  fib   Fibonacci arrangement of L^3 pure states; nearest point to the normalized estimate
  I     sphere encoding (Supplementary Section S1); Z-weighted tomography, pure-state maximum
        likelihood, interval (region-of-point) decoder
  base  channel-wise angles: each channel value v is the angle pi v/N on its own qubit, n/3 shots each
Colors are drawn uniformly per grid and seed, so every encoding sees the same colors in a study.
"""
import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd

LOG2N = list(range(10, 25, 2))                    # default sweep 2^10, 2^12, ..., 2^24 (first revision)
ALL_SCHEMES = ("base", "II", "cube", "hu", "fib", "I")
LAMBDA_Z = {64: 0.90, 128: 0.80, 256: 0.80}       # sphere encoding outside the shot sweep
LAMBDA_SWEEP = 0.95                               # sphere encoding in the shot sweep
EPS = [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]


# ============================================================ common color geometry
def hue_index(C):
    r, g, b = C[:, 0], C[:, 1], C[:, 2]
    mx, mn = C.max(1), C.min(1)
    D = mx - mn
    j = np.where(r == mx, np.mod(g - b, np.maximum(6 * D, 1)),
                 np.where(g == mx, (b - r) + 2 * D, (r - g) + 4 * D))
    return np.where(D > 0, j, 0), D


def color_from_index(ell, D, j):
    mx, mn = (ell + D) // 2, (ell - D) // 2
    Dp = np.maximum(D, 1)
    s, k = np.divmod(np.mod(j, 6 * Dp), Dp)
    cand = [np.stack(t, 1) for t in ((mx, mn + k, mn), (mx - k, mx, mn), (mn, mx, mn + k),
                                     (mn, mx - k, mx), (mn + k, mn, mx), (mx, mn, mx - k))]
    out = np.zeros((len(ell), 3), dtype=np.int64)
    for q in range(6):
        out = np.where((s == q)[:, None], cand[q], out)
    return np.where((D == 0)[:, None], np.stack([mx, mx, mx], 1), out)


# ============================================================ ball encoding
def ball_encode(C, L):
    N = L - 1
    mx, mn = C.max(1), C.min(1)
    ell, D = mx + mn, mx - mn
    m = np.minimum(ell, 2 * N - ell)
    S = np.where(m > 0, D / np.maximum(m, 1), 0.0)
    z = 1.0 - ell / N
    j, _ = hue_index(C)
    H = np.where(D > 0, j * np.pi / (3 * np.maximum(D, 1)), 0.0)
    rho = S * np.sqrt(np.clip(1 - z * z, 0, 1))
    return np.stack([rho * np.cos(H), rho * np.sin(H), z], 1)


def ball_decode(R, L):
    """Nearest codeword by the local search of the Methods."""
    N = L - 1
    x, y, z = R[:, 0], R[:, 1], R[:, 2]
    rho, phi = np.hypot(x, y), np.mod(np.arctan2(y, x), 2 * np.pi)
    l0 = np.rint(N * (1 - z)).astype(np.int64)
    best = np.full(len(R), np.inf)
    bl = np.zeros(len(R), np.int64); bD = np.zeros(len(R), np.int64); bj = np.zeros(len(R), np.int64)
    for dl in range(-3, 4):
        ell = np.clip(l0 + dl, 0, 2 * N)
        zc = 1.0 - ell / N
        m = np.minimum(ell, 2 * N - ell)
        rad = np.sqrt(np.clip(1 - zc * zc, 0, None))
        par = ell % 2
        D0 = np.where(rad > 0, m * rho / np.maximum(rad, 1e-300), 0.0)
        Dc = 2 * np.rint((D0 - par) / 2).astype(np.int64) + par
        for D in (Dc - 2, Dc, Dc + 2, par, m):
            ok = (D >= 0) & (D <= m) & ((D - par) % 2 == 0)
            Ds = np.where(ok, D, par)
            rr = np.where(m > 0, Ds / np.maximum(m, 1), 0.0) * rad
            j0 = np.where(Ds > 0, np.rint(3 * Ds * phi / np.pi).astype(np.int64), 0)
            for dj in (-1, 0, 1):
                j = np.where(Ds > 0, np.mod(j0 + dj, np.maximum(6 * Ds, 1)), 0)
                ang = np.where(Ds > 0, j * np.pi / (3 * np.maximum(Ds, 1)), 0.0)
                d2 = (x - rr * np.cos(ang)) ** 2 + (y - rr * np.sin(ang)) ** 2 + (z - zc) ** 2
                d2 = np.where(ok, d2, np.inf)
                bt = d2 < best
                best = np.where(bt, d2, best)
                bl = np.where(bt, ell, bl); bD = np.where(bt, Ds, bD); bj = np.where(bt, j, bj)
    return color_from_index(bl, bD, bj)


# ============================================================ sphere encoding (Supplementary Section S1)
def sphere_theta_table(N):
    """theta[Mx, Mn] from Supplementary Eqs. (S3)-(S5); black at the north pole."""
    T = np.full((N + 1, N + 1), np.nan)
    h = np.pi / (2 * N)
    for mx in range(N + 1):
        for mn in range(mx + 1):
            ell = mx + mn
            if ell == 0:
                t = 0.0
            elif ell == 2 * N:
                t = np.pi
            elif ell == N:
                i = mn
                if i == 0:
                    t = np.pi / 2
                elif i % 2 == 0:
                    t = np.pi / 2 + (h / 2) * (i // 2) / ((N + 1) // 2 - 1)
                else:
                    t = np.pi / 2 - (h / 2) * ((i + 1) // 2) / ((N + 1) // 2)
            elif ell < N:
                a, i = N - ell, mn
                f = (N - a) // 2
                t = (N - a) * h - h / 2 + h * i / (f + 1) if a % 2 else (N - a) * h + h / 2 - h * (i + 1) / (f + 1)
            else:
                a, i = ell - N, N - mx
                f = (N - a) // 2
                t = (N + a) * h + h / 2 - h * i / (f + 1) if a % 2 else (N + a) * h - h / 2 + h * (i + 1) / (f + 1)
            T[mx, mn] = t
    return T


class Sphere:
    def __init__(self, L):
        self.L, self.N = L, L - 1
        self.T = sphere_theta_table(self.N)
        mx, mn = np.nonzero(~np.isnan(self.T))
        th = self.T[mx, mn]
        o = np.argsort(th)
        self.th, self.mx, self.mn = th[o], mx[o], mn[o]
        self.mid = (self.th[:-1] + self.th[1:]) / 2              # polar interval boundaries

    def angles(self, C):
        mx, mn = C.max(1), C.min(1)
        j, D = hue_index(C)
        phi = np.where(D > 0, j * np.pi / (3 * np.maximum(D, 1)), 0.0)
        return self.T[mx, mn], phi

    def decode(self, th, phi):
        """Interval decoder: polar band by midpoints, then the hue arc of half-width pi/(6D)."""
        k = np.searchsorted(self.mid, th, side="right")
        mx, mn = self.mx[k], self.mn[k]
        D, ell = mx - mn, mx + mn
        j = np.where(D > 0, np.floor(np.mod(phi, 2 * np.pi) * 3 * np.maximum(D, 1) / np.pi + 0.5), 0)
        return color_from_index(ell, D, j.astype(np.int64))


def mle_angles(k, nm, iters=12):
    """Pure-state maximum likelihood (Supplementary Eq. (S13)) by Gauss-Newton with the exact Fisher
    information. k, nm: arrays (n, 3) of +1 counts and shots in the settings X, Y, Z."""
    c = 2 * k / nm - 1
    th = np.arccos(np.clip(c[:, 2], -1, 1))
    ph = np.arctan2(c[:, 1], c[:, 0])
    for _ in range(iters):
        st, ct, sp, cp = np.sin(th), np.cos(th), np.sin(ph), np.cos(ph)
        cm = np.stack([st * cp, st * sp, ct], 1)
        dth = np.stack([ct * cp, ct * sp, -st], 1)
        dph = np.stack([-st * sp, st * cp, np.zeros_like(st)], 1)
        cm = np.clip(cm, -1 + 1e-9, 1 - 1e-9)
        w = 1 / (1 - cm ** 2)
        resid = (2 * k - nm * (1 + cm)) * w                    # d logL / d c_m
        g = np.stack([(resid * dth).sum(1), (resid * dph).sum(1)], 1)
        a = (nm * w * dth * dth).sum(1) + 1e-12
        b = (nm * w * dth * dph).sum(1)
        d = (nm * w * dph * dph).sum(1) + 1e-12
        det = a * d - b * b
        th = np.clip(th + (d * g[:, 0] - b * g[:, 1]) / det, 0, np.pi)
        ph = ph + (a * g[:, 1] - b * g[:, 0]) / det
    return th, ph


def sphere_readout(sph, th, phi, n, lam, rng):
    nz = int(round(lam * n)); nx = (n - nz) // 2
    nm = np.array([nx, nx, nz], dtype=float)
    cvec = np.stack([np.sin(th) * np.cos(phi), np.sin(th) * np.sin(phi), np.cos(th)], 1)
    k = rng.binomial(nm.astype(np.int64), np.clip((1 + cvec) / 2, 0, 1))
    return sph.decode(*mle_angles(k, np.broadcast_to(nm, k.shape)))


# ============================================================ other encodings
def tomography(R, n, rng):
    nm = n // 3
    return 2.0 * rng.binomial(nm, np.clip((1 + R) / 2, 0, 1)) / nm - 1


def cube_encode(C, L):
    return (2 * C / (L - 1) - 1) / np.sqrt(3)


def cube_decode(R, L):
    return np.clip(np.rint((np.sqrt(3) * R + 1) * (L - 1) / 2), 0, L - 1).astype(np.int64)


def hu_encode(C, L):
    return C / (np.sqrt(3) * (L - 1))


def hu_decode(R, L):
    return np.clip(np.rint(np.sqrt(3) * (L - 1) * R), 0, L - 1).astype(np.int64)


class Fibonacci:
    def __init__(self, L):
        from scipy.spatial import cKDTree
        self.L = L
        i = np.arange(L ** 3, dtype=np.float64)
        z = 1 - (2 * i + 1) / L ** 3
        ph = i * np.pi * (3 - np.sqrt(5))
        r = np.sqrt(np.clip(1 - z * z, 0, 1))
        self.P = np.stack([r * np.cos(ph), r * np.sin(ph), z], 1)
        self.tree = cKDTree(self.P)

    def encode(self, C):
        L = self.L
        return self.P[(C[:, 0] * L + C[:, 1]) * L + C[:, 2]]

    def decode(self, R):
        nrm = np.linalg.norm(R, axis=1, keepdims=True)
        _, i = self.tree.query(R / np.maximum(nrm, 1e-12))
        L = self.L
        return np.stack([i // (L * L), (i // L) % L, i % L], 1)


def baseline(C, L, n, rng):
    N, nm = L - 1, n // 3
    p0 = np.cos(np.pi * C / (2 * N)) ** 2
    ph = rng.binomial(nm, p0) / nm
    th = 2 * np.arccos(np.sqrt(np.clip(ph, 0, 1)))
    return np.clip(np.rint(th * N / np.pi), 0, N).astype(np.int64)


def exact(dec, C):
    return float(np.all(dec == C, 1).mean())


# ============================================================ studies
def colors(L, seed, study, n):
    return np.random.default_rng((L, seed, study)).integers(0, L, (n, 3))


def run_sweep(a):
    rows = []
    for L in a.grids:
        grid = [round(10 + k * a.step, 6) for k in range(int(round(14 / a.step)) + 1)] if a.step else LOG2N
        fib = Fibonacci(L) if "fib" in a.schemes else None
        sph = Sphere(L) if "I" in a.schemes else None
        for seed in a.seeds:
            C = colors(L, seed, 101, a.n_colors)
            enc = {"II": ball_encode(C, L), "cube": cube_encode(C, L), "hu": hu_encode(C, L),
                   "fib": fib.encode(C) if fib else None}
            dec = {"II": lambda R: ball_decode(R, L), "cube": lambda R: cube_decode(R, L),
                   "hu": lambda R: hu_decode(R, L), "fib": fib.decode if fib else None}
            th, ph = sph.angles(C) if sph else (None, None)
            for e in grid:
                n = int(round(2 ** e))
                ek = int(round(e * 100)) if a.step else e        # integer RNG key (integer grid keeps the old keys)
                for s in ("II", "cube", "hu", "fib"):
                    if s not in a.schemes:
                        continue
                    rng = np.random.default_rng((L, seed, ek, {"II": 11, "cube": 12, "hu": 13, "fib": 14}[s]))
                    rows.append((s, L, e, seed, exact(dec[s](tomography(enc[s], n, rng)), C)))
                if "I" in a.schemes:
                    rng = np.random.default_rng((L, seed, ek, 1))
                    rows.append(("I", L, e, seed, exact(sphere_readout(sph, th, ph, n, LAMBDA_SWEEP, rng), C)))
                if "base" in a.schemes:
                    rng = np.random.default_rng((L, seed, ek, 2))
                    rows.append(("base", L, e, seed, exact(baseline(C, L, n, rng), C)))
            print(f"sweep L={L} seed={seed} done", flush=True)
    d = pd.DataFrame(rows, columns=["scheme", "L", "log2S", "seed", "exact"])
    d.to_csv(os.path.join(a.out, "sweep_shots.csv"), index=False)
    g = d.groupby(["scheme", "L", "log2S"]).exact.mean().reset_index()

    def thr(sub, t):
        x, y = sub.log2S.to_numpy(float), sub.exact.to_numpy()
        if y.max() < t:
            return None
        i = int(np.argmax(y >= t))
        return float(x[0]) if i == 0 else float(x[i - 1] + (t - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1]))

    T = {f"{s}_{L}": [thr(sub.sort_values("log2S"), .5), thr(sub.sort_values("log2S"), .99)]
         for (s, L), sub in g.groupby(["scheme", "L"])}
    json.dump(T, open(os.path.join(a.out, "thresholds_all.json"), "w"), indent=1)
    print("\nlog2 n for 50% / 99% exact recovery (main-text Table 3):")
    for s in [x for x in ALL_SCHEMES if x in a.schemes]:
        print(f"  {s:5s}" + "".join(
            f"   L={L}: " + " / ".join("--" if v is None else f"{v:.1f}" for v in T.get(f"{s}_{L}", [None, None]))
            for L in a.grids))
    at20 = g[g.log2S == 20].pivot(index="scheme", columns="L", values="exact") * 100
    print("\nexact recovery at n = 2^20 (%):\n", at20.round(2).to_string())


def run_coherent(a):
    rows = []
    for L in a.grids:
        sph = Sphere(L)
        for seed in a.seeds:
            C = colors(L, seed, 555, a.n_colors)
            R = ball_encode(C, L)
            nr = np.linalg.norm(R, axis=1)
            thb = np.where(nr > 0, np.arccos(np.clip(R[:, 2] / np.maximum(nr, 1e-300), -1, 1)), 0.0)
            phb = np.arctan2(R[:, 1], R[:, 0])
            ths, phs = sph.angles(C)
            for eps in EPS:
                # ball: rotation of r_c by eps within its meridian plane
                t = thb + eps
                Rb = np.stack([nr * np.sin(t) * np.cos(phb), nr * np.sin(t) * np.sin(phb), nr * np.cos(t)], 1)
                rng = np.random.default_rng((L, seed, 7, int(eps * 1e7)))
                rows.append(("II", "theta", L, seed, eps, exact(ball_decode(tomography(Rb, 2 ** 20, rng), L), C),
                             exact(ball_decode(Rb, L), C)))
                # sphere: offset of the polar angle
                rng = np.random.default_rng((L, seed, 8, int(eps * 1e7)))
                fin = exact(sphere_readout(sph, ths + eps, phs, 2 ** 20, LAMBDA_Z[L], rng), C)
                rows.append(("I", "theta", L, seed, eps, fin, exact(sph.decode(ths + eps, phs), C)))
            print(f"coherent L={L} seed={seed} done", flush=True)
    d = pd.DataFrame(rows, columns=["scheme", "kind", "L", "seed", "eps", "exact", "exact_inf"])
    d.to_csv(os.path.join(a.out, "coherent.csv"), index=False)
    m = (d.groupby(["scheme", "L", "eps"])[["exact", "exact_inf"]].mean() * 100).reset_index()
    z = m[m.eps == 0][["scheme", "L", "exact"]].rename(columns={"exact": "exact0"})
    m = m.merge(z, on=["scheme", "L"])
    m["loss"] = m["exact0"] - m["exact"]
    print("\nSupplementary Table S6 (loss at 2^20 in points; exact recovery at n -> inf in %):")
    print(m.pivot_table(index="eps", columns=["scheme", "L"], values=["loss", "exact_inf"]).round(2).to_string())


def run_fig3(a):
    with open(a.pickle, "rb") as f:
        dd = pickle.load(f, encoding="bytes")
    X = np.asarray(dd[b"data"], np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    y = np.asarray(dd[b"labels"])
    if a.indices:
        sel = np.loadtxt(a.indices, dtype=np.int64, delimiter=",").ravel()
        ex = np.array([sel[y[sel] == c][0] for c in range(10)])
    else:                                  # 100 per class from the official order, PCG64 seed 20260921
        rng = np.random.default_rng(20260921)
        ex = np.array([rng.choice(np.nonzero(y == c)[0], 100, replace=False)[0] for c in range(10)])
    ref = X[ex]
    out = {"ref": ref, "indices": ex}
    rng = np.random.default_rng(0)                                       # measurement seed 0
    for L in a.grids:
        q = np.rint((L - 1) * ref.astype(float) / 255).astype(np.int64).reshape(-1, 3)
        dq = lambda c: np.rint(255 * c / (L - 1)).astype(np.uint8).reshape(ref.shape)
        out[f"II_{L}"] = dq(ball_decode(tomography(ball_encode(q, L), 2 ** 20, rng), L))
        sph = Sphere(L)
        out[f"I_{L}"] = dq(sphere_readout(sph, *sph.angles(q), 2 ** 20, LAMBDA_Z[L], rng))
        for k in ("II", "I"):
            got = np.rint((L - 1) * out[f"{k}_{L}"].astype(float) / 255).astype(np.int64).reshape(-1, 3)
            print(f"fig3 {'ball' if k == 'II' else 'sphere'} {L}^3: exact {100 * exact(got, q):.2f}% on these 10 images")
    np.savez(os.path.join(a.out, "cifar_examples.npz"), **out)
    print("official test indices used:", ex.tolist())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "savefig.dpi": 300, "savefig.bbox": "tight"})
    rows = [("reference", out["ref"])] + [(f"sphere, ${L}^3$", out[f"I_{L}"]) for L in a.grids] + \
           [(f"ball, ${L}^3$", out[f"II_{L}"]) for L in a.grids]
    names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    fig, ax = plt.subplots(len(rows), 10, figsize=(7.0, 0.73 * len(rows)))
    for i, (name, arr) in enumerate(rows):
        for j in range(10):
            ax[i, j].imshow(arr[j], interpolation="nearest")
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            for sp in ax[i, j].spines.values():
                sp.set_visible(False)
        ax[i, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
    for j, c in enumerate(names):
        ax[0, j].set_title(c, fontsize=7)
    plt.subplots_adjust(wspace=0.04, hspace=0.06)
    plt.savefig(os.path.join(a.out, "fig_recon_compare.png"))
    print("wrote", os.path.join(a.out, "fig_recon_compare.png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study", choices=["sweep", "coherent", "fig3"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--grids", type=int, nargs="+", default=[64, 128, 256])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-colors", type=int, default=20000)
    ap.add_argument("--pickle", help="official cifar-10-batches-py/test_batch (fig3)")
    ap.add_argument("--indices", help="optional CSV of the selected official test indices (fig3)")
    ap.add_argument("--step", type=float, default=0.0,
                    help="sweep step in log2 n from 2^10 to 2^24 (0 = the default grid 2^10, 2^12, ..., 2^24)")
    ap.add_argument("--schemes", nargs="+", default=list(ALL_SCHEMES), choices=list(ALL_SCHEMES))
    ap.add_argument("--quick", action="store_true", help="test: L=64, 1,000 colors, one seed")
    a = ap.parse_args()
    if a.quick:
        a.grids, a.seeds, a.n_colors = [64], [0], 1000
    os.makedirs(a.out, exist_ok=True)
    {"sweep": run_sweep, "coherent": run_coherent, "fig3": run_fig3}[a.study](a)


if __name__ == "__main__":
    main()
