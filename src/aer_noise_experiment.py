#!/usr/bin/env python3
"""aer_noise_experiment.py -- the ball encoding under Qiskit Aer noise models.

For every sampled color the preparation circuit of main-text Eq. (6) is simulated with
AerSimulator(method="density_matrix") and a NoiseModel, which gives the noisy reduced state of the
data qubit. Readout follows the paper: n/3 shots per Pauli setting drawn from the exact outcome
probabilities, with a readout assignment error applied to each setting. Three decoders are compared:

  none     nearest ideal codeword, no correction
  readout  readout-error inversion, then nearest ideal codeword
  full     readout-error inversion and inversion of the affine map r -> A r + b of the
           characterized channel (fitted on separate calibration colors), then nearest codeword
  radial   readout-error inversion and inversion of r -> A r + kappa A u + b, u = r/|r|: the drift that
           thermal relaxation adds before U_c is rotated by U_c into the codeword direction, so it
           enters as a radial term kappa*A*u (reviewer model r = lam M r_c + t_z M u_c + t, kappa = t_z/lam);
           inverse: r~ = A^-1 (r^ - b), |r| = max(0, |r~| - kappa), direction of r~

The "_inf" rows decode the noisy state without sampling noise (n -> infinity).
RZ is treated as a virtual, error-free gate; RY and CX carry depolarizing and thermal-relaxation errors.

  python aer_noise_experiment.py --quick                    # test: L=64, 2,000 colors, one seed
  python aer_noise_experiment.py --out aer_noise            # full: L=64,128,256, 20,000 colors, 3 seeds
  python aer_noise_experiment.py --scenarios ideal device   # a subset of scenarios

Outputs: <out>/aer_noise_rows.csv, <out>/aer_noise_summary.csv, <out>/aer_noise_channels.csv
Requires numpy, pandas, qiskit >= 1.0 and qiskit-aer >= 0.14.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, thermal_relaxation_error

# p1, p2: depolarizing parameter of RY and CX; T1, T2 and gate times in seconds; ro: P(1|0),
# with P(0|1) = 1.5 ro (decay during readout makes 1 -> 0 the more likely flip).
SCENARIOS = {
    "ideal":      dict(p1=0.0,  p2=0.0,  T1=0.0,    T2=0.0,   t1=0.0,   t2=0.0,    ro=0.0),
    "depol_low":  dict(p1=1e-4, p2=1e-3, T1=0.0,    T2=0.0,   t1=0.0,   t2=0.0,    ro=0.0),
    "depol_high": dict(p1=1e-3, p2=1e-2, T1=0.0,    T2=0.0,   t1=0.0,   t2=0.0,    ro=0.0),
    "thermal":    dict(p1=0.0,  p2=0.0,  T1=100e-6, T2=80e-6, t1=50e-9, t2=400e-9, ro=0.0),
    "readout_1":  dict(p1=0.0,  p2=0.0,  T1=0.0,    T2=0.0,   t1=0.0,   t2=0.0,    ro=0.01),
    "readout_3":  dict(p1=0.0,  p2=0.0,  T1=0.0,    T2=0.0,   t1=0.0,   t2=0.0,    ro=0.03),
    "device":     dict(p1=2e-4, p2=5e-3, T1=150e-6, T2=100e-6, t1=50e-9, t2=400e-9, ro=0.015),
}


# ---------------------------------------------------------------- ball encoding (main-text Eqs. (1), (5))
def hue_index(C):
    r, g, b = C[:, 0], C[:, 1], C[:, 2]
    mx, mn = C.max(1), C.min(1)
    D = mx - mn
    j = np.where(r == mx, np.mod(g - b, np.maximum(6 * D, 1)),
                 np.where(g == mx, (b - r) + 2 * D, (r - g) + 4 * D))
    return np.where(D > 0, j, 0), D


def encode(C, L):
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


def decode(R, L):
    """Nearest codeword by the local search of the Methods (lightness +-3, chroma of the right
    parity +-2 steps plus the two ends of the ring range, nearest hue and its two neighbours)."""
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
                better = d2 < best
                best = np.where(better, d2, best)
                bl = np.where(better, ell, bl); bD = np.where(better, Ds, bD); bj = np.where(better, j, bj)
    return color_from_index(bl, bD, bj)


# ---------------------------------------------------------------- Aer simulation of Eq. (6)
P2A, PTH, PPH = Parameter("two_alpha"), Parameter("theta"), Parameter("phi")


def prep_circuit():
    d, a = QuantumRegister(1, "d"), QuantumRegister(1, "a")
    qc = QuantumCircuit(d, a)
    qc.ry(P2A, a[0])
    qc.cx(a[0], d[0])
    qc.ry(PTH, d[0])
    qc.rz(PPH, d[0])
    qc.save_density_matrix(qubits=[0], label="rho")          # reduced state of d (ancilla traced out)
    return qc


def noise_model(p):
    nm = NoiseModel()
    e1 = depolarizing_error(p["p1"], 1) if p["p1"] > 0 else None
    if p["T1"] > 0:
        tr = thermal_relaxation_error(p["T1"], p["T2"], p["t1"])
        e1 = tr if e1 is None else e1.compose(tr)
    if e1 is not None:
        nm.add_all_qubit_quantum_error(e1, ["ry"])
    e2 = depolarizing_error(p["p2"], 2) if p["p2"] > 0 else None
    if p["T1"] > 0:
        tr = thermal_relaxation_error(p["T1"], p["T2"], p["t2"])
        tr2 = tr.tensor(tr)
        e2 = tr2 if e2 is None else e2.compose(tr2)
    if e2 is not None:
        nm.add_all_qubit_quantum_error(e2, ["cx"])
    return nm


def angles(R):
    n = np.linalg.norm(R, axis=1)
    two_alpha = np.arccos(np.clip(n, 0, 1))
    theta = np.where(n > 1e-15, np.arccos(np.clip(R[:, 2] / np.maximum(n, 1e-300), -1, 1)), 0.0)
    phi = np.where(n > 1e-15, np.arctan2(R[:, 1], R[:, 0]), 0.0)
    return two_alpha, theta, phi


def noisy_bloch(R, sim, tqc, chunk=4000):
    """Bloch vectors of the data qubit after the noisy preparation, one Aer run per chunk."""
    ta, th, ph = angles(R)
    out = []
    for i in range(0, len(R), chunk):
        sl = slice(i, i + chunk)
        binds = [{P2A: ta[sl].tolist(), PTH: th[sl].tolist(), PPH: ph[sl].tolist()}]
        res = sim.run(tqc, parameter_binds=binds).result()
        for k in range(len(ta[sl])):
            rho = np.asarray(res.data(k)["rho"])
            out.append((2 * rho[0, 1].real, -2 * rho[0, 1].imag, (rho[0, 0] - rho[1, 1]).real))
    return np.array(out)


# ---------------------------------------------------------------- readout and correction
def sample(Rn, n, ro, rng):
    """n/3 shots per setting; P(+1) = (1 + r_m)/2, then assignment error P(1|0) = ro, P(0|1) = 1.5 ro."""
    e01, e10 = ro, 1.5 * ro
    nm = n // 3
    p0 = (1 + Rn) / 2
    p_obs = (1 - e01) * p0 + e10 * (1 - p0)
    return 2.0 * rng.binomial(nm, np.clip(p_obs, 0, 1)) / nm - 1


def readout_inverse(Rhat, ro):
    e01, e10 = ro, 1.5 * ro
    return (Rhat - (e10 - e01)) / (1 - e01 - e10)


def unit(R):
    """Direction u_c of each codeword as prepared by Eq. (6): r/|r|, and +z for r = 0 (theta = phi = 0)."""
    n = np.linalg.norm(R, axis=1, keepdims=True)
    return np.where(n > 1e-15, R / np.maximum(n, 1e-300), np.array([0.0, 0.0, 1.0]))


def fit_radial(Rideal, Rnoisy):
    """Least-squares fit of r_noisy = A r + B u + b, then B = kappa A (kappa = <A,B>/<A,A>)."""
    X = np.c_[Rideal, unit(Rideal), np.ones(len(Rideal))]
    W, *_ = np.linalg.lstsq(X, Rnoisy, rcond=None)
    A, B, b = W[:3].T, W[3:6].T, W[6]
    kappa = float(np.sum(A * B) / np.sum(A * A))
    pred = Rideal @ A.T + kappa * unit(Rideal) @ A.T + b
    return A, kappa, b, float(np.abs(Rnoisy - pred).max())


def radial_inverse(Rhat, A, kappa, b):
    Rt = np.linalg.solve(A, (Rhat - b).T).T
    n = np.linalg.norm(Rt, axis=1, keepdims=True)
    return Rt / np.maximum(n, 1e-300) * np.maximum(n - kappa, 0.0)


def fit_affine(Rideal, Rnoisy):
    X = np.c_[Rideal, np.ones(len(Rideal))]
    W, *_ = np.linalg.lstsq(X, Rnoisy, rcond=None)
    A, b = W[:3].T, W[3]
    resid = np.abs(Rnoisy - (Rideal @ A.T + b)).max()
    return A, b, resid


# ---------------------------------------------------------------- experiment
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grids", type=int, nargs="+", default=[64, 128, 256])
    ap.add_argument("--n-colors", type=int, default=20000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--shots", type=int, default=2 ** 20)
    ap.add_argument("--n-cal", type=int, default=2000, help="calibration colors per grid for the affine fit")
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    ap.add_argument("--out", default="aer_noise")
    ap.add_argument("--quick", action="store_true", help="L=64, 2,000 colors, one seed")
    args = ap.parse_args()
    if args.quick:
        args.grids, args.n_colors, args.seeds, args.n_cal = [64], 2000, [0], 500
    os.makedirs(args.out, exist_ok=True)

    qc = prep_circuit()
    rows, chans = [], []
    t0 = time.time()
    for name in args.scenarios:
        p = SCENARIOS[name]
        sim = AerSimulator(method="density_matrix", noise_model=noise_model(p))
        tqc = transpile(qc, sim, optimization_level=0)
        for L in args.grids:
            cal = np.random.default_rng((L, 9091)).integers(0, L, (args.n_cal, 3))
            Rc = encode(cal, L)
            Rcn = noisy_bloch(Rc, sim, tqc)
            A, b, resid = fit_affine(Rc, Rcn)
            Ar, kap, br, rresid = fit_radial(Rc, Rcn)
            lam = float(np.cbrt(abs(np.linalg.det(A))))
            chans.append(dict(scenario=name, L=L, contraction=lam, shift_z=float(b[2]),
                              nonaffine_residual=float(resid), shot_factor=1 / lam ** 2,
                              radial_kappa=kap, radial_residual=rresid))
            for seed in args.seeds:
                C = np.random.default_rng((L, seed, 555)).integers(0, L, (args.n_colors, 3))
                Rn = noisy_bloch(encode(C, L), sim, tqc)
                rng = np.random.default_rng((L, seed, 7171, args.scenarios.index(name)))
                Rhat = sample(Rn, args.shots, p["ro"], rng)
                Rro = readout_inverse(Rhat, p["ro"])
                Rfull = np.linalg.solve(A, (Rro - b).T).T
                Rinf = np.linalg.solve(A, (Rn - b).T).T
                Rrad = radial_inverse(Rro, Ar, kap, br)
                Rrad_inf = radial_inverse(Rn, Ar, kap, br)
                for dec, R in (("none", Rhat), ("readout", Rro), ("full", Rfull), ("radial", Rrad),
                               ("none_inf", Rn), ("full_inf", Rinf), ("radial_inf", Rrad_inf)):
                    ex = np.all(decode(R, L) == C, 1).mean()
                    rows.append(dict(scenario=name, L=L, seed=seed, decoder=dec, exact=ex))
                print(f"{name:10s} L={L:3d} seed={seed}  "
                      + "  ".join(f"{r['decoder']}={100 * r['exact']:.2f}" for r in rows[-7:])
                      + f"  ({time.time() - t0:.0f}s)", flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(args.out, "aer_noise_rows.csv"), index=False)
    pd.DataFrame(chans).to_csv(os.path.join(args.out, "aer_noise_channels.csv"), index=False)
    s = (d.groupby(["scenario", "L", "decoder"]).exact.mean() * 100).unstack("decoder")
    s = s[[c for c in ("none", "readout", "full", "radial", "none_inf", "full_inf", "radial_inf") if c in s]]
    s = s.reindex([k for k in args.scenarios], level=0).round(2)
    s.to_csv(os.path.join(args.out, "aer_noise_summary.csv"))
    print("\nexact recovery (%), mean over seeds\n", s.to_string())
    print("\ncharacterized channel per grid\n", pd.DataFrame(chans).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
