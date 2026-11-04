#!/usr/bin/env python3
"""make_table3.py -- main-text Table 3, the shot ratios quoted in the text, and the revised bounds.

  python make_table3.py --res results_q            # after: regen_results.py sweep --step 0.25 ... --out results_q

Prints (and writes <res>/table3_rows.tex, <res>/bounds.json):
  * Table 3 body rows (log2 n for 50% and 99% exact recovery) and the bound rows,
  * the seed spread of the thresholds (Table 3 caption),
  * the shot ratios against the ball encoding used in the text (baseline, centered cube, MSR-QCI, Fibonacci),
  * exact recovery at n = 2^20, L = 256 (text: centered cube vs ball encoding).
Bounds (delta = 0.01, 99% average exact recovery):
  pure      n >= (M/8 - 1) ln(1/(8 delta (1-2 delta)))                       Theorem 2, corrected (a)
  general   n >= (L^2/c_M - 1) ln(...), c_M = (1/4)(2(pi + 2 w1)/0.158)^(2/3),
            w1 = (2(pi+2)/(0.158 M))^(1/3)                                  Theorem 2, corrected (a)+(b)
  matching  smallest n with M^-1 sum_pairs [1 - sqrt(1 - F_p^n)] <= delta,
            adjacent hues on every ring (l, D), F_p = 1 - d_p^2/4           Proposition 2 (ball codebook)
  upper     n >= 72 N^2 ln(6/delta)                                          Theorem 3
"""
import argparse
import json
import math
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq

DELTA = 0.01
LN = math.log(1 / (8 * DELTA * (1 - 2 * DELTA)))
GRIDS = (64, 128, 256)
NAMES = [("base", "Channel-wise angles", "qubit + label"), ("II", "Ball encoding", "mixed"),
         ("cube", "Centered RGB cube", "mixed"), ("hu", "MSR-QCI cube", "mixed"), ("fib", "Fibonacci", "pure")]


def bounds(L):
    M, N = L ** 3, L - 1
    pure = (M / 8 - 1) * LN
    w1 = min(1.0, (2 * (math.pi + 2) / (0.158 * M)) ** (1 / 3))
    c = 0.25 * (2 * (math.pi + 2 * w1) / 0.158) ** (2 / 3)
    general = (L ** 2 / c - 1) * LN
    pairs, chords = [], []
    for ell in range(1, 2 * N):
        m = min(ell, 2 * N - ell)
        R = math.sqrt(1 - (1 - ell / N) ** 2)
        for D in range(max(ell % 2, 1) if ell % 2 else 2, m + 1, 2):
            pairs.append(3 * D)
            chords.append(2 * (D / m) * R * math.sin(math.pi / (6 * D)))
    P, F = np.array(pairs, float), 1 - np.array(chords) ** 2 / 4
    match = 2 ** brentq(lambda t: (P * (1 - np.sqrt(np.clip(1 - F ** (2.0 ** t), 0, 1)))).sum() / M - DELTA, 5, 40)
    upper = 72 * N ** 2 * math.log(6 / DELTA)
    return dict(pure=pure, general=general, c_M=c, matching=match, upper=upper)


def thr(x, y, t):
    if y.max() < t:
        return None
    i = int(np.argmax(y >= t))
    return float(x[0]) if i == 0 else float(x[i - 1] + (t - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results_q")
    a = ap.parse_args()
    T = json.load(open(os.path.join(a.res, "thresholds_all.json")))
    d = pd.read_csv(os.path.join(a.res, "sweep_shots.csv"))
    f = lambda v: r"$>2^{24}$" if v is None else f"$2^{{{v:.1f}}}$"
    rows = []
    for key, name, state in NAMES:
        vals = [T.get(f"{key}_{L}", [None, None]) for L in GRIDS]
        cells = [f(v[0]) for v in vals] + [f(v[1]) for v in vals]
        if key == "II":
            cells = [c.replace("$2^{", r"$\mathbf{2^{").replace("}$", "}}$") if c.startswith("$2^") else c for c in cells]
        rows.append(f"{name} & {state} & " + " & ".join(cells) + r" \\")
    B = {L: bounds(L) for L in GRIDS}
    lb = lambda k: " & ".join(f"$2^{{{math.log2(B[L][k]):.1f}}}$" for L in GRIDS)
    rows += [r"\midrule",
             r"Upper bound, ball encoding (worst case) & & & & & " + lb("upper") + r" \\",
             r"Lower bound, ball codebook (any measurement) & & & & & " + lb("matching") + r" \\",
             r"Lower bound, pure-state codes & & & & & " + lb("pure") + r" \\",
             r"Lower bound, any single-qubit code & & & & & " + lb("general") + r" \\"]
    tex = "\n".join(rows)
    open(os.path.join(a.res, "table3_rows.tex"), "w").write(tex + "\n")
    json.dump({str(L): {k: (math.log2(v) if k != "c_M" else v) for k, v in B[L].items()} for L in GRIDS},
              open(os.path.join(a.res, "bounds.json"), "w"), indent=1)
    print("== Table 3 rows (paste between \\midrule lines) ==\n" + tex)

    print("\n== seed spread of the thresholds (max - min over seeds, log2 n) ==")
    sp = {50: {}, 99: {}}
    for (s, L), sub in d.groupby(["scheme", "L"]):
        for t in (0.5, 0.99):
            vs = [thr(g.sort_values("log2S").log2S.values, g.sort_values("log2S").exact.values, t)
                  for _, g in sub.groupby("seed")]
            vs = [v for v in vs if v is not None]
            if len(vs) > 1:
                sp[int(t * 100)][(s, L)] = max(vs) - min(vs)
    for t in (50, 99):
        if not sp[t]:
            print(f"  {t}%: needs at least two seeds")
            continue
        ball = [v for (s, L), v in sp[t].items() if s == "II"]
        print(f"  {t}%: max over encodings and grids {max(sp[t].values()):.2f}; ball encoding "
              + (f"{max(ball):.2f}" if ball else "--"))

    print("\n== shot ratios relative to the ball encoding (2^(difference)) ==")
    for key, name, _ in NAMES:
        if key == "II":
            continue
        for j, t in ((0, 50), (1, 99)):
            r = []
            for L in GRIDS:
                v, b = T.get(f"{key}_{L}", [None, None])[j], T.get(f"II_{L}", [None, None])[j]
                r.append(None if v is None or b is None else 2 ** (v - b))
            print(f"  {name:20s} {t}%: " + ", ".join("--" if x is None else (f"1/{1 / x:.2f}" if x < 1 else f"{x:.2f}")
                                                     for x in r))
    at20 = d[np.isclose(d.log2S, 20)].groupby(["scheme", "L"]).exact.mean().unstack() * 100
    if not at20.empty:
        print("\n== exact recovery at n = 2^20 (%) ==\n" + at20.round(2).to_string())
    print("\n== bounds (log2 n, 99%) ==")
    for L in GRIDS:
        print(f"  L={L}: pure {math.log2(B[L]['pure']):.2f}  general {math.log2(B[L]['general']):.2f} "
              f"(c_M={B[L]['c_M']:.3f})  matching {math.log2(B[L]['matching']):.2f}  upper {math.log2(B[L]['upper']):.2f}")


if __name__ == "__main__":
    main()
