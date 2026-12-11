# Decisive check at L=64: does the ball encoding exceed 99% average exact recovery with fewer copies
# than any pure-state code can (Theorem 2, symmetric-subspace term: P_succ <= (n+1)/M)?
# Uses ALL M = 64^3 codewords (exact uniform average over the codebook), n/3 shots per Pauli setting.
import sys, os, time, numpy as np, importlib.util as u
here = os.path.dirname(os.path.abspath(__file__))
spec = u.spec_from_file_location("reg", os.path.join(here, "regen_results.py")); reg = u.module_from_spec(spec); spec.loader.exec_module(reg)
L = 64; M = L**3
nm = int(np.floor((0.99 * M - 1) / 3)) - 0          # shots per setting; total 3*nm < 0.99M - 1
n = 3 * nm
print(f"M={M}  copies n={n} (log2 {np.log2(n):.4f})  pure-state cap (n+1)/M = {(n+1)/M:.6f}")
C = np.indices((L, L, L)).reshape(3, -1).T.astype(np.int64)
R = reg.ball_encode(C, L)
seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
acc = []
for s in seeds:
    t = time.time(); rng = np.random.default_rng((L, s, 777))
    D = reg.ball_decode(reg.tomography(R, n, rng), L)
    acc.append(np.all(D == C, 1).mean())
    print(f"seed {s}: exact {100*acc[-1]:.4f}%  ({time.time()-t:.0f}s)", flush=True)
a = np.array(acc); se = a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else float("nan")
print(f"mean {100*a.mean():.4f}%  s.e. {100*se:.4f}  min {100*a.min():.4f}%  vs pure-state cap {100*(n+1)/M:.4f}%")
