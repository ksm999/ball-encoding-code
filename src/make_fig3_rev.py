#!/usr/bin/env python3
"""make_fig3_rev.py -- Figure 3 of the revised manuscript (fig_recon_compare_rev.png).

  python make_fig3_rev.py <cifar-10-batches-py/test_batch> [selected_indices.csv] [out_dir]

Rows: reference; ball encoding at 64^3, 128^3 and 256^3; channel-wise angle baseline at 256^3.
First selected test image of each class, 2^20 shots per pixel, measurement seed 0.
Uses the encodings, readout and decoder of regen_results.py (same folder).
"""
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from regen_results import ball_encode, ball_decode, tomography, baseline, exact  # noqa: E402

NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
N_SHOTS = 2 ** 20

batch = sys.argv[1]
idx_csv = sys.argv[2] if len(sys.argv) > 2 else None
out_dir = sys.argv[3] if len(sys.argv) > 3 else "."

with open(batch, "rb") as f:
    dd = pickle.load(f, encoding="bytes")
X = np.asarray(dd[b"data"], np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
y = np.asarray(dd[b"labels"])

if idx_csv and os.path.exists(idx_csv):
    tab = np.loadtxt(idx_csv, dtype=np.int64, delimiter=",", skiprows=1, ndmin=2)   # columns: class, index
    ex = np.array([tab[tab[:, 0] == c, 1][0] for c in range(10)])
else:                                   # 100 per class from the official order, PCG64 seed 20260921
    r = np.random.default_rng(20260921)
    ex = np.array([r.choice(np.nonzero(y == c)[0], 100, replace=False)[0] for c in range(10)])
ref = X[ex]
print("official test indices used:", ex.tolist())

rng = np.random.default_rng(0)          # measurement seed 0
rows = [("reference", ref)]


def quant(L):
    return np.rint((L - 1) * ref.astype(float) / 255).astype(np.int64).reshape(-1, 3)


def disp(C, L):
    return np.rint(255 * C / (L - 1)).astype(np.uint8).reshape(ref.shape)


for L in (64, 128, 256):
    q = quant(L)
    got = ball_decode(tomography(ball_encode(q, L), N_SHOTS, rng), L)
    print(f"ball {L}^3: exact {100 * exact(got, q):.2f}% on these 10 images")
    rows.append((f"ball, ${L}^3$", disp(got, L)))

q = quant(256)
got = baseline(q, 256, N_SHOTS, rng)
print(f"channel-wise 256^3: exact {100 * exact(got, q):.2f}% on these 10 images")
rows.append(("channel-wise, $256^3$", disp(got, 256)))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.size": 9, "savefig.dpi": 300, "savefig.bbox": "tight"})
fig, ax = plt.subplots(len(rows), 10, figsize=(7.0, 0.73 * len(rows)))
for i, (name, arr) in enumerate(rows):
    for j in range(10):
        ax[i, j].imshow(arr[j], interpolation="nearest")
        ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        for sp in ax[i, j].spines.values():
            sp.set_visible(False)
    ax[i, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
for j, c in enumerate(NAMES):
    ax[0, j].set_title(c, fontsize=7)
plt.subplots_adjust(wspace=0.04, hspace=0.06)
out = os.path.join(out_dir, "fig_recon_compare_rev.png")
plt.savefig(out)
print("wrote", out)
