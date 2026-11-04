#!/usr/bin/env python3
"""check_fig3_official.py -- is Figure 3 built from the official CIFAR-10 test batch and the round ball?

  python check_fig3_official.py --npz results_official/cifar_examples.npz \
        --pickle cifar_data/cifar-10-batches-py/test_batch --fig figures/fig_recon_compare.png

Checks
  1. every reference image in the npz equals an image of the official test batch pixel for pixel
     (images from a JPEG export differ by a few levels and do not match);
  2. per-row exact recovery of the reconstructions against the quantized reference: the ball encoding
     of the manuscript gives about 85% at 256^3 (CIFAR mean 84.6%), the older chroma (bicone)
     version about 66%, and the sphere encoding about 6%;
  3. the figure file is newer than the npz it should be drawn from.
"""
import argparse
import os
import pickle
import re
import time

import numpy as np

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def load_official(path):
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = np.asarray(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return x, np.asarray(d[b"labels"])


def quant(v, L):
    return np.rint((L - 1) * np.asarray(v, dtype=float) / 255.0).astype(np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--pickle", required=True, help="official cifar-10-batches-py/test_batch")
    ap.add_argument("--fig", default=None, help="Figure 3 image file, for the timestamp check")
    a = ap.parse_args()

    z = np.load(a.npz)
    print("npz keys:", {k: z[k].shape for k in z.files})
    ref_key = next(k for k in z.files if k.lower() in ("ref", "reference", "orig", "original"))
    ref = np.asarray(z[ref_key]).astype(np.uint8)
    off, lab = load_official(a.pickle)

    # 1. pixel-exact match against the official batch
    index = {img.tobytes(): i for i, img in enumerate(off)}
    hits = [index.get(img.tobytes()) for img in ref]
    print(f"\n[1] reference images found in the official test batch: {sum(h is not None for h in hits)} / {len(ref)}")
    for k, h in enumerate(hits):
        if h is None:
            mad = np.abs(off.astype(int) - ref[k].astype(int)).mean(axis=(1, 2, 3))
            j = int(mad.argmin())
            print(f"    row image {k}: NOT FOUND; nearest official #{j} ({CLASSES[lab[j]]}), mean |diff| {mad[j]:.2f} levels")
        else:
            print(f"    row image {k}: official index {h:5d}, class {CLASSES[lab[h]]}")

    # 2. exact recovery of each reconstruction row
    print("\n[2] exact recovery of each row against the quantized reference")
    verdict = {}
    for k in z.files:
        m = re.search(r"(\d+)$", k)
        if k == ref_key or not m:
            continue
        L = int(m.group(1))
        rec = np.asarray(z[k])
        ex = np.all(quant(rec, L) == quant(ref, L), axis=-1).mean()
        print(f"    {k:12s} L={L:3d}  exact {100 * ex:6.2f}%")
        verdict[k] = (L, ex)
    ball = [v for k, v in verdict.items() if v[0] == 256 and re.match(r"(II|ball|round)", k, re.I)]
    if ball:
        ex = ball[0][1]
        kind = ("round ball (manuscript)" if ex > 0.75 else
                "chroma radius (old bicone run)" if ex > 0.5 else "unexpected, inspect")
        print(f"    -> ball row at 256^3 looks like: {kind}")

    # 3. timestamps
    if a.fig and os.path.exists(a.fig):
        tf, tz = os.path.getmtime(a.fig), os.path.getmtime(a.npz)
        print(f"\n[3] figure {time.ctime(tf)} | npz {time.ctime(tz)} -> "
              + ("figure is newer, OK" if tf >= tz else "figure is OLDER than the npz: regenerate it"))


if __name__ == "__main__":
    main()
