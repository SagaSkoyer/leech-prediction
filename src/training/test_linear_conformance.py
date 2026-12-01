"""Check the Leech_Regression serving path reproduces its training-time predictions.

The linear model is fitted in numpy over a standardised design matrix with an
exposure offset, then served by a pure-Python dot product in
:mod:`leechrwkv.linear`. Any mismatch in the standardisation or the offset
would show up as a plausible-looking but wrong column, so it is checked
directly against the numpy path.

    python -m training.test_linear_conformance --dataset training/dataset180.pkl
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from leechrwkv import linear  # noqa: E402
from leechrwkv.features import exposure_from_static  # noqa: E402
from leechrwkv.rwkv import FEAT_CLIP  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default="user_files/linear.json")
    ap.add_argument("--n", type=int, default=3000)
    args = ap.parse_args()

    with open(args.dataset, "rb") as fh:
        data = pickle.load(fh)
    lm = linear.load(args.model)
    print(f"model: {args.model}  ({len(lm.coef) + 1} params, "
          f"mode {lm.output_mode!r}, offset {lm.use_offset})")

    rng = np.random.default_rng(0)
    idx = rng.choice(len(data["examples"]), size=min(args.n,
                                                     len(data["examples"])),
                     replace=False)
    X = np.array([data["examples"][i][4] for i in idx], dtype=np.float64)

    # numpy reference, mirroring train_linear.py exactly. Deliberately an
    # independent implementation rather than a call to lm.score, so the two
    # can disagree -- which is the point of the test. It must therefore mirror
    # every step, FEAT_CLIP included.
    mean = np.asarray(lm.feat_mean)
    std = np.asarray(lm.feat_std)
    Xn = np.clip((X - mean) / np.where(std > 0, std, 1.0),
                 -FEAT_CLIP, FEAT_CLIP)
    z = Xn @ np.asarray(lm.coef) + lm.intercept
    if lm.use_offset:
        z = z + np.log([exposure_from_static(x) for x in X])
    if lm.output_mode == "rate":
        ref = np.exp(np.clip(lm.calib_a * z + lm.calib_b, -30, 8))
    else:
        ref = 1.0 / (1.0 + np.exp(-np.clip(lm.calib_a * z + lm.calib_b,
                                           -30, 30)))

    # pure-Python serving path
    got = np.array([
        lm.score(list(X[j]),
                 np.log(exposure_from_static(X[j])) if lm.use_offset else 0.0)
        for j in range(len(X))])

    rel = np.abs(got - ref) / np.maximum(1e-12, np.abs(got) + np.abs(ref))
    print(f"compared {len(X)} examples")
    print(f"  worst relative difference: {rel.max():.3e}")
    print(f"  prediction range: {got.min():.3f} .. {got.max():.3f}  "
          f"mean {got.mean():.3f}")

    ok = rel.max() < 1e-9
    print("LINEAR CONFORMANCE PASSED" if ok else "LINEAR CONFORMANCE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
