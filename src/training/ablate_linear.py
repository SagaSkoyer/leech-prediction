"""How much does each feature actually contribute to Leech_Regression?

A standardised coefficient is not impact. Correlated features split credit
between them more or less arbitrarily -- `log_interval` and
`expected_reviews` are the same underlying quantity and come out with opposite
signs -- so a large coefficient can be mostly cancelled by its neighbour, and a
small one can still be load-bearing.

This measures impact three ways, on held-out data:

contribution SD
    the spread of ``coef * z`` across the validation set. Answers "how much
    does this feature move the prediction in practice". Features standardised
    on the training split do not have unit variance on the validation split,
    so this is not just |coef|.
drop-one
    set the feature to its training mean (z = 0) and re-score. The damage is
    the feature's *unique* contribution -- what no other feature can replace.
    Correlated features both look unimportant here, which is informative.
group-drop
    the same for a whole correlated cluster, which is what recovers the credit
    a drop-one test hides.

    python -m training.ablate_linear --dataset training/ds10k.pkl \
        --model user_files/linear_10k_reviews365.json --split user
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from leechrwkv import linear as linear_mod  # noqa: E402
from leechrwkv.features import STATIC_FEATURES, exposure_from_static  # noqa: E402
from leechrwkv.rwkv import FEAT_CLIP  # noqa: E402
from training.train import (Dataset, poisson_deviance, spearman)  # noqa: E402

# Features that measure the same underlying thing. Scheduling interval is the
# clearest case: expected_reviews is 365/interval, so it and log_interval are
# one variable under a monotone transform, and the offset is built from it too.
GROUPS = {
    "interval / exposure": ["log_interval", "expected_reviews",
                            "days_to_due_scaled", "is_due_in_window",
                            "log_days_since_last"],
    "failure history": ["lifetime_fail_rate", "log_total_fails",
                        "recent30_fail_rate", "recent7_fail_rate",
                        "log_recent30_fails", "fail_streak"],
    "improvement trend": ["trend_fail_rate", "trend_rating"],
    "last rating": ["last_rating_1", "last_rating_2", "last_rating_3",
                    "last_rating_4"],
    "volume / maturity": ["log_n_reviews", "log_recent30_reviews",
                          "correct_streak", "log_shrink_count"],
    "deck / context": ["log_deck_size", "desired_retention",
                       "sibling_fail_rate"],
    "timing": ["log_mean_taken", "is_relearning"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", choices=("card", "user"), default="card")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    with open(args.dataset, "rb") as fh:
        data = pickle.load(fh)
    ds = Dataset(data)
    lm = linear_mod.load(args.model)

    # Same validation split the model was fitted against.
    if args.split == "user":
        ids = data["users"]
        uniq = sorted(set(ids))
        sh = np.array(uniq)
        np.random.default_rng(args.seed).shuffle(sh)
        hold = set(sh[:max(1, int(0.25 * len(sh)))].tolist())
        va = [i for i, u in enumerate(ids) if u in hold]
    else:
        cids = sorted({e[0] for e in ds.examples})
        sh = np.array(cids)
        np.random.default_rng(args.seed).shuffle(sh)
        hold = set(sh[:max(1, int(0.25 * len(sh)))].tolist())
        va = [i for i, e in enumerate(ds.examples) if e[0] in hold]

    X = np.array([ds.examples[i][4] for i in va], dtype=np.float64)
    y = np.array([ds.examples[i][7] for i in va], dtype=float)
    off = np.log([exposure_from_static(x) for x in X])

    mean = np.asarray(lm.feat_mean)
    std = np.asarray(lm.feat_std)
    coef = np.asarray(lm.coef)
    Z = np.clip((X - mean) / np.where(std > 0, std, 1.0), -FEAT_CLIP, FEAT_CLIP)

    def score(Zm):
        z = Zm @ coef + lm.intercept
        if lm.use_offset:
            z = z + off
        return np.exp(np.clip(lm.calib_a * z + lm.calib_b, -30, 8))

    base = score(Z)
    base_dev = poisson_deviance(base, y)
    base_sp = spearman(base, y)
    print(f"{args.label or args.dataset}")
    print(f"  {len(va)} held-out examples, observed mean {y.mean():.3f}")
    print(f"  full model: deviance {base_dev:.4f}  Spearman {base_sp:.4f}\n")

    contrib = Z * coef                      # (n, d)
    rows = []
    for j, name in enumerate(STATIC_FEATURES):
        Zm = Z.copy()
        Zm[:, j] = 0.0                      # feature held at its training mean
        p = score(Zm)
        rows.append((name, coef[j], contrib[:, j].std(),
                     poisson_deviance(p, y) - base_dev,
                     base_sp - spearman(p, y)))

    rows.sort(key=lambda r: -abs(r[2]))
    print("  ranked by how much the feature moves the prediction "
          "(contribution SD)")
    print(f"  {'feature':<22}{'coef':>9}{'contrib SD':>12}"
          f"{'drop: dev':>11}{'drop: Sp':>10}")
    for name, c, sd, ddev, dsp in rows:
        print(f"  {name:<22}{c:>+9.4f}{sd:>12.4f}{ddev:>+11.4f}{dsp:>+10.4f}")

    print("\n  grouped drop (correlated features removed together)")
    print(f"  {'group':<22}{'n':>4}{'drop: dev':>12}{'drop: Sp':>11}")
    gres = []
    for gname, feats in GROUPS.items():
        idx = [STATIC_FEATURES.index(f) for f in feats
               if f in STATIC_FEATURES]
        Zm = Z.copy()
        Zm[:, idx] = 0.0
        p = score(Zm)
        gres.append((gname, len(idx), poisson_deviance(p, y) - base_dev,
                     base_sp - spearman(p, y)))
    for gname, n, ddev, dsp in sorted(gres, key=lambda r: -r[3]):
        print(f"  {gname:<22}{n:>4}{ddev:>+12.4f}{dsp:>+11.4f}")

    # Everything except the offset, to size the offset itself.
    Zm = np.zeros_like(Z)
    p = score(Zm)
    print(f"\n  offset only (all 26 features at their mean): "
          f"deviance {poisson_deviance(p, y):.4f} "
          f"({poisson_deviance(p, y) - base_dev:+.4f})  "
          f"Spearman {spearman(p, y):.4f}")
    if lm.use_offset:
        z = Z @ coef + lm.intercept
        p2 = np.exp(np.clip(lm.calib_a * z + lm.calib_b, -30, 8))
        print(f"  features only (offset removed):                "
              f"deviance {poisson_deviance(p2, y):.4f}  "
              f"Spearman {spearman(p2, y):.4f}")


if __name__ == "__main__":
    raise SystemExit(main())
