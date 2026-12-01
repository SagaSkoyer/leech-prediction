"""Side-by-side comparison of both models on held-out users.

    python -m training.compare10k --dataset training/ds10k.pkl \
        --neural training/model10k.json --linear training/linear10k.json

A pooled metric over a multi-user dataset can hide a model that wins on a few
large collections and loses on the rest, so this also reports how *often* the
sequence model beats the linear one, user by user.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from leechrwkv import linear as linear_mod  # noqa: E402
from leechrwkv.features import exposure_from_static  # noqa: E402
from training import model_np as M  # noqa: E402
from training.autograd import Tensor  # noqa: E402
from training.train import (Dataset, auc, capture_curve,  # noqa: E402
                            count_calibration_table, make_batches,
                            poisson_deviance, precision_at_decile, spearman)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--neural", required=True)
    ap.add_argument("--linear", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(args.dataset, "rb") as fh:
        data = pickle.load(fh)
    ds = Dataset(data)
    horizon = int(data.get("horizon_days", 365))
    count_mode = data.get("count_mode", "reviews")

    # Reproduce the user-disjoint split exactly as training made it.
    ds_users = data["users"]
    uniq = sorted(set(ds_users))
    shuffled = np.array(uniq)
    np.random.default_rng(args.seed).shuffle(shuffled)
    val_users = set(shuffled[:max(1, int(0.25 * len(shuffled)))].tolist())
    va = np.array([i for i, u in enumerate(ds_users) if u in val_users])

    y = np.array([ds.examples[i][7] for i in va], dtype=float)
    users_va = np.array([ds_users[i] for i in va])
    X = np.array([ds.examples[i][4] for i in va], dtype=np.float64)
    off = np.log([exposure_from_static(x) for x in X])
    lab = np.array([ds.examples[i][6] for i in va])
    groups = list(zip(users_va, [ds.examples[i][1] for i in va]))

    print(f"dataset: {data.get('source')}  target '{count_mode}' over "
          f"{horizon}d")
    print(f"held-out users: {len(val_users)} of {len(uniq)}   "
          f"examples: {len(va)}   observed mean {y.mean():.3f}\n")

    # --- neural
    with open(args.neural, encoding="utf8") as fh:
        payload = json.load(fh)
    nmeta = payload["meta"]
    p = {k: Tensor(np.asarray(v, dtype=np.float32))
         for k, v in payload["params"].items()}
    stats = (np.asarray(nmeta["tok_mean"], np.float32),
             np.asarray(nmeta["tok_std"], np.float32),
             np.asarray(nmeta["feat_mean"], np.float32),
             np.asarray(nmeta["feat_std"], np.float32))
    use_off = bool(nmeta.get("use_offset", False))
    logits = np.zeros(len(va))
    pos_of = {i: j for j, i in enumerate(va)}
    for batch, sel in make_batches(ds, va, stats, shuffle=False,
                                   use_count=True):
        lg = M.predict_logits(p, batch)
        for b, ex_i in enumerate(sel):
            logits[pos_of[ex_i]] = lg[b] + (batch.offset[b] if use_off else 0.0)
    na, nb = float(nmeta.get("calib_a", 1.0)), float(nmeta.get("calib_b", 0.0))
    neural = np.exp(np.clip(na * logits + nb, -30, 8))

    # --- linear
    # Call the shared scorer rather than reimplementing it here. An earlier
    # version of this script duplicated the standardisation and omitted the
    # FEAT_CLIP step, which made the model look miscalibrated when it was not.
    lm = linear_mod.load(args.linear)
    lin = np.array([lm.score(list(X[j]), off[j]) for j in range(len(X))])

    def row(name, pred):
        pr, _n = precision_at_decile(pred, lab, groups)
        return (name, poisson_deviance(pred, y), spearman(pred, y),
                float(np.abs(pred - y).mean()), auc(pred, lab), pr,
                float(pred.mean()))

    print("=== pooled over all held-out users ===")
    print(f"  {'model':<16}{'deviance':>10}{'Spearman':>10}{'MAE':>8}"
          f"{'AUC':>8}{'prec@10%':>10}{'mean pred':>11}")
    rows = [row("Leech_Regression", lin), row("Leech_Neural", neural)]
    for nm, dev, sp, mae, a, pr, mp in rows:
        print(f"  {nm:<16}{dev:>10.4f}{sp:>10.4f}{mae:>8.3f}{a:>8.4f}"
              f"{pr:>10.4f}{mp:>11.3f}")
    print(f"  {'observed':<16}{'':>10}{'':>10}{'':>8}{'':>8}{'':>10}"
          f"{y.mean():>11.3f}")
    d = rows[1]
    b = rows[0]
    print(f"\n  Neural vs Log: deviance {100*(d[1]-b[1])/b[1]:+.1f}%, "
          f"Spearman {d[2]-b[2]:+.4f}, MAE {100*(d[3]-b[3])/b[3]:+.1f}%, "
          f"prec@10% {d[5]-b[5]:+.4f}")

    # --- per user: how often does the sequence model actually win?
    print("\n=== per held-out user ===")
    wins = {"spearman": 0, "deviance": 0, "mae": 0}
    counted = 0
    diffs = []
    for u in sorted(val_users):
        m = users_va == u
        if m.sum() < 30 or y[m].std() == 0:
            continue
        counted += 1
        sp_n, sp_l = spearman(neural[m], y[m]), spearman(lin[m], y[m])
        dv_n, dv_l = poisson_deviance(neural[m], y[m]), \
            poisson_deviance(lin[m], y[m])
        ma_n = float(np.abs(neural[m] - y[m]).mean())
        ma_l = float(np.abs(lin[m] - y[m]).mean())
        if sp_n == sp_n and sp_l == sp_l:
            wins["spearman"] += sp_n > sp_l
            diffs.append(sp_n - sp_l)
        wins["deviance"] += dv_n < dv_l
        wins["mae"] += ma_n < ma_l
    print(f"  users with >=30 examples and non-constant target: {counted}")
    for k, v in wins.items():
        print(f"    Neural better on {k:<9} {v:>4}/{counted} "
              f"({100*v/max(1,counted):.0f}%)")
    if diffs:
        a = np.array(diffs)
        print(f"  per-user Spearman difference: mean {a.mean():+.4f}  "
              f"median {np.median(a):+.4f}  "
              f"p10 {np.percentile(a,10):+.4f}  p90 {np.percentile(a,90):+.4f}")

    # --- calibration and the decision curve
    print("\n=== Leech_Neural calibration ===")
    print(f"  {'pred band':<20}{'n':>8}{'predicted':>11}{'observed':>10}")
    for lo, hi, n, pm, om in count_calibration_table(neural, y):
        print(f"  {f'{lo:.2f}-{hi:.2f}':<20}{n:>8}{pm:>11.3f}{om:>10.3f}")

    print(f"\n=== decision curve: act on the top N%, capture what share of "
          f"the next {horizon}d of reviews ===")
    print(f"  {'act on':<9}{'cards':>8}{'Log share':>12}{'Neural share':>14}")
    rl, tot = capture_curve(lin, y)
    rn, _ = capture_curve(neural, y)
    for (f, k, _s, shl, _p), (_f, _k, _s2, shn, _p2) in zip(rl, rn):
        print(f"  top {100*f:>4.1f}%{k:>8}{100*shl:>11.1f}%{100*shn:>13.1f}%")
    print(f"  total reviews across these card-observations: {tot:.0f}")


if __name__ == "__main__":
    raise SystemExit(main())
