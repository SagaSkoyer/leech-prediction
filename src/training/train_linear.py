"""Fit the Leech_Regression model: Poisson regression on the static features.

    python -m training.train_linear --dataset training/dataset180.pkl \
        --out user_files/linear.json

Same target, horizon, split and exposure offset as the neural model, so the
two columns are directly comparable. Reports both models' numbers side by side
when a neural model is given with --compare.
"""

from __future__ import annotations

import argparse
import datetime
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from leechrwkv import linear  # noqa: E402
from leechrwkv.features import STATIC_FEATURES, exposure_from_static  # noqa: E402
from leechrwkv.rwkv import FEAT_CLIP  # noqa: E402
from leechrwkv.schema import DAY, HORIZON_DAYS  # noqa: E402
from training.train import (Dataset, auc, capture_curve, fmt_anchor,  # noqa: E402
                            count_calibration_table, fit_platt,
                            fit_poisson_scale, log_loss, poisson_deviance,
                            precision_at_decile, spearman, train_logreg,
                            train_poisson_reg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", choices=("count", "binary"), default="count")
    ap.add_argument("--split", choices=("time", "card", "user"),
                    default="card")
    ap.add_argument("--val-anchors", type=int, default=6)
    ap.add_argument("--no-offset", action="store_true")
    ap.add_argument("--calib-anchors", type=int, default=3,
                    help="fit the output level on only the most recent N "
                         "validation anchors, so it reflects the current study "
                         "regime rather than the whole history")
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(args.dataset, "rb") as fh:
        data = pickle.load(fh)
    ds = Dataset(data)
    is_count = args.target == "count"
    horizon = int(data.get("horizon_days", HORIZON_DAYS))

    # Split exactly as train.py does, so the two models are comparable.
    if args.split == "card":
        all_cids = sorted({ex[0] for ex in ds.examples})
        shuffled = np.array(all_cids)
        np.random.default_rng(args.seed).shuffle(shuffled)
        val_cids = set(shuffled[:max(1, int(0.25 * len(shuffled)))].tolist())
        tr = [i for i, ex in enumerate(ds.examples) if ex[0] not in val_cids]
        va = [i for i, ex in enumerate(ds.examples) if ex[0] in val_cids]
        desc = f"{len(val_cids)} held-out cards, all anchors"
    elif args.split == "user":
        ds_users = data.get("users")
        if not ds_users:
            return ("--split user needs a dataset carrying per-example user "
                    "ids; build it with training/build_dataset10k.py")
        uniq = sorted(set(ds_users))
        shuffled = np.array(uniq)
        np.random.default_rng(args.seed).shuffle(shuffled)
        val_users = set(shuffled[:max(1, int(0.25 * len(shuffled)))].tolist())
        tr = [i for i, u in enumerate(ds_users) if u not in val_users]
        va = [i for i, u in enumerate(ds_users) if u in val_users]
        desc = f"{len(val_users)} of {len(uniq)} users held out"
    else:
        val_start = ds.anchors[-args.val_anchors]
        cutoff = val_start - horizon * DAY
        tr = [i for i, ex in enumerate(ds.examples) if ex[1] <= cutoff]
        va = [i for i, ex in enumerate(ds.examples) if ex[1] >= val_start]
        desc = (f"anchors from "
                f"{fmt_anchor(val_start, bool(data.get('users')))}")

    tr, va = np.array(tr), np.array(va)
    X = np.array([ds.examples[i][4] for i in tr], dtype=np.float64)
    Xv = np.array([ds.examples[i][4] for i in va], dtype=np.float64)
    lab = np.array([ds.examples[i][6] for i in tr])
    lab_v = np.array([ds.examples[i][6] for i in va])
    cnt = np.array([ds.examples[i][7] for i in tr], dtype=float)
    cnt_v = np.array([ds.examples[i][7] for i in va], dtype=float)
    _dsu = data.get("users")
    if _dsu:
        groups_v = [(_dsu[i], ds.examples[i][1], ds.examples[i][5]) for i in va]
    else:
        groups_v = [(ds.examples[i][1], ds.examples[i][5]) for i in va]

    print(f"target {args.target}   horizon {horizon}d   split {args.split}")
    print(f"train {len(tr)}  val {len(va)}  ({desc})")
    print(f"mean failure count  train {cnt.mean():.2f}  val {cnt_v.mean():.2f}")

    # Standardise on the training split only.
    feat_mean = X.mean(axis=0)
    feat_std = np.maximum(X.std(axis=0), 1e-3)
    # Same clip the serving path applies.
    Xn = np.clip((X - feat_mean) / feat_std, -FEAT_CLIP, FEAT_CLIP)
    Xvn = np.clip((Xv - feat_mean) / feat_std, -FEAT_CLIP, FEAT_CLIP)

    off = off_v = None
    if is_count and not args.no_offset:
        off = np.log([exposure_from_static(x) for x in X])
        off_v = np.log([exposure_from_static(x) for x in Xv])

    # The level is fitted on the most recent anchors only -- same reasoning as
    # in train.py. Fitted over the whole history this model's level came out
    # ~9x above what today's cards actually do, because the history is
    # dominated by a far higher-failure era.
    anchors_v = np.array([ds.examples[i][1] for i in va])
    if args.calib_anchors <= 0:
        cal_mask = np.ones(len(va), dtype=bool)
        recent = sorted(set(anchors_v.tolist()))
        print("calibrating the level on the whole validation split")
    else:
        recent = sorted(set(anchors_v.tolist()))[-args.calib_anchors:]
        cal_mask = np.isin(anchors_v, recent)
    if args.calib_anchors > 0 and cal_mask.sum() < 200:
        cal_mask = np.ones(len(va), dtype=bool)
        print(f"(too few examples in the last {args.calib_anchors} anchors; "
              f"calibrating on the whole validation split)")
    elif args.calib_anchors > 0:
        print(f"calibrating the level on the last {len(recent)} anchor(s), "
              f"{int(cal_mask.sum())} examples")

    if is_count:
        pred_v, theta = train_poisson_reg(Xn, cnt, Xvn, epochs=args.epochs,
                                          l2=args.l2, seed=args.seed,
                                          offset=off, offset_v=off_v)
        # Recover the raw log rate so calibration is fitted the same way as
        # for the neural model.
        raw_v = np.log(np.maximum(pred_v, 1e-12))
        ca, cb = fit_poisson_scale(raw_v[cal_mask], cnt_v[cal_mask])
        cal = np.exp(np.clip(ca * raw_v + cb, -30, 8))
        print(f"\n=== Leech_Regression (Poisson regression) ===")
        print(f"  Spearman          {spearman(cal, cnt_v):.4f}")
        print(f"  deviance          {poisson_deviance(cal, cnt_v):.4f}")
        print(f"  MAE               {np.abs(cal - cnt_v).mean():.3f}")
        print(f"  mean predicted    {cal.mean():.3f}")
        print(f"  observed: all anchors {cnt_v.mean():.3f}   "
              f"recent regime {cnt_v[cal_mask].mean():.3f}")
        print(f"  on the recent regime, predicted "
              f"{cal[cal_mask].mean():.3f} vs observed "
              f"{cnt_v[cal_mask].mean():.3f}")
        prec, _n = precision_at_decile(cal, lab_v, groups_v)
        print(f"  AUC (top-decile)  {auc(cal, lab_v):.4f}  prec@10% {prec:.4f}")
        print(f"  rate scale        a={ca:.4f} b={cb:.4f}")
        print(f"  {'pred band':<20}{'n':>8}{'predicted':>11}{'observed':>10}")
        for lo, hi, n, pm, om in count_calibration_table(cal, cnt_v):
            print(f"  {f'{lo:.2f}-{hi:.2f}':<20}{n:>8}{pm:>11.3f}{om:>10.3f}")

        metrics = dict(val_spearman=float(spearman(cal, cnt_v)),
                       val_deviance=float(poisson_deviance(cal, cnt_v)),
                       val_mae=float(np.abs(cal - cnt_v).mean()),
                       val_auc=float(auc(cal, lab_v)),
                       val_precision_at_decile=float(prec))
        out_mode = "rate"
    else:
        w = np.ones(len(tr))
        pred_v, theta = train_logreg(Xn, lab.astype(float), w, Xvn,
                                     epochs=args.epochs, l2=args.l2,
                                     seed=args.seed)
        raw_v = np.log(np.clip(pred_v, 1e-9, 1 - 1e-9)
                       / (1 - np.clip(pred_v, 1e-9, 1 - 1e-9)))
        ca, cb = fit_platt(raw_v[cal_mask], lab_v[cal_mask])
        cal = 1.0 / (1.0 + np.exp(-np.clip(ca * raw_v + cb, -30, 30)))
        prec, _n = precision_at_decile(cal, lab_v, groups_v)
        print(f"\n=== Leech_Regression (Poisson regression) ===")
        print(f"  AUC               {auc(cal, lab_v):.4f}")
        print(f"  log loss          {log_loss(cal, lab_v):.4f}")
        print(f"  prec@10%          {prec:.4f}")
        metrics = dict(val_auc=float(auc(cal, lab_v)),
                       val_logloss=float(log_loss(cal, lab_v)),
                       val_precision_at_decile=float(prec))
        out_mode = "prob"

    if is_count:
        annual = 365.0 / horizon
        last_anchor = max(ds.examples[i][1] for i in va)
        pick = [j for j, i in enumerate(va)
                if ds.examples[i][1] == last_anchor]
        if len(pick) >= 50:
            print(f"\n=== suspension curve at "
                  f"{datetime.datetime.fromtimestamp(last_anchor).date()}, "
                  f"{len(pick)} distinct cards ===")
            rows, total = capture_curve(cal[pick], cnt_v[pick])
            print(f"  {'suspend':<11}{'cards':>7}{'failures avoided':>18}"
                  f"{'share':>8}{'per card/yr':>13}")
            for f, k, s, share, per in rows:
                print(f"  top {100*f:>4.1f}%{k:>7}{s:>18.0f}{100*share:>7.1f}%"
                      f"{per*annual:>13.1f}")

    # Coefficients are on standardised features, so magnitudes compare.
    names = list(STATIC_FEATURES)
    pairs = sorted(zip(names, theta[:-1]), key=lambda kv: -abs(kv[1]))
    print(f"\n=== strongest coefficients (standardised features) ===")
    for name, c in pairs[:12]:
        print(f"  {c:>+8.4f}  {name}")
    print(f"  {'':>8}  ... intercept {theta[-1]:+.4f}")

    meta = dict(metrics)
    meta.update(
        static_names=names,
        horizon_days=horizon,
        target=args.target,
        split=args.split,
        count_mode=data.get("count_mode", "failures"),
        source=data.get("source", "collection"),
        annualise=365.0 / horizon,
        trained_at=datetime.datetime.now().isoformat(timespec="seconds"),
    )
    params = dict(coef=theta[:-1], intercept=theta[-1], feat_mean=feat_mean,
                  feat_std=feat_std, calib_a=ca, calib_b=cb,
                  output_mode=out_mode,
                  use_offset=bool(is_count and not args.no_offset))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    linear.save(args.out, params, meta)
    print(f"\nwrote {args.out} ({os.path.getsize(args.out)} bytes, "
          f"{len(theta)} parameters)")


if __name__ == "__main__":
    raise SystemExit(main())
