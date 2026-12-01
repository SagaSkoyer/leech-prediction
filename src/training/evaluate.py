"""Break a trained model's accuracy down by deck, by anchor, and by calibration.

    python -m training.evaluate --dataset training/dataset.pkl \
        --model user_files/model.json

Reports on the held-out anchors only. Per-deck numbers matter here because the
training data is heavily skewed: ~87% of examples come from one root deck, so
a good overall score can hide a deck where the model is guessing.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from leechrwkv import model_io  # noqa: E402
from leechrwkv.schema import DAY, HORIZON_DAYS  # noqa: E402
from training import model_np as M  # noqa: E402
from leechrwkv.features import exposure_from_static  # noqa: E402
from training.train import (Dataset, auc, calibration_table,  # noqa: E402
                            capture_curve, count_calibration_table, log_loss,
                            make_batches, poisson_deviance,
                            precision_at_decile, spearman)

# Below this held-out score a deck's predictions carry no usable ranking
# information, and showing them unmarked would be worse than showing nothing:
# sorting a deck with AUC < 0.5 descending puts its *safest* cards at the top.
#
# Two scales, because the two model types are measured differently. AUC runs
# 0.5-1.0 with 0.5 as chance; Spearman runs -1 to 1 with 0 as chance, so the
# cutoffs are not interchangeable.
RELIABLE_AUC = 0.60
RELIABLE_SPEARMAN = 0.20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--val-anchors", type=int, default=8)
    ap.add_argument("--update-meta", action="store_true",
                    help="write per-deck held-out AUC back into the model file "
                         "so the add-on can flag decks where it is unreliable")
    args = ap.parse_args()

    with open(args.dataset, "rb") as fh:
        data = pickle.load(fh)
    ds = Dataset(data)

    with open(args.model, encoding="utf8") as fh:
        import json
        payload = json.load(fh)
    meta = payload["meta"]
    flat = {k: np.asarray(v, dtype=np.float32)
            for k, v in payload["params"].items()}

    from training.autograd import Tensor
    p = {k: Tensor(v) for k, v in flat.items()}

    stats = (np.asarray(meta["tok_mean"], np.float32),
             np.asarray(meta["tok_std"], np.float32),
             np.asarray(meta["feat_mean"], np.float32),
             np.asarray(meta["feat_std"], np.float32))

    is_rate = meta.get("output_mode") == "rate"
    use_offset = bool(meta.get("use_offset", False))

    # A model trained with a card-disjoint split must be evaluated the same
    # way, or the "held out" examples were in its training set.
    if meta.get("split") == "card":
        all_cids = sorted({ex[0] for ex in ds.examples})
        shuffled = np.array(all_cids)
        np.random.default_rng(0).shuffle(shuffled)
        val_cids = set(shuffled[:max(1, int(0.25 * len(shuffled)))].tolist())
        va_idx = np.array([i for i, ex in enumerate(ds.examples)
                           if ex[0] in val_cids])
        val_desc = f"{len(val_cids)} held-out cards, all anchors"
    else:
        val_start = ds.anchors[-args.val_anchors]
        va_idx = np.array([i for i, ex in enumerate(ds.examples)
                           if ex[1] >= val_start])
        val_desc = (f"anchors from "
                    f"{datetime.datetime.fromtimestamp(val_start).date()}")

    y = np.array([ds.examples[i][6] for i in va_idx])
    cnt = np.array([ds.examples[i][7] for i in va_idx], dtype=float)
    print(f"model:  {args.model}")
    print(f"trained {meta.get('trained_at')}   target "
          f"{meta.get('target', 'binary')}   split {meta.get('split', 'time')}"
          f"   horizon {meta.get('horizon_days')}d")
    print(f"validation: {len(va_idx)} examples, {val_desc}")
    print(f"  top-decile positives {y.sum()} ({100*y.mean():.2f}%)   "
          f"mean failure count {cnt.mean():.2f}\n")

    logits = np.zeros(len(va_idx))
    pos_of = {i: j for j, i in enumerate(va_idx)}
    for batch, sel in make_batches(ds, va_idx, stats, shuffle=False,
                                   use_count=is_rate):
        lg = M.predict_logits(p, batch)
        for b, ex_i in enumerate(sel):
            logits[pos_of[ex_i]] = lg[b] + (batch.offset[b] if use_offset
                                            else 0.0)

    ca = float(meta.get("calib_a", 1.0))
    cb = float(meta.get("calib_b", 0.0))
    if is_rate:
        pred = np.exp(np.clip(ca * logits + cb, -30, 8))
        prob = None
    else:
        prob = 1.0 / (1.0 + np.exp(-np.clip(ca * logits + cb, -30, 30)))
        pred = prob

    anchors = np.array([ds.examples[i][1] for i in va_idx])
    decks = np.array([ds.examples[i][5] for i in va_idx])
    groups = list(zip(anchors, decks))

    overall_auc = auc(logits, y)
    prec, n_in_top = precision_at_decile(logits, y, groups)
    print("=== overall ===")
    if is_rate:
        print(f"  Spearman            {spearman(pred, cnt):.4f}")
        print(f"  Poisson deviance    {poisson_deviance(pred, cnt):.4f}")
        print(f"  MAE                 {np.abs(pred - cnt).mean():.3f}")
        print(f"  mean predicted      {pred.mean():.3f}  observed "
              f"{cnt.mean():.3f}")
    else:
        print(f"  log loss            {log_loss(prob, y):.4f}")
    print(f"  AUC (top-decile)    {overall_auc:.4f}")
    print(f"  precision @ top10%  {prec:.4f}  (over {n_in_top} flagged cards)")
    print(f"  base rate           {y.mean():.4f}")
    print(f"  lift                {prec / max(1e-9, y.mean()):.2f}x")

    print("\n=== by root deck ===")
    metric_name = "Sprman" if is_rate else "AUC"
    thresh = RELIABLE_SPEARMAN if is_rate else RELIABLE_AUC
    print(f"  {'deck':<38}{'n':>7}{'pos':>6}{'rate':>7}{metric_name:>8}"
          f"{'prec@10%':>10}")
    deck_auc = {}
    unverified = []
    # Every root deck in the *collection*, not just those appearing in the
    # dataset. A long horizon excludes recently-started decks entirely -- at
    # 180 days the latest usable anchor predates several of this collection's
    # decks, so their embedding rows never received a gradient and still hold
    # their random init. Those must be flagged, and deriving this set from the
    # examples would miss exactly them.
    all_decks = set(ds.root_decks)
    for d in sorted(set(decks)):
        m = decks == d
        if m.sum() < 30:
            unverified.append((ds.root_decks[d], int(m.sum())))
            continue
        a = auc(logits[m], y[m])
        pr, _ = precision_at_decile(logits[m], y[m],
                                    [g for g, k in zip(groups, m) if k])
        name = ds.root_decks[d]
        # For a count model the deck's usable signal is its rank correlation
        # with the actual count, not an AUC against a binarised label.
        rel = spearman(pred[m], cnt[m]) if is_rate else a
        if rel == rel:
            deck_auc[name] = float(rel)
        a_s = f"{rel:.4f}" if rel == rel else "   n/a"
        p_s = f"{pr:.4f}" if pr == pr else "   n/a"
        flag = ""
        if rel == rel and rel < thresh:
            flag = "  <- too weak to trust"
        print(f"  {name[:36]:<38}{m.sum():>7}{int(y[m].sum()):>6}"
              f"{y[m].mean():>7.3f}{a_s:>8}{p_s:>10}{flag}")

    print("\n=== by anchor ===")
    print(f"  {'anchor':<13}{'n':>7}{'pos':>6}{'rate':>7}{'AUC':>8}{'prec@10%':>10}")
    for a_ts in sorted(set(anchors)):
        m = anchors == a_ts
        a = auc(logits[m], y[m])
        pr, _ = precision_at_decile(logits[m], y[m],
                                    [g for g, k in zip(groups, m) if k])
        a_s = f"{a:.4f}" if a == a else "   n/a"
        p_s = f"{pr:.4f}" if pr == pr else "   n/a"
        print(f"  {datetime.datetime.fromtimestamp(a_ts).date()!s:<13}"
              f"{m.sum():>7}{int(y[m].sum()):>6}{y[m].mean():>7.3f}"
              f"{a_s:>8}{p_s:>10}")

    print("\n=== calibration (scale a=%.4f b=%.4f) ===" % (ca, cb))
    if is_rate:
        print(f"  {'pred band':<20}{'n':>8}{'predicted':>11}{'observed':>10}")
        for lo, hi, n, pm, om in count_calibration_table(pred, cnt):
            print(f"  {f'{lo:.2f}-{hi:.2f}':<20}{n:>8}{pm:>11.3f}{om:>10.3f}")
    else:
        print(f"  {'band':<14}{'n':>8}{'predicted':>11}{'observed':>10}")
        for lo, hi, n, pm, om in calibration_table(prob, y):
            print(f"  {f'{lo:.2f}-{hi:.2f}':<14}{n:>8}{pm:>11.4f}{om:>10.4f}")
        print(f"  mean predicted {prob.mean():.4f}  observed {y.mean():.4f}")

    print("\n=== how the flagged cards behave (all card-observations) ===")
    order = np.argsort(-logits)
    for frac in (0.01, 0.05, 0.10, 0.25):
        k = max(1, int(frac * len(order)))
        top = order[:k]
        print(f"  top {100*frac:>4.0f}%: {k:>6} obs, "
              f"mean failures in horizon {cnt[top].mean():>6.2f}  "
              f"(all: {cnt.mean():.2f})")

    # The curve above counts a card once per anchor, which is not a decision
    # anyone makes. Redo it at the single most recent anchor so the numbers are
    # per distinct card: "suspend N cards, avoid M failures".
    last_anchor = max(ds.examples[i][1] for i in va_idx)
    sel_last = [j for j, i in enumerate(va_idx)
                if ds.examples[i][1] == last_anchor]
    if len(sel_last) >= 50:
        annual = 365.0 / float(meta.get("horizon_days") or 180)
        pl = pred[sel_last] if is_rate else prob[sel_last]
        cl = cnt[sel_last]
        print(f"\n=== suspension curve at one anchor "
              f"({datetime.datetime.fromtimestamp(last_anchor).date()}), "
              f"{len(sel_last)} distinct cards ===")
        rows, total = capture_curve(pl, cl)
        print(f"  failures these cards actually went on to accrue in the "
              f"following {meta.get('horizon_days')}d: {total:.0f}")
        print(f"  {'suspend':<11}{'cards':>7}{'failures avoided':>18}"
              f"{'share':>8}{'per card':>10}{'per card/yr':>13}")
        for f, k, s, share, per in rows:
            print(f"  top {100*f:>4.1f}%{k:>7}{s:>18.0f}{100*share:>7.1f}%"
                  f"{per:>10.2f}{per*annual:>13.1f}")

    missing = sorted(all_decks - set(deck_auc) - {n for n, _ in unverified})
    if unverified or missing:
        print("\n=== decks with too little held-out data to verify ===")
        for name, n in unverified:
            print(f"  {name[:40]:<42}{n:>5} validation examples")
        for name in missing:
            print(f"  {name[:40]:<42}    0 validation examples")
        print("  These are marked unreliable too: not measured is not the same")
        print("  as measured and fine.")

    if args.update_meta:
        # Unverified decks get a sentinel below the threshold so the add-on
        # marks them, rather than being absent and therefore trusted.
        for name, _n in unverified:
            deck_auc.setdefault(name, -1.0)
        for name in missing:
            deck_auc.setdefault(name, -1.0)
        payload["meta"]["deck_auc"] = deck_auc
        payload["meta"]["reliable_auc_threshold"] = thresh
        tmp = args.model + ".tmp"
        with open(tmp, "w", encoding="utf8") as fh:
            json.dump(payload, fh)
        os.replace(tmp, args.model)
        weak = sorted(k for k, v in deck_auc.items() if v < thresh)
        print(f"\nwrote per-deck AUC for {len(deck_auc)} decks into "
              f"{args.model}")
        if weak:
            print("  decks the add-on will now mark as unreliable: "
                  + ", ".join(weak))


if __name__ == "__main__":
    raise SystemExit(main())
