"""Exercise the serving path under Anki's own interpreter.

This is the test that matters for shipping: it runs the pure-Python forward
pass with no numpy present, which is the situation inside Anki.

    "<anki venv>/Scripts/python.exe" training/test_serving.py \
        --collection training/col_copy.anki2

Checks the model loads, scores real cards, reports speed per sequence-length
bucket, and sanity-checks the score distribution against the training
prevalence.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

ADDON = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ADDON)

from leechrwkv import features, model_io, rwkv, source  # noqa: E402
from leechrwkv.labels import prefix_len  # noqa: E402
from leechrwkv.predictor import SEQ_WINDOW, Predictor  # noqa: E402
def _load_collection(col_path, addon_dir):
    """Load a collection copy with real per-deck retentions when available.

    Omitting them feeds `desired_retention` a flat 0.9 where training saw
    0.7-0.9, which is ~7 SD out of distribution -- enough to saturate the
    linear model on every card.
    """
    import json
    from leechrwkv import source
    meta_path = os.path.join(addon_dir, "training", "deck_meta.json")
    retention = None
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf8") as fh:
            retention = {int(k): v
                         for k, v in json.load(fh)["retention"].items()}
    else:
        print("WARNING: no training/deck_meta.json; desired_retention will be "
              "a constant and predictions will not match training")
    return source.load_from_sqlite(col_path, retention=retention)



# Scoring goes through the real Predictor rather than a reimplementation here,
# so this test cannot pass while the add-on's own path is broken (the offset,
# the output link and the deck-index lookup all live there).
_PRED = None


def _predictor(model_path):
    global _PRED
    if _PRED is None:
        import tempfile
        _PRED = Predictor(model_path,
                          os.path.join(tempfile.mkdtemp(), "cache.db"))
    return _PRED


def score_one(w, snap, cid, anchor, model_path=None):
    pred = _predictor(model_path or os.path.join(ADDON, "user_files",
                                                 "model.json"))
    revs = snap.reviews.get(cid)
    if not revs:
        return None, 0
    plen = prefix_len(revs, anchor)
    if plen == 0:
        return None, 0
    day = pred.day_index(snap, anchor)
    row = pred.score_card(snap, cid, anchor, day)
    if row is None:
        return None, plen
    return row[1], row[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", required=True)
    ap.add_argument("--model",
                    default=os.path.join(ADDON, "user_files", "model.json"))
    ap.add_argument("--sample", type=int, default=1500)
    args = ap.parse_args()

    if not os.path.exists(args.collection):
        return (f"No collection at {args.collection}\n"
                "The copy is not kept in the add-on folder. Recreate it with:\n"
                '  cp "$APPDATA/Anki2/User 1/collection.anki2" '
                "training/col_copy.anki2\n"
                "(close Anki first -- it holds an exclusive lock while running)")
    if not os.path.exists(args.model):
        return f"No model at {args.model}. See training/README.md."

    try:
        import numpy  # noqa: F401
        print("numpy IS available - this test is more meaningful without it "
              "(run it with Anki's interpreter)")
    except ImportError:
        print("numpy not available - exercising the pure-Python path, as in Anki")

    w, meta = model_io.load(args.model)
    print(f"\nmodel: {args.model}")
    print(f"  trained {meta.get('trained_at')}")
    is_rate = meta.get("output_mode") == "rate"
    print(f"  target {meta.get('target', 'binary')}  "
          f"split {meta.get('split', 'time')}")
    if is_rate:
        print(f"  val Spearman {meta.get('val_spearman', float('nan')):.4f}  "
              f"deviance {meta.get('val_deviance', float('nan')):.2f}")
    else:
        print(f"  val AUC {meta.get('val_auc', float('nan')):.4f}  "
              f"prec@10% {meta.get('val_precision_at_decile', float('nan')):.4f}")
    print(f"  calibration a={meta.get('calib_a', 1.0):.4f} "
          f"b={meta.get('calib_b', 0.0):.4f}")
    print(f"  seq_window {meta.get('seq_window')}  "
          f"horizon {meta.get('horizon_days')}d")

    t0 = time.time()
    snap = _load_collection(args.collection, ADDON)
    print(f"\nsnapshot in {time.time()-t0:.2f}s: {snap.summary()}")

    anchor = time.time()
    scorable = [c for c, r in snap.reviews.items() if r]
    print(f"scorable cards: {len(scorable)}")

    buckets = {"1-10": [], "11-50": [], "51-128": [], "129+": []}
    for c in scorable:
        n = len(snap.reviews[c])
        k = ("1-10" if n <= 10 else "11-50" if n <= 50
             else "51-128" if n <= 128 else "129+")
        buckets[k].append(c)

    print("\n=== scoring speed (full replay) ===")
    total = 0.0
    for k, cids in buckets.items():
        if not cids:
            continue
        sample = cids[:25]
        t0 = time.time()
        for c in sample:
            score_one(w, snap, c, anchor)
        dt = (time.time() - t0) / len(sample)
        total += dt * len(cids)
        print(f"  {k:>7}: {len(cids):>5} cards  {dt*1000:>7.1f} ms/card  "
              f"-> {dt*len(cids):>6.1f}s")
    print(f"  whole collection: ~{total:.0f}s ({total/60:.1f} min)")

    # The add-on's common path: history unchanged, only the day rolled over.
    pred = _predictor(args.model)
    day = pred.day_index(snap, anchor)
    pre = []
    for c in scorable[:300]:
        row = pred.score_card(snap, c, anchor, day)
        if row is not None:
            pre.append(dict(score=row[1], n_rev=row[2], last_ts=row[3],
                            day=row[4], hidden=row[5], cid=c))
    t0 = time.time()
    for e in pre:
        pred.score_card(snap, e["cid"], anchor, day + 1, reuse=e)
    dt = (time.time() - t0) / len(pre)
    print(f"\n=== head-only re-score (cached hidden state) ===")
    print(f"  {dt*1000:.2f} ms/card -> {dt*len(scorable):.1f}s for all "
          f"{len(scorable)} cards")

    print(f"\n=== score distribution ({args.sample} cards) ===")
    rows = []
    for c in scorable[:args.sample]:
        p, plen = score_one(w, snap, c, anchor)
        if p is not None:
            rows.append((p, c, plen))
    ps = sorted(r[0] for r in rows)
    q = lambda f: ps[min(len(ps) - 1, int(f * len(ps)))]  # noqa: E731
    # Read the target off the model rather than assuming failures: the active
    # models forecast reviews.
    unit = (f"{meta.get('count_mode', 'reviews')} / {meta.get('horizon_days')}d"
            if is_rate else "probability")
    print(f"  unit: {unit}")
    print(f"  min {ps[0]:.3f}  p25 {q(.25):.3f}  median {q(.5):.3f}  "
          f"p75 {q(.75):.3f}  p90 {q(.9):.3f}  p99 {q(.99):.3f}  max {ps[-1]:.3f}")
    print(f"  mean {statistics.mean(ps):.3f}")
    if is_rate:
        ann = 365.0 / float(meta.get("horizon_days") or 180)
        print(f"  annualised mean {statistics.mean(ps)*ann:.2f}  "
              f"(column shows this x{ann:.2f} figure)")
        print("  NB the live card mix differs from the training anchors, and "
              "this collection's")
        print("  failure volume has swung ~30x historically, so the level is "
              "uncertain.")

    rows.sort(reverse=True)
    print("\n  top 8 predicted leeches:")
    for p, c, plen in rows[:8]:
        revs = snap.reviews[c]
        f = sum(1 for r in revs[:plen] if r.is_fail())
        print(f"    {p:>8.2f}  reviews={plen:>4} fails={f:>4} "
              f"({100*f/max(1,plen):>3.0f}%)  ivl={revs[plen-1].ivl:>7.1f}d  "
              f"{snap.root_of_card[c][:22]}")
    print("  bottom 4:")
    for p, c, plen in rows[-4:]:
        revs = snap.reviews[c]
        f = sum(1 for r in revs[:plen] if r.is_fail())
        print(f"    {p:>8.2f}  reviews={plen:>4} fails={f:>4} "
              f"({100*f/max(1,plen):>3.0f}%)  ivl={revs[plen-1].ivl:>7.1f}d  "
              f"{snap.root_of_card[c][:22]}")


if __name__ == "__main__":
    raise SystemExit(main())
