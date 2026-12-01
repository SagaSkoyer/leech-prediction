"""Turn a collection copy into (card, anchor) training examples.

Run with a Python that has numpy (training only):

    python -m training.build_dataset --collection col_copy.anki2 --out dataset.pkl

Each example is a card observed at an anchor date, carrying:

* the card's token sequence truncated to the reviews at or before the anchor
* the static feature vector as of that anchor
* the root-deck index
* the label (top-decile leech over the following 30 days, within root deck)

Token sequences are stored once per card and referenced by prefix length, so
the file stays small and the trainer can slice any anchor cheaply.
"""

from __future__ import annotations

import argparse
import collections
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from leechrwkv import features, labels, source  # noqa: E402
from leechrwkv.schema import (COUNT_MODES, DAY, DEFAULT_COUNT_MODE,  # noqa: E402
                              HORIZON_DAYS)

MAX_SEQ = 512  # p99 of reviews-per-card is 485; this keeps ~99% of cards whole


def build(collection_path, anchor_every_days=14, min_reviews=1,
          max_seq=MAX_SEQ, retention=None,
          count_mode=DEFAULT_COUNT_MODE, verbose=True):
    snap = source.load_from_sqlite(collection_path)
    if retention:
        for cid in snap.cards:
            did = snap.cards[cid]["did"]
            snap.retention_of_card[cid] = retention.get(did, 0.9)
    if verbose:
        print("collection:", snap.summary())

    all_ts = [r.ts for rs in snap.reviews.values() for r in rs]
    first_rev, last_rev = min(all_ts), max(all_ts)

    # An anchor needs a full forward window of real data behind it, so stop
    # one horizon short of the last review.
    anchors = []
    t = last_rev - HORIZON_DAYS * DAY
    while t - 45 * DAY > first_rev:
        anchors.append(t)
        t -= anchor_every_days * DAY
    anchors.reverse()
    if verbose:
        print(f"{len(anchors)} anchors, every {anchor_every_days}d")

    # Token sequence per card, computed once over the full history.
    tokens = {}
    for cid, revs in snap.reviews.items():
        if revs:
            tokens[cid] = features.token_sequence(revs, snap.crt)

    examples = []
    per_anchor = []
    for anchor in anchors:
        by_root = labels.candidates_at(snap, anchor, min_reviews=min_reviews)
        lab, sev = labels.build_labels(snap, anchor, by_root,
                                       horizon_days=HORIZON_DAYS,
                                       mode=count_mode)
        n_pos = 0
        n_tot = 0
        for root, cids in by_root.items():
            for cid in cids:
                plen = labels.prefix_len(snap.reviews[cid], anchor)
                if plen == 0:
                    continue
                # Truncation keeps the most recent window; anchors whose whole
                # prefix falls outside it would be fed a wrong-length sequence.
                start = max(0, plen - max_seq)
                examples.append((
                    cid,
                    anchor,
                    start,
                    plen,
                    features.static_vector(snap, cid, anchor, plen,
                                           horizon_days=HORIZON_DAYS),
                    snap.root_index[root],
                    lab[cid],
                    sev[cid],
                ))
                n_tot += 1
                n_pos += lab[cid]
        per_anchor.append((anchor, n_tot, n_pos))
        if verbose:
            import datetime
            print(f"  {datetime.datetime.fromtimestamp(anchor).date()}  "
                  f"n={n_tot:>6}  pos={n_pos:>5} ({100*n_pos/max(1,n_tot):>4.1f}%)")

    data = dict(
        examples=examples,
        tokens=tokens,
        anchors=anchors,
        per_anchor=per_anchor,
        horizon_days=HORIZON_DAYS,
        count_mode=count_mode,
        root_decks=snap.root_decks,
        root_index=snap.root_index,
        crt=snap.crt,
        n_token=features.N_TOKEN,
        n_static=features.N_STATIC,
        token_names=features.TOKEN_FEATURES,
        static_names=features.STATIC_FEATURES,
    )
    if verbose:
        pos = sum(e[6] for e in examples)
        counts = sorted(e[7] for e in examples)
        nz = sum(1 for c in counts if c > 0)
        print(f"\ntotal examples: {len(examples)}  "
              f"top-decile positives: {pos} "
              f"({100*pos/max(1,len(examples)):.2f}%)")
        print(f"'{count_mode}' counts over the {HORIZON_DAYS}d horizon: "
              f"non-zero {nz} ({100*nz/max(1,len(counts)):.1f}%)  "
              f"mean {sum(counts)/max(1,len(counts)):.2f}  "
              f"p50 {counts[len(counts)//2]}  "
              f"p90 {counts[int(.9*len(counts))]}  "
              f"p99 {counts[int(.99*len(counts))]}  max {counts[-1]}")
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--anchor-every", type=int, default=14)
    ap.add_argument("--count", choices=COUNT_MODES,
                    default=DEFAULT_COUNT_MODE,
                    help="what the label counts over the horizon")
    ap.add_argument("--deck-meta",
                    help="deck_meta.json from training/export_deck_meta.py")
    args = ap.parse_args()

    retention = None
    if args.deck_meta:
        import json
        with open(args.deck_meta, encoding="utf8") as fh:
            meta = json.load(fh)
        retention = {int(k): v for k, v in meta["retention"].items()}
        print(f"read desired retention for {len(retention)} decks")

    data = build(args.collection, anchor_every_days=args.anchor_every,
                 retention=retention, count_mode=args.count)
    with open(args.out, "wb") as fh:
        pickle.dump(data, fh, protocol=4)
    print("wrote", args.out, os.path.getsize(args.out) // 1024, "KiB")


if __name__ == "__main__":
    main()
