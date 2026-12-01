"""Build a training set from the anki-revlogs-10k dataset.

    python training/build_dataset10k.py \
        --root "<.../anki-revlogs-10k>" --out training/ds10k.pkl \
        --users 500 --max-cards-per-user 150 --count reviews

Emits the same structure ``training/train.py`` consumes from a single
collection, plus a ``users`` list parallel to ``examples`` so the models can be
validated on *held-out users* -- a stronger test than either split available on
one collection, and one that needs no temporal gap.

Token matrices are stored as float32 numpy arrays rather than lists of Python
floats: at this scale the difference is ~8x in memory.
"""

from __future__ import annotations

import argparse
import os
import pickle
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from leechrwkv import features, labels, source10k  # noqa: E402
from leechrwkv.schema import COUNT_MODES, DAY, DEFAULT_COUNT_MODE  # noqa: E402

MAX_SEQ = 512
CID_SHIFT = 1 << 32   # card ids are per-user, so namespace them by user


def build(root, n_users=500, max_cards=150, min_reviews=3, horizon=365,
          anchor_every=182, min_history=120, count_mode=DEFAULT_COUNT_MODE,
          max_revlogs=400000, active_within=365, seed=0, verbose=True):
    """``active_within`` scopes the candidate population.

    A card with three lifetime reviews may have been abandoned years ago.
    Requiring a review within the last ``active_within`` days before the anchor
    restricts scoring to cards actually in rotation, which is both the question
    worth asking and a much better-posed target. Measured over 25 users with a
    365-day horizon and a reviews target:

        ever reviewed (>=3)   mean 0.93  median 0  23.2% non-zero
        active within 365d    mean 1.58  median 0  37.2% non-zero
        active within  90d    mean 2.97  median 1  57.7% non-zero

    365 is the default: "not abandoned" is defensible scoping, and it keeps
    long-interval cards -- which genuinely earn ~1 review a year -- in scope,
    where a 90-day filter would drop them and flatter the metrics.

    The filter reads only pre-anchor reviews, so it leaks nothing.
    """
    rng = random.Random(seed)
    all_uids = source10k.user_ids(root)
    rng.shuffle(all_uids)

    examples = []
    users = []
    tokens = {}
    anchors_seen = set()
    picked = []
    skipped = {"span": 0, "size": 0, "empty": 0, "no_anchor": 0}

    need_span = horizon + min_history
    t0 = time.time()
    for uid in all_uids:
        if len(picked) >= n_users:
            break
        try:
            n_rev, span, _sz = source10k.partition_meta(root, uid)
        except Exception:
            skipped["empty"] += 1
            continue
        if span < need_span:
            skipped["span"] += 1
            continue
        if n_rev > max_revlogs:
            # A handful of users have 500k+ reviews; including them would let
            # one collection dominate the sample.
            skipped["size"] += 1
            continue

        snap = source10k.load_user(root, uid, max_cards=max_cards,
                                   min_reviews=min_reviews,
                                   rng=random.Random(seed * 1000003 + uid))
        if snap is None or not snap.reviews:
            skipped["empty"] += 1
            continue

        day0 = min(r.ts for rs in snap.reviews.values() for r in rs) // DAY
        last_day = max(r.ts for rs in snap.reviews.values() for r in rs) // DAY
        anchor_days = list(range(int(day0) + min_history,
                                 int(last_day) - horizon + 1, anchor_every))
        if not anchor_days:
            skipped["no_anchor"] += 1
            continue

        # One token matrix per card, computed over the full history once.
        local_tokens = {}
        for cid, revs in snap.reviews.items():
            local_tokens[cid] = np.asarray(
                features.token_sequence(revs, snap.crt), dtype=np.float32)

        n_before = len(examples)
        for aday in anchor_days:
            anchor = aday * DAY
            by_root = labels.candidates_at(snap, anchor,
                                           min_reviews=min_reviews)
            if not by_root:
                continue
            lab, sev = labels.build_labels(snap, anchor, by_root,
                                           horizon_days=horizon,
                                           mode=count_mode)
            for root_name, cids in by_root.items():
                for cid in cids:
                    revs = snap.reviews[cid]
                    plen = labels.prefix_len(revs, anchor)
                    if plen < min_reviews:
                        continue
                    if (active_within is not None
                            and anchor - revs[plen - 1].ts
                            > active_within * DAY):
                        continue   # abandoned at this anchor
                    gcid = uid * CID_SHIFT + cid
                    if gcid not in tokens:
                        tokens[gcid] = local_tokens[cid]
                    examples.append((
                        gcid,
                        anchor,
                        max(0, plen - MAX_SEQ),
                        plen,
                        features.static_vector(snap, cid, anchor, plen,
                                               horizon_days=horizon),
                        0,          # deck identity cannot transfer users
                        lab[cid],
                        sev[cid],
                    ))
                    users.append(uid)
                    anchors_seen.add(anchor)

        if len(examples) > n_before:
            picked.append(uid)
            if verbose and len(picked) % 50 == 0:
                print(f"  {len(picked):>4} users, {len(examples):>8} examples, "
                      f"{len(tokens):>7} cards  [{time.time()-t0:.0f}s]",
                      flush=True)

    if verbose:
        print(f"\nusers used {len(picked)}  skipped: {skipped}")

    counts = np.array([e[7] for e in examples], dtype=np.float64)
    data = dict(
        examples=examples,
        users=users,
        tokens=tokens,
        anchors=sorted(anchors_seen),
        per_anchor=[],
        horizon_days=horizon,
        count_mode=count_mode,
        active_within=active_within,
        root_decks=["(pooled)"],
        root_index={"(pooled)": 0},
        crt=0,
        n_token=features.N_TOKEN,
        n_static=features.N_STATIC,
        token_names=features.TOKEN_FEATURES,
        static_names=features.STATIC_FEATURES,
        source="anki-revlogs-10k",
        n_users=len(picked),
    )
    if verbose and len(counts):
        q = lambda f: np.percentile(counts, f)  # noqa: E731
        print(f"examples {len(examples)}  cards {len(tokens)}  "
              f"anchors {len(anchors_seen)}")
        print(f"target '{count_mode}' over {horizon}d: mean {counts.mean():.2f} "
              f"median {q(50):.0f}  p90 {q(90):.0f}  p99 {q(99):.0f}  "
              f"max {counts.max():.0f}")
        print(f"  non-zero {100*(counts > 0).mean():.1f}%")
        tok_rows = sum(len(v) for v in tokens.values())
        print(f"  token rows {tok_rows} "
              f"(~{tok_rows * features.N_TOKEN * 4 / 1e6:.0f} MB float32)")
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="anki-revlogs-10k directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--users", type=int, default=500)
    ap.add_argument("--max-cards-per-user", type=int, default=150)
    ap.add_argument("--min-reviews", type=int, default=3)
    ap.add_argument("--horizon", type=int, default=365)
    ap.add_argument("--anchor-every", type=int, default=182)
    ap.add_argument("--min-history", type=int, default=120)
    ap.add_argument("--max-revlogs", type=int, default=400000,
                    help="skip users above this; max-cards-per-user "
                         "already bounds the work, so this only "
                         "avoids very slow parquet reads")
    ap.add_argument("--active-within", type=int, default=365,
                    help="a card is a candidate only if reviewed "
                         "within this many days before the anchor; "
                         "0 disables the filter")
    ap.add_argument("--count", choices=COUNT_MODES, default=DEFAULT_COUNT_MODE)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = build(args.root, n_users=args.users,
                 max_cards=args.max_cards_per_user,
                 min_reviews=args.min_reviews, horizon=args.horizon,
                 anchor_every=args.anchor_every,
                 min_history=args.min_history, count_mode=args.count,
                 max_revlogs=args.max_revlogs,
                 active_within=(args.active_within or None),
                 seed=args.seed)
    with open(args.out, "wb") as fh:
        pickle.dump(data, fh, protocol=4)
    print("wrote", args.out, os.path.getsize(args.out) // 1024, "KiB")


if __name__ == "__main__":
    raise SystemExit(main())
