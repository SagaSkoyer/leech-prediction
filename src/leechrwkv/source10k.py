"""Adapter for the open-spaced-repetition ``anki-revlogs-10k`` dataset.

Builds the same :class:`leechrwkv.source.Snapshot` the add-on uses, one per
user, so the feature code, the label code and both models are shared verbatim
between a live Anki collection and this dataset.

Needs pyarrow; training only, never imported by the add-on.

What the dataset gives, and what that costs
-------------------------------------------
Columns are ``card_id, day_offset, rating, state, duration, elapsed_days,
elapsed_seconds`` plus ``cards`` (card->note->deck) and ``decks``
(deck->parent->preset). Three consequences:

* **No scheduled interval, no ease factor.** ``revlog.ivl``/``lastIvl`` have no
  equivalent, so the interval cannot be read off a review the way it can from
  an Anki collection. The leak-free substitute is the *realized* gap:
  ``ivl`` := this review's ``elapsed_days``, ``last_ivl`` := the previous
  review's. That keeps ``ivl_ratio`` and ``log_shrink_count`` alive -- they
  become realized-gap shrink rather than scheduler-interval shrink -- and it
  keeps the exposure offset computable. ``factor`` is unavailable and goes to
  zero, a dead feature here.
* **Deck identity cannot transfer between users.** Deck ids are per-user
  integers, so a learned embedding over them is meaningless across a
  multi-user split; every card is given deck index 0 and the embedding
  degenerates to a bias. Deck *statistics* (``log_deck_size``) and note
  siblings still work, since both are within-user.
* **No card state.** There is no queue or type, so suspension and
  reset-to-new cannot be detected, and ``desired_retention`` has no
  equivalent (held at 0.9, another dead feature).

Day resolution: ``day_offset`` counts days from the user's first review, so
``ts`` is ``day_offset * 86400``. Exact sub-day gaps survive in
``Review.elapsed``, taken from ``elapsed_seconds``.
"""

from __future__ import annotations

import os

from .schema import DAY, Review
from .source import Snapshot

# Dataset `state` -> Anki revlog.type. The dataset separates new (0) from
# learning (1); Anki's revlog.type folds both into "learn" (0), which is the
# encoding every token feature was built against, so they are folded here too.
_STATE_TO_RTYPE = {0: 0, 1: 0, 2: 1, 3: 2}


def user_ids(root):
    """Every user id with a revlog partition."""
    base = os.path.join(root, "revlogs")
    out = []
    for name in os.listdir(base):
        if name.startswith("user_id="):
            try:
                out.append(int(name.split("=", 1)[1]))
            except ValueError:
                pass
    out.sort()
    return out


def _part(root, kind, uid):
    return os.path.join(root, kind, f"user_id={uid}", "data.parquet")


def partition_meta(root, uid):
    """(n_revlogs, max_day_offset, bytes) without loading the whole file."""
    import pyarrow.parquet as pq

    fp = _part(root, "revlogs", uid)
    n = pq.ParquetFile(fp).metadata.num_rows
    col = pq.read_table(fp, columns=["day_offset"])
    span = int(col.column("day_offset")[-1].as_py())
    return n, span, os.path.getsize(fp)


def _root_map(root, uid):
    """deck_id -> root deck_id, by walking parent_id to the top.

    The hierarchy is terminated by a dangling ``parent_id`` (one id past the
    largest real deck), so a parent that is not itself a deck means the current
    deck is top level.
    """
    import pyarrow.parquet as pq

    fp = _part(root, "decks", uid)
    if not os.path.exists(fp):
        return {}, {}
    t = pq.read_table(fp)
    deck_ids = t.column("deck_id").to_pylist()
    parents = t.column("parent_id").to_pylist()
    presets = t.column("preset_id").to_pylist()
    parent = dict(zip(deck_ids, parents))
    preset = dict(zip(deck_ids, presets))

    cache = {}

    def resolve(d):
        if d in cache:
            return cache[d]
        seen = []
        cur = d
        while True:
            seen.append(cur)
            nxt = parent.get(cur)
            # dangling parent, or a cycle: cur is the root
            if nxt is None or nxt not in parent or nxt in seen:
                break
            cur = nxt
        for s in seen:
            cache[s] = cur
        return cur

    return {d: resolve(d) for d in deck_ids}, preset


def load_user(root, uid, max_cards=None, min_reviews=1, rng=None):
    """One user's history as a :class:`Snapshot`, or None if unusable.

    ``max_cards`` samples that many reviewed cards to keep memory bounded;
    sampling is over cards that clear ``min_reviews``, so the cap never
    silently biases towards barely-reviewed cards.
    """
    import pyarrow.parquet as pq

    fp = _part(root, "revlogs", uid)
    if not os.path.exists(fp):
        return None
    t = pq.read_table(fp, columns=["card_id", "day_offset", "rating", "state",
                                   "duration", "elapsed_days",
                                   "elapsed_seconds"])
    card_ids = t.column("card_id").to_pylist()
    days = t.column("day_offset").to_pylist()
    ratings = t.column("rating").to_pylist()
    states = t.column("state").to_pylist()
    durations = t.column("duration").to_pylist()
    el_days = t.column("elapsed_days").to_pylist()
    el_secs = t.column("elapsed_seconds").to_pylist()

    # Count per card first so the sample is drawn from eligible cards only.
    counts = {}
    for cid in card_ids:
        counts[cid] = counts.get(cid, 0) + 1
    eligible = [c for c, n in counts.items() if n >= min_reviews]
    if not eligible:
        return None
    keep = None
    if max_cards is not None and len(eligible) > max_cards:
        picker = rng
        if picker is None:
            import random
            picker = random.Random(uid)
        keep = set(picker.sample(eligible, max_cards))
    else:
        keep = set(eligible)

    reviews = {}
    prev_gap = {}
    for i, cid in enumerate(card_ids):
        if cid not in keep:
            continue
        # elapsed_* are -1 on a card's first review
        ed = el_days[i]
        ed = 0.0 if ed is None or ed < 0 else float(ed)
        es = el_secs[i]
        es = 0.0 if es is None or es < 0 else float(es)
        last = prev_gap.get(cid, 0.0)
        prev_gap[cid] = ed
        reviews.setdefault(cid, []).append(Review(
            ts=int(days[i]) * DAY,
            rating=int(ratings[i]),
            rtype=_STATE_TO_RTYPE.get(int(states[i]), 1),
            ivl=ed,            # realized gap, standing in for the schedule
            last_ivl=last,     # the gap before it
            factor=0,          # unavailable in this dataset
            taken=max(0.0, float(durations[i]) / 1000.0),
            elapsed=es,
        ))
    if not reviews:
        return None

    # cards -> note/deck, decks -> root
    root_of_deck, _preset = _root_map(root, uid)
    cards = {}
    note_of_card = {}
    root_of_card = {}
    retention_of_card = {}
    cfp = _part(root, "cards", uid)
    if os.path.exists(cfp):
        ct = pq.read_table(cfp, columns=["card_id", "note_id", "deck_id"])
        c_ids = ct.column("card_id").to_pylist()
        n_ids = ct.column("note_id").to_pylist()
        d_ids = ct.column("deck_id").to_pylist()
        for cid, nid, did in zip(c_ids, n_ids, d_ids):
            if cid not in reviews:
                continue
            rd = root_of_deck.get(did, did)
            cards[cid] = dict(nid=nid, did=did, type=2, queue=2, ivl=0,
                              factor=0, reps=0, lapses=0, due=0, data="")
            note_of_card[cid] = nid
            root_of_card[cid] = f"u{uid}:d{rd}"
            retention_of_card[cid] = 0.9   # no equivalent in this dataset

    # Cards present in revlogs but absent from `cards` still need an entry.
    for cid in reviews:
        if cid not in cards:
            cards[cid] = dict(nid=cid, did=-1, type=2, queue=2, ivl=0,
                              factor=0, reps=0, lapses=0, due=0, data="")
            note_of_card[cid] = cid
            root_of_card[cid] = f"u{uid}:d?"
            retention_of_card[cid] = 0.9

    return Snapshot(crt=0, cards=cards, reviews=reviews, deck_names={},
                    root_of_card=root_of_card,
                    retention_of_card=retention_of_card,
                    note_of_card=note_of_card)
