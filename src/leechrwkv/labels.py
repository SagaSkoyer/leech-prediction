"""The prediction target.

    "Will this card be in the top 10% of leech cards over the next 30 days,
     relative to the other cards in its root deck?"

Severity of a card over a window is the number of real *failures* ("Again")
inside that window. The label is 1 for the cards that both rank in the top
:data:`TOP_FRACTION` of their root deck by severity *and* have a non-zero
severity.

The ``severity > 0`` requirement is what keeps the label meaningful in months
where the deck was barely studied: if fewer than 10% of a deck's cards caused
any trouble, the positive rate simply falls below 10% rather than the decile
boundary landing on zero and sweeping in thousands of untouched cards.
Measured over 22 monthly anchors the positive rate stays in 2.4%-14.9%.
"""

from __future__ import annotations

import math

from .schema import (COUNT_FAILURES, DAY, DEFAULT_COUNT_MODE, HORIZON_DAYS,
                     RATING_AGAIN, SEVERITY_TYPES, TOP_FRACTION)


def severity(reviews, t0, t1, mode=DEFAULT_COUNT_MODE):
    """What the card will cost over the half-open window (t0, t1].

    ``mode`` is :data:`COUNT_REVIEWS` (every review -- the card's forecasted
    total workload) or :data:`COUNT_FAILURES` (only Again presses -- its
    forecasted wasted effort).

    Reviews are the easier and better-posed target of the two: they are driven
    mostly by scheduling, so far less zero-inflated than failures, and they are
    what a "how much will this card cost me" question actually asks.
    """
    n = 0
    want_failures = mode == COUNT_FAILURES
    for r in reviews:
        if t0 < r.ts <= t1:
            if want_failures:
                if r.rating == RATING_AGAIN and r.rtype in SEVERITY_TYPES:
                    n += 1
            else:
                n += 1
    return n


def exposure(reviews, t0, t1):
    """Number of reviews of any outcome in (t0, t1]."""
    return sum(1 for r in reviews if t0 < r.ts <= t1)


def label_root_deck(severities, top_fraction=TOP_FRACTION):
    """Rank a root deck's candidates and mark the top fraction.

    ``severities`` maps card id -> severity. Ties are broken by card id so the
    result is deterministic and the positive count never exceeds the quota.
    Returns a dict card id -> 0/1.
    """
    items = sorted(severities.items(), key=lambda kv: (-kv[1], kv[0]))
    quota = max(1, int(math.ceil(top_fraction * len(items))))
    out = {}
    for rank, (cid, sev) in enumerate(items):
        out[cid] = 1 if (rank < quota and sev > 0) else 0
    return out


def build_labels(snapshot, anchor, candidates_by_root, horizon_days=HORIZON_DAYS,
                 top_fraction=TOP_FRACTION, mode=DEFAULT_COUNT_MODE):
    """Labels for every candidate at one anchor time.

    ``candidates_by_root`` maps root deck name -> list of card ids eligible at
    this anchor. Returns ``(labels, severities)``, both card id -> value.
    """
    t1 = anchor + horizon_days * DAY
    labels = {}
    sev_all = {}
    for _root, cids in candidates_by_root.items():
        sevs = {}
        for cid in cids:
            s = severity(snapshot.reviews.get(cid, ()), anchor, t1, mode)
            sevs[cid] = s
            sev_all[cid] = s
        labels.update(label_root_deck(sevs, top_fraction))
    return labels, sev_all


def candidates_at(snapshot, anchor, min_reviews=1):
    """Cards eligible for scoring at ``anchor``, grouped by root deck.

    A card is a candidate once it has at least ``min_reviews`` reviews on or
    before the anchor -- a card that has never been seen has no history for the
    model to read, and brand-new cards are not what "leech" is asking about.
    """
    by_root = {}
    for cid, reviews in snapshot.reviews.items():
        if not reviews or reviews[0].ts > anchor:
            continue
        n = 0
        for r in reviews:
            if r.ts <= anchor:
                n += 1
            else:
                break
        if n < min_reviews:
            continue
        root = snapshot.root_of_card.get(cid)
        if root is None:
            continue
        by_root.setdefault(root, []).append(cid)
    return by_root


def prefix_len(reviews, anchor):
    """How many of ``reviews`` happened on or before ``anchor``."""
    lo, hi = 0, len(reviews)
    while lo < hi:
        mid = (lo + hi) // 2
        if reviews[mid].ts <= anchor:
            lo = mid + 1
        else:
            hi = mid
    return lo
