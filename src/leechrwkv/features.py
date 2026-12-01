"""Feature extraction. Pure Python, no numpy -- the add-on runs this too.

Every feature here is computable from the review history *up to the anchor*,
plus facts that do not change over time (deck identity, desired retention).
Nothing reads the current ``cards`` row for anything time-varying.

That restriction is deliberate. The FSRS memory state stored on a card today
reflects reviews that happened *after* any historical anchor, so training on it
leaks the future: a first pass that used ``cards.data`` scored AUC 0.94 for
difficulty and 0.98 for stability, which is the leak talking, not the feature.
The sequence model is given the raw rating history instead and is left to learn
its own notion of difficulty -- which is the entire reason for using an RNN
here.

Two feature groups are produced:

``token features``
    One vector per review, fed to the RWKV in order.
``static features``
    One vector per (card, anchor), concatenated with the RWKV's final state
    before the classifier head.
"""

from __future__ import annotations

import math

from .schema import DAY, REVLOG_RELEARN, RATING_AGAIN

# ---------------------------------------------------------------------------
# Token features
# ---------------------------------------------------------------------------

TOKEN_FEATURES = (
    "rating_1", "rating_2", "rating_3", "rating_4",
    "type_learn", "type_review", "type_relearn", "type_filtered",
    "log_elapsed_days",
    "log_elapsed_secs",
    "log_ivl",
    "log_last_ivl",
    "ivl_ratio",
    "is_fail",
    "log_taken",
    "taken_vs_mean",
    "log_cum_fails",
    "cum_fail_rate",
    "log_position",
    "hour_sin",
    "hour_cos",
    "is_same_day",
    "factor",
)
N_TOKEN = len(TOKEN_FEATURES)


def _log1p(x):
    return math.log1p(x) if x > 0 else 0.0


def token_sequence(reviews, crt, upto=None):
    """Token vectors for ``reviews[:upto]``.

    Returns a list of lists, each of length :data:`N_TOKEN`.
    """
    n = len(reviews) if upto is None else upto
    out = []
    cum_fails = 0
    taken_sum = 0.0
    prev_ts = None
    for i in range(n):
        r = reviews[i]
        if r.is_fail():
            cum_fails += 1
        taken_sum += r.taken
        mean_taken = taken_sum / (i + 1)

        # Prefer an elapsed value the source states outright. The 10k dataset
        # records day_offset at day resolution, so differencing ts there would
        # report every same-day gap as zero.
        if r.elapsed is not None:
            elapsed = max(0.0, float(r.elapsed))
        elif prev_ts is None:
            elapsed = 0.0
        else:
            elapsed = max(0.0, r.ts - prev_ts)
        prev_ts = r.ts

        # Local time of day, honouring the collection's rollover: crt is the
        # creation timestamp *at* the rollover hour, so (ts - crt) % DAY is
        # hours since rollover, which is what matters for "studied late".
        secs_into_day = (r.ts - crt) % DAY
        angle = 2.0 * math.pi * secs_into_day / DAY

        vec = [
            1.0 if r.rating == 1 else 0.0,
            1.0 if r.rating == 2 else 0.0,
            1.0 if r.rating == 3 else 0.0,
            1.0 if r.rating == 4 else 0.0,
            1.0 if r.rtype == 0 else 0.0,
            1.0 if r.rtype == 1 else 0.0,
            1.0 if r.rtype == 2 else 0.0,
            1.0 if r.rtype == 3 else 0.0,
            _log1p(elapsed / DAY),
            _log1p(elapsed) / 10.0,
            _log1p(r.ivl),
            _log1p(r.last_ivl),
            # Interval shrink is the signature of a card going leechy: FSRS
            # cuts the interval hard on a lapse.
            math.log((r.ivl + 1.0) / (r.last_ivl + 1.0)),
            1.0 if r.is_fail() else 0.0,
            _log1p(r.taken),
            (r.taken - mean_taken) / (mean_taken + 1.0),
            _log1p(cum_fails),
            cum_fails / float(i + 1),
            _log1p(i),
            math.sin(angle),
            math.cos(angle),
            1.0 if (elapsed > 0 and elapsed < DAY) else 0.0,
            (r.factor or 0) / 1000.0,
        ]
        out.append(vec)
    return out


# ---------------------------------------------------------------------------
# Static features
# ---------------------------------------------------------------------------

STATIC_FEATURES = (
    "log_n_reviews",
    "lifetime_fail_rate",
    "log_total_fails",
    "recent30_fail_rate",
    "log_recent30_reviews",
    "log_recent30_fails",
    "recent7_fail_rate",
    "trend_fail_rate",        # "is improving?" -- recent vs previous fail rate
    "trend_rating",           # "is improving?" -- recent vs previous mean rating
    "log_interval",
    "log_days_since_last",
    "days_to_due_scaled",
    "is_due_in_window",
    "expected_reviews",
    "is_relearning",
    "last_rating_1", "last_rating_2", "last_rating_3", "last_rating_4",
    "log_shrink_count",
    "correct_streak",
    "fail_streak",
    "log_mean_taken",
    "desired_retention",
    "log_deck_size",
    "sibling_fail_rate",
)
def _rate(reviews, lo, hi):
    """(fail_rate, n_reviews, n_fails) over reviews with lo < ts <= hi."""
    n = f = 0
    for r in reviews:
        if lo < r.ts <= hi:
            n += 1
            if r.is_fail():
                f += 1
    return (f / n if n else 0.0), n, f


N_STATIC = len(STATIC_FEATURES)

# Index of the exposure feature. The count model uses it as a Poisson offset:
# failures = exposures x per-review failure rate, and the first factor is
# near-deterministic from the interval, so handing it to the model as a fixed
# offset leaves it to learn only the second -- which is bounded in [0,1] and
# far more stable across changes in study volume.
EXPECTED_REVIEWS_IDX = STATIC_FEATURES.index("expected_reviews")


def exposure_from_static(static_raw, floor=0.05):
    """Expected number of reviews over the horizon, from a raw static vector."""
    return max(floor, float(static_raw[EXPECTED_REVIEWS_IDX]))


def static_vector(snapshot, cid, anchor, upto, horizon_days=30):
    """Static features for one card at one anchor.

    ``upto`` is the number of reviews at or before ``anchor`` (the prefix
    length); passing it avoids rescanning to find the cut point.
    """
    reviews = snapshot.reviews.get(cid, ())
    hist = reviews[:upto]
    if not hist:
        return [0.0] * N_STATIC

    n = len(hist)
    fails = sum(1 for r in hist if r.is_fail())

    r30, n30, f30 = _rate(hist, anchor - 30 * DAY, anchor)
    r7, _n7, _f7 = _rate(hist, anchor - 7 * DAY, anchor)
    # The 31-90 day window is the baseline that "is improving?" compares against.
    rprev, nprev, _fprev = _rate(hist, anchor - 90 * DAY, anchor - 30 * DAY)
    trend_fail = (r30 - rprev) if (n30 and nprev) else 0.0

    tail = hist[-10:]
    head = hist[-20:-10]
    if tail and head:
        trend_rating = (sum(r.rating for r in tail) / len(tail)
                        - sum(r.rating for r in head) / len(head))
    else:
        trend_rating = 0.0

    last = hist[-1]
    interval = max(0.0, last.ivl)
    days_since = max(0.0, (anchor - last.ts) / float(DAY))
    # Due date reconstructed from the last review, which is leak-free; the
    # cards table's `due` reflects post-anchor rescheduling.
    days_to_due = (last.ts + interval * DAY - anchor) / float(DAY)

    shrink = sum(1 for r in hist if r.ivl < r.last_ivl and r.last_ivl > 0)

    correct_streak = 0
    for r in reversed(hist):
        if r.is_fail():
            break
        correct_streak += 1
    fail_streak = 0
    for r in reversed(hist):
        if not r.is_fail():
            break
        fail_streak += 1

    mean_taken = sum(r.taken for r in hist) / n

    root = snapshot.root_of_card.get(cid, "")
    deck_size = len(snapshot.cards_by_root.get(root, ()))

    # Interference from the same note's other cards: if a sibling is failing,
    # this card tends to follow.
    sib_n = sib_f = 0
    nid = snapshot.note_of_card.get(cid)
    for other in snapshot.cards_of_note.get(nid, ()):
        if other == cid:
            continue
        for r in snapshot.reviews.get(other, ()):
            if r.ts > anchor:
                break
            sib_n += 1
            if r.is_fail():
                sib_f += 1
    sibling_fail_rate = (sib_f / sib_n) if sib_n else 0.0

    # A mature card can only lapse when it comes up, so the number of times it
    # is expected to surface inside the horizon is a first-class feature -- and
    # the count model uses it as a Poisson offset. Cards sitting at interval 0
    # are mid-relearning and will resurface today, so they get the cap, not a
    # mid-range guess.
    if interval > 0:
        expected_reviews = horizon_days / max(1.0, interval)
    else:
        expected_reviews = float(horizon_days)

    return [
        _log1p(n),
        fails / float(n),
        _log1p(fails),
        r30,
        _log1p(n30),
        _log1p(f30),
        r7,
        trend_fail,
        trend_rating,
        _log1p(interval),
        _log1p(days_since),
        max(-2.0, min(4.0, days_to_due / 30.0)),
        # Near-constant at a 365-day horizon: almost every card in rotation is
        # due inside a year, so this discriminates only at short horizons.
        1.0 if days_to_due <= horizon_days else 0.0,
        min(float(horizon_days), expected_reviews),
        1.0 if last.rtype == REVLOG_RELEARN else 0.0,
        1.0 if last.rating == 1 else 0.0,
        1.0 if last.rating == 2 else 0.0,
        1.0 if last.rating == 3 else 0.0,
        1.0 if last.rating == 4 else 0.0,
        _log1p(shrink),
        _log1p(correct_streak),
        _log1p(fail_streak),
        _log1p(mean_taken),
        snapshot.retention_of_card.get(cid, 0.9),
        _log1p(deck_size),
        sibling_fail_rate,
    ]


def deck_index(snapshot, cid, root_index):
    """Index into the learned root-deck embedding; len(root_index) == unknown."""
    root = snapshot.root_of_card.get(cid, "")
    return root_index.get(root, len(root_index))
