"""Initial Fail Rate -- the two observed columns, ported unchanged in meaning
from the Better Leech Management add-on (AnkiWeb 929264386).

One number, asked two ways: *of the days you saw this card, on what share of
them did you fail it the first time you saw it that day?*

Only the **first** review of each calendar day counts. A card you fail at 9am
and then drill four times until it sticks scores one failed day, not one
failure and three passes: the drilling is the cost of the failure, not
evidence the card is known. That is what makes this a leech measure rather
than a pass-rate.

``LifetimeIFR``
    over every day the card has ever been reviewed.

``RecentIFR``
    over the ten most recent such days, so a card you used to fail and now
    know reads low. Fewer than ten days of history and it falls back to the
    lifetime figure, there being nothing else to say.

Deliberately kept identical to the original add-on, including the two things
a fresh implementation would do differently:

* days are **local calendar days**, not Anki's study days, so a review after
  the scheduler's rollover (4am by default) counts as its own day;
* every revlog row counts, manual entries and set-due-dates included, which
  can only ever add a non-failed day.

Both are matters of a point of a percent on real cards, and matching the
numbers the original showed is worth more than the correction.

These are measurements, not predictions, so they never touch the model cache:
they are read straight from the revlog and memoised, which is what keeps the
cell callback -- once per visible row, on the UI thread -- free on repaint.
"""

from __future__ import annotations

RECENT_DAYS = 10

# cid -> tuple of per-day eases, most recent day first. () when the card has
# never been reviewed; misses are cached too, or a deck of new cards
# re-queries on every repaint.
_days = {}


def clear_cache():
    """Forget memoised review days.

    Called when the collection closes or a review session ends -- answering a
    card is the one thing that changes these.
    """
    _days.clear()


def _load(col, cids):
    """Fill the memo for ``cids``, one chunked query per 900 cards.

    ``min(id), ease`` leans on SQLite's documented bare-column rule: with a
    ``min()`` aggregate in the select list, the other columns come from the
    row that produced the minimum. So this is the first review of each day,
    one row per (card, day).
    """
    want = [c for c in cids if c not in _days]
    if not want:
        return
    rows = {c: [] for c in want}
    for i in range(0, len(want), 900):          # SQLite variable limit
        chunk = want[i:i + 900]
        marks = ",".join("?" * len(chunk))
        for cid, _day, _first, ease in col.db.all(
                f"select cid, date(id/1000, 'unixepoch', 'localtime') as day, "
                f"min(id), ease from revlog where cid in ({marks}) "
                f"group by cid, day order by cid, day desc", *chunk):
            rows[cid].append(ease)
    for cid in want:
        _days[cid] = tuple(rows[cid])


def _rate(eases):
    """Share of ``eases`` that are Again, as a percentage."""
    fails = sum(1 for e in eases if e == 1)
    return (fails * 100.0) / len(eases)


def lifetime(col, cid):
    """Percentage of review days whose first review was Again, or None."""
    _load(col, [cid])
    eases = _days.get(cid) or ()
    return _rate(eases) if eases else None


def recent(col, cid):
    """Same over the last ``RECENT_DAYS`` days, falling back to lifetime."""
    _load(col, [cid])
    eases = _days.get(cid) or ()
    if not eases:
        return None
    # Already most-recent-first out of the query.
    return _rate(eases[:RECENT_DAYS])


def prefetch(col, cids):
    """Warm the memo for a whole search in one pass, for sorting."""
    _load(col, list(cids))
