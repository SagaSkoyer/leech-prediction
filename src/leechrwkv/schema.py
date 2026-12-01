"""Shared constants and the normalised review record.

This module is imported by both the training scripts and the Anki add-on, so it
must stay free of numpy and of any ``anki``/``aqt`` import.
"""

from __future__ import annotations

DAY = 86400

# Horizon of the prediction, in days.
#
# A full year is what you actually want to know, but it is only trainable where
# there is enough history. On a single ~2-year collection a 365-day forward
# window plus the 365-day train/validation gap a time split needs leaves zero
# training anchors; 180 days was the longest that fit. The anki-revlogs-10k
# dataset has a median span of 1095 days and ~89% of its users clear the bar
# for a 365-day horizon, so there it is 365.
HORIZON_DAYS = 365

# Fraction of a root deck that counts as "the leeches" for the label.
# Only used as a diagnostic now that the target is a count.
TOP_FRACTION = 0.10

# What the label counts over the horizon.
#   "reviews"  -- every review, i.e. forecasted total workload for the card
#   "failures" -- only Again presses, i.e. forecasted wasted effort
COUNT_REVIEWS = "reviews"
COUNT_FAILURES = "failures"
COUNT_MODES = (COUNT_REVIEWS, COUNT_FAILURES)
DEFAULT_COUNT_MODE = COUNT_REVIEWS

# revlog.type values. 4 (manual) and 5 (rescheduled) are *not* real reviews and
# are dropped everywhere; so are rows with ease == 0.
REVLOG_LEARN = 0
REVLOG_REVIEW = 1
REVLOG_RELEARN = 2
REVLOG_FILTERED = 3
REAL_REVIEW_TYPES = (REVLOG_LEARN, REVLOG_REVIEW, REVLOG_RELEARN, REVLOG_FILTERED)

# Which review types count towards the leech severity score. Validated against
# the collection: counting every real failure (rather than only the review
# failures that Anki itself tallies in ``cards.lapses``) cuts the number of
# cards tied on the decile boundary from 50-280 down to 3-13, which is the
# difference between a usable ranking and an unusable one.
SEVERITY_TYPES = REAL_REVIEW_TYPES

RATING_AGAIN = 1


class Review:
    """One real review of one card, with intervals normalised to days.

    ``revlog.ivl``/``lastIvl`` are days when positive and seconds when
    negative; both are converted to float days here so downstream code never
    has to remember the convention.
    """

    __slots__ = ("ts", "rating", "rtype", "ivl", "last_ivl", "factor", "taken",
                 "elapsed")

    def __init__(self, ts, rating, rtype, ivl, last_ivl, factor, taken,
                 elapsed=None):
        self.ts = ts                  # unix seconds
        self.rating = rating          # 1..4
        self.rtype = rtype            # REVLOG_*
        self.ivl = ivl                # scheduled interval after this review, days
        self.last_ivl = last_ivl      # interval before this review, days
        self.factor = factor          # revlog.factor (permille), 0 when unset
        self.taken = taken            # seconds spent answering
        # Seconds since the previous review, when the source states it
        # directly. None means "derive it from consecutive ts", which is what
        # an Anki collection allows. The 10k dataset records day_offset at
        # day resolution but carries exact elapsed_seconds, so deriving from
        # ts there would collapse every same-day gap to zero.
        self.elapsed = elapsed

    def is_fail(self):
        return self.rating == RATING_AGAIN

    def __repr__(self):
        return (f"Review(ts={self.ts}, rating={self.rating}, rtype={self.rtype}, "
                f"ivl={self.ivl:.3f}, taken={self.taken:.1f})")


def ivl_to_days(raw):
    """revlog interval -> float days (negative values are seconds)."""
    if raw is None:
        return 0.0
    if raw < 0:
        return -raw / float(DAY)
    return float(raw)


def root_deck_name(full_name):
    """Topmost component of an Anki deck name.

    Anki stores the separator as \\x1f internally and as '::' in exports.
    """
    if "\x1f" in full_name:
        return full_name.split("\x1f")[0]
    return full_name.split("::")[0]
