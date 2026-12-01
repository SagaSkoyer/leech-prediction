"""Tests for the two IFR columns' arithmetic.

Pure sqlite against a stand-in revlog, so this runs in CI with no Anki and no
collection. What it pins down is the part that is easy to get subtly wrong:
which review of a day counts, how the ten-day window is cut, and what happens
either side of it.

Run: ``python tests/test_ifr.py`` (or ``python -m pytest tests``).
"""

from __future__ import annotations

import os
import sqlite3
import sys
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "src"))

from leechrwkv import ifr                                   # noqa: E402

AGAIN, HARD, GOOD, EASY = 1, 2, 3, 4


class FakeDB:
    def __init__(self, conn):
        self._conn = conn

    def all(self, sql, *args):
        return self._conn.execute(sql, args).fetchall()


class FakeCol:
    """Just enough of a collection for ``ifr``: a ``db.all``.

    ``rows`` are ``(id, cid, ease)``, or ``(id, cid, ease, type)`` where a
    test cares -- ``type`` 1 is an ordinary review, which is what the age
    column's query filters on.
    """

    def __init__(self, rows):
        conn = sqlite3.connect(":memory:")
        conn.execute("create table revlog (id integer primary key, "
                     "cid integer, ease integer, type integer)")
        conn.executemany(
            "insert into revlog (id, cid, ease, type) values (?,?,?,?)",
            [r if len(r) == 4 else r + (1,) for r in rows])
        self.db = FakeDB(conn)


def _ms(days_ago, hour=12, minute=0):
    """Epoch ms for local ``hour`` on the day ``days_ago`` days back.

    Midday, deliberately: the column reads days as local calendar days, and a
    fixture built at midnight would make the test a timezone puzzle rather
    than an arithmetic one.
    """
    when = (datetime.now().replace(hour=hour, minute=minute, second=0,
                                   microsecond=0)
            - timedelta(days=days_ago))
    return int(when.timestamp() * 1000)


def build(reviews):
    """``reviews``: {cid: [(days_ago, ease), ...]} -> a FakeCol."""
    rows = []
    # A millisecond per card keeps ids unique the way a real revlog's are,
    # without disturbing which review of a day comes first.
    for offset, (cid, entries) in enumerate(reviews.items()):
        for n, (days_ago, ease) in enumerate(entries):
            rows.append((_ms(days_ago, minute=n) + offset, cid, ease))
    return FakeCol(rows)


def check(label, got, want):
    if got != want:
        raise AssertionError(f"{label}: got {got!r}, wanted {want!r}")
    print(f"  ok  {label}")


def test_never_reviewed():
    col = build({1: []})
    check("lifetime of an unreviewed card", ifr.lifetime(col, 1), None)
    check("recent of an unreviewed card", ifr.recent(col, 1), None)


def test_lifetime_counts_days_not_reviews():
    # Three days; the first day is failed once and then drilled to Good
    # twice. One failed day out of three, not one fail in five reviews.
    col = build({1: [(3, AGAIN), (3, GOOD), (3, GOOD),
                     (2, GOOD),
                     (1, EASY)]})
    check("first answer of the day is the one that counts",
          round(ifr.lifetime(col, 1), 4), round(100 / 3, 4))


def test_a_day_passed_first_is_a_pass_however_it_ends():
    # Passed first thing, failed later the same day: still a passed day.
    col = build({1: [(1, GOOD), (1, AGAIN)]})
    check("passed first, failed later", ifr.lifetime(col, 1), 0.0)


def test_all_failed_and_all_passed():
    col = build({1: [(2, AGAIN), (1, AGAIN)], 2: [(2, GOOD), (1, HARD)]})
    check("every day failed", ifr.lifetime(col, 1), 100.0)
    check("every day passed", ifr.lifetime(col, 2), 0.0)


def test_recent_falls_back_below_ten_days():
    col = build({1: [(n, AGAIN if n % 2 else GOOD) for n in range(9, 0, -1)]})
    lifetime = ifr.lifetime(col, 1)
    check("9 days of history: recent == lifetime", ifr.recent(col, 1),
          lifetime)
    # Days 9,7,5,3,1 failed out of 9.
    check("that lifetime", round(lifetime, 4), round(500 / 9, 4))


def test_recent_uses_the_last_ten_days_only():
    # 20 days: the older ten all failed, the recent ten failed three times.
    entries = [(n, AGAIN) for n in range(20, 10, -1)]
    entries += [(n, AGAIN if n in (9, 5, 2) else GOOD)
                for n in range(10, 0, -1)]
    col = build({1: entries})
    check("recent ignores the older days", ifr.recent(col, 1), 30.0)
    check("lifetime does not", ifr.lifetime(col, 1), 65.0)


def test_exactly_ten_days():
    col = build({1: [(n, AGAIN if n in (4, 2) else GOOD)
                     for n in range(10, 0, -1)]})
    check("at 10 days recent and lifetime agree", ifr.recent(col, 1), 20.0)
    check("and so they should", ifr.lifetime(col, 1), 20.0)


def test_cards_do_not_bleed_into_each_other():
    col = build({1: [(1, AGAIN)], 2: [(1, GOOD)]})
    check("card 1", ifr.lifetime(col, 1), 100.0)
    check("card 2", ifr.lifetime(col, 2), 0.0)


def test_prefetch_matches_lazy_reads():
    entries = [(n, AGAIN if n % 3 == 0 else GOOD) for n in range(15, 0, -1)]
    col = build({1: entries, 2: entries[:4]})
    lazy = (ifr.recent(col, 1), ifr.lifetime(col, 1),
            ifr.recent(col, 2), ifr.lifetime(col, 2))
    ifr.clear_cache()
    ifr.prefetch(col, [1, 2])
    bulk = (ifr.recent(col, 1), ifr.lifetime(col, 1),
            ifr.recent(col, 2), ifr.lifetime(col, 2))
    check("prefetching changes no answer", bulk, lazy)


def test_cache_is_cleared():
    col = build({1: [(1, AGAIN)]})
    check("before", ifr.lifetime(col, 1), 100.0)
    # Same card id, different history: only a cleared cache sees it.
    col2 = build({1: [(1, GOOD)]})
    check("stale cache still answers", ifr.lifetime(col2, 1), 100.0)
    ifr.clear_cache()
    check("cleared cache re-reads", ifr.lifetime(col2, 1), 0.0)


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        print(fn.__name__)
        ifr.clear_cache()
        fn()
    print(f"\n{len(tests)} tests passed")


if __name__ == "__main__":
    main()
