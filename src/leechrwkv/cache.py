"""Prediction cache, stored in the add-on's user_files.

The browser's column callback runs synchronously on the UI thread, once per
visible row, so it must never do model work -- it only ever reads this cache.
A background worker fills it.

Three things invalidate an entry:

* new reviews on the card (``n_rev``/``last_ts`` change)
* the Anki day rolling over -- several static features are relative to "now"
  (days until due, days since last review), so yesterday's score is stale even
  if the card was not touched
* a new model file (tracked by ``model_tag`` in the meta table)

Cached alongside the score is the RWKV hidden state. When only the day has
rolled over, the sequence does not need replaying: the head is a single
32x66 matrix-vector product applied to the cached hidden state.

Two threads touch this cache: the UI thread reads it for every visible browser
row, and a background worker writes it. sqlite3 refuses to let one connection
cross threads, so each thread gets its own, and the file is in WAL mode so a
reader is never blocked by the worker's writes.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time

SCHEMA = """
create table if not exists pred (
    cid      integer primary key,
    score    real    not null,
    n_rev    integer not null,
    last_ts  integer not null,
    day      integer not null,
    hidden   text,
    state    text,
    updated  integer not null
);
create table if not exists meta (
    k text primary key,
    v text
);
create table if not exists nohist (
    cid integer primary key
);
"""

# Bit flags stored per prediction, so the column can caveat a number without
# re-deriving why at render time (it runs on the UI thread).
FLAG_RESET = 1       # reviewed then reset to new: interval from revlog is stale
FLAG_SUSPENDED = 2   # cannot be reviewed, so the count is forced to zero


class Cache:
    def __init__(self, path):
        self.path = path
        new = not os.path.exists(path)
        self._local = threading.local()
        self._conns = []
        self._conns_lock = threading.Lock()
        self.con.executescript(SCHEMA)
        self._migrate()
        if new:
            self.con.commit()

    @property
    def con(self):
        """This thread's connection, opened on first use.

        One connection per thread rather than one shared connection: the UI
        thread reads this cache for every visible browser row while the
        refresh worker writes it, and sqlite3 raises ProgrammingError if a
        connection is used from a thread other than the one that made it.

        ``check_same_thread=False`` is not what makes that safe -- the
        thread-local is. It is set so :meth:`close` can shut down connections
        belonging to threads that have already finished.
        """
        con = getattr(self._local, "con", None)
        if con is None:
            con = sqlite3.connect(self.path, timeout=10,
                                  check_same_thread=False)
            # WAL: readers do not block on the writer, so a browser scrolling
            # through rows never waits on the background refresh.
            try:
                con.execute("pragma journal_mode=WAL")
            except sqlite3.Error:
                pass
            self._local.con = con
            with self._conns_lock:
                self._conns.append(con)
        return con

    def _migrate(self):
        """Add columns introduced after the first release."""
        cols = {r[1] for r in self.con.execute("pragma table_info(pred)")}
        if "flags" not in cols:
            self.con.execute(
                "alter table pred add column flags integer not null default 0")
            self.con.commit()
        if "score_lin" not in cols:
            # Leech_Regression's score. Nullable: the linear model is optional, and a
            # NULL means "no linear model", distinct from a score of 0.
            self.con.execute("alter table pred add column score_lin real")
            self.con.commit()

    # -- cards with nothing to score ----------------------------------------
    #
    # A new card has no review history, so there is no sequence to read and no
    # exposure to extrapolate: it is not "not scored yet", it is unscorable.
    # Recording which cards those are lets the column distinguish the two
    # instead of showing the same placeholder for both.

    def mark_no_history(self, cids):
        self.con.executemany("insert or ignore into nohist(cid) values(?)",
                             [(c,) for c in cids])
        self.con.commit()

    def is_no_history(self, cid):
        return self.con.execute(
            "select 1 from nohist where cid=?", (cid,)).fetchone() is not None

    def no_history(self, cids):
        """Subset of ``cids`` known to have no reviews."""
        out = set()
        cids = list(cids)
        for i in range(0, len(cids), 900):
            chunk = cids[i:i + 900]
            q = ("select cid from nohist where cid in (%s)"
                 % ",".join("?" * len(chunk)))
            out.update(c for (c,) in self.con.execute(q, chunk))
        return out

    # -- meta ---------------------------------------------------------------

    def get_meta(self, key, default=None):
        row = self.con.execute("select v from meta where k=?", (key,)).fetchone()
        return row[0] if row else default

    def set_meta(self, key, value):
        self.con.execute(
            "insert into meta(k,v) values(?,?) "
            "on conflict(k) do update set v=excluded.v", (key, str(value)))
        self.con.commit()

    def ensure_model_tag(self, tag):
        """Drop every cached score if the model changed."""
        if self.get_meta("model_tag") != tag:
            self.con.execute("delete from pred")
            self.set_meta("model_tag", tag)
            return True
        return False

    # -- reads --------------------------------------------------------------

    def scores(self, cids=None):
        if cids is None:
            rows = self.con.execute("select cid, score from pred")
        else:
            out = {}
            cids = list(cids)
            for i in range(0, len(cids), 900):
                chunk = cids[i:i + 900]
                q = ("select cid, score from pred where cid in (%s)"
                     % ",".join("?" * len(chunk)))
                out.update(dict(self.con.execute(q, chunk)))
            return out
        return dict(rows)

    def score(self, cid):
        row = self.con.execute(
            "select score from pred where cid=?", (cid,)).fetchone()
        return row[0] if row else None

    def score_and_flags(self, cid):
        row = self.con.execute(
            "select score, flags from pred where cid=?", (cid,)).fetchone()
        return (row[0], row[1]) if row else (None, 0)

    def linear_score_and_flags(self, cid):
        row = self.con.execute(
            "select score_lin, flags from pred where cid=?", (cid,)).fetchone()
        return (row[0], row[1]) if row else (None, 0)

    def linear_scores(self, cids):
        out = {}
        cids = list(cids)
        for i in range(0, len(cids), 900):
            chunk = cids[i:i + 900]
            q = ("select cid, score_lin from pred where cid in (%s)"
                 % ",".join("?" * len(chunk)))
            for cid, v in self.con.execute(q, chunk):
                if v is not None:
                    out[cid] = v
        return out

    def entry(self, cid):
        row = self.con.execute(
            "select score, n_rev, last_ts, day, hidden, state, flags, "
            "score_lin from pred where cid=?", (cid,)).fetchone()
        if not row:
            return None
        (score, n_rev, last_ts, day, hidden, state, flags,
         score_lin) = row
        return dict(score=score, score_lin=score_lin, n_rev=n_rev,
                    last_ts=last_ts, day=day, flags=flags,
                    hidden=json.loads(hidden) if hidden else None,
                    state=json.loads(state) if state else None)

    def all_entries(self):
        out = {}
        for cid, n_rev, last_ts, day in self.con.execute(
                "select cid, n_rev, last_ts, day from pred"):
            out[cid] = (n_rev, last_ts, day)
        return out

    def count(self):
        return self.con.execute("select count(*) from pred").fetchone()[0]

    # -- writes -------------------------------------------------------------

    def put_many(self, rows):
        """``rows`` is an iterable of (cid, score, n_rev, last_ts, day, hidden,
        state, flags, score_lin); hidden/state are lists or None."""
        now = int(time.time())
        self.con.executemany(
            "insert into pred(cid,score,n_rev,last_ts,day,hidden,state,flags,"
            "score_lin,updated) values(?,?,?,?,?,?,?,?,?,?) "
            "on conflict(cid) do update set score=excluded.score, "
            "n_rev=excluded.n_rev, last_ts=excluded.last_ts, day=excluded.day, "
            "hidden=excluded.hidden, state=excluded.state, "
            "flags=excluded.flags, score_lin=excluded.score_lin, "
            "updated=excluded.updated",
            [(cid, score, n_rev, last_ts, day,
              json.dumps(hidden) if hidden is not None else None,
              json.dumps(state) if state is not None else None, flags,
              score_lin, now)
             for (cid, score, n_rev, last_ts, day, hidden, state, flags,
                  score_lin) in rows])
        self.con.commit()

    def drop(self, cids):
        self.con.executemany("delete from pred where cid=?",
                             [(c,) for c in cids])
        self.con.commit()

    def clear(self):
        self.con.execute("delete from pred")
        self.con.execute("delete from nohist")
        self.con.commit()

    def close(self):
        """Close every thread's connection."""
        with self._conns_lock:
            conns, self._conns = self._conns, []
        for con in conns:
            try:
                con.close()
            except Exception:
                pass
        self._local = threading.local()
