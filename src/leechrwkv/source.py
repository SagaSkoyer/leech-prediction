"""Loading cards + review history out of a collection.

Two adapters are provided so that the training scripts and the add-on read the
collection through exactly the same code path:

* :func:`load_from_sqlite` -- opens a ``collection.anki2`` file directly. Used
  by training, against a *copy* of the collection.
* :func:`load_from_anki_col` -- uses a live ``anki.collection.Collection``.
  Used inside the add-on.

Both return a :class:`Snapshot`.
"""

from __future__ import annotations

import collections

from .schema import REAL_REVIEW_TYPES, Review, ivl_to_days, root_deck_name


class Snapshot:
    """Everything the model needs about a collection, as plain Python objects."""

    def __init__(self, crt, cards, reviews, deck_names, root_of_card,
                 retention_of_card, note_of_card):
        self.crt = crt                          # collection creation epoch
        self.cards = cards                      # cid -> dict of card columns
        self.reviews = reviews                  # cid -> [Review] (time-ordered)
        self.deck_names = deck_names            # did -> full name
        self.root_of_card = root_of_card        # cid -> root deck name
        self.retention_of_card = retention_of_card   # cid -> desired retention
        self.note_of_card = note_of_card        # cid -> nid

        self.cards_by_root = collections.defaultdict(list)
        for cid, root in root_of_card.items():
            self.cards_by_root[root].append(cid)

        self.cards_of_note = collections.defaultdict(list)
        for cid, nid in note_of_card.items():
            self.cards_of_note[nid].append(cid)

        # root deck -> stable index, for the learned deck embedding. Sorted so
        # the mapping is reproducible between training and inference.
        self.root_decks = sorted(self.cards_by_root.keys())
        self.root_index = {r: i for i, r in enumerate(self.root_decks)}

    def reviewed_cards(self):
        return [cid for cid, rs in self.reviews.items() if rs]

    def summary(self):
        n_rev = sum(len(v) for v in self.reviews.values())
        return (f"{len(self.cards)} cards, {len(self.reviewed_cards())} reviewed, "
                f"{n_rev} real reviews, {len(self.root_decks)} root decks")


_CARD_COLS = "id, nid, did, odid, type, queue, ivl, factor, reps, lapses, due, data"

_REVLOG_SQL = (
    "select cid, id, ease, type, ivl, lastIvl, factor, time from revlog "
    "where ease > 0 and type in ({}) order by id"
).format(",".join(str(t) for t in REAL_REVIEW_TYPES))


def _build(crt, card_rows, revlog_rows, deck_names, retention_by_deck):
    cards = {}
    root_of_card = {}
    note_of_card = {}
    retention_of_card = {}
    for row in card_rows:
        (cid, nid, did, odid, ctype, queue, ivl, factor, reps, lapses, due,
         data) = row
        eff_did = odid or did
        full = deck_names.get(eff_did)
        if full is None:
            # Card points at a deck that no longer exists; skip it rather than
            # inventing a root deck for it.
            continue
        cards[cid] = dict(nid=nid, did=eff_did, type=ctype, queue=queue,
                          ivl=ivl, factor=factor, reps=reps, lapses=lapses,
                          due=due, data=data)
        root_of_card[cid] = root_deck_name(full)
        note_of_card[cid] = nid
        retention_of_card[cid] = retention_by_deck.get(eff_did, 0.9)

    reviews = collections.defaultdict(list)
    for cid, rid, ease, rtype, ivl, last_ivl, factor, taken in revlog_rows:
        if cid not in cards:
            continue
        reviews[cid].append(Review(
            ts=rid // 1000,
            rating=int(ease),
            rtype=int(rtype),
            ivl=ivl_to_days(ivl),
            last_ivl=ivl_to_days(last_ivl),
            factor=int(factor or 0),
            taken=max(0.0, (taken or 0) / 1000.0),
        ))
    return Snapshot(crt, cards, dict(reviews), deck_names, root_of_card,
                    retention_of_card, note_of_card)


def load_from_sqlite(path, retention=None):
    """Read a collection file directly. Opens read-only.

    ``retention`` maps deck id -> desired retention. Pass it whenever the
    numbers matter: deck options live in a protobuf blob that plain sqlite
    cannot read, and the fallback is a flat 0.9 for every deck. Training reads
    the real values via ``training/export_deck_meta.py``, so a test harness
    that omits them feeds the model a feature ~7 standard deviations out of
    distribution and gets nonsense back -- which is exactly what happened.
    """
    import sqlite3

    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
    # Anki registers this collation in its own backend; plain sqlite3 needs it
    # declared before any query touches an indexed TEXT column.
    con.create_collation(
        "unicase",
        lambda a, b: (a.lower() > b.lower()) - (a.lower() < b.lower()),
    )
    cur = con.cursor()
    crt = cur.execute("select crt from col").fetchone()[0]
    deck_names = dict(cur.execute("select id, name from decks"))
    card_rows = list(cur.execute(f"select {_CARD_COLS} from cards"))
    revlog_rows = list(cur.execute(_REVLOG_SQL))
    con.close()
    return _build(crt, card_rows, revlog_rows, deck_names, retention or {})


def load_from_anki_col(col):
    """Read a live collection through the anki library."""
    crt = col.crt
    deck_names = {d.id: d.name.replace("::", "\x1f")
                  for d in col.decks.all_names_and_ids()}
    retention_by_deck = {}
    for did in deck_names:
        try:
            conf = col.decks.config_dict_for_deck_id(did)
            retention_by_deck[did] = float(conf.get("desiredRetention") or 0.9)
        except Exception:
            retention_by_deck[did] = 0.9
    card_rows = col.db.all(f"select {_CARD_COLS} from cards")
    revlog_rows = col.db.all(_REVLOG_SQL)
    return _build(crt, card_rows, revlog_rows, deck_names, retention_by_deck)


def retention_from_anki_copy(path):
    """Read per-deck desired retention from a collection copy via the anki lib.

    Only used by training, where the ``anki`` package is importable but we do
    not want to open the user's live collection.
    """
    from anki.collection import Collection

    col = Collection(path)
    try:
        out = {}
        for d in col.decks.all_names_and_ids():
            try:
                conf = col.decks.config_dict_for_deck_id(d.id)
                out[d.id] = float(conf.get("desiredRetention") or 0.9)
            except Exception:
                out[d.id] = 0.9
        return out
    finally:
        col.close()
