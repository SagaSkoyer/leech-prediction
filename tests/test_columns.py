"""Drive the browser columns with Anki stubbed out.

The arithmetic is covered by test_ifr.py. What this covers is the wiring, the
part that otherwise only fails once the add-on is loaded in Anki: that the
two new columns get registered, that their cells render, that sorting goes
through the add-on's own detour rather than to the backend, and that cards
with no reviews sort to the bottom whichever way round you click.

Run: ``python tests/test_columns.py``.
"""

from __future__ import annotations

import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, HERE)

from test_ifr import AGAIN, GOOD, FakeCol, _ms                   # noqa: E402


# --- the smallest Anki that column.py will accept -------------------------

class FakeBrowserColumns:
    SORTING_NONE = 0
    SORTING_ASCENDING = 1
    SORTING_DESCENDING = 2
    ALIGNMENT_START = 0
    ALIGNMENT_CENTER = 1

    class Column:
        pass


class Hook:
    def __init__(self):
        self.fns = []

    def append(self, fn):
        self.fns.append(fn)

    def one(self):
        assert len(self.fns) == 1, f"expected 1 callback, got {len(self.fns)}"
        return self.fns[0]


class FakeHooks:
    def __init__(self):
        for name in ("browser_did_fetch_columns", "browser_did_fetch_row",
                     "browser_will_search", "browser_did_search"):
            setattr(self, name, Hook())


class Cell:
    def __init__(self):
        self.text = ""


class Row:
    def __init__(self, n):
        self.cells = [Cell() for _ in range(n)]


class Ctx:
    """Stands in for Anki's SearchContext."""

    def __init__(self, key, reverse=False, ids=()):
        self.order = types.SimpleNamespace(key=key, reverse=reverse)
        self.reverse = reverse
        self.addon_metadata = None
        self.ids = list(ids)
        self.browser = None


class StubPredictor:
    """Enough of Predictor for the forecast column to stay out of the way."""

    def linear(self):
        return None

    def unreliable_decks(self):
        return set()

    def root_deck_of(self, col, cid):
        return "Deck"

    def cached_linear_and_flags(self, cid):
        return None, 0

    def cached_no_history(self, cid):
        return True

    def cached_linear_scores(self, ids):
        return {}


def install_stubs(col):
    anki = types.ModuleType("anki")
    anki_collection = types.ModuleType("anki.collection")
    anki_collection.BrowserColumns = FakeBrowserColumns
    anki.collection = anki_collection

    hooks = FakeHooks()
    aqt = types.ModuleType("aqt")
    aqt.gui_hooks = hooks
    aqt.mw = types.SimpleNamespace(col=col)

    sys.modules["anki"] = anki
    sys.modules["anki.collection"] = anki_collection
    sys.modules["aqt"] = aqt
    return hooks


def check(label, got, want):
    if got != want:
        raise AssertionError(f"{label}: got {got!r}, wanted {want!r}")
    print(f"  ok  {label}")


def main():
    # cid 1: failed 3 of its last 10 days, 6 of 20 overall.
    # cid 2: failed every one of its 12 days.
    # cid 3: never reviewed.
    rows = []
    for n in range(20, 10, -1):
        rows.append((_ms(n), 1, AGAIN if n in (20, 19, 18) else GOOD))
    for n in range(10, 0, -1):
        rows.append((_ms(n) + 1, 1, AGAIN if n in (9, 5, 2) else GOOD))
    for n in range(12, 0, -1):
        rows.append((_ms(n) + 2, 2, AGAIN))
    col = FakeCol(rows)
    col.card_ids_of_note = lambda nid: [nid]
    # Anki's day_cutoff is the next rollover, 4am tomorrow by default.
    col.sched = types.SimpleNamespace(day_cutoff=_ms(-1, hour=4) / 1000)

    hooks = install_stubs(col)
    from leechrwkv import column as column_mod
    column_mod.clear_age_cache()
    column_mod.register(StubPredictor(), lambda: {})

    # --- registration ----------------------------------------------------
    columns = {}
    hooks.browser_did_fetch_columns.one()(columns)
    check("RecentIFR is registered", columns["recent_ifr"].cards_mode_label,
          "RecentIFR")
    check("LifetimeIFR is registered",
          columns["lifetime_ifr"].cards_mode_label, "LifetimeIFR")
    check("the forecast column is still there",
          columns["log_leech"].cards_mode_label, "Leech_Score")
    check("RecentIFR sorts worst-first by default",
          columns["recent_ifr"].sorting_cards,
          FakeBrowserColumns.SORTING_DESCENDING)
    check("and has a tooltip",
          bool(columns["recent_ifr"].cards_mode_tooltip.strip()), True)
    check("both IFR columns are offered in notes mode",
          [columns[k].notes_mode_label for k in
           ("recent_ifr", "lifetime_ifr")], ["RecentIFR", "LifetimeIFR"])
    check("LeechFinder switches all four on", column_mod.DEFAULT_KEYS,
          ("log_leech", "recent_ifr", "lifetime_ifr", "introduced_age"))
    # The deck drilldown builds its own key list from the selected method, so
    # it is the one that can drop a column while DEFAULT_KEYS still looks
    # right. It went out once with only the forecast and the age.
    check("the drilldown asks for all four too",
          column_mod.keys_for("log_leech"), column_mod.DEFAULT_KEYS)
    check("and keeps both IFR columns whichever method is picked",
          [k for k in column_mod.keys_for("neural_leech")
           if k in column_mod.IFR_KEYS], list(column_mod.IFR_KEYS))

    # --- where they land -------------------------------------------------
    # Sort Field, then the four, then everything else: the drilldown opens on
    # that layout however the user has dragged the table about since.
    four = list(column_mod.DEFAULT_KEYS)
    order, at = column_mod.front_order(["noteFld", "cardDue", "deck"], four)
    check("Sort Field leads, then the four, then the rest",
          order, ["noteFld"] + four + ["cardDue", "deck"])
    check("and the block starts after Sort Field", at, 1)

    order, at = column_mod.front_order(["cardDue", "noteFld", "deck"], four)
    check("Sort Field is pulled to the front from wherever it sat",
          order, ["noteFld"] + four + ["cardDue", "deck"])

    order, at = column_mod.front_order(["cardDue", "deck"], four)
    check("with no Sort Field column the four simply lead",
          order, four + ["cardDue", "deck"])
    check("and the block starts at 0", at, 0)

    # --- cells -----------------------------------------------------------
    fetch_row = hooks.browser_did_fetch_row.one()
    active = ["recent_ifr", "lifetime_ifr", "introduced_age"]

    row = Row(3)
    fetch_row(1, False, row, active)
    check("card 1 RecentIFR", row.cells[0].text, "30.0%")
    check("card 1 LifetimeIFR", row.cells[1].text, "30.0%")
    check("card 1 age", row.cells[2].text, "20")

    row = Row(3)
    fetch_row(2, False, row, active)
    check("card 2 RecentIFR", row.cells[0].text, "100.0%")
    check("card 2 LifetimeIFR", row.cells[1].text, "100.0%")

    row = Row(3)
    fetch_row(3, False, row, active)
    check("an unreviewed card shows a dash", row.cells[0].text, "—")
    check("and so does its age", row.cells[2].text, "—")

    # A row that does not carry our columns must come back untouched.
    row = Row(2)
    fetch_row(1, False, row, ["noteFld", "cardDue"])
    check("other columns are left alone",
          [c.text for c in row.cells], ["", ""])

    # Notes mode takes the worst card of the note.
    col.card_ids_of_note = lambda nid: [1, 2]
    row = Row(3)
    fetch_row(99, True, row, active)
    check("a note takes its worst card", row.cells[0].text, "100.0%")
    col.card_ids_of_note = lambda nid: [nid]

    # --- sorting ---------------------------------------------------------
    will_search = hooks.browser_will_search.one()
    did_search = hooks.browser_did_search.one()

    # ``reverse`` is Anki's sort_backwards: true means descending, which is
    # how these columns come up on a first click.
    ctx = Ctx("recent_ifr", reverse=True, ids=[3, 1, 2])
    will_search(ctx)
    check("the backend is told not to sort", ctx.order, False)
    check("the key is handed on", ctx.addon_metadata["leech_sort"]["key"],
          "recent_ifr")
    did_search(ctx)
    check("worst first, unreviewed last", ctx.ids, [2, 1, 3])

    ctx = Ctx("recent_ifr", reverse=False, ids=[3, 1, 2])
    will_search(ctx)
    did_search(ctx)
    check("best first the other way, unreviewed still last", ctx.ids,
          [1, 2, 3])

    ctx = Ctx("lifetime_ifr", reverse=True, ids=[1, 2, 3])
    will_search(ctx)
    did_search(ctx)
    check("LifetimeIFR sorts too", ctx.ids, [2, 1, 3])

    # A column we do not own is left for the backend.
    ctx = Ctx("noteFld", ids=[1, 2])
    will_search(ctx)
    check("someone else's column is not hijacked",
          getattr(ctx.order, "key", None), "noteFld")
    check("and no metadata is planted", ctx.addon_metadata, None)

    print("\nall column wiring checks passed")


if __name__ == "__main__":
    main()
