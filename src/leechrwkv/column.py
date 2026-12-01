"""The browser columns.

``Leech_Score``
    a 27-parameter log-linear GLM's expected count of Again answers over the
    next year, from the static features only

``RecentIFR`` / ``LifetimeIFR``
    the observed share of review days on which the first answer of the day
    was Again -- over the last ten such days, and over all of them. Not
    predictions: see ``ifr.py``.

``Leech_Neural`` -- the trained RWKV's count of the same, read off the full
review sequence -- is commented out throughout this module while RWKV is off.
Its key is kept so the column is stripped from a saved browser layout left
over from a build that had it.

The column bakes in no cut-off: you pick one by sorting.

Cell callbacks run synchronously on the UI thread, once per visible row, so
they do nothing but read a cached number. Anything missing shows a placeholder
and is filled in by the background refresh.

Sorting needs a detour. Anki passes the sort column to its Rust backend, which
only knows its own column keys and would reject these, so the columns are
declared sortable, the order is swapped out in ``browser_will_search``, and the
result ids are reordered from the cache in ``browser_did_search``.
"""

from __future__ import annotations

from anki.collection import BrowserColumns as Columns

from . import ifr as ifr_mod
from .cache import FLAG_RESET
from .schema import RATING_AGAIN, REAL_REVIEW_TYPES

NEURAL_KEY = "neural_leech"
NEURAL_LABEL = "Leech_Neural"
LINEAR_KEY = "log_leech"
# The column header. Not the model's name -- that is still the Poisson
# regression, and the training write-up calls it Leech_Regression -- but what
# the header has room to say and what the number actually is: a score.
LINEAR_LABEL = "Leech_Score"
AGE_KEY = "introduced_age"
AGE_LABEL = "Introduced_Age"
RECENT_IFR_KEY = "recent_ifr"
RECENT_IFR_LABEL = "RecentIFR"
LIFETIME_IFR_KEY = "lifetime_ifr"
LIFETIME_IFR_LABEL = "LifetimeIFR"

IFR_KEYS = (RECENT_IFR_KEY, LIFETIME_IFR_KEY)

PENDING = "…"      # the worker has not reached this card yet
NO_SCORE = "—"     # nothing to predict: the card has never been reviewed
UNRELIABLE_SUFFIX = "?"

_SHARED_TAIL = (
    "\n'...' means not scored yet - open that deck from "
    "Tools > Leech Manager (Saga) "
    "and it is scored in full.\n"
    "A trailing '?' means the number should not be trusted: that root deck "
    "scored at or below chance on held-out data (or could not be measured), "
    "or the card was reviewed and then reset to new, leaving its interval "
    "stale."
)

AGE_TOOLTIP = (
    "Days since this card's first real review - the same age LeechFinder's "
    "'Ignore cards less than N days since first review' setting filters "
    "on.\n"
    "Counts answers only: a manual revlog entry or a set-due-date is not a "
    "review, so a card reset and relearned last week reads as a week old "
    "rather than as years.\n"
    "A card showing 90 is exactly on the boundary of a 90-day filter: the "
    "filter keeps it, and anything below 90 it drops.\n"
    "'—' means never reviewed, so there is no age to show - and nothing for "
    "either model to read either.\n"
    "In notes mode: the oldest of the note's cards, which is when the note "
    "itself was first seen."
)

NEURAL_TOOLTIP = (
    "Trained RWKV forecast of how many times you will press AGAIN on this "
    "card over the next year, at your current study pattern.\n"
    "Reads the full review sequence. It is a rate at your current pattern, "
    "not a prophecy: if you study more or less, it moves." + _SHARED_TAIL
)

LINEAR_TOOLTIP = (
    "Same forecast from a 27-parameter log-linear regression on the summary "
    "features only - no review sequence.\n"
    "A simple second opinion: where the two columns disagree sharply, the "
    "sequence is saying something the aggregates miss." + _SHARED_TAIL
)

_IFR_TAIL = (
    "\nOnly the first answer of each day counts, so drilling a card until it "
    "sticks reads as one failed day rather than as one fail and three "
    "passes.\n"
    "'—' means never reviewed, so there is nothing to measure.\n"
    "In notes mode: the worst of the note's cards, since rates do not add."
)

RECENT_IFR_TOOLTIP = (
    "Of the last 10 days you saw this card, the share on which you failed it "
    "the first time it came up that day.\n"
    "A measurement rather than a forecast, and the recent one, so a card you "
    "used to fail and now know reads low. Fewer than 10 days of history "
    "falls back to the lifetime figure." + _IFR_TAIL
)

LIFETIME_IFR_TOOLTIP = (
    "The same share over every day this card has ever been reviewed.\n"
    "Slow to move once a card has a long history, so read it next to "
    "RecentIFR: higher than RecentIFR means the card is coming good." +
    _IFR_TAIL
)


# ---------------------------------------------------------------------------
# introduced age
# ---------------------------------------------------------------------------
#
# Read straight from the revlog rather than from the prediction cache: it is
# an observed fact about the card, not something a model produced, and a
# single-card lookup is a fraction of a millisecond on revlog's cid index.
# The memo is what makes it free on repaint, where the cell callback runs once
# per visible row on the UI thread.

_first_review = {}          # cid -> first real review in epoch ms, or None


def clear_age_cache():
    """Forget memoised revlog reads -- first-review times and the IFR days.

    Called when the collection closes or a review session ends: answering a
    card is the one thing that changes either of them.
    """
    _first_review.clear()
    ifr_mod.clear_cache()


def first_reviews(col, cids):
    """``cid -> first real review in epoch ms``, None where never answered.

    ``type`` 4 and 5 are a manual entry and a set-due-date, and ``ease`` 0
    goes with them; both conditions are applied, so a card carrying old rows
    of those but first answered yesterday reads as a day old. This is the
    same rule Anki's ``introduced:`` uses, so this column and LeechFinder's
    minimum-age filter cannot disagree.
    """
    want = [c for c in cids if c not in _first_review]
    for i in range(0, len(want), 900):       # SQLite variable limit
        chunk = want[i:i + 900]
        marks = ",".join("?" * len(chunk))
        found = dict(col.db.all(
            f"select cid, min(id) from revlog "
            f"where type in {tuple(REAL_REVIEW_TYPES)} "
            f"and ease between {RATING_AGAIN} and 4 "
            f"and cid in ({marks}) group by cid", *chunk))
        for cid in chunk:
            # Cache the misses too, or a deck of never-answered cards
            # re-queries on every repaint.
            _first_review[cid] = found.get(cid)
    return {c: _first_review.get(c) for c in cids}


def age_days(col, cid):
    """Whole days since ``cid``'s first real review, or None.

    Measured back from the scheduler's day rollover, like the filter, so a
    card reading exactly 90 is one a 90-day filter keeps and 89 is one it
    drops -- the column and the setting line up instead of being a day out.
    """
    first = first_reviews(col, [cid]).get(cid)
    if not first:
        return None
    try:
        day_cutoff = col.sched.day_cutoff
    except Exception:
        return None
    return max(0, int((day_cutoff - first / 1000.0) // 86400))


def register(predictor, get_config):
    """Install the columns and the shared hooks."""
    from aqt import gui_hooks

    # --- column definitions ------------------------------------------------

    def on_fetch_columns(columns):
        for key, label, tip in (
                # (NEURAL_KEY, NEURAL_LABEL, NEURAL_TOOLTIP),
                (LINEAR_KEY, LINEAR_LABEL, LINEAR_TOOLTIP),
                (RECENT_IFR_KEY, RECENT_IFR_LABEL, RECENT_IFR_TOOLTIP),
                (LIFETIME_IFR_KEY, LIFETIME_IFR_LABEL, LIFETIME_IFR_TOOLTIP),
                (AGE_KEY, AGE_LABEL, AGE_TOOLTIP)):
            col = Columns.Column()
            col.key = key
            col.cards_mode_label = label
            col.notes_mode_label = label
            # Ascending for age: the reason to sort by it is to find the
            # young cards, and those are the small numbers.
            order = (Columns.SORTING_ASCENDING if key == AGE_KEY
                     else Columns.SORTING_DESCENDING)
            col.sorting_cards = order
            col.sorting_notes = order
            col.uses_cell_font = False
            col.alignment = Columns.ALIGNMENT_CENTER
            col.cards_mode_tooltip = tip
            # The age and IFR columns state their own notes-mode rule in
            # their tooltips, because neither of them is a sum.
            col.notes_mode_tooltip = (
                tip if key in (AGE_KEY,) + IFR_KEYS
                else tip + "\nIn notes mode: the note's cards summed.")
            columns[key] = col

    # --- formatting --------------------------------------------------------

    def _is_rate(key):
        if key == LINEAR_KEY:
            lin = predictor.linear()
            return lin is None or lin.output_mode == "rate"
        # RWKV: the neural column read its mode off the sequence model.
        # return predictor.output_mode() == "rate"
        return True

    def _scale(key):
        """Horizon count -> displayed count."""
        if not get_config().get("annualise", True):
            return 1.0
        if key == LINEAR_KEY:
            lin = predictor.linear()
            if lin is not None:
                return float(lin.meta.get("annualise") or 1.0)
            return 1.0
        # RWKV: the neural column scaled by its own 180-day horizon.
        # return predictor.display_scale()
        return 1.0

    def format_score(key, score, unreliable=False, no_history=False):
        if score is None:
            return NO_SCORE if no_history else PENDING
        if _is_rate(key):
            value = score * _scale(key)
            # Whole numbers. A tenth of an expected Again answer is below
            # what the model can really resolve, and it made a column of
            # counts read like a measurement. Sorting is unaffected: it
            # orders on the cached value, so two cards both showing 22 still
            # come out in the right order.
            text = f"{value:,.0f}"
        elif get_config().get("show_as_percent", True):
            text = f"{100.0 * score:.0f}%"
        else:
            text = f"{score:.3f}"
        return text + UNRELIABLE_SUFFIX if unreliable else text

    def _is_unreliable(cid, flags=0):
        """True when a card's number should not be taken at face value."""
        if flags & FLAG_RESET:
            return True
        weak = predictor.unreliable_decks()
        if not weak:
            return False
        from aqt import mw

        return predictor.root_deck_of(mw.col, cid) in weak

    # --- cell rendering ----------------------------------------------------

    def _note_value(key, nid):
        """Aggregate a note's cards.

        Counts sum -- a note's total expected failure load is the
        interpretable quantity. Probabilities take the max instead, since a
        note is a leech if any one of its cards is and probabilities do not add.
        """
        from aqt import mw

        cids = mw.col.card_ids_of_note(nid)
        vals = []
        flags = 0
        for c in cids:
            # v, f = (predictor.cached_score_and_flags(c)
            #         if key == NEURAL_KEY
            #         else predictor.cached_linear_and_flags(c))
            v, f = predictor.cached_linear_and_flags(c)
            flags |= f
            if v is not None:
                vals.append(v)
        if not vals:
            return None, flags
        return (sum(vals) if _is_rate(key) else max(vals)), flags

    def _age_of(item, is_notes_mode):
        """Introduced age for a row, or None.

        A note takes the oldest of its cards: that is when the note itself
        was first put in front of you, and it is the figure the minimum-age
        filter would judge the note by.
        """
        from aqt import mw

        cids = (mw.col.card_ids_of_note(item) if is_notes_mode else [item])
        ages = [a for a in (age_days(mw.col, c) for c in cids)
                if a is not None]
        return max(ages) if ages else None

    def _age_cell(item, is_notes_mode):
        try:
            age = _age_of(item, is_notes_mode)
        except Exception:
            return ""
        return NO_SCORE if age is None else f"{age:,}"

    def _ifr_of(key, item, is_notes_mode):
        """Observed fail rate for a row, or None.

        A note takes its worst card: a note is a problem if any one of its
        cards is, and rates -- unlike counts -- do not add.
        """
        from aqt import mw

        fn = ifr_mod.recent if key == RECENT_IFR_KEY else ifr_mod.lifetime
        cids = (mw.col.card_ids_of_note(item) if is_notes_mode else [item])
        vals = [v for v in (fn(mw.col, c) for c in cids) if v is not None]
        return max(vals) if vals else None

    def _ifr_cell(key, item, is_notes_mode):
        try:
            rate = _ifr_of(key, item, is_notes_mode)
        except Exception:
            return ""
        return NO_SCORE if rate is None else f"{rate:.1f}%"

    def make_cell_filler():
        def on_fetch_row(item, is_notes_mode, row, active_columns):
            if AGE_KEY in active_columns:
                try:
                    idx = active_columns.index(AGE_KEY)
                    if idx < len(row.cells):
                        row.cells[idx].text = _age_cell(item, is_notes_mode)
                except Exception:
                    pass
            for key in IFR_KEYS:
                if key not in active_columns:
                    continue
                try:
                    idx = active_columns.index(key)
                    if idx < len(row.cells):
                        row.cells[idx].text = _ifr_cell(
                            key, item, is_notes_mode)
                except Exception:
                    pass
            # for key in (NEURAL_KEY, LINEAR_KEY):
            for key in (LINEAR_KEY,):
                if key not in active_columns:
                    continue
                try:
                    idx = active_columns.index(key)
                except ValueError:
                    continue
                if idx >= len(row.cells):
                    continue
                try:
                    no_history = False
                    if is_notes_mode:
                        score, flags = _note_value(key, item)
                        from aqt import mw

                        cids = mw.col.card_ids_of_note(item)
                        unreliable = bool(score is not None and cids
                                          and _is_unreliable(cids[0], flags))
                        # Only when *every* card of the note is unscorable;
                        # one reviewed sibling makes the note's number real.
                        no_history = bool(score is None and cids and all(
                            predictor.cached_no_history(c) for c in cids))
                    else:
                        # score, flags = (
                        #     predictor.cached_score_and_flags(item)
                        #     if key == NEURAL_KEY
                        #     else predictor.cached_linear_and_flags(item))
                        score, flags = predictor.cached_linear_and_flags(item)
                        unreliable = score is not None and _is_unreliable(
                            item, flags)
                        if score is None:
                            no_history = predictor.cached_no_history(item)
                except Exception:
                    score, unreliable, no_history = None, False, False
                row.cells[idx].text = format_score(key, score, unreliable,
                                                   no_history)
        return on_fetch_row

    # --- sorting -----------------------------------------------------------

    def on_will_search(ctx):
        order = getattr(ctx, "order", None)
        key = getattr(order, "key", None)
        # if key in (NEURAL_KEY, LINEAR_KEY, AGE_KEY):
        if key in (LINEAR_KEY, AGE_KEY) + IFR_KEYS:
            if ctx.addon_metadata is None:
                ctx.addon_metadata = {}
            ctx.addon_metadata["leech_sort"] = {
                "key": key, "reverse": bool(ctx.reverse)}
            # The backend cannot order by these keys; sort it ourselves after.
            ctx.order = False

    def on_did_search(ctx):
        meta = (ctx.addon_metadata or {}).get("leech_sort")
        if not meta or not ctx.ids:
            return
        from aqt import mw

        key = meta["key"]
        ids = list(ctx.ids)
        is_notes = False
        try:
            is_notes = ctx.browser.table.is_notes_mode()
        except Exception:
            pass

        if key == AGE_KEY:
            # Bulk, so a 3,000-row search is one chunked query rather than
            # 3,000 lookups; after this the cells repaint from the memo.
            if not is_notes:
                first_reviews(mw.col, ids)
            value_of = {i: _age_of(i, is_notes) for i in ids}
        elif key in IFR_KEYS:
            # Same deal: one chunked revlog pass for the whole result set,
            # then every row -- and every later repaint -- reads the memo.
            if not is_notes:
                ifr_mod.prefetch(mw.col, ids)
            value_of = {i: _ifr_of(key, i, is_notes) for i in ids}
        elif is_notes:
            value_of = {}
            for nid in ids:
                v, _f = _note_value(key, nid)
                value_of[nid] = v
        else:
            # value_of = (predictor.cached_scores(ids)
            #             if key == NEURAL_KEY
            #             else predictor.cached_linear_scores(ids))
            value_of = predictor.cached_linear_scores(ids)

        # Unscored rows sort to the bottom in *both* directions, rather than
        # ascending order implying they are the safest cards.
        reverse = meta.get("reverse", True)

        def sort_key(i):
            v = value_of.get(i)
            if v is None:
                return (1, 0.0)
            return (0, -v if reverse else v)

        ids.sort(key=sort_key)
        ctx.ids = ids

    gui_hooks.browser_did_fetch_columns.append(on_fetch_columns)
    gui_hooks.browser_did_fetch_row.append(make_cell_filler())
    gui_hooks.browser_will_search.append(on_will_search)
    gui_hooks.browser_did_search.append(on_did_search)


# ---------------------------------------------------------------------------
# activation
# ---------------------------------------------------------------------------
#
# Declaring a column (above) only makes it *available* in the browser's
# right-click header menu. Whether it is shown is Anki's own saved setting,
# per collection, in `activeCols` / `activeNoteCols`. The add-on leaves that
# alone except when the user comes in through LeechFinder, which is the one
# moment we know they want these numbers on screen.

# The prediction columns, one of which the Detection method picks. Only the
# regression column exists while RWKV is off.
# LEECH_KEYS = (NEURAL_KEY, LINEAR_KEY)
LEECH_KEYS = (LINEAR_KEY,)
# Everything this add-on owns, the retired neural key included: activating
# strips all of these before putting the wanted ones back, which is what takes
# Leech_Neural off a layout saved by a build that still had it.
# KEYS = LEECH_KEYS + (AGE_KEY,)
KEYS = (NEURAL_KEY,) + LEECH_KEYS + IFR_KEYS + (AGE_KEY,)
# What LeechFinder switches on: the forecast, what actually happened, then the
# age that says how much history those two had to go on. All four, because the
# four are read together -- a forecast with no measured IFR beside it is the
# one number the README tells you not to trust on its own.
def keys_for(method_key):
    """``DEFAULT_KEYS`` with ``method_key`` as the forecast column.

    The deck drilldown knows which method is selected and nothing else about
    the layout, so it asks here rather than assembling the tuple itself; that
    is what keeps it from quietly dropping a column, as it did when it passed
    just the method and the age.
    """
    return (method_key,) + IFR_KEYS + (AGE_KEY,)


# DEFAULT_KEYS = keys_for(NEURAL_KEY)
DEFAULT_KEYS = keys_for(LINEAR_KEY)


def is_active(browser):
    """True when a prediction column is showing in this browser's mode.

    Only the prediction columns count -- just Leech_Score while RWKV is
    off. The age column reads straight from the revlog and needs no scoring,
    so it alone is not a reason to start a refresh.
    """
    try:
        model = browser.table._model
        return any(model.active_column_index(k) is not None
                   for k in LEECH_KEYS)
    except Exception:
        return False


# Anki's own Sort Field column. It is what identifies the card to a human, so
# it stays in front of this add-on's numbers rather than being pushed right of
# them -- a table of scores with no card text beside them reads as nothing.
SORT_FIELD_KEY = "noteFld"


def front_order(rest, keys):
    """``(ordered, block_at)``: Sort Field, then ``keys``, then ``rest``.

    ``rest`` is the layout with this add-on's own columns already stripped
    out. Sort Field is pulled to the very front if the layout has it at all,
    and the add-on's block goes straight after it, so the drilldown opens on
    the same five leading columns however the user has since dragged the
    table about. Everything else keeps its order, just further right.

    Without a Sort Field column -- it can be switched off -- the block simply
    leads. ``block_at`` is where it starts, which the header's visual order
    needs separately from the logical list.
    """
    lead = [SORT_FIELD_KEY] if SORT_FIELD_KEY in rest else []
    tail = [c for c in rest if c not in lead]
    return lead + list(keys) + tail, len(lead)


def activate(browser, position=None, keys=DEFAULT_KEYS):
    """Show ``keys`` in ``browser``, leading the table, if not already there.

    ``position`` overrides the placement with a plain index into the columns
    this add-on does not own; the default follows ``front_order``.

    Any of this add-on's columns not named in ``keys`` is taken off: the
    Detection method setting picks one ranking, and leaving the other on
    screen would invite reading them as two opinions to average.

    Anki keeps column order in two places: the logical list in the
    collection's browser config, and the header's own visual order, saved per
    profile by ``saveHeader``. A user who has dragged columns around has the
    two disagreeing, and ``toggle_column`` alone appends to the logical list,
    so the new column shows up last either way. Both are set here.
    """
    try:
        table = browser.table
        model = table._model
        state = table._state
    except Exception:
        return False

    try:
        is_notes = bool(table.is_notes_mode())
    except Exception:
        is_notes = False

    keys = tuple(keys)
    current = list(state.active_columns)
    # Strips every key this add-on owns, so the ones not in `keys` come off.
    rest = [c for c in current if c not in KEYS]
    if position is None:
        want, pos = front_order(rest, keys)
        # Sort Field moved too, so the header has to be told about it as well.
        block = want[:pos] + list(keys)
        block_at = 0
    else:
        pos = max(0, min(position, len(rest)))
        want = rest[:pos] + list(keys) + rest[pos:]
        block, block_at = list(keys), pos
    if want == current:
        return False

    model.begin_reset()
    try:
        # active_columns returns the live list, so splice in place: the state
        # object and the model both hold this exact list.
        state.active_columns[:] = want
        col = browser.col if hasattr(browser, "col") else browser.mw.col
        if is_notes:
            col.set_browser_note_columns(want)
        else:
            col.set_browser_card_columns(want)
    finally:
        model.end_reset()

    # Now the header's visual order, which the logical list does not control.
    try:
        hh = table._horizontal_header()
        for offset, key in enumerate(block):
            logical = model.active_column_index(key)
            if logical is None:
                continue
            visual = hh.visualIndex(logical)
            target = block_at + offset
            if visual != -1 and visual != target:
                hh.moveSection(visual, target)
    except Exception:
        pass

    for fn in ("_set_column_sizes", "_set_sort_indicator"):
        try:
            getattr(table, fn)()
        except Exception:
            pass
    return True


def clear_saved(col):
    """Drop both columns from the collection's saved browser layout.

    Run once on upgrade so the columns are off by default: a column that
    appears unbidden costs every browser row a cache lookup, and the add-on's
    entry point is now LeechFinder rather than the column itself.
    """
    removed = False
    for load, save in (
            (col.load_browser_card_columns, col.set_browser_card_columns),
            (col.load_browser_note_columns, col.set_browser_note_columns)):
        try:
            cols = list(load())
        except Exception:
            continue
        keep = [c for c in cols if c not in KEYS]
        # Anki refuses an empty column list; it should be impossible to strip
        # the layout bare here, but do not be the add-on that proves otherwise.
        if len(keep) != len(cols) and keep:
            try:
                save(keep)
                removed = True
            except Exception:
                pass
    return removed
