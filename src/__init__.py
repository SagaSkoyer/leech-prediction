"""Anki Leech Manager (Saga) -- what each card is costing you, and what it is
about to cost you, as browser columns.

The forecast, per card: how many times will I press Again on this card over
the next year, at the current study pattern? Leech_Regression is a
27-parameter log-linear regression on summary features only.

Alongside it, the record: RecentIFR and LifetimeIFR, the share of days you
failed the card the first time you saw it that day, over the last ten such
days and over all of them. Those are measured, not predicted, and are ported
from the Better Leech Management add-on (AnkiWeb 929264386). See
``leechrwkv/ifr.py``.

The RWKV path -- the Leech_Neural column, which read each card's full review
sequence through a sequence model -- is commented out throughout this build:
scoring is statistical analysis only. The RWKV modules themselves are left in
place and simply never imported.

Failures rather than total reviews, deliberately. Ranking by reviews puts
young cards on short intervals at the top simply because they come round
often; ranking by failures puts the cards you keep getting wrong at the top,
which is what a leech is.

Entry point: Tools > Leech Manager (Saga). The columns are off until the
user picks a deck there, so a browser opened for anything else pays nothing
for them.

Scoring never happens on the UI thread. The browser column reads a cache in
``user_files/cache.db``; a background job keeps that cache current.
"""

from __future__ import annotations

import os
import traceback

from aqt import gui_hooks, mw
from aqt.qt import QAction, qconnect
from aqt.utils import showInfo, showWarning, tooltip

from .leechrwkv import column as column_mod
from .leechrwkv import ui as ui_mod
from .leechrwkv.predictor import Predictor

ADDON_DIR = os.path.dirname(os.path.abspath(__file__))
USER_FILES = os.path.join(ADDON_DIR, "user_files")
MODEL_PATH = os.path.join(USER_FILES, "model.json")
LINEAR_PATH = os.path.join(USER_FILES, "linear.json")
CACHE_PATH = os.path.join(USER_FILES, "cache.db")

# What the Tools menu entry reads. The dialog it opens is still LeechFinder;
# this is the add-on's own name, which is what someone scanning a long Tools
# menu for the thing they installed is actually looking for.
MENU_LABEL = "Leech Manager (Saga)"

DEFAULT_CONFIG = {
    "auto_refresh_on_browser_open": True,
    # Set once the saved browser layout has had the columns stripped out of
    # it, so an upgrade from a version that left them on lands on the new
    # default without clearing them again every profile open.
    "columns_cleared": False,
    "show_as_percent": True,
    # Count models are fitted on a 180-day horizon but displayed per year.
    "annualise": True,
    "refresh_after_review_session": True,
    # LeechFinder's two settings, remembered between openings.
    # "neural" or "regression": which model's ranking the browser column and
    # the Analyze table use. One at a time, by design. Only "regression" is
    # offered while RWKV is off; "neural" from an older config falls back.
    # "method": "neural",
    "method": "regression",
    # Share of each deck you are willing to have suspended, as typed. Blank
    # means no target and an empty Cards to Suspend column. Defaults to 10%:
    # a figure worth seeing on first open, and well short of the 20% that
    # counts as an aggressive prune.
    "target_suspend_pct": ui_mod.DEFAULT_TARGET_PCT,
    # Drop cards whose first real review is newer than this many days, as
    # typed. Blank keeps every card. A card with only a few answers has no
    # track record to judge and scores badly just for being new, so the
    # default drops the first 30 days rather than ranking them.
    "min_age_days": ui_mod.DEFAULT_MIN_AGE_DAYS,
}

# MODEL_PATH is still passed and still ignored: it is the RWKV model file,
# and with RWKV off the Predictor reads only the linear one.
_predictor = Predictor(MODEL_PATH, CACHE_PATH,
                       linear_path=LINEAR_PATH)
_refreshing = False
# A deck-scoped refresh that arrived while another was running, to be started
# as soon as that one ends. One slot: only the latest deck the user clicked is
# worth scoring, and a queue of stale deck clicks is not.
_pending = None


def get_config():
    cfg = dict(DEFAULT_CONFIG)
    try:
        user = mw.addonManager.getConfig(__name__) or {}
        cfg.update(user)
    except Exception:
        pass
    return cfg


# ---------------------------------------------------------------------------
# background refresh
# ---------------------------------------------------------------------------

AUTO_REFRESH_LIMIT = 600


def _run_refresh(rebuild=False, quiet=False, on_done=None, limit=None,
                 show_progress=True, search=None, label=None):
    """Refresh the cache on a background thread.

    ``quiet``/``show_progress`` are separate: the automatic refresh on browser
    open wants neither tooltips nor a progress dialog in the way, while the
    menu actions want both.

    ``search`` scopes the work to the cards it matches, resolved on the worker
    thread. LeechFinder passes the deck the user clicked, so that deck gets
    covered instead of an arbitrary slice of the collection.
    """
    global _refreshing, _pending
    if _refreshing:
        # A scoped request is the user clicking a deck, and must not be lost:
        # dropping it leaves that deck unscored with nothing saying so, and
        # Analyze waits forever for an on_done that never comes. Hold it and
        # run it when the current pass finishes.
        if search is not None:
            _pending = dict(quiet=quiet, on_done=on_done, limit=limit,
                            show_progress=show_progress, search=search,
                            label=label)
            return
        if not quiet:
            tooltip("Leech Manager: a refresh is already running")
        return
    if not _predictor.available:
        if not quiet:
            showWarning(
                "Leech Manager: no trained model found.\n\n"
                f"Expected a regression model at:\n{LINEAR_PATH}\n\n"
                "See training/README.md for how to train one.")
        return

    from aqt.operations import QueryOp

    def op(col):
        def progress(done, total):
            if show_progress:
                mw.taskman.run_on_main(
                    lambda: mw.progress.update(
                        label=f"Scoring cards… {done}/{total}",
                        value=done, max=max(1, total)))

        def should_cancel():
            return show_progress and mw.progress.want_cancel()

        if rebuild:
            return _predictor.rebuild(col, progress=progress,
                                      should_cancel=should_cancel)
        only = None
        if search is not None:
            only = set(col.find_cards(search))
        return _predictor.refresh(col, progress=progress,
                                  should_cancel=should_cancel, limit=limit,
                                  only=only)

    def success(result):
        global _refreshing
        _refreshing = False
        done, total = result
        where = f" in {label}" if label else ""
        if not quiet:
            if total == 0:
                tooltip(f"LeechFinder: predictions{where} already up to date")
            elif done < total:
                # Only reachable by cancelling the progress popup; clicking
                # the deck again picks up where this left off.
                tooltip(f"LeechFinder: cancelled after {done} of {total} "
                        f"cards{where} — click the deck again to finish")
            else:
                tooltip(f"LeechFinder: scored {done} cards{where}")
        elif total > done:
            # Quiet run hit its cap; say so once rather than leaving the user
            # wondering why some rows still show a placeholder. Only the
            # columns-on-by-hand path gets here -- coming in through
            # LeechFinder scores the clicked deck in full, uncapped.
            tooltip(f"Leech Manager: {total - done} cards still unscored — "
                    f"Tools → {MENU_LABEL}, then click the deck to score it")
        _refresh_open_browsers()
        if on_done is not None:
            on_done(result)
        _run_pending()

    def failure(exc):
        global _refreshing
        _refreshing = False
        showWarning("Leech Manager refresh failed:\n\n"
                    + "".join(traceback.format_exception_only(type(exc), exc)))
        _run_pending()

    _refreshing = True
    q = QueryOp(parent=mw, op=op, success=success).failure(failure)
    if show_progress:
        q = q.with_progress("Leech Manager: updating predictions…")
    q.run_in_background()


def _run_pending():
    """Start the deck-scoped refresh that was held back, if there is one."""
    global _pending
    held, _pending = _pending, None
    if held is not None:
        _run_refresh(rebuild=False, **held)


def _refresh_open_browsers():
    """Make any open browser re-read the cache for its visible rows.

    ``mark_cache_stale`` drops the browser's own row cache so the cells are
    re-fetched; ``redraw_cells`` then repaints what is on screen. Calling
    ``op_executed`` instead would need a real OpChanges object.
    """
    try:
        from aqt.browser import Browser

        for widget in mw.app.topLevelWidgets():
            if isinstance(widget, Browser):
                try:
                    widget.table._model.mark_cache_stale()
                except Exception:
                    pass
                widget.table.redraw_cells()
    except Exception:
        # Redrawing is a nicety; never let it break the refresh.
        pass


# ---------------------------------------------------------------------------
# menu
# ---------------------------------------------------------------------------

def _set_config(key, value):
    """Persist one LeechFinder setting."""
    try:
        cfg = mw.addonManager.getConfig(__name__) or {}
        cfg[key] = value
        mw.addonManager.writeConfig(__name__, cfg)
    except Exception:
        pass


def _actions():
    """Callbacks LeechFinder drives. Built fresh so a reopen gets live ones."""
    return {
        # The dialog's own settings live in the add-on config, so the
        # detection method and suspension target survive closing it.
        "get_config": get_config,
        "set_config": _set_config,
        # Clicking a deck under Find Leeches: score exactly the rows it just
        # opened, with a visible cancellable progress bar and no cap. A first
        # pass over a few hundred cards takes tens of seconds, and watching it
        # finish beats a screenful of placeholders with no explanation.
        # on_done is how LeechFinder gets the browser back in front once the
        # progress popup has closed.
        "refresh_deck": lambda search, name, on_done=None: _run_refresh(
            rebuild=False, search=search, label=name, show_progress=True,
            on_done=on_done),
        # Same, but Analyze needs the deck scored before it can rank, and
        # fills its own table in from on_done. The window stays open
        # throughout; only the progress popup appears over it.
        "score_deck": lambda search, name, on_done: _run_refresh(
            rebuild=False, search=search, label=name, show_progress=True,
            on_done=on_done),
    }


def _show_leechfinder(tab=0, analyze_deck=None):
    ui_mod.show(mw, _predictor, _actions(), tab=tab,
                analyze_deck=analyze_deck)


_menu_action = None


def _build_menu():
    """Add the Tools entry, once.

    ``profile_did_open`` fires again on a profile switch, and the Tools menu
    survives it, so without the guard the entry would pile up.
    """
    global _menu_action
    if _menu_action is not None:
        return
    _menu_action = QAction(MENU_LABEL, mw)
    qconnect(_menu_action.triggered, lambda *_: _show_leechfinder())
    mw.form.menuTools.addAction(_menu_action)


def _clear_columns_once():
    """Turn the columns off for a collection upgrading from an older build.

    Only the first time: after this the saved layout is the user's to set, and
    re-clearing it on every profile open would undo a column they switched on
    deliberately from the browser's own header menu.
    """
    if get_config().get("columns_cleared"):
        return
    try:
        column_mod.clear_saved(mw.col)
    except Exception:
        pass
    try:
        cfg = mw.addonManager.getConfig(__name__) or {}
        cfg["columns_cleared"] = True
        mw.addonManager.writeConfig(__name__, cfg)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# wiring
# ---------------------------------------------------------------------------

def _on_browser_will_show(browser):
    """Score in the background only if the columns are actually showing.

    A browser opened to look at tags should not spend a minute scoring cards
    for a column that is not on screen. This covers the case where the user
    has switched the columns on from the browser's own header menu and keeps
    them; coming in through LeechFinder triggers the same refresh directly,
    since this hook has already fired by the time the columns go on.
    """
    if not get_config().get("auto_refresh_on_browser_open", True):
        return
    if not column_mod.is_active(browser):
        return
    # Opened from LeechFinder: it scores the deck the user actually clicked,
    # with no cap. Starting a capped collection-wide pass here would take the
    # _refreshing lock first and leave that deck unscored.
    if ui_mod.is_open():
        return
    _run_refresh(rebuild=False, quiet=True, limit=AUTO_REFRESH_LIMIT,
                 show_progress=False)


def _on_profile_open():
    _build_menu()
    _clear_columns_once()


def _on_profile_close():
    _predictor.close()
    # Memoised first-review times belong to the collection being closed.
    column_mod.clear_age_cache()


def _on_reviewer_finished(*_args):
    # Unconditionally, unlike the snapshot: answering a card for the first
    # time is what changes an introduced age, and a stale age would be shown
    # as fact rather than as a prediction that is merely a little old.
    column_mod.clear_age_cache()
    if get_config().get("refresh_after_review_session", True):
        _predictor.invalidate_snapshot()


column_mod.register(_predictor, get_config)
gui_hooks.profile_did_open.append(_on_profile_open)
gui_hooks.profile_will_close.append(_on_profile_close)
gui_hooks.browser_will_show.append(_on_browser_will_show)
gui_hooks.reviewer_will_end.append(_on_reviewer_finished)
