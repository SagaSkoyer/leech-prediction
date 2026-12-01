"""LeechFinder -- the add-on's entry point.

Tools > Leech Manager (Saga) opens a modal with two sections:

``Find Leeches``
    the deck tree. Clicking a deck opens the browser on that deck's active
    cards with the two prediction columns on. This is the only place that
    switches the columns on, which is why they are off until asked for.
``Analyze``
    the same deck tree, but clicking a deck answers "what would suspending
    the worst N% actually buy me?" by checking the model's ranking against
    the Again answers you really gave.

Nothing here replays a model. The dialog reads the prediction cache and the
revlog, both cheap, and hands any scoring to the callbacks the add-on passes
in.
"""

from __future__ import annotations

import math
import time

from aqt.qt import (QAbstractItemView, QComboBox, QDialog, QHBoxLayout,
                    QHeaderView, QLabel, QLineEdit, QSizePolicy, Qt,
                    QSplitter, QTabWidget, QTreeWidget, QTreeWidgetItem,
                    QVBoxLayout, QWidget, qconnect)

from . import column as column_mod
from .schema import DAY, RATING_AGAIN, REAL_REVIEW_TYPES

# Full deck name of the clicked row, stashed on the item.
DECK_ROLE = Qt.ItemDataRole.UserRole
# Subtree totals, stashed too, so the Cards to Suspend column can be
# recomputed when the target changes without walking the collection again.
ACTIVE_ROLE = Qt.ItemDataRole.UserRole + 1
SUSP_ROLE = Qt.ItemDataRole.UserRole + 2

# Which predictor drives the browser column and the Analyze table. One at a
# time: two rankings on screen invite averaging them, and they are different
# methods rather than two opinions worth splitting the difference between.
#   id -> (menu text, column key, column label)
METHODS = (
    # RWKV off: the neural method is not offered, and a config left saying
    # "neural" falls through to DEFAULT_METHOD below.
    # ("neural", "Neural Net (RWKV) — Experimental",
    #  column_mod.NEURAL_KEY, column_mod.NEURAL_LABEL),
    ("regression", "Statistical Regression",
     column_mod.LINEAR_KEY, column_mod.LINEAR_LABEL),
)
# DEFAULT_METHOD = "neural"
DEFAULT_METHOD = "regression"

# Hangs off the (i) in the results header. Says what these numbers are --
# and, as importantly, what they are not.
CAPTURE_HELP = "\n\n".join([
    "What this column is",

    "A look back, not a forecast. Each row takes a slice of the model's "
    "ranking and reports the share of the Again answers you really gave "
    "in the last {days} days that landed in it, read from your review log.",

    "So a top-10% figure of 50% means: had those cards been suspended a "
    "year ago, half the failures you actually sat through would not have "
    "happened.",

    "Treat it as a ceiling on the year ahead rather than a prediction of "
    "it. Each card's rank is computed from its own review history, which "
    "includes the very answers being counted here, so the ranking is "
    "being graded partly on cards it has already seen. A card can also "
    "stop being a problem on its own.",
])


def capture_help():
    """CAPTURE_HELP with the window filled in."""
    return CAPTURE_HELP.format(days=AGAIN_WINDOW_DAYS)

# How far back the Analyze tab looks for Again answers. Matched to the models'
# one-year horizon so "what this ranking would have caught" is measured over
# the same span it forecasts.
AGAIN_WINDOW_DAYS = 365

# The cut-offs worth acting on. 5% is a cautious prune, 20% is aggressive.
BANDS = (0.05, 0.10, 0.20)

# Defaults for the two settings boxes, as typed into them -- strings, since
# that is how both are stored and parsed. The add-on's DEFAULT_CONFIG reads
# them from here, so the boxes and the stored config cannot drift apart.
#
# 10%: a middling target between the cautious and aggressive ends of BANDS,
# and a number worth seeing in Cards to Suspend on first open rather than an
# empty column.
DEFAULT_TARGET_PCT = "10"
# 30 days: a card answered only a handful of times has no track record, and
# ranks badly for being new rather than for being hard. Both boxes can still
# be cleared to blank, which means no target and keep every card.
DEFAULT_MIN_AGE_DAYS = "30"


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------

def cutoff_ms(col, min_age_days):
    """Newest first-review timestamp that still counts as old enough.

    Measured back from the scheduler's day rollover, not from the moment the
    dialog opened, which is what "30 days" means everywhere else in Anki and
    keeps the filter steady through the day instead of drifting by the hour.
    This is exactly the cutoff Anki's own ``introduced:`` uses, so the SQL
    below and the search above agree card for card. revlog ids are epoch
    milliseconds.
    """
    try:
        day_cutoff = col.sched.day_cutoff
    except Exception:
        day_cutoff = time.time()
    return int((day_cutoff - min_age_days * DAY) * 1000)


def age_sql(col, min_age_days):
    """``(sql, args)`` restricting ``cards`` to those old enough to judge.

    The deck tree counts 774 decks at once, so it cannot go through the
    search language a deck at a time; this is ``introduced:`` written out.
    A real review is an answer actually given: ``type`` 4 and 5 are a manual
    entry and a set-due-date, and ``ease`` 0 goes with them, so a card can
    carry old rows of those while having first been answered yesterday.
    Both conditions are applied -- either alone lets such a card through as
    though it were old. A card never really answered has no age at all and
    is left out, as it is from the search.
    """
    if not min_age_days:
        return "", ()
    return (" and id in (select cid from revlog where type in "
            f"{tuple(REAL_REVIEW_TYPES)} and ease between {RATING_AGAIN} "
            "and 4 group by cid having min(id) <= ?)",
            (cutoff_ms(col, min_age_days),))


def deck_search(col, deck_name, min_age_days=None):
    """``deck_name``'s active cards: no new, no suspended, old enough.

    ``deck:Name`` covers subdecks, which is the right scope for a root deck --
    the models are trained with the root deck as the unit. The negations
    match the dialog's Active Cards count exactly. A new card has no history
    to read and a suspended one is already dealt with, so neither belongs in
    a list of cards to consider suspending.

    ``min_age_days`` drops cards first answered more recently than that,
    through Anki's own ``introduced:``. Measured against the revlog directly
    it is the same set of cards, counting real answers only and treating a
    never-answered card as too young, so there is nothing to gain by
    spelling the rule out here.
    """
    from anki.collection import SearchNode

    nodes = [
        SearchNode(deck=deck_name),
        SearchNode(negated=SearchNode(card_state=SearchNode.CARD_STATE_NEW)),
        SearchNode(negated=SearchNode(
            card_state=SearchNode.CARD_STATE_SUSPENDED)),
    ]
    if min_age_days:
        nodes.append(
            SearchNode(negated=SearchNode(introduced_in_days=min_age_days)))
    return col.build_search_string(*nodes)


def open_browser_for_deck(mw, deck_name, after=None, keys=None,
                          min_age_days=None):
    """Open the browser on ``deck_name``'s active cards, the column showing.

    ``keys`` is the column(s) to switch on -- the Detection method's one.
    ``min_age_days`` keeps the cards too young to judge out of the rows, so
    the browser shows the same population the deck list counted.

    ``after(search, deck_name, on_done)`` runs once the rows are up, and is
    how the add-on scores this deck. It has to be called from here:
    ``browser_will_show`` has already fired by this point, and does not fire
    at all when the browser was already open, so switching the columns on is
    the only signal that scoring is now worth doing. It gets the same filtered
    search, so the scoring pass covers exactly the rows on screen.
    """
    from aqt import dialogs

    search = deck_search(mw.col, deck_name, min_age_days)
    browser = dialogs.open("Browser", mw)
    # Columns first: switching them on resets the table model, so doing it
    # after the search would throw away the rows we just fetched.
    column_mod.activate(browser,
                        keys=column_mod.DEFAULT_KEYS if keys is None
                        else keys)
    browser.search_for(search)
    if after is not None:
        # Raise it again when scoring ends. The progress popup is parented to
        # the main window and is closed before any callback of ours runs, so
        # focus lands back on the main window and the browser we just opened
        # ends up behind it.
        after(search, deck_name, lambda *_a: bring_to_front(browser))
    bring_to_front(browser)
    return browser


def bring_to_front(browser):
    """Put ``browser`` in front, if it is still alive.

    Called more than once on the way in: every step that closes a window --
    the progress popup finishing, LeechFinder accepting -- hands focus to
    that window's parent, which is the main window in both cases.
    """
    if browser is None:
        return
    try:
        if browser.isMinimized():
            browser.showNormal()
        browser.raise_()
        browser.activateWindow()
    except RuntimeError:
        pass            # browser closed in the meantime


# ---------------------------------------------------------------------------
# the Analyze numbers
# ---------------------------------------------------------------------------

def again_counts(col, cids, days=AGAIN_WINDOW_DAYS):
    """cid -> number of Again answers in the last ``days``.

    Counts real answers only: ``type`` 4 and 5 are manual reschedules and set
    due date, which carry an ``ease`` but are not something you sat and failed.
    """
    cutoff = int((time.time() - days * DAY) * 1000)   # revlog.id is epoch ms
    types = ",".join(str(t) for t in REAL_REVIEW_TYPES)
    out = {}
    cids = list(cids)
    for i in range(0, len(cids), 900):
        chunk = cids[i:i + 900]
        q = (f"select cid, count() from revlog where ease = {RATING_AGAIN} "
             f"and type in ({types}) and id >= ? and cid in "
             f"({','.join('?' * len(chunk))}) group by cid")
        for cid, n in col.db.all(q, cutoff, *chunk):
            out[cid] = n
    return out


def capture(scores, agains):
    """What each slice of a ranking accounts for.

    ``scores`` is cid -> predicted cost, ``agains`` cid -> observed Again
    count. Returns ``(bands, deciles)``, each a list of
    ``(label, n_cards, n_agains, share)``; bands are cumulative from the worst
    card down, deciles are each tenth on its own.
    """
    ranked = sorted(scores, key=lambda c: -scores[c])
    n = len(ranked)
    total = sum(agains.get(c, 0) for c in ranked)

    def share(k):
        return (k / total) if total else 0.0

    bands = []
    for frac in BANDS:
        k = max(1, int(round(frac * n))) if n else 0
        got = sum(agains.get(c, 0) for c in ranked[:k])
        bands.append((f"Top {frac:.0%}", k, got, share(got)))

    deciles = []
    for d in range(10):
        lo = (d * n) // 10
        hi = ((d + 1) * n) // 10
        got = sum(agains.get(c, 0) for c in ranked[lo:hi])
        label = f"Decile {d + 1}"
        if d == 0:
            label += " (worst)"
        elif d == 9:
            label += " (best)"
        deciles.append((label, hi - lo, got, share(got)))
    return bands, deciles


# ---------------------------------------------------------------------------
# the suspension target
# ---------------------------------------------------------------------------

def parse_pct(text):
    """``"12"`` / ``"12%"`` / ``"12.5"`` -> 0.125. Anything else -> None.

    Blank means no target -- the column it drives stays empty rather than
    showing a number nobody asked for. It is not the default any more
    (``DEFAULT_TARGET_PCT`` is), but clearing the box still gets you there.
    """
    if text is None:
        return None
    text = str(text).strip().rstrip("%").strip()
    if not text:
        return None
    try:
        pct = float(text)
    except ValueError:
        return None
    # 0 is a legitimate target (suspend nothing); above 100 is not a share.
    if pct < 0 or pct > 100:
        return None
    return pct / 100.0


def parse_days(text):
    """``"30"`` -> 30. Blank, zero or junk -> None, meaning keep every card.

    Whole days only, and a fraction rounds down to one: "days since first
    review" is not a quantity anyone means to half. The box starts at
    ``DEFAULT_MIN_AGE_DAYS`` rather than blank, so keeping every card is
    something you clear the box to ask for.
    """
    if text is None:
        return None
    text = str(text).strip()
    if not text:
        return None
    try:
        days = int(float(text))
    except ValueError:
        return None
    return days if days > 0 else None


def to_suspend(active, suspended, pct):
    """How many more cards to suspend to hit ``pct`` of the deck.

    The denominator is every card that could be suspended or unsuspended --
    active plus already-suspended -- so the target is a share of the deck as
    it stands, and suspending more does not move the goalposts. New cards are
    excluded throughout, here as everywhere else in this dialog.

    Rounds up: a target is a floor to reach, not something to land just under.
    Capped at ``active``, since there is nothing else left to suspend, and
    never negative -- a deck already past its target needs 0 more, not a
    suggestion to unsuspend.
    """
    if pct is None:
        return None
    total = active + suspended
    if total <= 0:
        return 0
    want = math.ceil(total * pct)
    return max(0, min(active, want - suspended))


# ---------------------------------------------------------------------------
# dialog
# ---------------------------------------------------------------------------

class LeechFinder(QDialog):
    """The modal. ``actions`` supplies the add-on's own callbacks."""

    def __init__(self, mw, predictor, actions, parent=None, tab=0,
                 analyze_deck=None):
        super().__init__(parent or mw)
        self.mw = mw
        self.predictor = predictor
        self.actions = actions

        self.setWindowTitle("LeechFinder")
        self.setMinimumSize(620, 620)

        # Last deck Analyze drew, so changing the method can redraw it
        # against the other ranking instead of blanking the pane.
        self._last_analyzed = None

        outer = QVBoxLayout(self)
        # Above the tabs because both tabs obey them: the method picks the
        # ranking used in the browser and in Analyze, and the target drives a
        # column of the deck tree, which both tabs show.
        outer.addWidget(self._settings_bar())
        self.tabs = QTabWidget(self)
        self.tabs.addTab(self._find_tab(), "Find Leeches")
        self.tabs.addTab(self._analyze_tab(), "Analyze")
        self.tabs.setCurrentIndex(tab)
        outer.addWidget(self.tabs)

        # Reopened after scoring a deck for Analyze: go straight to its
        # table. allow_score=False because this runs before exec(), and
        # because a cancelled scoring pass would otherwise bounce the dialog
        # closed and open forever.
        if analyze_deck:
            self._analyze(analyze_deck, allow_score=False)

        # Open with the deck list focused, not the method dropdown. The
        # settings bar sits above the tabs, so the combo is first in the tab
        # order and Qt would otherwise hand it focus and draw a highlight
        # around it before the user has touched anything. Its focus policy is
        # left alone: clicking it or tabbing to it should highlight it as
        # normal, and it stays reachable from the keyboard.
        (self.atree if tab == 1 else self.tree).setFocus(
            Qt.FocusReason.OtherFocusReason)

    def keyPressEvent(self, event):
        """Swallow Return/Enter.

        Typing a target percentage and pressing Enter is the natural way to
        say "done", and a QDialog's default response to Enter is to close.
        Nothing here needs submitting -- the target applies as it is typed --
        so Enter should do nothing at all. Escape still closes, as does the
        title bar's X.
        """
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            event.accept()
            return
        super().keyPressEvent(event)

    # --- settings ----------------------------------------------------------

    def _setting(self, key, default=None):
        get = self.actions.get("get_config")
        if get is None:
            return default
        try:
            value = get().get(key, default)
        except Exception:
            return default
        return default if value is None else value

    def _save_setting(self, key, value):
        put = self.actions.get("set_config")
        if put is None:
            return
        try:
            put(key, value)
        except Exception:
            # A settings write failing should not take the dialog down; the
            # choice still applies for this session.
            pass

    def _settings_bar(self):
        bar = QWidget(self)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(2, 2, 2, 2)

        lay.addWidget(QLabel("Detection method:", bar))
        self.method_box = QComboBox(bar)
        for _mid, text, _key, _label in METHODS:
            self.method_box.addItem(text)
        saved = self._setting("method", DEFAULT_METHOD)
        ids = [m[0] for m in METHODS]
        self.method_box.setCurrentIndex(
            ids.index(saved) if saved in ids else ids.index(DEFAULT_METHOD))
        self.method_box.setToolTip(
            "Which model's ranking to use. The browser shows that one column, "
            "and Analyze scores that one ranking.\n"
            "Statistical Regression reads 26 summary numbers per card. (The "
            "experimental neural method is switched off in this build.)")
        qconnect(self.method_box.currentIndexChanged, self._on_method_changed)
        lay.addWidget(self.method_box)

        lay.addSpacing(18)
        lay.addWidget(QLabel("Target suspension %:", bar))
        self.target_edit = QLineEdit(bar)
        self.target_edit.setPlaceholderText("blank")
        self.target_edit.setMaximumWidth(70)
        self.target_edit.setText(
            str(self._setting("target_suspend_pct", DEFAULT_TARGET_PCT)))
        self.target_edit.setToolTip(
            "Share of each deck you are willing to have suspended, counting "
            "active plus already-suspended cards.\n"
            f"Defaults to {DEFAULT_TARGET_PCT}%; clear the box for no "
            "target. Fills in the Cards to Suspend column; nothing is "
            "suspended for you.")
        # textChanged, not editingFinished: the column should follow what is
        # typed, so a half-typed "1" of "15" showing its own answer is the
        # intended behaviour rather than a flicker to explain away.
        qconnect(self.target_edit.textChanged, self._on_target_changed)
        lay.addWidget(self.target_edit)

        lay.addSpacing(18)
        lay.addWidget(QLabel("Ignore cards less than", bar))
        self.age_edit = QLineEdit(bar)
        self.age_edit.setPlaceholderText("blank")
        self.age_edit.setMaximumWidth(60)
        self.age_edit.setText(
            str(self._setting("min_age_days", DEFAULT_MIN_AGE_DAYS)))
        self.age_edit.setToolTip(
            "Drop cards whose first real review was more recently than "
            "this, everywhere in LeechFinder: the deck counts, the browser "
            "the deck opens, and Analyze.\n"
            "A card answered a handful of times has no track record to "
            "judge, and will look terrible simply for being new.\n"
            "Counts answers only — manual entries and set-due-date are not "
            "reviews, so a card reset and relearned last week reads as a "
            "week old, not as years. A card never answered at all counts as "
            "too young.\n"
            f"Defaults to {DEFAULT_MIN_AGE_DAYS} days; clear the box to keep "
            "every card.")
        # Unlike the target, this one waits for you to finish: it re-counts
        # every deck against the revlog, which is too much work to redo on
        # each keystroke of "30".
        qconnect(self.age_edit.editingFinished, self._on_age_changed)
        lay.addWidget(self.age_edit)
        lay.addWidget(QLabel("days since first review", bar))

        lay.addStretch(1)
        return bar

    def _method(self):
        """``(id, text, column key, column label)`` for the current choice."""
        idx = self.method_box.currentIndex()
        if not 0 <= idx < len(METHODS):
            idx = 0
        return METHODS[idx]

    def _scores_for(self, cids):
        """Cached scores for the chosen method only.

        One method while RWKV is off, so this is always the linear scores.
        """
        if self._method()[0] == "regression":
            return self.predictor.cached_linear_scores(cids)
        # return self.predictor.cached_scores(cids)
        return self.predictor.cached_linear_scores(cids)

    def _set_atable_header(self, note=None):
        """Name the model in the results header and hang ``note`` off it.

        setHeaderLabels replaces the header item outright, taking any
        tooltip with it, so the two are always set together.
        """
        self.atable.setHeaderLabels(
            ["Slice of the ranking", "Cards", f"{self._method()[3]}  ⓘ"])
        self.atable.headerItem().setToolTip(2, note or capture_help())

    def _on_method_changed(self, _idx=0):
        self._save_setting("method", self._method()[0])
        # The results table names the model in its header, and its numbers
        # are that model's ranking, so both have to follow the choice.
        self._set_atable_header()
        if self._last_analyzed:
            self._analyze(self._last_analyzed, allow_score=False)

    def _target_pct(self):
        return parse_pct(self.target_edit.text())

    def _min_age_days(self):
        return parse_days(self.age_edit.text())

    def _on_age_changed(self):
        text = self.age_edit.text().strip()
        if text == self._setting("min_age_days", DEFAULT_MIN_AGE_DAYS):
            return          # editingFinished also fires on plain focus-out
        self._save_setting("min_age_days", text)
        # Every deck's counts change, so the trees are rebuilt rather than
        # just re-labelled.
        for tree in (getattr(self, "tree", None), getattr(self, "atree", None)):
            if tree is not None:
                self._fill_tree(tree)
        if self._last_analyzed:
            self._analyze(self._last_analyzed, allow_score=False)

    def _on_target_changed(self, _text=""):
        self._save_setting("target_suspend_pct", self.target_edit.text().strip())
        for tree in (getattr(self, "tree", None), getattr(self, "atree", None)):
            if tree is not None:
                self._fill_suspend_column(tree)

    def _fill_suspend_column(self, tree):
        """Rewrite the Cards to Suspend column from the stashed totals."""
        pct = self._target_pct()

        def walk(item):
            n = to_suspend(item.data(0, ACTIVE_ROLE) or 0,
                           item.data(0, SUSP_ROLE) or 0, pct)
            item.setText(3, _suspend_text(n))
            for i in range(item.childCount()):
                walk(item.child(i))

        for i in range(tree.topLevelItemCount()):
            walk(tree.topLevelItem(i))

    # --- shared deck tree --------------------------------------------------

    def _deck_tree(self, on_click):
        tree = QTreeWidget(self)
        tree.setColumnCount(4)
        tree.setHeaderLabels(["Deck", "Active Cards", "Suspended Cards",
                              "Cards to Suspend"])
        tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        tree.setUniformRowHeights(True)
        hdr = tree.header()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for i in (1, 2, 3):
            hdr.setSectionResizeMode(i, QHeaderView.ResizeMode.ResizeToContents)
        # Breathing room on the left of each header label; the default sits
        # flush against the section edge.
        hdr.setStyleSheet("QHeaderView::section { padding-left: 10px; }")
        qconnect(tree.itemClicked, on_click)
        qconnect(tree.itemActivated, on_click)
        self._fill_tree(tree)
        return tree

    def _own_card_counts(self):
        """``(active, suspended)``: did -> count, for that deck alone.

        Active means every card that is actually in rotation: not new, not
        suspended. Buried counts as active -- a bury lasts until tomorrow,
        which is noise at a one-year horizon. ``type != 0`` excludes new cards
        including ones reset back to new, and ``queue = -1`` is suspended.

        Two queries rather than ``decks.card_count`` per deck, which is 774
        queries and nearly two seconds on this collection -- too slow for a
        modal that should appear instantly. Cards in a filtered deck are
        counted under both the filtered deck and their home deck, matching
        what card_count reports for each of those decks on its own.
        """
        active, susp = {}, {}
        queries = (
            (active, "type != 0 and queue != -1"),
            (susp, "queue = -1"),
        )
        # Both counts have to come from the same population the deck's
        # search returns, or the tree disagrees with what clicking it opens.
        # Both are filtered, so the suspension target stays a share of the
        # cards actually in play.
        age, args = age_sql(self.mw.col, self._min_age_days())
        try:
            for into, where in queries:
                for did, n in self.mw.col.db.all(
                        f"select did, count() from cards where {where}{age} "
                        f"group by did", *args):
                    into[did] = into.get(did, 0) + n
                for odid, n in self.mw.col.db.all(
                        f"select odid, count() from cards where odid != 0 "
                        f"and {where}{age} group by odid", *args):
                    into[odid] = into.get(odid, 0) + n
        except Exception:
            return {}, {}
        return active, susp

    def _fill_tree(self, tree):
        tree.clear()
        try:
            root = self.mw.col.decks.deck_tree()
        except Exception:
            tree.addTopLevelItem(QTreeWidgetItem(
                ["(could not read the deck list)", "", "", ""]))
            return
        active, susp = self._own_card_counts()

        def add(node, parent, prefix):
            full = f"{prefix}::{node.name}" if prefix else node.name
            item = QTreeWidgetItem([node.name, "", "", ""])
            item.setData(0, DECK_ROLE, full)
            for i in (1, 2, 3):
                item.setTextAlignment(i, Qt.AlignmentFlag.AlignRight
                                      | Qt.AlignmentFlag.AlignVCenter)
            item.setToolTip(0, full)
            n_active = active.get(node.deck_id, 0)
            n_susp = susp.get(node.deck_id, 0)
            for child in node.children:
                ca, cs = add(child, item, full)
                n_active += ca
                n_susp += cs
            item.setText(1, f"{n_active:,}")
            item.setText(2, f"{n_susp:,}" if n_susp else "")
            # Subtree totals, not this deck's own: the row reports the
            # subtree, so its target has to be measured over the same cards.
            item.setData(0, ACTIVE_ROLE, n_active)
            item.setData(0, SUSP_ROLE, n_susp)
            item.setText(3, _suspend_text(
                to_suspend(n_active, n_susp, self._target_pct())))
            # Subdecks start collapsed: the top level is the unit the models
            # were trained on, and a deep tree expanded by default buries it.
            item.setExpanded(False)
            # The Default deck exists in every collection whether or not it is
            # used; an empty one is noise in this list. Dropping it here means
            # never attaching it, so its (necessarily empty) subtree goes too.
            if full == "Default" and not n_active and not n_susp:
                return 0, 0
            if parent is None:
                tree.addTopLevelItem(item)
            else:
                parent.addChild(item)
            return n_active, n_susp

        for child in root.children:
            add(child, None, "")

    # --- Find Leeches ------------------------------------------------------

    def _find_tab(self):
        page = QWidget(self)
        lay = QVBoxLayout(page)

        lay.addWidget(_hint(
            "Pick a deck. The browser opens on its active cards — new and "
            "suspended excluded — with four columns turned on: the detection "
            "method's forecast of Again answers over the next year, "
            "RecentIFR and LifetimeIFR for what actually happened, and "
            "Introduced_Age for how much history those had to go on. Sort by "
            "the forecast to put the worst cards on top."))

        self.tree = self._deck_tree(self._on_find_clicked)
        lay.addWidget(self.tree, 1)
        return page

    def _on_find_clicked(self, item, _col=0):
        name = item.data(0, DECK_ROLE)
        if not name:
            return
        # Read what is needed before closing: the window is WA_DeleteOnClose,
        # so the Qt object behind self is gone once accept() returns.
        mw, after = self.mw, self.actions.get("refresh_deck")
        # Open the browser *before* closing this window, so is_open() is still
        # true while browser_will_show fires and the automatic collection-wide
        # refresh stands down for the deck-scoped one started here. Scoring
        # itself is backgrounded, so this returns immediately.
        browser = open_browser_for_deck(
            mw, name, after=after,
            keys=column_mod.keys_for(self._method()[2]),
            min_age_days=self._min_age_days())
        self.accept()
        # accept() hands focus to this window's parent, the main window, so
        # the browser has to be raised once more after it.
        bring_to_front(browser)

    # --- Analyze -----------------------------------------------------------

    def _analyze_tab(self):
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.addWidget(_hint(
            "Pick a deck to see what suspending its worst cards would "
            "actually save. Each row is a slice of the model's ranking and "
            "the share of your real Again answers that fell in it — the same "
            "quantity the models forecast, measured against what happened."))

        split = QSplitter(Qt.Orientation.Vertical, page)
        self.atree = self._deck_tree(self._on_analyze_clicked)
        split.addWidget(self.atree)

        bottom = QWidget(split)
        blay = QVBoxLayout(bottom)
        blay.setContentsMargins(0, 6, 0, 0)
        self.asummary = QLabel("No deck selected.", bottom)
        self.asummary.setWordWrap(True)
        blay.addWidget(self.asummary)

        # Only for the case where there is nothing to show -- a deck with no
        # Again answers in the window produces no table, and an empty pane
        # with no explanation reads as a bug. The headline that used to live
        # here is now on the (i) in the results header.
        self.anote = QLabel("", bottom)
        self.anote.setWordWrap(True)
        blay.addWidget(self.anote)

        self.atable = QTreeWidget(bottom)
        self.atable.setColumnCount(3)
        # The third header names the model whose ranking these numbers are,
        # follows the Detection method setting, and carries the (i) that
        # explains what the numbers under it mean.
        self._set_atable_header()
        self.atable.setRootIsDecorated(False)
        self.atable.setUniformRowHeights(True)
        ahdr = self.atable.header()
        ahdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for i in (1, 2):
            ahdr.setSectionResizeMode(i, QHeaderView.ResizeMode.ResizeToContents)
        # Same left padding as the deck trees, so these headers do not sit
        # flush against their section edges while those do not.
        ahdr.setStyleSheet("QHeaderView::section { padding-left: 10px; }")
        blay.addWidget(self.atable, 1)

        split.addWidget(bottom)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        lay.addWidget(split, 1)
        return page

    def _on_analyze_clicked(self, item, _col=0):
        name = item.data(0, DECK_ROLE)
        if name:
            self._analyze(name)

    def _analyze(self, deck_name, allow_score=True):
        """Fill the bottom section for ``deck_name``.

        Needs the deck scored. If it is not, the deck is scored with the
        add-on's normal progress popup while this window stays open, and the
        table fills itself in when that finishes. The window is deliberately
        not application-modal (see :func:`show`) so that popup, and its
        Cancel button, actually work.
        """
        col = self.mw.col
        # Remembered so switching the Detection method redraws this deck
        # against the other ranking instead of emptying the pane.
        self._last_analyzed = deck_name
        search = deck_search(col, deck_name, self._min_age_days())
        cids = list(col.find_cards(search))
        self.atable.clear()
        self.anote.setText("")
        # Drop any previous deck's headline; the generic help stands until
        # this deck produces its own.
        self._set_atable_header()

        if not cids:
            self.asummary.setText(
                f"<b>{deck_name}</b> has no active cards — everything in it "
                f"is new or already suspended.")
            return

        scores = self._scores_for(cids)
        # A card with no reviews is not "pending": it has no score and never
        # will, so it is left out of the ranking rather than treated as work
        # still to do. Without this a deck holding one such card would bounce
        # between closing to score and reopening forever.
        unscored = [c for c in cids if c not in scores
                    and not self.predictor.cached_no_history(c)]
        if unscored:
            score = self.actions.get("score_deck")
            if allow_score and score is not None:
                self.asummary.setText(
                    f"Scoring <b>{deck_name}</b> — {len(unscored):,} cards "
                    f"to go…")
                # allow_score=False on the way back, so a cancelled run
                # reports what is missing instead of starting over.
                score(search, deck_name,
                      lambda _res: self._analyze(deck_name, allow_score=False))
                return
            self.asummary.setText(
                f"<b>{deck_name}</b>: {len(unscored):,} of {len(cids):,} "
                f"active cards are not scored yet. Open the deck under Find "
                f"Leeches first.")
            return

        agains = again_counts(col, cids)
        total = sum(agains.values())
        skipped = len(cids) - len(scores)
        extra = (f" {skipped:,} with no review history are left out."
                 if skipped else "")
        self.asummary.setText(
            f"<b>{deck_name}</b> — {len(scores):,} ranked cards, "
            f"{total:,} Again answers in the last {AGAIN_WINDOW_DAYS} days."
            f"{extra}")
        if not total:
            self.anote.setText(
                "No Again answers in this window, so there is nothing to "
                "attribute: this deck is not costing you failures.")
            return

        bands, deciles = capture(scores, agains)

        def add_row(row, bold=False):
            label, n_cards, n_got, share = row
            item = QTreeWidgetItem(
                [label, f"{n_cards:,}", _share_text(n_got, share)])
            for i in (1, 2):
                item.setTextAlignment(i, Qt.AlignmentFlag.AlignRight
                                      | Qt.AlignmentFlag.AlignVCenter)
            if bold:
                font = item.font(0)
                font.setBold(True)
                for i in range(3):
                    item.setFont(i, font)
            self.atable.addTopLevelItem(item)

        for row in bands:
            add_row(row, bold=True)
        self.atable.addTopLevelItem(QTreeWidgetItem(["", "", ""]))
        for row in deciles:
            add_row(row)

        # The headline, now hung off the (i) in the header rather than
        # printed under the summary: it is an explanation of the column, and
        # it reads as a promise about the future when given its own line.
        best = bands[1]     # top 10%
        self._set_atable_header(
            f"Suspending the {best[1]:,} cards this model ranks worst "
            f"would have removed {best[3]:.0%} of this deck's "
            f"{total:,} Again answers.\n\n" + capture_help())


def _suspend_text(n):
    """Cards to Suspend, as shown.

    Blank for no target, and blank for nothing to do: a deck already at or
    past its target has no action attached to it, and a column of zeroes
    down the tree is noise to read past to find the decks that do.
    """
    if not n:               # None (no target) or 0 (already there)
        return ""
    return f"{n:,}"


def _share_text(n, share):
    if not n:
        return "—"
    return f"{share:.0%}  ({n:,})"


def _hint(text):
    """Full-contrast body text.

    White in the dark theme as asked; the light theme gets near-black, since
    white on white would be an invisible label. Hardcode "white" here if you
    want it unconditional.
    """
    lab = QLabel(text)
    lab.setWordWrap(True)
    try:
        from aqt.theme import theme_manager

        colour = "white" if theme_manager.night_mode else "#202020"
    except Exception:
        colour = "white"
    lab.setStyleSheet(f"color: {colour};")
    return lab


_open = None


def show(mw, predictor, actions, tab=0, analyze_deck=None):
    """Open LeechFinder, or raise the one already open.

    A plain window rather than ``exec()``. An application-modal dialog blocks
    input to every other window, which would leave Anki's own progress popup
    unclickable while Analyze scores a deck -- so the window stays open and
    the popup appears over it, as it does anywhere else in Anki.
    """
    global _open
    if _open is not None:
        try:
            if _open.isVisible():
                if tab is not None:
                    _open.tabs.setCurrentIndex(tab)
                if analyze_deck:
                    _open._analyze(analyze_deck, allow_score=False)
                _open.raise_()
                _open.activateWindow()
                return _open
        except RuntimeError:
            pass                    # Qt object already deleted
        _open = None

    dlg = LeechFinder(mw, predictor, actions, tab=tab,
                      analyze_deck=analyze_deck)
    # Qt deletes the widget when it closes; drop our reference with it so the
    # next call builds a fresh one rather than touching a dead object.
    dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
    qconnect(dlg.finished, _forget)
    _open = dlg
    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
    return dlg


def _forget(*_args):
    global _open
    _open = None


def is_open():
    """True while a LeechFinder window is up.

    The add-on's automatic refresh on browser open uses this to stand down:
    when the browser was opened from here, this window is already scoring the
    exact deck the user asked for, and a second, collection-wide pass would
    only take the ``_refreshing`` lock away from it.
    """
    if _open is None:
        return False
    try:
        return bool(_open.isVisible())
    except RuntimeError:        # Qt object already deleted
        return False
