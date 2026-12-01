"""Scoring orchestration: snapshot -> features -> regression -> cache.

RWKV is switched off in this build. Everything that loaded the sequence model,
ran its forward pass or read its meta is commented out below, and scoring runs
on the statistical (log-linear) model alone -- one dot product per card, no
hidden state. Re-enabling it means restoring those blocks, not rewriting them.

Nothing here touches Qt. The add-on calls :meth:`Predictor.refresh` from a
background thread and the browser column reads only
:meth:`Predictor.cached_score`.
"""

from __future__ import annotations

import hashlib
import math
import os
import time

# RWKV off: neither the forward pass (``rwkv``) nor the sequence-model file
# reader (``model_io``) is imported, so both modules stay inert.
# from . import model_io, rwkv
from . import features, source
from . import linear as linear_mod
from .cache import FLAG_RESET, FLAG_SUSPENDED, Cache
from .labels import prefix_len
from .schema import DAY

# RWKV only -- unused while the sequence model is off. Must match
# training/train.py's SEQ_WINDOW: the model was fitted on the last N reviews,
# so feeding it more (or fewer) changes the input distribution.
SEQ_WINDOW = 128

QUEUE_SUSPENDED = -1
CARD_TYPE_NEW = 0


def model_tag(*paths):
    """Identity of the model files, so the cache clears if any of them change.

    Both models' scores live in one cache row, so a change to either must
    invalidate it. With RWKV off only the linear model is passed in, which is
    also what drops an existing cache of stale neural scores on upgrade.
    """
    h = hashlib.sha1()
    for path in paths:
        if not path or not os.path.exists(path):
            h.update(b"<missing>")
            continue
        st = os.stat(path)
        h.update(str(st.st_size).encode())
        h.update(str(int(st.st_mtime)).encode())
        with open(path, "rb") as fh:
            h.update(fh.read(65536))
    return h.hexdigest()[:16]


class Predictor:
    """Scores the statistical model for a card.

    This used to score both models in one pass: they share everything up to
    the head -- the same snapshot, the same static feature vector and the same
    exposure offset -- and only the neural model needed the review sequence.
    With RWKV off, the sequence replay and the neural head are gone, and what
    remains is the static vector plus one dot product.
    """

    def __init__(self, model_path, cache_path, linear_path=None):
        self.model_path = model_path
        self.cache_path = cache_path
        self.linear_path = linear_path
        self._weights = None
        self._meta = None
        self._linear = None
        self._linear_tried = False
        self._cache = None
        self._snapshot = None
        self._snapshot_at = 0.0
        self._root_index = None

    # -- lazy resources -----------------------------------------------------

    @property
    def available(self):
        # Was the RWKV model file; with RWKV off the linear model is the one
        # that has to be present for anything to be scorable.
        # return os.path.exists(self.model_path)
        return self.linear_available

    def weights(self):
        # RWKV weights are not loaded in this build.
        # if self._weights is None:
        #     self._weights, self._meta = model_io.load(self.model_path)
        # return self._weights
        return None

    def meta(self):
        """Training metadata: horizon, metrics, trained-at date.

        Came from the RWKV model file, which also carried ``root_decks`` and
        ``deck_auc``. The linear model file carries the rest, so with RWKV off
        this reads from there and those deck-specific keys are simply absent.
        """
        # if self._meta is None:
        #     self.weights()
        # return self._meta
        if self._meta is None:
            lin = self.linear()
            self._meta = dict(lin.meta) if lin is not None else {}
        return self._meta

    @property
    def linear_available(self):
        return bool(self.linear_path) and os.path.exists(self.linear_path)

    def linear(self):
        """The Leech_Regression model, or None when no file is present.

        Loaded lazily and only attempted once. It used to be the optional
        half -- a missing or malformed file had to leave the neural column
        working -- and with RWKV off it is the only model there is, so None
        here means nothing can be scored at all.
        """
        if self._linear is None and not self._linear_tried:
            self._linear_tried = True
            if self.linear_available:
                try:
                    self._linear = linear_mod.load(self.linear_path)
                except Exception:
                    self._linear = None
        return self._linear

    def cache(self):
        if self._cache is None:
            os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
            self._cache = Cache(self.cache_path)
            if self.available:
                # self._cache.ensure_model_tag(
                #     model_tag(self.model_path, self.linear_path))
                self._cache.ensure_model_tag(model_tag(self.linear_path))
        return self._cache

    def close(self):
        if self._cache is not None:
            self._cache.close()
            self._cache = None

    # -- reads used by the browser column -----------------------------------

    def cached_score(self, cid):
        return self.cache().score(cid)

    def cached_score_and_flags(self, cid):
        return self.cache().score_and_flags(cid)

    def cached_scores(self, cids):
        return self.cache().scores(cids)

    def cached_linear_and_flags(self, cid):
        return self.cache().linear_score_and_flags(cid)

    def cached_no_history(self, cid):
        """True when the card has no reviews, so there is nothing to predict."""
        try:
            return self.cache().is_no_history(cid)
        except Exception:
            return False

    def cached_linear_scores(self, cids):
        return self.cache().linear_scores(cids)

    def root_index(self):
        """Deck name -> embedding row, taken from the *model*.

        RWKV only: the deck embedding belongs to the neural model, and the
        linear model has no deck term at all. Empty while RWKV is off.

        Deriving this from the live collection instead would be a silent
        train/serve skew: the index is a position in a sorted list, so adding,
        renaming or deleting a root deck shifts every deck onto a different
        embedding row. Names are stable; positions are not.
        """
        # if self._root_index is None:
        #     decks = self.meta().get("root_decks") or []
        #     self._root_index = {name: i for i, name in enumerate(decks)}
        # return self._root_index
        return {}

    def output_mode(self):
        """"prob" for the top-decile classifier, "rate" for expected counts.

        Read off the linear model now rather than the RWKV meta; the linear
        file keeps it as a top-level field, not under ``meta``.
        """
        # if not self.available:
        #     return "prob"
        # return self.meta().get("output_mode", "prob")
        lin = self.linear()
        return lin.output_mode if lin is not None else "rate"

    def display_scale(self):
        """Multiplier taking a horizon count to the displayed count.

        The model is fitted on a 180-day horizon but the useful unit is
        failures per year, so the column multiplies by 365/horizon.
        """
        meta = self.meta()
        horizon = float(meta.get("horizon_days") or 180.0)
        return 365.0 / horizon if horizon > 0 else 1.0

    def was_reset(self, snapshot, cid):
        """Card has review history but sits in the new queue.

        Anki's "Forget"/"Reset" puts a reviewed card back to new. The interval
        reconstructed from revlog is then stale -- typically a sub-day
        relearning step -- so the exposure offset extrapolates as though the
        card were about to be drilled daily. Resets are logged only as
        revlog type 4/5 rows, which are filtered out everywhere else, so this
        is detected from card state instead.
        """
        card = snapshot.cards.get(cid)
        if card is None:
            return False
        return card.get("type") == CARD_TYPE_NEW and bool(
            snapshot.reviews.get(cid))

    def unreliable_decks(self):
        """Root decks where held-out AUC says the score is not informative.

        Measured per deck by ``training/evaluate.py --update-meta``, which
        writes ``deck_auc`` into the RWKV model's meta. The linear model file
        has no such key, so with RWKV off this is empty and nothing is marked
        unreliable on deck grounds; FLAG_RESET still marks individual cards.

        On this collection one deck scored below chance, where sorting
        descending would surface the *safest* cards first -- so the column
        marks it rather than presenting a misleading number.
        """
        if not self.available:
            return set()
        meta = self.meta()
        deck_auc = meta.get("deck_auc") or {}
        thresh = float(meta.get("reliable_auc_threshold", 0.60))
        return {name for name, a in deck_auc.items() if a < thresh}

    def root_deck_of(self, col, cid):
        """Root deck name for a card, without needing a full snapshot."""
        if self._snapshot is not None:
            root = self._snapshot.root_of_card.get(cid)
            if root is not None:
                return root
        try:
            card = col.get_card(cid)
            name = col.decks.name(card.odid or card.did)
            return name.split("::")[0]
        except Exception:
            return None

    # -- scoring ------------------------------------------------------------

    def day_index(self, snapshot, now=None):
        """Anki day number, which is where the rollover hour is baked in."""
        now = time.time() if now is None else now
        return int((now - snapshot.crt) // DAY)

    def load_snapshot(self, col, max_age=300.0):
        if (self._snapshot is not None
                and time.time() - self._snapshot_at < max_age):
            return self._snapshot
        self._snapshot = source.load_from_anki_col(col)
        self._snapshot_at = time.time()
        return self._snapshot

    def invalidate_snapshot(self):
        self._snapshot = None

    def score_card(self, snapshot, cid, anchor, day, reuse=None):
        """Score one card. Returns a cache row tuple, or None if not scorable.

        ``reuse`` is a cache entry whose hidden state can be reused when the
        review history has not changed -- then only the static features and the
        classifier head are recomputed, which is a single matrix-vector product
        rather than a replay of the whole sequence. Ignored while RWKV is off:
        there is no sequence to replay and no state to carry, so every card is
        the cheap case.
        """
        reviews = snapshot.reviews.get(cid)
        if not reviews:
            return None
        plen = prefix_len(reviews, anchor)
        if plen == 0:
            return None
        last_ts = reviews[plen - 1].ts

        lin = self.linear()
        if lin is None:
            # With RWKV off there is no other head to fall back on, so a
            # missing or malformed linear model means nothing is scorable.
            return None

        # horizon_days comes from the linear model's meta now rather than the
        # RWKV model's: it is what *this* model was fitted on, which is the
        # value static_vector has to be given to avoid train/serve skew.
        horizon = int(self.meta().get("horizon_days") or 30)
        static = features.static_vector(snapshot, cid, anchor, plen,
                                        horizon_days=horizon)
        log_exposure = math.log(features.exposure_from_static(static))

        # RWKV: deck embedding row, token sequence, hidden-state reuse and the
        # neural head. All off -- nothing below needs a sequence replay.
        # didx = features.deck_index(snapshot, cid, self.root_index())
        #
        # hidden = None
        # if reuse is not None and reuse.get("hidden") is not None \
        #         and reuse["n_rev"] == plen and reuse["last_ts"] == last_ts:
        #     hidden = reuse["hidden"]
        #
        # if hidden is None:
        #     start = max(0, plen - SEQ_WINDOW)
        #     toks = features.token_sequence(reviews, snapshot.crt, upto=plen)
        #     toks = toks[start:]
        #     toks = [rwkv.normalise(t, w["tok_mean"], w["tok_std"])
        #             for t in toks]
        #     hidden, _state = rwkv.run_sequence(w, toks)
        #
        # raw = rwkv.head(w, hidden, static, didx)
        # if w.get("use_offset"):
        #     # Must match training exactly: the model predicts a per-review
        #     # rate, and the expected number of reviews is added back in log
        #     # space to recover a count.
        #     raw += log_exposure
        # score = rwkv.output(w, raw)

        # Leech_Regression reads the static vector and the exposure offset:
        # one dot product, no state.
        score_lin = lin.score(static, log_exposure)
        # ``pred.score`` is NOT NULL and, with the neural column off, nothing
        # reads it -- so the row carries the regression score in both fields
        # and no hidden state. Display and sorting both go through score_lin.
        score = score_lin
        hidden = None

        flags = 0
        card = snapshot.cards.get(cid)
        if card is not None:
            # A suspended card cannot be reviewed, so it cannot be failed.
            # Arithmetic, not a prediction -- applied as an override rather
            # than a feature because suspension is not recoverable from revlog
            # and so could not be learned without train/serve skew.
            if card.get("queue") == QUEUE_SUSPENDED:
                score = 0.0
                if score_lin is not None:
                    score_lin = 0.0
                flags |= FLAG_SUSPENDED
            if self.was_reset(snapshot, cid):
                flags |= FLAG_RESET
        return (cid, score, plen, last_ts, day, hidden, None, flags,
                score_lin)

    def stale_cards(self, snapshot, day, anchor):
        """Cards whose cached score is missing or out of date."""
        cached = self.cache().all_entries()
        out = []
        for cid, reviews in snapshot.reviews.items():
            if not reviews:
                continue
            plen = prefix_len(reviews, anchor)
            if plen == 0:
                continue
            prev = cached.get(cid)
            if prev is None:
                out.append(cid)
                continue
            n_rev, last_ts, cday = prev
            if n_rev != plen or last_ts != reviews[plen - 1].ts or cday != day:
                out.append(cid)
        return out

    def refresh(self, col, progress=None, should_cancel=None, batch=200,
                limit=None, only=None):
        """Bring the cache up to date. Returns (n_scored, n_total).

        ``progress(done, total)`` is called periodically; ``should_cancel()``
        is polled so the caller can abort.

        ``limit`` caps how many cards are scored in one call. The automatic
        refresh uses it so opening the browser cannot turn into a five-minute
        wait on a cold cache; cheap work is done first so a capped run still
        makes the most progress it can.

        ``only`` restricts the work to those card ids. Without it a capped
        run scores whichever stale cards come to hand, which may be none of
        the ones on screen -- so LeechFinder passes the deck the user just
        clicked and gets that deck covered rather than an arbitrary slice.
        """
        if not self.available:
            return (0, 0)
        snapshot = self.load_snapshot(col, max_age=0.0)
        anchor = time.time()
        day = self.day_index(snapshot, anchor)
        cache = self.cache()

        todo = self.stale_cards(snapshot, day, anchor)
        scope = snapshot.cards.keys() if only is None else set(only)
        if only is not None:
            todo = [cid for cid in todo if cid in scope]
        total = len(todo)

        # Record the cards in scope that have no reviews at all. They are not
        # "pending" -- there is no sequence to read and no exposure to
        # extrapolate -- and the column says so rather than showing the same
        # placeholder as a card the worker has not reached yet. Done before
        # scoring so a cancelled run still labels them.
        try:
            cache.mark_no_history(
                cid for cid in scope
                if prefix_len(snapshot.reviews.get(cid, ()), anchor) == 0)
        except Exception:
            pass
        if limit is not None and total > limit:
            # Cards whose history is unchanged only need the head recomputed
            # (~0.2 ms); a full replay costs 10-150 ms. Do the cheap ones first.
            cached = cache.all_entries()

            def cost(cid):
                prev = cached.get(cid)
                if prev is None:
                    return 1
                reviews = snapshot.reviews.get(cid, ())
                plen = prefix_len(reviews, anchor)
                unchanged = (prev[0] == plen and plen > 0
                             and prev[1] == reviews[plen - 1].ts)
                return 0 if unchanged else 1

            todo = sorted(todo, key=cost)[:limit]

        rows = []
        done = 0
        for cid in todo:
            if should_cancel is not None and should_cancel():
                break
            reuse = cache.entry(cid)
            try:
                row = self.score_card(snapshot, cid, anchor, day, reuse=reuse)
            except Exception:
                row = None
            if row is not None:
                rows.append(row)
            done += 1
            if len(rows) >= batch:
                cache.put_many(rows)
                rows = []
            if progress is not None and done % 50 == 0:
                progress(done, len(todo))
        if rows:
            cache.put_many(rows)
        if progress is not None:
            progress(done, len(todo))
        return (done, total)

    def rebuild(self, col, progress=None, should_cancel=None):
        """Discard every cached score and recompute from scratch."""
        self.cache().clear()
        self.invalidate_snapshot()
        return self.refresh(col, progress=progress, should_cancel=should_cancel)

    # -- presentation -------------------------------------------------------

    def model_info(self):
        if not self.available:
            return "no model file"
        m = self.meta()
        bits = []
        if "val_auc" in m:
            bits.append(f"AUC {m['val_auc']:.3f}")
        if "val_precision_at_decile" in m:
            bits.append(f"precision@10% {m['val_precision_at_decile']:.3f}")
        if "trained_at" in m:
            bits.append(f"trained {m['trained_at']}")
        return ", ".join(bits) if bits else "model present"
