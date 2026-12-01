"""The plain-language model report, as a terminal command.

This was a dialog behind a "What do these numbers mean?" button in
LeechFinder. The button is gone -- the add-on's UI is the deck list and the
Analyze table, and nothing else -- but the content is still the only place
that lists which decks get a '?' and what the two columns actually mean, so
it lives here instead of being deleted.

    python -m training.model_report
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from leechrwkv.predictor import Predictor  # noqa: E402

ADDON_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USER_FILES = os.path.join(ADDON_DIR, "user_files")
MODEL_PATH = os.path.join(USER_FILES, "model.json")
LINEAR_PATH = os.path.join(USER_FILES, "linear.json")
CACHE_PATH = os.path.join(USER_FILES, "cache.db")

PRED = Predictor(MODEL_PATH, CACHE_PATH, linear_path=LINEAR_PATH)


def report():
    """Plain-language explanation of the two columns.

    Deliberately not a metrics dump. The numbers that belong here are the
    ones that change what the user does: what the column means, how well the
    ranking holds up on cards the model never saw, and which decks to
    distrust. Deviance, coefficients and the training-set baselines live in
    training/README.md where they belong.
    """
    if not PRED.available:
        print("\n".join([
            "No model is loaded, so both columns will stay empty.",
            "",
            "Expected a model file at:",
            MODEL_PATH,
        ]))
        return

    meta = PRED.meta()
    lin = PRED.linear()
    cached = PRED.cache().count()
    horizon = meta.get("horizon_days", 365)
    mode = meta.get("count_mode", "reviews")

    L = []
    L += [
        "WHAT THE TWO COLUMNS MEAN",
        "",
        "Both answer the same question for each card: how many times will I",
        "press Again on this card over the next year, if I keep studying the",
        "way I do now?",
        "",
        "A card showing 40 is one you will fail about 40 times in a year. A",
        "card showing 2 is fine. Sort by the column and the cards at the top",
        "are the ones actually fighting you.",
        "",
        "Failures, not total reviews. Counting reviews would push young cards",
        "to the top just for coming round often; counting failures puts the",
        "cards you keep getting wrong there instead.",
        "",
        "They are two different methods, not two opinions worth averaging:",
        "",
        "  Leech_Neural       reads the card's whole review history in",
        "                     order -- every rating, gap and interval change.",
        "  Leech_Regression   reads 26 summary numbers instead. Much simpler,",
        "                     and the bar the first one has to beat.",
        "",
        "Where the two disagree sharply, something in the *order* of that",
        "card's history matters that a summary cannot see.",
        "",
        "",
        "HOW MUCH TO TRUST THEM",
        "",
        "Measured on cards the models were never trained on.",
        "",
        "Ranking quality, 0 = coin flip, 1 = perfect ordering:",
    ]
    sp_n = meta.get("val_spearman")
    sp_l = (lin.meta.get("val_spearman") if lin is not None else None)
    L.append(f"  Leech_Neural       {sp_n:.2f}" if sp_n is not None
             else "  Leech_Neural       not measured")
    L.append(f"  Leech_Regression   {sp_l:.2f}" if sp_l is not None
             else "  Leech_Regression   not measured")
    mae = meta.get("val_mae")
    if mae is not None:
        L += ["",
              f"Typical miss on the number itself: about {mae:.0f} failures",
              "per card. Trust the ordering more than the exact figure --",
              "across this collection's history, per-card failure volume has",
              "swung roughly 30x as study habits changed, so the level",
              "assumes your recent pattern continues.",
              ]
    L += [
        "",
        "The Analyze tab is the honest test: it checks the ranking against",
        "the Again answers you actually gave, deck by deck.",
        "",
        "",
        "READING A CELL",
        "",
        "  12.4   expected Again answers over the next year",
        "  0      suspended -- a card you cannot see cannot be failed",
        "  ...    not scored yet; pick the deck under Find Leeches",
        "  -      nothing to predict; the card has never been reviewed",
        "  12.4?  do not trust this one, see below",
        "",
        "",
    ]

    deck_auc = meta.get("deck_auc") or {}
    if deck_auc:
        thresh = float(meta.get("reliable_auc_threshold", 0.60))
        weak = sorted(n for n, a in deck_auc.items() if a < thresh)
        if weak:
            L += ["DECKS WHERE THE NUMBER IS MARKED '?'", ""]
            L += [f"  {n}" for n in weak]
            L += ["",
                  "On held-out cards these decks scored at or near chance, or",
                  "there was not enough history to measure them at all. The",
                  "number still shows, with a '?', so you can see it is a",
                  "guess.",
                  ""]
        else:
            L += ["Every deck measured above chance on held-out cards.", ""]
    else:
        L += ["Per-deck accuracy has not been measured yet.",
              "  python -m training.evaluate --update-meta", ""]

    L += [
        "",
        "DETAILS",
        "",
        f"  Forecast horizon   {horizon} days, counting {mode}",
        f"  Trained            {meta.get('trained_at', 'unknown')}",
        f"  Trained on         {meta.get('source', 'this collection')}",
        f"  History per card   up to {meta.get('seq_window', '?')} reviews",
        f"  Cards scored now   {cached:,}",
    ]
    print("\n".join(L))


if __name__ == "__main__":
    report()
