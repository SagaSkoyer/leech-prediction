## Anki Leech Manager (Saga)

Entry point: *Tools → Leech Manager (Saga)*. Pick a deck under **Find Leeches** and the
browser opens on that deck's active cards — new and suspended excluded, the
same set the dialog counts — with all four columns switched on. The
prediction column forecasts how many times you will press **Again** on each
card over the next year:

- **Leech_Score** — a 27-parameter log-linear regression on the summary
  features only: statistical analysis, no review sequence.

Next to it, two columns of what actually happened — measured from your
revlog, not predicted:

- **RecentIFR** — of the last 10 days you saw the card, the share on which
  you failed it the first time it came up that day. Under 10 days of
  history it falls back to the lifetime figure.
- **LifetimeIFR** — the same share over every day the card has been
  reviewed.

Only the first answer of each day counts, so drilling a card until it sticks
reads as one failed day rather than one fail and three passes.

The columns bake in no cut-off — you pick one by sorting.

**Leech_Neural** — the trained RWKV (22,225 parameters), which read your
full review sequence — is switched off in this build. The code is commented
out rather than deleted, so it can come back.

Failures rather than total reviews: counting reviews ranks young cards on
short intervals at the top just for coming round often, while counting Again
answers finds the cards that are actually hard.

LeechFinder's **Analyze** tab checks a model's ranking against the Again
answers you actually gave: pick a deck and it reports what share of the last
365 days of failures fell in the worst 5/10/20% and in each decile. It is a
backtest over history the models were trained on, so the percentages run
high.

The columns land straight after the sort field. They are
off until LeechFinder turns them on, so a browser opened for
anything else pays nothing for them. They stay on afterwards, since Anki saves
the column layout; the browser's right-click header menu turns them off again.

### Settings

- **auto_refresh_on_browser_open** — quietly bring predictions up to date
  whenever the browser opens *with these columns showing*, capped so a cold
  cache cannot stall it. Turn off if you would rather refresh by hand from
  *Tools → Leech Manager (Saga)*.
- **annualise** — rescale the horizon count to a year. With a 365-day
  horizon the multiplier is 1.0, so this does nothing; it matters only for
  a model built at a shorter horizon.
- **show_as_percent** — only applies to the older probability-style model.
- **refresh_after_review_session** — drop the cached collection snapshot when
  you finish reviewing, so the next refresh sees the reviews you just did.
- **method** — which model LeechFinder uses. Only `"regression"` is
  available while RWKV is off; `"neural"` from an older config falls back to
  it. Set from the *Detection method* dropdown.
- **target_suspend_pct** — the *Target suspension %* box, stored as typed.
  Defaults to `"10"`; clear the box for no target. It drives the deck tree's
  *Cards to Suspend* column and nothing else: the add-on never suspends
  anything itself.
- **min_age_days** — the *Ignore cards less than N days since first review*
  box, stored as typed. Defaults to `"30"`; clear the box to keep every card.
  Set, it drops cards first answered more recently than that from the deck
  counts, from the browser a deck opens, and from Analyze. Implemented with Anki's own `introduced:`
  search, which counts real answers only (revlog `type` 0-3 with `ease` 1-4,
  measured back from the scheduler's day rollover), so a manual entry or
  set-due-date does not make a card look older than it is, and a card never
  answered counts as too young.
- **columns_cleared** — internal. Set the first time the add-on strips its own
  columns out of a saved browser layout, so upgrading from a build that left
  them on lands on the new default once rather than on every profile open.

### Reading the columns

- `…` means the card has not been scored yet. Picking the deck in
  LeechFinder scores that deck, which is usually what you want; *Refresh
  predictions* works through the whole collection instead, capped per run so
  it cannot stall.
- `—` means there is nothing to predict: the card has never been reviewed, so
  there is no sequence to read and no exposure to extrapolate. Most of a new
  deck looks like this.
- Both prediction columns show whole numbers. The underlying value keeps
  its precision — sorting orders on that, so two cards both showing `22`
  still come out in the right order.
- **Introduced_Age** is not a prediction: it is whole days since the card's
  first real review, straight from the revlog. It never shows `…`, and `—`
  means the card has never been reviewed. Sorts ascending by default, since
  the reason to sort by it is to find the young cards.
- `?` after a number means do not take it at face value: either that root deck
  scored at or below chance on held-out data (or could not be measured at
  all), or the card was reviewed and then reset to new, which leaves its
  interval stale and its exposure estimate far too high.
- A card with no review history gets no score — there is nothing for a model
  of review history to read. Suspended cards score 0, since a card that
  cannot be reviewed cannot be reviewed again.
- Scores are recomputed when the card gets new reviews **and** when the Anki
  day rolls over, because several inputs are relative to today.

Click the column header to sort by it. Sorting within one deck is the most
meaningful comparison; `-deck:"📂 Archived"` in the search box is a quick way
to keep parked decks out of the ranking.

### What it is not

**Trust the ordering more than the number.** Measured across this
collection's own history, per-card volume swings roughly 30x as study habits
change, so the absolute level assumes your recent pattern
continues. Across a regime change the ranking still largely transfers
(Spearman 0.42) while the level does not.

It is also conditional on your continuing to study the card — expected
reviews assume it keeps coming up on schedule — and it knows nothing about
whether a card is *worth* the cost. Run `python -m training.model_report`
for held-out accuracy, the baseline it was measured against, and per-deck
reliability.
