# Anki Leech Manager (Saga)

Browser columns for what each card is going to cost you in failed reviews,
and for what it has already cost you:

| Column | Model | Parameters | Reads |
|---|---|---|---|
| **Leech_Score** | log-linear Poisson GLM | 27 | the 26 summary features |
| **RecentIFR** | none — measured | — | the revlog, last 10 review days |
| **LifetimeIFR** | none — measured | — | the revlog, all review days |
| **Introduced_Age** | none — measured | — | the revlog, first real review |

The forecast answers:

> How many times will I press **Again** on this card over the next year, at
> my current study pattern?

Trained with a Poisson loss on the actual count of Again answers over a
**365-day** horizon. Because the output is an expected count rather than a
"worst 10%" flag, **you choose the cut-off by sorting** — nothing is baked in.

**Failures, not total reviews.** An earlier build forecast total reviews, and
it ranked young cards on short intervals at the top purely because they come
round often — a card seen 80 times a year and answered correctly 90% of the
time is busy, not a leech. Counting Again answers puts the cards that are
actually fighting you at the top.

## The two IFR columns

**IFR — Initial Fail Rate.** Of the days you saw this card, the share on
which you failed it *the first time it came up that day*. Only that first
answer counts: a card you fail at 9am and then drill four times until it
sticks is one failed day, not one fail and three passes, because the drilling
is the cost of the failure rather than evidence the card is known.

| | Window | What it is for |
|---|---|---|
| **RecentIFR** | the last 10 review days | where the card is now |
| **LifetimeIFR** | every review day | the whole track record |

Under 10 days of history, RecentIFR falls back to the lifetime figure —
there is nothing else to say. Read the two together: RecentIFR well below
LifetimeIFR is a card coming good, the other way round is one going bad, and
both high is a leech with no story.

These are ported from the **Better Leech Management** add-on
([AnkiWeb 929264386](https://ankiweb.net/shared/info/929264386)) and
deliberately produce the same numbers it did, including its two
idiosyncrasies: days are local calendar days rather than Anki's study days
(so a review after the 4am rollover is its own day), and every revlog row
counts, manual entries and set-due-dates included, which can only add a
non-failed day. `tests/test_ifr.py` pins the arithmetic down; the port was
checked row-for-row against the original's Python over several hundred
random card histories.

Both are read straight from the revlog and memoised, so they never show `…`
and never wait on the model: `—` means the card has never been reviewed.

## RWKV is switched off

This build scores by **statistical analysis only**. The sequence model — a
small RWKV-4 behind a second column, `Leech_Neural` — is commented out
throughout, not deleted:

- `leechrwkv/predictor.py` no longer imports `rwkv` or `model_io`. The deck
  embedding lookup, token sequence, hidden-state reuse and neural head are
  commented out as a block inside `score_card`, which now does the static
  feature vector plus one dot product.
- `leechrwkv/rwkv.py` and `leechrwkv/model_io.py` are left in place and simply
  never imported *by the add-on*. `FEAT_CLIP` used to be imported from
  `rwkv.py` into `linear.py`; it is now a literal there (`5.0`), with a note
  that the two must stay equal.
  - That duplication is the one thing to watch. `training/train_linear.py`
    and `training/test_linear_conformance.py` still take `FEAT_CLIP` from
    `leechrwkv.rwkv`, so the GLM is **fitted** against the value in `rwkv.py`
    and **served** against the literal in `linear.py`. They agree today; if
    you ever change one, change both, or the trainer and the add-on will clip
    features differently.
- `leechrwkv/column.py` no longer registers `Leech_Neural`, and the
  `NEURAL_KEY` branches in cell rendering, note aggregation, sorting and
  scaling are commented out.
- The *Detection method* dropdown offers one entry. A config still saying
  `"method": "neural"` falls back to `"regression"`.

Four consequences worth knowing:

- **The cache clears once.** It keys on the model files, and only `linear.json`
  is hashed now, so the first run after this change rescores every card. That
  is cheap: scoring went from a 10–150 ms sequence replay per card to one dot
  product, and no hidden state is cached.
- **The `?` marker no longer fires for decks.** Per-deck held-out accuracy
  (`deck_auc`) lives in the RWKV model file's metadata, and `linear.json` has
  no equivalent, so nothing is flagged on deck grounds any more. See *Per-deck
  accuracy* below — the underlying caveat has not gone away, only its marker.
  A `?` on a card still means what it meant: reviewed and then reset to new,
  leaving its interval stale.
- **The horizon comes from `linear.json`**, which was fitted at 365 days. The
  displayed figure is failures per year directly, with no annualising step.
- **A stale `Leech_Neural` column is self-healing.** If your saved browser
  layout still has it, Anki renders it as a blank `Add-on (neural_leech)`
  column until you next open a deck through LeechFinder, which strips it.

Everything below that measures `Leech_Neural` is kept as the record of what the
sequence model did and why the comparison was worth making. None of it is
active in this build.

## Validated across 500 collections, not just one

The models are checked on `open-spaced-repetition/anki-revlogs-10k` (727M
reviews, 10k collections) with **whole users held out** — a stronger test than
anything a single collection allows, and one needing no temporal gap. 500
users, 125 held out, 32,418 validation examples.

> The table below was measured on the earlier **reviews** target. The shipped
> model now forecasts Again answers; the cross-collection numbers for that
> target are being remeasured and this table will be replaced.

| | deviance ↓ | Spearman ↑ | MAE ↓ | prec@10% |
|---|---|---|---|---|
| **Leech_Regression** (27 params) | 3.8611 | 0.5055 | 1.934 | 0.2561 |
| Leech_Neural (22,225) *(off)* | 3.5721 | 0.5899 | 1.807 | 0.2879 |

More telling than the pooled average: over the 112 held-out collections with
enough data, the sequence model had the better Spearman on **86 (77%)**,
better deviance on 82 (73%) and better MAE on 88 (79%). Per-user Spearman
difference was mean +0.058, median +0.050, with p10 −0.044 and p90 +0.179 —
where it lost it lost slightly, where it won it won bigger. That is the
accuracy this build gives up by scoring statistically.

Details and what that dataset cannot supply are in `training/README.md`.

## Using it

1. *Tools → Leech Manager (Saga)*. Three settings sit above the tabs:
   - **Detection method** — `Statistical Regression`. One entry while RWKV is
     off; it picks which column the browser shows and which model Analyze
     scores.
   - **Ignore cards less than N days since first review** — `30` by
     default; clear the box to keep every card. Set, it drops cards first answered more recently than that
     from the deck counts, from the browser a deck opens, and from Analyze:
     a card answered a handful of times has no track record to judge and
     scores badly simply for being new. Uses Anki's `introduced:` search,
     so "first answered" means a real answer: a manual revlog entry or a
     set-due-date does not make a card look older than it is, and a card
     never answered counts as too young. The browser's search bar shows the
     filter as `-introduced:30`.
   - **Target suspension %** — `10` by default; clear the box for no
     target. Filled in, the deck tree's
     *Cards to Suspend* column shows how many more cards that deck needs
     suspended to reach the target, out of active plus already-suspended
     cards (new cards are excluded). Rounded up, capped at the active count,
     and never negative. Nothing is suspended for you.
2. **Find Leeches**, then a deck. The browser opens on that deck's active
   cards — new and suspended excluded — with four columns switched on, and
   scores them: Anki's own **Sort Field** leads, then **Leech_Score**,
   **RecentIFR**, **LifetimeIFR** and **Introduced_Age**, with the rest of
   the layout pushed right of them. The forecast first, then what actually
   happened, then how much history those had to go on. The age is whole days
   since the card's first real review, the same figure the minimum-age
   setting filters on, so a card reading 90 is exactly one a 90-day filter
   keeps. The last three are read from the revlog, not predicted, so they
   never show `…`; `—` means never reviewed.
3. Click the header to sort. Worst offenders first.
4. `…` means not scored yet. Picking the deck in LeechFinder scores it in
   full, every time, and is the only way to score on demand. A browser opened
   with the column already switched on scores in the background instead,
   capped per run, so rows there can stay `…` until you come in through
   LeechFinder.
   `—` means there is nothing to predict: the card has never been reviewed.
   Suspended cards show 0 — a card that cannot be reviewed cannot be failed.
5. `?` after a number means do not trust it: the card was reviewed and then
   reset to new, so the interval reconstructed from the revlog is stale.

The **Analyze** tab checks the ranking against what actually happened: pick a
deck and each row reports the share of your real Again answers that fell in
that slice of the ranking. Hover the ⓘ on the results column for what the
numbers mean. They look backwards — over the review log for the last 365
days — so read them as a ceiling on what suspending buys you rather than a
forecast: each card's rank is computed from its own history, which includes
the very answers being counted.

The columns land at positions 2 and 3, straight after the sort field, rather
than off the right edge of a wide table.

The columns are off until LeechFinder turns them on, so a browser opened for
anything else pays nothing for them. Once on they stay on — Anki saves the
column layout — and the browser's own right-click header menu turns them off
again.

## Analyze

LeechFinder's second tab answers the question the column cannot: *what would
suspending the worst N% actually save me?*

Pick a deck and it ranks that deck's active cards, then reports the share of
your real **Again** answers over the last 365 days that fell in each slice —
cumulative for the top 5/10/20%, and per decile below that. The window stays
open while it scores; only Anki's progress popup appears over it.

Since the model forecasts Again answers directly, this is a like-for-like
test of the ranking. It is still a backtest over history the model was
trained on, so the percentages run high.

Small slices are noisy: the top 5% of a 340-card deck is 17 cards, and a
single card with a bad fortnight moves that number by several points. Read
the deciles when the headline and the deck's size disagree.

*Tools → Leech Manager (Saga) → What do these numbers mean?* explains the model,
`Leech_Regression`'s actual coefficients, and per-deck reliability.

## Why the regression is a model worth shipping on its own

`Leech_Regression` -- the model behind the **Leech_Score** column -- is
deliberately simple: 27 parameters, no review sequence,
no deck term. That is what makes it the one to fall back to.

**It was the bar.** If the RWKV could not beat a 27-parameter linear model, its
complexity was not earning anything. On held-out cards of this collection,
forecasting **reviews** over 365 days — the earlier target, kept here because
the comparison is what the section is about:

| | deviance ↓ | Spearman ↑ | MAE ↓ | AUC | prec@10% |
|---|---|---|---|---|---|
| **Leech_Regression** | 42.78 | 0.7403 | 39.48 | 0.7527 | 0.3250 |
| Leech_Neural *(off)* | 37.38 | 0.7956 | 37.23 | 0.7570 | 0.3781 |

The shipped model forecasts Again answers instead; its numbers are in
*What do these numbers mean?* and the coefficients below are the earlier
target's.

**It is inspectable.** Its coefficients are on standardised features, so their
magnitudes compare directly — the single genuinely readable part of this
add-on, and now the whole of it. The strongest, from *Model info*:

```
 +0.555  log_interval          +0.295  fail_streak
 +0.349  log_shrink_count      -0.285  log_n_reviews
 -0.317  expected_reviews      -0.260  log_days_since_last
 +0.309  lifetime_fail_rate    -0.237  correct_streak
```

`log_shrink_count` ranking second is worth noting — that's the "how often did
FSRS cut this card's interval" feature, and it is doing real work.

**It degrades gracefully.** One global rule applies everywhere: with no deck
term it cannot learn a deck-specific inversion the way a learned embedding
can, which is exactly what went wrong on this collection's thin decks (see
*Per-deck accuracy*). The trade is that decks with different base rates are
systematically mis-levelled, since the rate scaling is global rather than per
deck.

**What switching RWKV off costs.** Where the two models differed sharply, the
review sequence was saying something the aggregates miss — and the gap was
largest exactly where it matters:

| Suspend | **Leech_Regression** | Leech_Neural *(off)* |
|---|---|---|
| top 1% (10 cards) | 333 failures (10.3%) | 797 (24.6%) |
| top 5% (50 cards) | 1,457 (45.0%) | 1,520 (46.9%) |
| top 10% (100 cards) | 2,057 (63.5%) | 2,190 (67.6%) |

At the very top the neural model found **2.4x** more failure load; by the top
5% the two had nearly converged. So acting on a broad slice loses almost
nothing here; acting on a handful of cards is where the regression is weakest.
Prefer the top 5% over the top 1% as your working slice.

## Suspending time-wasters

This is what the column is for. Ranking by the column and acting on the top N
(measured on the earlier failures/180d model, whose decision curve is the one
actually computed per distinct card — these are the sequence model's figures,
and the table above says how much lower the top-1% row runs without it):

| Suspend | cards | failures avoided over 180d | share of all failures |
|---|---|---|---|
| top 1% | **10** | 797 | **24.6%** |
| top 2% | 20 | 994 | 30.7% |
| top 5% | **50** | 1,520 | **46.9%** |
| top 10% | 100 | 2,190 | 67.6% |
| top 25% | 250 | 2,692 | 83.1% |

Suspending **10 cards out of 998 removes about a quarter** of your failures,
and 50 cards removes nearly half. The distribution is extremely top-heavy, so
a narrow, high-confidence slice does most of the work — there is no need to
suspend a whole decile.

Two things to keep in mind. The model predicts what happens **if you keep
studying the card**, which is the right quantity for deciding whether to
suspend it. And it knows nothing about whether a card is *worth* the cost —
core vocabulary you keep failing is still worth keeping. Treat the column as a
sorted worklist you confirm, not an automated action.

## How well it works

Validated on 462 **held-out cards** (25% of this collection), scored at all
24 anchors — 6,812 card-observations, mean 63 reviews per card per year.

| | deviance ↓ | Spearman ↑ | MAE ↓ | prec@10% |
|---|---|---|---|---|
| **Leech_Regression** (27 params) | 42.78 | 0.7403 | 39.48 | 0.3250 |
| Leech_Neural (22,225) *(off)* | 37.38 | 0.7956 | 37.23 | 0.3781 |

Reviews are a far better-posed target than the failures this used to predict:
96% of card-observations are non-zero here against 40% for failures, which is
why Spearman is 0.80 rather than 0.66. A review count is driven mostly by
scheduling; a failure count needs the schedule *and* the lapse to coincide.

## The level is uncertain; the ranking is not

This is the most important caveat, and it is a property of your collection
rather than of the model.

Your study behaviour is **not stationary**. Measured across the full history:

| period | failure rate per review | reviews/card/month | failures/card/180d |
|---|---|---|---|
| 2024-12 – 2025-06 | 47–63% | ~15 | 29–46 |
| 2025-07 – 2026-03 | 18–36% | ~4 | 3.3 → 1.26 |
| 2026-04 – 2026-10 | 44–56% | ~2.6 | 2.94 |

Two independent things moved: your per-review failure rate swung **63% → 18%
→ 56%**, and your reviewed-card population grew **6x** (644 → 3,994) as new
cards matured. Together that is a ~30x swing in failures per card.

Training with a **time-based** holdout instead of a card-based one makes the
consequence stark:

| split | deviance | Spearman |
|---|---|---|
| card-disjoint (same anchors both sides) | **12.46** | **0.663** |
| time-disjoint (recent anchors held out) | 202 | 0.42 |

Across a regime change the model cannot predict the *level* at all — but
Spearman 0.42 says the *ordering* still largely transfers. So: trust the sort
order, treat the absolute number as "at roughly your current pattern", and
retrain when your habits change.

Three mitigations are built in.

**An exposure offset.** The model is a Poisson GLM with
`log E[failures] = log(expected_reviews) + x·β`, so it learns a per-review
failure *rate* (bounded, comparatively stable) while the near-deterministic
exposure term is supplied rather than learned. That absorbed the
population-growth factor entirely. It cannot absorb the failure-rate swing.

**The level is calibrated on the recent regime only** — the last 3 validation
anchors, not all 37. This was worth about 9x. Fitted over the whole history,
`Leech_Regression` predicted ~53 failures/year per card where the most recent
complete window actually produced ~6; the history is dominated by the old
high-failure era, so averaging over it gives the wrong level for today.
Restricted to recent anchors it lands on predicted 2.235 against observed
2.235. The trade is deliberate: all-anchor deviance *worsens*, because the
model is now tuned to the regime you are actually in rather than averaged
over one you have left.

**Scaling is monotone**, so none of the above changes the sort order — only
the numbers printed in the cells.

## How it works

Per card, 26 static summary features are reconstructed from the review log as
of the prediction moment, standardised and clipped, then put through a
log-linear Poisson GLM: one dot product, 27 parameters, plus the exposure
offset. There is no review sequence and no hidden state to carry.

*Switched off:* that sequence used to go through a small RWKV-4 (`d_model=32`,
2 layers, ~22k parameters), whose final state was concatenated with the same
26 static features and a learned root-deck embedding and scored by an MLP
head. RWKV was chosen for its recurrent form — state is a fixed-size tuple per
layer, so advancing one review is O(1) and the add-on could cache state per
card rather than replaying history on every refresh. With it off, the cached
`hidden` column is written as NULL and every card is the cheap case.

Nothing is computed on the UI thread. The column reads
`user_files/cache.db`; a background job keeps it current. Entries are
invalidated by new reviews, by the Anki day rolling over (several features are
relative to today), and by a new model file.

No dependencies — the serving path is pure Python, so it runs in Anki's
bundled interpreter, which has no numpy. Training needs numpy and runs
separately; see `training/README.md`.

## Your variables

The five you asked for are all in, plus some I added after measuring them.

| Your variable | Where it lives |
|---|---|
| Parent (root) deck | **Not used in this build.** It was a learned 8-dim embedding over the 9 root decks (3 of them actually trained — see per-deck accuracy), and the embedding belongs to the sequence model; the GLM has no deck term at all |
| Review history (dates/ratings) | Summarised, not sequential: counts, rates, trends, streaks, intervals and durations over the whole log and over recent windows. The per-review sequence (rating, type, elapsed days, intervals, duration, time of day — 23 dims per review) was the RWKV's input and is off |
| Is improving? | Two explicit trends — 30-day vs 31–90-day failure rate, and mean rating of the last 10 vs the previous 10 |
| Recent fail rate (30d) | `recent30_fail_rate`, `recent7_fail_rate`, counts alongside |
| Total fail rate | `lifetime_fail_rate`, `log_total_fails` |

One measured warning about your third variable: **"is improving" turned out to
carry almost no signal on its own.** `trend_fail_rate` scored AUC 0.485 — no
better than a coin — and `fail_streak` 0.524. What predicts is the *level* of
recent failure (`recent30_fail_rate`, AUC 0.766), not its *direction*. The
features are still in the model, where the fit can combine them, but do not
expect trend-style features to carry much weight.

### Is total fail rate different from FSRS difficulty?

**Yes — keep both.** Measured on your collection (4,357 cards with FSRS state
and ≥5 reviews): Spearman correlation 0.67. Related, not interchangeable.

The reason is saturation. 2,876 of those 4,357 cards sit at difficulty > 9 —
FSRS deliberately damps and bounds difficulty, so it piles up against the
ceiling and stops discriminating. Within that saturated band, observed fail
rate still varies with a standard deviation of ~0.17. Difficulty is a
*model-implied* fragility; fail rate is *observed* frequency.

Neither is actually used as a feature, though — see the leakage note below.

### What I added

- **Expected reviews inside the horizon** (from the interval) and
  **days until due**. The strongest signals by a distance: a card that is not
  scheduled to come up cannot lapse. `expected_reviews` alone scores AUC 0.78.
- **Interval ratio per review** — FSRS cuts intervals hard on a lapse, so
  shrinkage is the signature of a card going leechy.
- **Sibling failure rate** — other cards of the same note failing, which
  catches interference between siblings.
- **Answer duration vs the card's own running mean** — slow answers precede
  failures.
- **Streaks** (consecutive correct, consecutive failed) and
  **relearning state**.
- **Time of day** relative to your 4am rollover — late-night reviews fail more.
- **Desired retention** per deck, which varies across your presets (0.7–0.9)
  and changes how often a card resurfaces.

Deliberately *not* used: FSRS difficulty and stability, and anything else
time-varying from the `cards` table. Those reflect reviews that happened after
any historical anchor, so training on them leaks the future — a first pass
scored AUC 0.94/0.98 on exactly that leak. Everything the model sees is
reconstructed from `revlog` as of the prediction moment.

Also not used: card suspension. It is not recoverable historically, so using it
would skew training against serving. A suspended card simply won't accrue
failures, and the model's interval-based features already push it down.

## Per-deck accuracy, and the `?` marker

**The deck-level `?` does not appear in this build.** It was driven by
`deck_auc` in the RWKV model file's metadata, written by
`training/evaluate.py --update-meta`, and `linear.json` carries no equivalent.
The caveat below is therefore unmarked rather than resolved — read it as
applying to the numbers you see. (A `?` on a card still means it was reviewed
and then reset to new, leaving its interval stale.)

Only **three of your nine root decks** were ever verified. This is the main
cost of the 180-day horizon and worth understanding before trusting a number.

| Root deck | val examples | Spearman | prec@10% |
|---|---|---|---|
| `2 - Japanese` | 15,727 | 0.659 | 0.422 |
| `.📞 Cell` | 398 | 0.658 | **0.744** |
| `1 - Chinese` | 177 | 0.462 | 0.389 |
| `📂 Archived` | 416 | **−0.001** | 0.042 |
| `zAUDIOCARDS`, `z - Mandarin eINK`, both mining inboxes, `. Current Pre-Learn` | **0** | not measured | — |

Six of the nine fell below a Spearman of 0.20, for two different reasons:

- `📂 Archived` was measured at **−0.001** — pure chance. It accrues almost no
  failures, so there is nothing to rank.
- The other five have **zero validation examples**, because a 180-day horizon
  puts the latest usable anchor at 2026-04-28 and those decks have no review
  history before it.

Unmeasured was flagged the same as measured-and-bad, deliberately: "we could
not check this" is not evidence of correctness. `zAUDIOCARDS` is the one most
worth revisiting — it was measurable under the 30-day model and scored *below*
chance there (AUC 0.435), so it has a genuine problem, not just missing data.
Shortening the horizon or waiting for those decks to accumulate history would
bring them back into scope.

One thing the GLM does change here: having no deck term, it cannot learn a
deck-specific inversion, which is what produced a *below-chance* ranking in
the first place. Its failure mode on a thin deck is a mis-levelled number, not
a reversed order.

*Tools → Leech Manager (Saga) → Model info* lists what metadata the active model file
carries.

Regenerate the per-deck measurements after retraining — note that this reads
and writes the RWKV model file, so it only applies if you switch RWKV back on:

```bash
python -m training.evaluate --dataset training/dataset.pkl --model user_files/model.json --update-meta
```

`📂 Archived` and `z - Mandarin eINK` had zero failures in the whole validation
period, so there is nothing to score and no AUC to compute. The model
correctly predicts near-zero there.

## Caveats

- **Statistical only.** The sequence model is off, and the *Why the regression*
  table above quantifies what that costs: little across a broad slice, a lot
  at the very top of the ranking.
- **No per-deck reliability marker.** See *Per-deck accuracy* — six of nine
  root decks are unverified and nothing on screen says so any more.
- **It leans on exposure, and now says so.** The target *is* review count, so
  "how often will this card come up" is the question rather than a confound.
  It is not a difficulty measure at all any more; for that, switch the target
  back to failures (`--count failures`).
- **The absolute number is soft.** See *The level is uncertain* above. Use it
  for ordering and for coarse thresholds, not as a forecast.
- **One deck dominates, and the 365-day horizon made that worse.** A year-long
  forward window forces every anchor into this collection's first year, when
  only two root decks had reviewed cards — so 24 anchors over 1,849 cards
  instead of 37 over 3,994, and **seven of nine** root decks unverified. If
  deck coverage matters more to you than the unit, rebuild with
  `--horizon 180` and let the column annualise.
- **It assumes you keep studying the card.** The forecast is conditional on
  the card continuing to come up. With a large backlog and skipped reviews the
  actual count lands below the prediction — the exposure offset uses
  *scheduled* exposure, not your adherence to it.
- **Retrain as your collection grows.** The model is fitted to this
  collection's habits, not a general one. Rebuild and retrain every few
  months — `training/README.md` has the pipeline, and fitting the GLM alone is
  much less work than the sequence model was.

## Model files

`user_files/` holds:

| File | Column | What it is |
|---|---|---|
| `linear.json` | Leech_Regression | **active** — 27-parameter Poisson GLM, 365-day expected failure count, card-split |
| `model.json` | — | *inert while RWKV is off* — RWKV, 180-day expected count, card-split |
| `model_count180_timesplit.json` | — | same RWKV target, time-split; the drift estimate |
| `model_binary30d.json` | — | the earlier 30-day "worst 10% of deck" classifier |

Swap the active model by copying a GLM over `linear.json`; the add-on reads
`output_mode`, `horizon_days` and `annualise` from the file and adapts the
column (count vs percentage), so nothing else needs changing. Deleting
`linear.json` leaves nothing to score with in this build — LeechFinder says so
rather than scoring.

The cache keys on `linear.json` alone now, so changing it clears the cache and
forces a rescore. The `model_*.json` files are not read at all, and editing or
removing them changes nothing until RWKV is switched back on.

## Layout

```
src/                       the add-on; what the build zips up
  __init__.py              add-on entry: menu, hooks, background refresh
  leechrwkv/
    schema.py              constants, normalised Review record
    ifr.py                 RecentIFR / LifetimeIFR, read from the revlog
    source.py              collection -> Snapshot (sqlite and anki adapters)
    features.py            token + static features  [shared by train & serve]
    labels.py              failure counts and the top-decile diagnostic
    linear.py              pure-Python GLM (Leech_Regression)  [active]
    rwkv.py                pure-Python RWKV forward             [not imported]
    model_io.py            JSON weight format for rwkv.py       [not imported]
    cache.py               scores, state, and flags
    predictor.py           orchestration; RWKV path commented out
    column.py              the browser columns and the sorting detour
  training/                numpy training, tests, docs  [left intact]
  user_files/
    linear.json            Leech_Regression coefficients (3 KB)
    model.json             RWKV weights (unused in this build)
    cache.db               prediction cache
```

`features.py` is imported by the add-on and both training scripts, so the
model and both code paths see identical inputs — that is what keeps training
and serving from drifting apart. `test_linear_conformance.py` enforces it for
the GLM. `test_conformance.py` covers the RWKV (numpy vs pure Python, agreeing
to 3e-16); it imports `rwkv.py` and `model_io.py` directly rather than through
the add-on, and neither was modified, so it is unaffected by this change —
though it needs numpy and was not run here.

Nothing under `training/` was touched. `train_linear.py` and `ablate_linear.py`
are the statistical half; `train.py`, `model_np.py` and `autograd.py` train the
RWKV and remain the way back if you want it.
