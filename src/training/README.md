# Training the Leech RWKV models

> **Nothing here changed, but the add-on did.** The RWKV path is commented out
> in the add-on, which now serves `Leech_Regression` only — see the main
> `README.md`. Both pipelines below still work, and `train.py` is still how
> you would produce a `model.json` if you switch the sequence model back on;
> it is just not read while RWKV is off. One hazard to know about:
> `train_linear.py` and `test_linear_conformance.py` import `FEAT_CLIP` from
> `leechrwkv.rwkv`, while the add-on now reads a literal copy in
> `leechrwkv/linear.py`. Both are `5.0`; keep them equal or the GLM will be
> fitted and served with different clipping.

Two models feed the two columns, both predicting the same quantity:

| Column | Script | Model |
|---|---|---|
| `Leech_Regression` | `training/train_linear.py` | Poisson GLM, 27 parameters |
| `Leech_Neural` *(not served)* | `training/train.py` | RWKV-4, 22,225 parameters |

They share the dataset, the horizon, the split, the exposure offset and the
feature code, so their numbers are directly comparable — which is the point:
`Leech_Regression` was the bar the neural model had to clear, and is now the
model the add-on ships.

Two targets are supported. `--target count` is the shipped one.

## count (default)

> How many times will this card be failed over the next **180 days**?

Trained with a **Poisson loss** on the raw failure count, so the output is an
expected count supporting absolute thresholds. Over the 180-day horizon 40% of
examples are non-zero, mean 8.41, p90 18, p99 139, max 835 — badly
overdispersed, which is why Poisson is used as a quasi-likelihood for the mean
rather than as a distributional claim. Nothing reports a predictive interval,
so the wrong variance costs nothing, and negative binomial would need
lgamma/digamma in the autodiff for no gain in the point estimate.

### The exposure offset matters a lot

`log E[failures] = log(expected_reviews) + x·β`. Failures decompose as
exposure × per-review failure rate; the first factor is near-deterministic
from the interval, so it is supplied as a fixed offset and the model learns
only the second, which is bounded in [0,1] and far steadier.

Without it, the first training run produced a Poisson baseline with **MAE 229
against a validation mean of 1.77** — it had learned the training era's scale.
`use_offset` is stored in the model file and the add-on applies the identical
offset at serving; `features.exposure_from_static` is the single shared
definition.

## binary (`--target binary`)

> Probability of landing in the **worst 10%** of the root deck.

Kept for comparison. "Failures" means every real `Again` press — review *and*
relearning failures. Anki's `cards.lapses` only tallies the former, and using
it alone makes the label unusable: the decile boundary lands on 0 or 1 and
50–280 cards tie on it. Counting all real failures cuts ties to 3–13.

A card is positive only if it ranks top-10% **and** has ≥1 failure, so a
quiet month drops the positive rate below 10% rather than sweeping in
thousands of untouched cards.

**The count target is what makes the RWKV worth its complexity.** On the binary
label it beat static-feature logistic regression by +0.031 AUC and +0.004
precision@10% (noise). On counts it wins by −25% deviance and +0.070 Spearman.
A binary label discards magnitude, which is exactly what the recurrence is
good at.

## Validated on anki-revlogs-10k

The single-collection numbers below rest on one person's habits. The
`open-spaced-repetition/anki-revlogs-10k` dataset (727M reviews, 10k
collections) gives a far stronger test, and one that needs no temporal gap:
**hold out whole users**.

```bash
python training/build_dataset10k.py --root "<.../anki-revlogs-10k>" \
    --out training/ds10k.pkl --users 500 --max-cards-per-user 150 \
    --horizon 365 --count reviews --active-within 365

python -m training.train_linear --dataset training/ds10k.pkl \
    --out training/linear10k.json --target count --split user --calib-anchors 0
python -m training.train --dataset training/ds10k.pkl \
    --out training/model10k.json --target count --split user \
    --calib-anchors 0 --epochs 5 --lr 2.5e-3 --wd 3e-4 --neg-ratio 1.0
python -m training.compare10k --dataset training/ds10k.pkl \
    --neural training/model10k.json --linear training/linear10k.json
```

500 users, 116,921 examples, 47,465 cards; 125 users (32,418 examples) held
out. Target: reviews over 365 days, mean 1.85.

| | deviance ↓ | Spearman ↑ | MAE ↓ | AUC | prec@10% |
|---|---|---|---|---|---|
| Leech_Regression (27 params) | 3.8611 | 0.5055 | 1.934 | 0.7299 | 0.2561 |
| **Leech_Neural** (22,225) | **3.5721** | **0.5899** | **1.807** | **0.7539** | **0.2879** |

Both calibrate to the observed mean exactly (1.847).

The pooled figures could hide a model that wins on a few big collections and
loses elsewhere, so `compare10k.py` also reports per-user wins over the 112
held-out users with enough data:

| Neural better on | users |
|---|---|
| Spearman | 86/112 (77%) |
| deviance | 82/112 (73%) |
| MAE | 88/112 (79%) |

Per-user Spearman difference: mean +0.058, median +0.044, **p10 −0.046**, p90
+0.173 — where the sequence model loses it loses slightly, where it wins it
wins bigger. That asymmetry is the real argument for it.

Unlike the single collection, this did **not** overfit by epoch 3: validation
deviance improved through epoch 4 (3.96 → 3.75 → 3.63 → 3.61) before turning.
500 independent collections carry far more information than 37 anchors over
one.

### What the dataset cannot supply

See `leechrwkv/source10k.py`. It has no scheduled interval or ease factor, so
`ivl`/`last_ivl` are filled from *realized* gaps (this review's
`elapsed_days` and the previous one's), which keeps `ivl_ratio` and
`log_shrink_count` meaningful and keeps the exposure offset computable;
`factor` and `desired_retention` become dead features. Deck *identity* cannot
transfer across users, so every card gets deck index 0 and the embedding
degenerates to a bias — deck statistics and note siblings still work. There is
no card state, so suspension and reset-to-new cannot be detected.

That makes the 10k result a measure of the *sequence-plus-summary* model
without deck identity. The single-collection model additionally has a real
deck embedding.

## Features are standardised *and clipped*

`FEAT_CLIP = 5.0` in `leechrwkv/rwkv.py`, applied identically in
`rwkv.normalise`, `linear.linear_predictor`, `train.make_batches` and
`train_linear`. It changes nothing for in-range inputs — the models' metrics
moved by <0.003 when it was added — and it exists because of a real failure:

`desired_retention` is read from deck options, which plain sqlite cannot
reach. `source.load_from_sqlite` used to fall back to a flat 0.9 silently,
while training saw real per-deck values of 0.7-0.9. That is ~7 standard
deviations out of distribution, and against a large fitted coefficient it
contributed **+21.8** to the linear model's predictor and pinned every single
card at `exp(8)`, the output ceiling. The add-on itself was never affected —
it reads deck options through the anki library — but the *test harness* was,
so the tests were validating a configuration no user has.

Two fixes, both worth keeping: `load_from_sqlite` now takes a `retention` map
and the tests pass `deck_meta.json`, and the clip bounds the damage any future
out-of-range feature can do. A linear model has no saturating nonlinearity, so
without the clip one bad feature scales the output without limit.

Adding the clip also *improved* the own-collection model enough to flip two
metrics: it had been losing to the linear baseline on AUC and precision@10%
and now wins both.

## Non-stationarity: read this before trusting any level

Failures per card per 180 days range from **29–46** (early 2025) to **1.26**
(early 2026). Two causes: per-review failure rate swung 63% → 18% → 56%, and
the reviewed-card population grew 6x as new cards matured.

Consequence for validation design:

| split | deviance | Spearman |
|---|---|---|
| `--split card` (held-out cards, same anchors) | 12.46 | 0.663 |
| `--split time` (recent anchors held out) | 202 | 0.42 |

The time split is the better test *in principle* but here it mostly measures
the regime change. Both are supported; the shipped model uses `card`, and the
time-split model is kept alongside as the drift estimate. Post-hoc rate
scaling does rescue the level even on the time split (mean 104.3 → 1.73 against
observed 1.77), which is why it is applied unconditionally.

A second consequence: a 180-day horizon puts the latest usable anchor at
2026-04-28, which **excludes every deck started after that** — five of nine
root decks have zero examples and untrained embedding rows. `evaluate.py`
flags them.

### Calibrate the level on the recent regime, not the whole history

Both models fit their output level (`--calib-anchors`, default 3) on the most
recent validation anchors only. This is not a detail; it was worth ~9x.

Fitted over all 37 anchors, the linear model's live predictions came out
around **53 failures/year per card** when the most recent complete window
actually produced **~6**. The history is dominated by the old high-failure
era, so an average over it is simply the wrong level for today. Restricting the
fit to the recent anchors brings it to predicted 2.235 against observed 2.235
on that regime.

The trade is visible and deliberate: all-anchor deviance *worsens* (16.5 →
21.7 for the linear model) because the model is now tuned to the current
regime instead of averaged across a non-stationary history. Being right about
now is what the column is for. Judge these models on recent-regime numbers;
the all-anchor figures are reported too, but they average over study
behaviour that no longer applies.

Scaling is monotone, so none of this affects ranking.

## The leakage trap

Features must be computable from the review history **as of the anchor**.

An early pass read FSRS difficulty and stability straight off the `cards`
table at historical anchors and scored AUC 0.94 and 0.98. Those numbers were
leakage: the memory state stored on a card today reflects reviews that happened
*after* the anchor. Leak-free, the same signals are worth about 0.78.

So nothing here reads anything time-varying from the `cards` table. Intervals
and due dates are reconstructed from `revlog`, which records the interval
assigned by each review. The sequence model is handed the raw rating history
and left to learn its own notion of difficulty — which is the point of using a
recurrent model rather than hand-engineering one.

Non-reviews are dropped throughout: `revlog` rows with `ease = 0` or
`type ∈ {4, 5}` are manual reschedules, not reviews. In this collection that
is 144k of 551k rows.

## Regenerating the training artifacts

`col_copy.anki2` (~48 MB) and `dataset.pkl` (~96 MB) are **not kept in the
repo** — a duplicate of the collection does not belong inside an add-on folder.
Steps 0–2 below recreate both in about two minutes whenever you want to
retrain.

## Pipeline

Two interpreters are involved, because Anki's bundled Python has no numpy and
the training code needs it, while deck options are only readable through the
`anki` library.

```bash
# 0. Work on a copy. Never train against the live collection.
cp "$APPDATA/Anki2/User 1/collection.anki2" training/col_copy.anki2

# 1. Deck options (desired retention) -- needs Anki's interpreter
"$ANKI_VENV/Scripts/python.exe" training/export_deck_meta.py \
    --collection training/col_copy.anki2 --out training/deck_meta.json

# 2. Build examples -- needs numpy
python training/build_dataset.py \
    --collection training/col_copy.anki2 \
    --deck-meta training/deck_meta.json \
    --out training/dataset180.pkl --anchor-every 14

# 3. Train. Validation peaks around epoch 2, so a long run is wasted; the
#    best epoch is kept regardless.
python -m training.train --dataset training/dataset180.pkl \
    --out user_files/model.json --target count --split card \
    --epochs 5 --lr 2.5e-3 --wd 3e-4 --neg-ratio 1.0

#    ...and the time-split companion, kept as the drift estimate:
python -m training.train --dataset training/dataset180.pkl \
    --out user_files/model_count180_timesplit.json --target count \
    --split time --val-anchors 6 --epochs 5 --lr 2.5e-3 --wd 3e-4 \
    --neg-ratio 1.0

# 4. Measure per-deck accuracy and store it in the model, so the add-on can
#    mark decks where its scores are not trustworthy.
python -m training.evaluate --dataset training/dataset180.pkl \
    --model user_files/model.json --update-meta

# 5. Confirm the serving path still works where it has to -- Anki's
#    interpreter, no numpy.
"$ANKI_VENV/Scripts/python.exe" training/test_serving.py \
    --collection training/col_copy.anki2
"$ANKI_VENV/Scripts/python.exe" training/test_cache_flow.py
```

Step 4 is not optional. `📂 Archived` measures at Spearman -0.001 (chance),
and five further decks have zero validation examples at this horizon. Without
the per-deck record the column would present confidently wrong rankings for
all six.

## Known weaknesses, if you want to improve this

Roughly in order of expected payoff.

- **Six of nine root decks are unverified at this horizon.** Five have zero
  examples because a 180-day window puts the latest anchor at 2026-04-28, and
  `📂 Archived` measures at chance. A shorter horizon (90 days still leaves ~32
  training anchors) would bring them back; the trade is a noisier basis for
  annualising. This is the cleanest available win.
- **The level is not identifiable across regimes.** See non-stationarity above.
  A model conditioned on recent study volume — or a two-stage design that
  predicts per-review failure rate and exposure separately, letting you supply
  your own expected review volume — would separate "how fragile is this card"
  from "how much will I study". The offset is a first step in that direction.
- **Deck-balanced sampling.** 94% of validation examples are one deck, so the
  embedding for every other deck is weakly fitted at best.
- **Overdispersion is unmodelled.** mean 8.4, p99 139, max 835. Poisson is a
  valid quasi-likelihood for the mean, but a negative-binomial head would fit
  the tail better and give usable intervals. Needs lgamma/digamma in the
  autodiff.
- **The effective sample size is small.** 37 anchors re-observe the same cards,
  so 41k examples overfit by epoch 3. More anchors will not help; more *cards*
  would.
- **For the binary target only:** the loss is pointwise while the metric is a
  within-deck ranking, so a pairwise loss over (deck, anchor) groups would fit
  it better. Less pressing now that the count target is the shipped one — a
  count target already rewards the magnitude ordering that the pairwise loss
  was meant to recover.

## Tests — run these after touching the model

```bash
python -m training.test_gradients          # autodiff vs finite differences
python -m training.test_conformance        # numpy RWKV vs pure-Python RWKV
python -m training.test_linear_conformance --dataset training/dataset180.pkl
```

`test_linear_conformance` does for `Leech_Regression` what `test_conformance` does for
the RWKV: the GLM is fitted in numpy over a standardised design matrix with an
exposure offset and served by a pure-Python dot product, and any mismatch in
the standardisation or the offset would produce a plausible-looking but wrong
column rather than a crash.

`test_gradients` treats an identically-zero gradient as a **failure**, not a
pass. That matters: `head_W2` is a 1-D weight that an earlier `init_params`
lumped in with the biases and set to zero, which emitted a constant-zero logit
and blocked gradient flow into the entire network. The check reported "0.00e+00
error" — comparing zero against zero — and passed.

`test_conformance` exists because there are two implementations of the same
architecture: batched numpy for training, pure Python for serving. It pins them
to 1e-5 and also asserts that stepping the recurrence one review at a time
matches a full replay, which is what makes the add-on's state cache sound.

## Validation

The split is by time: the last 8 anchors are held out, and any training anchor
whose 30-day forward window would reach into that period is dropped as a gap.
Cards appear on both sides, which is correct here — the question is what a
known card will do next month, not how the model generalises to unseen cards.

Reported against two honest baselines:

- the best single leak-free feature
- **logistic regression on all 26 static features** — the bar the sequence
  model has to clear to justify itself

`precision@10%` is the metric that matches how the column is used: sort a deck
by the score, look at its worst 10%, and ask what fraction really were leeches.

## Architecture

RWKV-4: token-shift, time-mixing via the WKV linear-attention recurrence,
channel-mixing with squared ReLU, pre-layer-norm residuals. `d_model=32`,
2 layers, ~22k parameters.

The recurrent form is the reason for choosing RWKV: state is a fixed-size
tuple per layer, so advancing one review costs O(1), and the add-on can cache
state per card instead of replaying history.

Per-review inputs (23 dims) are the rating, review type, elapsed time, the
scheduled and previous interval, the **interval ratio** (FSRS cuts intervals
hard on a lapse, so shrinkage is the signature of a card going leechy), answer
duration against the card's own running mean, cumulative failures, and time of
day relative to the collection's 4am rollover.

Static inputs (26 dims) carry what a fixed-size vector does better than a
sequence: lifetime and recent-30-day failure rates, two "is it improving?"
trends, interval and days-to-due, expected number of reviews inside the
horizon, streaks, sibling-card failure rate, desired retention, deck size.
Plus a learned embedding over the root deck.

Truncation: the model reads the last 128 reviews. Median prefix is 39 and 81%
of examples fall entirely inside the window; the lifetime aggregates in the
static features cover what the truncation drops. `SEQ_WINDOW` is duplicated in
`training/train.py` and `leechrwkv/predictor.py` and the two must agree.

## Target history, and why it changed twice

| target | horizon | where it works | non-zero | note |
|---|---|---|---|---|
| top 10% of root deck | 30d | one collection | 8.8% positive | relative; a decile always has occupants, so useless as a suspension rule |
| failure count | 180d | one collection | 40% | absolute, but heavily zero-inflated |
| **review count** | **365d** | **both** | **96% (own), 39% (10k)** | the forecast actually asked for |

Reviews beat failures as a target on every axis measured. At the same
candidate definition on the 10k data, failures were non-zero 12.7% of the time
against 37.2% for reviews, and on the single collection the move from
failures/180d to reviews/365d took non-zero from 40% to 96%. A count of
reviews is driven mostly by scheduling, so it is far better conditioned than a
count of failures, which needs the schedule *and* the lapse to coincide.

The 365-day horizon is only free on a dataset with enough history. On a single
~2-year collection it costs coverage: anchors must sit at least a year before
the end, which confines them to 24 anchors over the collection's first year and
1,849 cards, against 37 anchors and 3,994 cards at 180 days. The model then
sees year-1 cards and serves year-2 cards. If that matters more than the unit,
build at `--horizon 180` and let the column annualise.
