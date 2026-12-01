# Anki Leech Manager (Saga)

Finds the cards that are wasting your time, and shows you how much.

Anki's built-in leech tag just counts lapses — 8 lapses and you're a leech,
whether that took three weeks or three years. This replaces that with four
columns in the card browser that tell you something useful.

## Install

Download
[`AnkiLeechManagerSaga.ankiaddon`](../../releases/download/latest/AnkiLeechManagerSaga.ankiaddon)
and double-click it, with Anki closed. Anki restarts and you're done.

That link always points at the current build of `main`; the
[releases page](../../releases) has the tagged versions.

## Using it

**Tools → Leech Manager (Saga)**, pick a deck, and the browser opens on that deck with
the columns switched on. Click a column header to sort. Worst cards at the
top.

That's it. Nothing is suspended or deleted for you — you look, you decide.

## What the columns mean

| Column | What it's telling you |
|---|---|
| **Leech_Score** | How many times you'll probably hit **Again** on this card over the next year, if you keep studying the way you do now. |
| **RecentIFR** | Of the last 10 days you saw this card, how often you got it wrong the *first* time it came up that day. |
| **LifetimeIFR** | Same thing, but over the card's whole history. |
| **Introduced_Age** | How many days ago you first saw the card. |

**IFR = Initial Fail Rate.** The "first time that day" bit matters: if you
fail a card in the morning and then drill it four times until it sticks, that
counts as **one bad day**, not one fail and three passes. The drilling is the
damage, not proof you've learned it.

A few seconds of reading the numbers together:

- **High forecast, high RecentIFR** → genuine leech. Suspend it, rewrite it,
  or delete it.
- **High LifetimeIFR, low RecentIFR** → you used to fail it, you don't now.
  Leave it alone.
- **Low LifetimeIFR, high RecentIFR** → something just broke. Often a
  reworded card or an interference problem with a similar card.
- **Anything with a tiny Introduced_Age** → ignore it. A card you've seen
  four times looks terrible because it's new, not because it's bad.

That last one is handled for you: LeechFinder's **Ignore cards less than N
days since first review** box starts at 30, so cards you have not had long
enough to judge stay out of the deck counts, out of the browser a deck opens,
and out of Analyze. Clear the box if you want every card back.

The **Target suspension %** box next to it starts at 10 — the share of each
deck you are willing to have suspended, which is what fills the *Cards to
Suspend* column on the deck tree. Nothing is ever suspended for you.

## Odds and ends

- `…` in the forecast column means it hasn't been scored yet. Pick the deck
  in LeechFinder again and it scores the whole thing.
- `—` means the card has never been reviewed, so there's nothing to say.
- `?` after a number means don't trust it — usually the card was reset to
  new and its history no longer lines up.
- Scoring runs in the background, so the browser never freezes. The IFR and
  age columns are read straight from your review log and are instant.
- The columns are off until you open LeechFinder, so a browser you opened to
  fix a typo costs you nothing.
- **Leech Manager → Analyze** checks the forecast against the failures you
  actually gave it, deck by deck, if you want to see whether to believe it.

## Under the hood

The forecast is a 27-parameter log-linear regression (Poisson), trained on a
365-day horizon over ~500 collections. It reads summary features — counts,
lapses, intervals, ease, timing — not your raw review sequence. All of it is
pure Python; no numpy, no downloads, nothing phones home. The model file is
3 KB and ships inside the add-on.

[`src/README.md`](src/README.md) has the full write-up: features, accuracy
numbers, per-deck reliability, caveats, and how to retrain it.

## For the repo

```
src/        the add-on (this is what gets zipped)
  leechrwkv/ifr.py    the two IFR columns
  leechrwkv/column.py the browser columns and sorting
  training/           numpy training scripts, not shipped
tools/build.py        builds dist/AnkiLeechManagerSaga.ankiaddon
tests/                IFR arithmetic and column wiring, no Anki needed
```

Build it yourself:

```
python tools/build.py
python tests/test_ifr.py
python tests/test_columns.py
```

CI builds the same package on every push and PR. A push to `main` also
replaces the files on the rolling [`latest`](../../releases/tag/latest)
pre-release, and tagging a commit `v1.2.3` cuts a permanent release for that
version.

Each release carries the archive under both names — `.ankiaddon` for
double-click installing, `.zip` for the upload form — and they are identical
byte for byte, because an `.ankiaddon` is a zip with a different extension.
The add-on's files sit at the root of it, which is the shape
[AnkiWeb](https://ankiweb.net/shared/addons) wants, so either uploads as-is
with no rezipping. (A run's **Artifacts** download is those same files inside
GitHub's own zip wrapper, so that one needs unzipping once first.)

## Credit

- Forecast columns and LeechFinder: the **LeechIdentifier** add-on this is
  forked from.
- **RecentIFR** / **LifetimeIFR**: ported from
  [Better Leech Management](https://ankiweb.net/shared/info/929264386),
  kept numerically identical to the original.
