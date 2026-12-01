"""Integration test: Predictor + Cache, without Anki/Qt.

Covers the invalidation logic that the add-on depends on: fresh scoring,
no-op refresh, day rollover reusing the cached hidden state, and new reviews
forcing a replay.
"""
import os, sys, time, tempfile

ADDON = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ADDON)

from leechrwkv import source
from leechrwkv.predictor import Predictor
def _load_collection(col_path, addon_dir):
    """Load a collection copy with real per-deck retentions when available.

    Omitting them feeds `desired_retention` a flat 0.9 where training saw
    0.7-0.9, which is ~7 SD out of distribution -- enough to saturate the
    linear model on every card.
    """
    import json
    from leechrwkv import source
    meta_path = os.path.join(addon_dir, "training", "deck_meta.json")
    retention = None
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf8") as fh:
            retention = {int(k): v
                         for k, v in json.load(fh)["retention"].items()}
    else:
        print("WARNING: no training/deck_meta.json; desired_retention will be "
              "a constant and predictions will not match training")
    return source.load_from_sqlite(col_path, retention=retention)


from leechrwkv.schema import DAY, Review

COL = os.path.join(ADDON, "training", "col_copy.anki2")
if not os.path.exists(COL):
    sys.exit(
        f"Need a collection copy at {COL}\n"
        "The copy is not kept in the add-on folder. Recreate it with:\n"
        '  cp "$APPDATA/Anki2/User 1/collection.anki2" '
        "training/col_copy.anki2\n"
        "(close Anki first -- it holds an exclusive lock while running)")

tmp = tempfile.mkdtemp()
cache_path = os.path.join(tmp, "cache.db")

pred = Predictor(os.path.join(ADDON, "user_files", "model.json"), cache_path,
                 linear_path=os.path.join(ADDON, "user_files", "linear.json"))
print("neural model available:", pred.available)
print("linear model available:", pred.linear_available)

snap = _load_collection(COL, ADDON)
anchor = time.time()
day = pred.day_index(snap, anchor)
print("day index:", day)

# --- score a handful fresh
cids = [c for c, r in snap.reviews.items() if r][:40]
rows = []
t0 = time.time()
for c in cids:
    row = pred.score_card(snap, c, anchor, day)
    assert row is not None, c
    rows.append(row)
pred.cache().put_many(rows)
print(f"scored {len(rows)} fresh in {time.time()-t0:.2f}s")
print("cache count:", pred.cache().count())

# --- scores in the range the output link allows
scores = [r[1] for r in rows]
mode = pred.output_mode()
if mode == "rate":
    # Expected counts: non-negative, and bounded by the clamp exp(8).
    assert all(0.0 <= s <= 3000.0 for s in scores), "count out of range"
else:
    assert all(0.0 <= s <= 1.0 for s in scores), "probability outside [0,1]"
print(f"output mode {mode!r}; score range "
      f"{min(scores):.4f} .. {max(scores):.4f}")

# --- reading back matches
back = pred.cached_scores(cids)
assert len(back) == len(cids)
for cid, score, *_ in rows:
    assert abs(back[cid] - score) < 1e-12, (cid, back[cid], score)
print("round-trip through sqlite exact: OK")

# --- stale_cards should now be empty for these cards
stale = set(pred.stale_cards(snap, day, anchor))
overlap = stale & set(cids)
assert not overlap, f"{len(overlap)} just-scored cards still reported stale"
print("no-op refresh: just-scored cards are not stale: OK")

# --- day rollover: same history, so hidden must be reused and scores shift
#     only through the time-relative static features
entry = pred.cache().entry(cids[0])
assert entry["hidden"] is not None, "hidden state was not cached"
print(f"cached hidden dim: {len(entry['hidden'])}")

t0 = time.time()
reused = pred.score_card(snap, cids[0], anchor, day + 1, reuse=entry)
dt_reuse = time.time() - t0
t0 = time.time()
replayed = pred.score_card(snap, cids[0], anchor, day + 1, reuse=None)
dt_full = time.time() - t0
print(f"reuse {dt_reuse*1000:.2f} ms vs full replay {dt_full*1000:.2f} ms "
      f"({dt_full/max(dt_reuse,1e-9):.0f}x)")
assert abs(reused[1] - replayed[1]) < 1e-9, (reused[1], replayed[1])
print("reusing the cached hidden state gives an identical score: OK")

# --- a new review must invalidate: fake one on the end
victim = cids[1]
orig = snap.reviews[victim]
before = pred.score_card(snap, victim, anchor, day)
snap.reviews[victim] = list(orig) + [Review(
    ts=int(anchor) - 60, rating=1, rtype=1, ivl=1.0,
    last_ivl=orig[-1].ivl, factor=orig[-1].factor, taken=12.0)]
stale = set(pred.stale_cards(snap, day, anchor))
assert victim in stale, "a new review did not invalidate the cached score"
after = pred.score_card(snap, victim, anchor, day,
                        reuse=pred.cache().entry(victim))
print(f"new 'Again' review: {before[1]:.4f} -> {after[1]:.4f} "
      f"({'up' if after[1] > before[1] else 'down'})")
assert after[2] == before[2] + 1, "prefix length did not advance"
print("new review invalidates and replays: OK")
snap.reviews[victim] = orig

# --- model tag invalidation
pred.cache().set_meta("model_tag", "stale-tag")
dropped = pred.cache().ensure_model_tag("new-tag")
assert dropped and pred.cache().count() == 0
print("changing the model file clears the cache: OK")

# --- flags: suspended forced to zero, reset cards marked
from leechrwkv.cache import FLAG_RESET, FLAG_SUSPENDED
susp = [c for c, r in snap.reviews.items()
        if r and snap.cards[c]["queue"] == -1]
if susp:
    row = pred.score_card(snap, susp[0], anchor, day)
    assert row[1] == 0.0, "suspended card did not score zero"
    assert row[7] & FLAG_SUSPENDED, "suspended flag not set"
    print(f"suspended card -> score 0.0 with flag set "
          f"({len(susp)} such cards): OK")

reset = [c for c, r in snap.reviews.items() if r and pred.was_reset(snap, c)]
if reset:
    row = pred.score_card(snap, reset[0], anchor, day)
    assert row[7] & FLAG_RESET, "reset flag not set"
    pred.cache().put_many([row])
    _s, f = pred.cache().score_and_flags(reset[0])
    assert f & FLAG_RESET, "reset flag did not survive the cache round-trip"
    print(f"reset-to-new card flagged and persisted "
          f"({len(reset)} such cards): OK")

# --- both models' scores round-trip independently
lin = pred.linear()
if lin is not None:
    pred.cache().clear()
    pred.cache().put_many(rows)
    for row in rows:
        s_neural, _f = pred.cache().score_and_flags(row[0])
        s_lin, _f = pred.cache().linear_score_and_flags(row[0])
        assert abs(s_neural - row[1]) < 1e-12, "neural score round-trip"
        assert s_lin is not None, "linear score was not stored"
        assert abs(s_lin - row[8]) < 1e-12, "linear score round-trip"
    ns = [r[1] for r in rows]
    ls = [r[8] for r in rows]
    print(f"both models' scores round-trip for {len(rows)} cards: OK")
    print(f"  Leech_Neural range {min(ns):.3f} .. {max(ns):.3f}")
    print(f"  Leech_Regression    range {min(ls):.3f} .. {max(ls):.3f}")
    # Rank agreement is a sanity check, not a requirement: the two models
    # disagreeing at the top is the whole reason for showing both.
    order_n = sorted(range(len(ns)), key=lambda i: -ns[i])
    order_l = sorted(range(len(ns)), key=lambda i: -ls[i])
    k = min(10, len(rows))
    print(f"  top-{k} overlap between the columns: "
          f"{len(set(order_n[:k]) & set(order_l[:k]))}/{k}")
else:
    print("no linear model present; Leech_Regression column would show '…'")

pred.close()
print("\nALL CACHE-FLOW CHECKS PASSED")
