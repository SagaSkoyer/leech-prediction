"""Train the RWKV leech predictor.

    python -m training.train --dataset training/dataset.pkl \
        --out user_files/model.json

The split is by *time*: the validation anchors are the most recent ones, and
training anchors whose 30-day forward window would reach into the validation
period are dropped as a gap. Cards recur on both sides of the split, which is
correct for a forecasting task -- the question is "what will this known card do
next month", not "how does this generalise to unseen cards".

Negatives are subsampled each epoch and reweighted by the subsampling factor,
so the loss stays an unbiased estimate of the full-data loss and the model's
output remains calibrated to the true ~8.5% prevalence.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from leechrwkv import model_io  # noqa: E402
from leechrwkv.features import STATIC_FEATURES, exposure_from_static  # noqa: E402
from leechrwkv.rwkv import FEAT_CLIP  # noqa: E402
from leechrwkv.schema import DAY, HORIZON_DAYS  # noqa: E402
from training import autograd as ag  # noqa: E402
from training import model_np as M  # noqa: E402

SEQ_WINDOW = 128   # reviews fed to the RWKV; must match the add-on
BATCH = 64


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def fmt_anchor(anchor_ts, multi_user=False):
    """Render an anchor for display.

    A single-collection dataset anchors on real unix timestamps, so a date is
    right. The 10k dataset anchors on day_offset into each user's own history,
    where a date would read as 1982 and mean nothing.
    """
    if multi_user:
        return f"day {int(anchor_ts // DAY)}"
    return str(datetime.datetime.fromtimestamp(anchor_ts).date())

def auc(score, label):
    score = np.asarray(score, float)
    label = np.asarray(label, int)
    n_pos = int(label.sum())
    n_neg = len(label) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), float)
    ranks[order] = np.arange(1, len(score) + 1)
    # average ranks within ties so a constant score scores 0.5, not 1.0
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    return (ranks[label == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def log_loss(prob, label, eps=1e-7):
    p = np.clip(np.asarray(prob, float), eps, 1 - eps)
    y = np.asarray(label, float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def fit_platt(logit, label, iters=500, lr=0.05):
    """Platt scaling: fit p = sigmoid(a * logit + b).

    Negative subsampling is reweighted to keep the loss unbiased, but the
    scores still come out systematically low on the live collection, whose
    interval mix has drifted from the training anchors. One scalar rescale
    fixes the level without touching the ranking (a > 0 is monotone, so AUC is
    unchanged).
    """
    z = np.asarray(logit, float)
    y = np.asarray(label, float)
    a, b = 1.0, 0.0
    ma = mb = va = vb = 0.0
    for t in range(1, iters + 1):
        p = 1.0 / (1.0 + np.exp(-np.clip(a * z + b, -30, 30)))
        d = p - y
        ga = float((d * z).mean())
        gb = float(d.mean())
        ma = 0.9 * ma + 0.1 * ga
        mb = 0.9 * mb + 0.1 * gb
        va = 0.999 * va + 0.001 * ga * ga
        vb = 0.999 * vb + 0.001 * gb * gb
        a -= lr * (ma / (1 - 0.9 ** t)) / (np.sqrt(va / (1 - 0.999 ** t)) + 1e-8)
        b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return float(a), float(b)


def calibration_table(prob, label, bins=(0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 1.01)):
    """Predicted vs observed rate per probability band."""
    prob = np.asarray(prob, float)
    label = np.asarray(label, int)
    rows = []
    for lo, hi in zip(bins, bins[1:]):
        m = (prob >= lo) & (prob < hi)
        if m.sum():
            rows.append((lo, hi, int(m.sum()), float(prob[m].mean()),
                         float(label[m].mean())))
    return rows


def spearman(x, y):
    """Rank correlation -- the count-target analogue of AUC."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)

    def rank(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), float)
        r[order] = np.arange(1, len(v) + 1)
        _, inv, counts = np.unique(v, return_inverse=True, return_counts=True)
        sums = np.zeros(len(counts))
        np.add.at(sums, inv, r)
        return (sums / counts)[inv]

    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def poisson_deviance(pred, y, eps=1e-9):
    """Mean Poisson deviance; the natural loss-scale metric for counts."""
    pred = np.maximum(np.asarray(pred, float), eps)
    y = np.asarray(y, float)
    term = np.where(y > 0, y * np.log(y / pred), 0.0)
    return float(2.0 * (term - (y - pred)).mean())


def capture_curve(pred, y, fracs=(0.01, 0.02, 0.05, 0.10, 0.25)):
    """Share of all future failures sitting in the top-ranked cards.

    This is the suspension decision: act on N% of cards, remove what share of
    the failure load.
    """
    pred = np.asarray(pred, float)
    y = np.asarray(y, float)
    order = np.argsort(-pred)
    total = y.sum()
    rows = []
    for f in fracs:
        k = max(1, int(round(f * len(order))))
        top = order[:k]
        rows.append((f, k, float(y[top].sum()), float(y[top].sum() / max(total, 1e-9)),
                     float(y[top].mean())))
    return rows, float(total)


def precision_at_decile(score, label, group, frac=0.10):
    """Precision inside the top ``frac`` of each (anchor, deck) group.

    This is the decision the column actually drives: sort a deck by the score
    and look at its worst 10%.
    """
    by_g = collections.defaultdict(list)
    for i, g in enumerate(group):
        by_g[g].append(i)
    hit = tot = 0
    for _g, idxs in by_g.items():
        if len(idxs) < 10:
            continue
        k = max(1, int(round(frac * len(idxs))))
        top = sorted(idxs, key=lambda i: -score[i])[:k]
        hit += sum(label[i] for i in top)
        tot += k
    return (hit / tot) if tot else float("nan"), tot


# ---------------------------------------------------------------------------
# batching
# ---------------------------------------------------------------------------

class Dataset:
    def __init__(self, data, seq_window=SEQ_WINDOW):
        self.tokens = data["tokens"]
        self.seq_window = seq_window
        self.examples = data["examples"]
        self.root_decks = data["root_decks"]
        self.anchors = data["anchors"]
        self.n_token = data["n_token"]
        self.n_static = data["n_static"]

    def window(self, cid, plen):
        """The token rows fed to the model: last ``seq_window`` before plen."""
        seq = self.tokens[cid]
        start = max(0, plen - self.seq_window)
        return seq[start:plen]


def make_batches(ds, idxs, stats, batch_size=BATCH, shuffle=True, rng=None,
                 use_count=False):
    """Length-bucketed batches, so padding waste stays small."""
    tok_mean, tok_std, feat_mean, feat_std = stats
    lengths = []
    for i in idxs:
        cid, _anchor, _start, plen = ds.examples[i][:4]
        lengths.append(min(plen, ds.seq_window))
    order = sorted(range(len(idxs)), key=lambda j: lengths[j])

    chunks = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        rng.shuffle(chunks)

    for chunk in chunks:
        sel = [idxs[j] for j in chunk]
        T = max(lengths[j] for j in chunk)
        B = len(sel)
        toks = np.zeros((T, B, ds.n_token), dtype=np.float32)
        lens = np.zeros(B, dtype=np.int64)
        stat = np.zeros((B, ds.n_static), dtype=np.float32)
        deck = np.zeros(B, dtype=np.int64)
        lab = np.zeros(B, dtype=np.float32)
        wgt = np.zeros(B, dtype=np.float32)
        off = np.zeros(B, dtype=np.float32)
        for b, ex_i in enumerate(sel):
            (cid, _anchor, _start, plen, sv, didx, y, sev) = ds.examples[ex_i]
            win = ds.window(cid, plen)
            n = len(win)
            if n:
                toks[:n, b, :] = np.asarray(win, dtype=np.float32)
            lens[b] = max(1, n)
            stat[b] = sv
            deck[b] = didx
            lab[b] = sev if use_count else y
            wgt[b] = 1.0
            # Offset is taken from the *raw* static vector, before normalisation.
            off[b] = np.log(exposure_from_static(sv))
        # Clip to match leechrwkv.rwkv.normalise / linear.linear_predictor;
        # without the same clip here, training and serving disagree on any
        # out-of-range feature.
        toks = np.clip((toks - tok_mean) / tok_std, -FEAT_CLIP, FEAT_CLIP)
        stat = np.clip((stat - feat_mean) / feat_std, -FEAT_CLIP, FEAT_CLIP)
        yield M.Batch(toks, lens, stat, deck, lab, wgt, off), sel


def compute_stats(ds, idxs, rng, sample=20000):
    """Feature normalisation statistics, from the training split only."""
    pick = idxs if len(idxs) <= sample else rng.choice(idxs, sample, replace=False)
    tok_rows = []
    stat_rows = []
    for i in pick:
        cid, _a, _s, plen, sv = ds.examples[i][:5]
        win = ds.window(cid, plen)
        # len(), not truthiness: token windows are numpy arrays when the
        # dataset comes from build_dataset10k (float32, for memory), and
        # `if array:` is ambiguous for more than one element.
        if len(win):
            tok_rows.append(np.asarray(win, dtype=np.float64))
        stat_rows.append(sv)
    tok = np.concatenate(tok_rows, axis=0)
    stat = np.asarray(stat_rows, dtype=np.float64)
    tok_std = tok.std(axis=0)
    feat_std = stat.std(axis=0)
    # Floor the scale so near-constant columns do not blow up.
    tok_std = np.maximum(tok_std, 1e-3)
    feat_std = np.maximum(feat_std, 1e-3)
    return (tok.mean(axis=0).astype(np.float32), tok_std.astype(np.float32),
            stat.mean(axis=0).astype(np.float32), feat_std.astype(np.float32))


# ---------------------------------------------------------------------------
# optimiser
# ---------------------------------------------------------------------------

class Adam:
    def __init__(self, params, lr=2e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
        self.p = params
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, wd
        self.m = {k: np.zeros_like(v.data) for k, v in params.items()}
        self.v = {k: np.zeros_like(v.data) for k, v in params.items()}
        self.t = 0

    def step(self, lr=None, clip=1.0):
        self.t += 1
        lr = self.lr if lr is None else lr
        # Global gradient-norm clipping; the WKV recurrence can spike.
        total = 0.0
        for k, p in self.p.items():
            total += float((p.grad ** 2).sum())
        norm = np.sqrt(total)
        scale = min(1.0, clip / (norm + 1e-12)) if clip else 1.0
        for k, p in self.p.items():
            g = p.grad * scale
            if self.wd and p.data.ndim == 2:
                g = g + self.wd * p.data
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * (g * g)
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            p.data -= lr * mh / (np.sqrt(vh) + self.eps)
        return norm


# ---------------------------------------------------------------------------
# static-only logistic regression baseline
# ---------------------------------------------------------------------------

def train_poisson_reg(X, y, Xv, epochs=400, lr=0.05, l2=1e-4, seed=0,
                      offset=None, offset_v=None):
    """Poisson regression on the static features -- the count-model baseline.

    Same role as ``train_logreg`` for the classifier: the bar the sequence
    model has to clear before its complexity is worth anything.
    """
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    theta = rng.normal(0, 0.01, size=d + 1)
    theta[-1] = np.log(max(y.mean(), 1e-3))  # start at the base rate
    m = np.zeros(d + 1)
    v = np.zeros(d + 1)
    Xb = np.hstack([X, np.ones((len(X), 1))])
    Xvb = np.hstack([Xv, np.ones((len(Xv), 1))])
    off = np.zeros(len(X)) if offset is None else offset
    off_v = np.zeros(len(Xv)) if offset_v is None else offset_v
    if offset is not None:
        theta[-1] = np.log(max(y.sum() / max(np.exp(off).sum(), 1e-9), 1e-6))
    n = len(X)
    for t in range(1, epochs + 1):
        z = np.clip(Xb @ theta + off, -30, 8)
        g = Xb.T @ (np.exp(z) - y) / n + l2 * theta
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        theta -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return np.exp(np.clip(Xvb @ theta + off_v, -30, 8)), theta


def fit_poisson_scale(log_rate, y, iters=400, lr=0.05):
    """Fit expected count = exp(a*z + b) under Poisson loss.

    The count analogue of Platt scaling: a multiplicative correction on the
    rate, which is the right shape when the quantity is a count per unit time.
    """
    z = np.asarray(log_rate, float)
    y = np.asarray(y, float)
    a, b = 1.0, 0.0
    ma = mb = va = vb = 0.0
    for t in range(1, iters + 1):
        rate = np.exp(np.clip(a * z + b, -30, 8))
        d = rate - y
        ga = float((d * z).mean())
        gb = float(d.mean())
        ma = 0.9 * ma + 0.1 * ga
        mb = 0.9 * mb + 0.1 * gb
        va = 0.999 * va + 0.001 * ga * ga
        vb = 0.999 * vb + 0.001 * gb * gb
        a -= lr * (ma / (1 - 0.9 ** t)) / (np.sqrt(va / (1 - 0.999 ** t)) + 1e-8)
        b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return float(a), float(b)


def count_calibration_table(pred, y, n_bins=6):
    """Predicted vs observed mean count, by predicted-count bin."""
    pred = np.asarray(pred, float)
    y = np.asarray(y, float)
    order = np.argsort(pred)
    rows = []
    for chunk in np.array_split(order, n_bins):
        if len(chunk):
            rows.append((float(pred[chunk].min()), float(pred[chunk].max()),
                         len(chunk), float(pred[chunk].mean()),
                         float(y[chunk].mean())))
    return rows


def train_logreg(X, y, w, Xv, epochs=300, lr=0.05, l2=1e-4, seed=0):
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    theta = rng.normal(0, 0.01, size=d + 1)
    m = np.zeros(d + 1)
    v = np.zeros(d + 1)
    Xb = np.hstack([X, np.ones((len(X), 1))])
    Xvb = np.hstack([Xv, np.ones((len(Xv), 1))])
    wn = w / w.sum()
    for t in range(1, epochs + 1):
        z = Xb @ theta
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        g = Xb.T @ (wn * (p - y)) + l2 * theta
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        theta -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    zv = Xvb @ theta
    return 1.0 / (1.0 + np.exp(-np.clip(zv, -30, 30))), theta


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--neg-ratio", type=float, default=3.0,
                    help="negatives kept per positive, per epoch")
    ap.add_argument("--wd", type=float, default=3e-4,
                    help="weight decay on matrices. The same cards recur across "
                         "anchors, so the effective sample size is far below "
                         "the example count and the model overfits by epoch 3.")
    ap.add_argument("--val-anchors", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", choices=("time", "card", "user"), default="time",
                    help="'time' holds out the most recent anchors -- the right "
                         "test for drift, but confounded on a single collection "
                         "because study volume swings ~30x across its history. "
                         "'card' holds out unseen cards at the same anchors, "
                         "removing that confound and testing card "
                         "generalisation. 'user' holds out whole collections "
                         "(multi-user datasets only) -- the strongest test, and "
                         "it needs no temporal gap.")
    ap.add_argument("--calib-anchors", type=int, default=3,
                    help="fit the output level on only the most recent N "
                         "validation anchors, so it reflects the current study "
                         "regime rather than the whole history. 0 = use the "
                         "whole validation split, which is what a multi-user "
                         "dataset wants: there, anchors are day-offsets into "
                         "each user's own history and so are not comparable "
                         "across users.")
    ap.add_argument("--no-offset", action="store_true",
                    help="disable the Poisson exposure offset (count target)")
    ap.add_argument("--target", choices=("binary", "count"), default="count",
                    help="'binary' = probability of the root deck's worst 10%%; "
                         "'count' = expected number of failures over the "
                         "horizon, trained with a Poisson loss")
    args = ap.parse_args()

    with open(args.dataset, "rb") as fh:
        data = pickle.load(fh)
    ds = Dataset(data)
    rng = np.random.default_rng(args.seed)
    is_count = args.target == "count"

    horizon = int(data.get("horizon_days", HORIZON_DAYS))
    anchors = ds.anchors
    val_start = anchors[-args.val_anchors]
    # Gap: a training anchor's forward window must not reach the val period.
    train_cutoff = val_start - horizon * DAY

    tr_idx, va_idx, gap = [], [], 0
    if args.split == "time":
        for i, ex in enumerate(ds.examples):
            a = ex[1]
            if a >= val_start:
                va_idx.append(i)
            elif a <= train_cutoff:
                tr_idx.append(i)
            else:
                gap += 1
    elif args.split == "user":
        # User-disjoint: whole collections are held out. The strongest test
        # available -- it asks whether the model transfers to someone whose
        # cards, decks and study habits it has never seen -- and it needs no
        # temporal gap, because no training example shares a collection with
        # any validation example.
        ds_users = data.get("users")
        if not ds_users:
            return ("--split user needs a dataset carrying per-example user "
                    "ids; build it with training/build_dataset10k.py")
        uniq = sorted(set(ds_users))
        shuffled = np.array(uniq)
        np.random.default_rng(args.seed).shuffle(shuffled)
        n_val = max(1, int(0.25 * len(shuffled)))
        val_users = set(shuffled[:n_val].tolist())
        for i, u in enumerate(ds_users):
            (va_idx if u in val_users else tr_idx).append(i)
        print(f"user-disjoint split: {len(uniq)} users, "
              f"{len(val_users)} held out")
    else:
        # Card-disjoint: every anchor appears on both sides, so the regime
        # shift cancels and what is measured is generalisation to unseen cards.
        all_cids = sorted({ex[0] for ex in ds.examples})
        shuffled = np.array(all_cids)
        np.random.default_rng(args.seed).shuffle(shuffled)
        n_val = max(1, int(0.25 * len(shuffled)))
        val_cids = set(shuffled[:n_val].tolist())
        for i, ex in enumerate(ds.examples):
            (va_idx if ex[0] in val_cids else tr_idx).append(i)
        print(f"card-disjoint split: {len(all_cids)} cards, "
              f"{len(val_cids)} held out")

    tr_idx = np.array(tr_idx)
    va_idx = np.array(va_idx)

    print(f"target: {args.target}   horizon: {horizon} days   "
          f"split: {args.split}")
    _multi = bool(data.get("users"))
    if args.split == "time":
        print(f"anchors: {len(anchors)}  "
              f"val from {fmt_anchor(val_start, _multi)}")
    else:
        print(f"anchors: {len(anchors)}  (split is not temporal)")
    print(f"train {len(tr_idx)}  val {len(va_idx)}  dropped to gap {gap}")
    if len(tr_idx) == 0:
        return ("No training examples left after the temporal gap. The horizon "
                "is too long for the available history -- shorten it or add "
                "more review data.")

    # Binary labels are kept even for the count target, so the two model types
    # can be compared on the same precision@10% number.
    lab_tr = np.array([ds.examples[i][6] for i in tr_idx])
    lab_va = np.array([ds.examples[i][6] for i in va_idx])
    cnt_tr = np.array([ds.examples[i][7] for i in tr_idx], dtype=float)
    cnt_va = np.array([ds.examples[i][7] for i in va_idx], dtype=float)
    y_tr = cnt_tr if is_count else lab_tr
    y_va = cnt_va if is_count else lab_va

    print(f"train top-decile positives {lab_tr.sum()} "
          f"({100*lab_tr.mean():.2f}%)  val {lab_va.sum()} "
          f"({100*lab_va.mean():.2f}%)")
    print(f"failure counts  train mean {cnt_tr.mean():.2f} max {cnt_tr.max():.0f}"
          f"   val mean {cnt_va.mean():.2f} max {cnt_va.max():.0f}")
    print(f"  non-zero: train {100*(cnt_tr>0).mean():.1f}%  "
          f"val {100*(cnt_va>0).mean():.1f}%")

    stats = compute_stats(ds, tr_idx, rng)
    tok_mean, tok_std, feat_mean, feat_std = stats

    # ---------------- baselines ----------------
    print("\n=== leak-free baselines on the validation split ===")
    Xtr = np.array([ds.examples[i][4] for i in tr_idx], dtype=np.float64)
    Xva = np.array([ds.examples[i][4] for i in va_idx], dtype=np.float64)
    # Group key for the within-group precision diagnostic. On a multi-user
    # dataset the anchor is a day-offset into each user's own history and the
    # deck index is a constant, so grouping on (anchor, deck) alone would pool
    # cards from unrelated collections into one "deck".
    _dsu = data.get("users")
    if _dsu:
        group_va = [(_dsu[i], ds.examples[i][1], ds.examples[i][5])
                    for i in va_idx]
    else:
        group_va = [(ds.examples[i][1], ds.examples[i][5]) for i in va_idx]

    name_to_col = {n: j for j, n in enumerate(STATIC_FEATURES)}
    single = ["recent30_fail_rate", "lifetime_fail_rate", "expected_reviews",
              "is_due_in_window", "log_interval", "log_total_fails",
              "trend_fail_rate", "fail_streak"]
    # Note expected_reviews and log_interval are the same variable under a
    # monotone transform, so their AUCs are mirror images by construction.
    for nm in single:
        col = Xva[:, name_to_col[nm]]
        if is_count:
            r = spearman(col, cnt_va)
            print(f"  {nm:<22} Spearman {r:+.4f}")
        else:
            a = auc(col, y_va)
            shown = f"{a:.4f}" if a == a else "n/a"
            inv = f" (inverted {1-a:.4f})" if a == a and a < 0.5 else ""
            print(f"  {nm:<22} AUC {shown}{inv}")

    Xtr_n = (Xtr - feat_mean) / feat_std
    Xva_n = (Xva - feat_mean) / feat_std
    if is_count:
        off_tr = np.log([exposure_from_static(x) for x in Xtr])
        off_va = np.log([exposure_from_static(x) for x in Xva])
        if args.no_offset:
            off_tr = off_va = None
        p_base, _theta = train_poisson_reg(Xtr_n, cnt_tr, Xva_n,
                                           offset=off_tr, offset_v=off_va)
        base_sp = spearman(p_base, cnt_va)
        base_dev = poisson_deviance(p_base, cnt_va)
        base_mae = float(np.abs(p_base - cnt_va).mean())
        base_prec, _n = precision_at_decile(p_base, lab_va, group_va)
        base_auc = auc(p_base, lab_va)
        print(f"\n  Poisson regression on all {len(STATIC_FEATURES)} static "
              f"features:")
        print(f"    Spearman {base_sp:.4f}  deviance {base_dev:.4f}  "
              f"MAE {base_mae:.3f}  AUC(top-decile) {base_auc:.4f}  "
              f"prec@10% {base_prec:.4f}")
        lr_auc, lr_prec = base_auc, base_prec
    else:
        w_tr_full = np.ones(len(tr_idx))
        p_base, _theta = train_logreg(Xtr_n, y_tr.astype(float), w_tr_full, Xva_n)
        lr_auc = auc(p_base, y_va)
        lr_prec, _n = precision_at_decile(p_base, y_va, group_va)
        base_sp = base_dev = base_mae = float("nan")
        print(f"\n  logistic regression on all {len(STATIC_FEATURES)} static "
              f"features: AUC {lr_auc:.4f}  precision@10% {lr_prec:.4f}")
    print("  (this is the bar the sequence model has to clear)")

    # ---------------- RWKV ----------------
    n_decks = len(ds.root_decks)
    p = M.init_params(n_decks, seed=args.seed)
    print(f"\nRWKV parameters: {M.n_params(p)}")
    opt = Adam(p, lr=args.lr, wd=args.wd)

    # For the count target the split is non-zero vs zero rather than
    # positive vs negative; the reweighting logic is identical either way.
    pos_tr = tr_idx[y_tr > 0]
    neg_tr = tr_idx[y_tr == 0]
    n_neg_keep = min(len(neg_tr), max(1, int(args.neg_ratio * len(pos_tr))))
    # Reweight kept negatives so the subsampled loss is unbiased.
    neg_weight = len(neg_tr) / float(n_neg_keep)
    kind = "non-zero" if is_count else "positives"
    print(f"per epoch: {len(pos_tr)} {kind} + {n_neg_keep} sampled zeros "
          f"(weight {neg_weight:.2f})")

    # Lower is better for the count target (deviance), higher for the
    # classifier (AUC), so track a single "score" with an explicit direction.
    best = {"score": -1e18}
    meta = {"tok_mean": tok_mean, "tok_std": tok_std,
            "feat_mean": feat_mean, "feat_std": feat_std,
            "root_decks": ds.root_decks, "seq_window": ds.seq_window,
            "horizon_days": horizon,
            "output_mode": "rate" if is_count else "prob",
            "target": args.target,
            "use_offset": bool(is_count and not args.no_offset),
            "split": args.split,
            # What the count means: "reviews" (total workload) or "failures".
            # Older model files predate this and counted failures.
            "count_mode": data.get("count_mode", "failures"),
            "source": data.get("source", "collection"),
            "n_users": data.get("n_users", 1),
            "static_names": list(STATIC_FEATURES)}

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        keep = np.concatenate([pos_tr, rng.choice(neg_tr, n_neg_keep,
                                                  replace=False)])
        rng.shuffle(keep)
        # Cosine schedule, which matters because the WKV state is sensitive to
        # late large steps.
        lr = args.lr * (0.5 * (1 + np.cos(np.pi * (epoch - 1) / args.epochs)))
        tot_loss = n_seen = 0
        for batch, sel in make_batches(ds, keep, stats, shuffle=True, rng=rng,
                                       use_count=is_count):
            batch.weights = np.where(batch.labels > 0.0, 1.0,
                                     neg_weight).astype(np.float32)
            tp = ag.tape()
            tp.clear()
            for t in p.values():
                t.zero_grad()
            raw = M.forward(p, batch)
            if is_count:
                loss = ag.poisson_nll(raw, batch.labels, batch.weights,
                                      offset=None if args.no_offset
                                      else batch.offset)
            else:
                loss = ag.bce_with_logits(raw, batch.labels, batch.weights)
            tp.backward(loss)
            tp.clear()
            opt.step(lr=lr)
            tot_loss += float(loss.data) * len(sel)
            n_seen += len(sel)

        # validation
        scores = np.zeros(len(va_idx))
        pos_of = {i: j for j, i in enumerate(va_idx)}
        for batch, sel in make_batches(ds, va_idx, stats, shuffle=False,
                                       use_count=is_count):
            lg = M.predict_logits(p, batch)
            for b, ex_i in enumerate(sel):
                # Fold the offset in, so `scores` is always the full log rate
                # and everything downstream is offset-agnostic.
                scores[pos_of[ex_i]] = lg[b] + (
                    0.0 if (args.no_offset or not is_count)
                    else batch.offset[b])

        if is_count:
            pred = np.exp(np.clip(scores, -30, 8))
            dev = poisson_deviance(pred, cnt_va)
            sp = spearman(pred, cnt_va)
            mae = float(np.abs(pred - cnt_va).mean())
            prec, _n = precision_at_decile(scores, lab_va, group_va)
            a = auc(scores, lab_va)
            print(f"epoch {epoch:>2}  lr {lr:.2e}  train loss "
                  f"{tot_loss/n_seen:.4f}  val deviance {dev:.4f}  "
                  f"Spearman {sp:.4f}  MAE {mae:.3f}  prec@10% {prec:.4f}  "
                  f"[{time.time()-t0:.0f}s]")
            # Deviance is the training loss, so selecting on it keeps the
            # count estimate honest rather than tuning for the ranking.
            score = -dev
            snap = {"deviance": dev, "spearman": sp, "mae": mae}
        else:
            prob = 1.0 / (1.0 + np.exp(-np.clip(scores, -30, 30)))
            a = auc(scores, y_va)
            ll = log_loss(prob, y_va)
            prec, _n = precision_at_decile(scores, y_va, group_va)
            print(f"epoch {epoch:>2}  lr {lr:.2e}  train loss "
                  f"{tot_loss/n_seen:.4f}  val AUC {a:.4f}  logloss {ll:.4f}  "
                  f"prec@10% {prec:.4f}  [{time.time()-t0:.0f}s]")
            score = a
            snap = {"logloss": ll}

        if score > best["score"]:
            best = dict(snap, score=score, auc=a, prec=prec, epoch=epoch,
                        flat=M.to_flat(p), logits=scores.copy())

    if is_count:
        print(f"\nbest epoch {best['epoch']}: deviance {best['deviance']:.4f}  "
              f"Spearman {best['spearman']:.4f}  MAE {best['mae']:.3f}  "
              f"AUC(top-decile) {best['auc']:.4f}  prec@10% {best['prec']:.4f}")
        print(f"Poisson baseline:    deviance {base_dev:.4f}  "
              f"Spearman {base_sp:.4f}  MAE {base_mae:.3f}  "
              f"AUC(top-decile) {lr_auc:.4f}  prec@10% {lr_prec:.4f}")
    else:
        print(f"\nbest epoch {best['epoch']}: AUC {best['auc']:.4f}  "
              f"logloss {best['logloss']:.4f}  prec@10% {best['prec']:.4f}")
        print(f"logreg baseline:      AUC {lr_auc:.4f}  "
              f"prec@10% {lr_prec:.4f}")

    # ---------------- calibration ----------------
    # The level is fitted on the most recent anchors only. Study volume is not
    # stationary here -- failures per card swing ~30x across the history -- so
    # a level fitted over all anchors is dominated by the old high-failure era
    # and lands far above what today's cards actually do. Restricting to the
    # recent regime is what makes the number mean anything. Ranking is
    # unaffected either way, since the scaling is monotone.
    anchors_va = np.array([ds.examples[i][1] for i in va_idx])
    if args.calib_anchors <= 0:
        # Whole validation split. Correct for a multi-user dataset, where
        # "recent anchors" would just select long-tenured users rather than a
        # recent study regime.
        cal_mask = np.ones(len(va_idx), dtype=bool)
        print("\ncalibrating the level on the whole validation split "
              f"({int(cal_mask.sum())} examples)")
    else:
        recent = sorted(set(anchors_va.tolist()))[-args.calib_anchors:]
        cal_mask = np.isin(anchors_va, recent)
        if cal_mask.sum() < 200:
            cal_mask = np.ones(len(va_idx), dtype=bool)
            print(f"\n(too few examples in the last {args.calib_anchors} "
                  f"anchors; calibrating on the whole validation split)")
        else:
            print(f"\ncalibrating the level on the last {len(recent)} "
                  f"anchor(s), {int(cal_mask.sum())} examples")

    if is_count:
        pre = np.exp(np.clip(best["logits"], -30, 8))
        ca, cb = fit_poisson_scale(best["logits"][cal_mask], cnt_va[cal_mask])
        cal = np.exp(np.clip(ca * best["logits"] + cb, -30, 8))
        annual = 365.0 / horizon
        print(f"\n=== calibration (Poisson rate scale a={ca:.4f} b={cb:.4f}) ===")
        print(f"  mean predicted before {pre.mean():.3f}  after "
              f"{cal.mean():.3f}")
        print(f"  observed: all anchors {cnt_va.mean():.3f}   "
              f"recent regime {cnt_va[cal_mask].mean():.3f}")
        print(f"  on the recent regime, predicted "
              f"{cal[cal_mask].mean():.3f} vs observed "
              f"{cnt_va[cal_mask].mean():.3f}")
        print(f"  deviance      before {poisson_deviance(pre, cnt_va):.4f}  "
              f"after {poisson_deviance(cal, cnt_va):.4f}")
        print(f"  Spearman unchanged: {spearman(cal, cnt_va):.4f}")
        print(f"  {'pred band':<20}{'n':>7}{'predicted':>11}{'observed':>10}")
        for lo, hi, n, pm, om in count_calibration_table(cal, cnt_va):
            print(f"  {f'{lo:.2f}-{hi:.2f}':<20}{n:>7}{pm:>11.3f}{om:>10.3f}")

        print(f"\n=== suspension decision curve ({horizon}d horizon, "
              f"x{annual:.2f} to annualise) ===")
        rows, total = capture_curve(cal, cnt_va)
        print(f"  total failures across {len(cnt_va)} card-observations: "
              f"{total:.0f}")
        print(f"  {'act on':<9}{'cards':>8}{'failures':>11}{'share':>8}"
              f"{'per card':>10}{'per card/yr':>13}")
        for f, k, s, share, per in rows:
            print(f"  top {100*f:>4.1f}%{k:>8}{s:>11.0f}{100*share:>7.1f}%"
                  f"{per:>10.2f}{per*annual:>13.2f}")
        print("  (one card observed at several anchors counts several times)")

        meta["val_deviance"] = float(best["deviance"])
        meta["val_spearman"] = float(best["spearman"])
        meta["val_mae"] = float(best["mae"])
        meta["baseline_deviance"] = float(base_dev)
        meta["baseline_spearman"] = float(base_sp)
        meta["annualise"] = float(annual)
    else:
        pre = 1.0 / (1.0 + np.exp(-np.clip(best["logits"], -30, 30)))
        ca, cb = fit_platt(best["logits"][cal_mask], y_va[cal_mask])
        cal = 1.0 / (1.0 + np.exp(-np.clip(ca * best["logits"] + cb, -30, 30)))
        print(f"\n=== calibration (Platt a={ca:.4f} b={cb:.4f}) ===")
        print(f"  mean predicted before {pre.mean():.4f}  after {cal.mean():.4f}"
              f"  observed {y_va.mean():.4f}")
        print(f"  log loss      before {log_loss(pre, y_va):.4f}  "
              f"after {log_loss(cal, y_va):.4f}")
        print(f"  AUC unchanged: {auc(cal, y_va):.4f}")
        print(f"  {'band':<14}{'n':>7}{'predicted':>11}{'observed':>10}")
        for lo, hi, n, pm, om in calibration_table(cal, y_va):
            print(f"  {f'{lo:.2f}-{hi:.2f}':<14}{n:>7}{pm:>11.4f}{om:>10.4f}")
        meta["val_logloss"] = float(best["logloss"])
        meta["val_logloss_calibrated"] = float(log_loss(cal, y_va))
    print("  (fitted on the same anchors used to pick the epoch, so these are "
          "mildly optimistic)")

    meta["calib_a"] = ca
    meta["calib_b"] = cb
    meta["val_auc"] = float(best["auc"])
    meta["val_precision_at_decile"] = float(best["prec"])
    meta["baseline_logreg_auc"] = float(lr_auc)
    meta["trained_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    model_io.save(args.out, best["flat"], meta)
    print("wrote", args.out,
          os.path.getsize(args.out) // 1024, "KiB")


if __name__ == "__main__":
    raise SystemExit(main())
