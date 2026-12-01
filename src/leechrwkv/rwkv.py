"""RWKV forward pass -- pure Python reference implementation.

This is the serving path. It has no dependencies at all, so the add-on works
regardless of whether numpy is available to Anki's bundled interpreter.

The architecture is RWKV-4: each layer is a time-mixing block (the linear-
attention "WKV" recurrence) followed by a channel-mixing block, both with
token-shift and pre-layer-norm residuals. Because the time-mixing is a
recurrence rather than an attention matrix, state is a fixed-size tuple per
layer and advancing one review costs O(1) -- which is what makes incremental
re-scoring after each review cheap.

``training/model_np.py`` implements the same math batched in numpy for
training; ``training/test_conformance.py`` asserts the two agree to 1e-5.
"""

from __future__ import annotations

import math

D_MODEL = 32
N_LAYER = 2
D_FFN = 64
D_DECK_EMB = 8
D_HEAD = 32


# ---------------------------------------------------------------------------
# small vector helpers
# ---------------------------------------------------------------------------

def matvec(W, x):
    """W is a list of rows; returns W @ x."""
    return [sum(wi * xi for wi, xi in zip(row, x)) for row in W]


def layer_norm(x, g, b, eps=1e-5):
    n = len(x)
    mean = sum(x) / n
    var = sum((xi - mean) ** 2 for xi in x) / n
    inv = 1.0 / math.sqrt(var + eps)
    return [(xi - mean) * inv * gi + bi for xi, gi, bi in zip(x, g, b)]


def sigmoid(v):
    if v >= 0:
        return 1.0 / (1.0 + math.exp(-v))
    e = math.exp(v)
    return e / (1.0 + e)


def lerp(a, b, mu):
    """mu * a + (1 - mu) * b, elementwise with per-channel mu."""
    return [m * ai + (1.0 - m) * bi for ai, bi, m in zip(a, b, mu)]


# ---------------------------------------------------------------------------
# state
# ---------------------------------------------------------------------------

class LayerState:
    """Per-layer recurrent state.

    ``x_att``/``x_ffn`` are the token-shift buffers (the previous token's input
    to each sub-block). ``aa``/``bb``/``pp`` are the WKV numerator, denominator
    and running max exponent; ``pp`` keeps the recurrence numerically stable in
    the same way a log-sum-exp does.
    """

    __slots__ = ("x_att", "x_ffn", "aa", "bb", "pp")

    def __init__(self, d):
        self.x_att = [0.0] * d
        self.x_ffn = [0.0] * d
        self.aa = [0.0] * d
        self.bb = [0.0] * d
        self.pp = [-1e30] * d

    def copy(self):
        s = LayerState.__new__(LayerState)
        s.x_att = list(self.x_att)
        s.x_ffn = list(self.x_ffn)
        s.aa = list(self.aa)
        s.bb = list(self.bb)
        s.pp = list(self.pp)
        return s

    def to_list(self):
        return [self.x_att, self.x_ffn, self.aa, self.bb, self.pp]

    @staticmethod
    def from_list(parts):
        s = LayerState.__new__(LayerState)
        s.x_att, s.x_ffn, s.aa, s.bb, s.pp = [list(p) for p in parts]
        return s


def new_state(n_layer=N_LAYER, d=D_MODEL):
    return [LayerState(d) for _ in range(n_layer)]


# ---------------------------------------------------------------------------
# blocks
# ---------------------------------------------------------------------------

def time_mix(w, x, st):
    """RWKV-4 time mixing. Mutates ``st``; returns the block output."""
    xk = lerp(x, st.x_att, w["mu_k"])
    xv = lerp(x, st.x_att, w["mu_v"])
    xr = lerp(x, st.x_att, w["mu_r"])
    st.x_att = list(x)

    k = matvec(w["Wk"], xk)
    v = matvec(w["Wv"], xv)
    r = [sigmoid(t) for t in matvec(w["Wr"], xr)]

    out = [0.0] * len(x)
    aa, bb, pp = st.aa, st.bb, st.pp
    # Stored raw and mapped through -exp so the per-channel decay is negative
    # by construction; an unconstrained parameter here could make the
    # recurrence grow without bound. The numpy training model applies the same
    # mapping to the same raw values.
    decay = [-math.exp(t) for t in w["decay_raw"]]
    first = w["first"]
    for i in range(len(x)):
        ki, vi = k[i], v[i]
        # read: blend the running average with the current token, which gets
        # its own "time_first" bonus so the newest review is not merely the
        # oldest entry of a geometric average.
        ww = first[i] + ki
        p = pp[i] if pp[i] > ww else ww
        e1 = math.exp(pp[i] - p)
        e2 = math.exp(ww - p)
        num = e1 * aa[i] + e2 * vi
        den = e1 * bb[i] + e2
        out[i] = r[i] * (num / den if den != 0.0 else 0.0)

        # write: decay the state, then fold in this token.
        ww2 = pp[i] + decay[i]
        p2 = ww2 if ww2 > ki else ki
        e1b = math.exp(ww2 - p2)
        e2b = math.exp(ki - p2)
        aa[i] = e1b * aa[i] + e2b * vi
        bb[i] = e1b * bb[i] + e2b
        pp[i] = p2
    return matvec(w["Wo"], out)


def channel_mix(w, x, st):
    xk = lerp(x, st.x_ffn, w["mu_k"])
    xr = lerp(x, st.x_ffn, w["mu_r"])
    st.x_ffn = list(x)
    k = matvec(w["Wk"], xk)
    # squared ReLU, as in RWKV's feed-forward block
    k = [(t * t) if t > 0.0 else 0.0 for t in k]
    kv = matvec(w["Wv"], k)
    r = [sigmoid(t) for t in matvec(w["Wr"], xr)]
    return [ri * kvi for ri, kvi in zip(r, kv)]


def step(weights, token, state):
    """Advance the model by one review token. Mutates ``state``."""
    x = matvec(weights["proj_W"], token)
    x = [xi + bi for xi, bi in zip(x, weights["proj_b"])]
    x = layer_norm(x, weights["ln0_g"], weights["ln0_b"])
    for li, st in enumerate(state):
        lw = weights["layers"][li]
        h = layer_norm(x, lw["ln1_g"], lw["ln1_b"])
        d = time_mix(lw["att"], h, st)
        x = [a + b for a, b in zip(x, d)]
        h = layer_norm(x, lw["ln2_g"], lw["ln2_b"])
        d = channel_mix(lw["ffn"], h, st)
        x = [a + b for a, b in zip(x, d)]
    return x


def run_sequence(weights, tokens, state=None):
    """Feed a list of token vectors; returns (final hidden, state)."""
    if state is None:
        state = new_state(len(weights["layers"]), len(weights["proj_b"]))
    x = [0.0] * len(weights["proj_b"])
    for tok in tokens:
        x = step(weights, tok, state)
    return x, state


# ---------------------------------------------------------------------------
# classifier head
# ---------------------------------------------------------------------------

# Standardised features are clipped to this many standard deviations.
#
# Without it a single feature drifting out of its training range can dominate
# everything else. That is not hypothetical: `desired_retention` read as a flat
# 0.9 instead of its real per-deck value landed ~7 SD out and pushed the linear
# model's output straight into its ceiling for every card. Training applies the
# same clip, so this changes nothing for in-range inputs.
FEAT_CLIP = 5.0


def normalise(vec, mean, std, clip=FEAT_CLIP):
    out = []
    for v, m, s in zip(vec, mean, std):
        z = (v - m) / s if s > 0 else (v - m)
        if z > clip:
            z = clip
        elif z < -clip:
            z = -clip
        out.append(z)
    return out


def head(weights, hidden, static, deck_idx):
    """Combine the RWKV state with the static features and score."""
    stat = normalise(static, weights["feat_mean"], weights["feat_std"])
    emb = weights["deck_emb"][min(deck_idx, len(weights["deck_emb"]) - 1)]
    z = list(hidden) + list(stat) + list(emb)
    h = matvec(weights["head_W1"], z)
    h = [max(0.0, hi + bi) for hi, bi in zip(h, weights["head_b1"])]
    logit = sum(a * b for a, b in zip(weights["head_W2"], h)) + weights["head_b2"]
    return logit


def probability(weights, logit):
    """Logit -> calibrated probability.

    Platt scaling with a > 0 is monotone, so this shifts the probability level
    without changing the ranking the column sorts by.
    """
    a = weights.get("calib_a", 1.0)
    b = weights.get("calib_b", 0.0)
    return sigmoid(a * logit + b)


def expected_count(weights, log_rate):
    """Head output -> expected number of failures over the horizon.

    The count model's head emits a log rate, so the prediction is exp(z).
    ``calib_a``/``calib_b`` act on the log rate, which makes the correction
    multiplicative in count space -- the right shape for a rate.
    """
    a = weights.get("calib_a", 1.0)
    b = weights.get("calib_b", 0.0)
    z = a * log_rate + b
    if z > 8.0:
        z = 8.0
    elif z < -30.0:
        z = -30.0
    return math.exp(z)


def output(weights, raw):
    """Map the head output through whichever link this model was trained with.

    Returns a probability for a classifier and an expected count for a count
    model, so callers do not need to branch on the model type.
    """
    if weights.get("output_mode") == "rate":
        return expected_count(weights, raw)
    return probability(weights, raw)


def predict(weights, tokens, static, deck_idx, state=None):
    """End-to-end score for one card. Returns (score, raw_output, state)."""
    toks = [normalise(t, weights["tok_mean"], weights["tok_std"]) for t in tokens]
    hidden, state = run_sequence(weights, toks, state)
    raw = head(weights, hidden, static, deck_idx)
    return output(weights, raw), raw, state


def predict_from_state(weights, state, hidden, static, deck_idx):
    """Score without replaying history, using a cached state and hidden vector."""
    raw = head(weights, hidden, static, deck_idx)
    return output(weights, raw), raw
