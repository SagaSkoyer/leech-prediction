"""Batched numpy RWKV for training.

Mirrors :mod:`leechrwkv.rwkv` operation for operation; ``test_conformance.py``
asserts the two produce the same logits to 1e-5 so the add-on cannot silently
drift from what was trained.

Sequences in a batch are left-aligned and padded at the end. The classifier
reads the hidden state at each example's own final review via
:func:`autograd.pick_time`, so the padded steps are computed but never
observed -- no masking of the recurrence itself is needed.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from leechrwkv.model_io import head_input_dim, param_shapes  # noqa: E402
from leechrwkv.rwkv import D_MODEL, N_LAYER  # noqa: E402

from . import autograd as ag  # noqa: E402
from .autograd import Tensor  # noqa: E402


def init_params(n_decks, seed=0):
    """Small random init. Returns ``{name: Tensor}`` with grads enabled."""
    rng = np.random.default_rng(seed)
    shapes = param_shapes(n_decks)
    p = {}
    for name, shape in shapes.items():
        if name.endswith("_g"):                      # layer-norm gain
            v = np.ones(shape)
        elif name.endswith("_b") or name == "head_b2":
            v = np.zeros(shape)
        elif name == "head_W2":
            # A 1-D *weight*, not a bias. Zero-initialising this silently kills
            # the whole model: the logit is identically 0 and no gradient flows
            # past it into the head or the RWKV body.
            v = rng.normal(0.0, 1.0 / np.sqrt(shape[0]), size=shape)
        elif "_mu_" in name:
            # Token-shift mixes start near "mostly the current token".
            v = rng.uniform(0.5, 0.95, size=shape)
        elif name.endswith("decay_raw"):
            # -exp(raw): raw in [-3, 1] gives per-channel decay spanning
            # roughly -0.05 (remembers a long way) to -2.7 (very local).
            v = np.linspace(-3.0, 1.0, shape[0])
        elif name.endswith("att_first"):
            v = rng.normal(0.0, 0.3, size=shape)
        elif name == "deck_emb":
            v = rng.normal(0.0, 0.1, size=shape)
        elif len(shape) == 2:
            v = rng.normal(0.0, 1.0 / np.sqrt(shape[1]), size=shape)
        else:
            v = np.zeros(shape)
        p[name] = Tensor(v, requires_grad=True)
    return p


class Batch:
    """One padded batch of examples."""

    def __init__(self, tokens, lengths, static, deck_idx, labels, weights,
                 offset=None):
        self.tokens = tokens        # (T, B, n_token)
        self.lengths = lengths      # (B,) real sequence lengths
        self.static = static        # (B, n_static) already normalised
        self.deck_idx = deck_idx    # (B,)
        self.labels = labels        # (B,)
        self.weights = weights      # (B,)
        self.offset = offset        # (B,) log exposure, count model only


def _time_mix(w, x, st, l):
    """One RWKV-4 time-mixing step. ``st`` is a mutable dict of Tensors."""
    xp = st["x_att"]
    mu_k, mu_v, mu_r = w[f"l{l}_att_mu_k"], w[f"l{l}_att_mu_v"], w[f"l{l}_att_mu_r"]
    xk = ag.add(ag.mul(x, mu_k), ag.mul(xp, ag.add_const(ag.scale(mu_k, -1.0), 1.0)))
    xv = ag.add(ag.mul(x, mu_v), ag.mul(xp, ag.add_const(ag.scale(mu_v, -1.0), 1.0)))
    xr = ag.add(ag.mul(x, mu_r), ag.mul(xp, ag.add_const(ag.scale(mu_r, -1.0), 1.0)))
    st["x_att"] = x

    k = ag.linear(xk, w[f"l{l}_att_Wk"])
    v = ag.linear(xv, w[f"l{l}_att_Wv"])
    r = ag.sigmoid(ag.linear(xr, w[f"l{l}_att_Wr"]))

    aa, bb, pp = st["aa"], st["bb"], st["pp"]
    first = w[f"l{l}_att_first"]
    decay = ag.neg_exp(w[f"l{l}_att_decay_raw"])

    # read
    ww = ag.add(first, k)
    p = ag.maximum(pp, ww)
    e1 = ag.exp(ag.sub(pp, p))
    e2 = ag.exp(ag.sub(ww, p))
    num = ag.add(ag.mul(e1, aa), ag.mul(e2, v))
    den = ag.add(ag.mul(e1, bb), e2)
    wkv = ag.div(num, den)
    out = ag.linear(ag.mul(r, wkv), w[f"l{l}_att_Wo"])

    # write
    ww2 = ag.add(pp, decay)
    p2 = ag.maximum(ww2, k)
    e1b = ag.exp(ag.sub(ww2, p2))
    e2b = ag.exp(ag.sub(k, p2))
    st["aa"] = ag.add(ag.mul(e1b, aa), ag.mul(e2b, v))
    st["bb"] = ag.add(ag.mul(e1b, bb), e2b)
    st["pp"] = p2
    return out


def _channel_mix(w, x, st, l):
    xp = st["x_ffn"]
    mu_k, mu_r = w[f"l{l}_ffn_mu_k"], w[f"l{l}_ffn_mu_r"]
    xk = ag.add(ag.mul(x, mu_k), ag.mul(xp, ag.add_const(ag.scale(mu_k, -1.0), 1.0)))
    xr = ag.add(ag.mul(x, mu_r), ag.mul(xp, ag.add_const(ag.scale(mu_r, -1.0), 1.0)))
    st["x_ffn"] = x
    k = ag.sq_relu(ag.linear(xk, w[f"l{l}_ffn_Wk"]))
    kv = ag.linear(k, w[f"l{l}_ffn_Wv"])
    r = ag.sigmoid(ag.linear(xr, w[f"l{l}_ffn_Wr"]))
    return ag.mul(r, kv)


def forward(p, batch):
    """Returns the (B,) logit Tensor for a padded batch."""
    T, B, _ = batch.tokens.shape

    state = []
    for _ in range(N_LAYER):
        state.append({
            "x_att": Tensor(np.zeros((B, D_MODEL))),
            "x_ffn": Tensor(np.zeros((B, D_MODEL))),
            "aa": Tensor(np.zeros((B, D_MODEL))),
            "bb": Tensor(np.zeros((B, D_MODEL))),
            # -1e30 makes the first read return v exactly, matching rwkv.py
            "pp": Tensor(np.full((B, D_MODEL), -1e30)),
        })

    hiddens = []
    for t in range(T):
        x = ag.linear(Tensor(batch.tokens[t]), p["proj_W"])
        x = ag.add(x, p["proj_b"])
        x = ag.layer_norm(x, p["ln0_g"], p["ln0_b"])
        for l in range(N_LAYER):
            h = ag.layer_norm(x, p[f"l{l}_ln1_g"], p[f"l{l}_ln1_b"])
            x = ag.add(x, _time_mix(p, h, state[l], l))
            h = ag.layer_norm(x, p[f"l{l}_ln2_g"], p[f"l{l}_ln2_b"])
            x = ag.add(x, _channel_mix(p, h, state[l], l))
        hiddens.append(x)

    hidden = ag.pick_time(hiddens, batch.lengths - 1)
    emb = ag.gather_rows(p["deck_emb"], batch.deck_idx)
    z = ag.concat([hidden, Tensor(batch.static), emb])
    h = ag.relu(ag.add(ag.linear(z, p["head_W1"]), p["head_b1"]))
    # head_W2 is (D_HEAD,) so reshape to a 1-row matrix for the final projection
    w2 = p["head_W2"]
    logit = ag.linear(h, _as_row(w2))
    logit = ag.add(logit, p["head_b2"])
    return _squeeze_last(logit)


def _as_row(t):
    """View a (d,) parameter as (1, d) without breaking the gradient path."""
    out = ag.Tensor(t.data.reshape(1, -1))
    out._need()

    def bw():
        if t.grad is not None:
            t.grad += out.grad.reshape(-1)
    ag.tape().record(bw)
    return out


def _squeeze_last(t):
    out = ag.Tensor(t.data[:, 0])
    out._need()

    def bw():
        if t.grad is not None:
            t.grad[:, 0] += out.grad
    ag.tape().record(bw)
    return out


def predict_logits(p, batch):
    """Forward with the tape disabled -- for evaluation."""
    tp = ag.tape()
    was = tp.enabled
    tp.enabled = False
    try:
        return forward(p, batch).data.copy()
    finally:
        tp.enabled = was
        tp.clear()


def to_flat(p):
    return {k: v.data.copy() for k, v in p.items()}


def n_params(p):
    return int(sum(v.data.size for v in p.values()))


__all__ = ["init_params", "Batch", "forward", "predict_logits", "to_flat",
           "n_params", "head_input_dim"]
