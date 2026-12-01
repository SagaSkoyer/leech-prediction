"""A minimal tape-based reverse-mode autodiff over numpy arrays.

Only what the RWKV model needs. Hand-deriving the backward pass of the WKV
recurrence is error-prone, and a bad gradient shows up as "training is a bit
worse" rather than as a crash, so the model is expressed as a forward pass here
and the gradients are checked against finite differences in
``test_gradients.py``.
"""

from __future__ import annotations

import numpy as np

DTYPE = np.float32


def _unbroadcast(grad, shape):
    """Sum a gradient back down to ``shape`` after numpy broadcasting."""
    if grad.shape == shape:
        return grad
    # Leading axes that broadcasting added.
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    # Axes that were size 1 and got stretched.
    for i, n in enumerate(shape):
        if n == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad.reshape(shape)


class Tape:
    """Records operations so :meth:`backward` can walk them in reverse."""

    def __init__(self):
        self.ops = []
        self.enabled = True

    def record(self, fn):
        if self.enabled:
            self.ops.append(fn)

    def backward(self, root):
        root.grad = np.ones_like(root.data)
        for fn in reversed(self.ops):
            fn()

    def clear(self):
        self.ops = []


_TAPE = Tape()


def tape():
    return _TAPE


class Tensor:
    __slots__ = ("data", "grad", "requires_grad")

    def __init__(self, data, requires_grad=False):
        self.data = np.asarray(data, dtype=DTYPE)
        self.requires_grad = requires_grad
        self.grad = np.zeros_like(self.data) if requires_grad else None

    @property
    def shape(self):
        return self.data.shape

    def zero_grad(self):
        if self.grad is not None:
            self.grad.fill(0.0)

    def _need(self):
        if self.grad is None:
            self.grad = np.zeros_like(self.data)

    def __repr__(self):
        return f"Tensor(shape={self.data.shape})"


def _out(data, *parents):
    t = Tensor(data)
    if any(p.requires_grad or p.grad is not None for p in parents):
        t._need()
    return t


# ---------------------------------------------------------------------------
# elementwise
# ---------------------------------------------------------------------------

def add(a, b):
    out = _out(a.data + b.data, a, b)

    def bw():
        if a.grad is not None:
            a.grad += _unbroadcast(out.grad, a.data.shape)
        if b.grad is not None:
            b.grad += _unbroadcast(out.grad, b.data.shape)
    _TAPE.record(bw)
    return out


def sub(a, b):
    out = _out(a.data - b.data, a, b)

    def bw():
        if a.grad is not None:
            a.grad += _unbroadcast(out.grad, a.data.shape)
        if b.grad is not None:
            b.grad -= _unbroadcast(out.grad, b.data.shape)
    _TAPE.record(bw)
    return out


def mul(a, b):
    out = _out(a.data * b.data, a, b)

    def bw():
        if a.grad is not None:
            a.grad += _unbroadcast(out.grad * b.data, a.data.shape)
        if b.grad is not None:
            b.grad += _unbroadcast(out.grad * a.data, b.data.shape)
    _TAPE.record(bw)
    return out


def div(a, b):
    out = _out(a.data / b.data, a, b)

    def bw():
        if a.grad is not None:
            a.grad += _unbroadcast(out.grad / b.data, a.data.shape)
        if b.grad is not None:
            b.grad += _unbroadcast(-out.grad * a.data / (b.data ** 2),
                                   b.data.shape)
    _TAPE.record(bw)
    return out


def scale(a, k):
    out = _out(a.data * k, a)

    def bw():
        if a.grad is not None:
            a.grad += out.grad * k
    _TAPE.record(bw)
    return out


def add_const(a, k):
    out = _out(a.data + k, a)

    def bw():
        if a.grad is not None:
            a.grad += out.grad
    _TAPE.record(bw)
    return out


def exp(a):
    out = _out(np.exp(a.data), a)

    def bw():
        if a.grad is not None:
            a.grad += out.grad * out.data
    _TAPE.record(bw)
    return out


def neg_exp(a):
    """-exp(a); used to force the RWKV decay parameter negative."""
    e = np.exp(a.data)
    out = _out(-e, a)

    def bw():
        if a.grad is not None:
            a.grad += out.grad * (-e)
    _TAPE.record(bw)
    return out


def sigmoid(a):
    x = a.data
    s = np.empty_like(x)
    pos = x >= 0
    s[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    s[~pos] = ex / (1.0 + ex)
    out = _out(s, a)

    def bw():
        if a.grad is not None:
            a.grad += out.grad * s * (1.0 - s)
    _TAPE.record(bw)
    return out


def relu(a):
    mask = a.data > 0
    out = _out(a.data * mask, a)

    def bw():
        if a.grad is not None:
            a.grad += out.grad * mask
    _TAPE.record(bw)
    return out


def sq_relu(a):
    """relu(a)**2, the RWKV feed-forward nonlinearity."""
    r = np.maximum(a.data, 0.0)
    out = _out(r * r, a)

    def bw():
        if a.grad is not None:
            a.grad += out.grad * 2.0 * r
    _TAPE.record(bw)
    return out


def maximum(a, b):
    """Elementwise max of two tensors."""
    ma = a.data >= b.data
    out = _out(np.where(ma, a.data, b.data), a, b)

    def bw():
        if a.grad is not None:
            a.grad += _unbroadcast(out.grad * ma, a.data.shape)
        if b.grad is not None:
            b.grad += _unbroadcast(out.grad * (~ma), b.data.shape)
    _TAPE.record(bw)
    return out


# ---------------------------------------------------------------------------
# linear algebra
# ---------------------------------------------------------------------------

def linear(x, W):
    """x (B, in) @ W.T where W is (out, in) -- matches rwkv.py's row-major W."""
    out = _out(x.data @ W.data.T, x, W)

    def bw():
        if x.grad is not None:
            x.grad += out.grad @ W.data
        if W.grad is not None:
            W.grad += out.grad.T @ x.data
    _TAPE.record(bw)
    return out


def layer_norm(x, g, b, eps=1e-5):
    mean = x.data.mean(axis=-1, keepdims=True)
    xc = x.data - mean
    var = (xc * xc).mean(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xhat = xc * inv
    out = _out(xhat * g.data + b.data, x, g, b)
    n = x.data.shape[-1]

    def bw():
        go = out.grad
        if g.grad is not None:
            g.grad += _unbroadcast((go * xhat).reshape(-1, n).sum(axis=0),
                                   g.data.shape)
        if b.grad is not None:
            b.grad += _unbroadcast(go.reshape(-1, n).sum(axis=0), b.data.shape)
        if x.grad is not None:
            dxhat = go * g.data
            x.grad += inv / n * (
                n * dxhat
                - dxhat.sum(axis=-1, keepdims=True)
                - xhat * (dxhat * xhat).sum(axis=-1, keepdims=True)
            )
    _TAPE.record(bw)
    return out


def concat(parts, axis=-1):
    out = _out(np.concatenate([p.data for p in parts], axis=axis), *parts)
    sizes = [p.data.shape[axis] for p in parts]

    def bw():
        offs = 0
        for p, n in zip(parts, sizes):
            if p.grad is not None:
                sl = [slice(None)] * out.grad.ndim
                sl[axis] = slice(offs, offs + n)
                p.grad += out.grad[tuple(sl)]
            offs += n
    _TAPE.record(bw)
    return out


def gather_rows(table, idx):
    """table (N, d), idx (B,) -> (B, d). Used for the deck embedding."""
    out = _out(table.data[idx], table)

    def bw():
        if table.grad is not None:
            np.add.at(table.grad, idx, out.grad)
    _TAPE.record(bw)
    return out


def pick_time(states, idx):
    """``states`` is a list of T tensors of shape (B, d); ``idx`` is (B,).

    Returns (B, d) taking row b from ``states[idx[b]]`` -- how each example's
    own final review is selected out of a right-padded batch.
    """
    T = len(states)
    B, d = states[0].data.shape
    data = np.empty((B, d), dtype=DTYPE)
    idx = np.asarray(idx)
    for t in range(T):
        m = idx == t
        if m.any():
            data[m] = states[t].data[m]
    out = _out(data, *states)

    def bw():
        for t in range(T):
            m = idx == t
            if m.any() and states[t].grad is not None:
                states[t].grad[m] += out.grad[m]
    _TAPE.record(bw)
    return out


LOG_RATE_CLAMP = 8.0  # exp(8) ~ 3000 failures; far above anything observed


def poisson_nll(log_rate, target, weight, offset=None):
    """Mean Poisson negative log-likelihood, dropping the constant log(y!).

    ``log_rate`` is the raw head output; the predicted count is exp(log_rate).
    Loss per example is ``exp(z) - y*z``.

    Poisson is used rather than negative binomial even though failure counts
    over six months are badly overdispersed. Poisson remains a valid *quasi-
    likelihood for the mean*, which is the quantity being asked for ("expected
    re-reviews"); only the implied variance is wrong, and nothing here reports
    a predictive interval. Negative binomial would need lgamma/digamma in the
    autodiff for no gain in the point estimate.

    ``z`` is clamped because a single card with 100+ failures can otherwise
    push exp(z) to overflow early in training. The clamp is applied inside the
    gradient too, so saturated examples stop pulling.

    ``offset`` is an optional per-example log-exposure added to the head
    output, making this a Poisson GLM with an offset: the model then predicts
    a per-review failure *rate* rather than an absolute count. That matters
    here because study volume is not stationary -- failures per card swing ~30x
    across this collection's history -- while the per-review rate is far
    steadier.
    """
    raw = log_rate.data if offset is None else log_rate.data + offset
    z = np.clip(raw, -30.0, LOG_RATE_CLAMP)
    saturated = (raw > LOG_RATE_CLAMP) | (raw < -30.0)
    y = np.asarray(target, dtype=log_rate.data.dtype)
    rate = np.exp(z)
    wsum = weight.sum()
    out = _out(np.array(((rate - y * z) * weight).sum() / wsum), log_rate)

    def bw():
        if log_rate.grad is not None:
            g = out.grad * weight * (rate - y) / wsum
            g = np.where(saturated, 0.0, g)
            log_rate.grad += g
    _TAPE.record(bw)
    return out


def bce_with_logits(logit, target, weight):
    """Mean binary cross-entropy. ``logit``/``target``/``weight`` are (B,)."""
    z = logit.data
    t = target
    # log(1 + exp(-|z|)) + max(z,0) - z*t, the numerically stable form
    loss = np.maximum(z, 0) - z * t + np.log1p(np.exp(-np.abs(z)))
    wsum = weight.sum()
    out = _out(np.array((loss * weight).sum() / wsum), logit)

    def bw():
        if logit.grad is not None:
            p = np.empty_like(z)
            pos = z >= 0
            p[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
            ex = np.exp(z[~pos])
            p[~pos] = ex / (1.0 + ex)
            logit.grad += out.grad * weight * (p - t) / wsum
    _TAPE.record(bw)
    return out
