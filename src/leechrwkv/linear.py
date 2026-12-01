"""A log-linear GLM over the static features -- the `Leech_Regression` column.

A deliberately simple second opinion on the same question the RWKV answers:
how many times will this card be failed over the horizon? 27 parameters
(26 coefficients and an intercept) against the RWKV's 22,225, reading only the
hand-engineered static summaries and no review sequence at all. Scoring is one
dot product, so it needs no cached hidden state and no numpy.

Fitted with a Poisson loss and the same ``log(expected_reviews)`` exposure
offset as the neural model, so the two columns are in identical units and can
be read side by side. Both are expected counts, which lets you pick whatever
cut-off you want by sorting, rather than having a decile baked in.

It has **no deck term** by design. One global rule applies everywhere, which is
what makes it degrade gracefully on decks with little data -- it cannot learn a
deck-specific inversion the way a learned embedding can. The trade is that
decks with different base rates are systematically mis-levelled, since the
rate scaling is global rather than per deck.

``output_mode`` mirrors :mod:`leechrwkv.model_io`: ``"rate"`` is a Poisson
count (the default), ``"prob"`` a logistic probability, so the same file format
covers either fit.
"""

from __future__ import annotations

import json
import math
import os

FORMAT_VERSION = 2

LOG_RATE_CLAMP = 8.0

# Was imported from the RWKV module so both models standardised identically.
# Kept as a literal here so this module no longer pulls in RWKV at all; the
# two must stay equal if the sequence model is switched back on.
# from .rwkv import FEAT_CLIP  # noqa: E402  (kept next to its use)
FEAT_CLIP = 5.0  # must match leechrwkv.rwkv.FEAT_CLIP


def sigmoid(v):
    if v >= 0:
        return 1.0 / (1.0 + math.exp(-v))
    e = math.exp(v)
    return e / (1.0 + e)


class LinearModel:
    __slots__ = ("coef", "intercept", "feat_mean", "feat_std", "calib_a",
                 "calib_b", "output_mode", "use_offset", "meta")

    def __init__(self, coef, intercept, feat_mean, feat_std, calib_a=1.0,
                 calib_b=0.0, output_mode="rate", use_offset=True, meta=None):
        self.coef = list(coef)
        self.intercept = float(intercept)
        self.feat_mean = list(feat_mean)
        self.feat_std = list(feat_std)
        self.calib_a = float(calib_a)
        self.calib_b = float(calib_b)
        self.output_mode = output_mode
        self.use_offset = bool(use_offset)
        self.meta = meta or {}

    def linear_predictor(self, static_raw):
        """Dot product with standardised, clipped features, plus intercept.

        The clip matters more here than for the RWKV: a linear model has no
        saturating nonlinearity, so one out-of-range feature scales the output
        without limit. Training clips identically.
        """
        total = self.intercept
        clip = FEAT_CLIP
        for v, m, s, c in zip(static_raw, self.feat_mean, self.feat_std,
                              self.coef):
            z = (v - m) / s if s > 0 else (v - m)
            if z > clip:
                z = clip
            elif z < -clip:
                z = -clip
            total += c * z
        return total

    def raw(self, static_raw, log_exposure=0.0):
        """Linear predictor with the exposure offset folded in."""
        z = self.linear_predictor(static_raw)
        if self.use_offset:
            z += log_exposure
        return z

    def score(self, static_raw, log_exposure=0.0):
        """Expected failure count (rate mode) or probability (prob mode)."""
        z = self.calib_a * self.raw(static_raw, log_exposure) + self.calib_b
        if self.output_mode == "rate":
            return math.exp(max(-30.0, min(LOG_RATE_CLAMP, z)))
        return sigmoid(z)

    def feature_weights(self):
        """(name, coefficient) pairs, largest magnitude first.

        Coefficients are on standardised features, so their magnitudes are
        directly comparable -- which makes this the one genuinely inspectable
        part of the whole add-on.
        """
        names = self.meta.get("static_names") or [
            f"f{i}" for i in range(len(self.coef))]
        pairs = list(zip(names, self.coef))
        pairs.sort(key=lambda kv: -abs(kv[1]))
        return pairs


def save(path, params, meta):
    payload = {
        "format": FORMAT_VERSION,
        "coef": [float(c) for c in params["coef"]],
        "intercept": float(params["intercept"]),
        "feat_mean": [float(v) for v in params["feat_mean"]],
        "feat_std": [float(v) for v in params["feat_std"]],
        "calib_a": float(params.get("calib_a", 1.0)),
        "calib_b": float(params.get("calib_b", 0.0)),
        "output_mode": params.get("output_mode", "rate"),
        "use_offset": bool(params.get("use_offset", True)),
        "meta": meta,
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf8") as fh:
        json.dump(payload, fh, indent=1)
    os.replace(tmp, path)


def load(path):
    with open(path, encoding="utf8") as fh:
        payload = json.load(fh)
    if payload.get("format") != FORMAT_VERSION:
        raise ValueError(
            f"linear model format {payload.get('format')!r} is not supported "
            f"(expected {FORMAT_VERSION})")
    return LinearModel(
        coef=payload["coef"],
        intercept=payload["intercept"],
        feat_mean=payload["feat_mean"],
        feat_std=payload["feat_std"],
        calib_a=payload.get("calib_a", 1.0),
        calib_b=payload.get("calib_b", 0.0),
        output_mode=payload.get("output_mode", "rate"),
        use_offset=payload.get("use_offset", True),
        meta=payload.get("meta") or {},
    )
