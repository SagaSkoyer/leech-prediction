"""Model (de)serialisation.

Weights are stored as JSON holding nested lists of plain floats. That keeps the
serving path dependency-free -- the add-on can load a model without numpy --
at the cost of a ~500 KB file for this model's ~22k parameters, which is
irrelevant next to a 50 MB collection.

Two shapes are used:

flat
    ``{name: nested list}``, the form training works in, one entry per
    parameter tensor (see :data:`PARAM_SHAPES`).
serving
    the nested dict :mod:`leechrwkv.rwkv` expects.
"""

from __future__ import annotations

import json
import os

from .features import N_STATIC, N_TOKEN
from .rwkv import D_DECK_EMB, D_FFN, D_HEAD, D_MODEL, N_LAYER

FORMAT_VERSION = 1


def head_input_dim():
    return D_MODEL + N_STATIC + D_DECK_EMB


def param_shapes(n_decks):
    """Canonical name -> shape for every trainable tensor."""
    shapes = {
        "proj_W": (D_MODEL, N_TOKEN),
        "proj_b": (D_MODEL,),
        "ln0_g": (D_MODEL,),
        "ln0_b": (D_MODEL,),
        "deck_emb": (n_decks + 1, D_DECK_EMB),
        "head_W1": (D_HEAD, head_input_dim()),
        "head_b1": (D_HEAD,),
        "head_W2": (D_HEAD,),
        "head_b2": (),
    }
    for l in range(N_LAYER):
        shapes.update({
            f"l{l}_ln1_g": (D_MODEL,),
            f"l{l}_ln1_b": (D_MODEL,),
            f"l{l}_ln2_g": (D_MODEL,),
            f"l{l}_ln2_b": (D_MODEL,),
            f"l{l}_att_mu_k": (D_MODEL,),
            f"l{l}_att_mu_v": (D_MODEL,),
            f"l{l}_att_mu_r": (D_MODEL,),
            f"l{l}_att_decay_raw": (D_MODEL,),
            f"l{l}_att_first": (D_MODEL,),
            f"l{l}_att_Wk": (D_MODEL, D_MODEL),
            f"l{l}_att_Wv": (D_MODEL, D_MODEL),
            f"l{l}_att_Wr": (D_MODEL, D_MODEL),
            f"l{l}_att_Wo": (D_MODEL, D_MODEL),
            f"l{l}_ffn_mu_k": (D_MODEL,),
            f"l{l}_ffn_mu_r": (D_MODEL,),
            f"l{l}_ffn_Wk": (D_FFN, D_MODEL),
            f"l{l}_ffn_Wv": (D_MODEL, D_FFN),
            f"l{l}_ffn_Wr": (D_MODEL, D_MODEL),
        })
    return shapes


def to_serving(flat, meta):
    """flat parameter dict -> the nested dict rwkv.py consumes."""
    w = {
        "proj_W": flat["proj_W"],
        "proj_b": flat["proj_b"],
        "ln0_g": flat["ln0_g"],
        "ln0_b": flat["ln0_b"],
        "deck_emb": flat["deck_emb"],
        "head_W1": flat["head_W1"],
        "head_b1": flat["head_b1"],
        "head_W2": flat["head_W2"],
        "head_b2": flat["head_b2"],
        "tok_mean": meta["tok_mean"],
        "tok_std": meta["tok_std"],
        "feat_mean": meta["feat_mean"],
        "feat_std": meta["feat_std"],
        # Platt scaling; identity when the model was saved without it.
        "calib_a": float(meta.get("calib_a", 1.0)),
        "calib_b": float(meta.get("calib_b", 0.0)),
        # "prob" = top-decile classifier (sigmoid head);
        # "rate" = expected-failure-count model (Poisson/exp head).
        # Older model files predate this and are classifiers.
        "output_mode": meta.get("output_mode", "prob"),
        # Count models trained with a Poisson exposure offset need the same
        # log-exposure added to the head output at serving time.
        "use_offset": bool(meta.get("use_offset", False)),
        "layers": [],
    }
    for l in range(N_LAYER):
        w["layers"].append({
            "ln1_g": flat[f"l{l}_ln1_g"],
            "ln1_b": flat[f"l{l}_ln1_b"],
            "ln2_g": flat[f"l{l}_ln2_g"],
            "ln2_b": flat[f"l{l}_ln2_b"],
            "att": {
                "mu_k": flat[f"l{l}_att_mu_k"],
                "mu_v": flat[f"l{l}_att_mu_v"],
                "mu_r": flat[f"l{l}_att_mu_r"],
                "decay_raw": flat[f"l{l}_att_decay_raw"],
                "first": flat[f"l{l}_att_first"],
                "Wk": flat[f"l{l}_att_Wk"],
                "Wv": flat[f"l{l}_att_Wv"],
                "Wr": flat[f"l{l}_att_Wr"],
                "Wo": flat[f"l{l}_att_Wo"],
            },
            "ffn": {
                "mu_k": flat[f"l{l}_ffn_mu_k"],
                "mu_r": flat[f"l{l}_ffn_mu_r"],
                "Wk": flat[f"l{l}_ffn_Wk"],
                "Wv": flat[f"l{l}_ffn_Wv"],
                "Wr": flat[f"l{l}_ffn_Wr"],
            },
        })
    return w


def save(path, flat, meta):
    """Write a model file. ``flat`` values may be numpy arrays or nested lists."""
    def tolist(v):
        if hasattr(v, "tolist"):
            return v.tolist()
        return v

    payload = {
        "format": FORMAT_VERSION,
        "params": {k: tolist(v) for k, v in flat.items()},
        "meta": {k: tolist(v) for k, v in meta.items()},
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf8") as fh:
        json.dump(payload, fh)
    os.replace(tmp, path)


def load(path):
    """Read a model file. Returns ``(serving_weights, meta)``."""
    with open(path, encoding="utf8") as fh:
        payload = json.load(fh)
    if payload.get("format") != FORMAT_VERSION:
        raise ValueError(
            f"model format {payload.get('format')!r} is not supported "
            f"(expected {FORMAT_VERSION})")
    meta = payload["meta"]
    return to_serving(payload["params"], meta), meta
