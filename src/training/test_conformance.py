"""Assert the numpy training model and the pure-Python serving model agree.

Two implementations of the same architecture exist because training wants
batched numpy while the add-on must run inside Anki's interpreter with no
dependencies. This test is what stops them drifting apart: if the add-on's
forward pass diverges from what was trained, predictions are quietly wrong.

Run: python -m training.test_conformance
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training import autograd as ag  # noqa: E402

ag.DTYPE = np.float64  # compare in double so the tolerance means something

from leechrwkv import model_io, rwkv  # noqa: E402
from leechrwkv.features import N_STATIC, N_TOKEN  # noqa: E402
from training import model_np as M  # noqa: E402


def main():
    n_decks = 5
    rng = np.random.default_rng(7)
    p = M.init_params(n_decks, seed=11)
    for t in p.values():
        t.data = t.data.astype(np.float64)

    flat = {k: v.data for k, v in p.items()}
    # Identity normalisation so both paths see the same numbers.
    meta = {
        "tok_mean": np.zeros(N_TOKEN), "tok_std": np.ones(N_TOKEN),
        "feat_mean": np.zeros(N_STATIC), "feat_std": np.ones(N_STATIC),
    }
    serving = model_io.to_serving(
        {k: v.tolist() for k, v in flat.items()},
        {k: v.tolist() for k, v in meta.items()},
    )

    worst = 0.0
    for trial, (T, deck) in enumerate([(1, 0), (2, 3), (5, 1), (17, 4), (40, 2)]):
        tokens = rng.normal(size=(T, N_TOKEN))
        static = rng.normal(size=N_STATIC)

        batch = M.Batch(
            tokens=tokens.reshape(T, 1, N_TOKEN),
            lengths=np.array([T]),
            static=static.reshape(1, N_STATIC),
            deck_idx=np.array([deck]),
            labels=np.array([1.0]),
            weights=np.array([1.0]),
        )
        np_logit = float(M.predict_logits(p, batch)[0])

        _prob, py_logit, _st = rwkv.predict(
            serving, [list(row) for row in tokens], list(static), deck)

        denom = max(1e-9, abs(np_logit) + abs(py_logit))
        rel = abs(np_logit - py_logit) / denom
        worst = max(worst, rel)
        print(f"  T={T:<3} deck={deck}  numpy={np_logit:+.9f}  "
              f"python={py_logit:+.9f}  rel={rel:.2e}")

    # Incremental stepping must match a single full pass, since the add-on
    # caches state and resumes from it after each new review.
    T = 12
    tokens = rng.normal(size=(T, N_TOKEN))
    full_hidden, _ = rwkv.run_sequence(serving, [list(r) for r in tokens])
    state = rwkv.new_state()
    hidden = None
    for row in tokens:
        hidden = rwkv.step(serving, list(row), state)
    inc = max(abs(a - b) for a, b in zip(full_hidden, hidden))
    print(f"\n  incremental vs full-pass hidden state: max abs diff {inc:.2e}")

    ok = worst < 1e-5 and inc < 1e-9
    print(f"\nworst relative logit difference: {worst:.3e}")
    print("CONFORMANCE PASSED" if ok else "CONFORMANCE FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
