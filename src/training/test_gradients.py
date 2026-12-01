"""Finite-difference check of every parameter gradient.

Run: python -m training.test_gradients
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training import autograd as ag  # noqa: E402

# Finite differences need more precision than float32 provides.
ag.DTYPE = np.float64

from training import model_np as M  # noqa: E402


def make_batch(B=3, T=4, n_token=23, n_static=26, n_decks=4, seed=1):
    rng = np.random.default_rng(seed)
    return M.Batch(
        tokens=rng.normal(size=(T, B, n_token)),
        lengths=np.array([T, T - 1, T - 2][:B]),
        static=rng.normal(size=(B, n_static)),
        deck_idx=np.array([0, 2, 1][:B]),
        labels=np.array([1.0, 0.0, 1.0][:B]),
        weights=np.array([1.0, 1.0, 2.0][:B]),
    )


def loss_of(p, batch):
    ag.tape().clear()
    for t in p.values():
        t.zero_grad()
    logit = M.forward(p, batch)
    return ag.bce_with_logits(logit, batch.labels, batch.weights)


def main():
    from leechrwkv.features import N_STATIC, N_TOKEN

    n_decks = 4
    batch = make_batch(n_token=N_TOKEN, n_static=N_STATIC, n_decks=n_decks)
    p = M.init_params(n_decks, seed=3)
    for t in p.values():
        t.data = t.data.astype(np.float64)
        t.grad = np.zeros_like(t.data)

    print(f"parameters: {M.n_params(p)}")

    loss = loss_of(p, batch)
    ag.tape().backward(loss)
    analytic = {k: v.grad.copy() for k, v in p.items()}

    eps = 1e-6
    worst = []
    dead = []
    rng = np.random.default_rng(0)
    for name, t in sorted(p.items()):
        flat = t.data.reshape(-1)
        g = analytic[name].reshape(-1)
        n = flat.size

        # An identically-zero gradient is a failure, not a pass: comparing 0
        # against 0 reports zero error while testing nothing. Zero-initialised
        # head_W2 hid exactly this way, killing the entire model.
        if not np.any(g != 0):
            dead.append(name)
            print(f"  DEAD {name:<22} analytic gradient is identically zero")
            continue

        # Prefer coordinates that actually carry gradient, so the comparison is
        # meaningful; fall back to random ones if few are non-zero.
        nz = np.flatnonzero(g)
        pick = nz if nz.size <= 5 else rng.choice(nz, size=5, replace=False)

        errs = []
        for i in pick:
            orig = flat[i]
            flat[i] = orig + eps
            lp = loss_of(p, batch).data.item()
            flat[i] = orig - eps
            lm = loss_of(p, batch).data.item()
            flat[i] = orig
            num = (lp - lm) / (2 * eps)
            ana = g[i]
            denom = max(1e-8, abs(num) + abs(ana))
            errs.append(abs(num - ana) / denom)
        m = max(errs)
        worst.append((m, name))
        status = "ok " if m < 1e-4 else "BAD"
        print(f"  {status} {name:<22} max rel err {m:.2e}  "
              f"({nz.size}/{n} non-zero)")

    worst.sort(reverse=True)
    print(f"\nworst: {worst[0][1]} {worst[0][0]:.3e}")
    if dead:
        print(f"FAILED: {len(dead)} tensor(s) with no gradient: "
              f"{', '.join(dead)}")
        return 1
    if worst[0][0] < 1e-4:
        print("GRADIENT CHECK PASSED")
        return 0
    print("GRADIENT CHECK FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
