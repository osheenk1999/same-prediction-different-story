"""Three local explanation methods over the same 12 feature groups and the same
value function, so differences come from the methods, not from setup.

Value function (interventional): v(S) = mean_b f(x_S, b_notS) over a fixed
background sample b. f = predicted probability of 30-day readmission.

  exact_shapley : exact Shapley values (all 2^12 coalitions). Deterministic.
  kernel_shap   : KernelSHAP (Lundberg & Lee 2017): sampled coalitions, Shapley
                  kernel weights, efficiency-constrained weighted regression.
                  Stochastic (seed).
  lime          : LIME (Ribeiro et al. 2016) with a binary interpretable
                  representation (feature kept vs. replaced by background),
                  exponential kernel on cosine distance, weighted ridge.
                  Stochastic (seed).
"""
from __future__ import annotations

from math import comb, factorial

import numpy as np


class ValueFn:
    def __init__(self, predict, background: np.ndarray, groups: list[list[int]]):
        self.predict, self.bg, self.groups = predict, background, groups
        self.M = len(groups)
        self.col_of = np.zeros(background.shape[1], dtype=int)
        for g, cols in enumerate(groups):
            self.col_of[cols] = g

    def __call__(self, x: np.ndarray, Z: np.ndarray) -> np.ndarray:
        """x: (d,), Z: (n, M) binary coalitions -> v for each coalition (n,)."""
        B = len(self.bg)
        keep = Z[:, self.col_of].astype(bool)            # (n, d)
        X = np.where(keep[:, None, :], x[None, None, :], self.bg[None, :, :])
        p = self.predict(X.reshape(-1, X.shape[-1]))
        return p.reshape(len(Z), B).mean(1)


def _all_coalitions(M):
    idx = np.arange(2 ** M)
    return ((idx[:, None] >> np.arange(M)) & 1).astype(np.int8)


def exact_shapley(vf: ValueFn, x: np.ndarray) -> np.ndarray:
    M = vf.M
    Z = _all_coalitions(M)
    v = vf(x, Z)
    size = Z.sum(1)
    w = np.array([factorial(s) * factorial(M - s - 1) / factorial(M) for s in range(M)])
    phi = np.zeros(M)
    idx = np.arange(2 ** M)
    for j in range(M):
        without = idx[Z[:, j] == 0]
        phi[j] = np.sum(w[size[without]] * (v[without | (1 << j)] - v[without]))
    return phi


def kernel_shap(vf: ValueFn, x, rng, nsamples=256):
    M = vf.M
    ks = np.arange(1, M)
    pk = (M - 1) / (ks * (M - ks))
    pk = pk / pk.sum()
    sizes = rng.choice(ks, size=nsamples, p=pk)
    Z = np.zeros((nsamples, M), dtype=np.int8)
    for i, s in enumerate(sizes):
        Z[i, rng.choice(M, s, replace=False)] = 1
    v = vf(x, np.vstack([Z, np.zeros((1, M), np.int8), np.ones((1, M), np.int8)]))
    v0, v1, vz = v[-2], v[-1], v[:-2]
    # sampling already follows the Shapley kernel -> equal weights.
    # Efficiency constraint: eliminate last coefficient.
    y = vz - v0 - Z[:, -1] * (v1 - v0)
    A = Z[:, :-1] - Z[:, [-1]]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return np.append(coef, (v1 - v0) - coef.sum())


def lime(vf: ValueFn, x, rng, nsamples=512, width=0.25, alpha=1.0):
    M = vf.M
    n_on = rng.integers(1, M + 1, size=nsamples)
    Z = np.zeros((nsamples, M), dtype=np.int8)
    for i, s in enumerate(n_on):
        Z[i, rng.choice(M, s, replace=False)] = 1
    Z[0] = 1  # include the instance itself, as LIME does
    v = vf(x, Z)
    cos = Z.sum(1) / np.sqrt(Z.sum(1) * M)
    w = np.exp(-((1 - cos) ** 2) / width ** 2)
    Xd = np.hstack([np.ones((nsamples, 1)), Z])
    W = Xd * w[:, None]
    reg = alpha * np.eye(M + 1); reg[0, 0] = 0
    beta = np.linalg.solve(Xd.T @ W + reg, W.T @ v)
    return beta[1:]


def explain_all(vf, X, seeds=(0, 1, 2)):
    """Returns dict: exact -> (n, M); kernel/lime -> list of (n, M) per seed."""
    n, M = len(X), vf.M
    out = {"exact": np.zeros((n, M)),
           "kernel": [np.zeros((n, M)) for _ in seeds],
           "lime": [np.zeros((n, M)) for _ in seeds]}
    for i, x in enumerate(X):
        out["exact"][i] = exact_shapley(vf, x)
        for s_i, s in enumerate(seeds):
            rng = np.random.default_rng(1000 * s + i)
            out["kernel"][s_i][i] = kernel_shap(vf, x, rng)
            out["lime"][s_i][i] = lime(vf, x, rng)
    return out
