"""Per-patient explanation disagreement, following Krishna et al. (TMLR 2024).

Key idea (response to feedback point 3): part of the disagreement between two
methods is just run-to-run noise of the stochastic explainers. We measure that
noise directly (same method, different seeds) and report disagreement *in
excess of* that floor.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.stats import spearmanr


def topk_agreement(a: np.ndarray, b: np.ndarray, k: int = 5) -> np.ndarray:
    """Fraction of top-k features (by |attribution|) shared by a and b, per row."""
    ta = np.argsort(-np.abs(a), axis=1)[:, :k]
    tb = np.argsort(-np.abs(b), axis=1)[:, :k]
    return np.array([len(set(x) & set(y)) / k for x, y in zip(ta, tb)])


def rank_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spearman correlation of |attribution| ranks, per row."""
    out = np.empty(len(a))
    for i in range(len(a)):
        r = spearmanr(np.abs(a[i]), np.abs(b[i])).statistic
        out[i] = 0.0 if np.isnan(r) else r
    return out


def _mean_runs(runs):
    return np.mean(np.stack(runs), axis=0) if isinstance(runs, list) else runs


def between_method_disagreement(expl: dict, k: int = 5) -> np.ndarray:
    """D_i = 1 - mean pairwise top-k agreement across methods (seed-averaged)."""
    mats = {m: _mean_runs(v) for m, v in expl.items()}
    agr = [topk_agreement(mats[a], mats[b], k) for a, b in combinations(mats, 2)]
    return 1 - np.mean(agr, axis=0)


def noise_floor(expl: dict, k: int = 5) -> np.ndarray:
    """Per-patient within-method disagreement: 1 - mean top-k agreement between
    seeds of the same stochastic method, averaged over stochastic methods.
    Deterministic methods (single array) contribute no noise."""
    floors = []
    for runs in expl.values():
        if isinstance(runs, list) and len(runs) > 1:
            agr = [topk_agreement(a, b, k) for a, b in combinations(runs, 2)]
            floors.append(1 - np.mean(agr, axis=0))
    if not floors:
        return np.zeros(len(next(iter(expl.values()))))
    return np.mean(floors, axis=0)


def excess_disagreement(expl: dict, k: int = 5) -> dict:
    d = between_method_disagreement(expl, k)
    f = noise_floor(expl, k)
    return {"between": d, "floor": f, "excess": d - f}
