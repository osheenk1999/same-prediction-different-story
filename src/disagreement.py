"""Per-patient explanation disagreement (Krishna et al., TMLR 2024) with a
within-method noise floor.

between : 1 - mean top-k agreement over method pairs (averaged over seed pairs)
floor   : 1 - mean top-k agreement between seeds of the SAME stochastic method
excess  : between - floor   (disagreement not explained by explainer noise)
"""
from __future__ import annotations

from itertools import combinations, product

import numpy as np


def topk_sets(A: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-np.abs(A), axis=1)[:, :k]


def topk_agreement(A, B, k=3) -> np.ndarray:
    ta, tb = topk_sets(A, k), topk_sets(B, k)
    return (ta[:, :, None] == tb[:, None, :]).any(2).sum(1) / k


def compute(exact, kernel, lime, k=3) -> dict:
    """exact: (n,M); kernel, lime: (S,n,M)."""
    runs = {"exact": [exact], "kernel": list(kernel), "lime": list(lime)}
    pair = {}
    for a, b in combinations(runs, 2):
        pair[f"{a}-{b}"] = np.mean(
            [topk_agreement(x, y, k) for x, y in product(runs[a], runs[b])], axis=0)
    within = {m: np.mean([topk_agreement(x, y, k)
                          for x, y in combinations(runs[m], 2)], axis=0)
              for m in ("kernel", "lime")}
    between = 1 - np.mean(list(pair.values()), axis=0)
    floor = 1 - np.mean(list(within.values()), axis=0)
    return {"between": between, "floor": floor, "excess": between - floor,
            "pair_agreement": pair, "within_agreement": within}
