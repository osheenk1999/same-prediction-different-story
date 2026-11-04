"""Synthetic validation (E2): plant extra disagreement in one known subgroup and
check whether the search recovers it (recall@N) and how many other subgroups it
flags on held-out data (false flags)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .subgroups import score_subgroups


def plant(D: np.ndarray, mask: np.ndarray, effect: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    D2 = D.copy()
    D2[mask] = np.clip(D2[mask] + effect + rng.normal(0, 0.02, mask.sum()), 0, 1)
    return D2


def recovery_trial(meta: pd.DataFrame, D, p, attrs, target_desc, target_mask,
                   effect=0.1, top_n=10, seed=0, **kw):
    D2 = plant(D, target_mask, effect, seed)
    ranked = score_subgroups(meta, D2, p, attrs, **kw)
    top = ranked.head(top_n)["subgroup"].tolist()
    return {"effect": effect, "recovered": target_desc in top,
            "rank": ranked.index[ranked["subgroup"] == target_desc].min()}
