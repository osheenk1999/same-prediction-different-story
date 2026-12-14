"""Intersectional subgroup search on (excess) explanation disagreement.

* Confound control: each patient's score is residualized against the mean of
  its predicted-risk decile, so a group is not flagged just because its
  patients sit in a high-disagreement risk range.
* The ranking is EXPLORATORY and computed on the selection half only. The
  top-N subgroups are re-estimated on the held-out validation half (disjoint
  patients) with bootstrap 95% CIs. No FDR claim is made over the search.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


def risk_residual(score: np.ndarray, p: np.ndarray, n_bins: int = 10) -> np.ndarray:
    dec = pd.qcut(p, n_bins, labels=False, duplicates="drop")
    return score - pd.Series(score).groupby(dec).transform("mean").to_numpy()


def enumerate_masks(meta: pd.DataFrame, attrs, max_order=3, min_size=30):
    meta = meta.reset_index(drop=True)
    for r in range(1, max_order + 1):
        for cols in combinations(attrs, r):
            for vals, idx in meta.groupby(list(cols)).indices.items():
                if len(idx) < min_size:
                    continue
                vals = vals if isinstance(vals, tuple) else (vals,)
                yield " & ".join(f"{c}={v}" for c, v in zip(cols, vals)), r, idx


def mask_for(meta: pd.DataFrame, desc: str) -> np.ndarray:
    m = np.ones(len(meta), bool)
    for term in desc.split(" & "):
        c, v = term.split("=", 1)
        m &= meta[c].astype(str).to_numpy() == v
    return m


def rank(meta, resid, attrs, **kw) -> pd.DataFrame:
    rows = [{"subgroup": d, "order": r, "n_sel": len(i), "score_sel": resid[i].mean()}
            for d, r, i in enumerate_masks(meta, attrs, **kw)]
    return pd.DataFrame(rows).sort_values("score_sel", ascending=False,
                                          ignore_index=True)


def bootstrap_ci(x, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def validate(ranked, meta_val, resid_val, n_top=10, min_val=15):
    out = []
    for _, r in ranked.head(n_top).iterrows():
        m = mask_for(meta_val, r["subgroup"])
        if m.sum() < min_val:
            out.append({**r, "n_val": int(m.sum()), "score_val": np.nan,
                        "ci_lo": np.nan, "ci_hi": np.nan, "replicates": False})
            continue
        lo, hi = bootstrap_ci(resid_val[m])
        out.append({**r, "n_val": int(m.sum()), "score_val": resid_val[m].mean(),
                    "ci_lo": lo, "ci_hi": hi, "replicates": bool(lo > 0)})
    return pd.DataFrame(out)
