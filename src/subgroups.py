"""Intersectional subgroup search on explanation disagreement.

Design (response to feedback point 4):
  * The ranking is EXPLORATORY. Subgroups overlap and are chosen adaptively, so
    we do not claim FDR control over the search.
  * Selection and confirmation use different patients: subgroups are ranked on
    the selection half of the test set, and the top-N are re-estimated, with
    bootstrap CIs, on the held-out validation half.
  * Confound control: a subgroup's expected disagreement is computed from its
    own mix of predicted-risk deciles, so a group is not flagged just because
    its patients sit in a high-disagreement risk range.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


def risk_deciles(p: np.ndarray) -> np.ndarray:
    return pd.qcut(p, 10, labels=False, duplicates="drop")


def expected_by_risk(D: np.ndarray, decile: np.ndarray) -> np.ndarray:
    """Per-patient expected disagreement = mean D in that patient's risk decile."""
    s = pd.Series(D).groupby(decile).transform("mean")
    return s.to_numpy()


def enumerate_subgroups(meta: pd.DataFrame, attrs, max_order: int = 3,
                        min_size: int = 50):
    """Yield (description, boolean mask) for all conjunctions up to max_order."""
    for r in range(1, max_order + 1):
        for cols in combinations(attrs, r):
            for vals, idx in meta.groupby(list(cols)).groups.items():
                if len(idx) < min_size:
                    continue
                vals = vals if isinstance(vals, tuple) else (vals,)
                desc = " & ".join(f"{c}={v}" for c, v in zip(cols, vals))
                mask = np.zeros(len(meta), dtype=bool)
                mask[meta.index.get_indexer(idx)] = True
                yield desc, mask


def score_subgroups(meta, D, p, attrs, **kw) -> pd.DataFrame:
    """Excess disagreement per subgroup = mean(D - E[D | risk decile])."""
    resid = D - expected_by_risk(D, risk_deciles(p))
    rows = []
    for desc, m in enumerate_subgroups(meta.reset_index(drop=True), attrs, **kw):
        rows.append({"subgroup": desc, "n": int(m.sum()),
                     "excess": resid[m].mean(), "order": desc.count("&") + 1})
    return pd.DataFrame(rows).sort_values("excess", ascending=False,
                                          ignore_index=True)


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def validate(top: pd.DataFrame, meta_val, D_val, p_val, n_top: int = 10):
    """Re-estimate the top-N selected subgroups on held-out patients."""
    meta_val = meta_val.reset_index(drop=True)
    resid = D_val - expected_by_risk(D_val, risk_deciles(p_val))
    out = []
    for _, row in top.head(n_top).iterrows():
        m = np.ones(len(meta_val), dtype=bool)
        for term in row["subgroup"].split(" & "):
            c, v = term.split("=", 1)
            m &= meta_val[c].astype(str).to_numpy() == v
        if m.sum() < 10:
            out.append({**row, "n_val": int(m.sum()), "excess_val": np.nan,
                        "ci_lo": np.nan, "ci_hi": np.nan})
            continue
        lo, hi = bootstrap_ci(resid[m])
        out.append({**row, "n_val": int(m.sum()), "excess_val": resid[m].mean(),
                    "ci_lo": lo, "ci_hi": hi, "replicates": lo > 0})
    return pd.DataFrame(out)
