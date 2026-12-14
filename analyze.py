"""Step 2: disagreement analysis, subgroup search, validation, and demo export.

    python analyze.py data/diabetic_data.csv

Reads cache/{lr,gb}.npz, writes results/summary.json and viz/data.js.
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import data, disagreement, subgroups as sg

K = 3
ATTRS = data.AUDIT_ATTRS
df = data.clean(data.load_raw(sys.argv[1]))
out = pathlib.Path("results"); out.mkdir(exist_ok=True)
summary, export = {}, {"features": [data.LABELS[f] for f in data.FEATURES],
                       "models": {}}


def perf_gaps(meta_test, y, p, min_n=300):
    """AUROC deficit per subgroup on the full test set (RQ2 comparison)."""
    base = roc_auc_score(y, p)
    rows = []
    for d, r, idx in sg.enumerate_masks(meta_test, ATTRS, min_size=min_n):
        if y[idx].min() == y[idx].max():
            continue
        rows.append({"subgroup": d, "auroc": roc_auc_score(y[idx], p[idx]),
                     "gap": base - roc_auc_score(y[idx], p[idx])})
    return pd.DataFrame(rows).sort_values("gap", ascending=False, ignore_index=True)


for name in [m for m in ["lr", "gb"] if pathlib.Path(f"cache/{m}.npz").exists()]:
    c = np.load(f"cache/{name}.npz")
    te, s = c["test_idx"], c["sample"]
    rows = te[s]
    meta = df.iloc[rows][ATTRS].reset_index(drop=True)
    ids = df.iloc[rows][data.ID_COL].to_numpy()
    y_s = df["y"].to_numpy()[rows]
    p_all, p = c["p_test"], c["p_test"][s]
    y_test = df["y"].to_numpy()[te]

    dis = disagreement.compute(c["exact"], c["kernel"], c["lime"], k=K)
    resid = sg.risk_residual(dis["excess"], p)
    sel = data.half_split_by_patient(ids)

    ranked = sg.rank(meta[sel], resid[sel], ATTRS, min_size=30)
    val = sg.validate(ranked, meta[~sel].reset_index(drop=True), resid[~sel], n_top=10)

    # single-attribute audit view: which single groups replicate on validation?
    singles = ranked[ranked.order == 1]
    single_val = sg.validate(singles, meta[~sel].reset_index(drop=True),
                             resid[~sel], n_top=len(singles))
    flagged_singles = set(single_val.loc[single_val.replicates, "subgroup"])
    hidden = [r for r in val.loc[val.replicates & (val.order > 1), "subgroup"]
              if not any(t in flagged_singles for t in r.split(" & "))]

    # RQ2: compare with performance-based audit
    pg = perf_gaps(df.iloc[te][ATTRS].reset_index(drop=True), y_test, p_all)
    top_perf = set(pg.head(10).subgroup)
    top_dis = set(ranked.head(10).subgroup)
    # correlation across subgroups present in both
    full_scores = sg.rank(meta, resid, ATTRS, min_size=60).set_index("subgroup")
    both = pg.set_index("subgroup").join(full_scores, how="inner")
    rho = both["gap"].corr(both["score_sel"], method="spearman")

    # risk-decile profile (for view B)
    dec = pd.qcut(p, 10, labels=False, duplicates="drop")
    prof = pd.DataFrame({"dec": dec, "p": p, "b": dis["between"], "f": dis["floor"],
                         "e": dis["excess"]}).groupby("dec").mean()

    # E2: synthetic planting (recall@10) and null runs (false flags)
    rng = np.random.default_rng(7)
    cands = ranked[(ranked.order >= 2) & (ranked.n_sel >= 40)].subgroup.tolist()
    sd = resid.std()
    recall = {}
    for eff in [0.25, 0.5, 1.0]:
        hits = []
        for tgt in rng.choice(cands, 20, replace=False):
            r2 = resid.copy()
            m = sg.mask_for(meta, tgt)
            r2[m] += eff * sd
            rk = sg.rank(meta[sel], r2[sel], ATTRS, min_size=30)
            hits.append(tgt in set(rk.head(10).subgroup))
        recall[str(eff)] = float(np.mean(hits))
    false_flags = []
    for b in range(20):
        perm = meta.sample(frac=1, random_state=100 + b).reset_index(drop=True)
        rk = sg.rank(perm[sel], resid[sel], ATTRS, min_size=30)
        v = sg.validate(rk, perm[~sel].reset_index(drop=True), resid[~sel], n_top=10)
        false_flags.append(int(v.replicates.sum()))

    auroc = roc_auc_score(y_test, p_all)
    summary[name] = {
        "auroc": auroc, "n_test": int(len(te)), "n_explained": int(len(s)),
        "mean_between": float(dis["between"].mean()),
        "mean_floor": float(dis["floor"].mean()),
        "mean_excess": float(dis["excess"].mean()),
        "pair_agreement": {k: float(v.mean()) for k, v in dis["pair_agreement"].items()},
        "within_agreement": {k: float(v.mean()) for k, v in dis["within_agreement"].items()},
        "n_ranked": int(len(ranked)),
        "top10_validated": val.to_dict("records"),
        "n_replicated": int(val.replicates.sum()),
        "hidden_from_single_attr": hidden,
        "perf_top10": pg.head(10).to_dict("records"),
        "overlap_top10_dis_vs_perf": len(top_perf & top_dis),
        "spearman_perfgap_vs_disagreement": float(rho), "n_subgroups_compared": int(len(both)),
        "planting_recall_at10": recall,
        "null_false_flags_mean": float(np.mean(false_flags)),
        "null_false_flags_max": int(np.max(false_flags)),
    }

    # ---------- export for the D3 demo ----------
    order = np.argsort(-dis["excess"])
    export["models"][name] = {
        "auroc": round(auroc, 3),
        "summary": {k: round(summary[name][k], 3) for k in
                    ["mean_between", "mean_floor", "mean_excess"]},
        "ranking": [{"subgroup": r["subgroup"], "order": int(r["order"]),
                     "n_sel": int(r["n_sel"]), "n_val": int(r["n_val"]),
                     "sel": round(float(r["score_sel"]), 4),
                     "val": None if pd.isna(r["score_val"]) else round(float(r["score_val"]), 4),
                     "lo": None if pd.isna(r["ci_lo"]) else round(float(r["ci_lo"]), 4),
                     "hi": None if pd.isna(r["ci_hi"]) else round(float(r["ci_hi"]), 4),
                     "rep": bool(r["replicates"])}
                    for _, r in val.iterrows()],
        "deciles": [{"p": round(float(r.p), 4), "b": round(float(r.b), 4),
                     "f": round(float(r.f), 4), "e": round(float(r.e), 4)}
                    for _, r in prof.iterrows()],
        "patients": [{
            "i": int(i), "race": meta.race[i], "sex": meta.sex[i],
            "age": meta.age_band[i], "payer": meta.payer[i], "y": int(y_s[i]),
            "p": round(float(p[i]), 4), "b": round(float(dis["between"][i]), 3),
            "f": round(float(dis["floor"][i]), 3), "e": round(float(dis["excess"][i]), 3),
            "half": "sel" if sel[i] else "val",
            "ex": np.round(c["exact"][i], 4).tolist(),
            "ks": np.round(c["kernel"][:, i], 4).tolist(),
            "li": np.round(c["lime"][:, i], 4).tolist(),
        } for i in range(len(s))],
    }
    print(name, json.dumps({k: v for k, v in summary[name].items()
                            if k not in ("top10_validated", "perf_top10")},
                           indent=1, default=float))
    print(val[["subgroup", "n_sel", "score_sel", "n_val", "score_val",
               "ci_lo", "ci_hi", "replicates"]].round(4).to_string())
    print(pg.head(10).round(3).to_string())

json.dump(summary, open(out / "summary.json", "w"), indent=1, default=float)
pathlib.Path("viz").mkdir(exist_ok=True)
with open("viz/data.js", "w") as f:
    f.write("window.DATA = " + json.dumps(export, separators=(",", ":")) + ";\n")
print("wrote viz/data.js", round(pathlib.Path("viz/data.js").stat().st_size / 1e6, 2), "MB")
