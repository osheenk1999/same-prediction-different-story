"""Step 3: robustness checks and extra numbers reported in the paper.

    python robustness.py data/diabetic_data.csv     -> results/robustness.json
"""
import json, sys, pathlib
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from src import data, disagreement as dz, subgroups as sg

df = data.clean(data.load_raw(sys.argv[1]))
ATTRS = data.AUDIT_ATTRS
out = {}

def rank_disagreement(exact, kernel, lime):
    """1 - mean Spearman correlation of |attribution| ranks, between methods
    (seed pairs averaged) and within methods (noise floor)."""
    def rc(A, B):
        return np.array([spearmanr(np.abs(a), np.abs(b)).statistic for a, b in zip(A, B)])
    runs = {"exact": [exact], "kernel": list(kernel), "lime": list(lime)}
    from itertools import combinations, product
    betw = np.mean([np.mean([rc(x, y) for x, y in product(runs[a], runs[b])], axis=0)
                    for a, b in combinations(runs, 2)], axis=0)
    flo = np.mean([np.mean([rc(x, y) for x, y in combinations(runs[m], 2)], axis=0)
                   for m in ("kernel", "lime")], axis=0)
    return 1 - betw, 1 - flo

for name in ["lr", "gb"]:
    c = np.load(f"cache/{name}.npz")
    te, s = c["test_idx"], c["sample"]
    y_test = df["y"].to_numpy()[te]; p_all = c["p_test"]
    rows = te[s]; meta = df.iloc[rows][ATTRS].reset_index(drop=True)
    ids = df.iloc[rows][data.ID_COL].to_numpy(); p = p_all[s]
    sel = data.half_split_by_patient(ids)
    r = {"auroc": roc_auc_score(y_test, p_all), "auprc": average_precision_score(y_test, p_all),
         "brier": brier_score_loss(y_test, p_all), "base_rate": float(y_test.mean())}
    # top-k sensitivity
    r["k"] = {}
    for k in [2, 3, 4, 5]:
        d = dz.compute(c["exact"], c["kernel"], c["lime"], k=k)
        resid = sg.risk_residual(d["excess"], p)
        ranked = sg.rank(meta[sel], resid[sel], ATTRS, min_size=30)
        val = sg.validate(ranked, meta[~sel].reset_index(drop=True), resid[~sel], n_top=10)
        r["k"][k] = {"between": float(d["between"].mean()), "floor": float(d["floor"].mean()),
                     "excess": float(d["excess"].mean()),
                     "floor_share": float(d["floor"].mean() / d["between"].mean()),
                     "n_replicated": int(val.replicates.sum()),
                     "top_group": ranked.subgroup.iloc[0]}
    # rank-correlation metric
    rb, rf = rank_disagreement(c["exact"], c["kernel"], c["lime"])
    r["rank_metric"] = {"between": float(np.nanmean(rb)), "floor": float(np.nanmean(rf)),
                        "excess": float(np.nanmean(rb - rf))}
    # per-patient categories (k=3)
    d = dz.compute(c["exact"], c["kernel"], c["lime"], k=3)
    r["share_agree"] = float((d["between"] == 0).mean())
    r["share_noise_only"] = float(((d["between"] > 0) & (d["excess"] <= 0)).mean())
    r["share_real"] = float((d["excess"] > 0).mean())
    # top-1 agreement exact vs others (seed-averaged attributions)
    top1 = lambda A, B: float((np.argmax(np.abs(A), 1) == np.argmax(np.abs(B), 1)).mean())
    r["top1_exact_lime"] = top1(c["exact"], c["lime"].mean(0))
    r["top1_exact_kernel"] = top1(c["exact"], c["kernel"].mean(0))
    # attribution magnitude gaps
    srt = np.sort(np.abs(c["exact"]), 1)[:, ::-1]
    r["median_abs_attr_rank1to4_pp"] = (np.median(srt[:, :4], 0) * 100).round(2).tolist()
    # per-decile profile
    dec = pd.qcut(p, 10, labels=False)
    prof = pd.DataFrame({"p": p, "b": d["between"], "f": d["floor"], "e": d["excess"]}).groupby(dec).mean()
    r["deciles"] = prof.round(4).to_dict("list")
    # single-attribute audit on validation half
    resid = sg.risk_residual(d["excess"], p)
    ranked = sg.rank(meta[sel], resid[sel], ATTRS, min_size=30, max_order=1)
    v1 = sg.validate(ranked, meta[~sel].reset_index(drop=True), resid[~sel], n_top=len(ranked))
    r["single_attr_n"] = int(len(v1)); r["single_attr_replicated"] = v1.loc[v1.replicates, "subgroup"].tolist()
    # selection half / validation half sizes
    r["n_sel"] = int(sel.sum()); r["n_val"] = int((~sel).sum())
    out[name] = r
    print(name, json.dumps({k: v for k, v in r.items() if k != "deciles"}, indent=1, default=float))

# dataset facts
raw = data.load_raw(sys.argv[1])
out["data"] = {"raw_rows": int(len(raw)), "clean_rows": int(len(df)), "patients": int(df[data.ID_COL].nunique()),
               "readmit_rate": float(df.y.mean()), "n_test": int(len(np.load('cache/gb.npz')['test_idx']))}
print(out["data"])
pathlib.Path("results").mkdir(exist_ok=True)
json.dump(out, open("results/robustness.json", "w"), indent=1, default=float)
