"""Paper Table 4 (disagreement by recorded race) and explainer-fidelity numbers (Sec. 4.2).

    python table_race_and_fidelity.py data/diabetic_data.csv

Reads cache/{lr,gb}.npz, writes results/table_race_and_fidelity.json.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src import data, disagreement

df = data.clean(data.load_raw(sys.argv[1]))
out = {}
for name in ["lr", "gb"]:
    c = np.load(f"cache/{name}.npz")
    rows = c["test_idx"][c["sample"]]
    ex, ks, li = c["exact"], c["kernel"], c["lime"]

    def fidelity(A):
        rel = np.mean([np.abs(A[s] - ex).sum(1) / np.abs(ex).sum(1) for s in range(len(A))], 0)
        rho = np.mean([[spearmanr(A[s][i], ex[i])[0] for i in range(len(ex))]
                       for s in range(len(A))], 0)
        return {"median_rel_l1_error": float(np.median(rel)), "mean_spearman": float(np.nanmean(rho))}

    dis = disagreement.compute(ex, ks, li, k=3)
    t = pd.DataFrame({"race": df.iloc[rows]["race"].to_numpy(), "y": df["y"].to_numpy()[rows],
                      "p": c["p_test"][c["sample"]], "between": dis["between"],
                      "floor": dis["floor"], "excess": dis["excess"]})
    by = t.groupby("race").agg(n=("y", "size"), readmit=("y", "mean"), mean_risk=("p", "mean"),
                               between=("between", "mean"), floor=("floor", "mean"),
                               excess=("excess", "mean"))
    out[name] = {"kernelshap_vs_exact": fidelity(ks), "lime_vs_exact": fidelity(li),
                 "by_race": by.round(4).reset_index().to_dict("records")}
json.dump(out, open("results/table_race_and_fidelity.json", "w"), indent=1)
print(json.dumps(out, indent=1))
