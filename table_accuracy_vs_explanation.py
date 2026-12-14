"""Paper Table 5: subgroups where GB is least accurate vs. their explanation disagreement.

    python table_accuracy_vs_explanation.py data/diabetic_data.csv

Reads cache/gb.npz and results/summary.json, writes results/table_accuracy_vs_explanation.json.
For each of the five subgroups with the largest AUROC gap (full test set), reports the
mean risk-adjusted excess disagreement over all explained patients in the group with a
2,000-sample bootstrap 95% interval.
"""
import json
import sys

import numpy as np

from src import data, disagreement, subgroups as sg

df = data.clean(data.load_raw(sys.argv[1]))
c = np.load("cache/gb.npz")
rows = c["test_idx"][c["sample"]]
meta = df.iloc[rows][data.AUDIT_ATTRS].reset_index(drop=True)
p = c["p_test"][c["sample"]]
dis = disagreement.compute(c["exact"], c["kernel"], c["lime"], k=3)
resid = sg.risk_residual(dis["excess"], p)
perf = json.load(open("results/summary.json"))["gb"]["perf_top10"][:5]
te_meta = df.iloc[c["test_idx"]][data.AUDIT_ATTRS].reset_index(drop=True)
out = []
for r in perf:
    m = sg.mask_for(meta, r["subgroup"])
    lo, hi = sg.bootstrap_ci(resid[m])
    out.append({"subgroup": r["subgroup"], "n_test": int(sg.mask_for(te_meta, r["subgroup"]).sum()),
                "auroc": r["auroc"], "n_explained": int(m.sum()),
                "excess_resid": float(resid[m].mean()), "ci_lo": float(lo), "ci_hi": float(hi)})
json.dump(out, open("results/table_accuracy_vs_explanation.json", "w"), indent=1)
for o in out:
    print(o)
