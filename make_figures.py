"""Step 4: reproduce the paper's analysis figures (Figs. 3-5).

    python make_figures.py data/diabetic_data.csv   -> figures/*.pdf
Requires cache/{lr,gb}.npz (run_explanations.py) and results/*.json
(analyze.py, robustness.py).
"""
import json, pathlib, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from src import data, disagreement as dz, subgroups as sg

OUT = pathlib.Path("figures"); OUT.mkdir(exist_ok=True)
INK, MUTED, GRID = "#1b2230", "#5d6776", "#dde1e7"
REAL, NOISE, AGREE = "#57068C", "#9E9AA8", "#EEE8F5"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
S = json.load(open("results/summary.json")); R = json.load(open("results/robustness.json"))
NAMES = {"gb": "Gradient boosting", "lr": "Logistic regression"}

# ---------- Fig 3: noise decomposition ----------
fig = plt.figure(figsize=(7.0, 2.15))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.55], wspace=0.35)
for j, m in enumerate(["gb", "lr"]):
    ax = fig.add_subplot(gs[0, j])
    n_real = round(R[m]["share_real"] * 100); n_noise = round(R[m]["share_noise_only"] * 100)
    cols = [REAL] * n_real + [NOISE] * n_noise + [AGREE] * (100 - n_real - n_noise)
    for i, c in enumerate(cols):
        ax.add_patch(plt.Rectangle((i % 10, 9 - i // 10), 0.84, 0.84, color=c, lw=0))
    ax.set_xlim(-0.1, 10); ax.set_ylim(-0.1, 10); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"({'ab'[j]}) {NAMES[m]}\n{n_real} real · {n_noise} noise · {100-n_real-n_noise} agree",
                 fontsize=7.5, color=INK, loc="left")
ax = fig.add_subplot(gs[0, 2])
ks = ["2", "3", "4", "5"]; y = np.arange(len(ks))
for off, m in [(0.2, "gb"), (-0.2, "lr")]:
    fl = [R[m]["k"][k]["floor"] for k in ks]; ex = [max(R[m]["k"][k]["excess"], 0) for k in ks]
    ax.barh(y + off, fl, 0.36, color=NOISE, edgecolor="white", lw=0.8)
    ax.barh(y + off, ex, 0.36, left=fl, color=REAL, edgecolor="white", lw=0.8)
    for yy, f, e, k in zip(y + off, fl, ex, ks):
        tot = R[m]["k"][k]["between"]
        ax.text(max(f + e, tot) + 0.002, yy, f"{'GB' if m=='gb' else 'LR'} {tot:.3f}", va="center", fontsize=6.3, color=INK)
ax.set_yticks(y, [f"top-{k}" for k in ks]); ax.invert_yaxis()
ax.set_xlabel("mean between-method disagreement"); ax.set_xlim(0, 0.13)
ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_title("(c) Noise floor vs. excess, by k", fontsize=7.5, color=INK, loc="left")
ax.legend(handles=[Patch(color=NOISE, label="noise floor"), Patch(color=REAL, label="excess (real)")],
          frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
fig.savefig(OUT / "fig_noise.pdf", bbox_inches="tight"); plt.close(fig)

# ---------- Fig 4: disagreement vs predicted risk ----------
fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.75), sharey=True)
for ax, m in zip(axs, ["gb", "lr"]):
    d = R[m]["deciles"]; p = np.array(d["p"]) * 100
    f = np.array(d["f"]); b = np.array(d["b"])
    ax.fill_between(p, 0, f, color=NOISE, alpha=0.55, lw=0)
    ax.fill_between(p, f, np.maximum(b, f), color=REAL, alpha=0.8, lw=0)
    ax.plot(p, b, color=INK, lw=1.0, marker="o", ms=2.2)
    ax.set_xscale("log"); ax.set_xticks([5, 10, 20], ["5%", "10%", "20%"]); ax.minorticks_off()
    ax.set_title(NAMES[m], fontsize=7.5, color=INK, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
axs[0].set_ylabel("disagreement"); fig.supxlabel("predicted 30-day readmission risk (decile mean, log scale)", fontsize=7.5, color=INK, y=-0.06)
axs[0].text(0.05, 0.93, "excess", transform=axs[0].transAxes, color=REAL, fontsize=6.5, va="top")
axs[0].text(5.2, 0.012, "noise floor", color="#4c4a55", fontsize=6.5)
fig.savefig(OUT / "fig_risk.pdf", bbox_inches="tight"); plt.close(fig)

# ---------- Fig 5: subgroup validation + synthetic planting ----------
fig = plt.figure(figsize=(7.0, 2.3))
gs = fig.add_gridspec(1, 2, width_ratios=[1.75, 1], wspace=0.45)
ax = fig.add_subplot(gs[0, 0])
t = pd.DataFrame(S["gb"]["top10_validated"])
lab = t.subgroup.str.replace(r"\w+=", "", regex=True).str.replace(" & ", " · ")
yy = np.arange(len(t))[::-1]
ax.axvline(0, color=MUTED, lw=0.7, ls=(0, (2, 2)))
ax.hlines(yy, t.ci_lo, t.ci_hi, color=NOISE, lw=1.6)
ax.plot(t.score_val, yy, "o", color=NOISE, ms=4.2, label="re-check on held-out half (95% CI)")
ax.plot(t.score_sel, yy, "o", mfc="white", mec=INK, ms=4.2, mew=0.9, label="selection half (where found)")
ax.set_yticks(yy, [f"{l} ({a}/{b})" for l, a, b in zip(lab, t.n_sel, t.n_val)], fontsize=6.5)
ax.set_xlabel("risk-adjusted excess disagreement"); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2)
ax.set_title("(a) Top-10 groups, gradient boosting: 0 of 10 replicate", fontsize=7.5, color=INK, loc="left")
ax = fig.add_subplot(gs[0, 1])
eff = [0.25, 0.5, 1.0]
for m, mk, c in [("gb", "o", INK), ("lr", "s", "#2f7d6d")]:
    rec = [S[m]["planting_recall_at10"][str(e)] * 100 for e in eff]
    ax.plot(eff, rec, marker=mk, color=c, lw=1.2, ms=3.5)
    ax.text(1.02, rec[-1] - (5 if m == "lr" else -3), "GB" if m == "gb" else "LR", color=c, fontsize=6.5, va="center")
ax.set_xticks(eff, ["0.25", "0.5", "1.0"]); ax.set_ylim(0, 108); ax.set_xlim(0.18, 1.12)
ax.set_xlabel("planted effect (SD of excess)"); ax.set_ylabel("recovered in top 10 (%)")
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_title("(b) Synthetic planting (20 trials each)", fontsize=7.5, color=INK, loc="left")
ax.text(0.27, 18, "null runs (no planted effect):\n0.3 (GB) / 0.6 (LR) false\nreplications per run", fontsize=6.3, color=MUTED)
fig.savefig(OUT / "fig_subgroups.pdf", bbox_inches="tight"); plt.close(fig)
print("wrote", sorted(p.name for p in OUT.iterdir()))
