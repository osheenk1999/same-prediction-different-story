# Same Prediction, Different Story

**Visualizing explanation reliability across patient subgroups**
DS-GA 3001 (Visualization for Machine Learning), Fall 2026, NYU Center for Data Science.
Team 20: Osheen Kaul (ok684).

When different explanation methods (exact Shapley values, KernelSHAP, LIME) disagree about
*why* a 30-day readmission model flagged a patient, is that disagreement real or just
explainer noise? Does it concentrate in particular patient subgroups? This repository
contains the full analysis, the D3 interface, and the source of the final paper.

## Try the interface

**Live demo:** https://osheenk1999.github.io/same-prediction-different-story/viz/
(or open `viz/index.html` from a local copy; it works offline). Select a subgroup in view A,
brush a risk range in view B, and click a patient to compare the three explanation methods in view D.
Use the toggle at the top right to switch between gradient boosting and logistic regression.

## Quick start: reproduce everything

```bash
pip install -r requirements.txt
./reproduce.sh            # ~35 min on 2 CPU cores; downloads the data if missing
open viz/index.html       # the interactive D3 interface
```

`reproduce.sh` runs the steps below in order. All random seeds are fixed, so the numbers
match the paper exactly.

| Step | Command | Output | Used in paper |
|---|---|---|---|
| 0. Get data | `python scripts/download_data.py` | `data/diabetic_data.csv` | Sec. 4.1 |
| 1. Train + explain | `python run_explanations.py data/diabetic_data.csv lr` and `... gb` | `cache/lr.npz`, `cache/gb.npz` | all results |
| 2. Main analysis | `python analyze.py data/diabetic_data.csv` | `results/summary.json`, `viz/data.js` | Tables 1 and 3, Sec. 6.2–6.3, Fig. 4 data |
| 3. Robustness | `python robustness.py data/diabetic_data.csv` | `results/robustness.json` | AUPRC, per-patient shares, Table 2 (top-k and rank metric), risk deciles |
| 4. Table 5 | `python table_accuracy_vs_explanation.py data/diabetic_data.csv` | `results/table_accuracy_vs_explanation.json` | Table 5 |
| 4b. Table 4 + fidelity | `python table_race_and_fidelity.py data/diabetic_data.csv` | `results/table_race_and_fidelity.json` | Sec. 4.2 explainer check, Table 4 (by race) |
| 5. Figures | `python make_figures.py data/diabetic_data.csv` | `figures/fig_noise.pdf`, `fig_risk.pdf`, `fig_subgroups.pdf` | Figs. 3, 4, 6 |
| 6. Interface | `python build_demo.py` | `viz/index.html`, `viz/d3.v7.min.js`, `viz/data_lr.js`, `viz/data_gb.js` | Figs. 1, 5 |
| 7. Screenshots | `node paper/screenshots.js` (needs `npm i playwright`) | `paper/figs/teaser.png`, `paper/figs/viewD_636.png` | Figs. 1, 5 |

**Data.** Diabetes 130-US Hospitals for Years 1999–2008, UCI Machine Learning Repository
dataset #296 (Strack et al., 2014), CC BY 4.0. If the automatic download fails, download the
zip from https://archive.ics.uci.edu/dataset/296 and run
`python scripts/download_data.py --zip <file>.zip`. The CSV is not committed.

**Runtime.** Step 1 dominates: about 7 min for logistic regression and 29 min for gradient
boosting (exact Shapley values need 4,096 coalitions per patient). Steps 2–5 take under a
minute each. Precomputed outputs in `results/` let you check numbers without rerunning step 1.

## Repository layout

| Path | What it is |
|---|---|
| `src/data.py` | Cleaning (removes expired/hospice discharges and invalid sex), 12 clinical model features, patient-level splits. Race, sex, age band and payer are audit attributes only, never model inputs. |
| `src/explain.py` | Exact Shapley (all 2^12 coalitions), KernelSHAP (256 coalitions) and LIME (512 samples), all in NumPy, sharing one interventional value function with 30 background patients. |
| `src/disagreement.py` | Top-k agreement (Krishna et al. 2024), the within-method **noise floor** across seeds, and **excess** disagreement above it. |
| `src/subgroups.py` | Intersectional subgroup search (up to 3 attributes), risk-decile adjustment, ranking on a selection half, re-estimation on held-out patients with bootstrap CIs. |
| `tests/` | Sanity checks: exact Shapley efficiency, KernelSHAP close to exact, zero noise floor for identical runs. |
| `viz/template.html` | Source of the D3 v7 interface (`build_demo.py` turns it into `viz/index.html`): (A) subgroup ranking with held-out CIs, (B) disagreement vs. predicted risk with the noise floor, (D) patient drill-down comparing all three methods and every run. |
| `paper/` | LaTeX source of the paper (`template.tex`, `references.bib`, `figs/`) for the IEEE VIS (VGTC/TVCG) template. |
| `results/` | JSON outputs behind every number in the paper. |

## Main results

- Gradient boosting (test AUROC 0.651): between-method top-3 disagreement 0.080, of which
  0.054 (67%) is the explainers' own run-to-run noise; excess 0.026.
- Logistic regression (AUROC 0.645): disagreement 0.016 is entirely noise (floor 0.018).
- 0 of the top 10 subgroups (191 searched) replicate on held-out patients, for either model,
  although planted effects of 0.5 SD are recovered in 100% of trials.
- Excess disagreement rises 2–3x with predicted risk. Subgroups where the model is least
  accurate are not the ones where explanations disagree.

## Notes

- The interface is built only with D3 (no Plotly, Streamlit or Dash).
- No user study with participants was run; the paper uses author-run usage scenarios.
