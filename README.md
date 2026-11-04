# Same Prediction, Different Story

**Visualizing explanation reliability across patient subgroups**
DS-GA 3001 (Visualization for Machine Learning), Fall 2026, NYU CDS. Team 20: Osheen Kaul.

## Question
Which patient subgroups receive systematically less reliable explanations from a
30-day readmission model, and can linked D3 views help an analyst find and diagnose them?

## Pipeline
1. `src/data.py` loads and cleans Diabetes 130-US Hospitals, then makes a **patient-level** split (no patient in both splits).
2. `src/models.py` trains L2 logistic regression and XGBoost.
3. `src/explain.py` computes exact SHAP (Linear/Tree), KernelSHAP, and LIME. KernelSHAP and LIME are run with several seeds.
4. `src/disagreement.py` computes top-k agreement and rank correlation, plus the **within-method noise floor** (run-to-run variability of the stochastic explainers). It reports *excess* disagreement above that floor.
5. `src/subgroups.py` enumerates intersectional subgroups (up to 3 attributes, n ≥ 50) and computes risk-stratified excess disagreement. Selection uses one half of the test patients; flagged subgroups are **re-estimated on the held-out half**. The ranking is treated as exploratory.
6. `src/synthetic.py` plants a known subgroup effect and measures recovery (recall@N) and false flags.
7. `viz/` contains the anywidget + D3 interface: (A) subgroup ranking, (B) disagreement vs. predicted risk, (D) patient drill-down. View (C), the GALE topology view, is optional.

## Data
Download `diabetic_data.csv` from the UCI ML Repository
(https://archive.ics.uci.edu/dataset/296) and place it in `data/`. The data is not committed.

## Setup
```
pip install -r requirements.txt
python -m pytest tests/
```
