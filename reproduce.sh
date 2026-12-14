#!/usr/bin/env bash
# Reproduces every number, table and figure in the paper. ~35 min on 2 CPU cores
# (the gradient-boosting explanations take ~29 min; LR ~7 min; they run in parallel).
set -euo pipefail
cd "$(dirname "$0")"
D=data/diabetic_data.csv
[ -f "$D" ] || python scripts/download_data.py
python -m pytest -q tests                      # explainer sanity checks
python run_explanations.py $D lr &             # -> cache/lr.npz
python run_explanations.py $D gb &             # -> cache/gb.npz
wait
python analyze.py $D                           # -> results/summary.json, viz/data.js
python robustness.py $D                        # -> results/robustness.json
python table_accuracy_vs_explanation.py $D     # -> results/table_accuracy_vs_explanation.json (Table 2)
python table_race_and_fidelity.py $D            # -> results/table_race_and_fidelity.json
python make_figures.py $D                      # -> figures/fig_noise.pdf, fig_risk.pdf, fig_subgroups.pdf
python build_demo.py                           # -> viz/index.html (+ d3.v7.min.js, data_lr.js, data_gb.js)
echo "Done. Open viz/index.html in a browser."
