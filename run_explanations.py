"""Step 1: train both models and compute explanations for a stratified test sample.

    python run_explanations.py data/diabetic_data.csv lr|gb

Writes cache/<model>.npz. Run once per model (they can run in parallel).
"""
import pathlib
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from src import data, explain

path, which = sys.argv[1], sys.argv[2]
df = data.clean(data.load_raw(path))
tr, te = data.patient_split(df)
enc = data.Encoder().fit(df.iloc[tr])
Xtr, Xte = enc.transform(df.iloc[tr]), enc.transform(df.iloc[te])
y = df["y"].to_numpy()

if which == "lr":
    model = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, y[tr])
else:
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=100, random_state=0).fit(Xtr, y[tr])
p_test = model.predict_proba(Xte)[:, 1]

# stratified explanation sample: oversample small race groups
rng = np.random.default_rng(0)
race = df["race"].to_numpy()[te]
cap = {"White": 1000, "Black": 800}
sample = np.concatenate([
    rng.choice(np.where(race == r)[0], min(cap.get(r, 10**6), (race == r).sum()),
               replace=False)
    for r in np.unique(race)])
sample.sort()

bg = Xtr[rng.choice(len(Xtr), 30, replace=False)]
vf = explain.ValueFn(lambda Z: model.predict_proba(Z)[:, 1], bg, enc.groups)
t = time.time()
ex = explain.explain_all(vf, Xte[sample])
print(which, "explained", len(sample), "patients in", round(time.time() - t), "s")

pathlib.Path("cache").mkdir(exist_ok=True)
np.savez_compressed(
    f"cache/{which}.npz", test_idx=te, sample=sample, p_test=p_test,
    exact=ex["exact"], kernel=np.stack(ex["kernel"]), lime=np.stack(ex["lime"]),
    X_sample=Xte[sample])
