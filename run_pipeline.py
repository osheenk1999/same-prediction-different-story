"""Run the core pipeline on the real data:  python run_pipeline.py data/diabetic_data.csv"""
import sys, pickle, pathlib
import numpy as np
from src import data, models, explain, disagreement as dis, subgroups as sg

df = data.clean(data.load_raw(sys.argv[1]))
tr, te = data.patient_split(df)
X, names = data.feature_matrix(df)
y = df["y"]
out = pathlib.Path("cache"); out.mkdir(exist_ok=True)

# stratified explanation sample from the test set (oversample small race groups)
rng = np.random.default_rng(0)
te_df = df.iloc[te]
sample = np.concatenate([
    rng.choice(idx, min(len(idx), 1500), replace=False)
    for _, idx in te_df.groupby("race").groups.items()
])
Xtr, Xs = X.iloc[tr].to_numpy(), X.loc[sample].to_numpy()

for name, train, kind in [("logreg", models.train_logreg, "linear"),
                          ("xgb", models.train_xgb, "tree")]:
    m = train(X.iloc[tr], y.iloc[tr])
    print(name, models.evaluate(m, X.iloc[te], y.iloc[te]))
    expl = explain.run_all(m, kind, Xtr, Xs, names)
    res = dis.excess_disagreement(expl, k=5)
    print(name, "mean between", res["between"].mean().round(3),
          "mean floor", res["floor"].mean().round(3))
    pickle.dump({"sample": sample, "expl": expl, "dis": res,
                 "p": m.predict_proba(Xs)[:, 1]}, open(out / f"{name}.pkl", "wb"))
