"""End-to-end test on a synthetic table with the same schema as the UCI file.
Uses perturbation-free stand-in attributions so it runs without shap/lime."""
import numpy as np
import pandas as pd

from src import data, disagreement as dis, subgroups as sg, synthetic
from src.models import evaluate, train_logreg


def fake_raw(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "encounter_id": np.arange(n),
        "patient_nbr": rng.integers(0, n // 2, n),
        "race": rng.choice(["Caucasian", "AfricanAmerican", "Hispanic", "Asian", None], n,
                           p=[.72, .19, .03, .01, .05]),
        "gender": rng.choice(["Female", "Male"], n),
        "age": rng.choice([f"[{a}-{a+10})" for a in range(0, 100, 10)], n),
        "weight": None,
        "admission_type_id": rng.choice([1, 2, 3, 5], n),
        "discharge_disposition_id": rng.choice([1, 3, 6, 11], n, p=[.6, .2, .18, .02]),
        "payer_code": rng.choice(["MC", "MD", "SP", "BC", None], n),
        "medical_specialty": rng.choice(["InternalMedicine", "Cardiology", None], n),
        "time_in_hospital": rng.integers(1, 14, n),
        "num_lab_procedures": rng.integers(1, 100, n),
        "num_medications": rng.integers(1, 60, n),
        "number_inpatient": rng.poisson(0.6, n),
        "number_emergency": rng.poisson(0.2, n),
        "diag_1": rng.choice(["250.8", "428", "V57", None], n),
        "diag_2": rng.choice(["250", "401", None], n),
        "diag_3": rng.choice(["250", "E878", None], n),
        "max_glu_serum": rng.choice([">200", "Norm", None], n),
        "A1Cresult": rng.choice([">8", "Norm", None], n),
        "insulin": rng.choice(["No", "Up", "Down", "Steady"], n),
    })
    logit = -2.3 + 0.5 * df["number_inpatient"] + 0.03 * df["time_in_hospital"]
    df["readmitted"] = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "<30", "NO")
    return df


def test_end_to_end():
    df = data.clean(fake_raw())
    assert "weight" not in df and df["y"].isin([0, 1]).all()

    tr, te = data.patient_split(df)
    assert not set(df.loc[tr, "patient_nbr"]) & set(df.loc[te, "patient_nbr"])

    X, names = data.feature_matrix(df)
    model = train_logreg(X.iloc[tr], df["y"].iloc[tr])
    m = evaluate(model, X.iloc[te], df["y"].iloc[te])
    assert 0.5 < m["auroc"] <= 1

    # stand-in "explanations": coefficient * value, plus explainer-specific noise
    Xte = model[0].transform(X.iloc[te])
    base = Xte * model[-1].coef_[0]
    rng = np.random.default_rng(0)
    expl = {
        "exact": base,
        "kernel": [base + rng.normal(0, .3, base.shape) for _ in range(3)],
        "lime": [base * .8 + rng.normal(0, .5, base.shape) for _ in range(3)],
    }
    out = dis.excess_disagreement(expl, k=5)
    assert (out["floor"] >= 0).all() and out["between"].shape == (len(te),)

    p = model.predict_proba(X.iloc[te])[:, 1]
    meta = df.iloc[te][data.AUDIT_ATTRS].reset_index(drop=True)
    sel, val = data.selection_validation_split(te, df["patient_nbr"])
    pos = {i: j for j, i in enumerate(te)}
    s_idx = np.array([pos[i] for i in sel]); v_idx = np.array([pos[i] for i in val])

    ranked = sg.score_subgroups(meta.iloc[s_idx], out["excess"][s_idx], p[s_idx],
                                data.AUDIT_ATTRS, max_order=2, min_size=30)
    assert len(ranked) > 0
    v = sg.validate(ranked, meta.iloc[v_idx], out["excess"][v_idx], p[v_idx], n_top=5)
    assert len(v) == 5

    # planted effect should be recovered
    target = (meta["race"] == "AfricanAmerican") & (meta["gender"] == "Female")
    r = synthetic.recovery_trial(meta, out["excess"], p, data.AUDIT_ATTRS,
                                 "race=AfricanAmerican & gender=Female",
                                 target.to_numpy(), effect=0.3, max_order=2,
                                 min_size=30)
    assert r["recovered"]
