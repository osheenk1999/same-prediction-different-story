"""Local explanations. Every function returns an (n_patients, n_features) array
of attributions for the positive (readmitted) class.

Stochastic explainers (KernelSHAP, LIME) are run with several seeds so that
their own run-to-run variability can be measured (see disagreement.noise_floor).
Results are meant to be cached to disk because KernelSHAP/LIME are slow.
"""
from __future__ import annotations

import numpy as np


def exact_shap(model, X_background, X, kind: str):
    import shap

    if kind == "tree":
        expl = shap.TreeExplainer(model)
        vals = expl.shap_values(X)
    elif kind == "linear":
        # model is a sklearn pipeline (scaler + logreg): explain in scaled space
        scaler, lr = model[0], model[-1]
        expl = shap.LinearExplainer(lr, scaler.transform(X_background))
        vals = expl.shap_values(scaler.transform(X))
    else:
        raise ValueError(kind)
    vals = vals[1] if isinstance(vals, list) else vals
    return np.asarray(vals)


def kernel_shap(model, X_background, X, seed: int, nsamples: int = 500,
                n_background: int = 100):
    import shap

    rng = np.random.default_rng(seed)
    bg = X_background[rng.choice(len(X_background), n_background, replace=False)]
    f = lambda Z: model.predict_proba(Z)[:, 1]
    np.random.seed(seed)  # KernelExplainer samples coalitions with np.random
    expl = shap.KernelExplainer(f, bg)
    return np.asarray(expl.shap_values(X, nsamples=nsamples, silent=True))


def lime_attributions(model, X_train, X, feature_names, seed: int,
                      num_samples: int = 2000):
    from lime.lime_tabular import LimeTabularExplainer

    expl = LimeTabularExplainer(
        X_train, feature_names=feature_names, mode="classification",
        discretize_continuous=False, random_state=seed,
    )
    out = np.zeros_like(X, dtype=float)
    for i, row in enumerate(X):
        e = expl.explain_instance(row, model.predict_proba,
                                  num_features=X.shape[1], num_samples=num_samples)
        for j, w in e.as_map()[1]:
            out[i, j] = w
    return out


def run_all(model, kind, X_train, X, feature_names, seeds=(0, 1, 2)):
    """Returns {method: array} for the exact method and {method: [arrays per seed]}
    for stochastic methods."""
    res = {"exact_shap": exact_shap(model, X_train, X, kind)}
    res["kernel_shap"] = [kernel_shap(model, X_train, X, s) for s in seeds]
    res["lime"] = [lime_attributions(model, X_train, X, feature_names, s)
                   for s in seeds]
    return res
