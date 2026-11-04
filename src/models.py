"""Readmission models: L2 logistic regression and XGBoost."""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def train_logreg(X, y, C: float = 0.1):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, max_iter=2000, class_weight="balanced"),
    )
    return model.fit(X, y)


def train_xgb(X, y, seed: int = 0):
    from xgboost import XGBClassifier  # imported lazily

    pos = y.mean()
    model = XGBClassifier(
        n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=(1 - pos) / pos,
        eval_metric="logloss", random_state=seed,
    )
    return model.fit(X, y)


def evaluate(model, X, y) -> dict:
    p = model.predict_proba(X)[:, 1]
    return {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p)}
