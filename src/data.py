"""Load and clean Diabetes 130-US Hospitals; patient-level train/test split."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Attributes used to define audit subgroups (never as the only explanation target).
AUDIT_ATTRS = ["race", "gender", "age_band", "payer", "admission_type"]

DROP_COLS = ["weight", "encounter_id"]  # weight is ~97% missing
ID_COL = "patient_nbr"

# Discharge dispositions that mean the patient died or went to hospice;
# these patients cannot be readmitted and are usually excluded.
EXCLUDE_DISCHARGE = {11, 13, 14, 19, 20, 21}

ADMISSION_TYPE = {1: "Emergency", 2: "Urgent", 3: "Elective"}


def load_raw(path: str) -> pd.DataFrame:
    return pd.read_csv(path, na_values=["?"], low_memory=False)


def _age_band(age: str) -> str:
    # raw values look like "[70-80)"; collapse to 4 bands so subgroups stay large enough
    lo = int(str(age).strip("[)").split("-")[0])
    if lo < 40:
        return "<40"
    if lo < 60:
        return "40-59"
    if lo < 80:
        return "60-79"
    return "80+"


def _payer(code) -> str:
    if pd.isna(code):
        return "Missing"
    if code == "MC":
        return "Medicare"
    if code == "MD":
        return "Medicaid"
    if code == "SP":
        return "SelfPay"
    return "Other"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df[~df["discharge_disposition_id"].isin(EXCLUDE_DISCHARGE)]
    df = df[df["gender"] != "Unknown/Invalid"]
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    df["y"] = (df["readmitted"] == "<30").astype(int)
    df = df.drop(columns=["readmitted"])

    # audit attributes (kept as readable strings)
    df["race"] = df["race"].fillna("Missing")
    df["age_band"] = df["age"].map(_age_band)
    df["payer"] = df["payer_code"].map(_payer)
    df["admission_type"] = (
        df["admission_type_id"].map(ADMISSION_TYPE).fillna("Other")
    )
    df["medical_specialty"] = df["medical_specialty"].fillna("Missing")
    # keep only the 10 most common specialties, rest -> Other
    top = df["medical_specialty"].value_counts().index[:10]
    df.loc[~df["medical_specialty"].isin(top), "medical_specialty"] = "Other"

    # ICD-9 diagnosis codes -> first character groups (coarse, standard practice)
    for c in ["diag_1", "diag_2", "diag_3"]:
        df[c] = df[c].fillna("Missing").astype(str).str[:1]

    for c in ["max_glu_serum", "A1Cresult"]:
        if c in df.columns:
            df[c] = df[c].fillna("None")

    return df.reset_index(drop=True)


def feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """One-hot encode model features. Audit attributes stay in the model as
    ordinary features (as a deployed model would use them), but subgroup
    definitions always come from the readable columns in `df`."""
    drop = {"y", ID_COL, "age", "payer_code", "admission_type_id",
            "age_band", "payer", "admission_type"}
    cols = [c for c in df.columns if c not in drop]
    X = pd.get_dummies(df[cols], drop_first=True, dtype=float)
    return X, list(X.columns)


def patient_split(df: pd.DataFrame, test_size: float = 0.3, seed: int = 0):
    """Split by patient so no patient appears in both train and test."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(df, groups=df[ID_COL]))
    return tr, te


def selection_validation_split(test_idx: np.ndarray, groups: pd.Series,
                               seed: int = 1):
    """Split the *test* patients again into a selection half (used to rank and
    pick subgroups) and a validation half (used only to re-estimate the picked
    subgroups). Also done by patient."""
    rng = np.random.default_rng(seed)
    pats = groups.iloc[test_idx].unique()
    rng.shuffle(pats)
    sel_pats = set(pats[: len(pats) // 2])
    mask = groups.iloc[test_idx].isin(sel_pats).to_numpy()
    return test_idx[mask], test_idx[~mask]
