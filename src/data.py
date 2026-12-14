"""Load and clean Diabetes 130-US Hospitals; patient-level splits.

Model features are 12 clinical/utilization features (each one an explanation
"feature group"). Race, sex, and payer are kept OUT of the model and used only
as audit attributes for subgroup analysis.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ID_COL = "patient_nbr"
AUDIT_ATTRS = ["race", "sex", "age_band", "payer"]

NUMERIC = ["age", "time_in_hospital", "num_lab_procedures", "num_medications",
           "number_inpatient", "number_emergency", "number_outpatient",
           "number_diagnoses"]
CATEGORICAL = ["discharge", "admission_source", "primary_dx", "insulin"]
FEATURES = NUMERIC + CATEGORICAL  # 12 explanation features

LABELS = {
    "age": "Age", "time_in_hospital": "Length of stay",
    "num_lab_procedures": "# lab procedures", "num_medications": "# medications",
    "number_inpatient": "Prior inpatient visits",
    "number_emergency": "Prior ER visits",
    "number_outpatient": "Prior outpatient visits",
    "number_diagnoses": "# diagnoses", "discharge": "Discharge destination",
    "admission_source": "Admission source", "primary_dx": "Primary diagnosis",
    "insulin": "Insulin change",
}

# discharged to hospice or expired: cannot be readmitted (standard exclusion)
EXCLUDE_DISCHARGE = {11, 13, 14, 19, 20, 21}


def load_raw(path: str) -> pd.DataFrame:
    return pd.read_csv(path, na_values=["?"], low_memory=False)


def _age_band(lo: int) -> str:
    return "<50" if lo < 50 else "50-69" if lo < 70 else "70-79" if lo < 80 else "80+"


def _payer(code) -> str:
    if pd.isna(code):
        return "Unknown"
    return {"MC": "Medicare", "MD": "Medicaid", "SP": "Self-pay"}.get(code, "Private/other")


def _race(r) -> str:
    if pd.isna(r):
        return "Unknown"
    return {"Caucasian": "White", "AfricanAmerican": "Black", "Hispanic": "Hispanic",
            "Asian": "Asian"}.get(r, "Other")


def _discharge(d) -> str:
    if d == 1:
        return "Home"
    if d == 6:
        return "Home w/ health service"
    if d in (2, 3, 4, 5, 15, 22, 23, 24, 27, 28, 29, 30):
        return "Facility"
    return "Other/unknown"


def _adm_source(s) -> str:
    if s == 7:
        return "Emergency room"
    if s in (1, 2, 3):
        return "Referral"
    return "Other/unknown"


def _primary_dx(code) -> str:
    """ICD-9 grouping following Strack et al. (2014)."""
    if pd.isna(code):
        return "Other"
    c = str(code)
    if c.startswith(("V", "E")):
        return "Other"
    v = float(c)
    if 390 <= v <= 459 or v == 785:
        return "Circulatory"
    if 460 <= v <= 519 or v == 786:
        return "Respiratory"
    if 520 <= v <= 579 or v == 787:
        return "Digestive"
    if int(v) == 250:
        return "Diabetes"
    if 800 <= v <= 999:
        return "Injury"
    if 710 <= v <= 739:
        return "Musculoskeletal"
    if 580 <= v <= 629 or v == 788:
        return "Genitourinary"
    return "Other"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[~df["discharge_disposition_id"].isin(EXCLUDE_DISCHARGE)]
    df = df[df["gender"].isin(["Female", "Male"])].copy()
    out = pd.DataFrame({ID_COL: df[ID_COL].to_numpy()})
    lo = df["age"].str.extract(r"\[(\d+)")[0].astype(int).to_numpy()
    out["age"] = lo + 5  # bin midpoint
    for c in NUMERIC[1:]:
        out[c] = df[c].to_numpy()
    out["discharge"] = df["discharge_disposition_id"].map(_discharge).to_numpy()
    out["admission_source"] = df["admission_source_id"].map(_adm_source).to_numpy()
    out["primary_dx"] = df["diag_1"].map(_primary_dx).to_numpy()
    out["insulin"] = df["insulin"].to_numpy()
    # audit attributes
    out["race"] = df["race"].map(_race).to_numpy()
    out["sex"] = df["gender"].to_numpy()
    out["age_band"] = [_age_band(v) for v in lo]
    out["payer"] = df["payer_code"].map(_payer).to_numpy()
    out["y"] = (df["readmitted"] == "<30").astype(int).to_numpy()
    return out


class Encoder:
    """Numeric standardization + one-hot; remembers which encoded columns
    belong to each of the 12 feature groups."""

    def fit(self, df):
        self.mu = df[NUMERIC].mean()
        self.sd = df[NUMERIC].std().replace(0, 1)
        self.cats = {c: sorted(df[c].unique()) for c in CATEGORICAL}
        self.groups, j = [], 0
        for c in NUMERIC:
            self.groups.append([j]); j += 1
        for c in CATEGORICAL:
            k = len(self.cats[c])
            self.groups.append(list(range(j, j + k))); j += k
        self.d = j
        return self

    def transform(self, df) -> np.ndarray:
        parts = [((df[NUMERIC] - self.mu) / self.sd).to_numpy(float)]
        for c in CATEGORICAL:
            parts.append(np.stack([(df[c] == v).to_numpy(float) for v in self.cats[c]], 1))
        return np.hstack(parts)


def patient_split(df, test_size=0.3, seed=0):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    return next(gss.split(df, groups=df[ID_COL]))


def half_split_by_patient(ids: np.ndarray, seed=1) -> np.ndarray:
    """Boolean mask: True = selection half, False = validation half (by patient)."""
    rng = np.random.default_rng(seed)
    pats = np.unique(ids)
    sel = set(rng.permutation(pats)[: len(pats) // 2])
    return np.array([i in sel for i in ids])
