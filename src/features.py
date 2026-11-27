"""Construction des features et du préprocesseur (sans fuite de données)."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

MED_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]

NUM_COLS = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
    "age_midpoint", "total_prior_visits", "meds_per_day", "labs_per_day",
]

CAT_COLS = [
    "race", "gender", "payer_code", "medical_specialty",
    "diag_1_chapter", "diag_2_chapter", "diag_3_chapter",
    "admission_type_id", "discharge_disposition_id", "admission_source_id",
    "change", "diabetesMed", *MED_COLS,
]

ORD_COLS = ["A1Cresult", "max_glu_serum"]
A1C_CATS = ["Not measured", "Norm", ">7", ">8"]
GLU_CATS = ["Not measured", "Norm", ">200", ">300"]

ALL_FEATURES = NUM_COLS + CAT_COLS + ORD_COLS


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Les identifiants de codes sont catégoriels, pas numériques."""
    out = df.copy()
    for col in ["admission_type_id", "discharge_disposition_id", "admission_source_id"]:
        out[col] = out[col].astype(str)
    return out


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=40, sparse_output=False)),
    ])
    ordinal = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Not measured")),
        ("ordinal", OrdinalEncoder(
            categories=[A1C_CATS, GLU_CATS],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer(
        [
            ("num", numeric, NUM_COLS),
            ("cat", categorical, CAT_COLS),
            ("ord", ordinal, ORD_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_xy(df: pd.DataFrame, target: str = "readmitted_binary"):
    X = prepare_frame(df)[ALL_FEATURES]
    y = df[target]
    return X, y


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    return list(preprocessor.get_feature_names_out())


# La régression prédit time_in_hospital : la cible et les variables qui en
# dérivent (meds_per_day, labs_per_day) doivent quitter les features.
REG_NUM_COLS = [c for c in NUM_COLS if c not in {"time_in_hospital", "meds_per_day", "labs_per_day"}]
REG_FEATURES = REG_NUM_COLS + CAT_COLS + ORD_COLS


def get_xy_regression(df: pd.DataFrame, target: str = "time_in_hospital"):
    X = prepare_frame(df)[REG_FEATURES]
    return X, df[target]


def build_regression_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=40, sparse_output=False)),
    ])
    ordinal = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Not measured")),
        ("ordinal", OrdinalEncoder(
            categories=[A1C_CATS, GLU_CATS],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer(
        [
            ("num", numeric, REG_NUM_COLS),
            ("cat", categorical, CAT_COLS),
            ("ord", ordinal, ORD_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
