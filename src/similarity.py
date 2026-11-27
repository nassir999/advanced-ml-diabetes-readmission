"""Système de patients similaires (KNN) et analyse d'équité."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import SEED

SIM_NUM = [
    "age_midpoint", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency", "number_inpatient",
    "number_diagnoses", "total_prior_visits",
]
SIM_CAT = ["gender", "race", "diag_1_chapter", "insulin", "A1Cresult"]
META_COLS = ["patient_nbr", "age", "gender", "race", "diag_1_chapter", "time_in_hospital"]


def build_similarity_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", numeric, SIM_NUM), ("cat", categorical, SIM_CAT)],
        remainder="drop",
    )


def fit_similarity(train_df: pd.DataFrame, k: int = 10) -> dict:
    prep = build_similarity_preprocessor()
    X = prep.fit_transform(train_df[SIM_NUM + SIM_CAT])
    pca = PCA(n_components=10, random_state=SEED).fit(X)
    Z = pca.transform(X)
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=-1).fit(Z)
    meta = train_df[META_COLS + ["readmitted", "readmitted_binary"]].reset_index(drop=True)
    return {"preprocessor": prep, "pca": pca, "nn": nn, "meta": meta, "k": k}


def query_similar(art: dict, query: pd.DataFrame, k: int | None = None) -> pd.DataFrame:
    k = k or art["k"]
    Zq = art["pca"].transform(art["preprocessor"].transform(query[SIM_NUM + SIM_CAT]))
    distances, indices = art["nn"].kneighbors(Zq, n_neighbors=k)
    rows = []
    for dist_row, idx_row in zip(distances, indices):
        neighbors = art["meta"].iloc[idx_row].copy()
        neighbors["distance"] = np.round(dist_row, 4)
        rows.append(neighbors)
    return rows


def evaluate_similarity(art: dict, test_df: pd.DataFrame, sample: int = 3000) -> dict:
    """Le score de risque d'un patient = taux de réadmission de ses k voisins (train)."""
    if len(test_df) > sample:
        test_df = test_df.sample(sample, random_state=SEED)

    Zq = art["pca"].transform(art["preprocessor"].transform(test_df[SIM_NUM + SIM_CAT]))
    distances, indices = art["nn"].kneighbors(Zq)
    neighbor_outcomes = art["meta"]["readmitted_binary"].to_numpy()[indices]
    # Vote pondéré par la proximité : réduit les ex aequo du vote majoritaire.
    weights = 1.0 / (distances + 1e-3)
    risk_score = (neighbor_outcomes * weights).sum(axis=1) / weights.sum(axis=1)
    y_true = test_df["readmitted_binary"].to_numpy()

    same_chapter = []
    for i, row in enumerate(test_df.itertuples()):
        neighbors = art["meta"].iloc[indices[i]]
        same_chapter.append((neighbors["diag_1_chapter"] == row.diag_1_chapter).mean())

    auc = roc_auc_score(y_true, risk_score) if len(np.unique(y_true)) > 1 else float("nan")
    return {
        "n_evaluated": int(len(test_df)),
        "k": art["k"],
        "auc_neighbors": round(float(auc), 4),
        "base_rate": round(float(y_true.mean()), 4),
        "mean_neighbor_risk": round(float(risk_score.mean()), 4),
        "same_chapter_precision": round(float(np.mean(same_chapter)), 4),
        "mean_distance": round(float(distances.mean()), 4),
        "example_scores": risk_score[:20].round(3).tolist(),
    }
