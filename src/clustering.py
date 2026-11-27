"""Segmentation non supervisée : K-Means, CAH (Ward), DBSCAN."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score

from src.config import SEED

PROFILE_COLS = [
    "age_midpoint", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_inpatient", "number_emergency", "number_diagnoses",
    "total_prior_visits",
]


def kmeans_scan(Z: np.ndarray, k_values=range(2, 11)) -> dict:
    k_values = list(k_values)
    inertias, silhouettes = [], []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(
            Z, km.labels_, sample_size=min(10_000, len(Z)), random_state=SEED
        )))
    return {"k": k_values, "inertia": inertias, "silhouette": silhouettes}


def fit_kmeans(Z: np.ndarray, k: int) -> KMeans:
    return KMeans(n_clusters=k, n_init=25, random_state=SEED).fit(Z)


def cah(Z_sample: np.ndarray, n_clusters: int = 4) -> tuple[np.ndarray, np.ndarray]:
    link = linkage(Z_sample, method="ward")
    labels = fcluster(link, t=n_clusters, criterion="maxclust")
    return link, labels


def assign_by_centroid(Z_fit: np.ndarray, labels_fit: np.ndarray, Z_all: np.ndarray) -> np.ndarray:
    """Projette de nouveaux points sur les clusters CAH via le centroïde le plus proche."""
    clusters = np.unique(labels_fit)
    centroids = np.vstack([Z_fit[labels_fit == c].mean(axis=0) for c in clusters])
    return clusters[np.argmin(cdist(Z_all, centroids), axis=1)]


def dbscan_scan(Z: np.ndarray, eps_values=(0.8, 1.2, 1.6, 2.0, 2.5), min_samples: int = 25) -> pd.DataFrame:
    rows = []
    for eps in eps_values:
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(Z)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        noise = float((labels == -1).mean())
        sil = float("nan")
        if n_clusters >= 2:
            mask = labels != -1
            sil = float(silhouette_score(Z[mask], labels[mask], sample_size=min(10_000, mask.sum()),
                                         random_state=SEED))
        rows.append({"eps": eps, "min_samples": min_samples, "n_clusters": n_clusters,
                     "noise_share": round(noise, 4), "silhouette": round(sil, 4) if sil == sil else None})
    return pd.DataFrame(rows)


def cluster_profile(df: pd.DataFrame, labels: np.ndarray, cols: list[str] = PROFILE_COLS) -> pd.DataFrame:
    d = df[cols + ["readmitted_binary", "readmitted"]].copy()
    d["cluster"] = labels
    prof = d.groupby("cluster")[cols].mean()
    prof["n"] = d.groupby("cluster").size()
    prof["share"] = prof["n"] / len(d)
    prof["readmit_30"] = d.groupby("cluster")["readmitted_binary"].mean()
    prof["readmit_any"] = d.groupby("cluster")["readmitted"].apply(lambda s: (s != "NO").mean())
    return prof.round(3)


def describe_clusters(prof: pd.DataFrame) -> dict[int, str]:
    names = {}
    for c, row in prof.iterrows():
        los_value = row["time_in_hospital"]
        if los_value <= 2:
            los = "séjour très court"
        elif los_value <= 5:
            los = "séjour court"
        else:
            los = "séjour long"
        visits_value = row["total_prior_visits"]
        if visits_value < 0.5:
            visits = "peu de visites antérieures"
        elif visits_value < 1.5:
            visits = "visites antérieures modérées"
        else:
            visits = "nombreuses visites antérieures"
        if "readmit_30" in prof.columns and row["readmit_30"] >= prof["readmit_30"].quantile(0.75):
            suffix = "à risque élevé"
        elif "readmit_30" in prof.columns and row["readmit_30"] <= prof["readmit_30"].quantile(0.25):
            suffix = "à risque faible"
        else:
            suffix = "risque intermédiaire"
        names[int(c)] = f"C{c} : {los}, {visits}, {suffix}"
    return names
