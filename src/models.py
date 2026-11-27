"""Entraînement et évaluation des modèles supervisés."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

from src.config import SEED
from src.evaluation import binary_metrics, choose_threshold, multiclass_metrics, regression_metrics

N_JOBS = -1


def _scores(est, X) -> np.ndarray:
    if hasattr(est, "predict_proba"):
        return est.predict_proba(X)[:, 1]
    return est.decision_function(X)


def build_binary_models() -> dict:
    return {
        "Dummy (prior)": DummyClassifier(strategy="prior"),
        "Régression logistique": LogisticRegression(
            max_iter=2000, class_weight="balanced", C=1.0, random_state=SEED
        ),
        "SVM linéaire": LinearSVC(
            class_weight="balanced", dual=False, max_iter=5000, random_state=SEED
        ),
        "KNN (ACP 30)": KNeighborsClassifier(
            n_neighbors=45, weights="distance", n_jobs=N_JOBS
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.08, class_weight="balanced", random_state=SEED
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=20, class_weight="balanced_subsample",
            n_jobs=N_JOBS, random_state=SEED,
        ),
    }


def tune_logreg(X, y, groups) -> tuple[LogisticRegression, dict]:
    grid = GridSearchCV(
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        {"C": [0.1, 1.0]},
        cv=GroupKFold(n_splits=3),
        scoring="average_precision",
        n_jobs=N_JOBS,
    )
    grid.fit(X, y, groups=groups)
    return grid.best_estimator_, grid.best_params_


def tune_histgb(X, y, groups) -> tuple[HistGradientBoostingClassifier, dict]:
    grid = GridSearchCV(
        HistGradientBoostingClassifier(
            learning_rate=0.08, class_weight="balanced", random_state=SEED
        ),
        {"max_iter": [150, 300]},
        cv=GroupKFold(n_splits=3),
        scoring="average_precision",
        n_jobs=N_JOBS,
    )
    grid.fit(X, y, groups=groups)
    return grid.best_estimator_, grid.best_params_


def fit_binary(prep, X_train, y_train, groups, X_val, y_val, tune: bool = True) -> dict:
    """Fit + tuning + seuil sur validation. Retourne les modèles et scores."""
    Xtr = prep.fit_transform(X_train)
    Xv = prep.transform(X_val)

    pca = PCA(n_components=30, random_state=SEED).fit(Xtr)
    Ztr, Zv = pca.transform(Xtr), pca.transform(Xv)

    models = build_binary_models()
    best_params = {}

    if tune:
        models["Régression logistique"], best_params["Régression logistique"] = tune_logreg(
            Xtr, y_train, groups
        )
        models["HistGradientBoosting"], best_params["HistGradientBoosting"] = tune_histgb(
            Xtr, y_train, groups
        )

    results = {}
    for name, est in models.items():
        if name.startswith("KNN"):
            est.fit(Ztr, y_train)
            val_scores = est.predict_proba(Zv)[:, 1]
        else:
            est.fit(Xtr, y_train)
            val_scores = _scores(est, Xv)

        threshold, rule = choose_threshold(y_val, val_scores)
        results[name] = {
            "model": est,
            "threshold": threshold,
            "threshold_rule": rule,
            "val_scores": val_scores,
            "val_metrics": binary_metrics(y_val, val_scores, threshold),
            "best_params": best_params.get(name, {}),
        }
    return {"results": results, "pca": pca, "Xtr": Xtr, "Xv": Xv, "Ztr": Ztr, "Zv": Zv}


def evaluate_binary_on_test(fit_output: dict, prep, X_test, y_test) -> dict:
    Xte = prep.transform(X_test)
    out = {}
    for name, res in fit_output["results"].items():
        est = res["model"]
        if name.startswith("KNN"):
            scores = est.predict_proba(fit_output["pca"].transform(Xte))[:, 1]
        else:
            scores = _scores(est, Xte)
        out[name] = {
            "test_scores": scores,
            "test_metrics": binary_metrics(y_test, scores, res["threshold"]),
        }
    return out


def fit_multiclass(prep, X_train, y_train, X_val, y_val) -> dict:
    Xtr, Xv = prep.transform(X_train), prep.transform(X_val)
    labels = ["NO", ">30", "<30"]
    models = {
        "Régression logistique": LogisticRegression(
            max_iter=500, tol=1e-3, class_weight="balanced", random_state=SEED
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=180, learning_rate=0.08, class_weight="balanced", random_state=SEED
        ),
    }
    results = {}
    for name, est in models.items():
        est.fit(Xtr, y_train)
        pred = est.predict(Xv)
        proba = est.predict_proba(Xv)
        results[name] = {
            "model": est,
            "val_metrics": multiclass_metrics(y_val, pred, proba, labels),
            "val_pred": pred,
        }
    return results


def fit_regression(prep, X_train, y_train, X_val, y_val) -> dict:
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge

    Xtr = prep.fit_transform(X_train)
    Xv = prep.transform(X_val)
    models = {
        "Moyenne (baseline)": None,
        "Ridge": Ridge(alpha=1.0),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.08, random_state=SEED
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=150, min_samples_leaf=20, n_jobs=N_JOBS, random_state=SEED
        ),
    }
    results = {}
    for name, est in models.items():
        if est is None:
            pred = np.full(len(y_val), float(np.mean(y_train)))
        else:
            est.fit(Xtr, y_train)
            pred = est.predict(Xv)
        results[name] = {"model": est, "val_pred": pred, "val_metrics": regression_metrics(y_val, pred)}
    return results
