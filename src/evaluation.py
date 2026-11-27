"""Métriques de classification, régression et équité."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

EPS = 1e-12


def choose_threshold(y_true, scores, min_recall: float = 0.60) -> tuple[float, str]:
    """Seuil qui maximise le F1 sous contrainte de rappel minimal (sinon F1 max)."""
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + EPS)
    valid = recall[:-1] >= min_recall
    if valid.any():
        idx = int(np.argmax(np.where(valid, f1, -1)))
        rule = f"F1 max avec rappel >= {min_recall:.2f}"
    else:
        idx = int(np.argmax(f1))
        rule = "F1 max (contrainte de rappel non atteignable)"
    return float(thresholds[idx]), rule


def binary_metrics(y_true, scores, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "predicted_positive_rate": round(float(y_pred.mean()), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def multiclass_metrics(y_true, y_pred, y_proba=None, labels=None) -> dict:
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    out = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "per_class": {
            str(label): {
                "precision": round(float(p[i]), 4),
                "recall": round(float(r[i]), 4),
                "f1": round(float(f[i]), 4),
                "support": int(support[i]),
            }
            for i, label in enumerate(labels)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if y_proba is not None:
        try:
            out["roc_auc_ovr_macro"] = round(
                float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")), 4
            )
        except ValueError:
            out["roc_auc_ovr_macro"] = None
    return out


def regression_metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(np.sqrt(mse)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mean_target": round(float(np.mean(y_true)), 4),
    }


def bootstrap_ci(y_true, y_pred, metric_fn, n_boot: int = 500, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        values.append(metric_fn(y_true[idx], y_pred[idx]))
    if not values:
        return float("nan"), float("nan")
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def fairness_table(y_true, y_pred, y_score, groups: pd.DataFrame, min_n: int = 100) -> pd.DataFrame:
    rows = []
    for col in groups.columns:
        for value in groups[col].dropna().unique():
            mask = (groups[col] == value).to_numpy()
            n = int(mask.sum())
            if n < min_n:
                continue
            yt, yp, ys = y_true[mask], y_pred[mask], y_score[mask]
            recall = recall_score(yt, yp, zero_division=0)
            precision = precision_score(yt, yp, zero_division=0)
            f1 = f1_score(yt, yp, zero_division=0)
            try:
                auc = roc_auc_score(yt, ys)
            except ValueError:
                auc = float("nan")
            lo, hi = bootstrap_ci(
                yt, yp, lambda a, b: recall_score(a, b, zero_division=0)
            )
            rows.append({
                "attribute": col,
                "group": str(value),
                "n": n,
                "prevalence": round(float(yt.mean()), 4),
                "recall": round(float(recall), 4),
                "recall_ci_low": round(lo, 4),
                "recall_ci_high": round(hi, 4),
                "precision": round(float(precision), 4),
                "f1": round(float(f1), 4),
                "roc_auc": round(float(auc), 4) if auc == auc else None,
                "predicted_positive_rate": round(float(yp.mean()), 4),
            })
    return pd.DataFrame(rows)
