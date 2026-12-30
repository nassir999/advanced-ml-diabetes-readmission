"""Vérifications rapides des artefacts, du pipeline et de la logique de l'application."""

import importlib.util
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODELS = ROOT / "models"
REP = ROOT / "reports"
PROC = ROOT / "data" / "processed"

REQUIRED = [
    "preprocessor.joblib", "binary_model.joblib", "binary_meta.joblib", "pca30.joblib",
    "preprocessor_reg.joblib", "regression_model.joblib", "multiclass_model.joblib",
    "cluster_preprocessor.joblib", "cluster_pca10.joblib", "cluster_kmeans.joblib",
    "cluster_meta.joblib", "similarity.joblib",
]


def check_files() -> int:
    missing = [n for n in REQUIRED if not (MODELS / n).exists()]
    print(f"Artefacts modèles : {len(REQUIRED) - len(missing)}/{len(REQUIRED)}")
    for name in missing:
        print("  MANQUANT :", name)
    for name in ["metrics.json", "model_comparison.csv", "fairness.csv",
                 "cluster_profiles.csv", "dbscan_scan.csv"]:
        if not (REP / name).exists():
            print("  MANQUANT :", name)
            missing.append(name)
    if not (REP / "patient_segments.csv").exists():
        print("  INFO : patient_segments.csv absent (facultatif; notebooks use saved cluster artifacts)")
    n_fig = len(list((REP / "figures").glob("*.png")))
    print(f"Figures : {n_fig}")
    if n_fig < 20:
        missing.append(f"figures ({n_fig} < 20)")
    return len(missing)


def check_app_logic() -> int:
    spec = importlib.util.spec_from_file_location("streamlit_app", ROOT / "app" / "streamlit_app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)

    art = app.load_artifacts()
    test = app.load_test()
    row = test.loc[[int(test.index[0])]].copy()

    score = app.score_patient(art, row)
    assert np.isfinite(score), "score non fini"
    contrib = app.contributions(art, row)
    from src.similarity import query_similar
    neighbors = query_similar(art["sim"], row, k=10)[0]
    assert len(neighbors) == 10, "voisinage incomplet"
    Z = art["cpca"].transform(art["cprep"].transform(row[art["meta"]["features"]]))
    cluster = int(art["km"].predict(Z)[0])
    fair = app.load_csv("fairness.csv")
    assert not fair.empty, "table d'équité vide"

    print(f"App : score={score:.3f} | contributions={len(contrib)} | "
          f"voisins={len(neighbors)} | cluster={cluster} | équité={len(fair)} lignes")
    return 0


def check_metrics() -> int:
    import json
    m = json.loads((REP / "metrics.json").read_text(encoding="utf-8"))
    b = m["binary"]["selected_model"]
    t = m["binary"][b]["test"]
    ov = m["splits"]["patient_overlap"]
    ok = 0
    if ov["train_test"] != 0 or ov["train_val"] != 0:
        print("  FUITE : chevauchement de patients non nul", ov)
        ok += 1
    if not (0.55 <= t["roc_auc"] <= 0.85):
        print(f"  ROC-AUC suspect : {t['roc_auc']} (fuite probable ou modèle inutile)")
        ok += 1
    if t["pr_auc"] < 0.11:
        print(f"  PR-AUC sous le hasard : {t['pr_auc']}")
        ok += 1
    print(f"Santé des métriques : modèle={b}, ROC-AUC={t['roc_auc']}, PR-AUC={t['pr_auc']}, "
          f"rappel={t['recall']}, chevauchement={ov}")
    return ok


if __name__ == "__main__":
    problems = check_files()
    problems += check_metrics()
    problems += check_app_logic()
    print("\nOK" if problems == 0 else f"\n{problems} problème(s)")
