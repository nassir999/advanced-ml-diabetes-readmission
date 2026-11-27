"""Pipeline complet : données -> modèles -> figures -> métriques -> artefacts.

Usage :
    python -m src.run_pipeline
"""

import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src import plots
from src.clustering import (
    assign_by_centroid,
    cah,
    cluster_profile,
    dbscan_scan,
    describe_clusters,
    fit_kmeans,
    kmeans_scan,
)
from src.config import DATA_PROCESSED, FIGURES, MODELS, ROOT, SEED
from src.data import audit, clean, load_raw, split_by_patient
from src.evaluation import fairness_table, multiclass_metrics, regression_metrics
from src.features import (
    NUM_COLS,
    build_preprocessor,
    build_regression_preprocessor,
    get_feature_names,
    get_xy,
    get_xy_regression,
)
from src.models import evaluate_binary_on_test, fit_binary, fit_multiclass, fit_regression
from src.similarity import (
    SIM_CAT,
    SIM_NUM,
    evaluate_similarity,
    fit_similarity,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

CLUSTER_SAMPLE = 12_000
CAH_SAMPLE = 5_000


def _json(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.Series):
        return obj.to_dict()
    if isinstance(obj, (pd.DataFrame,)):
        return obj.to_dict(orient="records")
    raise TypeError(f"Type non sérialisable : {type(obj)}")


def log(msg: str, t0: float) -> None:
    print(f"[{time.perf_counter() - t0:6.1f}s] {msg}", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    plots.set_style()
    metrics: dict = {}

    # ---------------------------------------------------------------- 1. Données
    log("Chargement et nettoyage", t0)
    raw = load_raw()
    cleaned = clean(raw)
    splits = split_by_patient(cleaned)

    metrics["audit"] = audit(raw, cleaned)
    metrics["splits"] = {
        "encounters": {k: int(v) for k, v in splits["split"].value_counts().items()},
        "patients": {k: int(v) for k, v in splits.groupby("split")["patient_nbr"].nunique().items()},
        "positive_rate": {k: round(float(v), 4) for k, v in
                          splits.groupby("split")["readmitted_binary"].mean().items()},
    }
    patients = {s: set(splits.loc[splits["split"] == s, "patient_nbr"]) for s in ["train", "val", "test"]}
    metrics["splits"]["patient_overlap"] = {
        "train_val": len(patients["train"] & patients["val"]),
        "train_test": len(patients["train"] & patients["test"]),
        "val_test": len(patients["val"] & patients["test"]),
    }

    train = splits[splits["split"] == "train"].copy()
    val = splits[splits["split"] == "val"].copy()
    test = splits[splits["split"] == "test"].copy()
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_parquet(DATA_PROCESSED / f"{name}.parquet", index=False)
    log(f"Parquet écrits : {len(train):,} / {len(val):,} / {len(test):,}", t0)

    # ---------------------------------------------------------------- 2. Figures EDA
    log("Figures EDA", t0)
    plots.plot_target_distribution(raw)
    plots.plot_missing_values(raw)
    plots.plot_los_distribution(cleaned)
    plots.plot_encounters_per_patient(raw)
    plots.plot_readmit_by_age(cleaned)
    plots.plot_readmit_by_race(cleaned)
    plots.plot_readmit_by_prior_inpatient(cleaned)
    corr_cols = ["time_in_hospital", "num_lab_procedures", "num_procedures",
                 "num_medications", "number_outpatient", "number_emergency",
                 "number_inpatient", "number_diagnoses", "age_midpoint",
                 "total_prior_visits", "meds_per_day", "labs_per_day", "readmitted_binary"]
    plots.plot_correlation_heatmap(cleaned, corr_cols)

    # ---------------------------------------------------------------- 3. Binaire
    log("Préparation des matrices supervisées", t0)
    X_train, y_train = get_xy(train)
    X_val, y_val = get_xy(val)
    X_test, y_test = get_xy(test)

    log("Entraînement binaire (tuning inclus)", t0)
    prep = build_preprocessor()
    fit_out = fit_binary(prep, X_train, y_train, train["patient_nbr"],
                         X_val, y_val, tune=True)
    test_out = evaluate_binary_on_test(fit_out, prep, X_test, y_test)
    log("Évaluation binaire sur le test", t0)

    metrics["binary"] = {
        name: {
            "threshold": res["threshold"],
            "threshold_rule": res["threshold_rule"],
            "best_params": res["best_params"],
            "val": {k: v for k, v in res["val_metrics"].items()},
            "test": {k: v for k, v in test_out[name]["test_metrics"].items()},
        }
        for name, res in fit_out["results"].items()
    }

    comparison = pd.DataFrame([
        {
            "model": name,
            "roc_auc": test_out[name]["test_metrics"]["roc_auc"],
            "pr_auc": test_out[name]["test_metrics"]["pr_auc"],
            "recall": test_out[name]["test_metrics"]["recall"],
            "precision": test_out[name]["test_metrics"]["precision"],
            "f1": test_out[name]["test_metrics"]["f1"],
            "val_pr_auc": fit_out["results"][name]["val_metrics"]["pr_auc"],
        }
        for name in fit_out["results"]
    ]).sort_values("pr_auc", ascending=False)
    comparison.to_csv(ROOT / "reports" / "model_comparison.csv", index=False)
    plots.plot_model_comparison(comparison)

    candidates = [n for n in comparison["model"] if not n.startswith("Dummy")]
    best_name = max(candidates, key=lambda n: fit_out["results"][n]["val_metrics"]["pr_auc"])
    best = fit_out["results"][best_name]
    metrics["binary"]["selected_model"] = best_name
    log(f"Modèle retenu (PR-AUC validation) : {best_name}", t0)

    preds_dir = ROOT / "reports" / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    val_preds = pd.DataFrame({"y_true": y_val.to_numpy()})
    for name in fit_out["results"]:
        val_preds[name] = fit_out["results"][name]["val_scores"]
    val_preds.to_parquet(preds_dir / "binary_val_scores.parquet", index=False)
    test_preds = pd.DataFrame({"y_true": y_test.to_numpy()})
    for name in fit_out["results"]:
        test_preds[name] = test_out[name]["test_scores"]
    test_preds.to_parquet(preds_dir / "binary_test_scores.parquet", index=False)

    scores_by_model = {n: test_out[n]["test_scores"] for n in candidates[:4]}
    plots.plot_roc_curves(y_test, scores_by_model)
    plots.plot_pr_curves(y_test, scores_by_model)

    cm = test_out[best_name]["test_metrics"]
    plots.plot_confusion(
        [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
        ["Non <30j", "<30j"],
        title=f"Matrice de confusion — {best_name} (seuil {best['threshold']:.3f})",
    )
    if hasattr(best["model"], "predict_proba"):
        plots.plot_calibration(y_test, test_out[best_name]["test_scores"])

    Xte_model = prep.transform(X_test)
    if best_name.startswith("KNN"):
        Xte_model = fit_out["pca"].transform(Xte_model)

    lr_model = fit_out["results"]["Régression logistique"]["model"]
    if best_name != "Régression logistique":
        # Lecture du sens des effets, même quand un modèle non linéaire est retenu.
        # On ne trace que les variables continues standardisées : leurs coefficients sont
        # comparables entre eux, alors que les modalités one-hot rares (2 % du train)
        # captent des effets extrêmes et écrasent l'échelle.
        lr_names = np.asarray(get_feature_names(prep))
        keep = np.isin(lr_names, NUM_COLS)
        plots.plot_feature_importance(lr_names[keep], np.ravel(lr_model.coef_)[keep],
                                      title="Effet des variables continues — régression logistique")

    if hasattr(best["model"], "coef_"):
        names = get_feature_names(prep)
        plots.plot_feature_importance(names, np.ravel(best["model"].coef_))
    else:
        from sklearn.inspection import permutation_importance

        rng_imp = np.random.default_rng(SEED)
        idx_imp = rng_imp.choice(len(X_test), size=min(4000, len(X_test)), replace=False)
        X_imp = Xte_model[idx_imp]
        perm = permutation_importance(
            best["model"], X_imp, y_test.to_numpy()[idx_imp],
            scoring="average_precision", n_repeats=5, random_state=SEED, n_jobs=-1,
        )
        plots.plot_permutation_importance(
            np.asarray(get_feature_names(prep)), perm.importances_mean, perm.importances_std
        )

    # ---------------------------------------------------------------- 4. Multiclasse
    log("Classification 3 classes", t0)
    multi = fit_multiclass(prep, X_train, train["readmitted"], X_val, val["readmitted"])
    Xte = prep.transform(X_test)
    multi_test = {}
    for name, res in multi.items():
        pred = res["model"].predict(Xte)
        proba = res["model"].predict_proba(Xte)
        multi_test[name] = multiclass_metrics(test["readmitted"], pred, proba, ["NO", ">30", "<30"])
    labels3 = ["NO", ">30", "<30"]
    best_multi = max(multi_test, key=lambda n: multi_test[n]["f1_macro"])
    metrics["multiclass"] = {
        name: {"val": multi[name]["val_metrics"], "test": multi_test[name]} for name in multi
    }
    metrics["multiclass"]["selected_model"] = best_multi
    multi_df = pd.DataFrame({"y_true": test["readmitted"].to_numpy()})
    for name, res in multi.items():
        multi_df[f"pred_{name}"] = res["model"].predict(Xte)
    for i, lab in enumerate(labels3):
        multi_df[f"proba_{lab}"] = multi[best_multi]["model"].predict_proba(Xte)[:, i]
    multi_df.to_parquet(preds_dir / "multiclass_test.parquet", index=False)
    plots.plot_confusion(
        np.array(multi_test[best_multi]["confusion_matrix"]), labels3,
        title=f"Matrice de confusion 3 classes — {best_multi}",
        name="15_multiclass_confusion",
    )

    # ---------------------------------------------------------------- 5. Régression
    log("Régression de la durée de séjour", t0)
    prep_reg = build_regression_preprocessor()
    Xr_train, yr_train = get_xy_regression(train)
    Xr_val, yr_val = get_xy_regression(val)
    Xr_test, yr_test = get_xy_regression(test)
    reg = fit_regression(prep_reg, Xr_train, yr_train, Xr_val, yr_val)
    reg_test = {}
    Xrte = prep_reg.transform(Xr_test)
    for name, res in reg.items():
        pred = np.full(len(yr_test), float(yr_train.mean())) if res["model"] is None \
            else res["model"].predict(Xrte)
        reg_test[name] = regression_metrics(yr_test, pred)
    best_reg = min(reg_test, key=lambda n: reg_test[n]["rmse"])
    metrics["regression"] = {
        name: {"val": reg[name]["val_metrics"], "test": reg_test[name]} for name in reg
    }
    metrics["regression"]["selected_model"] = best_reg
    reg_df = pd.DataFrame({"y_true": yr_test.to_numpy()})
    for name, res in reg.items():
        reg_df[f"pred_{name}"] = (np.full(len(yr_test), float(yr_train.mean()))
                                  if res["model"] is None else res["model"].predict(Xrte))
    reg_df.to_parquet(preds_dir / "regression_test.parquet", index=False)
    best_reg_pred = np.full(len(yr_test), float(yr_train.mean())) if reg[best_reg]["model"] is None \
        else reg[best_reg]["model"].predict(Xrte)
    plots.plot_pred_vs_actual(yr_test, best_reg_pred)
    plots.plot_residuals(yr_test, best_reg_pred)

    # ---------------------------------------------------------------- 6. Clustering
    log("Segmentation patients (K-Means / CAH / DBSCAN)", t0)
    first = train.sort_values("encounter_id").groupby("patient_nbr", as_index=False).first()

    clust_prep = build_preprocessor()
    cluster_pca = PCA(n_components=10, random_state=SEED)
    Z_all = cluster_pca.fit_transform(clust_prep.fit_transform(first[X_train.columns]))
    rng = np.random.default_rng(SEED)
    sample_idx = rng.choice(len(Z_all), size=min(CLUSTER_SAMPLE, len(Z_all)), replace=False)
    Z_s = Z_all[sample_idx]

    scan = kmeans_scan(Z_s)
    usable = [i for i, k in enumerate(scan["k"]) if 3 <= k <= 7]
    k_best = int(scan["k"][max(usable, key=lambda i: scan["silhouette"][i])])
    plots.plot_elbow(scan["inertia"], scan["silhouette"], scan["k"])
    plots.plot_silhouette(scan["silhouette"], scan["k"])
    log(f"k retenu par silhouette : {k_best}", t0)

    km = fit_kmeans(Z_all, k_best)
    labels_all = km.labels_
    prof = cluster_profile(first, labels_all)
    names = describe_clusters(prof)
    prof["name"] = [names[int(c)] for c in prof.index]
    prof.to_csv(ROOT / "reports" / "cluster_profiles.csv", index_label="cluster")
    pd.DataFrame({
        "patient_nbr": first["patient_nbr"].to_numpy(),
        "cluster": labels_all,
        "segment": [names[int(c)] for c in labels_all],
        "readmitted": first["readmitted"].to_numpy(),
    }).to_csv(ROOT / "reports" / "patient_segments.csv", index=False)
    plots.plot_pca_clusters(Z_all, labels_all, title=f"Segments K-Means (k={k_best})")
    plot_cols = ["time_in_hospital", "num_lab_procedures", "num_medications",
                 "number_inpatient", "number_diagnoses", "age_midpoint",
                 "total_prior_visits", "readmit_30"]
    plots.plot_cluster_profiles(prof[plot_cols])

    cah_idx = rng.choice(len(Z_all), size=min(CAH_SAMPLE, len(Z_all)), replace=False)
    link, cah_labels = cah(Z_all[cah_idx], n_clusters=k_best)
    cah_all = assign_by_centroid(Z_all[cah_idx], cah_labels, Z_all)
    cah_prof = cluster_profile(first, cah_all)
    pd.DataFrame({
        "patient_nbr": first["patient_nbr"].to_numpy(),
        "cah_cluster": cah_all,
    }).to_csv(ROOT / "reports" / "patient_segments_cah.csv", index=False)
    plots.plot_dendrogram(link, len(cah_idx), k_best)

    db_scan = dbscan_scan(Z_all[sample_idx][:, :5])
    db_scan.to_csv(ROOT / "reports" / "dbscan_scan.csv", index=False)

    metrics["clustering"] = {
        "k_selected": k_best,
        "kmeans_scan": scan,
        "kmeans": {
            "n_patients": int(len(first)),
            "profiles": prof.reset_index().to_dict(orient="records"),
            "names": {str(k): v for k, v in names.items()},
        },
        "cah": {"n_clusters": k_best, "sample": int(len(cah_idx)),
                "profiles": cah_prof.reset_index().to_dict(orient="records")},
        "dbscan": db_scan.to_dict(orient="records"),
    }

    # ---------------------------------------------------------------- 7. Similarité
    log("Patients similaires (KNN) et équité", t0)
    sim = fit_similarity(train, k=10)
    sim_metrics = evaluate_similarity(sim, test)
    metrics["similarity"] = sim_metrics

    sim_sample = test.sample(3000, random_state=SEED) if len(test) > 3000 else test

    Zq = sim["pca"].transform(
        sim["preprocessor"].transform(sim_sample[SIM_NUM + SIM_CAT])
    )
    dist, idx = sim["nn"].kneighbors(Zq)
    y_sim = sim_sample["readmitted_binary"].to_numpy()
    w = 1.0 / (dist + 1e-3)
    risk = (sim["meta"]["readmitted_binary"].to_numpy()[idx] * w).sum(axis=1) / w.sum(axis=1)
    pd.DataFrame({
        "y_true": y_sim, "neighbor_risk": np.round(risk, 4),
        "mean_distance": np.round(dist.mean(axis=1), 4),
    }).to_parquet(preds_dir / "similarity_test.parquet", index=False)
    plots.plot_neighbor_risk(y_sim, risk, sim["k"])
    plots.plot_similarity_shift({
        "non réadmis": float(dist[y_sim == 0].mean()),
        "réadmis <30j": float(dist[y_sim == 1].mean()) if (y_sim == 1).any() else 0.0,
    })

    # ---------------------------------------------------------------- 8. Équité
    y_pred_best = (test_out[best_name]["test_scores"] >= best["threshold"]).astype(int)
    groups = test[["gender", "race", "age", "payer_code"]].reset_index(drop=True)
    fair = fairness_table(y_test.to_numpy(), y_pred_best,
                          test_out[best_name]["test_scores"], groups)
    fair.to_csv(ROOT / "reports" / "fairness.csv", index=False)
    robust = fair[fair["n"] >= 300]
    metrics["fairness"] = {
        "model": best_name,
        "table": fair.to_dict(orient="records"),
        "min_group_size_for_gap": 300,
        "max_recall_gap": {
            attr: round(float(g["recall"].max() - g["recall"].min()), 4)
            for attr, g in robust.groupby("attribute")
        },
        "max_recall_gap_all_groups": {
            attr: round(float(g["recall"].max() - g["recall"].min()), 4)
            for attr, g in fair.groupby("attribute")
        },
    }
    for attr in ["gender", "race"]:
        if (fair["attribute"] == attr).sum() > 1:
            plots.plot_fairness_bars(fair, attr)

    # ---------------------------------------------------------------- 9. Artefacts
    log("Sauvegarde des artefacts", t0)
    joblib.dump(prep, MODELS / "preprocessor.joblib")
    joblib.dump(fit_out["pca"], MODELS / "pca30.joblib")
    joblib.dump(best["model"], MODELS / "binary_model.joblib")
    joblib.dump({"name": best_name, "threshold": best["threshold"],
                 "features": list(X_train.columns)}, MODELS / "binary_meta.joblib")
    joblib.dump(prep_reg, MODELS / "preprocessor_reg.joblib")
    joblib.dump(reg[best_reg]["model"], MODELS / "regression_model.joblib")
    joblib.dump(multi[best_multi]["model"], MODELS / "multiclass_model.joblib")
    joblib.dump(clust_prep, MODELS / "cluster_preprocessor.joblib")
    joblib.dump(cluster_pca, MODELS / "cluster_pca10.joblib")
    joblib.dump(km, MODELS / "cluster_kmeans.joblib")
    joblib.dump({"k": k_best, "names": {str(k): v for k, v in names.items()},
                 "profile": prof.reset_index().to_dict(orient="records")},
                MODELS / "cluster_meta.joblib")
    joblib.dump(sim, MODELS / "similarity.joblib")

    with open(ROOT / "reports" / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False, default=_json)

    log("Terminé", t0)
    print("\n=== RÉSUMÉ ===")
    print(comparison.to_string(index=False))
    print(f"\nRégression retenue : {best_reg} -> {reg_test[best_reg]}")
    print(f"Multiclasse retenue : {best_multi} -> f1_macro={multi_test[best_multi]['f1_macro']}")
    print(f"Segments : k={k_best}, {len(prof)} clusters")
    print(f"Similarité : AUC voisinage = {sim_metrics['auc_neighbors']}")
    print(f"Équité : écarts de rappel = {metrics['fairness']['max_recall_gap']}")
    print(f"\nFigures : {len(list(FIGURES.glob('*.png')))} dans reports/figures")


if __name__ == "__main__":
    main()
