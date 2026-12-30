"""Démo Streamlit — réadmission < 30 jours (Projet 5).

Lancement (depuis le dossier projet) :
    .venv/Scripts/streamlit run app/streamlit_app.py
"""

from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
PROCESSED = ROOT / "data" / "processed"

st.set_page_config(page_title="Réadmission diabétique < 30 j", layout="wide")


@st.cache_resource
def load_artifacts():
    names = {
        "prep": "preprocessor.joblib",
        "model": "binary_model.joblib",
        "meta": "binary_meta.joblib",
        "pca": "pca30.joblib",
        "sim": "similarity.joblib",
        "cprep": "cluster_preprocessor.joblib",
        "cpca": "cluster_pca10.joblib",
        "km": "cluster_kmeans.joblib",
        "cmeta": "cluster_meta.joblib",
    }
    return {k: joblib.load(MODELS / v) for k, v in names.items()}


@st.cache_data
def load_test() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "test.parquet")


@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / name)


def score_patient(art: dict, row: pd.DataFrame) -> float:
    Xt = art["prep"].transform(row[art["meta"]["features"]])
    model = art["model"]
    if art["meta"]["name"].startswith("KNN"):
        Xt = art["pca"].transform(Xt)
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(Xt)[:, 1][0])
    return float(model.decision_function(Xt)[0])


def contributions(art: dict, row: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    model = art["model"]
    if not hasattr(model, "coef_"):
        return pd.DataFrame()
    Xt = art["prep"].transform(row[art["meta"]["features"]])[0]
    names = np.asarray(art["prep"].get_feature_names_out())
    values = np.ravel(model.coef_) * Xt
    order = np.argsort(np.abs(values))[::-1][:top]
    return pd.DataFrame({"variable": names[order], "contribution": values[order]})


def main() -> None:
    st.title("Réadmission hospitalière < 30 jours — patients diabétiques")
    st.caption(
        "Projet 5 — Machine Learning Avancé (ESPRIM 4DS2) · données UCI 296 "
        "(130 hôpitaux américains, 1999-2008) · modèle entraîné sur un split par patient."
    )

    if not any(MODELS.glob("*.joblib")):
        st.error("Artefacts absents. Lance d'abord : `python -m src.run_pipeline`")
        st.stop()

    art = load_artifacts()
    test = load_test()
    meta = art["meta"]
    is_proba = hasattr(art["model"], "predict_proba")
    st.sidebar.header("Dossier patient")
    st.sidebar.caption(f"Modèle : **{meta['name']}** · seuil = {meta['threshold']:.3f}")

    # Patient identifiers are pseudonymous in the UCI data: there are no names.
    # Resolve a typed ID against the entire test set instead of showing a huge list.
    default_id = str(int(test.iloc[0]["patient_nbr"]))
    patient_id = st.sidebar.text_input(
        "Rechercher par identifiant patient",
        value=st.session_state.get("carepulse_patient_id", default_id),
        placeholder="Saisir l’identifiant, ex. 42665283",
        help="Les données du projet ne contiennent pas les noms. Saisissez l’identifiant patient pour accéder directement à ses séjours.",
        key="carepulse_patient_id_input",
    ).strip()
    matches = test.index[test["patient_nbr"].astype("Int64").astype(str).eq(patient_id)]
    if len(matches) == 0:
        st.sidebar.info("Saisissez un identifiant patient présent dans le jeu de test.")
        st.stop()
    if len(matches) == 1:
        idx = matches[0]
    else:
        st.sidebar.caption(f"{len(matches)} séjours trouvés pour cet identifiant.")
        idx = st.sidebar.selectbox(
            "Séjour correspondant",
            matches,
            format_func=lambda i: (
                f"{test.loc[i, 'age']} ans · {test.loc[i, 'time_in_hospital']} jours · "
                f"{test.loc[i, 'gender']} · {test.loc[i, 'readmitted']}"
            ),
            key="carepulse_matching_stay",
        )
    base = test.loc[[idx]].copy()

    st.sidebar.subheader("Modifier les variables clés")
    row = base.copy()
    row["age_midpoint"] = st.sidebar.slider("Âge (milieu de tranche)", 5, 95, int(base["age_midpoint"].iloc[0]), 5)
    row["time_in_hospital"] = st.sidebar.slider("Durée du séjour (jours)", 1, 14, int(base["time_in_hospital"].iloc[0]))
    row["num_medications"] = st.sidebar.slider("Nombre de médicaments", 1, 81, int(base["num_medications"].iloc[0]))
    row["number_inpatient"] = st.sidebar.slider("Hospitalisations antérieures", 0, 21, int(base["number_inpatient"].iloc[0]))
    row["number_emergency"] = st.sidebar.slider("Passages aux urgences", 0, 76, int(base["number_emergency"].iloc[0]))
    row["meds_per_day"] = row["num_medications"] / row["time_in_hospital"]
    row["labs_per_day"] = row["num_lab_procedures"] / row["time_in_hospital"]
    insulin_opts = ["No", "Steady", "Up", "Down"]
    row["insulin"] = st.sidebar.selectbox(
        "Insuline", insulin_opts, index=insulin_opts.index(str(base["insulin"].iloc[0]))
        if str(base["insulin"].iloc[0]) in insulin_opts else 0,
    )
    a1c_opts = ["Not measured", "Norm", ">7", ">8"]
    cur_a1c = base["A1Cresult"].iloc[0]
    cur_a1c = "Not measured" if pd.isna(cur_a1c) else str(cur_a1c)
    row["A1Cresult"] = st.sidebar.selectbox(
        "HbA1c", a1c_opts, index=a1c_opts.index(cur_a1c) if cur_a1c in a1c_opts else 0
    )

    tabs = st.tabs(["Risque de réadmission", "Patients similaires", "Segment", "Équité"])

    # ---------------------------------------------------------------- Risque
    with tabs[0]:
        score = score_patient(art, row)
        decision = score >= meta["threshold"]
        c1, c2, c3, c4 = st.columns(4)
        label = "Score de risque"
        c1.metric(label, f"{score:.1%}" if is_proba else f"{score:.3f}")
        c2.metric("Seuil de décision", f"{meta['threshold']:.3f}")
        c3.metric("Décision", "À RISQUE" if decision else "Non prioritaire")
        c4.metric("Classe réelle", str(base["readmitted"].iloc[0]))

        if is_proba:
            st.progress(min(max(score, 0.0), 1.0))
            st.caption("Risque relatif : sur ce jeu, le score surestime la fréquence observée "
                       "(voir la courbe de calibration du rapport). Ne pas le lire comme un "
                       "pourcentage absolu.")
        else:
            st.info("Ce modèle est un SVM : le score est une marge, comparable au seuil, "
                    "mais ce n'est pas une probabilité calibrée.")
        if decision:
            st.warning("Ce séjour est classé **à risque de réadmission < 30 jours** : "
                       "renforcement du suivi (éducation thérapeutique, appel à J+7, "
                       "contrôle HbA1c) recommandé.")
        else:
            st.success("Ce séjour n'est pas prioritaire selon le modèle. "
                       "La décision reste un appui, pas un verdict.")

        contrib = contributions(art, row)
        if not contrib.empty:
            st.subheader("Facteurs qui poussent le score")
            fig, ax = plt.subplots(figsize=(8, 4))
            colors = ["#c0392b" if v > 0 else "#27ae60" for v in contrib["contribution"]]
            ax.barh(contrib["variable"][::-1], contrib["contribution"][::-1], color=colors[::-1])
            ax.axvline(0, color="k", lw=0.8)
            ax.set_xlabel("contribution = coefficient × valeur standardisée")
            fig.tight_layout()
            st.pyplot(fig)
        else:
            st.caption("Contributions individuelles non disponibles pour ce type de modèle.")

        st.caption(f"Valeur réelle du séjour sélectionné : readmitted = {base['readmitted'].iloc[0]}. "
                   "Modifie les curseurs pour voir la sensibilité du score.")

    # ---------------------------------------------------------------- Similarité
    with tabs[1]:
        k = st.slider("Nombre de voisins", 3, 25, 10)
        from src.similarity import SIM_CAT, SIM_NUM, query_similar

        neighbors = query_similar(art["sim"], row, k=k)[0]
        w = 1.0 / (neighbors["distance"].to_numpy() + 1e-3)
        risk = float((neighbors["readmitted_binary"].to_numpy() * w).sum() / w.sum())
        c1, c2, c3 = st.columns(3)
        c1.metric(f"Risque du voisinage (k={k})", f"{risk:.0%}")
        c2.metric("Réadmis <30 j parmi les voisins", int(neighbors["readmitted_binary"].sum()))
        c3.metric("Distance moyenne", f"{neighbors['distance'].mean():.2f}")
        st.dataframe(
            neighbors[["patient_nbr", "age", "gender", "race", "diag_1_chapter",
                       "time_in_hospital", "readmitted", "distance"]],
            use_container_width=True, hide_index=True,
        )
        st.caption("Les voisins proviennent uniquement du jeu d'entraînement : "
                   "aucun patient du test ne fuit dans le voisinage.")

    # ---------------------------------------------------------------- Segment
    with tabs[2]:
        Z = art["cpca"].transform(art["cprep"].transform(row[art["meta"]["features"]]))
        cluster = int(art["km"].predict(Z)[0])
        cmeta = art["cmeta"]
        st.subheader(f"Segment prédit : {cmeta['names'].get(str(cluster), f'C{cluster}')}")
        prof = pd.DataFrame(cmeta["profile"]).set_index("cluster")
        st.dataframe(prof.round(2), use_container_width=True)
        st.caption(f"Segmentation K-Means (k={cmeta['k']}) sur les variables cliniques et "
                   "d'utilisation des soins, un patient = son premier séjour.")

    # ---------------------------------------------------------------- Équité
    with tabs[3]:
        fair = load_csv("fairness.csv")
        st.subheader("Performance par sous-groupe (jeu de test)")
        attr = st.selectbox("Attribut", sorted(fair["attribute"].unique()))
        sub = fair[fair["attribute"] == attr]
        st.dataframe(sub.drop(columns=["attribute"]), use_container_width=True, hide_index=True)
        chart = sub.set_index("group")[["recall", "precision"]]
        st.bar_chart(chart)
        st.caption("Intervalles de confiance du rappel estimés par bootstrap (500 rééchantillonnages). "
                   "Un écart de rappel important entre groupes signale un risque d'iniquité.")

    st.divider()
    st.caption("Outil pédagogique. Ne remplace pas une décision médicale.")


if __name__ == "__main__":
    main()
