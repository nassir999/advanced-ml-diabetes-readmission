# Projet 5 — Réadmission hospitalière des patients diabétiques

Projet **Advanced Machine Learning** (ESPRIM 4DS2), méthodologie **CRISP-DM**.

Jeu de données : **Diabetes 130-US hospitals for years 1999-2008** (UCI, id 296) —
130 hôpitaux américains, séjours de patients diabétiques.

## Problématique

> À la sortie d'hospitalisation, quels patients ont une probabilité élevée d'être réadmis
> en moins de 30 jours, et quels profils de patients se dégagent de l'historique ?

La priorité est le **rappel** de la classe à risque (rater un patient coûte plus cher
qu'un appel de suivi inutile), et l'unité d'analyse est le **patient**, pas le séjour.

## Volets traités

| Volet | Contenu | Où |
|---|---|---|
| **A — Supervisé** | Classification binaire `<30 j` vs reste + multiclasse 3 classes ; régression de `time_in_hospital` | `notebooks/03`, `notebooks/06` |
| **B — Non supervisé** | K-Means, CAH (Ward), DBSCAN + ACP ; profils de patients | `notebooks/04` |
| **C — Approfondissement** | Patients similaires (KNN) + analyse d'équité (sexe, âge, origine) | `notebooks/05` |

## Données et pièges

| Indicateur | Valeur |
|---|---|
| Séjours bruts | 101 766 |
| Colonnes | 50 |
| Patients uniques | 71 518 |
| Patients avec > 1 séjour | 16 773 (max 40 séjours) |
| `NO` / `>30` / `<30` | 54 864 / 35 545 / **11 357** (11,16 %) |
| Séjours après nettoyage | 99 340 (69 987 patients) |
| `weight` manquant | 96,9 % → colonne supprimée |
| Colonnes constantes | `examide`, `citoglipton` |

Trois pièges structurels, traités dans `src/data.py` :

1. **Manquants codés `?`** — toute lecture sans `na_values="?"` est fausse.
2. **Séjours non réobservables** — sorties décès/hospice (2 423 lignes) retirées.
3. **Patients multi-séjours** — split 60/20/20 **groupé par `patient_nbr`**, chevauchement
   vérifié à 0 (sinon fuite de données et scores artificiels).

## Installation

```bash
cd "C:/Users/gigabyte/Desktop/esprim/2 eme cycle/MACHINE LEARNING AVANCÉ/projet"
python -m venv .venv
.venv/Scripts/activate
pip install -r requirements.txt
```

Le dataset est déjà dans `data/raw/diabetes/`. Sinon :

```bash
curl -L -o data/raw/diabetes/uci296.zip \
  "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
python -c "import zipfile; zipfile.ZipFile('data/raw/diabetes/uci296.zip').extractall('data/raw/diabetes')"
```

## Reproduction en une commande

```bash
python -m src.run_pipeline
```

Génère : `data/processed/{train,val,test}.parquet`, les modèles `models/*.joblib`,
les figures `reports/figures/*.png`, les tables `reports/*.csv`, les scores de test
`reports/preds/*.parquet` et le fichier `reports/metrics.json`.

Autres points d'entrée :

```bash
python -m src.data                  # audit des données + contrôle du split
jupyter lab                         # notebooks 01 → 06 (kernel « Python (projet ML) »)
streamlit run app/streamlit_app.py  # démonstration interactive
python tools/smoke_test.py          # vérifie artefacts, figures, app et métriques
python tools/build_report.py        # régénère le rapport DOCX (25 pages)
python tools/build_slides.py        # régénère la soutenance PPTX (16 diapositives)
```

## Notebooks

1. `01_data_understanding.ipynb` — audit, pièges, exploration, preuve du zéro fuite
2. `02_data_preparation.ipynb` — variables, préprocesseur, équilibre des classes
3. `03_supervised_binary.ipynb` — six modèles, seuil, courbes, interprétation
4. `04_unsupervised.ipynb` — K-Means, CAH, DBSCAN, profils de patients
5. `05_similarity_fairness.ipynb` — patients similaires et équité (bootstrap)
6. `06_evaluation_deployment.ipynb` — multiclasse, régression, coûts, limites, fiche modèle

Every notebook starts with an **Open in Colab** badge. The badge opens the notebook
from this repository's `main` branch. Run the first setup cell once, then run the
remaining cells from top to bottom. On a fresh Colab runtime it clones the project,
installs the needed packages, downloads the UCI data, and generates missing project
artifacts. The same setup cell also downloads the data and builds missing artifacts
when you run a fresh local copy, so a new clone works without manual steps.

## Structure

```
projet/
├─ data/raw/diabetes/       données brutes (jamais modifiées)
├─ data/processed/          parquet générés par le pipeline
├─ src/
│  ├─ config.py             chemins, seed, seuils
│  ├─ data.py               chargement, nettoyage, split par patient
│  ├─ features.py           variables + préprocesseurs (classification, régression)
│  ├─ models.py             modèles supervisés + tuning
│  ├─ clustering.py         K-Means, CAH, DBSCAN, profils
│  ├─ similarity.py         patients similaires (KNN)
│  ├─ evaluation.py         métriques, bootstrap, équité
│  ├─ plots.py              figures du rapport
│  └─ run_pipeline.py       pipeline complet
├─ notebooks/               01 → 06 (exécutés)
├─ app/streamlit_app.py     démonstration 4 onglets
├─ models/                  artefacts joblib
├─ reports/                 figures, tables, métriques, rapport, soutenance
├─ tools/                   générateurs (rapport, slides, notebooks) + smoke test
└─ docs/                    roadmap, guide projet
```

## Résultats clés

<!-- RESULTS -->
### Dépistage de la réadmission < 30 jours

- Modèle retenu (PR-AUC de validation) : **HistGradientBoosting**
- ROC-AUC test : **0.674** · PR-AUC test : **0.233** (hasard ≈ 0.12)
- Rappel < 30 j : **0.599** · Précision : **0.176** · F1 : **0.273** au seuil **0.484**
- 39.1 % des séjours signalés (1,377 vrais positifs, 6,427 faux positifs, 921 faux négatifs)
- Chevauchement de patients train/test : **0**

### Autres volets

- Multiclasse 3 classes (HistGradientBoosting) : exactitude 0.506, F1 macro 0.448
- Régression de la durée (HistGradientBoosting) : RMSE 2.20 j, R² 0.451
- Segmentation K-Means : k = 7, profils interprétables (`reports/cluster_profiles.csv`)
- Patients similaires : ROC-AUC du voisinage 0.540, cohérence diagnostique 27 %
- Équité : écarts maximaux de rappel — age 0.234, gender 0.070, payer_code 0.299, race 0.169

Toutes les valeurs proviennent de `reports/metrics.json` (régénérable par `python -m src.run_pipeline`).
<!-- /RESULTS -->

## Équipe

| Membre | Rôle | Périmètre |
|---|---|---|
| M1 | Data Steward + rapport | notebooks 01-02, rapport, relecture |
| M2 | Supervised lead | notebook 03, modèles, tuning |
| M3 | Unsupervised + déploiement | notebook 04, application Streamlit |
| M4 | Similarité + équité + évaluation | notebook 05, métriques, notebook 06 |

Détail : `docs/01_GUIDE_PROJET.md` · Roadmap d'apprentissage : `docs/00_ROADMAP.md`.

## Documents livrés

- `reports/RAPPORT_PROJET5.docx` — rapport complet (27 figures, tableaux intégrés)
- `reports/SOUTENANCE_PROJET5.pptx` — présentation (16 diapositives, notes de l'orateur)
- `reports/GUIDE_COMPLET_PROJET5.docx` — guide de démonstration, explication de A à Z
  et 60 questions de jury
- `reports/metrics.json` — toutes les métriques, vérifiables

## Déclaration d'utilisation de l'IA

L'IA générative a été utilisée pour la rédaction initiale du code et la mise en forme.
Toutes les décisions méthodologiques ont été relues, exécutées et validées par le groupe ;
aucune métrique n'est inventée (tout provient de `reports/metrics.json`). Voir l'annexe B
du rapport.

## Références

- Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates*.
  BioMed Research International.
- UCI Machine Learning Repository (2014). *Diabetes 130-US hospitals for years 1999-2008*.
- Wirth, R. & Hipp, J. (2000). *CRISP-DM: Towards a standard process model for data mining*.
- James, G. et al. (2021). *An Introduction to Statistical Learning*, 2ᵉ éd.
