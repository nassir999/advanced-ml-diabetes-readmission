# Ultimate Project Guide — Projet 5 (Santé), 7 jours, 4 personnes

**Sujet officiel :** Projet 5 — *Santé : réadmission hospitalière des patients diabétiques et profils de patients*
**Dataset :** Diabetes 130-US hospitals for years 1999–2008 (UCI 296)
**Échéance :** 7 jours · **Équipe :** 4 · **Note :** 50 % du module
**Livrables :** 6 notebooks exécutables · rapport 15–25 pages · dépôt Git + README + requirements.txt · modèles `joblib` · démo Streamlit · soutenance 15 min + 5 min Q&R

> Roadmap d'apprentissage long terme : `00_ROADMAP.md`. Ce fichier est le guide opérationnel du projet.

---

## 0. TL;DR — les 10 décisions verrouillées

| # | Décision | Valeur |
|---|---|---|
| 1 | Périmètre | Séjours de patients diabétiques, 130 hôpitaux US, 1999–2008 |
| 2 | Nettoyage | `?` → NaN ; suppression décès/hospice ; `weight` supprimé ; colonnes constantes supprimées |
| 3 | Split | **60/20/20 groupé par `patient_nbr`** (aucun patient dans deux ensembles) |
| 4 | Cible principale | `readmitted == "<30"` (11,3 %) — priorité au **rappel** |
| 5 | Cible secondaire | 3 classes (`NO`, `>30`, `<30`) + régression de `time_in_hospital` |
| 6 | Modèles A | Dummy, Régression logistique, **LinearSVC** (SVM), KNN, HistGradientBoosting |
| 7 | Modèles B | K-Means, CAH (Ward), DBSCAN + ACP |
| 8 | Volet C | **Patients similaires (KNN) + analyse d'équité** (sexe, âge, origine) |
| 9 | Déploiement | Pipeline `joblib` + Streamlit (risque, patients similaires, segments, équité) |
| 10 | Langue | Rapport et soutenance en **français** |

**Règle absolue :** toute statistique (moyennes, encodages, seuils) est calculée **sur le train uniquement**. Le test ne sert qu'une fois, à la fin.

---

## 1. Pourquoi ce sujet est le bon

C'est le **projet 5 du catalogue officiel** (`Cahier des charges`, section 3). Il est explicitement prévu pour :
- une classification de la réadmission avec **priorité au rappel** de la classe à risque ;
- une régression de la durée de séjour (AA4) ;
- une segmentation clinique des patients (AA6) ;
- un **volet C remplacé par un approfondissement** : « système de patients similaires par KNN et analyse d'équité » — c'est écrit dans la fiche du projet. Aucun risque de hors-sujet.

Contexte métier : aux États-Unis, le *Hospital Readmissions Reduction Program* pénalise financièrement les hôpitaux dont les patients reviennent trop vite. Un modèle qui **rate** une réadmission coûte plus cher qu'une fausse alerte : d'où le choix du rappel.

---

## 2. Le barème décodé (20 points)

| Critère | Pts | Preuve attendue | Où | Owner |
|---|---|---|---|---|
| Business & Data Understanding | 3 | Contexte, problématique, objectifs SMART, critères, risques, éthique + EDA 8 figures | Rapport §1–3, notebook 01 | M1 |
| Data Preparation | 3 | `?` traités, décès/hospice exclus, diag regroupés, split par patient, pipeline sans fuite | Rapport §4, notebook 02 | M2 (M1 relit) |
| Volet A — Supervisé | 4 | 3 classifieurs + régression ; matrice de confusion, P/R/F1, ROC/AUC, **PR-AUC**, MAE/RMSE/R² ; seuil justifié | Rapport §5–6, notebook 03 | M2 + M1 |
| Volet B — Non supervisé | 3 | K-Means + CAH + DBSCAN ; coude, silhouette, dendrogramme, eps/min_samples ; ACP ; profils cliniques nommés | Rapport §7, notebook 04 | M3 |
| Volet C — Approfondissement | 3 | Patients similaires (KNN) évalués + analyse d'équité par sexe/âge/origine + discussion | Rapport §8–9, notebook 05 | M4 |
| Evaluation & Deployment | 2 | Validation croisée groupée, analyse d'erreurs, over/underfitting, `joblib`, Streamlit | Rapport §10–11, notebook 06, app/ | M3 + M4 |
| Rapport, soutenance, code | 2 | 15–25 pages, slides, démo, Git propre, reproductibilité | Tout | M1 + tous |

---

## 3. Architecture du dépôt

```
projet/
├─ README.md
├─ requirements.txt
├─ .gitignore
├─ data/
│  ├─ raw/diabetes/           # diabetic_data.csv, IDS_mapping.csv (jamais modifiés)
│  └─ processed/              # *.parquet générés par le pipeline
├─ notebooks/
│  ├─ 01_data_understanding.ipynb
│  ├─ 02_data_preparation.ipynb
│  ├─ 03_supervised_binary.ipynb
│  ├─ 04_unsupervised.ipynb
│  ├─ 05_similarity_fairness.ipynb
│  └─ 06_evaluation_deployment.ipynb
├─ src/
│  ├─ config.py               # chemins, SEED=42, seuils, colonnes exclues
│  ├─ data.py                 # chargement + nettoyage + split par patient
│  ├─ features.py             # features sans fuite
│  ├─ models.py               # entraînement + tuning
│  ├─ similarity.py           # patients similaires (KNN)
│  ├─ clustering.py           # K-Means, CAH, DBSCAN
│  ├─ plots.py                # figures du rapport
│  ├─ evaluation.py           # métriques + équité
│  └─ run_pipeline.py         # pipeline complet reproductible
├─ tools/                     # générateurs rapport / slides / notebooks / tests
├─ app/streamlit_app.py
├─ models/                    # *.joblib
├─ reports/
│  ├─ figures/                # PNG 300 dpi numérotés
│  └─ rapport.pdf
└─ docs/
```

### Git
- `main` = version qui tourne. Une branche par notebook : `feat/03-supervised`.
- Avant merge : `Restart & Run All` sans erreur.
- Commits en anglais, impératif : `add patient-level split and cleaning`.
- Tag final : `v1.0-submission`.
- `SEED = 42` partout.

---

## 4. Plan jour par jour

Hypothèse : 7–8 h/jour/personne. Créneaux théorie : 60–90 min max, à 1,5×.

### Jour 0 — aujourd'hui (2–3 h)

| Qui | Tâche | Livrable |
|---|---|---|
| Tous | Lire ce guide + le cahier des charges (barème) | Décisions §0 validées |
| M1 | Repo, `.gitignore`, README, structure, commit initial | `git log` avec 1 commit |
| M2 | `python -m src.data` : audit + split, vérifier 0 chevauchement | Sortie console archivée |
| M3 | Lire la fiche projet 5 + le README dataset | 5 lignes de contexte |
| M4 | Vérifier l'environnement (imports) + tester Streamlit vide | `streamlit run` OK |

**DoD J0 :** `python -m src.data` affiche 101 766 séjours, 11,16 % de `<30`, et 0 patient partagé entre splits.

---

### Jour 1 — Data Understanding + prototypes

**Théorie (tous, 75 min) :** CRISP-DM (15 min) + EDA (1 h).
- https://www.youtube.com/watch?v=0kEWGCIQSPk
- https://www.youtube.com/watch?v=Liv6eeb1VfE

| Créneau | M1 — EDA | M2 — Prep | M3 — Non supervisé | M4 — Similarité |
|---|---|---|---|---|
| 09:00–12:30 | **Notebook 01** : cible, manquants, patients, âge, race, durée, diagnostics ; 8 figures | Notebook 02 : nettoyage, règles d'exclusion, regroupement CIM-9, split | StatQuest K-Means + PCA (~40 min), drill sur Iris | Étude du KNN + distance ; prototype « 10 patients similaires » sur 5 features |
| 14:00–17:30 | Fin notebook 01 + interprétations | Pipeline de features + parquet train/val/test | K-Means sur features patients, coude + silhouette | Prototype similarité + taux de réadmission des voisins |
| 17:30–18:30 | Sync : 3 observations chiffrées chacun | | | |

**DoD J1 :** notebook 01 exécuté ; parquet sauvegardé ; prototype similarité qui retourne 10 patients.

---

### Jour 2 — Volet A (classification) + Volet B (K-Means)

| Créneau | M1 | M2 | M3 | M4 |
|---|---|---|---|---|
| 09:00–10:00 | Réviser précision/rappel/F1/PR-AUC (StatQuest) | Idem | Réviser silhouette + ACP | Réviser AUC / PR-AUC |
| 10:00–13:00 | Revue notebook 02 + baseline régression (moyenne) | **Notebook 03** : Dummy, logreg, KNN (sur ACP) ; GroupKFold | **Notebook 04** : K-Means k=2..10, coude, silhouette, ACP, profils | Similarité : choix des features, normalisation, top-10 |
| 14:00–17:30 | Features : antécédents, médication, diagnostics | LinearSVC + HistGB ; tuning ; seuil orienté rappel | CAH Ward (échantillon 5 000) + dendrogramme ; ARI | Évaluation : taux de réadmission des voisins → AUC |
| 17:30–18:30 | **Tableau de résultats v1** | | | |

**DoD J2 :** 3 classifieurs + matrice de confusion ; K-Means et CAH avec k choisi ; AUC « voisins » calculée.

---

### Jour 3 — Volet A (fin) + Volet B (fin) + équité

| Créneau | M1 | M2 | M3 | M4 |
|---|---|---|---|---|
| 09:00–13:00 | Régression : Ridge, RF, HistGB ; MAE/RMSE/R² ; résidus | Tuning final, analyse d'erreurs (faux négatifs), calibration | DBSCAN : k-distance, eps, min_samples, bruit ; comparaison | Équité : métriques par sexe, race, âge ; IC bootstrap |
| 14:00–17:30 | Rédaction §5 (régression) | Rédaction §4 (classification) + figures | Profilage : nommer 4–5 segments | Discussion des gaps + mitigation (seuils par groupe) |
| 17:30–18:30 | **Gel des résultats** | | | |

**DoD J3 :** Volets A et B terminés ; tableau d'équité produit ; plus aucun chiffre ne change.

---

### Jour 4 — Déploiement + figures + revue croisée

| Créneau | M1 | M2 | M3 | M4 |
|---|---|---|---|---|
| 09:00–13:00 | Figures finales 300 dpi + légendes | Modèle final : refit train+val, test unique | `joblib` : pipeline + kmeans + pca ; app onglets 1–2 | Notebook 05 finalisé + figures équité |
| 14:00–17:30 | Squelette du rapport | Courbes d'apprentissage (over/underfitting) | App onglets 3–4 + test avec 3 patients fictifs | Tableau de synthèse Volet C |
| 17:30–18:30 | **Revue croisée** M1↔M4, M2↔M3 | | | |

**DoD J4 :** tous les notebooks exécutables ; app répond ; résultats figés.

---

### Jour 5 — Rapport (journée entière)

| Créneau | Qui | Sections |
|---|---|---|
| 09:00–12:00 | Tous | Chacun rédige ses sections (§7) — objectif 60 % |
| 14:00–17:00 | Tous | Fin + insertion figures/tableaux |
| 17:00–18:30 | M1 | Intégration, sommaire, cohérence des chiffres |

**DoD J5 :** rapport PDF complet, 15–25 pages, chaque figure commentée.

---

### Jour 6 — Slides + répétition 1

| Créneau | Qui | Tâche |
|---|---|---|
| 09:00–12:00 | M1 + M2 | Slides 1–7 (contexte, données, Volet A) |
| 09:00–12:00 | M3 + M4 | Slides 8–14 (Volets B, C, démo, limites) |
| 14:00–16:00 | Tous | Répétition chronométrée (15 min) |
| 16:00–18:00 | Tous | Corrections, README, requirements gelés |

**DoD J6 :** soutenance blanche ≤ 16 min, démo sans bug.

---

### Jour 7 — Buffer + soutenance

- Matin : répétition 2, questions du jury, checklist (§10).
- Après-midi : marge, export PDF, tag Git `v1.0-submission`.
- **Ne rien coder de nouveau le jour J.**

---

## 5. Spécification des notebooks

### 01 — Data Understanding (M1)

**But :** décrire, auditer, comprendre. Aucune transformation définitive.

**Sections :**
1. Source, licence, contexte (130 hôpitaux, 1999–2008).
2. Dictionnaire des 50 variables (groupes : identifiants, démographie, séjour, diagnostics, médicaments, biologie, cible).
3. Dimensions : 101 766 × 50 ; 71 518 patients.
4. Qualité : `?` → NaN ; tableau des manquants ; doublons ; colonnes constantes ; `gender` invalide.
5. Cible : `NO` 54 864 / `>30` 35 545 / `<30` 11 357 (11,16 %).
6. Patients : 16 773 patients avec > 1 séjour (max 40) → **risque de fuite**.
7. Univarié : âge, durée de séjour (moyenne 4,40, médiane 4), nombre de médicaments, procédures, diagnostics.
8. Bivarié : taux de `<30` par âge, race, nombre d'hospitalisations antérieures, `A1Cresult`, `insulin`, durée.
9. Diagnostics : 716 codes CIM-9 → chapitres.
10. Synthèse : **5 observations chiffrées**.

**Figures (8) :** barplot cible · barplot des manquants (%) · histogramme durée de séjour · distribution séjours/patient (log) · taux `<30` par tranche d'âge · taux `<30` par race · taux `<30` selon `number_inpatient` · heatmap de corrélation des numériques.

**Chiffres à retrouver (ne pas copier sans vérifier) :** 101 766 · 50 · 71 518 · 16 773 · 54 864 / 35 545 / 11 357 · 11,16 % · `weight` 96,9 % manquant · `A1Cresult` 83,3 % · `diag_1` 716 codes · 2 colonnes constantes.

**Pièges :** conclure « pas de manquants » parce que Pandas ne voit pas les `?` ; oublier que `weight` est inutilisable ; ne pas repérer les séjours terminés par décès.

---

### 02 — Data Preparation (M2 lead, M1 review)

**But :** produire `train/val/test.parquet` + un pipeline de features **sans fuite**.

**Étapes :**
1. Lire avec `na_values="?"`.
2. Supprimer `gender == "Unknown/Invalid"` (3 lignes).
3. Supprimer les séjours `discharge_disposition_id ∈ {11,13,14,19,20,21}` (décès/hospice, 2 423 lignes) : la cible n'est pas observable.
4. Supprimer `weight` (96,9 % manquant), `examide`, `citoglipton` (constantes).
5. Remplacer les manquants de `race`, `payer_code`, `medical_specialty` par `"Unknown"`.
6. Regrouper `diag_1/2/3` en 9 chapitres CIM-9 + `Missing` (fonction `icd9_chapter`) :
   Diabetes (250), Circulatory (390–459, 785), Respiratory (460–519, 786), Digestive (520–579, 787), Injury (800–999, E), Musculoskeletal (710–739), Genitourinary (580–629, 788), Neoplasms (140–239), Other, Missing.
7. Features : `age_midpoint`, `total_prior_visits`, `meds_per_day`, `labs_per_day`, `readmitted_binary`.
8. Encodage : OneHot pour nominales (`race`, `gender`, `age`, `medical_specialty` groupée top 10 + Other, `diag_*_chapter`, médicaments) ; ordinal pour `A1Cresult` (`Not measured < Norm < >7 < >8`) et `max_glu_serum` (`Not measured < Norm < >200 < >300`) ; numériques standardisées.
9. **Split 60/20/20 groupé par `patient_nbr`** (`GroupShuffleSplit`), vérifier 0 chevauchement et des taux de `<30` comparables (11,32 / 11,45 / 11,53 %).
10. Sauvegarder `train.parquet`, `val.parquet`, `test.parquet` + le préprocesseur `joblib`.

**ACP (exploratoire) :** sur les numériques standardisés ; variance expliquée cumulée ; cercle des corrélations ; 2D colorée par classe. L'ACP sert à visualiser et au KNN, pas à gagner artificiellement en AUC.

**Preuves anti-fuite :**
- aucune ligne de val/test dans le `fit` du préprocesseur ;
- aucun patient partagé ;
- pas d'encodage cible (target encoding) sans validation croisée interne ;
- `readmitted` et `readmitted_binary` **exclues** des features.

**Pièges :** split aléatoire (fuite par patient) ; garder `encounter_id` comme feature ; imputer avec la moyenne globale incluant le test ; ordinaliser `race` (variable nominale).

---

### 03 — Supervised (M2 + M1)

**A1 — Classification binaire `<30` (priorité) :**
- Baselines : `DummyClassifier(strategy="prior")` → rappel 1, précision 0,113.
- Modèles : `LogisticRegression(class_weight="balanced", max_iter=2000)`, `LinearSVC(class_weight="balanced")`, `KNeighborsClassifier` (sur ACP ~20 composantes, k ∈ {15, 25, 45}), `HistGradientBoostingClassifier(class_weight="balanced")`, `RandomForestClassifier(class_weight="balanced")`.
- **SVM :** `LinearSVC` sur 60 000 lignes (le RBF `SVC` est en O(n²) → trop lent ; si tu veux le montrer, fais-le sur un échantillon de 10 000 et dis-le).
- Validation : `GroupKFold(n_splits=5, groups=patient_nbr)` ; scoring `average_precision` (PR-AUC) et `recall`.
- Seuil : régler sur la validation pour atteindre **rappel ≥ 0,60** en maximisant la précision ; tracer la courbe précision-rappel avec le point de fonctionnement.
- Test : une seule évaluation. Tableau : accuracy, précision, rappel, F1, ROC-AUC, **PR-AUC**, taux de prédits positifs.
- Figures : matrice de confusion, ROC, PR, calibration, coefficients/importances.

**A2 — Classification 3 classes :** `LogisticRegression`, `HistGradientBoosting`, `RandomForest` ; matrice 3×3, F1 macro/par classe, ROC-AUC OVR macro. Attendu : la classe `<30` reste la plus difficile ; le macro-F1 plafonne autour de 0,45–0,55.

**A3 — Régression `time_in_hospital` :**
- Baselines : moyenne (RMSE ≈ écart-type ≈ 2,99).
- Modèles : `Ridge`, `RandomForestRegressor`, `HistGradientBoostingRegressor`.
- Métriques : MAE, RMSE, R². Objectif de travail : RMSE ≤ 2,6, R² ≥ 0,20.
- Figures : prédit vs réel, résidus, résidus par classe de réadmission.

**Analyse d'erreurs :**
- Faux négatifs (réadmissions ratées) : âge, race, chapitre diagnostique, nombre d'hospitalisations antérieures.
- 3 exemples individuels commentés (anonymes).
- Coût métier : un FN coûte une réadmission évitable ; un FP coûte une intervention de suivi.

**Ordres de grandeur attendus :** ROC-AUC 0,64–0,70 ; PR-AUC 0,16–0,24 ; rappel 0,60–0,75 au seuil retenu ; précision 0,18–0,28. **Si AUC > 0,85, tu as une fuite** (patient partagé, cible dans les features, encodage global).

---

### 04 — Unsupervised (M3)

**Unité d'analyse : le patient**, pas le séjour. Prendre le **premier séjour** de chaque patient (tri par `encounter_id`) → 69 987 lignes. Sinon, les « gros consommateurs » pèsent 40 fois plus.

**Features (10–15) :** `age_midpoint`, `time_in_hospital`, `num_lab_procedures`, `num_procedures`, `num_medications`, `number_outpatient`, `number_emergency`, `number_inpatient`, `number_diagnoses`, `total_prior_visits`, `diabetesMed`, `insulin` (ordinal/one-hot), `A1Cresult`, chapitres diagnostiques principaux.

**K-Means :**
- standardiser ;
- k = 2..10, inertie (coude) + silhouette ;
- choisir k (attendu 4–5) avec **deux méthodes concordantes** ;
- ACP 2D pour visualiser (variance expliquée).

**CAH :**
- le dendrogramme sur 70 000 lignes est impossible en mémoire → **échantillon stratifié de 5 000 patients** pour le dendrogramme et la coupe ;
- `AgglomerativeClustering(n_clusters=k, linkage="ward")` sur l'échantillon, puis assignation des autres patients au centroïde le plus proche ;
- ARI avec K-Means pour vérifier la convergence des deux méthodes.

**DBSCAN :**
- sur ACP 5D, `min_samples` ≈ 2×dimension (ex. 50), `eps` estimé par le k-distance plot ;
- résultat attendu : 1 gros cluster + beaucoup de bruit. **C'est un résultat à expliquer** (densités hétérogènes, malédiction de la dimension), pas un échec à cacher.

**Métriques :** silhouette, Davies-Bouldin, Calinski-Harabasz, ARI K-Means/CAH, stabilité bootstrap (option).

**Profilage (obligatoire) :** pour chaque cluster — effectif, âge moyen, durée moyenne, antécédents d'hospitalisation, nombre de diagnostics, % de `<30`, top 3 chapitres diagnostiques, % sous insuline. **Nommer** chaque segment :
- « patients âgés polypathologiques à haut risque » ;
- « patients stables peu consommateurs » ;
- « jeunes avec antécédents d'hospitalisations » ;
- « post-chirurgicaux à séjour court » ;
- etc. (les noms doivent sortir des chiffres, pas être inventés).

**Figures :** coude, silhouette, dendrogramme tronqué, ACP 2D colorée, heatmap des profils.

**Pièges :** oublier de standardiser ; interpréter la position 2D comme une vérité ; inclure `readmitted` dans les features de clustering (ce serait une fuite conceptuelle) ; ne pas nommer les segments.

---

### 05 — Similarité + équité (M4)

**C1 — Patients similaires (KNN) :**
- Features : 12–15 variables standardisées (numériques + one-hot des catégories clés).
- `NearestNeighbors(n_neighbors=10, metric="euclidean")` **fitté sur le train uniquement**.
- Pour un patient requête : retourner les 10 plus proches, avec âge, durée, diagnostics, issue (`readmitted`).
- Score de risque « voisins » = moyenne des `readmitted_binary` des 10 voisins.
- **Évaluation :** sur les patients de test, calculer l'AUC de ce score contre la vraie issue. Comparer à l'AUC du modèle supervisé. Attendu : 0,58–0,66 (un peu moins bon qu'un modèle entraîné, mais explicable).
- **Précision clinique :** % de voisins partageant le même chapitre diagnostique principal (attendu > 50 %).
- **Utilité :** pour un clinicien, « ces 10 patients ressemblaient à Mme X ; 3 ont été réadmis sous 30 jours » est plus actionnable qu'un score abstrait.

**C2 — Analyse d'équité :**
- Sous-groupes : `gender` (F/H), `race` (Caucasian, AfricanAmerican, Hispanic, Other, Asian), `age` (5 tranches).
- Pour chaque groupe : n, prévalence, rappel, précision, F1, ROC-AUC, taux de prédits positifs.
- **Intervalles de confiance bootstrap** (1 000 rééchantillonnages) : sans IC, un écart de 0,05 sur 200 patients n'est pas interprétable.
- Mesurer l'écart maximal (max − min) entre groupes pour le rappel et le F1.
- Discuter : biais historiques du dataset (1999–2008, hôpitaux US), variable `race` manquante pour 2,2 %, groupes petits, risque de *proxy*.
- Mitigations à discuter (sans forcément les implémenter) : pondération par groupe, seuils spécifiques, suppression de `race` (attention : d'autres variables peuvent la proxifier), audit continu.

**C3 — Synthèse :** tableau « modèle vs voisins vs équité » et recommandation d'usage (aide à la décision, jamais décision automatique).

**Figures :** barres de rappel par groupe avec IC, ROC par race, heatmap des gaps, exemple de 10 voisins.

**Pièges :** évaluer les voisins sur le train (fuite) ; comparer des groupes de 50 patients sans IC ; conclure « le modèle est équitable » parce que les AUC sont proches alors que les rappels diffèrent.

---

### 06 — Evaluation & Deployment (M3 + M4)

- Tableau récapitulatif de tous les modèles (A, B, C) + justification du modèle final.
- Courbes d'apprentissage (over/underfitting).
- Sauvegarde : `models/preprocessor.joblib`, `models/classifier.joblib`, `models/regressor.joblib`, `models/kmeans.joblib`, `models/pca.joblib`, `models/similarity.joblib`.
- Streamlit : 4 onglets — 1) risque de réadmission, 2) patients similaires, 3) segment du patient, 4) équité du modèle.
- Test de rechargement dans un notebook vierge (preuve de portabilité).

**App — champs du formulaire :** âge (tranche), sexe, race, durée de séjour, nombre de médicaments, procédures, diagnostics principaux (chapitres), hospitalisations antérieures, A1C, insuline, `diabetesMed`. Bouton « Estimer le risque » → probabilité + seuil + message (« risque élevé : proposer un suivi à 7 jours »).

---

## 6. Rôles et RACI

| Membre | Rôle | Notebooks | Points | Heures |
|---|---|---|---|---|
| **M1** | Data Steward + rapport | 01, §5 régression | 3 + 1 + 2 = **6** | ~45 h |
| **M2** | Supervised lead | 02, 03 | 3 + 3 = **6** | ~45 h |
| **M3** | Unsupervised + déploiement | 04, app | 3 + 1 = **4** | ~40 h |
| **M4** | Similarité + équité + évaluation | 05, métriques | 3 + 1 = **4** | ~40 h |

**RACI**

| Livrable | R | A | C | I |
|---|---|---|---|---|
| Notebook 01 | M1 | M2 | M3, M4 | tous |
| Notebook 02 | M2 | M1 | M4 | tous |
| Notebook 03 | M2 | M1 | M3 | tous |
| Notebook 04 | M3 | M4 | M1 | tous |
| Notebook 05 | M4 | M3 | M2 | tous |
| App Streamlit | M3 | M4 | M1 | tous |
| Rapport | M1 | M2 | tous | tous |
| Slides | M1 | tous | — | — |
| Git | M1 | M2 | — | tous |

**Binômes de relecture :** M1 ↔ M4, M2 ↔ M3. Relecture 30 min avant chaque merge.
**Stand-up 18:30 (15 min) :** fait / bloqué / prochain.

---

## 7. Rapport : plan page par page (15–25 pages)

| Section | Pages | Contenu | Owner |
|---|---|---|---|
| Page de garde + résumé | 1 | Titre, équipe, 3 chiffres clés | M1 |
| 1. Business Understanding | 2 | Contexte, problématique, objectifs SMART, critères, risques, éthique | M1 |
| 2. Data Understanding | 3 | Source, dictionnaire, 8 figures, 5 observations | M1 |
| 3. Data Preparation | 3 | Nettoyage, exclusions, CIM-9, split patient, anti-fuite, ACP | M2 |
| 4. Volet A — Classification | 3 | Protocole, modèles, tuning, tableau, ROC/PR, matrice, erreurs | M2 |
| 5. Volet A — Régression | 2 | Baselines, MAE/RMSE/R², résidus | M1 |
| 6. Volet B — Segmentation | 3 | Choix de k, 3 algorithmes, ACP, profils nommés | M3 |
| 7. Volet C — Similarité & équité | 4 | KNN patients, évaluation, gaps, discussion | M4 |
| 8. Evaluation & Deployment | 2 | Comparaison globale, choix final, app, limites | M4 + M3 |
| 9. Conclusion & perspectives | 1 | Réponse aux objectifs, limites, améliorations | M1 |
| 10. Annexe | 1 | Déclaration IA, références, lien Git | M1 |

**Figures à numéroter :** Fig.1 cible · Fig.2 manquants · Fig.3 durée de séjour · Fig.4 séjours/patient · Fig.5 taux `<30` par âge · Fig.6 par race · Fig.7 par antécédents · Fig.8 corrélations · Fig.9 pipeline · Fig.10 ROC · Fig.11 PR · Fig.12 matrices de confusion · Fig.13 calibration · Fig.14 importances · Fig.15 prédit vs réel · Fig.16 coude · Fig.17 silhouette · Fig.18 dendrogramme · Fig.19 ACP · Fig.20 profils · Fig.21 voisins · Fig.22 équité · Fig.23 capture app.

**Règle :** chaque figure a une phrase de lecture (« On observe que…, ce qui signifie que… »). Figure sans commentaire = 0.

---

## 8. Soutenance 15 min + 5 min Q&R

| Temps | Slides | Qui | Message |
|---|---|---|---|
| 0:00–1:00 | 1 | M1 | Contexte + problématique |
| 1:00–3:00 | 2–3 | M1 | Données, 3 observations, split par patient |
| 3:00–7:00 | 4–6 | M2 | Volet A : modèles, PR-AUC, seuil, erreurs |
| 7:00–10:00 | 7–8 | M3 | Volet B : k, 3 algos, segments nommés |
| 10:00–12:30 | 9–10 | M4 | Similarité + équité : chiffres et gaps |
| 12:30–14:00 | 11 | M3 | Démo live (3 clics) |
| 14:00–15:00 | 12 | M4 | Limites, perspectives, conclusion |

### 20 questions probables (réponses courtes)

1. **Pourquoi `<30` et pas les 3 classes ?** C'est la cible cliniquement actionnable et celle que le cahier demande de prioriser ; le multiclasse est traité en second.
2. **Pourquoi un split par patient ?** 16 773 patients ont plusieurs séjours ; un split aléatoire mettrait le même patient des deux côtés → fuite.
3. **Pourquoi supprimer les décès/hospice ?** Ces patients ne peuvent pas être réadmis ; les garder biaise la cible.
4. **Pourquoi l'AUC n'est-elle que ~0,68 ?** La réadmission dépend de facteurs non observés (observance, contexte social, suivi post-sortie) ; c'est cohérent avec la littérature.
5. **Pourquoi la PR-AUC ?** Classe positive à 11 % ; la ROC est trop optimiste. La PR-AUC et le rappel reflètent mieux l'usage.
6. **Pourquoi régler le seuil ?** Le coût d'un faux négatif (réadmission évitable) dépasse celui d'un faux positif ; on cible un rappel minimal.
7. **Pourquoi `class_weight="balanced"` ?** Sans lui, le modèle prédit presque toujours « non réadmis ».
8. **Pourquoi LinearSVC et pas RBF ?** 60 000 lignes ; le RBF est en O(n²). Le linéaire est compétitif et explicable.
9. **Pourquoi KNN sur ACP ?** 100+ dimensions one-hot → distances diluées ; l'ACP réduit le bruit et accélère.
10. **Pourquoi A1C manquant est-il gardé ?** « Non mesuré » est informatif (accès aux soins, décision clinique) ; le supprimer jette un signal.
11. **Pourquoi `weight` est-il supprimé ?** 96,9 % de manquants ; toute imputation inventerait l'information.
12. **Comment avez-vous regroupé les diagnostics ?** 716 codes CIM-9 → 9 chapitres cliniques + Missing, selon les plages ICD-9.
13. **Pourquoi K-Means et CAH donnent-ils des résultats proches ?** Structure de groupes compacte ; l'ARI mesure la concordance.
14. **Pourquoi CAH sur un échantillon ?** Complexité mémoire O(n²) ; 70 000 patients est infaisable ; échantillon stratifié + assignation par centroïde.
15. **Pourquoi DBSCAN échoue-t-il ?** Densités hétérogènes et grande dimension ; DBSCAN suppose une densité homogène. Résultat discuté, pas caché.
16. **Comment choisissez-vous k ?** Coude + silhouette + interprétabilité clinique ; deux méthodes doivent concorder.
17. **Comment évaluez-vous les patients similaires ?** Le taux de réadmission des 10 voisins sert de score ; AUC sur les patients de test, voisins cherchés uniquement dans le train.
18. **Qu'est-ce qu'un écart d'équité acceptable ?** Il n'y a pas de seuil universel ; on rapporte les IC et on discute l'impact clinique. Un écart de rappel de 0,10 entre groupes est préoccupant.
19. **Comment mitiger ?** Pondération par groupe, seuils spécifiques, suppression des proxys, audit continu — avec le compromis performance/équité.
20. **Quelles limites ?** Données US 1999–2008, biais historiques, variables manquantes informatives, pas de validation externe, modèle d'aide et non de décision.

---

## 9. Registre des risques

| Risque | Prob. | Impact | Mitigation |
|---|---|---|---|
| Fuite par patient | Haute | Très haut | `GroupShuffleSplit`, `GroupKFold`, vérification 0 chevauchement |
| `?` lus comme texte | Haute | Très haut | `na_values="?"` partout, audit des manquants |
| Classe `<30` ignorée | Moyenne | Haut | `class_weight`, seuil orienté rappel, PR-AUC |
| SVM/KNN trop lents | Moyenne | Moyen | LinearSVC, ACP, échantillonnage documenté |
| CAH en mémoire | Haute | Moyen | échantillon 5 000 + assignation centroïde |
| DBSCAN sans cluster | Haute | Faible | rapport argumenté + K-Means/CAH |
| Groupes d'équité trop petits | Moyenne | Moyen | IC bootstrap, regroupement « Other » |
| Notebook non reproductible | Moyenne | Haut | `Restart & Run All` avant merge |
| Retard rédaction | Haute | Haut | squelette J4, rédaction J5, buffer J7 |
| Démo qui plante | Moyenne | Haut | modèles préchargés, test J6 |

---

## 10. Checklist finale (mappée au barème)

**Business & Data (3)**
- [ ] Contexte, problématique, 3 objectifs SMART, critères mesurables
- [ ] Risques + éthique (population vulnérable, équité, décision assistée)
- [ ] Dictionnaire des 50 variables
- [ ] `?` comptés, décès/hospice identifiés, constantes repérées
- [ ] 8 figures EDA commentées

**Preparation (3)**
- [ ] `na_values="?"`
- [ ] 2 423 séjours décès/hospice exclus + justification
- [ ] `weight` et constantes supprimés
- [ ] CIM-9 regroupés en chapitres
- [ ] Split 60/20/20 groupé par patient, 0 chevauchement
- [ ] Pipeline sans fuite + ACP

**Volet A (4)**
- [ ] ≥ 3 classifieurs dont KNN, SVM, logreg
- [ ] Matrice de confusion + P/R/F1 + ROC/AUC + PR-AUC
- [ ] Régression `time_in_hospital` + MAE/RMSE/R²
- [ ] GroupKFold + seuil orienté rappel
- [ ] Analyse d'erreurs + choix argumenté

**Volet B (3)**
- [ ] K-Means + CAH + DBSCAN
- [ ] Coude + silhouette + dendrogramme
- [ ] eps/min_samples justifiés
- [ ] ACP 2D
- [ ] Profils cliniques nommés

**Volet C (3)**
- [ ] KNN patients similaires, fitté sur le train
- [ ] Évaluation quantitative (AUC voisins, précision diagnostique)
- [ ] Équité par sexe, race, âge avec IC
- [ ] Discussion des biais + mitigation
- [ ] Recommandation d'usage

**Evaluation & Deployment (2)**
- [ ] Validation croisée + courbes d'apprentissage
- [ ] Modèle final justifié
- [ ] `joblib` rechargeable
- [ ] Streamlit fonctionnel
- [ ] README + requirements + Git propre

**Forme (2)**
- [ ] Rapport 15–25 pages, figures numérotées et commentées
- [ ] Slides 12–14, répétition chronométrée
- [ ] Déclaration IA + sources

---

## 11. Déclaration IA (à adapter)

> **Déclaration d'utilisation d'outils d'IA générative.**
> Conformément aux règles du module, nous déclarons l'utilisation d'assistants IA (Qoder / ChatGPT) pour : (1) l'aide à la syntaxe Python et à la correction d'erreurs, (2) la relecture de la structure du rapport, (3) la génération de squelettes de code révisés et testés par l'équipe. Toutes les analyses, les choix de modèles, les interprétations et les conclusions ont été réalisés par les membres de l'équipe. Chaque membre est capable d'expliquer et de justifier l'ensemble du code et des résultats présentés. Les prompts et réponses significatifs sont archivés dans `docs/ai_log.md`.

---

## 12. Aide-mémoire commandes

```bash
cd "C:/Users/gigabyte/Desktop/esprim/2 eme cycle/MACHINE LEARNING AVANCÉ/projet"
.venv/Scripts/activate

python -m src.data          # audit + split + contrôle de fuite
jupyter lab                  # notebooks 01 → 06
streamlit run app/streamlit_app.py

git init
git add .
git commit -m "init project structure"
git checkout -b feat/03-supervised
git tag v1.0-submission
```

---

## 13. Ce qui rapporte des points au-delà du minimum

1. **Baselines explicites** : Dummy (précision 0,113) et moyenne pour la régression.
2. **Courbe précision-rappel avec point de fonctionnement** : montre que tu comprends le compromis métier.
3. **Analyse d'erreurs clinique** : 3 faux négatifs commentés.
4. **Segments nommés et actionnables** : chaque nom suivi d'une recommandation de prise en charge.
5. **Équité avec IC** : rare dans les projets étudiants, très valorisé.
6. **Similarité évaluée quantitativement**, pas seulement montrée à l'écran.
7. **Reproductibilité** : un examinateur relance, obtient les mêmes chiffres.

---

## 14. Prochaine action (maintenant)

1. `python -m src.data` → vérifie les 101 766 séjours et les 0 chevauchements.
2. Ouvre `notebooks/01_data_understanding.ipynb` et exécute les cellules.
3. M1 : commit initial. M2 : notebook 02. M3 : K-Means. M4 : similarité.
4. Reviens avec **« J1 prêt »** → on rédige la section 1 du rapport et on complète le notebook 01 ensemble.
