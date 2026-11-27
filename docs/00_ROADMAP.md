# Advanced Machine Learning — Roadmap 0 → Hero

**Module:** Advanced Machine Learning (ECUEO2-INF2-113) — ESPRIM, 4DS2
**Volume:** 42 h cours + 35 h NTH — 3.5 ECTS
**Note finale:** `Moyenne = CC × 50 % + Projet × 50 %` avec `CC = TP 20 % + DS 30 %`
**Chapitres:** 1. Concepts clés · 2. Préparation des données · 3. Apprentissage supervisé (KNN, SVM, régression logistique, régression) · 4. Non supervisé (K-Means, CAH, DBSCAN) · 5. Systèmes de recommandation

---

## 0. Comment utiliser ce document

Tu as deux traces à suivre, et elles ne se remplacent pas :

| Trace | Durée | Usage |
|---|---|---|
| **MASTERY** (ce fichier) | 10–12 semaines, ~110 h | Comprendre en profondeur, réussir le DS, savoir défendre n'importe quel choix |
| **SPRINT 7 JOURS** (`01_GUIDE_PROJET.md`) | 7 jours | Livrer le projet noté sur 20 avec 4 personnes |

Règle d'or : **40 / 60**. 40 % du temps à regarder, 60 % à coder. Une vidéo regardée sans coder est une vidéo perdue.
Règle 2 : **une seule ressource principale par stage**. Ne collectionne pas les playlists, termine-en une.

Chaque stage a un **checkpoint** : si tu ne peux pas le faire sans notes, ne passe pas au suivant.

---

## 1. Ce que « maîtriser » veut dire ici (AA1 → AA6)

| Code | Compétence officielle | Preuve concrète que tu la maîtrises | Auto-test |
|---|---|---|---|
| AA1 | Identifier et expliquer les concepts clés du ML | Tu expliques en 3 min la différence IA / ML / DL / Data Science, et supervisé vs non supervisé vs semi-supervisé | Expliquer sans jargon à un non-informaticien |
| AA2 | Différencier les phases d'un projet ML | Tu dessines CRISP-DM et justifies chaque phase avec un exemple du projet | Dessiner les 6 phases + 2 allers-retours |
| AA3 | Préparer les données avec Python | Tu construis un `Pipeline` + `ColumnTransformer` sans fuite de données | Coder un pipeline complet en 15 min |
| AA4 | Analyser, créer, évaluer des modèles de régression | Tu expliques MAE vs RMSE vs R² et l'effet d'une variable aberrante | Choisir la métrique selon le coût métier |
| AA5 | Appliquer et évaluer des méthodes de classification | Tu choisis entre précision, rappel et F1 selon le coût des erreurs ; tu lis une courbe ROC | Interpréter une matrice de confusion en 2 min |
| AA6 | Créer et évaluer des modèles de segmentation | Tu choisis k avec coude + silhouette + dendrogramme et tu nommes les segments | Profiler un cluster en 5 indicateurs |

---

## 2. La carte complète (8 stages)

| Stage | Sujet | Heures | Livrable de sortie | Checkpoint |
|---|---|---|---|---|
| **S0** | Environnement, Git, Jupyter | 3 h | venv + repo + notebook qui tourne | `import sklearn` fonctionne, commit poussé |
| **S1** | Boîte à outils Python (NumPy, Pandas, Matplotlib) | 12 h | notebook « 30 manipulations » | Charger, nettoyer, grouper, pivoter, tracer sans aide |
| **S2** | Fondations ML + CRISP-DM | 6 h | canvas projet 1 page | Expliquer biais/variance et data leakage |
| **S3** | Préparation des données + ACP | 16 h | pipeline de préparation réutilisable | Colonne transformée sans fuite, ACP interprétée |
| **S4** | Classification supervisée (KNN, logreg, SVM) | 20 h | 3 modèles + ROC + grid search | Justifier le modèle retenu avec 3 métriques |
| **S5** | Régression | 10 h | régression linéaire + régularisée | Expliquer R² négatif et MAE vs RMSE |
| **S6** | Non supervisé (K-Means, CAH, DBSCAN) | 14 h | 3 partitionnements + profils | Choisir k et défendre DBSCAN |
| **S7** | Systèmes de recommandation | 18 h | contenu + collaboratif + SVD + hybride | Expliquer cold start et Precision@K |
| **S8** | Déploiement + communication | 8 h | app Streamlit + rapport + slides | Démo en 3 min, 20 questions/réponses |
| **S9** | Capstone = le projet noté | 40 h | voir `01_GUIDE_PROJET.md` | Soutenance blanche réussie |

Total ≈ **107 h** de formation + 40 h de projet. À 10 h/semaine → ~10 semaines.

---

## 3. Détail des stages (ressources vérifiées)

### S0 — Environnement (3 h)

**Objectif :** un environnement reproductible, un repo Git, et savoir exécuter un notebook de bout en bout.

À faire :
1. Environnement Python dédié (venv ou conda) — voir `README.md` du projet.
2. JupyterLab : `jupyter lab`.
3. Git : `init`, `.gitignore`, premier commit, branches.
4. Compte Kaggle (gratuit) pour les datasets du cours.

Checkpoint : `Restart & Run All` passe sans erreur sur un notebook vide qui importe numpy, pandas, sklearn, matplotlib.

---

### S1 — Boîte à outils Python (12 h)

**Pourquoi :** 70 % du temps réel d'un projet ML est de la manipulation de données. Si Pandas est lent, tout le projet est lent.

**Principal (EN) — choisir UNE des deux :**
- Alex The Analyst — *Data Cleaning with Real World Datasets* (playlist, ~8 vidéos) : https://www.youtube.com/playlist?list=PLTsu3dft3CWhOUPyXdLw8DGy_1l2oK1yy
- *Complete Python Pandas Data Science Tutorial (2025)* (longue vidéo unique) : https://www.youtube.com/watch?v=2uvysYbKdjM

**Complément ciblé :**
- EDA dans Pandas (1 vidéo) : https://www.youtube.com/watch?v=Liv6eeb1VfE
- Kaggle Learn — Pandas + Data Visualization (micro-cours gratuits, ~4 h) : https://www.kaggle.com/learn

**Français (backup) :**
- Machine Learnia — *Python spécial Machine Learning* (playlist) : https://www.youtube.com/playlist?list=PLO_fdPEVlfKqMDNmCFzQISI2H_nJcEDJq

**Drills obligatoires (code, pas vidéo) :**
- 20 one-liners : `groupby().agg()`, `pivot_table`, `merge` (inner/left/anti), `value_counts(normalize=True)`, `cut`/`qcut`, `fillna` par groupe, `drop_duplicates`, `astype('category')`, `query`, `sort_values`, `nlargest`, `crosstab`.
- 5 graphiques : histogramme, boxplot, scatter, heatmap de corrélation, barplot groupé.
- Exercice : Titanic — % de survie par sexe × classe, et graphique.

**À ignorer pour l'instant :** PySpark, Dask, Polars, bases de données.

Checkpoint : à partir d'un CSV inconnu, produire en 20 min un rapport de qualité (shape, types, NA, doublons, outliers, 4 graphiques).

---

### S2 — Fondations ML + CRISP-DM (6 h)

**Principal (EN) :**
- StatQuest — *A Gentle Introduction to Machine Learning* (20 min) : https://www.youtube.com/watch?v=Gv9_4yMHFhI
- StatQuest — playlist *Machine Learning* (106 vidéos, ~30 h **au total**) : https://www.youtube.com/playlist?list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF
  → **Ne regarde pas les 30 h.** Regarde uniquement les vidéos citées dans S3–S7. Index complet : https://statquest.org/video_index.html
- CRISP-DM — *Intro to Data Science: Understanding CRISP-DM* : https://www.youtube.com/watch?v=0kEWGCIQSPk
- CRISP-DM — *Complete Data Science Lifecycle Step-by-Step* : https://www.youtube.com/watch?v=aM2IU_aYWj4

**Français (backup) :**
- Machine Learnia — *Formation Machine Learning complète* (playlist) : https://www.youtube.com/playlist?list=PLO_fdPEVlfKqUF5BPKjGSh7aV9aBshrpY

**Notes à produire (1 page, à la main) :**
- Définition Mitchell : tâche T, performance P, expérience E — avec 3 exemples.
- Supervisé / non supervisé / semi-supervisé / renforcement — 1 exemple chacun.
- Classification vs régression vs clustering vs association vs réduction de dimension.
- CRISP-DM : 6 phases + ce qui peut renvoyer en arrière.
- Biais, variance, overfitting, underfitting, train/validation/test, validation croisée.
- Data leakage : 3 exemples concrets (normaliser avant split, target encoding sur tout le dataset, utiliser le futur).

Checkpoint : expliquer à voix haute, en 5 min, pourquoi on ne normalise jamais avant le split.

---

### S3 — Préparation des données + ACP (16 h)

**Cours du module :** `Chap 2 data preparation.pdf` (37 slides) + notebook `Data_Preparation_2022_2023-For students.ipynb`. C'est la référence de l'examen.

**Principal (EN) :**
- StatQuest — *PCA step-by-step* (dans la playlist ML ; ~25 min)
- StatQuest — *Missing Data Imputation* / *Regularization* (playlist ML)
- scikit-learn — *Scikit-learn Crash Course* (1 h 30) : https://www.youtube.com/watch?v=0B5eIE_1vpU
- Doc officielle (le vrai professeur) : https://scikit-learn.org/stable/modules/preprocessing.html et https://scikit-learn.org/stable/modules/impute.html

**À maîtriser absolument :**
1. Valeurs manquantes : suppression (pairwise / listwise / colonne), imputation (constante, moyenne/médiane, forward/backfill, KNN, MICE). Savoir **justifier** le choix.
2. Aberrants : IQR (1.5×), z-score, winsorisation, transformation log, ou conservation justifiée.
3. Encodage : Label vs One-Hot vs ordinal ; pourquoi Label Encoding sur une variable nominale est une faute.
4. Normalisation : StandardScaler vs MinMaxScaler vs RobustScaler — et **quels modèles y sont sensibles** (KNN, SVM, K-Means, PCA, régularisation) vs insensibles (arbres).
5. Déséquilibre : class_weight, SMOTE (et pourquoi pas toujours), seuil de décision.
6. Fuite de données : fit sur train uniquement, `Pipeline` obligatoire.
7. ACP : standardiser, variance expliquée, cercle des corrélations, choisir le nombre de composantes, interpréter.

**Drill :** construire un `ColumnTransformer` (numérique → imputation + scaling ; catégoriel → imputation + OneHot) puis `Pipeline(clf)`, et prouver par `cross_val_score` qu'il n'y a pas de fuite.

Checkpoint : coder le pipeline complet de mémoire en 15 min, et expliquer la différence entre `fit_transform` (train) et `transform` (test).

---

### S4 — Classification supervisée (20 h)

**Principal (EN) :**
- StatQuest (playlist ML) : *K-nearest neighbors*, *Logistic Regression*, *Support Vector Machines*, *Confusion Matrix*, *ROC and AUC*, *Cross-Validation*, *Bias and Variance*.
- CampusX — *100 Days of Machine Learning* (playlist, très complète, chapitres dédiés KNN / SVM / logreg) : https://www.youtube.com/playlist?list=PLKnIA16_Rmvbr7zKYQuBfsVkjoLcJgxHH
- Krish Naik — *Complete Machine Learning in 6 Hours* (révision rapide) : https://www.youtube.com/watch?v=JxgmHe2NyeY

**Français (backup) :** Machine Learnia — playlist ML complète (mêmes algorithmes, explications plus lentes).

**À maîtriser :**
- KNN : distance euclidienne/manhattan, choix de k, malédiction de la dimension, coût de prédiction, sensibilité à l'échelle.
- Régression logistique : fonction sigmoïde, log-odds, seuil 0.5 vs seuil métier, coefficients interprétables, régularisation L2.
- SVM : marge, vecteurs de support, kernel linéaire vs RBF, C et gamma, pourquoi il faut standardiser.
- Métriques : matrice de confusion, précision, rappel, spécificité, F1, ROC/AUC, PR-AUC. **Savoir quand le rappel prime** (maladie, fraude, churn).
- Validation : hold-out, k-fold, stratified k-fold, group k-fold (même utilisateur dans train et test = fuite).
- Réglage : GridSearchCV vs RandomizedSearchCV, nested CV (pour ne pas optimiser sur le test).

**Drills :**
1. Titanic : 3 modèles, tableau comparatif, courbes ROC superposées.
2. Churn synthétique déséquilibré (5 %) : montrer pourquoi l'accuracy mensonge, puis régler le seuil.
3. Démontrer l'effet du scaling sur KNN (sans vs avec StandardScaler).

Checkpoint : devant un jeu de données, choisir la métrique, le split, le prétraitement et 3 modèles — et justifier en 5 min.

---

### S5 — Régression (10 h)

**Principal (EN) :**
- StatQuest : *Linear Regression*, *R-squared*, *Ridge/Lasso*, *Regularization*.
- Stanford — *Statistical Learning with Python* (playlist officielle, Hastie/Tibshirani) : https://www.youtube.com/playlist?list=PLoROMvodv4rPP6braWoRt5UCXYZ71GZIQ
- Livre gratuit (référence du module) : https://www.statlearning.com/online-courses (ISL, chapitres 3 et 6)

**À maîtriser :**
- Moindres carrés, hypothèses, coefficients, multicolinéarité (VIF).
- MAE (robuste) vs RMSE (pénalise les grosses erreurs) vs R² (part de variance ; peut être négatif).
- Ridge (L2) vs Lasso (L1, sélection de variables) vs ElasticNet.
- Régression polynomiale et overfitting.
- Baseline obligatoire : prédire la moyenne. Sans baseline, une métrique ne veut rien dire.

Checkpoint : expliquer pourquoi RMSE > MAE signale des outliers, et quand choisir l'un ou l'autre selon le coût métier.

---

### S6 — Non supervisé (14 h)

**Principal (EN) :**
- StatQuest : *K-means clustering*, *Hierarchical clustering*, *DBSCAN*, *Silhouette*, *PCA*.
- CampusX : chapitres K-Means / Hierarchical / DBSCAN dans la playlist 100 Days.
- Doc : https://scikit-learn.org/stable/modules/clustering.html

**À maîtriser :**
- K-Means : initialisation (k-means++), inertie, coude, silhouette, hypothèse de clusters sphériques, obligation de standardiser.
- CAH : distances (euclidienne, Ward), linkage (single/complete/average/Ward), dendrogramme, coupe.
- DBSCAN : eps, min_samples, points bruit, clusters de forme arbitraire, échec quand les densités varient.
- Évaluation : silhouette, Davies-Bouldin, Calinski-Harabasz, ARI/NMI (si vérité terrain disponible).
- Profilage : décrire chaque cluster avec moyenne, médiane, part, effectif — et lui donner un **nom métier**.
- ACP pour visualiser en 2D (et rappeler que la distance 2D n'est qu'une projection).

Checkpoint : sur un jeu inconnu, choisir k avec 2 méthodes concordantes, expliquer un dendrogramme, et dire pourquoi DBSCAN échoue ou réussit.

---

### S7 — Systèmes de recommandation (18 h)

**Principal (EN) :**
- Krish Naik — *Recommendation Systems* (playlist complète, ~10 vidéos) : https://www.youtube.com/playlist?list=PLZoTAELRMXVN7QGpcuN-Vg35Hgjp3htvi
- Doc Surprise (si tu l'utilises) : https://surpriselib.com/
- MovieLens (données + descriptions) : https://grouplens.org/datasets/movielens/

**À maîtriser :**
1. **Contenu** : TF-IDF, similarité cosinus, profil utilisateur, cold start item.
2. **Collaboratif user-based** : similarité cosinus/Pearson sur notes centrées, k voisins, prédiction pondérée.
3. **Collaboratif item-based** : similarité entre items, plus stable que user-based.
4. **Factorisation matricielle** : biais global + biais utilisateur + biais item, SVD tronquée / Funk SVD (SGD), latent factors.
5. **Hybride** : pondération, cascade, meta-learning.
6. **Évaluation** : RMSE/MAE (prédiction de note) **et** Precision@K / Recall@K / MAP@K / couverture (top-N). Ce sont deux problèmes différents.
7. **Cold start** : nouvel utilisateur, nouvel item, nouveau système.
8. **Pièges** : matrice creuse (1.7 % sur MovieLens small), biais de popularité, split temporel obligatoire, popularity baseline souvent difficile à battre.

Checkpoint : expliquer pourquoi un modèle avec meilleur RMSE peut être un mauvais recommandeur top-N.

---

### S8 — Déploiement + communication (8 h)

**Principal (EN) :**
- Streamlit — playlist tutoriels : https://www.youtube.com/playlist?list=PLM8lYG2MzHmTATqBUZCQW9w816ndU0xHc
- Vidéo build ML app : https://www.youtube.com/watch?v=eoH2NviL8cs
- Doc : https://docs.streamlit.io

**À maîtriser :**
- Sauvegarde : `joblib.dump` du **pipeline complet** (pas juste le modèle).
- Rechargement : `joblib.load`, vérifier les colonnes attendues, gérer les erreurs de saisie.
- App : 3 onglets (prédiction, recommandation, segments), cache `@st.cache_resource`.
- Rapport : structure CRISP-DM, figures numérotées, chaque figure commentée.
- Soutenance : 15 min, 1 idée par slide, démo avant les questions.

Checkpoint : une personne extérieure lance ton app en suivant le README, sans t'appeler.

---

## 4. Planning 10 semaines (10 h/semaine)

| Semaine | Lundi–Mercredi (6 h) | Jeudi–Vendredi (4 h) | Jalon |
|---|---|---|---|
| 1 | S0 + S1 (pandas) | S1 drills | Notebook Pandas terminé |
| 2 | S1 graphiques + S2 | S2 CRISP-DM | Canvas projet 1 page |
| 3 | S3 nettoyage | S3 encodage/scaling | Pipeline Titanic |
| 4 | S3 ACP | S3 révision + mini-projet | Notebook préparation complet |
| 5 | S4 KNN + logreg | S4 métriques | 3 modèles + ROC |
| 6 | S4 SVM + tuning | S4 révision | Tableau comparatif |
| 7 | S5 régression | S5 régularisation | Rapport régression |
| 8 | S6 K-Means + CAH | S6 DBSCAN + profilage | Segments nommés |
| 9 | S7 contenu + CF | S7 SVD + hybride | Recommandeur qui bat la popularité |
| 10 | S8 Streamlit | S8 rapport + soutenance | Démo + slides |

---

## 5. Index des ressources (tout ce qui est vérifié)

### Playlists longues (le cœur)
| Ressource | Langue | Volume | Quand l'utiliser |
|---|---|---|---|
| [StatQuest — Machine Learning](https://www.youtube.com/playlist?list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF) | EN | 106 vidéos, ~30 h | Concepts précis, 1 vidéo = 1 algorithme. **Sélectif** |
| [CampusX — 100 Days of ML](https://www.youtube.com/playlist?list=PLKnIA16_Rmvbr7zKYQuBfsVkjoLcJgxHH) | EN (accent indien) | ~100 vidéos | Cours complet, code pas à pas |
| [Machine Learnia — ML complet](https://www.youtube.com/playlist?list=PLO_fdPEVlfKqUF5BPKjGSh7aV9aBshrpY) | FR | ~40 vidéos | Comprendre en français, maths expliquées |
| [Machine Learnia — Python ML](https://www.youtube.com/playlist?list=PLO_fdPEVlfKqMDNmCFzQISI2H_nJcEDJq) | FR | ~15 vidéos | Prérequis Python |
| [Stanford — Statistical Learning with Python](https://www.youtube.com/playlist?list=PLoROMvodv4rPP6braWoRt5UCXYZ71GZIQ) | EN | ~15 h | La référence théorique (ISL) |
| [Krish Naik — Recommendation Systems](https://www.youtube.com/playlist?list=PLZoTAELRMXVN7QGpcuN-Vg35Hgjp3htvi) | EN | ~10 vidéos | Chapitre 5 |
| [Streamlit tutorials](https://www.youtube.com/playlist?list=PLM8lYG2MzHmTATqBUZCQW9w816ndU0xHc) | EN | ~10 vidéos | Déploiement |

### Vidéos uniques utiles
| Ressource | Durée | Sujet |
|---|---|---|
| [Krish Naik — Complete ML in 6 Hours](https://www.youtube.com/watch?v=JxgmHe2NyeY) | 6 h | Révision avant DS |
| [Scikit-learn Crash Course](https://www.youtube.com/watch?v=0B5eIE_1vpU) | ~1 h 30 | API sklearn |
| [Machine Learning Full Course with Scikit-Learn](https://www.youtube.com/watch?v=ie4oGI85SAE) | long | Alternative complète |
| [Understanding CRISP-DM](https://www.youtube.com/watch?v=0kEWGCIQSPk) | ~15 min | Méthodologie |
| [Data Science Lifecycle / CRISP-DM](https://www.youtube.com/watch?v=aM2IU_aYWj4) | ~20 min | Méthodologie |
| [Pandas Tutorial 2025](https://www.youtube.com/watch?v=2uvysYbKdjM) | ~4 h | Pandas de zéro |
| [EDA in Pandas](https://www.youtube.com/watch?v=Liv6eeb1VfE) | ~1 h | EDA |
| [Build an ML app with Streamlit](https://www.youtube.com/watch?v=eoH2NviL8cs) | ~1 h | Déploiement |

### Livres / docs (gratuits)
- ISL — *An Introduction to Statistical Learning* (PDF gratuit) : https://www.statlearning.com/online-courses
- scikit-learn User Guide : https://scikit-learn.org/stable/user_guide.html
- Google ML Crash Course : https://developers.google.com/machine-learning/crash-course
- Kaggle Learn : https://www.kaggle.com/learn
- *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow* — Aurélien Géron (livre payant, le meilleur pour le code)

### Datasets du module (catalogue officiel)
- MovieLens : https://grouplens.org/datasets/movielens/
- Online Retail II (UCI) : https://archive.ics.uci.edu/dataset/502/online+retail+ii
- Diabetes 130-US hospitals (UCI) : https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
- Inside Airbnb : http://insideairbnb.com/get-the-data/
- Spotify Tracks (Kaggle) : https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
- EV Population Data : https://catalog.data.gov/dataset/electric-vehicle-population-data

---

## 6. Protocole d'étude (ce qui fait la différence)

1. **Regarder en 1.25×–1.5×**, pause après chaque formule, réécrire la formule à la main.
2. **Fermer la vidéo et recoder** l'algorithme sur un mini-jeu de données. Si ça bloque, revoir 5 min, pas 50.
3. **Journal d'erreurs** : 1 ligne par bug = symptôme → cause → correction. À relire avant le DS.
4. **Feynman** : expliquer chaque algorithme à un coéquipier en 3 min, sans notes. S'il pose une question à laquelle tu ne réponds pas, tu n'as pas compris.
5. **Répétition espacée** : J+1, J+3, J+7, J+21 sur les 20 formules clés (section 7).
6. **Cheat sheet personnelle** : 2 pages max, écrite à la main, uniquement ce que TU oublies.
7. **Ne jamais copier un notebook sans le réexécuter ligne par ligne** en changeant les paramètres.

---

## 7. Checklist examen / DS (30 % de la note)

### Formules à savoir écrire de mémoire
- Distance euclidienne, manhattan, cosinus.
- Sigmoïde, log-odds, seuil de décision.
- Précision, rappel, spécificité, F1, accuracy.
- TPR/FPR, construction d'une courbe ROC, AUC.
- MAE, MSE, RMSE, R².
- Inertie K-Means, silhouette (a, b), formule de Ward.
- Variance expliquée en ACP, valeur propre / vecteur propre.
- Biais-variance : erreur = biais² + variance + bruit.
- Similarité cosinus entre utilisateurs/items, prédiction CF pondérée.
- RMSE, Precision@K, Recall@K.

### Questions types
- Pourquoi normaliser avant KNN/SVM/K-Means mais pas avant un arbre ?
- Pourquoi l'accuracy est trompeuse en cas de déséquilibre ?
- Différence entre validation croisée et split hold-out ?
- Pourquoi `fit_transform` sur le train et `transform` sur le test ?
- Comment choisir k pour K-Means ? Pour KNN ?
- Pourquoi DBSCAN ne trouve-t-il parfois aucun cluster ?
- Différence entre filtrage collaboratif et basé sur le contenu ?
- Qu'est-ce que le cold start ? Trois solutions.
- Pourquoi un meilleur RMSE ne garantit pas de meilleures recommandations top-N ?
- Qu'est-ce qu'une fuite de données ? Trois exemples.

### Pièges classiques qui coûtent des points
- Normaliser avant le split (fuite).
- Utiliser la matrice de confusion sur le train.
- Choisir k sur le test.
- Oublier la baseline (moyenne / popularité).
- Interpréter un cluster sans le profiler.
- Confondre R² et corrélation.
- Confondre précision (metric) et précision (classe positive).

---

## 8. Test final « hero »

Tu peux te considérer prêt quand, sans notes et en 3 h, tu peux :
1. Prendre un CSV inconnu, produire une EDA avec 6 figures commentées.
2. Construire un pipeline sans fuite et le justifier.
3. Entraîner et comparer 3 classifieurs + 1 régresseur avec les bonnes métriques.
4. Choisir k pour K-Means avec 2 méthodes et profiler les segments.
5. Construire un recommandeur qui **bat la baseline de popularité** en Precision@10.
6. Sauvegarder le tout et le servir dans une app Streamlit.
7. Expliquer chaque choix en 15 min devant un jury.
