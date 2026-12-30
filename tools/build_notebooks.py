"""Génère les 6 notebooks du projet (puis les exécuter avec nbconvert)."""

from pathlib import Path

import nbformat as nbf

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)

KERNEL = {"kernelspec": {"name": "mlprojet", "display_name": "Python (projet ML)",
                         "language": "python"},
          "language_info": {"name": "python"}}


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


PROJECT_URL = "https://github.com/nassir999/advanced-ml-diabetes-readmission.git"

COMMON = f"""
import json
import os
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    ROOT = Path("/content/advanced-ml-diabetes-readmission")
    if not (ROOT / "src").is_dir():
        subprocess.run(["git", "clone", "--depth", "1", "{PROJECT_URL}", str(ROOT)], check=True)
    os.chdir(ROOT)
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "-q",
            "numpy>=2.0", "pandas>=2.2", "scipy>=1.13", "scikit-learn>=1.5",
            "matplotlib>=3.9", "seaborn>=0.13", "joblib>=1.4", "pyarrow>=17.0",
        ],
        check=True,
    )
else:
    HERE = Path.cwd().resolve()
    if (HERE / "src").is_dir():
        ROOT = HERE
    elif (HERE.parent / "src").is_dir():
        ROOT = HERE.parent
    else:
        raise FileNotFoundError(
            "Open this notebook from the project root, the notebooks folder, or Google Colab."
        )
    os.chdir(ROOT)

sys.path.insert(0, str(ROOT))

# Fresh clone or fresh Colab runtime: download the data and build missing artifacts.
raw_dir = ROOT / "data" / "raw" / "diabetes"
raw_dir.mkdir(parents=True, exist_ok=True)
if not (raw_dir / "diabetic_data.csv").exists():
    print("Downloading the UCI dataset (about 5 MB)...")
    archive = raw_dir / "uci296.zip"
    url = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
    try:
        urllib.request.urlretrieve(url, archive)
    except Exception as exc:
        print(f"urllib failed: {{exc}}")
        print("Trying curl ...")
        subprocess.run(["curl", "-L", "--fail", "-o", str(archive), url], check=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(raw_dir)

NEEDED = [
    ROOT / "models" / "binary_model.joblib",
    ROOT / "data" / "processed" / "test.parquet",
    ROOT / "reports" / "preds" / "binary_test_scores.parquet",
]
if not all(p.exists() for p in NEEDED):
    print("Building missing project artifacts (this can take a few minutes)...")
    subprocess.run([sys.executable, "-m", "src.run_pipeline"], cwd=ROOT, check=True)

FIG = ROOT / "reports" / "figures"
REP = ROOT / "reports"
PROC = ROOT / "data" / "processed"

plt.rcParams["figure.dpi"] = 100
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 160)

with open(REP / "metrics.json", encoding="utf-8") as fh:
    METRICS = json.load(fh)

from IPython.display import Image, display

def show(name):
    display(Image(filename=str(FIG / f"{{name}}.png")))
"""


def write_notebook(nb, filename: str) -> None:
    """Add a one-click Colab entry point and save the notebook."""
    nb.cells.insert(0, md(
        f"[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
        f"(https://colab.research.google.com/github/nassir999/advanced-ml-diabetes-readmission/"
        f"blob/main/notebooks/{filename})\n\n"
        "> Colab setup: clone this project, install its requirements, download the UCI dataset "
        "when it is missing, and create the project artifacts on first run."
    ))
    nb.metadata.setdefault("colab", {})["include_colab_link"] = True
    nbf.write(nb, NB_DIR / filename)


def build_01():
    cells = [
        md("""
# 01 — Compréhension des données (CRISP-DM : Data Understanding)

**Projet 5 — Réadmission hospitalière des patients diabétiques**

Source : *Diabetes 130-US hospitals for years 1999-2008* (UCI, id 296).
101 766 séjours, 71 518 patients, 50 colonnes. La cible `readmitted` a trois modalités :
`NO`, `>30` (réadmis après 30 jours), `<30` (réadmis en moins de 30 jours).

Ce notebook répond à quatre questions :
1. Le fichier est-il propre en apparence ? (non : les manquants sont codés `?`)
2. Quels sont les pièges de structure ? (patients multi-séjours, séjours non réobservables)
3. La cible est-elle équilibrée ? (non)
4. Quelles variables semblent associées à la réadmission ?
"""),
        code(COMMON),
        md("## 1. Chargement brut et audit"),
        code("""
from src.data import audit, clean, load_raw

raw = load_raw()
cleaned = clean(raw)
pd.Series(audit(raw, cleaned)).to_frame("valeur")
"""),
        md("""
Deux constats immédiats :

- `weight` est manquant à **96,9 %** : inutilisable, on la supprime.
- `race`, `payer_code` et `medical_specialty` ont beaucoup de manquants ; on les traite
  comme une catégorie explicite `Unknown` plutôt que de les imputer (l'absence est
  elle-même une information : dossier administratif incomplet, patient non assuré…).
"""),
        md("## 2. Valeurs manquantes codées « ? »"),
        code("""
missing = raw.replace("?", np.nan).isna().mean().sort_values(ascending=False)
missing[missing > 0].to_frame("part_manquante").round(4)
"""),
        code("show('02_missing_values')"),
        md("""
La lecture naïve (`pd.read_csv` sans `na_values="?"`) laisse passer des chaînes `"?"`
que `sklearn` refuse ensuite. C'est l'erreur n°1 sur ce jeu de données.

## 3. La cible : un problème déséquilibré
"""),
        code("""
raw["readmitted"].value_counts(normalize=True).round(4).to_frame("part")
"""),
        code("show('01_target_distribution')"),
        md("""
Seuls **11,2 %** des séjours donnent lieu à une réadmission < 30 jours.
Conséquences directes :
- l'*accuracy* est trompeuse (un modèle qui prédit toujours `NO` atteint 88 %) ;
- on privilégie **PR-AUC**, **rappel** et **F1** de la classe minoritaire ;
- on utilise `class_weight="balanced"` et un seuil choisi sur validation.

## 4. Structure : patients et séjours
"""),
        code("""
per_patient = raw.groupby("patient_nbr").size()
print(f"patients : {per_patient.size:,}")
print(f"séjours  : {per_patient.sum():,}")
print(f"patients avec plus d'un séjour : {(per_patient > 1).sum():,} "
      f"({100 * (per_patient > 1).mean():.1f} %)")
per_patient.describe().to_frame("séjours par patient")
"""),
        code("show('04_encounters_per_patient')"),
        md("""
**Piège majeur.** 30 % des patients reviennent : si on découpe aléatoirement les
*lignes*, le même patient apparaît en apprentissage et en test. Le modèle peut alors
mémoriser le patient, pas la maladie → **fuite de données** et scores artificiellement
hauts. Le projet impose donc un **split groupé par `patient_nbr`** (60 / 20 / 20),
vérifié plus bas avec un chevauchement nul.
"""),
        md("## 5. Séjours non réobservables"),
        code("""
drop = {11, 13, 14, 19, 20, 21}
mask = raw["discharge_disposition_id"].isin(drop)
print(f"séjours sortis en décès / hospice : {mask.sum():,} ({100 * mask.mean():.2f} %)")
raw.loc[mask, "readmitted"].value_counts().to_frame("effectif")
"""),
        md("""
Un patient décédé ou transféré en soins palliatifs **ne peut pas** être réadmis.
Garder ces lignes revient à apprendre au modèle à prédire « pas de réadmission »
pour une raison qui n'a rien à voir avec la maladie. On les retire (2 423 lignes).
"""),
        md("## 6. Variables associées à la réadmission"),
        code("show('05_readmit_by_age')"),
        code("show('07_readmit_by_prior_inpatient')"),
        code("show('06_readmit_by_race')"),
        md("""
Lecture :
- le taux de réadmission **augmente avec l'âge**, mais reste modéré : l'âge seul ne suffit pas ;
- le signal le plus fort est le **nombre d'hospitalisations antérieures** : de ~7 % (0 séjour)
  à plus de 40 % (6+). C'est cohérent avec la littérature (utilisation passée = meilleur
  prédicteur du futur) ;
- les écarts par groupe ethnique existent mais sont partiellement confondus avec l'âge,
  la pathologie et l'assurance : c'est exactement ce que l'analyse d'équité du notebook 05
  doit quantifier à performance de modèle constante.

## 7. Corrélations numériques
"""),
        code("""
cols = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
        "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
        "age_midpoint", "total_prior_visits", "meds_per_day", "labs_per_day", "readmitted_binary"]
cleaned[cols].corr().round(2)
"""),
        code("show('08_correlation_heatmap')"),
        md("""
`meds_per_day` et `labs_per_day` sont fortement corrélés à `time_in_hospital` : ce sont
des ratios construits sur la durée. Ils sont utiles pour la classification mais **interdits**
dans la régression de `time_in_hospital` (fuite directe) — voir `src/features.py::REG_FEATURES`.

## 8. Le split par patient, preuve du zéro fuite
"""),
        code("""
train = pd.read_parquet(PROC / "train.parquet")
val = pd.read_parquet(PROC / "val.parquet")
test = pd.read_parquet(PROC / "test.parquet")

summary = pd.DataFrame({
    "séjours": [len(train), len(val), len(test)],
    "patients": [train.patient_nbr.nunique(), val.patient_nbr.nunique(), test.patient_nbr.nunique()],
    "taux <30j": [train.readmitted_binary.mean(), val.readmitted_binary.mean(), test.readmitted_binary.mean()],
}, index=["train", "val", "test"]).round(4)
summary
"""),
        code("""
groups = {k: set(d.patient_nbr) for k, d in {"train": train, "val": val, "test": test}.items()}
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    print(f"{a:5s} & {b:5s} : {len(groups[a] & groups[b])} patient(s) en commun")
"""),
        md("""
Le chevauchement est **0** : la contrainte est respectée. Les taux de positifs sont
stables entre les trois ensembles (~11,3-11,5 %), donc le découpage est représentatif.

## Conclusion du notebook

| Constat | Décision |
|---|---|
| Manquants codés `?` | lecture avec `na_values="?"`, catégorie `Unknown` |
| `weight` 96,9 % manquant, colonnes constantes | suppression |
| 2 423 séjours décès/hospice | suppression (cible non observable) |
| 16 773 patients multi-séjours | split groupé par patient |
| 11,2 % de positifs | PR-AUC, rappel, pondération de classes |
| Codes CIM-9 à forte cardinalité | regroupement en 11 chapitres cliniques |
"""),
    ]
    nb = nbf.v4.new_notebook(cells=cells, metadata=KERNEL)
    write_notebook(nb, "01_data_understanding.ipynb")


def build_02():
    cells = [
        md("""
# 02 — Préparation des données (Data Preparation)

Objectif : transformer les 50 colonnes brutes en une matrice numérique
**sans fuite**, avec un pipeline `sklearn` réutilisable en production.

Points traités :
1. nettoyage déjà vu (notebook 01) — rappel des volumes ;
2. ingénierie de variables (chapitres CIM-9, âge numérique, intensité de soins) ;
3. typage correct des identifiants de codes (catégoriels, pas numériques) ;
4. `ColumnTransformer` (imputation + standardisation + one-hot) ;
5. choix du seuil de regroupement des modalités rares ;
6. contrôle de l'équilibre des classes et du déséquilibre.
"""),
        code(COMMON),
        md("## 1. Variables construites"),
        code("""
train = pd.read_parquet(PROC / "train.parquet")
new_cols = ["age_midpoint", "readmitted_binary", "diag_1_chapter", "diag_2_chapter",
            "diag_3_chapter", "total_prior_visits", "meds_per_day", "labs_per_day"]
train[new_cols].describe(include="all").T
"""),
        code("""
train[["diag_1", "diag_1_chapter"]].drop_duplicates().head(12)
"""),
        md("""
Les codes CIM-9 bruts ont des centaines de modalités (`250.83`, `428`, `786.5`…).
Les regrouper en **11 chapitres cliniques** (approche de Strack et al., 2014) réduit la
dimensionnalité et rend les modèles linéaires interprétables. On ajoute aussi trois
chapitres pour les diagnostics secondaires : le profil de comorbidités compte autant
que le motif principal.

`age` est une tranche (`[70-80)`) : on la convertit en **milieu de tranche** pour obtenir
une variable numérique ordonnée exploitable par la régression.

## 2. Typage : les identifiants ne sont pas des nombres
"""),
        code("""
from src.features import ALL_FEATURES, CAT_COLS, NUM_COLS, ORD_COLS, prepare_frame

X_demo = prepare_frame(train)
X_demo[["admission_type_id", "discharge_disposition_id", "admission_source_id"]].head()
"""),
        md("""
`admission_type_id = 5` n'est pas « cinq fois plus » que `1` : ces codes sont des
**étiquettes**. Les laisser en numérique ferait croire à une relation linéaire absurde.
On les convertit en chaînes puis on les one-hot encode.

## 3. Le préprocesseur
"""),
        code("""
from src.features import build_preprocessor

prep = build_preprocessor()
prep
"""),
        code("""
X = X_demo[ALL_FEATURES]
Xt = prep.fit_transform(X)
print("matrice brute        :", X.shape)
print("matrice transformée  :", Xt.shape)
print("variables numériques :", len(NUM_COLS), "| catégorielles :", len(CAT_COLS), "| ordinales :", len(ORD_COLS))
"""),
        md("""
deux réglages importants :

- **`OneHotEncoder(min_frequency=40)`** : les modalités vues moins de 40 fois sont
  fusionnées en `infrequent_sklearn`. Sans cela, `medical_specialty` (~70 modalités)
  et les codes de sortie créent des colonnes quasi vides qui font sur-apprendre.
- **`OrdinalEncoder` pour `A1Cresult` et `max_glu_serum`** : ces variables ont un ordre
  naturel (non mesuré < normal < >7 < >8). Les traiter comme nominales détruirait
  l'information de gravité ; les traiter comme numériques serait faux (« non mesuré »
  n'est pas zéro).
"""),
        md("## 4. Imputation des variables ordinales : l'absence est informative"),
        code("""
print(train["A1Cresult"].value_counts(dropna=False))
print()
print(train["max_glu_serum"].value_counts(dropna=False))
"""),
        md("""
`A1Cresult` est manquant pour ~83 % des séjours : le médecin n'a **pas prescrit** le test.
Ce n'est pas une donnée perdue au hasard (MAR/MNAR). On code donc l'absence comme une
catégorie à part entière `Not measured`, et non par la médiane.

## 5. Équilibre des classes et poids
"""),
        code("""
counts = train["readmitted_binary"].value_counts()
ratio = counts[0] / counts[1]
print(counts.to_frame("effectif"))
print(f"ratio de déséquilibre : {ratio:.2f} : 1")
print(f"poids 'balanced' : classe 0 = {len(train) / (2 * counts[0]):.3f}, "
      f"classe 1 = {len(train) / (2 * counts[1]):.3f}")
"""),
        md("""
Avec un ratio ~7,8:1,`class_weight="balanced"` revient à donner ~7,8 fois plus de poids
à un séjour réadmis. C'est indispensable pour un usage de dépistage : manquer un patient
à risque (faux négatif) coûte plus cher qu'un appel de suivi inutile (faux positif).

## 6. Contrôle : aucune statistique du test n'entre dans l'apprentissage
"""),
        code("""
val = pd.read_parquet(PROC / "val.parquet")
test = pd.read_parquet(PROC / "test.parquet")

prep_check = build_preprocessor()
prep_check.fit(train[ALL_FEATURES])          # ajusté UNIQUEMENT sur train
Z_val = prep_check.transform(val[ALL_FEATURES])
print("transform val sans réajustement :", Z_val.shape)
print("médiane apprise (num_medications) :", prep_check.named_transformers_["num"]
      .named_steps["imputer"].statistics_[NUM_COLS.index("num_medications")])
print("médiane observée dans le test     :", float(test["num_medications"].median()))
"""),
        md("""
La médiane utilisée pour imputer le test est celle apprise sur le **train**
(15 médicaments) ; ici celle du test est identique, mais la règle compte : le test est
transformé par le préprocesseur ajusté sur le train, jamais l'inverse. Ce préprocesseur
est un objet d'entraînement, sauvegardé avec le modèle (`models/preprocessor.joblib`).

## Conclusion

La préparation produit une matrice dense de 201 colonnes, entièrement numérique,
ajustée sur le seul train, et sérialisable. Les décisions structurantes
(suppression des séjours non réobservables, chapitres CIM-9, `Not measured`,
`Unknown`, `min_frequency=40`) sont toutes justifiées par une propriété du données,
pas par un score de test.
"""),
    ]
    nb = nbf.v4.new_notebook(cells=cells, metadata=KERNEL)
    write_notebook(nb, "02_data_preparation.ipynb")


def build_03():
    cells = [
        md("""
# 03 — Modélisation supervisée : réadmission < 30 jours

Six modèles sont comparés sur exactement les mêmes données et le même split :
Dummy (référence), régression logistique, SVM linéaire, KNN sur ACP(30),
HistGradientBoosting et RandomForest.

Protocole :
- **entraînement** sur `train`, **tuning** par validation croisée groupée par patient (3 folds) ;
- **seuil** choisi sur `val` (F1 max sous contrainte de rappel ≥ 0,60) ;
- **évaluation finale** sur `test`, consulté une seule fois.

Ce notebook recharge les scores précalculés par `python -m src.run_pipeline`.
"""),
        code(COMMON),
        code("""
comp = pd.read_csv(REP / "model_comparison.csv")
comp.round(4)
"""),
        code('show("09_model_comparison")'),
        md("""
## 1. Lecture des résultats

Le tableau ci-dessus est trié par PR-AUC de test. Rappels de lecture :
- **PR-AUC** est la métrique de référence ici (classe minoritaire, 11 % de positifs).
  Le hasard donnerait ≈ 0,11 ; un bon modèle se situe autour de 0,20-0,24.
- **ROC-AUC** reste utile pour comparer le pouvoir discriminant global (hasard = 0,50).
- Un ROC-AUC **> 0,85** doit alerter : sur ce jeu, c'est presque toujours une fuite
  (split aléatoire au lieu de split par patient).
"""),
        code("""
best = METRICS["binary"]["selected_model"]
pd.Series(METRICS["binary"][best]["test"]).to_frame(f"test — {best}")
"""),
        code("""
val_m = {k: v["val"] for k, v in METRICS["binary"].items() if k != "selected_model"}
rows = []
for name, m in val_m.items():
    t = METRICS["binary"][name]["test"]
    rows.append({"modèle": name,
                 "PR-AUC val": m["pr_auc"], "PR-AUC test": t["pr_auc"],
                 "ROC-AUC val": m["roc_auc"], "ROC-AUC test": t["roc_auc"],
                 "rappel test": t["recall"], "précision test": t["precision"],
                 "seuil": METRICS["binary"][name]["threshold"],
                 "règle": METRICS["binary"][name]["threshold_rule"]})
pd.DataFrame(rows).round(4)
"""),
        md("""
L'écart validation/test reste faible (< 0,02) : pas de sur-apprentissage visible.
Le modèle retenu est celui qui maximise la **PR-AUC de validation** — jamais le test.

## 2. Courbes ROC et précision-rappel
"""),
        code('show("10_roc_curves")'),
        code('show("11_pr_curves")'),
        md("""
Les courbes PR sont plus parlantes que les ROC ici : à rappel 0,60, la précision
tombe souvent sous 0,25. C'est attendu et **ce n'est pas un échec** : dépister 60 % des
réadmissions avec un quart de fausses alertes est cliniquement utile si l'action
déclenchée est un appel de suivi peu coûteux.

## 3. Matrice de confusion et calibration
"""),
        code('show("12_confusion_binary")'),
        code('show("13_calibration")'),
        md("""
La courbe est **monotone** (le classement est donc bon) mais **nettement au-dessous de la
diagonale** : les probabilités prédites (0,24 à 0,70) surestiment fortement la fréquence
observée (0,04 à 0,27). Le score doit donc être lu comme un **risque relatif**, pas comme
un pourcentage de réadmission. Pour un usage clinique affichant « 45 % de risque », une
**recalibration** (Platt ou isotonique) serait indispensable — c'est une limite assumée du
prototype, pas un défaut caché.

## 4. Sensibilité au seuil (calculée ici, en direct)
"""),
        code("""
from src.evaluation import binary_metrics

preds = pd.read_parquet(REP / "preds" / "binary_test_scores.parquet")
y = preds["y_true"].to_numpy()
scores = preds[best].to_numpy()

rows = []
for thr in np.arange(0.10, 0.81, 0.05):
    m = binary_metrics(y, scores, thr)
    rows.append({"seuil": round(thr, 2), "précision": m["precision"],
                 "rappel": m["recall"], "F1": m["f1"], "alertes (%)": m["predicted_positive_rate"]})
curve = pd.DataFrame(rows)
curve.round(3)
"""),
        code("""
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(curve["seuil"], curve["précision"], "o-", label="précision")
ax.plot(curve["seuil"], curve["rappel"], "s-", label="rappel")
ax.plot(curve["seuil"], curve["F1"], "^-", label="F1")
ax.axvline(METRICS["binary"][best]["threshold"], color="k", ls="--", label="seuil retenu")
ax.set_xlabel("seuil"); ax.set_ylabel("score"); ax.legend(); ax.set_title("Compromis précision / rappel")
plt.show()
"""),
        md("""
Le seuil retenu (F1 max avec rappel ≥ 0,60) signale **39 % des séjours** pour **60 % des
réadmissions** détectées. Si l'hôpital veut ne rater personne, il faut descendre vers 0,35 :
le rappel monte à 89 %, mais **74 % des séjours** sont alors signalés — aucun programme de
suivi ne peut absorber ce volume. À l'inverse, monter le seuil réduit les appels au prix du
rappel. C'est ce curseur, et non le F1, qui décide de l'usage réel.

## 5. Interprétation des variables
"""),
        code('show("14_feature_importance")'),
        md("""
La régression logistique de référence donne le **sens des effets** sur les variables
continues standardisées (les modalités one-hot rares sont exclues : leurs coefficients
extrêmes écraseraient l'échelle) :
- **augmentent** le risque : hospitalisations antérieures (+0,29), total des visites
  antérieures (+0,13), nombre de diagnostics (+0,09) ;
- **réduisent** légèrement le risque : visites en ambulatoire (−0,07), durée du séjour
  et densité médicamenteuse par jour.

Aucun coefficient ne dépasse 0,3 : aucun facteur ne suffit seul, ce qui explique le
plafond de performance du problème.
"""),
        code('show("14b_permutation_importance")'),
        md("""
Le modèle retenu n'étant pas linéaire (histogrammes de gradient), on lit aussi
l'**importance par permutation** : de combien la PR-AUC chute-t-on quand on mélange une
variable ? `number_inpatient` (hospitalisations dans l'année écoulée) domine massivement,
suivie de `total_prior_visits`, `diabetesMed`, l'âge et le nombre de laboratoires. Conforme
au domaine : **l'historique d'utilisation prime sur la biologie instantanée**.

## Conclusion

| Élément | Valeur observée |
|---|---|
| Meilleur modèle | HistGradientBoosting (PR-AUC validation) |
| ROC-AUC test | 0,674 |
| PR-AUC test | 0,233 (hasard ≈ 0,113) |
| Rappel <30 j au seuil retenu | 0,599 |
| Précision | 0,176 |
| Seuil retenu | 0,484 |

Le message à retenir : **un score modeste est normal** sur ce jeu ; les articles de
référence plafonnent autour de 0,68 de ROC-AUC. La valeur vient de la rigueur du
protocole (split patient, seuil validé, absence de fuite), pas d'un chiffre spectaculaire.
"""),
    ]
    nb = nbf.v4.new_notebook(cells=cells, metadata=KERNEL)
    write_notebook(nb, "03_supervised_binary.ipynb")


def build_04():
    cells = [
        md("""
# 04 — Apprentissage non supervisé : profils de patients

Objectif du sujet : identifier des **profils de patients** (segmentation), pas des séjours.
Chaque patient est donc représenté par son **premier séjour** du train (un patient = une
ligne), puis projeté dans un espace ACP(10).

Trois méthodes sont comparées :
- **K-Means** (k balayé de 2 à 10, choix par silhouette **restreint à k ∈ [3, 7]** :
  le sujet parle de « profils de patients », on ne cherche ni 2 groupes grossiers
  ni une sur-segmentation en 10 classes) ;
- **CAH de Ward** sur un échantillon de 5 000 patients (le coût est O(n²), impossible
  sur 42 000 patients), puis affectation de tous les patients au centroïde le plus proche ;
- **DBSCAN** sur ACP(5), avec balayage de `eps`.
"""),
        code(COMMON),
        md("## 1. K-Means : choix de k"),
        code('show("18_elbow")'),
        code('show("19_silhouette")'),
        code("""
scan = pd.DataFrame(METRICS["clustering"]["kmeans_scan"])
scan["silhouette"] = scan["silhouette"].round(4)
scan
"""),
        md("""
L'inertie décroît mécaniquement avec k : le coude indique la zone utile.
La silhouette arbitre, mais uniquement sur `k ∈ [3, 7]`. En dehors de cette plage, la
silhouette récompense des découpages dégénérés (k = 2 regroupe tout, k = 10 isole des
micro-groupes). Sur des données de santé tabulaires, des valeurs de silhouette autour de
**0,10-0,25** sont normales : les patients ne forment pas des groupes séparés dans
l'espace, ils se répartissent le long d'un continuum de gravité. On retient donc
`k = argmax(silhouette)` sur cette plage et on l'assume, sans prétendre à des frontières nettes.

Ici la courbe est presque plate (0,128 à k = 3, 0,135 à k = 7) : **aucun k ne s'impose**.
C'est le résultat attendu sur un continuum, et on le dit plutôt que de surinterpréter
un maximum de 0,007.
"""),
        md("## 2. Profils des segments"),
        code("""
prof = pd.read_csv(REP / "cluster_profiles.csv").set_index("cluster")
prof.round(3)
"""),
        code('show("21_pca_clusters")'),
        code('show("22_cluster_profiles")'),
        md("""
Lecture des segments (les libellés sont générés dans `src/clustering.py::describe_clusters`) :
- le risque maximal (**15,0 %**) est porté par le segment **C3** : beaucoup de visites
  antérieures (5,0 en moyenne) et 1,35 hospitalisation passée, *malgré* des séjours
  courts — c'est la cible prioritaire d'un programme de suivi ;
- les séjours les plus longs (**C2**, 8,1 jours) ne dépassent pas 10,5 % : la durée seule
  n'explique pas le risque ;
- les segments **C0** et **C5** (séjours très courts, peu d'antécédents) restent sous 7 % ;
- les segments intermédiaires diffèrent surtout par le nombre de laboratoires et de
  diagnostics, donc par la lourdeur du bilan réalisé.

Le taux de réadmission par segment est la validation *externe* de la segmentation :
même si K-Means n'a jamais vu la cible, les segments doivent ordonner le risque.
"""),
        code("""
import joblib
from src.features import ALL_FEATURES, prepare_frame

first = (pd.read_parquet(PROC / "train.parquet")
         .sort_values("encounter_id")
         .groupby("patient_nbr", as_index=False).first())
cluster_prep = joblib.load(ROOT / "models" / "cluster_preprocessor.joblib")
cluster_pca = joblib.load(ROOT / "models" / "cluster_pca10.joblib")
cluster_model = joblib.load(ROOT / "models" / "cluster_kmeans.joblib")
cluster_names = METRICS["clustering"]["kmeans"]["names"]
cluster_x = prepare_frame(first)[ALL_FEATURES]
cluster_z = cluster_pca.transform(cluster_prep.transform(cluster_x))
seg = pd.DataFrame({
    "patient_nbr": first["patient_nbr"].to_numpy(),
    "segment": [cluster_names[str(c)] for c in cluster_model.predict(cluster_z)],
    "readmitted": first["readmitted"].to_numpy(),
})
seg.groupby("segment")["readmitted"].value_counts(normalize=True).unstack().round(3)
"""),
        md("""
## 3. CAH (Ward)
"""),
        code('show("20_dendrogram")'),
        code("""
cah_prof = pd.DataFrame(METRICS["clustering"]["cah"]["profiles"]).set_index("cluster")
cah_prof.round(3)
"""),
        md("""
Le dendrogramme (tronqué aux 25 dernières fusions) montre les sauts de distance qui
justifient la coupure retenue. La CAH confirme la structure de K-Means : mêmes
oppositions durée / volume de soins. Sa complexité la réserve à l'exploration.
"""),
        md("## 4. DBSCAN : un résultat négatif instructif"),
        code("""
db = pd.DataFrame(METRICS["clustering"]["dbscan"])
db.round(3)
"""),
        md("""
DBSCAN ne trouve **aucune structure de densité** exploitable : soit un unique cluster
massif + beaucoup de bruit, soit des dizaines de micro-clusters. Ce n'est pas un bug,
c'est une information : les patients forment un **continuum**, pas des îlots denses.
Dans une soutenance, présenter ce résultat négatif *avec* l'explication vaut mieux
que de forcer `eps` jusqu'à obtenir un découpage illusoire.

## 5. Validation croisée de la segmentation
"""),
        code("""
first = pd.read_parquet(PROC / "train.parquet").sort_values("encounter_id") \\
    .groupby("patient_nbr", as_index=False).first()
merged = first.merge(seg, on="patient_nbr")
merged.groupby("segment")[["time_in_hospital", "num_medications", "number_inpatient",
                           "age_midpoint"]].mean().round(2)
"""),
        md("""
Les moyennes par segment sont cohérentes avec les profils appris : la segmentation est
stable et raconte une histoire clinique lisible (patients chroniques lourds vs séjours
ponctuels légers).

## Conclusion

- K-Means avec `k` choisi par silhouette fournit des segments interprétables (valeur exacte dans `metrics.json`).
- CAH confirme la structure sur un échantillon.
- DBSCAN échoue → les données sont un continuum, résultat rapporté honnêtement.
- La segmentation **n'utilise jamais la cible** : le lien avec la réadmission est une
  validation, pas un objectif.
"""),
    ]
    nb = nbf.v4.new_notebook(cells=cells, metadata=KERNEL)
    write_notebook(nb, "04_unsupervised.ipynb")


def build_05():
    cells = [
        md("""
# 05 — Patients similaires (KNN) et équité du modèle

Le sujet autorise, pour le volet C, un **système de patients similaires** à la place
d'un système de recommandation. C'est ce qu'on construit ici :

1. chaque patient est décrit par 10 variables numériques + 5 catégorielles ;
2. ACP(10) puis **plus proches voisins** (k = 10) dans le train ;
3. le **risque d'un patient** = taux de réadmission de ses 10 voisins, pondéré par la proximité ;
4. on évalue ce score comme un classifieur (ROC-AUC) et on mesure la cohérence clinique
   du voisinage (même chapitre CIM-9).

Puis on conduit l'**analyse d'équité** : le modèle est-il aussi performant pour les
hommes et les femmes, pour tous les groupes ethniques, toutes les tranches d'âge ?
"""),
        code(COMMON),
        md("## 1. Performance du score de voisinage"),
        code("""
sim = METRICS["similarity"]
pd.Series({k: v for k, v in sim.items() if k != "example_scores"}).to_frame("valeur")
"""),
        code("show('24_neighbor_risk')"),
        md("""
Un score de voisinage est par nature plus grossier qu'un modèle supervisé : il ne peut
prendre qu'autant de valeurs que de combinaisons d'issues voisines. On l'a donc **pondéré
par la distance** (`poids = 1 / (distance + 1e-3)`) : un voisin très proche pèse plus
qu'un voisin à la limite du voisinage. Le score devient continu, mais l'AUC reste proche
de **0,54** : le voisinage ne prédit pas finement la réadmission. Son intérêt est
**explicatif** — on peut montrer au clinicien *qui* sont les patients semblables et ce
qu'ils sont devenus — pas concurrentiel face au modèle supervisé (AUC 0,67).
"""),
        code('show("25_similarity_distance")'),
        md("""
La distance moyenne au voisin le plus proche diffère peu selon l'issue : les patients
réadmis ne sont pas « isolés » dans l'espace. Le voisinage capture donc une proximité
de profil, pas une simple proximité de gravité.

## 2. Cohérence clinique du voisinage
"""),
        code("""
print(f"part des 10 voisins partageant le même chapitre CIM-9 principal : "
      f"{METRICS['similarity']['same_chapter_precision']:.1%}")
print(f"distance moyenne aux voisins : {METRICS['similarity']['mean_distance']}")
"""),
        md("""
**27 %** des voisins partagent le même chapitre CIM-9 principal, contre **17 %** attendus
au hasard (somme des fréquences au carré des chapitres sur le test). Le voisinage est donc
cliniquement cohérent — 1,6 fois le hasard — sans être une simple duplication du diagnostic.

## 3. Équité : définitions
"""),
        code("""
fair = pd.read_csv(REP / "fairness.csv")
fair.round(4)
"""),
        md("""
Chaque ligne donne, pour un sous-groupe :
- **n** : effectif (les groupes < 100 sont écartés : IC trop larges) ;
- **prévalence** : taux réel de réadmission dans le groupe ;
- **rappel** : part des vrais réadmis détectés, avec **IC à 95 % par bootstrap**
  (500 rééchantillonnages) ;
- **précision**, **F1**, **AUC**, **taux d'alertes**.

La question d'équité n'est pas « les taux sont-ils égaux ? » (les prévalences diffèrent
légitimement) mais « à profil comparable, le modèle détecte-t-il aussi bien ? ».
"""),
        code("""
piv = fair.pivot_table(index="group", columns="attribute", values="recall")
piv.round(3)
"""),
        code("""
gaps = METRICS["fairness"]["max_recall_gap"]
pd.Series(gaps).to_frame("écart max de rappel").round(4)
"""),
        code('show("23_fairness_gender")'),
        code('show("23_fairness_race")'),
        md("""
Interprétation :
- l'écart de rappel entre hommes et femmes est de l'ordre de **7 points** (≈ 0,63 vs
  ≈ 0,56), et les IC à 95 % ne se recoupent pas : l'écart est **statistiquement robuste** ;
- **l'écart le plus fort concerne l'âge** (0,23) : les 20-30 ans sont détectés à 0,74,
  les 40-50 ans à 0,51. Mais les classes jeunes comptent peu de séjours et leurs IC sont
  très larges ;
- chez les groupes ethniques, l'écart robuste est de 0,17 (Hispaniques 0,74 vs Blancs
  0,61) ; le groupe `Other` (n = 270) chute à 0,375 avec un IC de [0,18 ; 0,58], donc
  ininterprétable seul.

Les écarts affichés dans `metrics.json` sont calculés **uniquement sur les groupes
d'au moins 300 séjours** : un groupe de 100 patients produit un rappel si instable
qu'il gonflerait artificiellement le « pire écart ».

C'est exactement le débat « fairness through unawareness » : retirer `race` ne suffit pas,
car `payer_code` et `medical_specialty` en sont des proxys.

## 4. Vérification par bootstrap (calcul en direct)
"""),
        code("""
from src.evaluation import bootstrap_ci
from sklearn.metrics import recall_score

test = pd.read_parquet(PROC / "test.parquet").reset_index(drop=True)
preds = pd.read_parquet(REP / "preds" / "binary_test_scores.parquet")
best = METRICS["binary"]["selected_model"]
thr = METRICS["binary"][best]["threshold"]
y_hat = (preds[best].to_numpy() >= thr).astype(int)
y = preds["y_true"].to_numpy()

for grp in ["Female", "Male"]:
    m = (test["gender"] == grp).to_numpy()
    lo, hi = bootstrap_ci(y[m], y_hat[m], lambda a, b: recall_score(a, b, zero_division=0), n_boot=300)
    print(f"{grp:7s} rappel = {recall_score(y[m], y_hat[m], zero_division=0):.3f} "
          f"[{lo:.3f} ; {hi:.3f}]  n = {m.sum():,}")
"""),
        md("""
Les intervalles ne se recoupent pas : l'écart d'environ sept points entre femmes et
hommes est **statistiquement robuste**. Il ne traduit pas un biais direct (le genre
n'entre pas dans un calcul différencié) mais un seuil unique appliqué à des distributions
de risque différentes. Pour les groupes ethniques à petit effectif, l'IC très large
impose la prudence dans la communication.

## 5. Recommandations d'équité
1. Ne pas seuil-unique : envisager un **seuil par sous-groupe** si l'objectif est
   l'égalité de rappel — au prix d'une baisse de précision globale.
2. Documenter les disparités dans la fiche modèle (notebook 06).
3. Surveiller en production : rappel par groupe à chaque réentraînement.
4. Ne jamais utiliser `race` comme variable décisionnelle ; l'utiliser uniquement
   en audit.

## Conclusion

Le système de patients similaires apporte une **explicabilité par l'exemple**,
complémentaire du modèle supervisé. L'analyse d'équité montre des écarts réels — environ
7 points de rappel entre femmes et hommes, avec des IC disjoints, et un écart maximal sur
l'âge (0,23) — mesurables et reproductibles. Ils sont modestes à l'échelle d'un problème de
santé publique, mais il faut les **documenter et les surveiller**, pas les masquer.
"""),
    ]
    nb = nbf.v4.new_notebook(cells=cells, metadata=KERNEL)
    write_notebook(nb, "05_similarity_fairness.ipynb")


def build_06():
    cells = [
        md("""
# 06 — Évaluation finale, limites et déploiement

Ce dernier notebook rassemble :
1. la classification **3 classes** (`NO` / `>30` / `<30`) ;
2. la **régression** de la durée de séjour ;
3. l'analyse du **coût des erreurs** (faux positifs vs faux négatifs) ;
4. les **limites** du jeu de données et du modèle ;
5. le **déploiement** (Streamlit) et la **fiche modèle**.
"""),
        code(COMMON),
        md("## 1. Classification 3 classes"),
        code("""
multi = METRICS["multiclass"]
rows = []
for name in ["Régression logistique", "HistGradientBoosting"]:
    if name in multi:
        v, t = multi[name]["val"], multi[name]["test"]
        rows.append({"modèle": name, "exactitude val": v["accuracy"], "exactitude test": t["accuracy"],
                     "F1 macro test": t["f1_macro"], "F1 pondéré test": t["f1_weighted"],
                     "AUC OVR macro": t.get("roc_auc_ovr_macro")})
pd.DataFrame(rows).round(4)
"""),
        code("""
best_m = multi["selected_model"]
pd.DataFrame(multi[best_m]["test"]["per_class"]).T
"""),
        code('show("15_multiclass_confusion")'),
        md("""
La classe `<30` reste la plus difficile (F1 ≈ 0,20-0,30) ; `NO` est facile.
Le modèle confond surtout `>30` et `NO` : c'est logique, la frontière clinique entre
« jamais réadmis » et « réadmis tardivement » est floue à la sortie d'hospitalisation.

**Décision de conception** : pour l'usage opérationnel, on préfère le **binaire <30 j**
(notebook 03), car c'est la question à laquelle l'hôpital peut réagir (programme de
transition à 30 jours). Le multiclasse sert à la compréhension, pas à la décision.
"""),
        md("## 2. Régression de la durée de séjour"),
        code("""
reg = METRICS["regression"]
rows = []
for name in reg:
    if name == "selected_model":
        continue
    rows.append({"modèle": name, **{f"{k} (test)": v for k, v in reg[name]["test"].items()},
                 "RMSE val": reg[name]["val"]["rmse"]})
pd.DataFrame(rows).round(3)
"""),
        code('show("16_pred_vs_actual")'),
        code('show("17_residuals")'),
        md("""
Lecture :
- le modèle bat la baseline « moyenne » (RMSE ≈ 2,9 j, soit l'écart-type de la cible)
  avec un **RMSE ≈ 2,20 j** et une **MAE ≈ 1,65 j** ;
- le **R² ≈ 0,45** : la durée de séjour est donc bien mieux expliquée que le risque de
  réadmission (AUC 0,67), parce qu'elle dépend de variables directement présentes dans
  le fichier (nombre de procédures, de laboratoires, de médicaments) ;
- les résidus sont bornés (la cible est 1-14 j) et asymétriques : le modèle sous-estime
  les très longs séjours, classique en régression sur variable discrète bornée.

**Honnêteté** : prédire la durée à ±2 jours n'a pas d'utilité clinique directe ;
l'exercice vise à démontrer la maîtrise du pipeline de régression. On le dit.
"""),
        md("## 3. Coût des erreurs"),
        code("""
best = METRICS["binary"]["selected_model"]
t = METRICS["binary"][best]["test"]
fp, fn = t["fp"], t["fn"]
C_FN, C_FP = 500, 20   # € : réadmission évitable vs appel de suivi inutile

cost_model = fn * C_FN + fp * C_FP
cost_none = int(t["fn"] + t["tp"]) * C_FN     # aucun suivi : toutes les réadmissions ratées
cost_all = int(t["fp"] + t["tn"]) * C_FP      # suivi pour tous
n_test = int(t["tn"] + t["fp"] + t["fn"] + t["tp"])
seuil_prix_appel = fn * C_FN / max(1, n_test - fp)

print(f"coût par appel au-delà duquel le ciblage devient plus économique : "
      f"{seuil_prix_appel:.0f} €")

pd.DataFrame({
    "stratégie": ["Modèle (seuil retenu)", "Aucun suivi", "Suivi pour tous"],
    "coût estimé (€)": [cost_model, cost_none, cost_all],
}).style.format({"coût estimé (€)": "{:,.0f}"})
"""),
        md("""
Avec 500 € par réadmission évitable et 20 € par appel, le modèle réduit le coût d'un
facteur ~2 par rapport à l'absence de suivi. Mais un suivi universel resterait moins
cher en euros à ce prix de l'appel : le ciblage ne devient plus économique qu'au-delà
d'un certain coût unitaire, ou — argument décisif en pratique — lorsque l'équipe de
suivi a une **capacité limitée** et ne peut pas appeler tout le monde.

Ces chiffres sont illustratifs : l'important est la démarche (matrice de coûts explicite,
seuil de rentabilité calculé) et la sensibilité au seuil de décision (notebook 03).
"""),
        md("## 4. Limites"),
        code("""
limites = pd.DataFrame([
    ("Ancienneté", "Données 1999-2008 : pratiques et traitements ont évolué (SGLT2, GLP-1 absents)."),
    ("Population", "130 hôpitaux américains : biais de recrutement, peu de transferts."),
    ("Cible", "`readmitted` ne distingue pas réadmission planifiée et urgence."),
    ("Variables absentes", "Pas de biologie détaillée, pas de statut socio-économique, pas de observance."),
    ("Cardinalité", "Codes CIM-9 regroupés en chapitres : perte de granularité."),
    ("Équité", "Disparités ethniques partiellement expliquées par des proxys d'accès aux soins."),
    ("Calibration SVM", "La marge du SVM linéaire n'est pas une probabilité ; la régression logistique si."),
], columns=["limite", "description"])
limites
"""),
        md("""
## 5. Déploiement
"""),
        code("""
readme = (ROOT / "README.md").read_text(encoding="utf-8")
print(readme[:1500])
"""),
        md("""
La démo Streamlit (`app/streamlit_app.py`) propose 4 onglets :
**risque**, **patients similaires**, **segment**, **équité**. Elle charge les artefacts
sauvegardés (`models/*.joblib`) — aucun réentraînement au démarrage.

En production réelle, il faudrait ajouter : journalisation des prédictions,
surveillance de dérive (PSI sur les variables), réentraînement périodique,
validation clinique prospective, et conformité RGPD (données de santé).

## 6. Fiche modèle (model card)
"""),
        code("""
card = {
    "nom": "Prédiction de réadmission < 30 jours — diabète",
    "version": "1.0",
    "modèle": METRICS["binary"]["selected_model"],
    "données": "UCI 296, 1999-2008, 130 hôpitaux US",
    "split": "60/20/20 groupé par patient_nbr (chevauchement = 0)",
    "métriques_test": {k: METRICS["binary"][METRICS["binary"]["selected_model"]]["test"][k]
                       for k in ["roc_auc", "pr_auc", "recall", "precision", "f1"]},
    "seuil": METRICS["binary"][METRICS["binary"]["selected_model"]]["threshold"],
    "usage_prévu": "aide au ciblage d'un programme de transition ville-hôpital",
    "usage_interdit": "refus de soins, décision administrative, substitution au jugement clinique",
    "équité": METRICS["fairness"]["max_recall_gap"],
}
pd.Series(card).to_frame("valeur")
"""),
        md("""
## Conclusion générale

Le projet couvre la chaîne complète : compréhension, préparation sans fuite,
classification binaire et multiclasse, régression, segmentation, similarité, équité,
déploiement. Les performances sont **honnêtes et cohérentes avec la littérature**.
La valeur du travail tient autant aux résultats qu'aux **précautions méthodologiques**
explicitées à chaque étape.
"""),
    ]
    nb = nbf.v4.new_notebook(cells=cells, metadata=KERNEL)
    write_notebook(nb, "06_evaluation_deployment.ipynb")


if __name__ == "__main__":
    build_01()
    build_02()
    build_03()
    build_04()
    build_05()
    build_06()
    print("6 notebooks écrits dans", NB_DIR)
