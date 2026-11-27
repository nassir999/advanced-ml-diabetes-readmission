"""Injecte les résultats réels du pipeline dans la section « Résultats clés » du README."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
README = ROOT / "README.md"

M = json.loads((REP / "metrics.json").read_text(encoding="utf-8"))
BIN = M["binary"]
BEST = BIN["selected_model"]
T = BIN[BEST]["test"]
RG = M["regression"]
BREG = RG.get("selected_model")
MULTI = M["multiclass"]
BMULTI = MULTI.get("selected_model")
CL = M["clustering"]
SIM = M["similarity"]

lines = [
    "### Dépistage de la réadmission < 30 jours",
    "",
    f"- Modèle retenu (PR-AUC de validation) : **{BEST}**",
    f"- ROC-AUC test : **{T['roc_auc']:.3f}** · PR-AUC test : **{T['pr_auc']:.3f}** "
    f"(hasard ≈ {M['splits']['positive_rate']['test']:.2f})",
    f"- Rappel < 30 j : **{T['recall']:.3f}** · Précision : **{T['precision']:.3f}** · "
    f"F1 : **{T['f1']:.3f}** au seuil **{T['threshold']:.3f}**",
    f"- {100 * T['predicted_positive_rate']:.1f} % des séjours signalés "
    f"({T['tp']:,} vrais positifs, {T['fp']:,} faux positifs, {T['fn']:,} faux négatifs)",
    f"- Chevauchement de patients train/test : **{M['splits']['patient_overlap']['train_test']}**",
    "",
    "### Autres volets",
    "",
    f"- Multiclasse 3 classes ({BMULTI}) : exactitude "
    f"{MULTI[BMULTI]['test']['accuracy']:.3f}, F1 macro {MULTI[BMULTI]['test']['f1_macro']:.3f}",
    f"- Régression de la durée ({BREG}) : RMSE {RG[BREG]['test']['rmse']:.2f} j, "
    f"R² {RG[BREG]['test']['r2']:.3f}",
    f"- Segmentation K-Means : k = {CL['k_selected']}, profils interprétables "
    "(`reports/cluster_profiles.csv`)",
    f"- Patients similaires : ROC-AUC du voisinage {SIM['auc_neighbors']:.3f}, "
    f"cohérence diagnostique {100 * SIM['same_chapter_precision']:.0f} %",
    "- Équité : écarts maximaux de rappel — "
    + ", ".join(f"{k} {v:.3f}" for k, v in M["fairness"]["max_recall_gap"].items()),
    "",
    "Toutes les valeurs proviennent de `reports/metrics.json` (régénérable par "
    "`python -m src.run_pipeline`).",
]

block = "\n".join(lines)
text = README.read_text(encoding="utf-8")
start = text.index("<!-- RESULTS -->") + len("<!-- RESULTS -->")
end = text.index("<!-- /RESULTS -->")
README.write_text(text[:start] + "\n" + block + "\n" + text[end:], encoding="utf-8")
print("README mis à jour avec les résultats réels.")
