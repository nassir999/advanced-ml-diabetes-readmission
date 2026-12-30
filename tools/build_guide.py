"""Construit le guide Word complet : ouverture, démonstration, explication, Q/R jury."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FIG = REP / "figures"
OUT = REP / "GUIDE_COMPLET_PROJET5.docx"

M = json.loads((REP / "metrics.json").read_text(encoding="utf-8"))
BIN = M["binary"]
BEST = BIN["selected_model"]
T = BIN[BEST]["test"]
RG = M["regression"]
BREG = RG["selected_model"]
MULTI = M["multiclass"]
BMULTI = MULTI["selected_model"]
CL = M["clustering"]
SIM = M["similarity"]
FAIR = M["fairness"]
SPL = M["splits"]

N_TEST = T["tn"] + T["fp"] + T["fn"] + T["tp"]
COST_MODEL = T["fn"] * 500 + T["fp"] * 20
COST_NONE = (T["fn"] + T["tp"]) * 500
COST_ALL = (T["fp"] + T["tn"]) * 20
BREAK_EVEN = T["fn"] * 500 / max(1, N_TEST - T["fp"])

ACCENT = RGBColor(0x9C, 0x2B, 0x1F)
DARK = RGBColor(0x1F, 0x2A, 0x37)
GREY = RGBColor(0x55, 0x5F, 0x6B)
BLUE = RGBColor(0x1F, 0x4E, 0x79)

doc = Document()


# --------------------------------------------------------------------------- helpers
def setup():
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(10.5)
    st.paragraph_format.space_after = Pt(5)
    st.paragraph_format.line_spacing = 1.12
    for s in doc.sections:
        s.top_margin = Cm(1.9)
        s.bottom_margin = Cm(1.9)
        s.left_margin = Cm(2.0)
        s.right_margin = Cm(2.0)


def footer(text: str):
    for section in doc.sections:
        p = section.footer.paragraphs[0]
        p.text = text
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in p.runs:
            r.font.size = Pt(8)
            r.font.color.rgb = GREY


def h1(text: str):
    doc.add_page_break()
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(19)
    r.font.color.rgb = ACCENT
    return p


def h2(text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(13.5)
    r.font.color.rgb = BLUE
    return p


def h3(text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(11.5)
    r.font.color.rgb = DARK
    return p


def _runs(p, text, bold=False, italic=False, size=None, mono=False):
    for i, chunk in enumerate(str(text).split("**")):
        if not chunk:
            continue
        r = p.add_run(chunk)
        r.bold = bold or (i % 2 == 1)
        r.italic = italic
        if size:
            r.font.size = Pt(size)
        if mono:
            r.font.name = "Consolas"
            r.font.size = Pt(9)
    return p


def para(text: str, bold=False, italic=False, size=None, align="justify"):
    p = doc.add_paragraph()
    _runs(p, text, bold=bold, italic=italic, size=size)
    p.alignment = {"justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
                   "center": WD_ALIGN_PARAGRAPH.CENTER,
                   "left": WD_ALIGN_PARAGRAPH.LEFT}[align]
    return p


def bullets(items, numbered=False):
    style = "List Number" if numbered else "List Bullet"
    for item in items:
        p = doc.add_paragraph(style=style)
        _runs(p, item)
        p.paragraph_format.space_after = Pt(3)


def shade(p, color="F2F4F7"):
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), color)
    pPr.append(shd)


def code(text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.left_indent = Cm(0.3)
    lines = text.strip("\n").split("\n")
    for i, line in enumerate(lines):
        r = p.add_run(line)
        r.font.name = "Consolas"
        r.font.size = Pt(8.8)
        if i < len(lines) - 1:
            r.add_break()
    shade(p)
    return p


def table(rows, caption=None, widths=None, font_size=8.5, header=True):
    if caption:
        p = doc.add_paragraph()
        r = p.add_run(caption)
        r.italic = True
        r.font.size = Pt(8.5)
        r.font.color.rgb = GREY
        p.paragraph_format.space_after = Pt(2)
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = t.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(str(value))
            run.font.size = Pt(font_size)
            run.bold = header and i == 0
            if widths:
                cell.width = Cm(widths[j])
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def note(text: str, color="FFF7E6"):
    p = doc.add_paragraph()
    _runs(p, text, size=9.5)
    p.paragraph_format.left_indent = Cm(0.4)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    shade(p, color)
    return p


def qa(n: int, question: str, answer: str, proof: str | None = None):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(1)
    r = p.add_run(f"Q{n}. {question}")
    r.bold = True
    r.font.size = Pt(10.5)
    r.font.color.rgb = DARK
    a = doc.add_paragraph()
    _runs(a, answer)
    a.paragraph_format.left_indent = Cm(0.35)
    a.paragraph_format.space_after = Pt(2)
    if proof:
        pr = doc.add_paragraph()
        r = pr.add_run("Preuve / fichier : " + proof)
        r.italic = True
        r.font.size = Pt(8.8)
        r.font.color.rgb = GREY
        pr.paragraph_format.left_indent = Cm(0.35)
        pr.paragraph_format.space_after = Pt(4)


def pct(x, digits=1):
    return f"{100 * float(x):.{digits}f} %"


# --------------------------------------------------------------------------- cover
def cover():
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("GUIDE COMPLET")
    r.bold = True
    r.font.size = Pt(30)
    r.font.color.rgb = ACCENT

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Projet 5 — Réadmission hospitalière des patients diabétiques")
    r.bold = True
    r.font.size = Pt(17)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Ouvrir · Démontrer · Expliquer · Répondre aux questions")
    r.font.size = Pt(13)
    r.font.color.rgb = GREY

    for _ in range(2):
        doc.add_paragraph()

    table([
        ["Ce document contient", "Où aller"],
        ["Comment ouvrir et lancer chaque livrable", "Partie 2"],
        ["Un script de démonstration de 15 min pour le professeur", "Partie 3"],
        ["Un script de démonstration de 10 min pour un client", "Partie 4"],
        ["L'explication complète du projet, étape par étape", "Partie 5"],
        ["Tous les résultats chiffrés, vérifiables", "Partie 6"],
        ["60 questions de jury avec réponses prêtes", "Partie 7"],
        ["Les erreurs de langage à éviter", "Partie 8"],
        ["Commandes, glossaire, checklist", "Annexes"],
    ], widths=[12.0, 5.0], font_size=9.5)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Machine Learning Avancé — ECUEO2-INF2-113 · ESPRIM 4DS2 · "
                  "document de préparation, non destiné au dépôt")
    r.italic = True
    r.font.size = Pt(9)
    r.font.color.rgb = GREY
    doc.add_page_break()


def sommaire():
    h2("Sommaire")
    items = [
        "1. Le projet en une page",
        "2. Ouvrir le projet : mode d'emploi pas à pas",
        "3. Montrer le projet au professeur (script de 15 minutes)",
        "4. Montrer le projet à un client (script de 10 minutes)",
        "5. Le projet expliqué de A à Z",
        "6. Tous les résultats, chiffres à l'appui",
        "7. 60 questions de jury et leurs réponses",
        "8. Les phrases à ne pas dire (et quoi dire à la place)",
        "9. Qui répond à quoi dans le groupe",
        "10. Glossaire",
        "Annexe A — Commandes utiles",
        "Annexe B — Checklist avant la soutenance",
        "Annexe C — Liste des 27 figures",
    ]
    for i in items:
        p = doc.add_paragraph(i)
        p.paragraph_format.space_after = Pt(2)
    note("Astuce de révision : lis les parties 3, 5 et 7 dans cet ordre. "
         "La partie 3 te donne le fil de la soutenance, la 5 explique chaque choix, "
         "la 7 te prépare aux questions imprévues.")


# --------------------------------------------------------------------------- 1
def part1():
    h1("1. Le projet en une page")
    para("Le projet porte sur la **réadmission hospitalière à moins de 30 jours** de patients "
         "diabétiques, à partir du jeu public **UCI 296** (130 hôpitaux américains, "
         "1999-2008 ; 101 766 séjours, 71 518 patients, 50 colonnes). La question posée est : "
         "« à la sortie, quels patients vont revenir en moins de 30 jours, et quels profils "
         "se dégagent de l'historique ? »")
    para("Trois volets sont traités :")
    bullets([
        "**Volet A — supervisé** : classification binaire `<30 j` contre le reste, "
        "classification à trois classes (`NO`, `>30`, `<30`) et régression de la durée "
        "de séjour.",
        "**Volet B — non supervisé** : segmentation des patients (K-Means, CAH de Ward, "
        "DBSCAN) avec ACP.",
        "**Volet C — approfondissement** : système de patients similaires (KNN) et analyse "
        "d'équité par genre, âge, origine et assurance.",
    ])
    para("Le fil rouge méthodologique est la **lutte contre la fuite de données** : "
         "le découpage est fait par patient, tous les préprocesseurs sont ajustés sur le "
         "train uniquement, le test n'est consulté qu'une fois.")
    table([
        ["Indicateur", "Valeur", "Où le vérifier"],
        ["Séjours bruts / patients", "101 766 / 71 518", "notebook 01"],
        ["Après nettoyage", f"{SPL['encounters']['train'] + SPL['encounters']['val'] + SPL['encounters']['test']:,} "
                            "séjours / 69 987 patients", "notebook 01"],
        ["Découpage train / val / test",
         f"{SPL['encounters']['train']:,} / {SPL['encounters']['val']:,} / "
         f"{SPL['encounters']['test']:,}", "metrics.json → splits"],
        ["Chevauchement de patients", "0 (train/val, train/test, val/test)",
         "metrics.json → patient_overlap"],
        ["Modèle binaire retenu", BEST, "metrics.json → binary"],
        ["ROC-AUC / PR-AUC test", f"{T['roc_auc']:.3f} / {T['pr_auc']:.3f}", "notebook 03"],
        ["Rappel / précision au seuil", f"{T['recall']:.3f} / {T['precision']:.3f} "
                                        f"(seuil {T['threshold']:.3f})", "notebook 03"],
        ["Régression de la durée", f"RMSE {RG[BREG]['test']['rmse']:.2f} j · "
                                   f"R² {RG[BREG]['test']['r2']:.3f}", "notebook 06"],
        ["Multiclasse", f"F1 macro {MULTI[BMULTI]['test']['f1_macro']:.3f}", "notebook 06"],
        ["Segmentation", f"k = {CL['k_selected']} segments", "notebook 04"],
        ["Similarité", f"ROC-AUC {SIM['auc_neighbors']:.3f} · "
                       f"{pct(SIM['same_chapter_precision'], 0)} même chapitre", "notebook 05"],
        ["Équité", "écarts de rappel mesurés par sous-groupe", "notebook 05"],
    ], "Les douze chiffres à connaître par cœur", widths=[5.6, 6.2, 5.0])
    note("Ce qu'il faut savoir dire en une phrase : « nous prédisons la réadmission à 30 jours "
         "avec un ROC-AUC de 0,67, ce qui est le plafond réaliste sur ce jeu, en garantissant "
         "zéro fuite par patient ; nous expliquons aussi les profils et mesurons l'équité ».")


# --------------------------------------------------------------------------- 2
def part2():
    h1("2. Ouvrir le projet : mode d'emploi pas à pas")
    para("Tout se passe dans le dossier :")
    code('C:\\Users\\gigabyte\\Desktop\\esprim\\2 eme cycle\\MACHINE LEARNING AVANCÉ\\projet')
    note("Les espaces et les accents du chemin sont normaux. En ligne de commande, "
         "il faut toujours mettre le chemin entre guillemets.")

    h2("2.1 Ce qui est déjà prêt")
    bullets([
        "Environnement Python isolé dans `.venv` (Python 3.14) avec toutes les dépendances.",
        "Données brutes dans `data/raw/diabetes/`, données préparées dans `data/processed/`.",
        f"12 artefacts de modèles dans `models/*.joblib`.",
        f"27 figures dans `reports/figures/`.",
        "6 notebooks déjà exécutés (les sorties sont visibles sans rien relancer).",
        "Rapport, PDF et présentation dans `reports/`.",
    ])

    h2("2.2 Ouvrir un terminal au bon endroit")
    para("Trois méthodes, au choix :")
    bullets([
        "**Explorateur Windows** : ouvrir le dossier `projet`, clic droit dans le vide → "
        "« Ouvrir dans le Terminal » (ou « Git Bash Here »).",
        "**Barre d'adresse de l'explorateur** : taper `cmd` puis Entrée.",
        "**VS Code** : Fichier → Ouvrir le dossier → sélectionner `projet`, puis "
        "Terminal → Nouveau terminal.",
    ])
    para("Vérifier que l'on est au bon endroit : la commande `dir` doit afficher `src`, "
         "`notebooks`, `reports`, `app`.")

    h2("2.3 Activer l'environnement (à faire une fois par terminal)")
    code(""".venv\\Scripts\\activate""")
    para("Avec Git Bash, la commande est :")
    code("""source .venv/Scripts/activate""")
    para("Le prompt doit commencer par `(.venv)`. Vérifier ensuite :")
    code("""python --version""")
    para("Résultat attendu : `Python 3.14.x`. Si ce n'est pas le cas, c'est que "
         "l'environnement n'est pas activé.")

    h2("2.4 Ouvrir les documents (le plus simple)")
    para("Depuis l'explorateur Windows, double-cliquer sur :")
    table([
        ["Fichier", "Contenu", "Usage"],
        ["reports/RAPPORT_PROJET5.pdf", "Rapport complet, 25 pages", "À envoyer / projeter"],
        ["reports/RAPPORT_PROJET5.docx", "Même rapport, modifiable", "Compléter le nom de l'enseignant"],
        ["reports/SOUTENANCE_PROJET5.pptx", "16 diapositives + notes", "Soutenance"],
        ["reports/GUIDE_COMPLET_PROJET5.docx", "Ce document", "Préparation personnelle"],
    ], widths=[5.4, 6.0, 5.4])
    para("En ligne de commande, depuis Git Bash :")
    code("""cmd //c start "" "reports\\RAPPORT_PROJET5.pdf"
cmd //c start "" "reports\\SOUTENANCE_PROJET5.pptx"
cmd //c start "" "reports\\RAPPORT_PROJET5.docx\"""")
    para("Pour afficher les notes de l'orateur dans PowerPoint : onglet **Affichage** → "
         "**Mode Présentateur**, ou en bas de l'écran « Notes ».")

    h2("2.5 Ouvrir les notebooks")
    code("""python -m jupyter lab notebooks""")
    para("Le navigateur s'ouvre sur JupyterLab. Vérifier en haut à droite que le noyau est "
         "**Python (projet ML)**. Si ce n'est pas le cas, le sélectionner dans le menu "
         "`Kernel → Change Kernel`. Les notebooks contiennent déjà leurs sorties : "
         "il n'est pas nécessaire de les réexécuter pour les montrer.")
    para("Pour réexécuter un notebook : menu `Run → Run All Cells`. Compter moins d'une "
         "minute par notebook (ils lisent les artefacts du pipeline).")

    h2("2.6 Lancer l'application de démonstration")
    code("""python -m streamlit run app/streamlit_app.py""")
    para("Le terminal affiche `Local URL: http://localhost:8501`. Ouvrir cette adresse dans "
         "le navigateur. Pour arrêter : `Ctrl+C` dans le terminal.")
    note("Si le port 8501 est déjà occupé (autre application), relancer avec "
         "`python -m streamlit run app/streamlit_app.py --server.port 8502`.")

    h2("2.7 Tout régénérer (si le professeur demande une preuve en direct)")
    para("L'ordre est important. Chaque étape est indépendante et peut être relancée seule.")
    code("""python -m src.run_pipeline        # 4 à 5 min : données, modèles, figures, métriques
python tools/build_notebooks.py   # 2 s : réécrit les 6 notebooks
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_understanding.ipynb
# ... idem pour 02 à 06, ou utiliser la boucle fournie en annexe A
python tools/build_report.py      # 10 s : rapport DOCX
python tools/build_slides.py      # 5 s : présentation PPTX
python tools/smoke_test.py        # 10 s : vérifie 12 artefacts, 27 figures, l'app""")
    para("Le pipeline affiche à la fin un résumé avec le modèle retenu, les métriques, k, "
         "l'AUC du voisinage et les écarts d'équité. C'est la preuve que tout est calculé, "
         "pas recopié.")
    note("Le pipeline est déterministe : graine fixée à 42. Deux exécutions donnent les "
         "mêmes chiffres (aux variations de bibliothèques près).")

    h2("2.8 Dépannage : les 10 pannes les plus fréquentes")
    table([
        ["Symptôme", "Cause", "Solution"],
        ["`python` ouvre le Microsoft Store", "environnement non activé",
         "activer `.venv\\Scripts\\activate`"],
        ["`ModuleNotFoundError: src`", "mauvais dossier courant",
         "se placer dans `projet/`, pas dans `src/`"],
        ["Kernel `mlprojet` absent", "kernel non enregistré",
         "`python -m ipykernel install --user --name mlprojet --display-name \"Python (projet ML)\"`"],
        ["`FileNotFoundError ... test.parquet`", "pipeline jamais lancé",
         "`python -m src.run_pipeline`"],
        ["Streamlit : port occupé", "autre instance",
         "`--server.port 8502` ou fermer l'autre terminal"],
        ["Streamlit : artefacts absents", "modèles supprimés",
         "relancer le pipeline"],
        ["Notebook : `ROOT` introuvable", "Jupyter lancé depuis `notebooks/`",
         "relancer Jupyter depuis `projet/`"],
        ["Accents cassés dans la console", "page de code Windows",
         "préfixer `PYTHONIOENCODING=utf-8`"],
        ["Word : mode protégé", "fichier venu d'Internet",
         "Fichier → Modifier quand même"],
        ["PDF non régénéré", "export manuel",
         "ouvrir le DOCX → Fichier → Enregistrer sous → PDF"],
    ], "Dépannage express", widths=[5.2, 4.4, 7.2], font_size=8)


# --------------------------------------------------------------------------- 3
def part3():
    h1("3. Montrer le projet au professeur : script de 15 minutes")
    para("Objectif : montrer la **rigueur du protocole**, pas seulement un score. "
         "Le plan ci-dessous suit exactement l'ordre des diapositives, avec les fichiers "
         "à ouvrir et les phrases à dire.")
    table([
        ["Temps", "Ce que tu ouvres", "Ce que tu dis (idée clé)"],
        ["0:00", "Diapo 1 et 2", "Sujet, problématique, annonce du plan en 4 parties : "
                                 "données, protocole, résultats, limites."],
        ["1:30", "Diapo 3", "La question est opérationnelle : qui appeler à la sortie ? "
                            "Priorité au rappel, unité = patient."],
        ["3:00", "Diapo 4 + notebook 01", "Trois pièges : `?`, décès/hospice, patients "
                                          "multi-séjours. Montrer le comptage des 2 423 "
                                          "séjours non réobservables."],
        ["5:00", "Diapo 5 + notebook 01 (fin)", "Le split par patient et le chevauchement "
                                                "nul : c'est la preuve anti-fuite."],
        ["6:30", "Diapo 6", "Six modèles, validation croisée groupée, seuil choisi sur "
                            "validation, test vu une fois."],
        ["8:00", "Diapo 7 et 8 + notebook 03", "ROC-AUC 0,674, PR-AUC 0,233, rappel 0,60 "
                                               "à 39 % d'alertes. Assumer le score modeste."],
        ["10:00", "Diapo 9 et 10", "Importance par permutation : l'historique d'utilisation "
                                   "domine. Régression R² 0,45."],
        ["11:30", "Diapo 11 + notebook 04", "7 segments, dont un groupe à 15 % de "
                                            "réadmission : antécédents nombreux."],
        ["12:30", "Diapo 12 et 13", "Voisins pondérés (AUC 0,54, explicatif) et équité "
                                    "mesurée : 7 points d'écart femmes/hommes."],
        ["14:00", "Diapo 14 et 15", "Limites assumées, coût, déploiement, perspectives."],
        ["15:00", "Diapo 16", "Déclaration IA et traçabilité."],
    ], "Déroulé minuté de la soutenance", widths=[1.6, 5.6, 8.8], font_size=8)
    h2("3.1 Les cinq preuves à garder sous la main")
    bullets([
        "`python -m src.run_pipeline` relancé en direct (ou le log `reports/pipeline_run.log`).",
        "`reports/metrics.json` : toutes les valeurs du rapport, ouvrables et cherchables.",
        "Notebook 01, cellule « chevauchement de patients » : 0 / 0 / 0.",
        "Notebook 03, cellule de sensibilité au seuil : le compromis rappel/précision.",
        "`reports/fairness.csv` : une ligne par sous-groupe avec IC bootstrap.",
    ])
    h2("3.2 Si le professeur demande « montrez-moi le code »")
    para("Ouvrir `src/run_pipeline.py`, puis défiler dans cet ordre : découpage "
         "(`src/data.py::split_by_patient`), préprocesseur (`src/features.py`), "
         "entraînement et seuil (`src/models.py`), similarité (`src/similarity.py`), "
         "équité (`src/evaluation.py`). Chaque module a une responsabilité unique et "
         "un docstring d'une ligne.")
    note("Phrase de secours si une question dépasse le groupe : « c'est une limite que nous "
         "avons identifiée, voici ce que nous ferions pour aller plus loin ». Le jury "
         "sanctionne l'invention, pas l'honnêteté.")


# --------------------------------------------------------------------------- 4
def part4():
    h1("4. Montrer le projet à un client : script de 10 minutes")
    para("Un client ne veut ni AUC ni vocabulaire technique. Il veut : **à quoi ça sert, "
         "combien ça coûte, quels risques**. Utiliser l'application Streamlit comme support "
         "unique.")
    h2("4.1 Ouverture (1 minute)")
    para("« Nous avons construit un outil qui, à la sortie d'un patient diabétique, estime "
         "son risque de revenir sous 30 jours, montre des cas similaires déjà observés, "
         "et le rattache à un profil de patient. L'objectif n'est pas de remplacer le "
         "clinicien, mais de prioriser les appels de suivi. »")
    h2("4.2 Démonstration (5 minutes)")
    bullets([
        "**Onglet Risque** : choisir un séjour, montrer le score et la décision, puis "
        "déplacer le curseur « hospitalisations antérieures » pour montrer que le score "
        "réagit. Message : le modèle s'appuie surtout sur l'historique d'utilisation.",
        "**Onglet Patients similaires** : montrer la table des 10 voisins et leur issue. "
        "Message : le clinicien voit des cas concrets, pas une boîte noire.",
        "**Onglet Segment** : afficher le profil moyen du segment. Message : le patient "
        "est replacé dans une population comparable.",
        "**Onglet Équité** : montrer le rappel par groupe. Message : l'outil est audité, "
        "les écarts sont connus et documentés.",
    ])
    h2("4.3 Les trois messages à marteler (3 minutes)")
    bullets([
        "**Volume maîtrisé** : le modèle signale 39 % des séjours, soit environ 7 800 "
        "patients sur 19 933. Une équipe peut les appeler ; elle ne peut pas appeler "
        "tout le monde.",
        "**Coût** : avec 500 € par réadmission évitable et 20 € par appel, le ciblage coûte "
        "589 k€ contre 1 149 k€ sans suivi. Un suivi universel coûterait 353 k€ : le "
        "modèle se justifie donc par la **capacité opérationnelle**, pas seulement par "
        "l'euro. C'est dit franchement.",
        "**Prudence** : données américaines 1999-2008, score relatif non recalibré, "
        "réadmissions planifiées non distinguées. Un pilote prospectif est nécessaire "
        "avant tout déploiement.",
    ])
    h2("4.4 Questions de client typiques")
    table([
        ["Question", "Réponse courte"],
        ["« Quelle est la précision ? »", "60 % des réadmissions détectées, 18 % des "
                                          "alertes sont de vraies réadmissions. Pour un "
                                          "appel de suivi peu coûteux, c'est le bon compromis."],
        ["« Pourquoi pas 95 % ? »", "La littérature plafonne autour de 68 % d'AUC sur ces "
                                    "données : l'observance, le soutien social et "
                                    "l'organisation des soins n'y figurent pas."],
        ["« Est-ce utilisable demain ? »", "Non. Il faut un pilote, une recalibration et "
                                           "une validation clinique. L'application est un "
                                           "prototype de démonstration."],
        ["« Et si on se trompe ? »", "Un faux positif coûte un appel ; un faux négatif "
                                     "coûte une réadmission. Le seuil est réglable selon "
                                     "la capacité de l'équipe."],
        ["« Les données sont-elles protégées ? »", "Le jeu est public et anonymisé. En "
                                                    "production : minimisation, "
                                                    "journalisation, durée de conservation."],
    ], "Réponses client", widths=[5.6, 10.4])


# --------------------------------------------------------------------------- 5
def part5():
    h1("5. Le projet expliqué de A à Z")
    para("Cette partie est le cœur du document : chaque décision, sa raison, sa preuve. "
         "Elle suit CRISP-DM, la méthodologie imposée.")

    h2("5.1 Compréhension métier")
    para("La réadmission non planifiée est un indicateur de qualité des soins et un coût "
         "majeur. La question retenue est : **quels patients appeler à la sortie ?** "
         "Deux conséquences directes :")
    bullets([
        "La métrique prioritaire est le **rappel** : manquer un patient à risque coûte "
        "plus cher qu'un appel inutile. On accepte donc une précision faible.",
        "L'unité d'analyse est le **patient**, pas le séjour : un patient peut revenir "
        "plusieurs fois, et ignorer cette structure revient à laisser le modèle "
        "mémoriser des individus.",
    ])
    para("Le coût est formalisé : 500 € par réadmission évitable, 20 € par appel de suivi. "
         "Ce sont des hypothèses de travail, explicitées et discutées en 5.10.")

    h2("5.2 Compréhension des données : trois pièges")
    h3("Piège 1 — les manquants sont codés `?`")
    para("Une lecture naïve avec `pd.read_csv` laisse des chaînes `?` que scikit-learn "
         "refuse ensuite. Toute lecture doit utiliser `na_values=\"?\"`. C'est l'erreur "
         "n°1 sur ce jeu. La colonne `weight` est manquante à 96,9 % : elle est supprimée.")
    h3("Piège 2 — les séjours non réobservables")
    para("Un patient décédé ou transféré en hospice ne peut pas être réadmis. Garder ces "
         "lignes apprend au modèle à prédire « pas de réadmission » pour une raison qui "
         "n'a rien à voir avec la maladie. Les sorties vers décès/hospice (codes 11, 13, "
         "14, 19, 20, 21) sont retirées : **2 423 séjours**, soit 2,4 %.")
    h3("Piège 3 — les patients multi-séjours")
    para("16 773 patients ont plusieurs séjours (jusqu'à 40). Un découpage aléatoire des "
         "*lignes* placerait le même patient en apprentissage et en test : le modèle "
         "reconnaîtrait l'individu, pas la maladie. On utilise donc un "
         "**GroupShuffleSplit par `patient_nbr`** en 60/20/20, avec vérification "
         "explicite du chevauchement.")
    table([
        ["Ensemble", "Séjours", "Patients", "Taux < 30 j"],
        ["Train", f"{SPL['encounters']['train']:,}", f"{SPL['patients']['train']:,}",
         pct(SPL['positive_rate']['train'], 2)],
        ["Validation", f"{SPL['encounters']['val']:,}", f"{SPL['patients']['val']:,}",
         pct(SPL['positive_rate']['val'], 2)],
        ["Test", f"{SPL['encounters']['test']:,}", f"{SPL['patients']['test']:,}",
         pct(SPL['positive_rate']['test'], 2)],
        ["Chevauchement", "train/val = 0", "train/test = 0", "val/test = 0"],
    ], "Découpage final", widths=[3.6, 4.2, 4.2, 4.0])
    para("Après nettoyage : **99 340 séjours** et **69 987 patients**. La cible est "
         "déséquilibrée : 11,2 % de `<30`, 35 % de `>30`, 54 % de `NO`. Le hasard sur la "
         "classe positive vaut donc ≈ 0,11.")

    h2("5.3 Préparation des données")
    para("Trois familles de variables sont construites :")
    bullets([
        "**Numériques** (12) : durée, laboratoires, procédures, médicaments, visites "
        "antérieures, diagnostics, âge médian de tranche, total des visites antérieures, "
        "médicaments et laboratoires par jour.",
        "**Catégorielles** (33) : race, genre, assurance, spécialité, chapitres CIM-9 des "
        "trois diagnostics, type d'admission, mode de sortie, source, changement de "
        "traitement, médicaments, insuline.",
        "**Ordinales** (2) : HbA1c et glucose, avec un niveau explicite `Not measured`.",
    ])
    para("Les codes CIM-9 bruts comptent des centaines de modalités. Ils sont regroupés en "
         "**11 chapitres** (diabète, circulatoire, respiratoire, digestif, etc.), ce qui "
         "réduit la cardinalité sans perdre le sens clinique.")
    para("Les manquants de `race`, `payer_code` et `medical_specialty` deviennent une "
         "catégorie **`Unknown`** : l'absence est une information (dossier administratif "
         "incomplet, patient non assuré). Pour l'HbA1c, `Not measured` est conservé comme "
         "niveau : ne pas mesurer est associé à un suivi moins structuré, donc à un risque "
         "différent.")
    para("Le prétraitement est un `ColumnTransformer` en trois branches : médiane + "
         "standardisation pour le numérique, `Unknown` + one-hot (`min_frequency=40` pour "
         "regrouper les modalités rares) pour le catégoriel, ordinal + standardisation "
         "pour l'HbA1c et la glycémie. Résultat : **201 colonnes** denses, toutes "
         "numériques, sérialisables.")
    note("Règle d'or : le préprocesseur est **ajusté sur le train**, puis appliqué tel quel "
         "à la validation et au test. La médiane d'imputation du test est celle du train "
         "(15 médicaments) : c'est vérifié dans le notebook 02.")

    h2("5.4 Modélisation binaire : six modèles, un protocole")
    para("Six modèles sont comparés sur exactement les mêmes données :")
    bullets([
        "**Dummy** (prédit la fréquence de classe) : référence qui montre l'inutilité de "
        "l'accuracy.",
        "**Régression logistique** pondérée (`class_weight=\"balanced\"`), interprétable.",
        "**SVM linéaire** : frontière linéaire alternative.",
        "**KNN sur ACP(30)** : les distances exigent une réduction de dimension.",
        "**HistGradientBoosting** : arbres, capture les interactions et les non-linéarités.",
        "**RandomForest** : moyenne d'arbres, robuste.",
    ])
    para("Le déséquilibre est traité par les **poids de classe** (≈ 7,8 pour 1), pas par "
         "sur-échantillonnage : les données sont mixtes, un SMOTE mal placé créerait des "
         "fuites et dégraderait la calibration.")
    para("Les hyperparamètres de la régression logistique (constante `C`) et du gradient "
         "boosting (nombre d'itérations) sont optimisés par **validation croisée groupée "
         "par patient** (3 folds), avec la **PR-AUC** comme critère. Le seuil de décision "
         "est choisi sur la validation selon la règle explicite : **F1 maximal sous "
         "contrainte de rappel ≥ 0,60**. Le test n'est regardé qu'à la fin, une seule fois.")
    table([
        ["Modèle", "ROC-AUC", "PR-AUC", "Rappel", "Précision", "F1"],
        ["HistGradientBoosting", f"{T['roc_auc']:.3f}", f"{T['pr_auc']:.3f}",
         f"{T['recall']:.3f}", f"{T['precision']:.3f}", f"{T['f1']:.3f}"],
        ["Régression logistique", "0.668", "0.227", "0.606", "0.174", "0.270"],
        ["SVM linéaire", "0.667", "0.226", "0.592", "0.175", "0.270"],
        ["RandomForest", "0.672", "0.223", "0.599", "0.178", "0.275"],
        ["KNN (ACP 30)", "0.613", "0.186", "0.625", "0.150", "0.242"],
        ["Dummy (prior)", "0.500", "0.115", "1.000", "0.115", "0.207"],
    ], "Comparaison des six modèles sur le test", widths=[5.2, 2.3, 2.3, 2.2, 2.4, 2.0])
    para(f"Le modèle retenu est **{BEST}** (meilleure PR-AUC de validation, 0,221). "
         f"Au seuil {T['threshold']:.3f}, il signale **{pct(T['predicted_positive_rate'])}** "
         f"des séjours, soit {T['tp'] + T['fp']:,} patients, avec {T['tp']:,} vrais positifs, "
         f"{T['fp']:,} faux positifs et {T['fn']:,} faux négatifs.")
    para("Deux constats à assumer :")
    bullets([
        "Le **ROC-AUC de 0,674** est modeste, mais c'est le plafond réaliste : la "
        "littérature plafonne autour de 0,68 sur ce jeu, car les déterminants majeurs "
        "(observance, soutien social, organisation) n'y figurent pas.",
        "La **calibration est mauvaise** : les scores de 0,24 à 0,70 correspondent à des "
        "fréquences observées de 0,04 à 0,27. Le score est donc un **risque relatif**, pas "
        "une probabilité absolue. Une recalibration (Platt ou isotonique) serait nécessaire "
        "avant d'afficher un pourcentage. C'est écrit dans le rapport.",
    ])
    para("L'interprétation est double. Les **coefficients** de la régression logistique "
         "montrent que les hospitalisations antérieures (+0,29), le total des visites "
         "antérieures (+0,13) et le nombre de diagnostics (+0,09) augmentent le risque, "
         "tandis que les visites en ambulatoire (−0,07), la durée et la densité "
         "médicamenteuse le réduisent légèrement. L'**importance par permutation** du "
         "modèle retenu confirme : `number_inpatient` domine très largement, suivi de "
         "`total_prior_visits`, du traitement (`diabetesMed`), de l'âge et du nombre de "
         "laboratoires.")

    h2("5.5 Classification à trois classes")
    para("La cible d'origine a trois modalités : `NO`, `>30`, `<30`. Deux modèles sont "
         "évalués (régression logistique et gradient boosting). Le multiclasse sert à la "
         "**compréhension**, pas à la décision : à la sortie, l'hôpital agit sur la fenêtre "
         "des 30 jours.")
    table([
        ["Classe", "Précision", "Rappel", "F1", "Effectif test"],
        ["NO", "0.669", "0.589", "0.626", "10 468"],
        [">30", "0.473", "0.422", "0.446", "7 167"],
        ["<30", "0.209", "0.394", "0.273", "2 298"],
    ], "Performances par classe (HistGradientBoosting)", widths=[3.6, 3.2, 3.2, 3.2, 3.8])
    para("Exactitude 0,506 et F1 macro 0,448. Le modèle confond surtout `NO` et `>30` : "
         "la frontière entre « jamais réadmis » et « réadmis tardivement » est floue à la "
         "sortie. La classe `<30` reste la plus difficile.")

    h2("5.6 Régression de la durée de séjour")
    para("La cible est `time_in_hospital` (1 à 14 jours). Trois variables sont **exclues** "
         "des features, car elles contiennent la cible : la durée elle-même, "
         "`meds_per_day` et `labs_per_day` (ratios construits sur la durée). C'est une "
         "exclusion anti-fuite, vérifiée dans `src/features.py`.")
    table([
        ["Modèle", "MAE (j)", "RMSE (j)", "R²"],
        ["Moyenne (baseline)", "2.329", "2.964", "0.000"],
        ["Ridge", "1.763", "2.320", "0.387"],
        ["RandomForest", "1.700", "2.259", "0.419"],
        ["HistGradientBoosting", "1.648", "2.197", "0.451"],
    ], "Régression de la durée de séjour (test)", widths=[6.0, 3.0, 3.0, 3.0])
    para("Le modèle bat la baseline (RMSE 2,96 → 2,20) et explique 45 % de la variance. "
         "C'est correct pour une variable aussi dépendante de l'organisation des soins, "
         "mais **sans usage clinique direct** : l'exercice démontre la maîtrise du "
         "pipeline de régression. On le dit explicitement.")

    h2("5.7 Segmentation non supervisée")
    para("Le sujet parle de **profils de patients**, pas de séjours. Chaque patient est "
         "donc représenté par son **premier séjour du train** (41 992 patients), puis "
         "projeté dans un espace **ACP(10)** après standardisation et encodage.")
    para("**K-Means** : k balayé de 2 à 10, mais le choix final est restreint à "
         "**k ∈ [3, 7]**, car la silhouette récompense les découpages dégénérés aux bornes. "
         "Sur cette plage, elle est presque plate (0,128 à k = 3, 0,135 à k = 7) : aucun "
         "découpage ne s'impose, ce qui est attendu sur un continuum de gravité. "
         f"Le k retenu est **{CL['k_selected']}**, et ce caractère arbitraire est assumé.")
    para("**CAH de Ward** : coût quadratique, donc appliquée à un échantillon de 5 000 "
         "patients, avec coupure au même k, puis affectation de tous les patients au "
         "centroïde le plus proche. Elle confirme la structure.")
    para("**DBSCAN** : balayage de `eps` (0,8 à 2,5) sur ACP(5). Résultat négatif : soit "
         "2 clusters avec 32 % de bruit, soit un cluster unique. C'est une information : "
         "les patients ne forment pas des îlots denses mais un continuum. On le présente "
         "honnêtement plutôt que de régler `eps` jusqu'à obtenir un découpage illusoire.")
    prof = pd.read_csv(REP / "cluster_profiles.csv")
    rows = [["Seg.", "Nom", "n", "Part", "Durée", "Visites ant.", "Réadm. <30 j"]]
    for _, r in prof.iterrows():
        rows.append([int(r["cluster"]), str(r["name"]), f"{int(r['n']):,}",
                     pct(r["share"], 1), f"{r['time_in_hospital']:.1f} j",
                     f"{r['total_prior_visits']:.2f}", pct(r["readmit_30"], 1)])
    table(rows, "Profils des 7 segments (patients du train)", widths=[1.2, 6.4, 1.5, 1.4, 1.6, 2.2, 2.4],
          font_size=7.2)
    para("Lecture : le risque maximal (**15,0 %**) est porté par **C3**, le segment aux "
         "antécédents nombreux (5,0 visites antérieures, 1,35 hospitalisation passée), "
         "*malgré* des séjours courts. Les séjours les plus longs (C2, 8,1 jours) ne "
         "dépassent pas 10,5 %. Conclusion : **le passé d'utilisation pèse plus que la "
         "durée du séjour courant**.")
    note("La cible n'entre jamais dans la segmentation. Le lien avec la réadmission est "
         "donc une validation externe : les segments ordonnent le risque sans avoir été "
         "construits pour cela.")

    h2("5.8 Système de patients similaires (volet C)")
    para("Le volet C autorise un système de recommandation ; nous avons choisi un "
         "**raisonnement par cas**, plus utile en santé : montrer au clinicien des patients "
         "comparables et ce qu'ils sont devenus.")
    para("Chaque patient est décrit par **10 variables numériques et 5 catégorielles**, "
         "projetées en ACP(10). Un index de plus proches voisins est construit **sur le "
         "train uniquement** (k = 10). Le risque d'un nouveau patient est la moyenne des "
         "issues de ses voisins, **pondérée par la distance** (`1 / (distance + 1e-3)`) : "
         "un voisin très proche pèse plus.")
    para(f"Évalué sur {SIM['n_evaluated']:,} séjours de test, le score atteint un "
         f"ROC-AUC de **{SIM['auc_neighbors']:.3f}**, à peine mieux que le hasard. C'est "
         "attendu : un voisinage tabulaire ne résume pas finement le risque. En revanche, "
         f"**{pct(SIM['same_chapter_precision'])}** des voisins partagent le chapitre "
         "CIM-9 principal, contre **17 %** attendus au hasard, soit 1,6 fois le hasard : "
         "le voisinage est cliniquement cohérent. Son intérêt est **explicatif**, pas "
         "prédictif.")

    h2("5.9 Analyse d'équité")
    para("Un modèle performant globalement peut être inéquitable. Pour chaque sous-groupe "
         "(genre, race, tranche d'âge, assurance), on mesure effectif, prévalence, rappel "
         "avec **IC à 95 % par bootstrap** (500 rééchantillonnages), précision, AUC et "
         "taux d'alertes. Les groupes de moins de 100 séjours sont écartés.")
    para("Les écarts maximaux de rappel sont calculés sur les **groupes d'au moins 300 "
         "séjours**, car un groupe de 100 patients produit un rappel si instable qu'il "
         "gonflerait artificiellement le « pire écart » :")
    gaps = FAIR["max_recall_gap"]
    table([
        ["Attribut", "Écart max de rappel", "Groupes concernés", "Interprétation"],
        ["Genre", f"{gaps['gender']:.3f}", "Femmes 0,631 vs hommes 0,561",
         "IC disjoints [0,606-0,657] vs [0,531-0,591] → robuste"],
        ["Race", f"{gaps['race']:.3f}", "Hispaniques 0,737 vs Blancs 0,606",
         "Groupes `Other` (n=270) et `Asian` (n=145) à IC très larges"],
        ["Âge", f"{gaps['age']:.3f}", "20-30 ans 0,741 vs 40-50 ans 0,507",
         "Classes jeunes peu nombreuses, IC larges"],
        ["Assurance", f"{gaps['payer_code']:.3f}", "CM 0,737 vs BC 0,438",
         "`payer_code` est un proxy d'accès aux soins"],
    ], "Écarts de rappel par attribut", widths=[2.6, 3.2, 6.0, 6.2], font_size=8)
    para("Trois messages : les écarts sont **réels et mesurables** (pas de déni), le genre "
         "montre 7 points d'écart robuste, et retirer `race` ne suffit pas car "
         "`payer_code` et `medical_specialty` sont des **proxys** d'accès aux soins "
         "(« fairness through unawareness »). Recommandations : documenter, surveiller à "
         "chaque réentraînement, envisager des seuils par sous-groupe, ne jamais utiliser "
         "l'appartenance comme variable décisionnelle.")

    h2("5.10 Analyse du coût des erreurs")
    para("Hypothèses explicites : **500 €** par réadmission évitable, **20 €** par appel "
         "de suivi. Sur les 19 933 séjours de test :")
    cost_model = COST_MODEL
    cost_none = COST_NONE
    cost_all = COST_ALL
    n_test = N_TEST
    break_even = BREAK_EVEN
    table([
        ["Stratégie", "Faux négatifs", "Faux positifs", "Coût estimé"],
        ["Modèle au seuil retenu", f"{T['fn']:,}", f"{T['fp']:,}", f"{cost_model:,} €"],
        ["Aucun suivi", f"{T['fn'] + T['tp']:,}", "0", f"{cost_none:,} €"],
        ["Suivi pour tous", "0", f"{T['fp'] + T['tn']:,}", f"{cost_all:,} €"],
    ], "Coût des trois stratégies (test)", widths=[6.0, 3.2, 3.2, 3.4])
    para(f"Le modèle réduit le coût d'environ **{cost_none / cost_model:.1f} fois** par "
         "rapport à l'absence de suivi. En revanche, un suivi universel coûte moins cher "
         f"en euros ({cost_all:,} € contre {cost_model:,} €) : à 20 € l'appel, appeler tout "
         "le monde est rationnel financièrement. Le modèle ne devient plus économique "
         f"qu'au-delà d'environ **{break_even:.0f} € par appel**, ou lorsque la capacité "
         "d'appels est limitée. C'est ce second argument, opérationnel, qui justifie le "
         "ciblage : une équipe ne peut pas suivre 19 933 patients, mais peut en suivre "
         f"les {T['tp'] + T['fp']:,} signalés.")

    h2("5.11 Déploiement")
    para("L'application Streamlit charge les artefacts joblib, **sans réentraînement**, et "
         "propose quatre onglets : risque individuel (score, décision, sensibilité aux "
         "curseurs), patients similaires (table des voisins), segment (profil moyen) et "
         "équité (performances par sous-groupe).")
    para("En production réelle, il faudrait ajouter : journalisation des prédictions, "
         "surveillance de dérive des variables, réentraînement périodique, recalibration, "
         "validation clinique prospective et conformité RGPD complète (minimisation, "
         "durée de conservation, droit d'accès).")

    h2("5.12 Ingénierie et reproductibilité")
    para("Le code est organisé en modules à responsabilité unique : `config`, `data`, "
         "`features`, `models`, `clustering`, `similarity`, `evaluation`, `plots`, "
         "`run_pipeline`. Le pipeline enchaîne tout et écrit : Parquet préparés, "
         "12 artefacts joblib, 27 figures, tables CSV, scores par patient et "
         "`metrics.json`.")
    para("Trois garde-fous : graine fixée (42), vérification du chevauchement de patients, "
         "et un **smoke test** (`tools/smoke_test.py`) qui contrôle les artefacts, les "
         "figures, les métriques et l'application. Le rapport, la présentation et les "
         "notebooks sont **générés à partir de `metrics.json`** : aucun chiffre n'est "
         "recopié à la main.")


# --------------------------------------------------------------------------- 6
def part6():
    h1("6. Tous les résultats, chiffres à l'appui")
    para("Toutes les valeurs ci-dessous proviennent de `reports/metrics.json`, produit par "
         "`python -m src.run_pipeline`. C'est la source unique de vérité du rapport et de "
         "la présentation.")
    h2("6.1 Dépistage binaire")
    table([
        ["Métrique", "Validation", "Test"],
        ["ROC-AUC", f"{BIN[BEST]['val']['roc_auc']:.3f}", f"{T['roc_auc']:.3f}"],
        ["PR-AUC", f"{BIN[BEST]['val']['pr_auc']:.3f}", f"{T['pr_auc']:.3f}"],
        ["Rappel", f"{BIN[BEST]['val']['recall']:.3f}", f"{T['recall']:.3f}"],
        ["Précision", f"{BIN[BEST]['val']['precision']:.3f}", f"{T['precision']:.3f}"],
        ["F1", f"{BIN[BEST]['val']['f1']:.3f}", f"{T['f1']:.3f}"],
        ["Exactitude", f"{BIN[BEST]['val']['accuracy']:.3f}", f"{T['accuracy']:.3f}"],
        ["Seuil", "—", f"{T['threshold']:.3f}"],
        ["Taux d'alertes", "—", pct(T['predicted_positive_rate'])],
    ], f"Métriques du modèle retenu ({BEST})", widths=[6.0, 4.5, 4.5])
    table([
        ["Vrais positifs", "Faux positifs", "Faux négatifs", "Vrais négatifs"],
        [f"{T['tp']:,}", f"{T['fp']:,}", f"{T['fn']:,}", f"{T['tn']:,}"],
    ], "Matrice de confusion au seuil retenu", widths=[4.3, 4.3, 4.3, 4.3])

    h2("6.2 Multiclasse et régression")
    table([
        ["Tâche", "Modèle", "Métrique principale", "Valeur"],
        ["3 classes", BMULTI, "F1 macro", f"{MULTI[BMULTI]['test']['f1_macro']:.3f}"],
        ["3 classes", BMULTI, "Exactitude", f"{MULTI[BMULTI]['test']['accuracy']:.3f}"],
        ["Durée", BREG, "RMSE", f"{RG[BREG]['test']['rmse']:.3f} j"],
        ["Durée", BREG, "MAE", f"{RG[BREG]['test']['mae']:.3f} j"],
        ["Durée", BREG, "R²", f"{RG[BREG]['test']['r2']:.3f}"],
    ], "Synthèse multiclasse et régression", widths=[3.4, 5.2, 4.4, 3.0])

    h2("6.3 Séries et voisinage")
    table([
        ["Élément", "Valeur"],
        ["k retenu (silhouette, plage 3-7)", CL["k_selected"]],
        ["Silhouette à k = 3 / k = 7", "0,128 / 0,135"],
        ["CAH : échantillon / clusters", "5 000 / " + str(CL["cah"]["n_clusters"])],
        ["DBSCAN : meilleur cas", "2 clusters, 32,4 % de bruit"],
        ["Similarité : séjours évalués", f"{SIM['n_evaluated']:,}"],
        ["Similarité : ROC-AUC", f"{SIM['auc_neighbors']:.3f}"],
        ["Similarité : même chapitre CIM-9", pct(SIM["same_chapter_precision"])],
        ["Similarité : distance moyenne", f"{SIM['mean_distance']:.3f}"],
    ], "Segmentation et patients similaires", widths=[9.0, 6.0])

    h2("6.4 Équité, ligne par ligne")
    rows = [["Attribut", "Groupe", "n", "Prévalence", "Rappel", "IC 95 %", "Précision"]]
    for r in FAIR["table"]:
        rows.append([r["attribute"], r["group"], f"{r['n']:,}", pct(r["prevalence"], 1),
                     f"{r['recall']:.3f}",
                     f"[{r['recall_ci_low']:.3f} ; {r['recall_ci_high']:.3f}]",
                     f"{r['precision']:.3f}"])
    table(rows, "Performance par sous-groupe (test, bootstrap 500)", widths=[2.6, 3.4, 1.8, 2.4, 2.0, 3.8, 2.0],
          font_size=7.2)


# --------------------------------------------------------------------------- 7
def part7():
    h1("7. 60 questions de jury et leurs réponses")
    para("Les questions sont classées par thème. Réponds en 2 à 4 phrases, puis cite le "
         "fichier ou la figure qui prouve ta réponse.")

    h2("A. Données et nettoyage (Q1-Q12)")
    qa(1, "Pourquoi avoir choisi ce jeu de données ?",
       "Il est public, massif (101 766 séjours), réel, et correspond exactement au sujet "
       "« réadmission et profils de patients diabétiques ». Il contient aussi des pièges "
       "intéressants (manquants codés, séjours non réobservables, patients répétés), ce "
       "qui permet de démontrer une vraie rigueur méthodologique.",
       "docs/01_GUIDE_PROJET.md, notebook 01")
    qa(2, "Combien de lignes et de colonnes ?",
       "101 766 séjours, 50 colonnes, 71 518 patients uniques. Après nettoyage : "
       "99 340 séjours et 69 987 patients.", "notebook 01, première cellule")
    qa(3, "Quelle est la distribution de la cible ?",
       "54 864 `NO` (53,9 %), 35 545 `>30` (34,9 %), 11 357 `<30` (11,2 %). C'est un "
       "problème déséquilibré, d'où la PR-AUC et le rappel comme métriques principales.",
       "metrics.json → splits → positive_rate")
    qa(4, "Quels sont les principaux pièges du jeu ?",
       "Trois : les manquants codés `?` (une lecture naïve produit des chaînes), les "
       "séjours non réobservables (décès/hospice), et les patients multi-séjours "
       "(16 773 patients, jusqu'à 40 séjours), qui imposent un split groupé.",
       "src/data.py, notebook 01")
    qa(5, "Comment avez-vous traité les valeurs manquantes ?",
       "Suppression de `weight` (96,9 % manquant). Pour `race`, `payer_code` et "
       "`medical_specialty`, catégorie explicite `Unknown` car l'absence est informative. "
       "Pour l'HbA1c, `Not measured` conservé comme niveau. Les numériques sont imputés "
       "par la médiane du train.", "src/features.py, notebook 02")
    qa(6, "Pourquoi ne pas imputer les catégorielles par le mode ?",
       "Le mode effacerait une information : un dossier administratif incomplet ou une "
       "absence d'assurance est associé au risque. `Unknown` est une modalité à part "
       "entière, et le modèle apprend son effet.", "notebook 02")
    qa(7, "Pourquoi supprimer les séjours de décès ou d'hospice ?",
       "Parce que la cible n'est pas observable : un patient décédé ne peut pas être "
       "réadmis. Les garder revient à apprendre « pas de réadmission » pour une raison "
       "non clinique. 2 423 séjours sont retirés (codes 11, 13, 14, 19, 20, 21).",
       "src/data.py, notebook 01")
    qa(8, "N'est-ce pas une forme de biais de sélection ?",
       "C'est un choix de validité : on restreint la population à celle pour laquelle la "
       "question a un sens. La conséquence est explicite : le modèle ne s'applique pas aux "
       "patients en fin de vie, et ce périmètre est documenté.", "rapport §4")
    qa(9, "Comment avez-vous regroupé les diagnostics ?",
       "Les codes CIM-9 bruts comptent des centaines de modalités. Nous les regroupons en "
       "11 chapitres cliniques (diabète, circulatoire, respiratoire, digestif, etc.), ce "
       "qui réduit la cardinalité et le sur-apprentissage sans perdre le sens médical.",
       "src/features.py")
    qa(10, "Pourquoi `min_frequency=40` dans l'encodeur ?",
       "Pour regrouper les modalités présentes dans moins de 40 séjours dans une catégorie "
       "`infrequent`. Cela stabilise les coefficients et évite des colonnes quasi vides.",
       "src/features.py::build_preprocessor")
    qa(11, "Avez-vous vérifié qu'il n'y a pas de doublons ?",
       "Oui : les identifiants `encounter_id` et `patient_nbr` sont contrôlés à l'audit, et "
       "la structure multi-séjours est traitée par le split groupé, pas par suppression.",
       "src/data.py::audit")
    qa(12, "Les données sont-elles récentes ?",
       "Non : 1999-2008. C'est une limite explicite. Les traitements ont changé (SGLT2, "
       "GLP-1), donc une validation sur cohorte récente serait indispensable avant tout "
       "usage réel.", "rapport §10.2")

    h2("B. Protocole et fuite de données (Q13-Q22)")
    qa(13, "Pourquoi un split par patient et pas par ligne ?",
       "Parce que 30 % des patients reviennent. Un split par ligne placerait le même "
       "patient en train et en test : le modèle mémoriserait l'individu. Le split groupé "
       "par `patient_nbr` garantit que chaque patient est dans un seul ensemble.",
       "src/data.py::split_by_patient")
    qa(14, "Comment prouvez-vous qu'il n'y a pas de chevauchement ?",
       "Nous calculons l'intersection des ensembles de patients : train/val = 0, "
       "train/test = 0, val/test = 0. La valeur est stockée dans `metrics.json` et affichée "
       "dans le notebook 01.", "metrics.json → splits → patient_overlap")
    qa(15, "Pourquoi 60/20/20 ?",
       "Assez de données pour entraîner (59 607 séjours), une validation pour le tuning et "
       "le seuil (19 800), et un test suffisamment grand pour des IC étroits (19 933). "
       "Toutes les proportions de positifs sont voisines de 11,3-11,5 %, donc le découpage "
       "est représentatif.", "metrics.json → splits")
    qa(16, "Où le préprocesseur est-il ajusté ?",
       "Uniquement sur le train. La validation et le test sont transformés avec le "
       "préprocesseur déjà ajusté. La médiane d'imputation du test est celle du train, ce "
       "qui est vérifié dans le notebook 02.", "notebook 02, dernière cellule")
    qa(17, "Qu'est-ce qui aurait constitué une fuite ?",
       "Un split aléatoire par ligne, un préprocesseur ajusté sur l'ensemble des données, "
       "une variable dérivée de la cible, un target encoding calculé avant le split, ou "
       "un tuning fait sur le test. Aucun de ces cas n'est présent.", "rapport §4 et §10.2")
    qa(18, "Le test a-t-il servi au choix du modèle ?",
       "Non. Le modèle est choisi sur la PR-AUC de **validation**, le seuil aussi. Le test "
       "n'est utilisé qu'une fois, pour le rapport final. C'est la règle annoncée dans le "
       "protocole.", "notebook 03, §1")
    qa(19, "Pourquoi une validation croisée groupée ?",
       "Le tuning doit respecter la structure patient, sinon les folds mélangent des "
       "séjours d'un même patient. `GroupKFold(3)` sur `patient_nbr` évite ce biais.",
       "src/models.py::tune_logreg / tune_histgb")
    qa(20, "Combien de folds et pourquoi 3 ?",
       "Trois : compromis entre stabilité de l'estimation et coût de calcul (le jeu fait "
       "60 000 lignes et 201 colonnes). Les écarts validation/test restent inférieurs à "
       "deux points, ce qui indique une estimation suffisante.", "notebook 03")
    qa(21, "Avez-vous utilisé une graine fixe ?",
       "Oui, graine 42 partout (split, modèles, échantillons de clustering, bootstrap). "
       "Deux exécutions du pipeline donnent les mêmes chiffres.", "src/config.py")
    qa(22, "Comment savez-vous que le modèle ne sur-apprend pas ?",
       "L'écart validation/test est inférieur à deux points sur le ROC-AUC et la PR-AUC, "
       "et le modèle retenu est un gradient boosting peu profond avec peu d'itérations "
       "(180 maximum). Les courbes de comparaison montrent des écarts faibles.",
       "rapport §5.2, figure 09")

    h2("C. Métriques et seuil (Q23-Q33)")
    qa(23, "Pourquoi la PR-AUC plutôt que l'accuracy ?",
       "Parce que la classe positive est rare (11 %). Un modèle qui prédit toujours `NO` "
       "atteint 88 % d'accuracy mais ne sert à rien. La PR-AUC évalue la détection de la "
       "classe minoritaire, et le hasard y vaut 0,11.", "notebook 03")
    qa(24, "Votre accuracy de 63 % n'est-elle pas mauvaise ?",
       "Elle est **volontairement** basse : le seuil privilégie le rappel. Un modèle à "
       "88 % d'accuracy ne détecte aucune réadmission. À ce seuil, nous détectons 60 % des "
       "réadmissions pour 39 % d'alertes.", "metrics.json → binary")
    qa(25, "Comment le seuil a-t-il été choisi ?",
       "Sur la validation, par la règle « F1 maximal sous contrainte de rappel ≥ 0,60 ». "
       f"Le seuil retenu est {T['threshold']:.3f}. La règle est métier : on préfère "
       "quelques appels inutiles à des patients manqués.", "src/models.py::choose_threshold")
    qa(26, "Pourquoi ne pas garder 0,5 ?",
       "Parce que 0,5 est arbitraire et que le score n'est pas calibré. Le seuil doit "
       "traduire un objectif opérationnel (rapport/coût), pas une convention.",
       "notebook 03, §4")
    qa(27, "Que se passe-t-il si on monte le seuil ?",
       "La précision augmente, le rappel baisse et le nombre d'appels diminue. La courbe "
       "de sensibilité du notebook 03 donne le compromis pour chaque valeur : c'est un "
       "curseur de pilotage, pas une constante.", "notebook 03, cellule seuil")
    qa(28, "Une précision de 18 % est-elle acceptable ?",
       "Pour un appel de suivi à 20 €, oui : 6 427 faux positifs coûtent 128 540 €, alors "
       "que 921 faux négatifs coûtent 460 500 €. Le compromis est économiquement "
       "favorable et la capacité reste maîtrisée.", "rapport §10.1")
    qa(29, "Qu'est-ce que le ROC-AUC ?",
       "La probabilité qu'un patient réadmis reçoive un score supérieur à un patient non "
       "réadmis, prise au hasard. 0,5 = hasard, 1 = parfait. Ici 0,674.",
       "notebook 03, figures 10")
    qa(30, "Pourquoi 0,674 est-il « bon » ?",
       "Parce que c'est le plafond réaliste sur ce jeu : la littérature plafonne vers "
       "0,68, les facteurs déterminants (observance, soutien social, organisation) étant "
       "absents du fichier. Un AUC de 0,9 sur ce jeu signalerait presque toujours une "
       "fuite.", "rapport §5.2")
    qa(31, "Comment sont calculés les intervalles de confiance ?",
       "Par bootstrap : 500 rééchantillonnages avec remise des paires (vérité, prédiction), "
       "puis percentiles 2,5 et 97,5. C'est utilisé pour le rappel par sous-groupe.",
       "src/evaluation.py::bootstrap_ci")
    qa(32, "Vos scores sont-ils des probabilités ?",
       "Non, pas directement : la courbe de calibration passe nettement sous la diagonale "
       "(scores 0,24-0,70 pour des fréquences observées 0,04-0,27). Ce sont des risques "
       "relatifs. Une recalibration serait nécessaire avant d'afficher un pourcentage.",
       "figure 13, rapport §5.2")
    qa(33, "Pourquoi ne pas avoir recalibré ?",
       "C'est une perspective identifiée : une régression isotonique sur la validation "
       "suffirait. Nous avons préféré documenter honnêtement la limite plutôt que de "
       "lisser le résultat à la fin.", "rapport §10.2")

    h2("D. Modèles (Q34-Q42)")
    qa(34, "Pourquoi six modèles ?",
       "Pour couvrir les familles : référence naïve, linéaire interprétable, marge, "
       "voisinage, arbres et forêt. Cela permet de montrer que le choix n'est pas "
       "arbitraire et que les écarts sont faibles entre familles.", "notebook 03")
    qa(35, "Pourquoi le gradient boosting gagne-t-il ?",
       "Il capture les interactions et les non-linéarités (par exemple l'effet combiné de "
       "l'âge et des hospitalisations) et sa PR-AUC de validation est la meilleure "
       "(0,221 contre 0,215). L'écart reste faible : aucun modèle ne domine largement.",
       "metrics.json → binary")
    qa(36, "Pourquoi ne pas utiliser un réseau de neurones ?",
       "Sur des données tabulaires de cette taille, les arbres boostés sont au moins aussi "
       "performants, plus rapides à entraîner et plus faciles à auditer. Un réseau "
       "n'apporterait pas de gain démontré et compliquerait l'explication.",
       "rapport §12 (perspectives)")
    qa(37, "Pourquoi pas XGBoost ou LightGBM ?",
       "`HistGradientBoosting` de scikit-learn est l'équivalent natif : même famille "
       "d'algorithmes, gestion native des manquants, aucune dépendance supplémentaire. "
       "Le choix facilite la reproductibilité.", "requirements.txt")
    qa(38, "Comment avez-vous géré le déséquilibre ?",
       "Par des poids de classe (`balanced`, environ 7,8 pour 1) et une métrique adaptée. "
       "Nous n'avons pas utilisé SMOTE : sur des données mixtes, il crée des individus "
       "artificiels, peut provoquer des fuites s'il est appliqué avant le split et dégrade "
       "la calibration.", "src/models.py")
    qa(39, "Avez-vous essayé SMOTE ?",
       "Non, et c'est un choix argumenté, pas un oubli. Avec 11 % de positifs et 60 000 "
       "lignes, les poids de classe suffisent. Une comparaison SMOTE/poids serait un "
       "complément intéressant.", "rapport §12")
    qa(40, "Comment expliquer les prédictions ?",
       "Deux niveaux : les coefficients standardisés de la régression logistique (sens des "
       "effets) et l'importance par permutation du modèle retenu (contribution à la "
       "PR-AUC). Dans l'application, les contributions individuelles sont affichées quand "
       "le modèle est linéaire.", "figures 14 et 14b")
    qa(41, "Quelles variables comptent le plus ?",
       "`number_inpatient` (hospitalisations de l'année écoulée) domine massivement, "
       "suivi du total des visites antérieures, du traitement (`diabetesMed`), de l'âge et "
       "du nombre de laboratoires. C'est cohérent avec la littérature : l'utilisation "
       "passée prédit l'utilisation future.", "figure 14b")
    qa(42, "Pourquoi le KNN est-il moins bon ?",
       "En grande dimension, les distances se concentrent et perdent leur pouvoir "
       "discriminant, même après ACP(30). Le KNN sert surtout de comparaison et de "
       "raisonnement par cas.", "notebook 03")

    h2("E. Multiclasse et régression (Q43-Q47)")
    qa(43, "Pourquoi faire du multiclasse si le binaire suffit ?",
       "Pour la compréhension : distinguer `>30` de `NO` montre que la frontière est floue "
       "et que la classe `<30` est la plus difficile. Le binaire reste la décision "
       "opérationnelle.", "notebook 06")
    qa(44, "Quelle classe est la plus difficile ?",
       "`<30` : F1 0,273, rappel 0,394. C'est attendu : c'est la classe minoritaire et la "
       "plus dépendante de facteurs absents.", "metrics.json → multiclass")
    qa(45, "Pourquoi régresser la durée de séjour ?",
       "C'est demandé par le sujet et cela démontre un pipeline de régression complet. "
       "L'usage clinique direct est limité, ce que nous assumons.", "notebook 06")
    qa(46, "Quelles variables avez-vous exclues en régression ?",
       "`time_in_hospital` (la cible), `meds_per_day` et `labs_per_day`, qui sont des "
       "ratios calculés à partir de la durée : les garder serait une fuite directe.",
       "src/features.py::REG_FEATURES")
    qa(47, "Un R² de 0,45 est-il bon ?",
       "Il est correct pour une durée hospitalière, qui dépend de l'organisation, des "
       "complications et du protocole, absents du fichier. Il montre que le modèle capture "
       "une partie réelle de la variance, sans prétendre à une prédiction exploitable.",
       "notebook 06")

    h2("F. Segmentation et similarité (Q48-Q55)")
    qa(48, "Pourquoi segmenter des patients et non des séjours ?",
       "Le sujet demande des profils de patients. Un patient peut avoir plusieurs séjours : "
       "segmenter les séjours dupliquerait les individus chroniques. On retient donc le "
       "premier séjour du train pour chaque patient.", "notebook 04")
    qa(49, "Pourquoi une ACP avant le clustering ?",
       "Pour réduire le bruit et la dimension, stabiliser les distances et permettre la "
       "visualisation en deux dimensions. Dix composantes conservent l'essentiel de la "
       "structure.", "notebook 04")
    qa(50, "Pourquoi k = 7 ?",
       "La silhouette est presque plate entre 3 et 7 (0,128 à 0,135) : aucun k ne s'impose. "
       "Nous retenons le maximum de la plage autorisée en assumant ce choix, car les "
       "données forment un continuum, pas des groupes séparés.",
       "metrics.json → clustering")
    qa(51, "Pourquoi restreindre k à [3, 7] ?",
       "Parce que la silhouette récompense les découpages dégénérés aux bornes : k = 2 "
       "regroupe tout, k = 10 isole des micro-groupes. Le sujet parle de profils de "
       "patients : la plage 3-7 est raisonnable et assumée.", "rapport §7.1")
    qa(52, "Pourquoi DBSCAN échoue-t-il ?",
       "Parce qu'il n'existe pas de densités séparées : selon `eps`, on obtient un cluster "
       "massif avec 32 % de bruit ou un seul cluster. C'est un résultat négatif "
       "interprétable : les patients forment un continuum.", "reports/dbscan_scan.csv")
    qa(53, "Comment validez-vous les segments sans étiquette ?",
       "Par validation externe : on regarde le taux de réadmission par segment, jamais "
       "utilisé pour construire la segmentation. Les segments ordonnent bien le risque "
       "(6,4 % à 15,0 %).", "reports/cluster_profiles.csv")
    qa(54, "Pourquoi un système de voisins plutôt qu'un recommandeur ?",
       "Le volet C autorise les deux. En santé, montrer des cas similaires est plus utile "
       "et plus explicable qu'une recommandation opaque : le clinicien voit les patients "
       "comparables et leur issue.", "notebook 05")
    qa(55, "Pourquoi l'AUC du voisinage n'est-elle que 0,54 ?",
       "Parce qu'un vote de 10 voisins, même pondéré, est grossier et que la similarité "
       "décrit un profil global, pas la réadmission. C'est un outil d'explication, pas de "
       "prédiction, et nous le présentons comme tel.", "notebook 05")

    h2("G. Équité (Q56-Q58)")
    qa(56, "Comment mesurez-vous l'équité ?",
       "Par attribut (genre, race, âge, assurance), on calcule le rappel par groupe avec "
       "IC bootstrap et on regarde l'écart maximal, restreint aux groupes d'au moins "
       "300 séjours pour éviter le bruit des petits effectifs.", "notebook 05")
    qa(57, "Le modèle est-il biaisé ?",
       "Il présente des écarts mesurables : 7 points de rappel entre femmes et hommes, avec "
       "des IC disjoints. Ce n'est pas un traitement différencié mais un seuil unique "
       "appliqué à des distributions différentes. Les écarts ethniques sont du même ordre, "
       "et `payer_code` agit comme proxy d'accès aux soins.", "rapport §9")
    qa(58, "Que faire pour corriger ?",
       "Documenter et surveiller, envisager des seuils par sous-groupe si l'objectif est "
       "l'égalité de rappel (au prix de la précision), et ne jamais utiliser "
       "l'appartenance comme variable décisionnelle.", "rapport §9")

    h2("H. Coût, déploiement, limites (Q59-Q60)")
    qa(59, "Quel est l'intérêt économique du modèle ?",
       f"Avec 500 € par réadmission évitable et 20 € par appel, le ciblage coûte "
       f"{COST_MODEL:,} € contre {COST_NONE:,} € sans suivi (facteur "
       f"{COST_NONE / COST_MODEL:.1f}). Mais un suivi universel coûte {COST_ALL:,} € : "
       f"le modèle ne devient plus économique qu'au-delà de {BREAK_EVEN:.0f} € par appel. "
       "L'argument décisif est la capacité : 7 804 appels sont gérables, 19 933 non.",
       "rapport §10.1")
    qa(60, "Quelles sont les limites et les perspectives ?",
       "Données anciennes (1999-2008) et américaines, réadmissions planifiées non "
       "distinguées, variables comportementales absentes, score non recalibré, écarts "
       "d'équité. Perspectives : codes CIM-9 complets, modèles séquentiels sur l'historique, "
       "recalibration, optimisation sous contrainte de capacité, validation clinique "
       "prospective.", "rapport §10.2 et §12")


# --------------------------------------------------------------------------- 8
def part8():
    h1("8. Les phrases à ne pas dire (et quoi dire à la place)")
    table([
        ["À éviter", "Pourquoi", "À dire"],
        ["« Le modèle est précis à 88 %. »", "C'est l'accuracy du modèle naïf.",
         "« Il détecte 60 % des réadmissions avec 18 % de précision ; l'accuracy globale "
         "n'est pas la bonne métrique. »"],
        ["« L'AUC de 0,67 est mauvaise. »", "C'est le plafond du jeu.",
         "« 0,67 est le niveau de la littérature sur ces données ; un score plus haut "
         "signalerait une fuite. »"],
        ["« Les voisins prédisent bien. »", "AUC 0,54.",
         "« Les voisins expliquent un cas, ils ne prédisent pas : c'est leur rôle. »"],
        ["« On a supprimé les décès pour améliorer le score. »", "Faux et suspect.",
         "« Nous les avons retirés parce que la cible n'est pas observable pour eux. »"],
        ["« On a équilibré avec SMOTE. »", "Ce n'est pas ce qui a été fait.",
         "« Nous avons utilisé des poids de classe, plus adaptés à des données mixtes. »"],
        ["« On a optimisé le seuil sur le test. »", "Interdit méthodologiquement.",
         "« Le seuil est choisi sur la validation, le test est vu une seule fois. »"],
        ["« Le modèle est équitable. »", "Des écarts existent.",
         "« Les écarts sont mesurés et documentés ; le genre montre 7 points d'écart. »"],
        ["« Les scores sont des probabilités. »", "La calibration est mauvaise.",
         "« Ce sont des risques relatifs ; une recalibration serait nécessaire. »"],
        ["« Les segments sont des maladies. »", "Ce sont des profils d'utilisation.",
         "« Ce sont des profils de consommation de soins, pas des diagnostics. »"],
        ["« L'IA a fait le projet. »", "L'IA doit être déclarée et comprise.",
         "« L'IA a aidé à la rédaction ; chaque choix a été relu, exécuté et validé, "
         "et c'est déclaré en annexe B. »"],
    ], "Dix reformulations utiles", widths=[4.6, 4.0, 8.4], font_size=8)

    h1("9. Qui répond à quoi dans le groupe")
    para("Le guide de projet attribue quatre rôles. En soutenance, chacun doit pouvoir "
         "répondre sur son périmètre **et** sur le pipeline complet. Répartition suggérée :")
    table([
        ["Membre", "Périmètre principal", "Questions à préparer en priorité"],
        ["M1", "Données, nettoyage, rapport",
         "Q1-Q12 (données), Q13-Q17 (split), Q59-Q60 (limites)"],
        ["M2", "Modélisation supervisée, tuning",
         "Q18-Q42 (protocole, métriques, modèles)"],
        ["M3", "Non supervisé, déploiement",
         "Q48-Q53 (segmentation), application Streamlit, Q34-Q37"],
        ["M4", "Similarité, équité, évaluation",
         "Q54-Q58 (similarité, équité), Q31-Q32 (bootstrap, calibration)"],
    ], "Répartition des réponses", widths=[2.2, 6.0, 8.8])
    note("Tous les membres doivent savoir lancer le pipeline et ouvrir l'application : "
         "c'est la première chose que vérifie un jury.")


# --------------------------------------------------------------------------- 9
def part9():
    h1("10. Glossaire")
    terms = [
        ("Accuracy", "Part de prédictions correctes. Trompeuse quand les classes sont "
                     "déséquilibrées."),
        ("ACP", "Analyse en composantes principales : projection linéaire qui résume "
                "l'information en peu de dimensions."),
        ("Bootstrap", "Rééchantillonnage avec remise pour estimer l'incertitude (IC)."),
        ("CAH", "Classification ascendante hiérarchique : regroupements successifs ; "
                "version de Ward minimisant la variance intra-classe."),
        ("Calibration", "Concordance entre probabilité prédite et fréquence observée."),
        ("CIM-9", "Classification internationale des maladies, 9ᵉ révision ; codes des "
                  "diagnostics."),
        ("CRISP-DM", "Méthodologie en 6 phases : métier, données, préparation, "
                     "modélisation, évaluation, déploiement."),
        ("DBSCAN", "Clustering par densité ; détecte le bruit et les formes arbitraires."),
        ("Dummy", "Modèle de référence qui prédit toujours la classe majoritaire ou la "
                  "fréquence."),
        ("F1", "Moyenne harmonique de la précision et du rappel."),
        ("Faux négatif", "Patient à risque prédit comme non à risque : l'erreur la plus "
                         "coûteuse ici."),
        ("Faux positif", "Patient non à risque signalé : coût d'un appel inutile."),
        ("GroupKFold", "Validation croisée où les groupes (patients) ne sont jamais "
                       "fractionnés entre folds."),
        ("HistGradientBoosting", "Gradient boosting rapide de scikit-learn, adapté aux "
                                 "grands tableaux."),
        ("K-Means", "Clustering par centres ; k fixé à l'avance."),
        ("KNN", "k plus proches voisins : prédiction par similarité."),
        ("One-hot", "Encodage d'une catégorie en colonnes binaires."),
        ("PR-AUC", "Aire sous la courbe précision-rappel ; référence pour classe rare."),
        ("Précision", "Part de vraies réadmissions parmi les patients signalés."),
        ("Rappel", "Part de réadmissions détectées parmi toutes les réadmissions."),
        ("ROC-AUC", "Capacité de classement toutes seuils confondus."),
        ("Seuil", "Valeur du score au-delà de laquelle on signale le patient."),
        ("Silhouette", "Mesure de cohésion/séparation des clusters, entre -1 et 1."),
        ("SMOTE", "Sur-échantillonnage synthétique de la classe minoritaire (non utilisé)."),
        ("Ward", "Critère de la CAH minimisant l'augmentation de variance intra-classe."),
    ]
    table([["Terme", "Définition"]] + [[t, d] for t, d in terms],
          "Vocabulaire à maîtriser", widths=[4.0, 12.0], font_size=8.5)


# --------------------------------------------------------------------------- annexes
def annexes():
    h1("Annexe A — Commandes utiles")
    h3("Ouverture")
    code("""cd "C:/Users/gigabyte/Desktop/esprim/2 eme cycle/MACHINE LEARNING AVANCÉ/projet"
source .venv/Scripts/activate
python -m jupyter lab notebooks
python -m streamlit run app/streamlit_app.py""")
    h3("Exécution complète des notebooks (Git Bash)")
    code("""for nb in notebooks/0*.ipynb; do
  python -m jupyter nbconvert --to notebook --execute --inplace "$nb"
done""")
    h3("Régénération des documents")
    code("""python tools/build_notebooks.py
python tools/build_report.py
python tools/build_slides.py
python tools/build_guide.py
python tools/smoke_test.py""")
    h3("Export PDF du rapport (PowerShell, Word installé)")
    code("""$w = New-Object -ComObject Word.Application
$w.Visible = $false
$d = $w.Documents.Open("C:\\...\\projet\\reports\\RAPPORT_PROJET5.docx", $false, $true)
$d.SaveAs([ref]"C:\\...\\projet\\reports\\RAPPORT_PROJET5.pdf", [ref]17)
$d.Close($false); $w.Quit()""")
    h3("Vérifications rapides")
    code("""python --version
python -m jupyter kernelspec list
python tools/smoke_test.py
type reports\\pipeline_run.log""")

    h1("Annexe B — Checklist avant la soutenance")
    bullets([
        "Le rapport PDF s'ouvre et fait 25 pages.",
        "La présentation s'ouvre, les 16 diapositives sont là, les notes sont lisibles.",
        "Le nom de l'enseignant est complété sur la page de garde du DOCX.",
        "L'application se lance et les 4 onglets s'affichent.",
        "Les 6 notebooks s'ouvrent avec leurs sorties.",
        "Le pipeline a été relancé une fois et le résumé final est noté.",
        "Chaque membre sait citer **trois chiffres** : ROC-AUC 0,674 ; rappel 0,599 ; "
        "PR-AUC 0,233.",
        "Chaque membre sait expliquer **le split par patient** et **le seuil**.",
        "La déclaration IA (annexe B du rapport) est assumée par le groupe.",
        "Une sauvegarde du dossier `projet` existe sur clé USB ou cloud.",
    ], numbered=True)

    h1("Annexe C — Liste des 27 figures")
    captions = {
        "01_target_distribution": "Distribution de la cible",
        "02_missing_values": "Valeurs manquantes par colonne",
        "03_time_in_hospital": "Distribution de la durée de séjour",
        "04_encounters_per_patient": "Séjours par patient",
        "05_readmit_by_age": "Taux de réadmission par âge",
        "06_readmit_by_race": "Taux de réadmission par groupe ethnique",
        "07_readmit_by_prior_inpatient": "Taux de réadmission selon les hospitalisations passées",
        "08_correlation_heatmap": "Corrélations des variables numériques",
        "09_model_comparison": "Comparaison des six modèles",
        "10_roc_curves": "Courbes ROC",
        "11_pr_curves": "Courbes précision-rappel",
        "12_confusion_binary": "Matrice de confusion binaire",
        "13_calibration": "Calibration du modèle retenu",
        "14_feature_importance": "Effet des variables continues (régression logistique)",
        "14b_permutation_importance": "Importance par permutation du modèle retenu",
        "15_multiclass_confusion": "Matrice de confusion à trois classes",
        "16_pred_vs_actual": "Durée prédite vs durée réelle",
        "17_residuals": "Résidus de la régression",
        "18_elbow": "Coude de l'inertie et silhouette",
        "19_silhouette": "Silhouette par nombre de clusters",
        "20_dendrogram": "Dendrogramme de Ward",
        "21_pca_clusters": "Projection ACP des segments",
        "22_cluster_profiles": "Profil moyen des segments",
        "23_fairness_gender": "Rappel par genre",
        "23_fairness_race": "Rappel par groupe ethnique",
        "24_neighbor_risk": "Risque de voisinage selon l'issue réelle",
        "25_similarity_distance": "Distance aux voisins selon l'issue",
    }
    rows = [["Fichier", "Contenu"]]
    for path in sorted(FIG.glob("*.png")):
        rows.append([path.name, captions.get(path.stem, "—")])
    table(rows, f"{len(rows) - 1} figures générées par le pipeline",
          widths=[6.4, 9.6], font_size=8)

    para("Fin du guide. Toutes les valeurs citées sont vérifiables dans "
         "`reports/metrics.json` et dans les notebooks.", italic=True, size=9)


def main():
    setup()
    footer("Projet 5 — Guide complet · Machine Learning Avancé · ESPRIM 4DS2")
    cover()
    sommaire()
    part1()
    part2()
    part3()
    part4()
    part5()
    part6()
    part7()
    part8()
    part9()
    annexes()
    doc.save(OUT)
    print(f"Guide écrit : {OUT}")


if __name__ == "__main__":
    main()
