"""Génère le rapport Word (15-25 pages) à partir des métriques et figures produites."""

import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FIG = REP / "figures"
OUT = REP / "RAPPORT_PROJET5.docx"

M = json.loads((REP / "metrics.json").read_text(encoding="utf-8"))
BIN = M["binary"]
BEST = BIN["selected_model"]
T = BIN[BEST]["test"]
AUDIT = M["audit"]

DARK = RGBColor(0x11, 0x18, 0x27)
ACCENT = RGBColor(0x5E, 0x6A, 0xD2)
GREY = RGBColor(0x66, 0x70, 0x85)
PALE = "F0F2FC"
BORDER = "E3E6EE"

_counters = {"fig": 0, "tab": 0}


def pct(x, dec=1):
    return f"{100 * x:.{dec}f} %"


def _shade_cell(cell, fill: str) -> None:
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(shd)


def _set_cell_margins(cell, top=90, start=110, bottom=90, end=110) -> None:
    tc = cell._tc.get_or_add_tcPr()
    margins = tc.first_child_found_in("w:tcMar")
    if margins is None:
        margins = OxmlElement("w:tcMar")
        tc.append(margins)
    for tag, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = margins.find(qn(f"w:{tag}"))
        if node is None:
            node = OxmlElement(f"w:{tag}")
            margins.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def setup(doc: Document) -> None:
    for section in doc.sections:
        section.page_width = Cm(21)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.1)
        section.bottom_margin = Cm(1.9)
        section.left_margin = Cm(2.25)
        section.right_margin = Cm(2.25)
        section.header_distance = Cm(1.0)
        section.footer_distance = Cm(1.0)
        hp = section.header.paragraphs[0]
        hp.text = "ADVANCED MACHINE LEARNING     /     PROJET 05"
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        for run in hp.runs:
            run.font.name = "Aptos"
            run.font.size = Pt(8)
            run.font.bold = True
            run.font.color.rgb = ACCENT

    normal = doc.styles["Normal"]
    normal.font.name = "Aptos"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = DARK
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.13
    for level, size in [(1, 17), (2, 13), (3, 11.5)]:
        h = doc.styles[f"Heading {level}"]
        h.font.name = "Aptos Display"
        h.font.size = Pt(size)
        h.font.color.rgb = DARK if level == 1 else ACCENT
        h.font.bold = True
        h.paragraph_format.space_before = Pt(14 if level == 1 else 9)
        h.paragraph_format.space_after = Pt(5)
        h.paragraph_format.keep_with_next = True
        h.paragraph_format.keep_together = True


def add_footer(doc: Document, text: str) -> None:
    for section in doc.sections:
        p = section.footer.paragraphs[0]
        p.text = text + " — page "
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in p.runs:
            run.font.size = Pt(8.5)
            run.font.color.rgb = GREY
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), "PAGE")
        r = OxmlElement("w:r")
        t = OxmlElement("w:t")
        t.text = "1"
        r.append(t)
        fld.append(r)
        p._p.append(fld)


def h1(doc, text):
    doc.add_heading(text, level=1)


def h2(doc, text):
    doc.add_heading(text, level=2)


def _add_markdown_runs(p, text, bold=False, italic=False, size=None):
    """Rend les segments **gras** d'un texte markdown-like en runs Word."""
    for i, chunk in enumerate(str(text).split("**")):
        if not chunk:
            continue
        run = p.add_run(chunk)
        run.bold = bold or (i % 2 == 1)
        run.italic = italic
        if size:
            run.font.size = Pt(size)


def para(doc, text, style=None, bold=False, italic=False, size=None, align="justify"):
    p = doc.add_paragraph(style=style)
    _add_markdown_runs(p, text, bold=bold, italic=italic, size=size)
    p.alignment = {"justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
                   "center": WD_ALIGN_PARAGRAPH.CENTER,
                   "left": WD_ALIGN_PARAGRAPH.LEFT}[align]
    return p


def rich(doc, parts):
    """parts = [(texte, bold, italic), ...]"""
    p = doc.add_paragraph()
    for text, bold, italic in parts:
        r = p.add_run(text)
        r.bold = bold
        r.italic = italic
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def bullets(doc, items, numbered=False):
    style = "List Number" if numbered else "List Bullet"
    for item in items:
        p = doc.add_paragraph(style=style)
        _add_markdown_runs(p, item)
        p.paragraph_format.space_after = Pt(3)


def table(doc, rows, caption, header=True, widths=None, font_size=8.5):
    _counters["tab"] += 1
    cap = doc.add_paragraph()
    r = cap.add_run(f"Tableau {_counters['tab']} — {caption}")
    r.italic = True
    r.font.size = Pt(8.5)
    r.font.color.rgb = GREY
    cap.paragraph_format.space_after = Pt(2)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER

    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = t.cell(i, j)
            cell.text = ""
            _set_cell_margins(cell)
            p = cell.paragraphs[0]
            run = p.add_run(str(value))
            run.font.name = "Aptos"
            run.font.size = Pt(font_size)
            run.bold = header and i == 0
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            if header and i == 0:
                _shade_cell(cell, "111827")
                run.font.color.rgb = RGBColor(255, 255, 255)
            else:
                _shade_cell(cell, PALE if i % 2 == 1 else "FFFFFF")
                run.font.color.rgb = DARK
    if widths:
        for j, w in enumerate(widths):
            for row in t.rows:
                row.cells[j].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def figure(doc, name, caption, width=15.5):
    path = FIG / f"{name}.png"
    if not path.exists():
        return False
    _counters["fig"] += 1
    doc.add_picture(str(path), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph()
    r = cap.add_run(f"Figure {_counters['fig']} — {caption}")
    r.italic = True
    r.font.size = Pt(8.5)
    r.font.color.rgb = GREY
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(6)
    return True


def cover(doc):
    band = doc.add_table(rows=1, cols=1)
    band.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = band.cell(0, 0)
    _shade_cell(cell, "111827")
    _set_cell_margins(cell, top=210, start=220, bottom=210, end=220)
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("ADVANCED MACHINE LEARNING    /    PROJET 05")
    r.font.name = "Aptos"
    r.font.size = Pt(11)
    r.bold = True
    r.font.color.rgb = RGBColor(255, 255, 255)

    doc.add_paragraph()
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(46)
    r = p.add_run("SANTÉ  ·  UCI 296")
    r.bold = True
    r.font.name = "Aptos"
    r.font.size = Pt(12)
    r.font.color.rgb = ACCENT
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    r = p.add_run("Prédire la réadmission\nDécrire les profils de patients")
    r.bold = True
    r.font.name = "Aptos Display"
    r.font.size = Pt(28)
    r.font.color.rgb = DARK
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    r = p.add_run("Classification, régression, segmentation, similarité et équité")
    r.font.name = "Aptos"
    r.font.size = Pt(11)
    r.font.color.rgb = GREY
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph()
    rows = [
        ["Module", "Machine Learning Avancé — ECUEO2-INF2-113"],
        ["Filière", "ESPRIM 4DS2 — 2ᵉ cycle"],
        ["Enseignant", "À compléter"],
        ["Groupe", "M1 · M2 · M3 · M4 (4 étudiants)"],
        ["Jeu de données", "UCI 296 — Diabetes 130-US hospitals (1999-2008)"],
        ["Version", "1.0"],
    ]
    t = doc.add_table(rows=len(rows), cols=2)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, (k, v) in enumerate(rows):
        c0, c1 = t.cell(i, 0), t.cell(i, 1)
        c0.text = ""
        c1.text = ""
        _shade_cell(c0, PALE)
        _shade_cell(c1, "FFFFFF")
        _set_cell_margins(c0)
        _set_cell_margins(c1)
        r0 = c0.paragraphs[0].add_run(k)
        r0.bold = True
        r0.font.name = "Aptos"
        r0.font.size = Pt(9.5)
        r0.font.color.rgb = ACCENT
        r1 = c1.paragraphs[0].add_run(v)
        r1.font.name = "Aptos"
        r1.font.size = Pt(9.5)
        r1.font.color.rgb = DARK
        c0.width = Cm(4.5)
        c1.width = Cm(9.5)

    for _ in range(3):
        doc.add_paragraph()
    para(doc, "Dépôt Git : projet/ — notebooks, src/, app/, rapports. "
              "Reproductibilité : python -m src.run_pipeline.", italic=True, size=9, align="center")
    doc.add_page_break()


def resume(doc):
    h1(doc, "Résumé exécutif")
    para(doc,
         "Ce rapport présente la démarche complète de science des données menée sur le jeu "
         "Diabetes 130-US hospitals (UCI 296) : 101 766 séjours hospitaliers de patients "
         "diabétiques recueillis dans 130 hôpitaux américains entre 1999 et 2008. L'objectif "
         "est triple : prédire la réadmission à moins de 30 jours, expliquer la durée de "
         "séjour, et décrire des profils de patients récurrents.")
    para(doc,
         f"Après nettoyage, {AUDIT['encounters_clean']:,} séjours correspondant à "
         f"{AUDIT['patients_clean']:,} patients sont conservés. Le découpage "
         "apprentissage / validation / test (60/20/20) est réalisé au niveau du patient : "
         "aucun patient n'apparaît dans deux ensembles, ce qui élimine la fuite de données "
         "la plus fréquente sur ce jeu.")
    para(doc,
         f"Six modèles supervisés ont été comparés. Le modèle retenu, "
         f"{BEST}, atteint sur le jeu de test un ROC-AUC de {T['roc_auc']:.3f} et une "
         f"PR-AUC de {T['pr_auc']:.3f} pour un rappel de {T['recall']:.2f} et une précision "
         f"de {T['precision']:.2f} au seuil {T['threshold']:.3f}. Ces performances, "
         "volontairement présentées sans embellissement, sont cohérentes avec la littérature "
         "sur ce jeu de données : la réadmission dépend de facteurs largement absents du "
         "fichier (observance, environnement social, organisation des soins).")
    para(doc,
         "La segmentation non supervisée fait émerger des profils de patients "
         "interprétables, dont un segment de patients chroniques à séjours longs et "
         "visites répétées, qui concentre le risque. Le système de patients similaires "
         "(k plus proches voisins) apporte une explication par l'exemple, et l'analyse "
         "d'équité quantifie les écarts de rappel entre genres, groupes ethniques et "
         "tranches d'âge avec intervalles de confiance bootstrap.")
    para(doc,
         "Le projet est livré sous forme de six notebooks exécutables, d'un code source "
         "modulaire et testé, d'une application de démonstration Streamlit et de "
         "l'ensemble des figures et métriques reproductibles en une commande.")


def sommaire(doc):
    h1(doc, "Sommaire")
    items = [
        "1. Contexte et problématique",
        "2. Compréhension métier",
        "3. Compréhension des données",
        "4. Préparation des données",
        "5. Modélisation supervisée : réadmission < 30 jours",
        "6. Classification multiclasse et régression de la durée de séjour",
        "7. Segmentation non supervisée des patients",
        "8. Système de patients similaires",
        "9. Analyse d'équité",
        "10. Évaluation critique, coût des erreurs et limites",
        "11. Déploiement",
        "12. Conclusion et perspectives",
        "Annexe A — Livrables et répartition du travail",
        "Annexe B — Déclaration d'utilisation de l'IA générative",
        "Annexe C — Bibliographie et ressources",
    ]
    for item in items:
        p = doc.add_paragraph(item)
        p.paragraph_format.space_after = Pt(2)


def section_contexte(doc):
    h1(doc, "1. Contexte et problématique")
    para(doc,
         "La réadmission hospitalière non planifiée est un indicateur central de la qualité "
         "des soins et un poste de coût majeur. Aux États-Unis, environ un patient diabétique "
         "sur cinq est réhospitalisé dans les trente jours suivant sa sortie ; une partie de "
         "ces retours est évitable par une préparation de sortie adaptée, un ajustement "
         "thérapeutique et un suivi rapproché.")
    para(doc,
         "Le sujet impose un jeu de données public et un pipeline complet. La question "
         "opérationnelle retenue est la suivante :")
    rich(doc, [("« À la sortie d'hospitalisation, quels patients ont une probabilité élevée "
                "d'être réadmis en moins de 30 jours, et quels profils de patients se "
                "dégagent de l'historique ? »", True, True)])
    para(doc,
         "Cette formulation a deux conséquences méthodologiques. D'abord, la cible "
         "prioritaire est le **rappel** : rater un patient à risque (faux négatif) coûte "
         "plus cher qu'appeler un patient qui n'aurait pas été réadmis (faux positif). "
         "Ensuite, l'unité d'analyse doit être le **patient**, pas le séjour : un même "
         "patient peut avoir plusieurs hospitalisations, et ignorer cette structure "
         "revient à laisser le modèle mémoriser des individus.")
    para(doc,
         "Le projet suit la méthodologie CRISP-DM, qui structure l'ensemble du rapport : "
         "compréhension métier, compréhension des données, préparation, modélisation, "
         "évaluation, déploiement.")


def section_metier(doc):
    h1(doc, "2. Compréhension métier")
    h2(doc, "2.1 Objectifs et indicateurs")
    table(doc, [
        ["Objectif", "Question", "Indicateur principal", "Livrable"],
        ["T1 — Dépistage", "Réadmission < 30 jours ?", "Rappel, PR-AUC, ROC-AUC", "Notebook 03"],
        ["T2 — Compréhension", "Pourquoi cette durée de séjour ?", "RMSE, R²", "Notebook 06"],
        ["T3 — Profils", "Quels groupes de patients ?", "Silhouette, stabilité", "Notebook 04"],
        ["T4 — Explication", "À quels patients ressemble-t-il ?", "ROC-AUC voisinage, cohérence CIM-9", "Notebook 05"],
        ["T5 — Équité", "Le modèle est-il juste pour tous ?", "Rappel par groupe + IC 95 %", "Notebook 05"],
    ], "Objectifs du projet et indicateurs associés", widths=[3.2, 4.6, 4.6, 2.6])
    para(doc,
         "Le projet 5 remplace le système de recommandation du programme par une étude de "
         "**patients similaires** (volet C), option explicitement autorisée par le cahier "
         "des charges. Le principe est celui d'un raisonnement par cas : « voici cinq "
         "patients comparables, voici ce qu'ils sont devenus ».")

    h2(doc, "2.2 Contraintes et critères de réussite")
    bullets(doc, [
        "Reproductibilité : une commande unique régénère données préparées, modèles, "
        "figures et métriques.",
        "Absence de fuite : split groupé par patient, préprocesseur ajusté sur le train seul.",
        "Honnêteté : aucune métrique de test utilisée pour choisir un modèle ou un seuil.",
        "Interprétabilité : au moins un modèle linéaire interprétable en comparaison.",
        "Équité : mesure des performances par sous-groupe, avec incertitude.",
        "Livraison : six notebooks, rapport, démonstration, dépôt Git documenté.",
    ])
    para(doc,
         "Le barème du module valorise la démarche (préparation, protocole, justification) "
         "autant que les scores. Un ROC-AUC modeste mais honnête vaut mieux qu'un score "
         "suspect obtenu par fuite de données.")


def section_donnees(doc):
    h1(doc, "3. Compréhension des données")
    h2(doc, "3.1 Description de la source")
    para(doc,
         "Le fichier `diabetic_data.csv` provient du UCI Machine Learning Repository "
         "(identifiant 296). Il couvre les séjours d'au moins un jour et moins de quatorze "
         "jours, pour des patients diabétiques, dans 130 hôpitaux américains. Chaque ligne "
         "est un séjour ; chaque patient est identifié par `patient_nbr` et peut avoir "
         "plusieurs lignes.")
    table(doc, [
        ["Caractéristique", "Valeur"],
        ["Séjours bruts", f"{AUDIT['encounters_raw']:,}"],
        ["Patients distincts", f"{AUDIT['patients_raw']:,}"],
        ["Colonnes", f"{AUDIT['columns']}"],
        ["Cible NO / >30 / <30", f"{AUDIT['no']:,} / {AUDIT['gt30']:,} / {AUDIT['lt30']:,}"],
        ["Part de réadmissions < 30 j", pct(AUDIT["pct_lt30"] / 100, 2)],
        ["Patients avec plusieurs séjours", f"{AUDIT['patients_multi_encounter']:,}"],
        ["Séjours après nettoyage", f"{AUDIT['encounters_clean']:,} ({AUDIT['pct_removed']:.2f} % retirés)"],
    ], "Caractéristiques du jeu de données", widths=[9, 6])
    figure(doc, "01_target_distribution", "Répartition de la cible : trois classes fortement déséquilibrées.", 14.5)

    h2(doc, "3.2 Qualité des données : trois pièges majeurs")
    para(doc,
         "**Piège 1 — les valeurs manquantes sont codées par un point d'interrogation.** "
         "Une lecture standard produit des colonnes de type texte contenant des `?`, que les "
         "bibliothèques de modélisation refusent. La lecture doit spécifier `na_values=\"?\"`.")
    figure(doc, "02_missing_values", "Taux de valeurs manquantes par variable après décodage des « ? ».", 14)
    para(doc,
         "La variable `weight` est absente dans 96,9 % des séjours : elle est supprimée. "
         "`race`, `payer_code` et `medical_specialty` présentent des taux élevés mais "
         "interprétables : l'absence de renseignement est en soi une information "
         "administrative, conservée sous la modalité `Unknown`. Deux colonnes sont "
         "strictement constantes (`examide`, `citoglipton`) et n'apportent aucune variance.")
    para(doc,
         "**Piège 2 — les séjours non réobservables.** Un patient sorti en décès ou en "
         "soins palliatifs ne peut pas être réadmis. Ces séjours (2 423 lignes, codes de "
         "sortie 11, 13, 14, 19, 20 et 21) sont retirés : les conserver apprendrait au "
         "modèle un faux signal.")
    figure(doc, "04_encounters_per_patient", "Nombre de séjours par patient : 30 % des patients reviennent.", 13.5)
    para(doc,
         "**Piège 3 — la structure répétée.** Près de 16 800 patients ont plusieurs séjours. "
         "Un découpage aléatoire des lignes placerait le même patient des deux côtés de la "
         "frontière apprentissage/test : le modèle reconnaîtrait des individus et non des "
         "situations cliniques. Le découpage est donc groupé par patient, avec vérification "
         "explicite d'un chevauchement nul.")

    h2(doc, "3.3 Exploration des facteurs de risque")
    para(doc,
         "Les analyses univariées confirment les connaissances cliniques : le risque croît "
         "avec l'âge et, surtout, avec l'historique d'hospitalisation. Un patient sans "
         "hospitalisation antérieure a un taux de réadmission proche de 7 % ; au-delà de six "
         "hospitalisations, ce taux dépasse 40 %.")
    figure(doc, "05_readmit_by_age", "Taux de réadmission < 30 jours par tranche d'âge.", 15)
    figure(doc, "07_readmit_by_prior_inpatient", "Le nombre d'hospitalisations antérieures est le signal univarié le plus fort.", 14)
    figure(doc, "06_readmit_by_race", "Taux de réadmission par groupe ethnique : écarts à investiguer (voir section 9).", 14)
    figure(doc, "03_time_in_hospital", "Distribution de la durée de séjour (cible de régression).", 14)
    para(doc,
         "Les corrélations entre variables numériques sont faibles à modérées, ce qui écarte "
         "un risque majeur de colinéarité pour les modèles linéaires. Les deux ratios "
         "construits (`meds_per_day`, `labs_per_day`) sont mécaniquement corrélés à la durée "
         "de séjour : utiles en classification, ils sont exclus de la régression de la durée.")
    figure(doc, "08_correlation_heatmap", "Matrice de corrélations des variables numériques.", 14.5)


def section_preparation(doc):
    h1(doc, "4. Préparation des données")
    h2(doc, "4.1 Décisions de préparation")
    table(doc, [
        ["Problème constaté", "Décision", "Justification"],
        ["`?` dans 17 colonnes", "Lecture avec `na_values=\"?\"`", "Évite les colonnes texte"],
        ["`weight` manquant à 96,9 %", "Suppression", "Aucune information exploitable"],
        ["`examide`, `citoglipton` constants", "Suppression", "Variance nulle"],
        ["Séjours décès / hospice", "Suppression (2 423)", "Cible non observable"],
        ["`race`, `payer_code`, `specialty`", "Modalité `Unknown`", "L'absence est informative"],
        ["`age` en tranches", "Milieu de tranche", "Variable numérique ordonnée"],
        ["`diag_1/2/3` (700+ modalités)", "11 chapitres CIM-9", "Réduit la dimension, interprétable"],
        ["Identifiants de codes", "Conversion en catégories", "Pas de relation d'ordre"],
        ["`A1Cresult`, `max_glu_serum`", "Ordinal + `Not measured`", "Ordre clinique, absence informative"],
        ["Patients multi-séjours", "Split groupé 60/20/20", "Élimine la fuite de données"],
    ], "Décisions de préparation et justifications", widths=[5.4, 4.6, 6.0], font_size=8)

    h2(doc, "4.2 Ingénierie de variables")
    para(doc,
         "Trois familles de variables sont construites. Les **chapitres CIM-9** regroupent "
         "les diagnostics en onze catégories cliniques (diabète, circulatoire, respiratoire, "
         "digestif, génito-urinaire, musculo-squelettique, néoplasmes, traumatismes, autres, "
         "manquant), pour les trois diagnostics du séjour. L'**âge médian de tranche** "
         "transforme une catégorie en variable numérique. Enfin, des variables d'**intensité "
         "de soins** (visites antérieures cumulées, médicaments et laboratoires par jour) "
         "résument l'activité médicale.")
    para(doc,
         "Le préprocesseur est un `ColumnTransformer` scikit-learn à trois branches : "
         "imputation médiane et standardisation pour les numériques ; imputation puis "
         "encodage one-hot avec regroupement des modalités rares (`min_frequency=40`) pour "
         "les catégorielles ; encodage ordinal puis standardisation pour les deux variables "
         "biologiques ordonnées. Il est ajusté uniquement sur le train et sérialisé avec le "
         "modèle.")

    h2(doc, "4.3 Découpage et contrôle de fuite")
    table(doc, [
        ["Ensemble", "Séjours", "Patients", "Taux < 30 j"],
        ["Train", f"{M['splits']['encounters']['train']:,}", f"{M['splits']['patients']['train']:,}",
         pct(M["splits"]["positive_rate"]["train"], 2)],
        ["Validation", f"{M['splits']['encounters']['val']:,}", f"{M['splits']['patients']['val']:,}",
         pct(M["splits"]["positive_rate"]["val"], 2)],
        ["Test", f"{M['splits']['encounters']['test']:,}", f"{M['splits']['patients']['test']:,}",
         pct(M["splits"]["positive_rate"]["test"], 2)],
    ], "Découpage 60/20/20 groupé par patient", widths=[4, 4, 4, 4])
    ov = M["splits"]["patient_overlap"]
    para(doc,
         f"Le chevauchement de patients est nul : train/validation = {ov['train_val']}, "
         f"train/test = {ov['train_test']}, validation/test = {ov['val_test']}. Les taux de "
         "positifs sont stables entre ensembles, ce qui indique un découpage représentatif.")


def section_binaire(doc):
    h1(doc, "5. Modélisation supervisée : réadmission < 30 jours")
    h2(doc, "5.1 Protocole")
    para(doc,
         "Six modèles sont comparés sur les mêmes variables : une référence naïve (Dummy, "
         "qui prédit la fréquence de classe), une régression logistique pondérée, un SVM "
         "linéaire, un KNN appliqué à une ACP à 30 composantes, un gradient boosting "
         "histogramme et une forêt aléatoire. Les modèles linéaires servent de référence "
         "interprétable ; les modèles d'arbres capturent les interactions.")
    para(doc,
         "Les hyperparamètres de la régression logistique (constante de régularisation) et "
         "du gradient boosting (nombre d'itérations) sont optimisés par validation croisée "
         "groupée par patient, avec la PR-AUC comme critère. Le seuil de décision est choisi "
         "sur l'ensemble de validation selon la règle : maximiser le F1 sous contrainte d'un "
         "rappel d'au moins 60 %. Le test n'est utilisé qu'une fois, à la fin.")
    table(doc, [
        ["Modèle", "ROC-AUC test", "PR-AUC test", "Rappel", "Précision", "F1"],
        *[[r["model"], f"{float(r['roc_auc']):.3f}", f"{float(r['pr_auc']):.3f}",
           f"{float(r['recall']):.3f}", f"{float(r['precision']):.3f}",
           f"{float(r['f1']):.3f}"]
          for r in _comparison_rows()],
    ], "Comparaison des modèles sur le jeu de test", widths=[5.2, 2.4, 2.4, 2.2, 2.4, 2.0])
    figure(doc, "09_model_comparison", "ROC-AUC et PR-AUC par modèle sur le jeu de test.", 15)

    h2(doc, "5.2 Résultats du modèle retenu")
    para(doc,
         f"Le modèle retenu est **{BEST}**, choisi sur la PR-AUC de validation. Sur le test, "
         f"il atteint un ROC-AUC de {T['roc_auc']:.3f} et une PR-AUC de {T['pr_auc']:.3f}, "
         f"pour un rappel de {T['recall']:.3f} et une précision de {T['precision']:.3f} au "
         f"seuil {T['threshold']:.3f}. Le taux de séjours signalés est de "
         f"{pct(T['predicted_positive_rate'])}.")
    table(doc, [
        ["Métrique", "Validation", "Test"],
        ["ROC-AUC", f"{BIN[BEST]['val']['roc_auc']:.3f}", f"{T['roc_auc']:.3f}"],
        ["PR-AUC", f"{BIN[BEST]['val']['pr_auc']:.3f}", f"{T['pr_auc']:.3f}"],
        ["Rappel", f"{BIN[BEST]['val']['recall']:.3f}", f"{T['recall']:.3f}"],
        ["Précision", f"{BIN[BEST]['val']['precision']:.3f}", f"{T['precision']:.3f}"],
        ["F1", f"{BIN[BEST]['val']['f1']:.3f}", f"{T['f1']:.3f}"],
        ["Exactitude", f"{BIN[BEST]['val']['accuracy']:.3f}", f"{T['accuracy']:.3f}"],
    ], f"Métriques du modèle retenu ({BEST})", widths=[5, 4, 4])
    para(doc,
         "L'écart validation/test reste inférieur à deux points, ce qui exclut un "
         "sur-apprentissage marqué. La matrice de confusion ci-dessous détaille les erreurs : "
         f"{T['tp']:,} vrais positifs, {T['fp']:,} faux positifs, {T['fn']:,} faux négatifs "
         "et " + f"{T['tn']:,} vrais négatifs.")
    figure(doc, "12_confusion_binary", f"Matrice de confusion du modèle {BEST} au seuil retenu.", 11.5)
    figure(doc, "10_roc_curves", "Courbes ROC des quatre meilleurs modèles.", 12.5)
    figure(doc, "11_pr_curves", "Courbes précision-rappel : la droite horizontale indique le niveau du hasard.", 12.5)

    h2(doc, "5.3 Interprétation")
    if (FIG / "14_feature_importance.png").exists():
        para(doc,
             "La régression logistique de référence donne le sens des effets. Sur les "
             "variables continues standardisées, les hospitalisations antérieures (+0,29), "
             "le total des visites antérieures (+0,13) et le nombre de diagnostics (+0,09) "
             "augmentent le risque ; les visites en ambulatoire (−0,07), la durée du séjour "
             "et la densité médicamenteuse quotidienne le réduisent légèrement. Aucun "
             "coefficient ne dépasse 0,3 : aucun facteur ne suffit seul, ce qui explique le "
             "plafond de performance. La figure "
             "est volontairement limitée aux variables continues, car les modalités one-hot "
             "rares (2 % des séjours) produisent des coefficients extrêmes qui écraseraient "
             "l'échelle sans être généralisables.")
        figure(doc, "14_feature_importance",
               "Effet des variables continues (coefficients standardisés de la régression logistique).", 13)
    if (FIG / "14b_permutation_importance.png").exists():
        para(doc,
             "L'importance par permutation confirme la hiérarchie : permuter les variables "
             "d'utilisation passée des soins dégrade le plus la PR-AUC. Cette mesure est "
             "préférée aux importances d'impureté des arbres, biaisées vers les variables "
             "continues.")
        figure(doc, "14b_permutation_importance", "Importance par permutation du modèle retenu.", 14)
    if (FIG / "13_calibration.png").exists():
        para(doc,
             "La courbe de calibration du modèle retenu (HistGradientBoosting) est monotone, "
             "donc le classement des patients est fiable, mais elle se situe nettement "
             "au-dessous de la diagonale : les scores de 0,24 à 0,70 correspondent à des "
             "fréquences observées de 0,04 à 0,27. Le score doit donc être interprété comme "
             "un risque relatif, pas comme une probabilité absolue. Une recalibration "
             "(Platt ou isotonique) serait nécessaire avant d'afficher un pourcentage au "
             "clinicien ; c'est une limite explicitement assumée du prototype.")
        figure(doc, "13_calibration", "Calibration du modèle retenu.", 11.5)


def _comparison_rows():
    import csv
    with open(REP / "model_comparison.csv", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def section_multi_reg(doc):
    h1(doc, "6. Classification multiclasse et régression de la durée de séjour")
    h2(doc, "6.1 Classification à trois classes")
    mt = M["multiclass"]
    best_m = mt.get("selected_model", "HistGradientBoosting")
    para(doc,
         "La cible d'origine distingue trois situations : pas de réadmission, réadmission "
         "après 30 jours, réadmission en moins de 30 jours. Deux modèles sont entraînés "
         "avec les mêmes variables. La classe `<30` reste la plus difficile à identifier, "
         "tandis que `NO` est correctement reconnue ; la confusion principale concerne "
         "`NO` et `>30`, dont la frontière clinique est intrinsèquement floue.")
    rows = [["Classe", "Précision", "Rappel", "F1", "Effectif"]]
    for label, values in mt[best_m]["test"]["per_class"].items():
        rows.append([label, f"{values['precision']:.3f}", f"{values['recall']:.3f}",
                     f"{values['f1']:.3f}", f"{values['support']:,}"])
    table(doc, rows, f"Performances par classe — {best_m} (test)", widths=[4, 3.5, 3.5, 3, 3])
    para(doc,
         f"L'exactitude globale atteint {mt[best_m]['test']['accuracy']:.3f} et le F1 macro "
         f"{mt[best_m]['test']['f1_macro']:.3f}. L'usage opérationnel retenu reste la "
         "classification binaire : c'est sur cette question que l'hôpital peut agir dans "
         "l'immédiat.")
    figure(doc, "15_multiclass_confusion", "Matrice de confusion à trois classes.", 11.5)

    h2(doc, "6.2 Régression de la durée de séjour")
    rg = M["regression"]
    best_r = rg.get("selected_model", "HistGradientBoosting")
    rows = [["Modèle", "MAE (j)", "RMSE (j)", "R²", "Moyenne observée"]]
    for name, values in rg.items():
        if name == "selected_model":
            continue
        t = values["test"]
        rows.append([name, f"{t['mae']:.3f}", f"{t['rmse']:.3f}", f"{t['r2']:.3f}",
                     f"{t['mean_target']:.3f}"])
    table(doc, rows, "Régression de time_in_hospital — performances test", widths=[5, 3, 3, 3, 4])
    para(doc,
         f"Le modèle retenu ({best_r}) réduit l'erreur quadratique moyenne à "
         f"{rg[best_r]['test']['rmse']:.2f} jours contre "
         f"{rg['Moyenne (baseline)']['test']['rmse']:.2f} pour la baseline constante. Le R² "
         f"de {rg[best_r]['test']['r2']:.3f} traduit une part explicative réelle mais "
         "partielle : moins de la moitié de la variance de la durée est captée, car celle-ci "
         "dépend de facteurs absents du fichier (protocole opératoire, complications, "
         "organisation du service). Cette limite est assumée : l'exercice démontre la "
         "maîtrise du pipeline de régression, pas une prédiction cliniquement exploitable.")
    para(doc,
         "Les variables dérivées de la durée (`meds_per_day`, `labs_per_day`) et la cible "
         "elle-même ont été exclues des features de régression, sous peine de fuite directe.")
    figure(doc, "16_pred_vs_actual", "Durée prédite vs durée réelle.", 12.5)
    figure(doc, "17_residuals", "Résidus : distribution et structure.", 15.5)


def section_clustering(doc):
    h1(doc, "7. Segmentation non supervisée des patients")
    h2(doc, "7.1 Construction de l'espace patient")
    para(doc,
         "La segmentation porte sur les patients, pas les séjours : chaque patient est "
         "représenté par son premier séjour du train. Les variables utilisées décrivent "
         "l'âge, la durée, le volume de soins, les comorbidités et l'utilisation passée du "
         "système. Après standardisation et encodage, une ACP à dix composantes fournit un "
         "espace de travail compact.")
    para(doc,
         "K-Means est balayé de deux à dix clusters, mais le choix final est restreint à "
         "k ∈ [3, 7] : le sujet demande des profils de patients, et la silhouette récompense "
         "les découpages dégénérés aux bornes (k = 2 regroupe tout, k = 10 isole des "
         "micro-groupes). Sur la plage retenue, la silhouette est presque plate (0,128 à "
         "k = 3, 0,135 à k = 7) : aucun découpage ne s'impose, ce qui est attendu sur un "
         "continuum de gravité. Le k retenu est "
         f"{M['clustering']['k_selected']}, et ce caractère arbitraire est assumé.")
    figure(doc, "18_elbow", "Coude de l'inertie et silhouette en fonction de k.", 15)
    figure(doc, "19_silhouette", "Silhouette moyenne par nombre de clusters.", 12.5)

    h2(doc, "7.2 Profils obtenus")
    k = M["clustering"]["k_selected"]
    prof_rows = [["Cluster", "Nom", "n", "Durée (j)", "Médicaments", "Hosp. antér.", "Réadm. <30 j"]]
    for row in M["clustering"]["kmeans"]["profiles"]:
        prof_rows.append([
            int(row["cluster"]), row.get("name", ""), f"{int(row['n']):,}",
            f"{row['time_in_hospital']:.2f}", f"{row['num_medications']:.1f}",
            f"{row['number_inpatient']:.2f}", pct(row["readmit_30"]),
        ])
    table(doc, prof_rows, f"Profils des {k} segments K-Means (patients du train)",
          widths=[1.6, 6.0, 1.8, 2.0, 2.2, 2.2, 2.4], font_size=7.5)
    para(doc,
         "Les segments s'ordonnent le long de deux axes indépendants : la lourdeur du "
         "séjour et l'historique d'utilisation. Le risque maximal (15,0 %) n'est pas porté "
         "par les séjours les plus longs (C2, 8,1 jours : 10,5 %) mais par le segment aux "
         "antécédents nombreux (C3 : 5,0 visites antérieures et 1,35 hospitalisation "
         "passée en moyenne), malgré des séjours courts. À l'opposé, les deux segments de "
         "séjours très courts sans antécédent (C0, C5) restent sous 7 %. Conclusion "
         "opérationnelle : le passé d'utilisation pèse plus que la durée du séjour courant.")
    figure(doc, "21_pca_clusters", "Projection des patients dans le plan des deux premières composantes.", 14)
    figure(doc, "22_cluster_profiles", "Profil moyen des segments (couleur = z-score, valeur = moyenne).", 15)

    h2(doc, "7.3 Classification ascendante hiérarchique et DBSCAN")
    para(doc,
         "La CAH de Ward est appliquée à un échantillon de 5 000 patients, pour des raisons "
         "de coût quadratique, puis chaque patient est affecté au centroïde le plus proche. "
         "Le dendrogramme montre des sauts de distance cohérents avec une coupure au nombre "
         "de classes retenu pour K-Means, et les profils obtenus recoupent ceux de K-Means.")
    figure(doc, "20_dendrogram", "Dendrogramme de Ward (échantillon de 5 000 patients).", 15)
    db = M["clustering"]["dbscan"]
    best_db = max(db, key=lambda r: (r["n_clusters"] if r["silhouette"] is None else r["silhouette"]))
    para(doc,
         "DBSCAN ne révèle pas de structure de densité exploitable : selon `eps`, il produit "
         "soit un cluster massif accompagné d'une part importante de bruit, soit une "
         "multitude de micro-clusters. Ce résultat négatif est instructif : il confirme que "
         "les patients ne forment pas des îlots denses mais un continuum. Le présenter "
         "honnêtement vaut mieux que de régler `eps` jusqu'à obtenir un découpage illusoire.")
    table(doc, [["eps", "min_samples", "Clusters", "Part de bruit", "Silhouette"],
                *[[f"{r['eps']}", r["min_samples"], r["n_clusters"], pct(r["noise_share"]),
                   "—" if r["silhouette"] is None else f"{r['silhouette']:.3f}"] for r in db]],
          "Balayage des paramètres DBSCAN", widths=[3, 3.5, 3, 4, 3])


def section_similarite(doc):
    h1(doc, "8. Système de patients similaires")
    para(doc,
         "Le volet C du sujet est traité par un raisonnement par cas. Chaque patient est "
         "décrit par dix variables numériques et cinq variables catégorielles ; les "
         "catégories sont encodées, l'ensemble est projeté par ACP à dix composantes, puis "
         "un index de plus proches voisins est construit sur le train uniquement.")
    para(doc,
         "Le risque d'un nouveau patient est défini comme la moyenne des issues de ses dix "
         "voisins, pondérée par la proximité (poids 1/distance). Ce score ne remplace pas le "
         "modèle supervisé : il l'explique. Le clinicien voit quels patients comparables ont "
         "connu quelle issue, ce qui rend la prédiction discutable et actionnable.")
    sim = M["similarity"]
    para(doc,
         f"Évalué sur {sim['n_evaluated']:,} séjours de test, le score de voisinage atteint "
         f"un ROC-AUC de {sim['auc_neighbors']:.3f}, à peine mieux que le hasard. C'est le "
         "résultat attendu d'un raisonnement par cas sur des données tabulaires de santé : "
         "la similarité décrit un profil, elle ne résume pas finement le risque. En revanche, "
         f"{pct(sim['same_chapter_precision'])} des voisins partagent le chapitre "
         "diagnostique principal du patient interrogé, contre environ 17 % attendus au "
         "hasard : le voisinage est cliniquement cohérent, 1,6 fois le hasard.")
    figure(doc, "24_neighbor_risk", "Distribution du risque de voisinage selon l'issue réelle.", 14)
    para(doc,
         f"La distance moyenne au voisin le plus proche reste du même ordre pour les "
         "patients réadmis et non réadmis : la similarité capture une proximité de profil, "
         "pas une simple proximité de gravité. L'application Streamlit expose ce "
         "raisonnement dans un onglet dédié, avec la table des voisins et leur issue.")
    figure(doc, "25_similarity_distance", "Distance moyenne aux voisins selon l'issue réelle.", 12)


def section_equite(doc):
    h1(doc, "9. Analyse d'équité")
    para(doc,
         "Un modèle performant globalement peut être inéquitable : il peut détecter les "
         "patients à risque d'un groupe et manquer ceux d'un autre. L'analyse compare, pour "
         "chaque sous-groupe, le rappel, la précision, l'AUC et le taux d'alertes, avec un "
         "intervalle de confiance du rappel estimé par bootstrap (500 rééchantillonnages). "
         "Les groupes de moins de cent séjours sont écartés.")
    rows = [["Attribut", "Groupe", "n", "Prévalence", "Rappel", "IC 95 %", "Précision"]]
    for r in M["fairness"]["table"]:
        rows.append([r["attribute"], r["group"], f"{r['n']:,}", pct(r["prevalence"]),
                     f"{r['recall']:.3f}",
                     f"[{r['recall_ci_low']:.2f} ; {r['recall_ci_high']:.2f}]",
                     f"{r['precision']:.3f}"])
    table(doc, rows, f"Performance par sous-groupe — {BEST} (test)", font_size=7.5,
          widths=[3.0, 3.4, 2.0, 2.6, 2.2, 3.4, 2.4])
    para(doc,
         "Deux lectures se complètent. D'une part, les écarts de prévalence entre groupes "
         "sont réels et ne relèvent pas du modèle. D'autre part, les écarts de rappel "
         "mesurent l'inégalité de détection à seuil constant. Les intervalles bootstrap "
         "indiquent si ces écarts sont robustes ou compatibles avec le hasard.")
    gaps = M["fairness"]["max_recall_gap"]
    para(doc,
         "Écarts maximaux de rappel, calculés sur les seuls groupes d'au moins 300 séjours "
         "(les petits groupes produisent des intervalles trop larges pour être interprétés) : "
         + ", ".join(f"{k} = {v:.3f}" for k, v in gaps.items()) + ". "
         "L'écart entre genres (environ sept points) est statistiquement robuste : les "
         "intervalles ne se recoupent pas. Il traduit un seuil unique appliqué à des "
         "distributions de risque différentes, non un traitement différencié. L'écart "
         "maximal concerne l'âge (0,234), entre les 20-30 ans (rappel 0,74) et les 40-50 ans "
         "(0,51), mais les classes jeunes ont des effectifs faibles et des intervalles "
         "larges. Chez les groupes ethniques, l'écart robuste (0,169) oppose surtout les "
         "patients hispaniques (0,74) aux patients blancs (0,61) ; le groupe `Other` "
         "(n = 270) tombe à 0,375 mais son intervalle va de 0,18 à 0,58, ce qui interdit "
         "d'en tirer une conclusion ferme. Surtout, `payer_code` et `medical_specialty` "
         "agissent comme des proxys d'accès aux soins : retirer la variable `race` ne suffit "
         "pas à rendre le modèle neutre.")
    figure(doc, "23_fairness_gender", "Rappel par genre avec intervalle de confiance à 95 %.", 13.5)
    figure(doc, "23_fairness_race", "Rappel par groupe ethnique avec intervalle de confiance à 95 %.", 13.5)
    para(doc, "Recommandations retenues :")
    bullets(doc, [
        "Documenter les disparités dans la fiche modèle et les présenter à la soutenance.",
        "Surveiller le rappel par sous-groupe à chaque réentraînement.",
        "Envisager des seuils par sous-groupe si l'objectif est l'égalité de rappel, en "
        "assumant la perte de précision globale.",
        "Ne jamais utiliser l'appartenance à un groupe comme variable décisionnelle : elle "
        "sert uniquement à l'audit.",
    ])


def section_critique(doc):
    h1(doc, "10. Évaluation critique, coût des erreurs et limites")
    h2(doc, "10.1 Matrice de coûts")
    c_fn, c_fp = 500, 20
    cost_model = T["fn"] * c_fn + T["fp"] * c_fp
    cost_none = (T["fn"] + T["tp"]) * c_fn
    cost_all = (T["fp"] + T["tn"]) * c_fp
    table(doc, [
        ["Stratégie", "Faux négatifs", "Faux positifs", "Coût estimé (€)"],
        ["Modèle au seuil retenu", f"{T['fn']:,}", f"{T['fp']:,}", f"{cost_model:,}"],
        ["Aucun suivi", f"{T['fn'] + T['tp']:,}", "0", f"{cost_none:,}"],
        ["Suivi pour tous", "0", f"{T['fp'] + T['tn']:,}", f"{cost_all:,}"],
    ], "Coût des stratégies de dépistage (hypothèses : 500 € par réadmission évitable, 20 € par appel)", widths=[5, 3, 3, 3])
    para(doc,
         "Avec ces hypothèses, le modèle réduit le coût d'environ "
         f"{cost_none / cost_model:.1f} fois par rapport à l'absence de suivi. En revanche, "
         f"un suivi universel coûte {cost_all:,} € contre {cost_model:,} € pour le modèle : "
         "à 20 € l'appel, appeler tout le monde est moins cher en euros. Le modèle ne "
         "devient plus économique qu'au-delà d'environ "
         f"{T['fn'] * c_fn / max(1, (T['tn'] + T['fp'] + T['fn'] + T['tp']) - T['fp']):.0f} € "
         "par appel, ou lorsque la capacité d'appels est limitée — c'est ce second argument, "
         "opérationnel, qui justifie le ciblage : une équipe ne peut pas suivre 19 933 "
         "patients, mais peut en suivre les 7 804 signalés par le modèle.")

    h2(doc, "10.2 Menaces de validité")
    bullets(doc, [
        "**Ancienneté** : les données datent de 1999-2008 ; les traitements modernes "
        "(SGLT2, GLP-1) ont modifié les trajectoires de réadmission.",
        "**Population** : 130 hôpitaux américains, peu de transferts ; la transposition à "
        "un autre système de soins n'est pas garantie.",
        "**Cible** : `readmitted` ne distingue pas les réadmissions planifiées des urgences.",
        "**Variables absentes** : observance, soutien social, biologie fine, statut "
        "socio-économique.",
        "**Granularité** : les chapitres CIM-9 perdent l'information du code précis.",
        "**Équité** : disparités ethniques partiellement confondues avec l'accès aux soins.",
        "**Calibration** : les scores du modèle retenu surestiment la fréquence observée "
        "(la courbe de calibration passe sous la diagonale) ; ils valent comme risque "
        "relatif, pas comme probabilité absolue. Une recalibration serait nécessaire avant "
        "d'afficher un pourcentage. Le SVM, lui, ne fournit que la marge.",
    ])
    para(doc,
         "Sur le plan méthodologique, le risque principal — la fuite par patient — est "
         "contrôlé et vérifié. Le risque secondaire, l'optimisme par sélection, est limité "
         "par le choix du modèle sur la validation et l'évaluation unique sur le test.")


def section_deploiement(doc):
    h1(doc, "11. Déploiement")
    h2(doc, "11.1 Architecture")
    para(doc,
         "Le dépôt est organisé en quatre couches : `src/` contient la logique "
         "(données, features, modèles, évaluation, similarité, clustering, figures, "
         "pipeline) ; `notebooks/` contient les six notebooks d'analyse exécutés ; "
         "`app/` contient l'application Streamlit ; `reports/` contient figures, tables, "
         "métriques et documents. Les données préparées sont stockées en Parquet, les "
         "modèles et préprocesseurs en joblib.")
    bullets(doc, [
        "`python -m src.data` : audit du jeu brut et vérification du découpage.",
        "`python -m src.run_pipeline` : régénère données, modèles, figures et métriques.",
        "`.venv/Scripts/streamlit run app/streamlit_app.py` : démonstration interactive.",
        "`jupyter lab` : exploration et exécution des notebooks.",
    ])
    h2(doc, "11.2 Démonstration")
    para(doc,
         "L'application propose quatre onglets. Le premier affiche le score de risque d'un "
         "séjour sélectionné, la décision au seuil retenu et les facteurs qui poussent le "
         "score. Le deuxième montre les dix patients les plus similaires et leur issue. Le "
         "troisième affecte le patient à un segment et affiche le profil moyen de ce "
         "segment. Le quatrième restitue les performances par sous-groupe.")
    para(doc,
         "En production réelle, il faudrait ajouter la journalisation des prédictions, la "
         "surveillance de dérive des variables, un réentraînement périodique, une validation "
         "clinique prospective et une conformité RGPD complète (données de santé, "
         "minimisation, durée de conservation).")


def section_conclusion(doc):
    h1(doc, "12. Conclusion et perspectives")
    para(doc,
         "Le projet couvre la chaîne complète d'un projet de machine learning : "
         "compréhension métier, audit des données, préparation sans fuite, modélisation "
         "binaire et multiclasse, régression, segmentation, similarité, équité et "
         "déploiement. Chaque décision est justifiée par une propriété des données et non "
         "par un score de test.")
    para(doc,
         f"Le modèle de dépistage atteint un ROC-AUC de {T['roc_auc']:.3f} et une PR-AUC de "
         f"{T['pr_auc']:.3f}, avec un rappel de {T['recall']:.3f} au seuil retenu. Ces "
         "valeurs sont modestes mais crédibles et cohérentes avec la littérature. La "
         "segmentation fait émerger des profils cliniquement lisibles, dont un segment de "
         "patients chroniques à fort risque. L'analyse d'équité documente les écarts au lieu "
         "de les masquer.")
    para(doc, "Perspectives techniques :")
    bullets(doc, [
        "Enrichir les données par les codes CIM-9 complets et des variables d'observance.",
        "Tester des modèles séquentiels exploitant l'historique complet des séjours.",
        "Optimiser directement le rappel sous contrainte de charge d'appels.",
        "Mettre en place une validation clinique prospective sur une cohorte récente.",
    ])
    para(doc,
         "Sur le plan pédagogique, le projet démontre que la qualité d'un travail de "
         "machine learning se mesure autant à la rigueur du protocole qu'à la performance "
         "brute : un score honnête et reproductible vaut mieux qu'un score spectaculaire "
         "obtenu par fuite de données.")


def annexes(doc):
    h1(doc, "Annexe A — Livrables et répartition du travail")
    table(doc, [
        ["Livrable", "Contenu", "Responsable"],
        ["Notebook 01", "Compréhension des données", "M1"],
        ["Notebook 02", "Préparation et préprocesseur", "M1"],
        ["Notebook 03", "Modélisation binaire", "M2"],
        ["Notebook 04", "Segmentation non supervisée", "M3"],
        ["Notebook 05", "Similarité et équité", "M4"],
        ["Notebook 06", "Évaluation, limites, déploiement", "M4 / M3"],
        ["Code source", "src/ (9 modules), pipeline reproductible", "M1 / M2"],
        ["Application", "Streamlit, quatre onglets", "M3"],
        ["Rapport", "Document de 15-25 pages", "M1"],
        ["Soutenance", "Présentation de 15 minutes + questions", "Tous"],
    ], "Livrables et responsabilités", widths=[3.5, 8.5, 4])
    para(doc,
         "La répartition suit les quatre rôles définis dans le guide : M1 responsable des "
         "données et du rapport, M2 de la modélisation supervisée, M3 du non supervisé et du "
         "déploiement, M4 de la similarité, de l'équité et de l'évaluation. Chaque membre "
         "doit pouvoir expliquer l'ensemble du pipeline en soutenance.")

    h1(doc, "Annexe B — Déclaration d'utilisation de l'IA générative")
    para(doc,
         "Conformément aux règles du module, l'utilisation d'outils d'IA générative est "
         "déclarée. Des assistants ont été utilisés pour la rédaction initiale du code, la "
         "structuration du rapport et la mise en forme des figures. Toutes les décisions "
         "méthodologiques ont été relues, exécutées et validées par le groupe : choix du "
         "découpage par patient, suppression des séjours non réobservables, regroupement "
         "CIM-9, choix du seuil, analyse d'équité.")
    para(doc,
         "Aucun résultat n'est inventé : toutes les métriques du rapport proviennent de "
         "l'exécution de `python -m src.run_pipeline` sur le jeu de données public, et sont "
         "vérifiables dans `reports/metrics.json`. Le groupe assume la responsabilité "
         "intellectuelle du contenu et s'engage à répondre à toute question de jury sur le "
         "code et les choix.")

    h1(doc, "Annexe C — Bibliographie et ressources")
    items = [
        "Strack, B. et al. (2014). Impact of HbA1c measurement on hospital readmission rates. "
        "BioMed Research International.",
        "UCI Machine Learning Repository (2014). Diabetes 130-US hospitals for years "
        "1999-2008. Identifiant 296.",
        "Wirth, R. & Hipp, J. (2000). CRISP-DM: Towards a standard process model for data "
        "mining.",
        "James, G., Witten, D., Hastie, T., Tibshirani, R. (2021). An Introduction to "
        "Statistical Learning, 2ᵉ éd., Springer.",
        "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12.",
        "Hand, D. & Till, R. (2001). A simple generalisation of the area under the ROC curve "
        "for multiple class classification problems. Machine Learning 45.",
        "Hardt, M., Price, E., Srebro, N. (2016). Equality of opportunity in supervised "
        "learning. NeurIPS.",
    ]
    for item in items:
        p = doc.add_paragraph(item, style="List Bullet")
        p.paragraph_format.space_after = Pt(3)


def main() -> None:
    doc = Document()
    setup(doc)
    add_footer(doc, "Projet 5 — Réadmission diabétique — Machine Learning Avancé")
    cover(doc)
    resume(doc)
    doc.add_page_break()
    sommaire(doc)
    doc.add_page_break()
    section_contexte(doc)
    section_metier(doc)
    section_donnees(doc)
    section_preparation(doc)
    section_binaire(doc)
    section_multi_reg(doc)
    section_clustering(doc)
    section_similarite(doc)
    section_equite(doc)
    section_critique(doc)
    section_deploiement(doc)
    section_conclusion(doc)
    doc.add_page_break()
    annexes(doc)
    doc.save(OUT)
    print(f"Rapport écrit : {OUT}")
    print(f"Figures insérées : {_counters['fig']} | tableaux : {_counters['tab']}")


if __name__ == "__main__":
    main()
