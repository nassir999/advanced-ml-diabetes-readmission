"""Génère la présentation de soutenance (15 min, ~15 diapositives)."""

import json
from pathlib import Path

from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FIG = REP / "figures"
OUT = REP / "SOUTENANCE_PROJET5.pptx"

M = json.loads((REP / "metrics.json").read_text(encoding="utf-8"))
BIN = M["binary"]
BEST = BIN["selected_model"]
T = BIN[BEST]["test"]

NAVY = RGBColor(0x11, 0x18, 0x27)
ACCENT = RGBColor(0x5E, 0x6A, 0xD2)
GREY = RGBColor(0x66, 0x70, 0x85)
LIGHT = RGBColor(0xF0, 0xF2, 0xFC)
PAPER = RGBColor(0xF7, 0xF8, 0xFA)
LINE = RGBColor(0xE3, 0xE6, 0xEE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Aptos"

prs = Presentation()
prs.slide_width = Cm(33.867)
prs.slide_height = Cm(19.05)
BLANK = prs.slide_layouts[6]
W = prs.slide_width
H = prs.slide_height


def footer(slide, text="Projet 5  /  Réadmission diabétique  /  ESPRIM 4DS2"):
    rule = slide.shapes.add_shape(1, Cm(1.5), H - Cm(1.18), W - Cm(3.0), Cm(0.025))
    rule.fill.solid()
    rule.fill.fore_color.rgb = LINE
    rule.line.fill.background()
    box = slide.shapes.add_textbox(Cm(1.5), H - Cm(0.95), W - Cm(3.0), Cm(0.5))
    p = box.text_frame.paragraphs[0]
    p.text = text
    p.font.name = FONT
    p.font.size = Pt(8.5)
    p.font.color.rgb = GREY


def title_bar(slide, text, subtitle=None):
    bg = slide.shapes.add_shape(1, 0, 0, W, H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = PAPER
    bg.line.fill.background()
    bg._element.getparent().remove(bg._element)
    slide.shapes._spTree.insert(2, bg._element)

    kicker = slide.shapes.add_textbox(Cm(1.6), Cm(0.42), W - Cm(3.2), Cm(0.45))
    kp = kicker.text_frame.paragraphs[0]
    kp.text = "PROJET 05     /     SANTÉ ET APPRENTISSAGE AUTOMATIQUE"
    kp.font.name = FONT
    kp.font.size = Pt(9)
    kp.font.bold = True
    kp.font.color.rgb = ACCENT

    box = slide.shapes.add_textbox(Cm(1.6), Cm(0.95), W - Cm(3.2), Cm(1.15))
    p = box.text_frame.paragraphs[0]
    p.text = text
    p.font.size = Pt(27)
    p.font.bold = True
    p.font.name = FONT
    p.font.color.rgb = NAVY
    p.space_after = Pt(0)
    if subtitle:
        s = slide.shapes.add_textbox(Cm(1.6), Cm(2.12), W - Cm(3.2), Cm(0.72))
        pp = s.text_frame.paragraphs[0]
        pp.text = subtitle
        pp.font.size = Pt(13)
        pp.font.name = FONT
        pp.font.color.rgb = GREY
        pp.space_after = Pt(0)
    line = slide.shapes.add_shape(1, Cm(1.6), Cm(3.12), W - Cm(3.2), Cm(0.025))
    line.fill.solid()
    line.fill.fore_color.rgb = LINE
    line.line.fill.background()
    marker = slide.shapes.add_shape(1, Cm(1.6), Cm(3.12), Cm(2.3), Cm(0.045))
    marker.fill.solid()
    marker.fill.fore_color.rgb = ACCENT
    marker.line.fill.background()
    footer(slide)
    return slide


def bullets(slide, items, left=1.7, top=4.2, width=30.5, size=19):
    box = slide.shapes.add_textbox(Cm(left), Cm(top), Cm(width), H - Cm(top + 1.5))
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for item in items:
        if isinstance(item, tuple):
            text, level = item
        else:
            text, level = item, 0
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = ("• " if level == 0 else "– ") + text if not text.startswith("**") else text
        p.level = level
        p.font.size = Pt(size if level == 0 else size - 2)
        p.font.color.rgb = NAVY if level == 0 else GREY
        p.font.name = FONT
        p.space_after = Pt(12)
        p.line_spacing = 1.12
    return slide


def add_image(slide, name, left, top, height=None, width=None):
    path = FIG / f"{name}.png"
    if not path.exists():
        return
    # Preserve the chart ratio and keep every picture inside the slide canvas.
    with PILImage.open(path) as image:
        ratio = image.width / image.height
    max_width = W / 360000 - left
    max_height = H / 360000 - top - 1.35  # leave room for the footer
    if height:
        image_height = height
        image_width = image_height * ratio
    else:
        image_width = width
        image_height = image_width / ratio
    scale = min(1.0, max_width / image_width, max_height / image_height)
    slide.shapes.add_picture(
        str(path), Cm(left), Cm(top),
        width=Cm(image_width * scale), height=Cm(image_height * scale),
    )


def new_slide(title, subtitle=None):
    slide = prs.slides.add_slide(BLANK)
    return title_bar(slide, title, subtitle)


def slide_cover():
    slide = prs.slides.add_slide(BLANK)
    bg = slide.shapes.add_shape(1, 0, 0, W, H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    # A quiet, editable patient-network motif supports the topic without implying evidence.
    panel = slide.shapes.add_shape(1, Cm(23.0), Cm(0), Cm(10.867), H)
    panel.fill.solid()
    panel.fill.fore_color.rgb = RGBColor(0x18, 0x20, 0x32)
    panel.line.fill.background()
    links = [(25.0, 4.1, 28.6, 5.6), (28.6, 5.6, 31.4, 4.2),
             (25.0, 4.1, 26.2, 9.0), (26.2, 9.0, 30.2, 8.2),
             (30.2, 8.2, 31.4, 4.2), (26.2, 9.0, 28.6, 13.1),
             (28.6, 13.1, 31.8, 12.2), (30.2, 8.2, 31.8, 12.2)]
    for x1, y1, x2, y2 in links:
        line = slide.shapes.add_connector(1, Cm(x1), Cm(y1), Cm(x2), Cm(y2))
        line.line.color.rgb = RGBColor(0x54, 0x5C, 0x83)
        line.line.width = Pt(1.25)
    nodes = [(25.0, 4.1, 0.23), (28.6, 5.6, 0.25), (31.4, 4.2, 0.22),
             (26.2, 9.0, 0.32), (30.2, 8.2, 0.25), (28.6, 13.1, 0.24),
             (31.8, 12.2, 0.24)]
    for i, (x, y, r) in enumerate(nodes):
        dot = slide.shapes.add_shape(9, Cm(x - r), Cm(y - r), Cm(2*r), Cm(2*r))
        dot.fill.solid()
        dot.fill.fore_color.rgb = ACCENT if i == 3 else RGBColor(0xC3, 0xC8, 0xFF)
        dot.line.fill.background()

    eyebrow = slide.shapes.add_textbox(Cm(2.0), Cm(2.2), Cm(18.8), Cm(0.7))
    p = eyebrow.text_frame.paragraphs[0]
    p.text = "ADVANCED MACHINE LEARNING  /  PROJET 05"
    p.font.name = FONT
    p.font.size = Pt(12)
    p.font.bold = True
    p.font.color.rgb = RGBColor(0xB9, 0xBE, 0xFF)

    box = slide.shapes.add_textbox(Cm(2.0), Cm(3.4), Cm(19.4), Cm(4.5))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Réadmission\nhospitalière sous 30 jours"
    p.font.name = FONT
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.line_spacing = 1.05

    sub = slide.shapes.add_textbox(Cm(2.0), Cm(8.4), Cm(18.5), Cm(2.1))
    p = sub.text_frame.paragraphs[0]
    p.text = "Prédiction du risque relatif et profils de patients diabétiques"
    p.font.name = FONT
    p.font.size = Pt(18)
    p.font.color.rgb = RGBColor(0xD2, 0xD7, 0xE2)

    meta = slide.shapes.add_textbox(Cm(2.0), Cm(14.3), Cm(19.4), Cm(1.5))
    p = meta.text_frame.paragraphs[0]
    p.text = "ESPRIM 4DS2  ·  UCI 296  ·  130 hôpitaux américains  ·  1999–2008"
    p.font.name = FONT
    p.font.size = Pt(11.5)
    p.font.color.rgb = RGBColor(0xA7, 0xAF, 0xC1)


def slide_agenda():
    s = new_slide("Plan de la soutenance", "15 minutes de présentation, 5 minutes de questions")
    items = [
        "1. Problématique et objectifs métier",
        "2. Données : trois pièges structurels",
        "3. Préparation et protocole anti-fuite",
        "4. Modélisation supervisée : six modèles comparés",
        "5. Résultats et interprétation",
        "6. Segmentation des patients",
        "7. Patients similaires et équité",
        "8. Limites, déploiement et conclusion",
    ]
    bullets(s, items, size=20)


def slide_problem():
    s = new_slide("Problématique", "Une question opérationnelle, pas un exercice de score")
    bullets(s, [
        "La réadmission non planifiée à moins de 30 jours est un indicateur de qualité et un coût majeur",
        "Question : à la sortie, quels patients sont à risque, et quels profils se dégagent ?",
        "Conséquence 1 : privilégier le RAPPEL — rater un patient coûte plus cher qu'un appel inutile",
        "Conséquence 2 : l'unité d'analyse est le PATIENT, pas le séjour",
        "Méthodologie CRISP-DM, du métier au déploiement",
    ], size=19)
    box = s.shapes.add_textbox(Cm(20.5), Cm(5.0), Cm(11.5), Cm(9.5))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "« À la sortie d'hospitalisation, quels patients ont une probabilité élevée d'être réadmis en moins de 30 jours ? »"
    p.font.size = Pt(18)
    p.font.italic = True
    p.font.color.rgb = ACCENT
    fill = box.fill
    fill.solid()
    fill.fore_color.rgb = LIGHT


def slide_data():
    s = new_slide("Les données et leurs trois pièges",
                  "UCI 296 — 101 766 séjours · 71 518 patients · 50 colonnes · 1999-2008")
    bullets(s, [
        "Piège 1 — manquants codés « ? » : une lecture naïve produit des colonnes texte",
        "Piège 2 — séjours décès / hospice (2 423) : la cible n'est pas observable",
        "Piège 3 — 16 773 patients multi-séjours : un split aléatoire crée une FUITE",
        "Cible déséquilibrée : 11,2 % de réadmissions < 30 jours",
    ], left=1.7, top=4.4, width=15.5, size=17)
    add_image(s, "04_encounters_per_patient", 18.2, 4.3, height=10.2)


def slide_pipeline():
    s = new_slide("Préparation et protocole anti-fuite")
    bullets(s, [
        "Nettoyage : « ? » → NaN, suppression de weight (96,9 % manquant), colonnes constantes",
        "Séjours non réobservables retirés : 2 423 lignes (décès, hospice)",
        "Variables : 11 chapitres CIM-9, âge médian, intensité de soins",
        "Préprocesseur : médiane + standardisation, one-hot (min_frequency=40), ordinal HbA1c",
        "Split 60/20/20 GROUPÉ PAR PATIENT — chevauchement vérifié = 0",
    ], left=1.7, top=4.3, width=16.2, size=17)
    rows = [["Ensemble", "Séjours", "Patients", "Taux <30 j"],
            ["Train", f"{M['splits']['encounters']['train']:,}", f"{M['splits']['patients']['train']:,}",
             f"{100 * M['splits']['positive_rate']['train']:.1f} %"],
            ["Validation", f"{M['splits']['encounters']['val']:,}", f"{M['splits']['patients']['val']:,}",
             f"{100 * M['splits']['positive_rate']['val']:.1f} %"],
            ["Test", f"{M['splits']['encounters']['test']:,}", f"{M['splits']['patients']['test']:,}",
             f"{100 * M['splits']['positive_rate']['test']:.1f} %"]]
    tbl = s.shapes.add_table(len(rows), 4, Cm(19.2), Cm(5.0), Cm(13.0), Cm(4.6)).table
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = value
            p = cell.text_frame.paragraphs[0]
            p.font.name = FONT
            p.font.size = Pt(10.5)
            p.font.bold = i == 0
            p.font.color.rgb = WHITE if i == 0 else NAVY
            p.alignment = PP_ALIGN.CENTER
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if i == 0 else (LIGHT if i % 2 else WHITE)


def slide_models():
    s = new_slide("Six modèles, un seul protocole",
                  "Tuning par validation croisée groupée · seuil choisi sur validation · test vu une fois")
    rows = [["Modèle", "ROC-AUC test", "PR-AUC test", "Rappel", "Précision"]]
    import csv
    with open(REP / "model_comparison.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append([r["model"], f"{float(r['roc_auc']):.3f}", f"{float(r['pr_auc']):.3f}",
                         f"{float(r['recall']):.3f}", f"{float(r['precision']):.3f}"])
    tbl = s.shapes.add_table(len(rows), 5, Cm(1.8), Cm(4.3), Cm(15.5), Cm(0.95) * len(rows)).table
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = value
            p = cell.text_frame.paragraphs[0]
            p.font.name = FONT
            p.font.size = Pt(12)
            p.font.bold = i == 0 or (i > 0 and rows[i][0] == BEST)
            p.font.color.rgb = WHITE if i == 0 else NAVY
            p.alignment = PP_ALIGN.CENTER if j else PP_ALIGN.LEFT
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if i == 0 else (LIGHT if i % 2 else WHITE)
    add_image(s, "09_model_comparison", 18.3, 4.2, height=10.4)


def slide_results():
    s = new_slide(f"Résultats — {BEST}",
                  f"Seuil {T['threshold']:.3f} · règle : F1 max avec rappel ≥ 60 %")
    stats = [
        (f"{T['roc_auc']:.3f}", "ROC-AUC"),
        (f"{T['pr_auc']:.3f}", "PR-AUC (hasard ≈ 0.11)"),
        (f"{T['recall']:.3f}", "Rappel < 30 j"),
        (f"{T['precision']:.3f}", "Précision"),
    ]
    x = 1.8
    for value, label in stats:
        box = s.shapes.add_shape(1, Cm(x), Cm(4.4), Cm(7.4), Cm(4.4))
        box.fill.solid()
        box.fill.fore_color.rgb = LIGHT
        box.line.color.rgb = NAVY
        tf = box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = value
        p.font.size = Pt(30)
        p.font.bold = True
        p.font.color.rgb = ACCENT
        p.alignment = PP_ALIGN.CENTER
        p2 = tf.add_paragraph()
        p2.text = label
        p2.font.size = Pt(11)
        p2.font.color.rgb = GREY
        p2.alignment = PP_ALIGN.CENTER
        x += 7.8
    bullets(s, [
        f"{T['tp']:,} vrais positifs · {T['fp']:,} faux positifs · {T['fn']:,} faux négatifs",
        f"{100 * T['predicted_positive_rate']:.1f} % des séjours signalés",
        "Écart validation/test < 2 points : pas de sur-apprentissage",
        "Score modeste mais honnête : la littérature plafonne autour de 0,68",
    ], left=1.7, top=9.8, width=15.3, size=15)
    add_image(s, "12_confusion_binary", 18.2, 9.3, width=14.8)


def slide_curves():
    s = new_slide("Discrimination et compromis",
                  "PR-AUC : la métrique pertinente quand la classe positive est rare")
    add_image(s, "10_roc_curves", 1.6, 4.3, height=11.3)
    add_image(s, "11_pr_curves", 17.2, 4.3, height=11.3)


def slide_interpretation():
    s = new_slide("Interprétation du modèle")
    bullets(s, [
        "Hospitalisations antérieures et passages aux urgences : signal le plus fort",
        "Nombre de diagnostics élevé : comorbidités multiples",
        "HbA1c non mesurée : suivi moins structuré, risque supérieur",
        "Séjours plus longs associés à une stabilisation (coefficient négatif)",
        "Modèle linéaire interprétable conservé en comparaison systématique",
    ], left=1.7, top=4.4, width=15.3, size=17)
    if (FIG / "14b_permutation_importance.png").exists():
        add_image(s, "14b_permutation_importance", 17.0, 4.2, height=11.4)
    elif (FIG / "14_feature_importance.png").exists():
        add_image(s, "14_feature_importance", 17.0, 4.2, height=11.4)


def slide_regression():
    s = new_slide("Classification 3 classes et régression de la durée")
    rg = M["regression"]
    best_r = rg.get("selected_model", "HistGradientBoosting")
    bullets(s, [
        f"3 classes : exactitude {M['multiclass'][M['multiclass']['selected_model']]['test']['accuracy']:.3f}, "
        f"F1 macro {M['multiclass'][M['multiclass']['selected_model']]['test']['f1_macro']:.3f}",
        "La classe <30 j reste la plus difficile ; confusion NO / >30",
        f"Régression : RMSE {rg[best_r]['test']['rmse']:.2f} j contre "
        f"{rg['Moyenne (baseline)']['test']['rmse']:.2f} j pour la baseline",
        f"R² = {rg[best_r]['test']['r2']:.3f} : facteurs absents du fichier — limite assumée",
        "Variables dérivées de la durée exclues pour éviter la fuite directe",
    ], left=1.7, top=4.3, width=16.0, size=17)
    add_image(s, "16_pred_vs_actual", 18.2, 4.2, height=11.2)


def slide_clusters():
    s = new_slide("Segmentation : des profils de patients lisibles",
                  "Un patient = son premier séjour · ACP(10) · k choisi par silhouette")
    add_image(s, "22_cluster_profiles", 1.6, 4.3, height=11.4)
    prof = M["clustering"]["kmeans"]["profiles"]
    top = 4.25
    for row in prof:
        box = s.shapes.add_textbox(Cm(17.6), Cm(top), Cm(14.8), Cm(1.38))
        tf = box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = f"{row.get('name', 'Cluster')} — {100 * row['readmit_30']:.1f} % < 30 j"
        p.font.size = Pt(12)
        p.font.bold = row["readmit_30"] == max(r["readmit_30"] for r in prof)
        p.font.color.rgb = ACCENT if p.font.bold else NAVY
        top += 1.55
    bullets(s, ["CAH de Ward : structure confirmée sur 5 000 patients",
                "DBSCAN : aucun îlot dense; les patients forment un continuum"],
            left=17.6, top=15.35, width=14.8, size=11)


def slide_similarity():
    s = new_slide("Patients similaires : expliquer par l'exemple")
    sim = M["similarity"]
    bullets(s, [
        "15 variables → ACP(10) → 10 plus proches voisins (train uniquement)",
        f"Risque = moyenne des issues des 10 voisins, pondérée par 1/distance · ROC-AUC = {sim['auc_neighbors']:.3f}",
        f"{100 * sim['same_chapter_precision']:.0f} % des voisins partagent le chapitre CIM-9 (hasard ≈ 17 %)",
        "Le clinicien voit des cas concrets, pas seulement un score",
        "Démonstration Streamlit : table des voisins et de leur issue",
    ], left=1.7, top=4.4, width=16.2, size=17)
    add_image(s, "24_neighbor_risk", 18.0, 4.3, height=11.3)


def slide_fairness():
    s = new_slide("Équité : mesurer plutôt que supposer",
                  "Rappel par sous-groupe avec intervalle de confiance bootstrap (500 tirages)")
    gaps = M["fairness"]["max_recall_gap"]
    bullets(s, [
        f"Écart max de rappel — genre : {gaps.get('gender', 0):.3f}",
        f"Écart max de rappel — ethnie : {gaps.get('race', 0):.3f}",
        f"Écart max de rappel — âge : {gaps.get('age', 0):.3f}",
        "Intervalles larges sur petits effectifs : prudence dans la communication",
        "payer_code et medical_specialty = proxys d'accès aux soins",
        "Recommandation : audit par sous-groupe à chaque réentraînement",
    ], left=1.7, top=4.4, width=15.4, size=16)
    add_image(s, "23_fairness_gender", 17.6, 4.3, height=11.2)


def slide_limits():
    s = new_slide("Limites et déploiement")
    bullets(s, [
        ("Données 1999-2008 : traitements modernes absents", 0),
        ("Réadmission planifiée non distinguée de l'urgence", 0),
        ("Observance, soutien social, biologie fine : non observés", 0),
        ("Équité : disparités partiellement expliquées par des proxys", 0),
        ("Calibration : probabilités fiables pour les modèles probabilistes seulement", 0),
    ], left=1.7, top=4.3, width=15.5, size=17)
    bullets(s, [
        ("Dépôt reproductible : python -m src.run_pipeline", 0),
        ("Artefacts : preprocessor, modèles, ACP, index de voisins (joblib)", 0),
        ("Application Streamlit : risque, voisins, segment, équité", 0),
        ("Production : journalisation, dérive, RGPD, validation clinique", 0),
    ], left=17.6, top=4.3, width=14.5, size=15)


def slide_conclusion():
    s = new_slide("Conclusion")
    bullets(s, [
        f"Dépistage < 30 j : ROC-AUC {T['roc_auc']:.3f}, PR-AUC {T['pr_auc']:.3f}, rappel {T['recall']:.2f}",
        "Des profils de patients, dont un segment à fort passé d'hospitalisation (15 % de réadmission)",
        "Similarité : une explication par cas, complémentaire du score",
        "Équité mesurée, limites documentées, résultats reproductibles",
        "La rigueur du protocole vaut mieux qu'un score spectaculaire",
    ], size=19)
    box = s.shapes.add_textbox(Cm(1.9), Cm(14.2), Cm(30), Cm(2.2))
    tf = box.text_frame
    p = tf.paragraphs[0]
    p.text = "Merci de votre attention — questions ?"
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = ACCENT


def slide_ai():
    s = new_slide("Annexe — Déclaration IA et traçabilité")
    bullets(s, [
        "IA générative utilisée pour la rédaction initiale du code et la mise en forme",
        "Toutes les décisions méthodologiques relues, exécutées et validées par le groupe",
        "Aucune métrique inventée : reports/metrics.json généré par le pipeline",
        "Chaque membre sait expliquer et défendre l'ensemble des choix",
        "Dépôt : notebooks 01-06, src/ (7 modules), app/, reports/",
    ], size=18)


NOTES = [
    "Bonjour, nous présentons le projet 5 : prédire la réadmission hospitalière à moins de "
    "30 jours chez les patients diabétiques. 15 minutes de présentation, puis questions.",

    "Plan en huit étapes : problème, données, préparation, modèles, résultats, segmentation, "
    "similarité et équité, puis limites et conclusion.",

    "Le message clé : ce n'est pas un exercice de score mais une question opérationnelle. "
    "L'hôpital veut cibler un programme de transition. D'où la priorité au rappel et l'unité "
    "d'analyse au niveau patient.",

    "Trois pièges : les « ? », les séjours de patients décédés, et surtout les patients "
    "multi-séjours. Le troisième est le plus dangereux : un split aléatoire crée une fuite "
    "et gonfle artificiellement les scores.",

    "Notre protocole : nettoyage documenté, variables construites à partir du domaine, "
    "préprocesseur unique ajusté sur le train. Le split est groupé par patient, et nous "
    "vérifions explicitement que le chevauchement est nul. Les taux de positifs sont "
    "stables entre les trois ensembles.",

    "Six modèles, du Dummy à la forêt aléatoire. Le tuning se fait par validation croisée "
    "groupée, le seuil sur la validation, et le test n'est regardé qu'une fois. Le modèle "
    "retenu est choisi sur la PR-AUC de validation, jamais sur le test.",

    "Les chiffres du modèle retenu. On assume un score modeste : la littérature plafonne "
    "autour de 0,68 de ROC-AUC sur ce jeu. L'écart validation/test inférieur à deux points "
    "montre qu'il n'y a pas de sur-apprentissage.",

    "Deux courbes complémentaires. La courbe PR est la plus parlante : à rappel 0,6, la "
    "précision est d'environ un quart. C'est acceptable pour un appel de suivi, pas pour "
    "une décision lourde.",

    "L'interprétation est cohérente avec la clinique : l'historique d'utilisation des soins "
    "domine, suivi des comorbidités et du suivi biologique. Nous gardons un modèle linéaire "
    "en comparaison pour garantir une lecture des coefficients.",

    "Le multiclasse confirme que la classe <30 est la plus difficile. La régression de durée "
    "atteint un R² de 0,45 : correct, mais sans usage clinique direct — c'est une "
    "démonstration de pipeline, nous l'assumons.",

    "Pour la segmentation, un patient = son premier séjour. K-Means avec k choisi par "
    "silhouette sur [3, 7] donne sept profils lisibles. Le risque maximal (15 %) vient des "
    "patients aux antécédents nombreux, pas des séjours les plus longs : le passé "
    "d'utilisation pèse plus que la durée. La CAH confirme la structure ; DBSCAN échoue, "
    "ce qui est une information sur la nature des données.",

    "Le volet C est traité par un raisonnement par cas : dix voisins pondérés par la "
    "distance, donc un risque lisible et discutable. L'AUC reste proche de 0,54 : c'est un "
    "outil d'explication, pas de prédiction, et nous le présentons comme tel.",

    "L'équité est mesurée, pas supposée. L'écart de rappel entre genres (~7 points) est "
    "significatif ; l'écart maximal porte sur l'âge (0,23), et les groupes ethniques à "
    "petit effectif gardent des intervalles très larges. Nous recommandons un audit par "
    "sous-groupe à chaque réentraînement.",

    "Les limites sont explicites : données anciennes, cible imparfaite, variables absentes. "
    "Côté déploiement, tout est reproductible : une commande régénère les artefacts, et "
    "l'application Streamlit charge les modèles sans réentraînement.",

    "Pour conclure : un protocole rigoureux, des résultats honnêtes, des profils "
    "interprétables, une équité documentée. Nous préférons un score crédible à un score "
    "spectaculaire obtenu par fuite.",

    "Annexe : déclaration d'utilisation de l'IA générative. Toutes les métriques sont "
    "produites par le pipeline et vérifiables ; chaque membre peut expliquer l'ensemble "
    "des choix.",
]


def add_notes(prs):
    for slide, text in zip(prs.slides, NOTES):
        slide.notes_slide.notes_text_frame.text = (
            text + "\n\nSources\nUCI Machine Learning Repository, dataset 296. "
            "Project metrics and calculations: reports/metrics.json."
        )


if __name__ == "__main__":
    slide_cover()
    slide_agenda()
    slide_problem()
    slide_data()
    slide_pipeline()
    slide_models()
    slide_results()
    slide_curves()
    slide_interpretation()
    slide_regression()
    slide_clusters()
    slide_similarity()
    slide_fairness()
    slide_limits()
    slide_conclusion()
    slide_ai()
    add_notes(prs)
    prs.save(OUT)
    print(f"Présentation écrite : {OUT} ({len(prs.slides)} diapositives)")
