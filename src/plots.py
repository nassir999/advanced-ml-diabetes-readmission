"""Figures du rapport (matplotlib/seaborn), enregistrées dans reports/figures."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES

COLORS = ["#2e5c8a", "#c0392b", "#27ae60", "#e67e22", "#8e44ad", "#16a085", "#7f8c8d"]


def set_style() -> None:
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("ggplot")
    sns.set_palette(COLORS)
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "figure.autolayout": True,
    })


def save(fig, name: str) -> str:
    path = FIGURES / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


# --------------------------------------------------------------------------- #
# Compréhension des données
# --------------------------------------------------------------------------- #
def plot_target_distribution(df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    order = ["NO", ">30", "<30"]
    counts = df["readmitted"].value_counts().reindex(order)
    axes[0].bar(order, counts.values, color=[COLORS[0], COLORS[3], COLORS[1]])
    for i, v in enumerate(counts.values):
        axes[0].text(i, v, f"{v:,}\n({100 * v / counts.sum():.1f} %)", ha="center", va="bottom", fontsize=9)
    axes[0].set_title("Répartition de la cible readmitted")
    axes[0].set_ylabel("Nombre de séjours")
    axes[0].set_ylim(0, counts.max() * 1.18)

    counts.plot.pie(
        ax=axes[1], autopct="%1.1f %%", startangle=90,
        colors=[COLORS[0], COLORS[3], COLORS[1]], ylabel="", textprops={"fontsize": 9},
    )
    axes[1].set_title("Part de chaque classe")
    return save(fig, "01_target_distribution")


def plot_missing_values(raw: pd.DataFrame) -> str:
    share = raw.isna().mean().sort_values(ascending=False)
    share = share[share > 0].head(15)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(share.index[::-1], 100 * share.values[::-1], color=COLORS[1])
    for i, v in enumerate(100 * share.values[::-1]):
        ax.text(v + 0.8, i, f"{v:.1f} %", va="center", fontsize=9)
    ax.set_xlabel("Part de valeurs manquantes (%)")
    ax.set_title("Taux de valeurs manquantes par variable (encodage « ? »)")
    ax.set_xlim(0, 105)
    return save(fig, "02_missing_values")


def plot_los_distribution(df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(df["time_in_hospital"], bins=14, color=COLORS[0], ax=ax)
    ax.set_title("Durée du séjour (time_in_hospital)")
    ax.set_xlabel("Jours")
    ax.set_ylabel("Nombre de séjours")
    ax.axvline(df["time_in_hospital"].median(), color=COLORS[1], ls="--",
               label=f"médiane = {df['time_in_hospital'].median():.0f} j")
    ax.legend()
    return save(fig, "03_time_in_hospital")


def plot_encounters_per_patient(raw: pd.DataFrame) -> str:
    per_patient = raw.groupby("patient_nbr").size()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    per_patient.value_counts().sort_index().plot(kind="bar", ax=ax, color=COLORS[0])
    ax.set_title("Nombre de séjours par patient")
    ax.set_xlabel("Séjours par patient")
    ax.set_ylabel("Nombre de patients")
    ax.text(
        0.98, 0.95,
        f"{int((per_patient > 1).sum()):,} patients multi-séjours\n"
        f"max = {per_patient.max()} séjours",
        transform=ax.transAxes, ha="right", va="top", fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "#cccccc"},
    )
    return save(fig, "04_encounters_per_patient")


def _rate_by(df, col, top=10, title="", name="figure") -> str:
    stats = (
        df.groupby(col)["readmitted_binary"]
        .agg(["mean", "size"])
        .sort_values("mean", ascending=False)
        .head(top)
        .sort_values("mean")
    )
    fig, ax = plt.subplots(figsize=(9, max(3.2, 0.42 * len(stats) + 1.6)))
    ax.barh(stats.index.astype(str), 100 * stats["mean"], color=COLORS[0])
    for i, (rate, n) in enumerate(zip(stats["mean"], stats["size"])):
        ax.text(100 * rate + 0.3, i, f"{100 * rate:.1f} % (n={n:,})", va="center", fontsize=8)
    ax.set_xlabel("Taux de réadmission < 30 j (%)")
    ax.set_title(title)
    ax.set_xlim(0, 100 * stats["mean"].max() * 1.25)
    return save(fig, name)


def plot_readmit_by_age(df: pd.DataFrame) -> str:
    order = sorted(df["age"].unique())
    stats = df.groupby("age")["readmitted_binary"].mean().reindex(order) * 100
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(range(len(stats)), stats.values, marker="o", color=COLORS[1], lw=2)
    ax.set_xticks(range(len(stats)))
    ax.set_xticklabels(stats.index, rotation=35, ha="right")
    ax.axhline(100 * df["readmitted_binary"].mean(), color=COLORS[0], ls="--",
               label=f"moyenne = {100 * df['readmitted_binary'].mean():.1f} %")
    ax.set_ylabel("Taux de réadmission < 30 j (%)")
    ax.set_title("Taux de réadmission par tranche d'âge")
    ax.legend()
    return save(fig, "05_readmit_by_age")


def plot_readmit_by_race(df: pd.DataFrame) -> str:
    return _rate_by(df, "race", title="Taux de réadmission < 30 j par groupe ethnique",
                    name="06_readmit_by_race")


def plot_readmit_by_prior_inpatient(df: pd.DataFrame) -> str:
    d = df.copy()
    d["visites_anterieures"] = pd.cut(
        d["number_inpatient"], bins=[-1, 0, 1, 2, 5, 100],
        labels=["0", "1", "2", "3-5", "6+"],
    )
    stats = d.groupby("visites_anterieures", observed=True)["readmitted_binary"].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(stats.index.astype(str), 100 * stats["mean"], color=COLORS[3])
    for i, (rate, n) in enumerate(zip(stats["mean"], stats["size"])):
        ax.text(i, 100 * rate + 0.4, f"{100 * rate:.1f} %\nn={n:,}", ha="center", fontsize=8)
    ax.set_xlabel("Hospitalisations antérieures (number_inpatient)")
    ax.set_ylabel("Taux de réadmission < 30 j (%)")
    ax.set_title("La réadmission augmente fortement avec les hospitalisations passées")
    return save(fig, "07_readmit_by_prior_inpatient")


def plot_correlation_heatmap(df: pd.DataFrame, cols: list[str]) -> str:
    corr = df[cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.4, annot_kws={"size": 7}, ax=ax,
                cbar_kws={"shrink": 0.75})
    ax.set_title("Corrélations entre variables numériques")
    return save(fig, "08_correlation_heatmap")


# --------------------------------------------------------------------------- #
# Supervisé
# --------------------------------------------------------------------------- #
def plot_model_comparison(table: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(table))
    width = 0.38
    ax.bar(x - width / 2, table["roc_auc"], width, label="ROC-AUC", color=COLORS[0])
    ax.bar(x + width / 2, table["pr_auc"], width, label="PR-AUC", color=COLORS[3])
    ax.axhline(0.5, color="grey", ls=":", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(table["model"], rotation=25, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score (test)")
    ax.set_title("Comparaison des modèles — réadmission < 30 jours")
    ax.legend(loc="upper right", framealpha=0.95)
    for i, (r, p) in enumerate(zip(table["roc_auc"], table["pr_auc"])):
        ax.text(i - width / 2, r + 0.015, f"{r:.3f}", ha="center", fontsize=7)
        ax.text(i + width / 2, p + 0.015, f"{p:.3f}", ha="center", fontsize=7)
    return save(fig, "09_model_comparison")


def plot_roc_curves(y_true, scores_by_model: dict) -> str:
    from sklearn.metrics import roc_curve

    fig, ax = plt.subplots(figsize=(7, 6))
    for (name, scores), color in zip(scores_by_model.items(), COLORS):
        fpr, tpr, _ = roc_curve(y_true, scores)
        ax.plot(fpr, tpr, color=color, lw=2, label=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs")
    ax.set_title("Courbes ROC (test)")
    ax.legend(fontsize=8, loc="lower right")
    return save(fig, "10_roc_curves")


def plot_pr_curves(y_true, scores_by_model: dict) -> str:
    from sklearn.metrics import precision_recall_curve

    base = float(np.mean(y_true))
    fig, ax = plt.subplots(figsize=(7, 6))
    for (name, scores), color in zip(scores_by_model.items(), COLORS):
        precision, recall, _ = precision_recall_curve(y_true, scores)
        ax.plot(recall, precision, color=color, lw=2, label=name)
    ax.axhline(base, color="k", ls="--", lw=1, label=f"hasard ({base:.2f})")
    ax.set_xlabel("Rappel (classe <30 j)")
    ax.set_ylabel("Précision")
    ax.set_title("Courbes précision-rappel (test)")
    ax.legend(fontsize=8, loc="upper right")
    return save(fig, "11_pr_curves")


def plot_confusion(cm, labels, title="Matrice de confusion", name="12_confusion_binary") -> str:
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title(title)
    return save(fig, name)


def plot_calibration(y_true, scores, n_bins: int = 10) -> str:
    from sklearn.calibration import calibration_curve

    prob_true, prob_pred = calibration_curve(y_true, scores, n_bins=n_bins, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(prob_pred, prob_true, "o-", color=COLORS[0], label="Modèle")
    ax.plot([0, 1], [0, 1], "k--", label="Calibration parfaite")
    ax.set_xlabel("Probabilité prédite")
    ax.set_ylabel("Fréquence observée")
    ax.set_title("Courbe de calibration du modèle retenu")
    ax.legend()
    return save(fig, "13_calibration")


def plot_feature_importance(names, coefs, top: int = 15,
                           title: str = "Variables les plus influentes — régression logistique") -> str:
    order = np.argsort(coefs)
    top = min(top, max(1, len(order) // 2))
    selected = list(order[:top]) + list(order[-top:])
    fig, ax = plt.subplots(figsize=(9, 7))
    values = coefs[selected]
    colors = [COLORS[1] if v < 0 else COLORS[2] for v in values]
    ax.barh(np.array(names)[selected], values, color=colors)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Coefficient (échelle standardisée)")
    ax.set_title(title)
    ax.tick_params(axis="y", labelsize=8)
    return save(fig, "14_feature_importance")


def plot_permutation_importance(names, means, stds, top: int = 20) -> str:
    order = np.argsort(means)[::-1][:top]
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.barh(np.array(names)[order][::-1], means[order][::-1],
            xerr=stds[order][::-1], color=COLORS[0], capsize=3)
    ax.set_xlabel("Baisse de PR-AUC quand la variable est permutée")
    ax.set_title("Importance par permutation (modèle retenu, test)")
    ax.tick_params(axis="y", labelsize=8)
    return save(fig, "14b_permutation_importance")


def plot_pred_vs_actual(y_true, y_pred) -> str:
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.scatter(y_true, y_pred, s=8, alpha=0.25, color=COLORS[0])
    lim = [0, max(float(np.max(y_true)), float(np.max(y_pred))) + 0.5]
    ax.plot(lim, lim, "k--", lw=1, label="prédiction parfaite")
    ax.set_xlabel("Durée réelle (jours)")
    ax.set_ylabel("Durée prédite (jours)")
    ax.set_title("Durée de séjour : prédit vs réel (test)")
    ax.legend()
    return save(fig, "16_pred_vs_actual")


def plot_residuals(y_true, y_pred) -> str:
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].scatter(y_pred, residuals, s=8, alpha=0.25, color=COLORS[0])
    axes[0].axhline(0, color=COLORS[1], ls="--")
    axes[0].set_xlabel("Prédiction")
    axes[0].set_ylabel("Résidu (réel - prédit)")
    axes[0].set_title("Résidus vs prédictions")
    axes[1].hist(residuals, bins=40, color=COLORS[0])
    axes[1].axvline(0, color=COLORS[1], ls="--")
    axes[1].set_xlabel("Résidu")
    axes[1].set_ylabel("Effectif")
    axes[1].set_title("Distribution des résidus")
    return save(fig, "17_residuals")


# --------------------------------------------------------------------------- #
# Non supervisé
# --------------------------------------------------------------------------- #
def plot_elbow(inertias, silhouettes, k_values) -> str:
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(k_values, inertias, "o-", color=COLORS[0], lw=2)
    ax1.set_xlabel("Nombre de clusters k")
    ax1.set_ylabel("Inertie intra-cluster", color=COLORS[0])
    ax1.tick_params(axis="y", labelcolor=COLORS[0])
    ax2 = ax1.twinx()
    ax2.plot(k_values, silhouettes, "s--", color=COLORS[1], lw=2)
    ax2.set_ylabel("Silhouette moyenne", color=COLORS[1])
    ax2.tick_params(axis="y", labelcolor=COLORS[1])
    ax1.set_title("Choix de k : coude (inertie) et silhouette")
    return save(fig, "18_elbow")


def plot_silhouette(silhouettes, k_values) -> str:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([str(k) for k in k_values], silhouettes, color=COLORS[0])
    best = int(np.argmax(silhouettes))
    ax.bar([str(k_values[best])], [silhouettes[best]], color=COLORS[1])
    ax.set_xlabel("k")
    ax.set_ylabel("Silhouette moyenne")
    ax.set_title("Score de silhouette par nombre de clusters")
    return save(fig, "19_silhouette")


def plot_dendrogram(linkage_matrix, n_samples: int, n_clusters: int) -> str:
    from scipy.cluster.hierarchy import dendrogram

    fig, ax = plt.subplots(figsize=(10, 5))
    dendrogram(
        linkage_matrix, ax=ax, truncate_mode="lastp", p=25,
        color_threshold=0, above_threshold_color="grey",
        labels=None, leaf_font_size=8,
    )
    ax.set_title(f"CAH — dendrogramme de Ward (échantillon de {n_samples:,} patients, "
                 f"coupé à {n_clusters} clusters)")
    ax.set_xlabel("Patients regroupés")
    ax.set_ylabel("Distance de fusion")
    return save(fig, "20_dendrogram")


def plot_pca_clusters(Z, labels, title="Segments de patients (ACP)") -> str:
    idx = np.random.default_rng(0).choice(len(Z), size=min(5000, len(Z)), replace=False)
    fig, ax = plt.subplots(figsize=(8, 6))
    palette = sns.color_palette("tab10", len(np.unique(labels)))
    for i, c in enumerate(np.unique(labels)):
        m = labels == c
        ax.scatter(Z[idx][m[idx], 0], Z[idx][m[idx], 1], s=8, alpha=0.55,
                   color=palette[i], label=f"Cluster {c} (n={int(m.sum()):,})")
    ax.set_xlabel("Composante principale 1")
    ax.set_ylabel("Composante principale 2")
    ax.set_title(title)
    ax.legend(markerscale=3, fontsize=8)
    return save(fig, "21_pca_clusters")


def plot_cluster_profiles(profile: pd.DataFrame, title="Profil moyen des segments") -> str:
    z = (profile - profile.mean()) / (profile.std(ddof=0) + 1e-9)
    fig, ax = plt.subplots(figsize=(9, max(3.4, 1.1 * len(profile) + 1.5)))
    sns.heatmap(z, annot=profile.round(2), fmt="", cmap="RdBu_r", center=0,
                linewidths=0.5, annot_kws={"size": 8}, ax=ax, cbar_kws={"label": "z-score"})
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("Cluster")
    return save(fig, "22_cluster_profiles")


# --------------------------------------------------------------------------- #
# Équité et similarité
# --------------------------------------------------------------------------- #
def plot_fairness_bars(fair_table: pd.DataFrame, attribute: str) -> str:
    d = fair_table[fair_table["attribute"] == attribute].copy()
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    err_low = d["recall"] - d["recall_ci_low"]
    err_high = d["recall_ci_high"] - d["recall"]
    ax.bar(d["group"], d["recall"], color=COLORS[0],
           yerr=[err_low, err_high], capsize=5, error_kw={"ecolor": COLORS[1], "lw": 1.4})
    ax.axhline(d["recall"].mean(), color=COLORS[3], ls="--", label="moyenne des groupes")
    for i, row in d.reset_index().iterrows():
        ax.text(i, row["recall"] + 0.03, f"{row['recall']:.2f}\nn={row['n']:,}",
                ha="center", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rappel (classe <30 j)")
    ax.set_title(f"Équité du modèle — rappel par {attribute} (IC à 95 %)")
    ax.legend(fontsize=8)
    return save(fig, f"23_fairness_{attribute}")


def plot_neighbor_risk(y_true, risk, k: int) -> str:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(0, 1, 21)
    for value, color, label in [(0, COLORS[0], "non réadmis <30 j"), (1, COLORS[1], "réadmis <30 j")]:
        ax.hist(risk[y_true == value], bins=bins, alpha=0.6, color=color,
                label=label, density=True)
    ax.set_xlabel(f"Risque pondéré des {k} voisins")
    ax.set_ylabel("Densité")
    ax.set_title("Score de risque par voisinage (patients similaires, test)")
    ax.legend()
    return save(fig, "24_neighbor_risk")


def plot_similarity_shift(distance_by_outcome: dict) -> str:
    labels = list(distance_by_outcome)
    values = [distance_by_outcome[k] for k in labels]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, values, color=[COLORS[0], COLORS[1]])
    for i, v in enumerate(values):
        ax.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylabel("Distance moyenne au voisin le plus proche")
    ax.set_title("Cohérence du voisinage selon l'issue")
    return save(fig, "25_similarity_distance")
