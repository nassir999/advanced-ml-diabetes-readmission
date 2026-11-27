"""Chargement, nettoyage et audit du jeu Diabetes 130-US hospitals (UCI 296).

Le fichier brut encode les valeurs manquantes par "?", pas par une cellule vide.
Toute lecture sans `na_values="?"` produit des analyses fausses.
"""

import pandas as pd

from src.config import (
    DROP_DISPOSITIONS,
    GROUP_COL,
    IDS_CSV,
    POSITIVE_LABEL,
    RAW_CSV,
    SEED,
    TARGET,
    TRAIN_FRAC,
    VAL_FRAC,
)

CONSTANT_COLS = ["examide", "citoglipton"]
HIGH_MISSING_COLS = ["weight"]  # 96,9 % de valeurs manquantes
ID_COLS = ["encounter_id", "patient_nbr"]


def load_raw() -> pd.DataFrame:
    return pd.read_csv(RAW_CSV, na_values="?", low_memory=False)


def load_ids_mapping() -> dict[str, pd.DataFrame]:
    """Le fichier IDS_mapping.csv contient 3 sections séparées par une ligne vide."""
    sections: dict[str, list[tuple[int, str]]] = {}
    current = None
    rows: list[tuple[int, str]] = []
    for line in IDS_CSV.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.endswith(",description"):
            if current is not None:
                sections[current] = rows
            current, rows = line.split(",")[0], []
            continue
        if current is None:
            continue
        left, _, right = line.partition(",")
        if left.strip().isdigit():
            rows.append((int(left), right.strip().strip('"')))
    if current is not None:
        sections[current] = rows
    return {
        name: pd.DataFrame(values, columns=["id", "description"])
        for name, values in sections.items()
    }


def icd9_chapter(code) -> str:
    """Regroupe un code CIM-9 en chapitre clinique (approche Strack et al., 2014)."""
    if pd.isna(code):
        return "Missing"
    code = str(code).strip().upper()
    if code.startswith("V"):
        return "Other"
    if code.startswith("E"):
        return "Injury"
    try:
        num = float(code)
    except ValueError:
        return "Other"
    if 250 <= num < 251:
        return "Diabetes"
    if 390 <= num <= 459 or num == 785:
        return "Circulatory"
    if 460 <= num <= 519 or num == 786:
        return "Respiratory"
    if 520 <= num <= 579 or num == 787:
        return "Digestive"
    if 800 <= num <= 999:
        return "Injury"
    if 710 <= num <= 739:
        return "Musculoskeletal"
    if 580 <= num <= 629 or num == 788:
        return "Genitourinary"
    if 140 <= num <= 239:
        return "Neoplasms"
    return "Other"


def age_midpoint(age: str):
    if pd.isna(age):
        return float("nan")
    low, _, high = age.strip("[]()").partition("-")
    return (float(low) + float(high)) / 2


def clean(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # 3 séjours avec un sexe invalide
    out = out[out["gender"] != "Unknown/Invalid"].copy()

    # Sorties par décès / hospice : cible non observable
    out = out[~out["discharge_disposition_id"].isin(DROP_DISPOSITIONS)].copy()

    # Colonnes constantes et colonne quasi vide
    out = out.drop(columns=[c for c in CONSTANT_COLS + HIGH_MISSING_COLS if c in out.columns])

    # Catégories manquantes explicites
    for col in ["race", "payer_code", "medical_specialty"]:
        if col in out.columns:
            out[col] = out[col].fillna("Unknown")

    out["age_midpoint"] = out["age"].map(age_midpoint)
    out["readmitted_binary"] = (out[TARGET] == POSITIVE_LABEL).astype(int)

    for col in ["diag_1", "diag_2", "diag_3"]:
        out[f"{col}_chapter"] = out[col].map(icd9_chapter)

    out["total_prior_visits"] = (
        out["number_outpatient"] + out["number_emergency"] + out["number_inpatient"]
    )
    out["meds_per_day"] = out["num_medications"] / out["time_in_hospital"]
    out["labs_per_day"] = out["num_lab_procedures"] / out["time_in_hospital"]

    return out


def split_by_patient(df: pd.DataFrame) -> pd.DataFrame:
    """Split 60/20/20 groupé par patient : un patient vit dans un seul ensemble."""
    from sklearn.model_selection import GroupShuffleSplit

    out = df.copy()
    out["split"] = "train"

    gss = GroupShuffleSplit(n_splits=1, train_size=TRAIN_FRAC, random_state=SEED)
    train_idx, temp_idx = next(gss.split(out, groups=out[GROUP_COL]))
    temp = out.iloc[temp_idx]

    gss2 = GroupShuffleSplit(n_splits=1, train_size=0.5, random_state=SEED)
    val_pos, test_pos = next(gss2.split(temp, groups=temp[GROUP_COL]))

    out.loc[temp.index[val_pos], "split"] = "val"
    out.loc[temp.index[test_pos], "split"] = "test"
    return out


def audit(raw: pd.DataFrame, clean_df: pd.DataFrame) -> dict:
    counts = raw[TARGET].value_counts()
    return {
        "encounters_raw": len(raw),
        "patients_raw": raw[GROUP_COL].nunique(),
        "columns": raw.shape[1],
        "no": int(counts.get("NO", 0)),
        "gt30": int(counts.get(">30", 0)),
        "lt30": int(counts.get("<30", 0)),
        "pct_lt30": round(100 * counts.get("<30", 0) / len(raw), 2),
        "encounters_clean": len(clean_df),
        "pct_removed": round(100 * (1 - len(clean_df) / len(raw)), 2),
        "patients_clean": clean_df[GROUP_COL].nunique(),
        "patients_multi_encounter": int((raw.groupby(GROUP_COL).size() > 1).sum()),
        "missing_race": int(raw["race"].isna().sum()),
        "missing_weight": int(raw["weight"].isna().sum()),
        "missing_payer": int(raw["payer_code"].isna().sum()),
        "missing_specialty": int(raw["medical_specialty"].isna().sum()),
        "missing_a1c": int(raw["A1Cresult"].isna().sum()),
        "constant_cols": CONSTANT_COLS,
        "diag1_unique": int(raw["diag_1"].nunique()),
    }


if __name__ == "__main__":
    raw = load_raw()
    cleaned = clean(raw)
    for key, value in audit(raw, cleaned).items():
        print(f"{key:28s} {value}")

    splits = split_by_patient(cleaned)
    print("\nRépartition :")
    print(splits["split"].value_counts())
    print("\nTaux <30 jours par split :")
    print(splits.groupby("split")["readmitted_binary"].mean().round(4))

    groups = {s: set(splits.loc[splits["split"] == s, GROUP_COL]) for s in ["train", "val", "test"]}
    print("\nChevauchement de patients (doit être 0) :")
    print("train & val ", len(groups["train"] & groups["val"]))
    print("train & test", len(groups["train"] & groups["test"]))
    print("val & test  ", len(groups["val"] & groups["test"]))
