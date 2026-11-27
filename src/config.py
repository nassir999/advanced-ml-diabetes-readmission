from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "diabetes"
RAW_CSV = DATA_RAW / "diabetic_data.csv"
IDS_CSV = DATA_RAW / "IDS_mapping.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"

for _d in (DATA_PROCESSED, MODELS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGET = "readmitted"
POSITIVE_LABEL = "<30"
GROUP_COL = "patient_nbr"

# Expired / hospice : ces séjours ne peuvent pas être réadmis.
DROP_DISPOSITIONS = {11, 13, 14, 19, 20, 21}

TRAIN_FRAC, VAL_FRAC = 0.6, 0.2
