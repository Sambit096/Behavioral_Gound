import pandas as pd
import numpy as np


CERAD_COLUMNS = [
    "CERAD_B01", "CERAD_B00", "CERAD_B0 ", "CERAD_B04", "CERAD_B05",
    "CERAD_B06", "CERAD_B07", "CERAD_B08", "CERAD_B09", "CERAD_B10",
    "CERAD_B11", "CERAD_B10", "CERAD_B1 ", "CERAD_B14", "CERAD_B15",
    "CERAD_B16", "CERAD_B17",
]
HSA_COLUMNS = ["HSA_B01", "HSA_B02", "HSA_B03", "HSA_B04"]
GDS_COLUMNS = ["GDS_B01"]

LABEL_THRESHOLD = 6


def load_labels(baseline_csv_path):
    """Build SCD labels from baseline survey.

    Returns a dict mapping participant_id (int) -> label (0=normal, 1=SCD).
    Participants with too many missing values are excluded.
    """
    df = pd.read_csv(baseline_csv_path, header=[0, 1])

    id_col = df.columns[2]
    participant_ids = pd.to_numeric(df[id_col], errors="coerce")

    label_cols = CERAD_COLUMNS + HSA_COLUMNS + GDS_COLUMNS
    survey_items = pd.DataFrame()
    for col_name in label_cols:
        matches = [c for c in df.columns if c[0] == col_name]
        if matches:
            survey_items[col_name] = pd.to_numeric(df[matches[0]], errors="coerce")

    scores = survey_items.sum(axis=1, skipna=True)
    missing_counts = survey_items.isna().sum(axis=1)

    labels = {}
    for i in range(len(df)):
        pid = participant_ids.iloc[i]
        if pd.isna(pid):
            continue
        pid = int(pid)
        if missing_counts.iloc[i] > len(label_cols) // 2:
            continue
        labels[pid] = 1 if scores.iloc[i] > LABEL_THRESHOLD else 0

    return labels
