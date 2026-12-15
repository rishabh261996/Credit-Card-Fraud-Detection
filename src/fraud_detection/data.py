"""Dataset loading and schema validation."""

from pathlib import Path

import pandas as pd

TARGET_COLUMN = "Class"
REQUIRED_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", TARGET_COLUMN]
FEATURE_COLUMNS = [column for column in REQUIRED_COLUMNS if column != TARGET_COLUMN]


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load the credit-card CSV and validate its expected schema."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Download creditcard.csv and place it at data/creditcard.csv."
        )

    frame = pd.read_csv(csv_path)
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    frame = frame[REQUIRED_COLUMNS].copy()
    if frame.isna().any().any():
        raise ValueError("Dataset contains missing values in required columns.")

    if not set(frame[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("Target column 'Class' must contain only 0 (genuine) and 1 (fraud).")

    if frame[TARGET_COLUMN].nunique() != 2:
        raise ValueError("Dataset must contain both target classes (0 and 1).")

    return frame
