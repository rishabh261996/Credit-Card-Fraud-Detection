import pandas as pd
import pytest

from fraud_detection.data import FEATURE_COLUMNS, REQUIRED_COLUMNS, load_dataset


def make_frame() -> pd.DataFrame:
    rows = []
    for label in (0, 1):
        rows.append({**{name: 0.0 for name in FEATURE_COLUMNS}, "Class": label})
    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


def test_load_dataset_returns_expected_schema(tmp_path):
    path = tmp_path / "creditcard.csv"
    make_frame().to_csv(path, index=False)

    result = load_dataset(path)

    assert result.columns.tolist() == REQUIRED_COLUMNS
    assert result["Class"].tolist() == [0, 1]


def test_load_dataset_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"Time": [0], "Class": [0]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(path)


def test_load_dataset_rejects_missing_values(tmp_path):
    frame = make_frame()
    frame.loc[0, "Amount"] = float("nan")
    path = tmp_path / "missing.csv"
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing values"):
        load_dataset(path)
