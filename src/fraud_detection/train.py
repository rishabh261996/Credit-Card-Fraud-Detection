"""Train and track an XGBoost fraud classifier."""

import argparse
import json
from pathlib import Path

import mlflow
import mlflow.xgboost
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from fraud_detection.data import FEATURE_COLUMNS, TARGET_COLUMN, load_dataset


def train(
    data_path: str | Path,
    model_output: str | Path = "artifacts/model.json",
    tracking_uri: str = "file:./mlruns",
    random_state: int = 42,
) -> dict[str, float]:
    """Train a stratified XGBoost model and log its run to MLflow."""
    frame = load_dataset(data_path)
    X = frame[FEATURE_COLUMNS]
    y = frame[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )

    positives = int(y_train.sum())
    negatives = int(len(y_train) - positives)
    if positives == 0:
        raise ValueError("Training split contains no fraud examples.")

    params = {
        "n_estimators": 250,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "scale_pos_weight": negatives / positives,
        "random_state": random_state,
        "n_jobs": 4,
    }

    model = XGBClassifier(**params)
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }

    output_path = Path(model_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(output_path))
    metadata_path = output_path.parent / "features.json"
    metadata_path.write_text(json.dumps(FEATURE_COLUMNS, indent=2), encoding="utf-8")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("credit-card-fraud-detection")
    with mlflow.start_run():
        mlflow.log_params(params)
        mlflow.log_param("train_rows", len(X_train))
        mlflow.log_param("test_rows", len(X_test))
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(metadata_path), artifact_path="metadata")
        mlflow.xgboost.log_model(model, artifact_path="model")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the credit-card fraud model.")
    parser.add_argument("--data", default="data/creditcard.csv", help="Path to creditcard.csv")
    parser.add_argument("--model-output", default="artifacts/model.json")
    parser.add_argument("--tracking-uri", default="file:./mlruns")
    args = parser.parse_args()

    metrics = train(args.data, args.model_output, args.tracking_uri)
    print("Evaluation metrics (threshold = 0.5):")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()
