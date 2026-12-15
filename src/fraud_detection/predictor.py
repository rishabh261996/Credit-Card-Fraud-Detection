"""Model loading and single-transaction inference."""

import json
import os
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier


class FraudPredictor:
    """Loads a saved XGBoost model and validates inference features."""

    def __init__(self, model_path: str | None = None, feature_path: str | None = None):
        self.model_path = Path(model_path or os.getenv("MODEL_PATH", "artifacts/model.json"))
        self.feature_path = Path(
            feature_path or os.getenv("FEATURE_METADATA_PATH", "artifacts/features.json")
        )
        self.model: XGBClassifier | None = None
        self.feature_names: list[str] = []

        if self.model_path.exists() and self.feature_path.exists():
            self.feature_names = json.loads(self.feature_path.read_text(encoding="utf-8"))
            self.model = XGBClassifier()
            self.model.load_model(str(self.model_path))

    @property
    def is_ready(self) -> bool:
        return self.model is not None and bool(self.feature_names)

    def predict(self, features: dict[str, float]) -> dict[str, float | int | bool]:
        if not self.is_ready:
            raise RuntimeError("Model is not available. Train the model before requesting predictions.")

        missing = sorted(set(self.feature_names) - set(features))
        extra = sorted(set(features) - set(self.feature_names))
        if missing or extra:
            raise ValueError(f"Invalid feature fields. Missing: {missing}; extra: {extra}")

        row = pd.DataFrame([[features[name] for name in self.feature_names]], columns=self.feature_names)
        probability = float(self.model.predict_proba(row)[0, 1])
        predicted_class = int(probability >= 0.5)
        return {
            "fraud_probability": probability,
            "predicted_class": predicted_class,
            "is_fraud": bool(predicted_class),
        }
