from fastapi.testclient import TestClient

from fraud_detection import api
from fraud_detection.data import FEATURE_COLUMNS


class FakePredictor:
    is_ready = True

    def predict(self, features):
        assert list(features) == FEATURE_COLUMNS
        return {
            "fraud_probability": 0.91,
            "predicted_class": 1,
            "is_fraud": True,
        }


def test_health_endpoint_reports_model_state(monkeypatch):
    monkeypatch.setattr(api, "predictor", FakePredictor())
    response = TestClient(api.app).get("/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_predict_endpoint_returns_prediction(monkeypatch):
    monkeypatch.setattr(api, "predictor", FakePredictor())
    features = {name: 0.0 for name in FEATURE_COLUMNS}

    response = TestClient(api.app).post("/predict", json={"features": features})

    assert response.status_code == 200
    assert response.json() == {
        "fraud_probability": 0.91,
        "predicted_class": 1,
        "is_fraud": True,
    }


def test_predict_endpoint_returns_503_without_model(monkeypatch):
    class UnavailablePredictor:
        is_ready = False

    monkeypatch.setattr(api, "predictor", UnavailablePredictor())
    response = TestClient(api.app).post("/predict", json={"features": {}})

    assert response.status_code == 503
