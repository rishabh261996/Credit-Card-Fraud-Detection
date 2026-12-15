"""FastAPI application for credit-card fraud predictions."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fraud_detection.predictor import FraudPredictor

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Predict the probability that a credit-card transaction is fraudulent.",
    version="1.0.0",
)
predictor = FraudPredictor()


class PredictionRequest(BaseModel):
    """A single transaction represented by the 30 PCA/time/amount features."""

    features: dict[str, float] = Field(
        ...,
        description="30 numeric features: Time, V1-V28 and Amount.",
        examples=[{"Time": 0.0, "V1": -1.36, "Amount": 149.62}],
    )


class PredictionResponse(BaseModel):
    fraud_probability: float
    predicted_class: int
    is_fraud: bool


@app.get("/health")
def health() -> dict[str, str | bool]:
    """Return API and model readiness."""
    return {"status": "ok", "model_loaded": predictor.is_ready}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> dict[str, float | int | bool]:
    """Predict fraud probability for one transaction."""
    if not predictor.is_ready:
        raise HTTPException(status_code=503, detail="Model not loaded. Train the model first.")

    try:
        return predictor.predict(request.features)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
