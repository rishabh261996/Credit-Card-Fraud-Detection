# Credit Card Fraud Detection — Production ML API

An end-to-end machine learning project that upgrades the original notebook into a reproducible fraud-classification pipeline with **XGBoost, MLflow, FastAPI and Docker**.

## Problem

Credit-card fraud is rare compared with legitimate activity. A model can achieve high accuracy by predicting almost every transaction as genuine, so this project evaluates fraud detection using **precision, recall, F1-score and PR-AUC**.

## Architecture

1. **Data** — load the original European credit-card fraud CSV.
2. **Training** — validate the schema, split data with stratification, train XGBoost with class-imbalance weighting, and calculate fraud-focused metrics.
3. **Tracking** — record parameters, metrics and the model artifact in MLflow.
4. **Serving** — expose a prediction endpoint and health endpoint through FastAPI.
5. **Packaging** — run the API in Docker.

## Repository layout

```text
.
├── Credit_Card_Fraud_Detection (1).ipynb   # Original notebook, preserved
├── data/
│   └── .gitkeep
├── artifacts/
│   └── .gitkeep
├── examples/
│   └── sample_request.json
├── src/
│   └── fraud_detection/
│       ├── __init__.py
│       ├── api.py
│       ├── data.py
│       ├── predictor.py
│       └── train.py
├── tests/
│   ├── test_api.py
│   └── test_data.py
├── .github/workflows/tests.yml
├── .dockerignore
├── .gitignore
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## 1. Get the dataset

The original notebook uses the **Credit Card Fraud Detection** dataset from [Kaggle (ULB / Worldline)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

Download `creditcard.csv` and place it at:

```text
data/creditcard.csv
```

The CSV is intentionally not committed: it is a large third-party dataset. The pipeline expects columns `Time`, `V1` … `V28`, `Amount`, and target `Class` (0 = genuine, 1 = fraud).

## 2. Run locally

Python 3.11 is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
python -m fraud_detection.train --data data/creditcard.csv
```

The training command saves the model and feature metadata under `artifacts/` and logs a run to local `mlruns/`.

If your shell cannot find the package, set the source path before running:

```bash
# Windows PowerShell
$env:PYTHONPATH = "src"
# macOS / Linux
export PYTHONPATH=src
```

Then run the training command again.

## 3. Start the API

```bash
uvicorn fraud_detection.api:app --app-dir src --reload
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for interactive Swagger documentation.

- `GET /health` — reports whether a trained model is available.
- `POST /predict` — returns the fraud probability and predicted class.

Example request body: [examples/sample_request.json](examples/sample_request.json). It contains all 30 feature names; replace the illustrative values with a real transaction row.

Example:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  --data @examples/sample_request.json
```

A prediction is a model score, not a guarantee. The default classification threshold is 0.5 and should be selected using validation data and the operational cost of false positives versus missed fraud.

## 4. Run with Docker

Train the model first so `artifacts/model.json` exists.

```bash
docker compose up --build
```

The API is available at [http://localhost:8000/docs](http://localhost:8000/docs). Docker Compose mounts the local `artifacts/` directory into the container.

## 5. View MLflow runs

In another terminal:

```bash
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

## 6. Run tests

Tests use small synthetic fixtures and do not require the Kaggle dataset or a trained model.

```bash
pytest -q
```

## Key technical decisions

- **Stratified split:** keeps the rare fraud class represented in train and test partitions.
- **Class weighting:** uses the negative-to-positive class ratio rather than duplicating rare examples.
- **PR-AUC and recall:** more informative than accuracy alone for an imbalanced classification task.
- **Explicit feature schema:** rejects missing or extra API fields to avoid silently serving malformed inputs.
- **Local model artifact:** keeps inference simple; MLflow separately records experiment history and the model.
- **No data leakage:** the held-out test split is not used to fit the model.

## Limitations and next steps

This is a portfolio demonstration, not a production banking control. It does not include authentication, online feature stores, drift monitoring, a cloud deployment, or a human review workflow. A real deployment would require threshold calibration, security review, monitoring, and governance.

## Original work

The original exploratory notebook remains in the repository. This implementation adds a small, modular training and serving path around the same dataset and target.
