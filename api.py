"""
Credit Card Fraud Detection - Inference API
===========================================
Stateless FastAPI application that loads the trained Random Forest model and serves predictions. 
Identical logic is used for both the containerized (Cloud Run) and serverless (Cloud Functions) deployments 
— only the entrypoint wrapper differs.

Endpoints:
  GET  /health - liveness check
  GET  /model-info - model metadata and training metrics
  POST /predict - predict fraud on a single transaction
  POST /predict-batch — predict fraud on multiple transactions

Usage (local):
  uvicorn api:app --host 0.0.0.0 --port 8080
"""

import json
import io
import os
import time
from typing import List

BUCKET_NAME = os.environ.get("MODEL_BUCKET", "fraud-model-files")
MODEL_BLOB = os.environ.get("MODEL_BLOB", "model.joblib")
SCALER_BLOB = os.environ.get("SCALER_BLOB", "scaler.joblib")
INFO_BLOB = os.environ.get("INFO_BLOB", "model_info.json")

def download_blob_to_memory(bucket, blob_name: str) -> bytes:
    blob = bucket.blob(blob_name)
    return blob.download_as_bytes()

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from google.cloud import storage

###
# Load model artifacts from Cloud Storage at startup
# This reflects real production behaviour
# Model lives in GCS, not baked into the deployment
# Cold-start time now includes the network fetch.
###

model = None
scaler = None
model_info = None
fetch_time_ms = 0.0
FEATURE_COLS = []

def _load_artifacts():
    global model, scaler, model_info, fetch_time_ms, FEATURE_COLS
    if model is not None:
        return  # already loaded, warm request

    print(f"Fetching model artifacts from gs://{BUCKET_NAME}/")
    t0 = time.time()

    gcs_client = storage.Client()
    bucket = gcs_client.bucket(BUCKET_NAME)

    model = joblib.load(io.BytesIO(download_blob_to_memory(bucket, MODEL_BLOB)))
    scaler = joblib.load(io.BytesIO(download_blob_to_memory(bucket, SCALER_BLOB)))
    model_info = json.loads(download_blob_to_memory(bucket, INFO_BLOB))

    fetch_time_ms = (time.time() - t0) * 1000
    FEATURE_COLS = model_info["feature_columns"]
    print(f"Artifacts loaded in {fetch_time_ms:.0f}ms")

###
# App
###

app = FastAPI(
    title="Fraud Detection API",
    description="Random Forest classifier for credit card fraud detection.",
    version="1.0.0",
)


###
# Request / Response schemas
###

class Transaction(BaseModel):
    """
    A single credit card transaction.
    V1-V28 are PCA-transformed features from the Kaggle dataset.
    Amount and Time are the raw values — the API scales them internally.
    """
    Time:   float = Field(..., example=406.0)
    Amount: float = Field(..., example=29.99)
    V1:  float = Field(..., example=-1.3598071)
    V2:  float = Field(..., example=-0.0727811)
    V3:  float = Field(..., example=2.5363467)
    V4:  float = Field(..., example=1.3781552)
    V5:  float = Field(..., example=-0.3383208)
    V6:  float = Field(..., example=0.4623878)
    V7:  float = Field(..., example=0.2395986)
    V8:  float = Field(..., example=0.0986979)
    V9:  float = Field(..., example=0.3637870)
    V10: float = Field(..., example=0.0907941)
    V11: float = Field(..., example=-0.5515995)
    V12: float = Field(..., example=-0.6178009)
    V13: float = Field(..., example=-0.9913898)
    V14: float = Field(..., example=-0.3111694)
    V15: float = Field(..., example=1.4681770)
    V16: float = Field(..., example=-0.4704005)
    V17: float = Field(..., example=0.2079708)
    V18: float = Field(..., example=0.0257905)
    V19: float = Field(..., example=0.4039930)
    V20: float = Field(..., example=0.2514121)
    V21: float = Field(..., example=-0.0183067)
    V22: float = Field(..., example=0.2778375)
    V23: float = Field(..., example=-0.1104739)
    V24: float = Field(..., example=0.0669281)
    V25: float = Field(..., example=0.1285394)
    V26: float = Field(..., example=-0.1891148)
    V27: float = Field(..., example=0.1335584)
    V28: float = Field(..., example=-0.0210530)


class PredictionResponse(BaseModel):
    prediction:   int   # 0 = legitimate, 1 = fraud
    label:        str   # "legitimate" or "fraud"
    fraud_probability: float  # model confidence (0.0 – 1.0)
    inference_time_ms: float  # time taken for this prediction


class BatchRequest(BaseModel):
    transactions: List[Transaction]


class BatchResponse(BaseModel):
    predictions:       List[PredictionResponse]
    batch_size:        int
    total_time_ms:     float


###
# Preprocessing helper (mirrors train_model.py logic)
###

def prepare_features(transaction: Transaction) -> np.ndarray:
    """
    Scale Amount and Time using the saved scaler, then assemble the
    feature vector in the same column order used during training.
    """
    amount_scaled = scaler.transform([[transaction.Amount]])[0][0]
    time_scaled = scaler.transform([[transaction.Time]])[0][0]

    # Build feature dict matching training column order
    data = transaction.dict()
    data["Amount_scaled"] = amount_scaled
    data["Time_scaled"] = time_scaled
    data.pop("Amount")
    data.pop("Time")

    vector = np.array([data[col] for col in FEATURE_COLS]).reshape(1, -1)
    return vector


###
# Routes
###

@app.get("/health")
def health():
    _load_artifacts()
    """Liveness check — used by Cloud Run and load balancers."""
    return {"status": "ok"}


@app.get("/model-info")
def get_model_info():
    _load_artifacts()
    """Returns metadata about the loaded model and its training metrics."""
    return model_info

@app.get("/startup-info")
def startup_info():
    _load_artifacts()
    return {
        "model_source": f"gs://{BUCKET_NAME}/{MODEL_BLOB}",
        "artifact_fetch_time_ms": round(fetch_time_ms, 1),
        "feature_count": len(FEATURE_COLS),
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: Transaction):
    _load_artifacts()
    """
    Predict whether a single transaction is fraudulent.
    Returns the class label, fraud probability, and inference time.
    """
    try:
        t0 = time.time()

        features = prepare_features(transaction)
        prediction = int(model.predict(features)[0])
        fraud_probability = float(model.predict_proba(features)[0][1])

        inference_ms = (time.time() - t0) * 1000

        return PredictionResponse(
            prediction=prediction,
            label="fraud" if prediction == 1 else "legitimate",
            fraud_probability=round(fraud_probability, 4),
            inference_time_ms=round(inference_ms, 3),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict-batch", response_model=BatchResponse)
def predict_batch(request: BatchRequest):
    _load_artifacts()
    """
    Predict fraud for a batch of transactions in a single request.
    Useful for throughput testing.
    """
    if not request.transactions:
        raise HTTPException(status_code=400, detail="No transactions provided.")

    try:
        t0 = time.time()

        results = []
        for txn in request.transactions:
            features = prepare_features(txn)
            prediction = int(model.predict(features)[0])
            fraud_probability = float(model.predict_proba(features)[0][1])

            results.append(PredictionResponse(
                prediction=prediction,
                label="fraud" if prediction == 1 else "legitimate",
                fraud_probability=round(fraud_probability, 4),
                inference_time_ms=0.0,  # individual times omitted in batch mode
            ))

        total_ms = (time.time() - t0) * 1000

        return BatchResponse(
            predictions=results,
            batch_size=len(results),
            total_time_ms=round(total_ms, 3),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
