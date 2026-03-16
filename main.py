"""
Cloud Functions Entrypoint
==========================
Wraps the FastAPI app for Google Cloud Functions (serverless).
Cloud Functions expects a single callable that accepts a Flask-style
request object — this adapter bridges that to FastAPI/ASGI.

Deploy command:
  gcloud functions deploy fraud-detect-fn \
    --runtime python311 \
    --trigger-http \
    --allow-unauthenticated \
    --entry-point gcf_entrypoint \
    --source . \
    --set-env-vars MODEL_PATH=model.joblib,SCALER_PATH=scaler.joblib,INFO_PATH=model_info.json \
    --memory 512MB \
    --timeout 60s
"""

import functions_framework
from asgiref.wsgi import WsgiToAsgi  # not needed — use asgi adapter below

# Google Cloud Functions Gen 2 supports ASGI directly via the functions-framework.
# Import the FastAPI app from api.py — the framework handles the rest.
from api import app

# For Gen 2 Cloud Functions (recommended), expose the ASGI app directly:
# The functions-framework picks up `app` automatically if named `app`.

# For Gen 1 (HTTP trigger, Flask-based), use the adapter below instead:
# from mangum import Mangum
# gcf_entrypoint = Mangum(app, lifespan="off")
